// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — ui
// Role: The panels that follow a request live (reasoning, tools, engine): one event stream in, one view per panel; a panel can be detached into a window of its own.
// Thread: browser main thread | Alloc: heap
// LLM: The events are those of onGeneration (Api.hpp): token, phase, stats, tool_call, tool_result, done. A panel only reads them; the services are called for the history and for the tools: what can run, what waits, and the decision

import { fr, fr0, h, visible } from "/dom.js";
import { icon } from "/machine.js";
import { closeWindow, openWindow } from "/windows.js";

const gio = bytes => `${fr.format(bytes / 2 ** 30)} Gio`;

const panels = [];
let service = async () => { throw new Error("services not connected"); };
let relay = () => {};   // says something to the other windows of the interface

/** Gives the panels the way to call the services, and to reach the other windows (app.js owns the bridge). */
export function connect(call, tell) { service = call; relay = tell; }
/** A call to the services, for the panels that live in a file of their own. */
export const askServices = (method, args) => service(method, args);

/** Registers a panel: `build()` returns its body, `onEvent(event)` updates it, `save()` gives what it knows as JSON and `restore(state)`
    takes it in the window it is detached into, whose size `width` and `height` are. `onShown(shown)`, if any, hears of the panel leaving this
    page and coming back. */
export function definePanel(panel) {
    panels.push(panel);
    return panel;
}

const detached = new URLSearchParams(location.search).get("panel");
if (detached) document.documentElement.classList.add("detached");

// A detached window opens in the middle of things: it asks the page it left for what its panel knows, and holds the events until the
// answer. Events are numbered by the services, so that none is lost nor told twice.
const self = Math.random().toString(36).slice(2);
let held = detached ? [] : null, last = 0;
const away = new Set();   // the panels this page has in windows of their own

export function publish(event, serial = 0) {
    if (held) { held.push([event, serial]); return; }
    last = serial;
    for (const panel of panels) {
        try { panel.onEvent(event); } catch (error) { console.error(error); }
    }
}

function release(from) {
    const waiting = held ?? [];
    held = null;
    for (const [event, serial] of waiting) if (serial > from) publish(event, serial);
}

/** Once connected: a detached window asks for the state of its panel. Nobody may answer: its page was closed or loaded again. */
export function askState() {
    if (!detached) return;
    relay({ ask: detached, by: self });
    setTimeout(() => { if (held) release(0); }, 3000);
}

/** What another window of the interface says. */
export function onRelay(message) {
    if (message.ask && away.has(message.ask)) {   // the page the panel left answers, not another one the services have open
        const panel = panels.find(p => p.id === message.ask);
        relay({ to: message.by, state: panel.save(), serial: last });
    } else if (message.to === self && held) {
        try { panels.find(p => p.id === detached)?.restore(message.state); } catch (error) { console.error(error); }
        release(message.serial);
    }
}

/** Draws the panels in the container: all of them docked, or only the one a detached window was opened for. */
export function mountPanels(container) {
    container.replaceChildren();
    for (const panel of panels) {
        if (detached && detached !== panel.id) continue;
        const body = panel.build();
        const article = h("article", { class: `card panel panel-${panel.id}`, id: `panel-${panel.id}`, "aria-labelledby": `panel-${panel.id}-title` },
            h("header", {}, h("h3", { id: `panel-${panel.id}-title` }, panel.title)), body);
        if (detached) document.title = `${panel.title} – LocalMind`;
        else makeDetachable(article, panel);
        container.append(article);
    }
}

/** Gives a docked panel its "Détacher" button. While its window is open the page says so in its place; the panel goes on following the requests, hidden, so that it comes back up to date. */
function makeDetachable(article, panel) {
    const page   = `/?panel=${encodeURIComponent(panel.id)}`;
    const detach = h("button", { type: "button", class: "detach", title: "Ouvrir ce panneau dans sa propre fenêtre" }, "Détacher");
    const attach = h("button", { type: "button", class: "attach" }, "Ramener ici");
    const notice = h("div", { class: "away", role: "status" });
    const show   = isAway => {
        const focused = article.contains(document.activeElement);
        article.classList.toggle("is-away", isAway);
        panel.onShown?.(!isAway);
        notice.replaceChildren(...(isAway ? [h("p", { class: "dim" }, "Ce panneau est dans sa propre fenêtre."), attach] : []));
        if (focused) (isAway ? attach : detach).focus();
    };
    detach.addEventListener("click", async () => {
        const back = () => { away.delete(panel.id); show(false); };
        away.add(panel.id);   // before it opens: its window may ask for the state at once
        try {
            await openWindow(page, { title: `${panel.title} – LocalMind`, name: `localmind-${panel.id}`, width: panel.width ?? 640, height: panel.height ?? 720, onClosed: back });
            show(true);
        } catch (error) { back(); alert(`Le panneau reste dans la page : ${error.message}`); }
    });
    attach.addEventListener("click", async () => {
        try { await closeWindow(page); } catch (error) { alert(`La fenêtre du panneau ne s'est pas fermée : ${error.message}`); }
    });
    article.querySelector("header").append(detach);
    article.append(notice);
}

const seconds = value => `${fr.format(value)} s`;

// --- Reasoning -----------------------------------------------------------------------------------------------------

const phaseLabels = { prompt: "lecture du prompt", reasoning: "raisonnement", tools: "appel d'outil", answer: "réponse", done: "terminé" };

const reasoning = {
    request: null, text: "", stats: null, phase: "", elements: null,
};

definePanel({
    id: "reasoning",
    title: "Raisonnement",
    build() {
        const e = reasoning.elements = {
            phase: h("span", { class: "pill" }, "en attente"),
            tokens: h("b", {}, "–"), duration: h("b", {}, "–"), share: h("b", {}, "–"),
            fill: h("i", { class: "used" }),
            bar: h("div", { class: "bar budget", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-label": "Part de maxTokens utilisée" }),
            warning: h("p", { class: "warning", role: "alert", hidden: true }, "Le budget de tokens est presque épuisé et la réponse n'a pas commencé : augmentez « Tokens max. » ou baissez le niveau de raisonnement."),
            text: h("pre", { class: "stream", tabindex: 0, "aria-label": "Texte du raisonnement" }, ""),
        };
        e.bar.append(e.fill);
        const box = h("div", { class: "panel-body" },
            h("div", { class: "figures" },
                h("span", {}, "Phase ", e.phase), h("span", {}, "Tokens ", e.tokens), h("span", {}, "Durée ", e.duration), h("span", {}, "Budget ", e.share)),
            e.bar, e.warning, e.text);
        paintReasoning();
        return box;
    },
    onEvent(event) {
        if (event.requestId == null) return;
        if (event.requestId !== reasoning.request) {
            if (event.type === "done") return;
            Object.assign(reasoning, { request: event.requestId, text: "", stats: null, phase: "prompt" });
        }
        if (event.type === "phase") reasoning.phase = event.phase;
        else if (event.type === "stats") { reasoning.stats = event; reasoning.phase = event.phase; }
        else if (event.type === "token" && event.reasoning) reasoning.text += event.text;
        paintReasoning();
    },
    save: () => ({ ...reasoning, elements: undefined }),
    restore(state) { Object.assign(reasoning, state); paintReasoning(); },
});

function paintReasoning() {
    const e = reasoning.elements, s = reasoning.stats;
    if (!e) return;
    e.phase.textContent = reasoning.request ? phaseLabels[reasoning.phase] ?? reasoning.phase : "en attente";
    e.tokens.textContent = s ? `${fr0.format(s.reasoningTokens)} (sur ${fr0.format(s.generatedTokens)} produits)` : "–";
    e.duration.textContent = s ? seconds(s.reasoningSeconds) : "–";
    const share = s ? Math.min(1, s.budgetShare) : 0;
    e.share.textContent = s ? `${fr0.format(share * 100)} % de ${fr0.format(s.maxTokens)}` : "–";
    e.fill.style.width = `${share * 100}%`;
    e.bar.setAttribute("aria-valuenow", Math.round(share * 100));
    e.bar.classList.toggle("warn", !!s?.budgetWarning);
    e.warning.hidden = !s?.budgetWarning;
    const stick = e.text.scrollTop + e.text.clientHeight >= e.text.scrollHeight - 24;
    if (e.text.textContent !== reasoning.text) {
        e.text.textContent = reasoning.text;
        if (stick) e.text.scrollTop = e.text.scrollHeight;
    }
    e.text.dataset.empty = reasoning.text ? "" : "Le raisonnement du modèle apparaîtra ici, séparé de la réponse.";
}

// --- Engine: timeline, prompt reuse, expert cache, history -------------------------------------------------------------

const phaseNames = ["prompt", "reasoning", "tools", "answer"];
const engineView = {
    live: null,        // the request being followed: { requestId, source, segments, samples, prompt, done }
    records: [],       // the history, oldest first
    selected: null,    // requestId of a record chosen in the history; null: the request being followed
    includeText: false,
    elements: null,
};

const SVG = "http://www.w3.org/2000/svg";
const svg = (tag, attributes = {}, ...children) => {
    const element = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    element.append(...children);
    return element;
};

definePanel({
    id: "engine",
    title: "Moteur",
    build() {
        const e = engineView.elements = {
            title: h("p", { class: "name" }, "Aucune requête"),
            bar: h("div", { class: "timeline", role: "img", "aria-label": "Chronologie de la requête" }),
            phases: h("ul", { class: "phase-list" }),
            promptBar: h("div", { class: "bar" }, h("i", { class: "reused" }), h("i", { class: "recomputed" })),
            promptText: h("p", { class: "dim" }, ""),
            cache: h("div", { class: "cache-chart" }),
            cacheText: h("p", { class: "dim" }, ""),
            tierText: h("p", { class: "dim" }, ""),
            list: h("ul", { class: "history", "aria-label": "Historique des requêtes" }),
            text: h("input", { type: "checkbox", id: "history-text", onchange: event => { engineView.includeText = event.target.checked; } }),
        };
        const exportButton = h("button", { type: "button", onclick: exportHistory }, "Exporter en JSONL");
        const clearButton = h("button", { type: "button", onclick: async () => { await service("clearHistory"); engineView.records = []; engineView.selected = null; engineView.live = null; paintEngine(); } }, "Effacer");
        const box = h("div", { class: "panel-body" },
            e.title, e.bar, e.phases,
            h("h4", {}, "Prompt"), e.promptBar, e.promptText,
            h("h4", { class: "with-icon" }, icon("gpu", "small-icon"), "Cache d'experts"), e.cache, e.cacheText, e.tierText,
            h("h4", {}, "Historique"),
            h("div", { class: "history-actions" }, exportButton, clearButton,
                h("label", { class: "dim", for: "history-text", title: "Les conversations sont des données personnelles : elles ne quittent la mémoire que si vous le demandez" }, e.text, " avec les conversations")),
            e.list);
        refreshHistory();
        paintEngine();
        return box;
    },
    onEvent(event) {
        if (event.requestId == null) return;
        const view = engineView;
        if (!view.live || view.live.requestId !== event.requestId) {
            if (event.type === "done") return;
            view.live = { requestId: event.requestId, segments: [], samples: [], prompt: null, done: false };
            view.selected = null;
        }
        const live = view.live;
        if (event.type === "phase") {
            const last = live.segments.at(-1);
            if (last) last.end = event.t;
            if (event.phase === "done") live.done = true;
            else live.segments.push({ phase: event.phase, start: event.t, end: event.t, tokens: 0 });
        } else if (event.type === "stats") {
            const last = live.segments.at(-1);
            if (last && !live.done) last.end = event.t;
            live.prompt = { tokens: event.promptTokens, reused: event.reusedTokens };
            live.samples.push({ t: event.t, hits: event.expertHits, misses: event.expertMisses });
            live.tiers = { vram: event.expertBytesVram, ram: event.expertBytesRam, ssd: event.expertBytesSsd, seconds: event.ssdReadSeconds };
            // The figures are totals per phase: the part not yet counted goes to the last stretch of that phase, so a phase that comes back is not counted twice.
            const per = { reasoning: event.reasoningTokens, answer: event.answerTokens, tools: event.toolTokens };
            live.counted ??= {};
            for (const [phase, total] of Object.entries(per)) {
                const segment = live.segments.findLast(s => s.phase === phase);
                if (segment) segment.tokens += total - (live.counted[phase] ?? 0);
                live.counted[phase] = total;
            }
        }
        paintEngine();
        if (event.type === "phase" && event.phase === "done") refreshHistory();   // the record is kept before this event leaves
    },
    save: () => ({ live: engineView.live, selected: engineView.selected }),   // the history is read from the services
    restore(state) { Object.assign(engineView, state); paintEngine(); },
});

async function refreshHistory() {
    try {
        engineView.records = (await service("history")).records;
        paintEngine();
    } catch (error) { console.error(error); }
}

async function exportHistory() {
    const { jsonl, count } = await service("exportHistory", { includeText: engineView.includeText });
    if (!count) { alert("L'historique est vide."); return; }
    const link = h("a", { href: URL.createObjectURL(new Blob([jsonl], { type: "application/x-ndjson" })), download: `localmind-requetes-${new Date().toISOString().slice(0, 19).replaceAll(":", "-")}.jsonl` });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

const tiersOf = record => ({ vram: record.result.expertBytesVram, ram: record.result.expertBytesRam, ssd: record.result.expertBytesSsd, seconds: record.result.ssdReadSeconds });

/** The request the panel draws: the one chosen in the history, else the one being followed, else the last of the history. */
function shown() {
    const view = engineView;
    if (view.selected) {
        const record = view.records.find(r => r.requestId === view.selected);
        if (record) return { requestId: record.requestId, source: record.source, segments: record.timeline, samples: record.samples.map(s => ({ t: s.t, hits: s.expertHits, misses: s.expertMisses })),
            prompt: { tokens: record.prompt.tokens, reused: record.prompt.reused }, tiers: tiersOf(record), done: true, record };
    }
    if (view.live) return view.live;
    const last = view.records.at(-1);
    return last ? { requestId: last.requestId, source: last.source, segments: last.timeline, samples: last.samples.map(s => ({ t: s.t, hits: s.expertHits, misses: s.expertMisses })),
        prompt: { tokens: last.prompt.tokens, reused: last.prompt.reused }, tiers: tiersOf(last), done: true, record: last } : null;
}

const phaseTitles = { prompt: "Prompt", reasoning: "Raisonnement", tools: "Outils", answer: "Réponse" };

function paintEngine() {
    const e = engineView.elements;
    if (!e) return;
    const request = shown();
    e.title.textContent = request ? `${request.source === "api" ? "API" : "Conversation"} · ${request.requestId}${request.done ? "" : " · en cours"}` : "Aucune requête";
    const total = Math.max(1e-9, ...(request?.segments.map(s => s.end) ?? [0]));
    e.bar.replaceChildren(...(request?.segments ?? []).map(segment => h("span", { class: `seg ${segment.phase}`, style: `flex: ${Math.max(0.5, (segment.end - segment.start) / total * 100)} 1 0`, title: `${phaseTitles[segment.phase]} : ${seconds(segment.end - segment.start)}` }, phaseTitles[segment.phase])));
    e.phases.replaceChildren(...(request?.segments ?? []).map(segment => h("li", {}, h("b", { class: `sw ${segment.phase}` }), `${phaseTitles[segment.phase]} ${seconds(segment.end - segment.start)}`, segment.phase === "prompt" ? "" : ` · ${fr0.format(segment.tokens)} tokens`)));
    const prompt = request?.prompt;
    const reusedShare = prompt?.tokens ? prompt.reused / prompt.tokens : 0;
    e.promptBar.children[0].style.width = `${reusedShare * 100}%`;
    e.promptBar.children[1].style.width = `${prompt?.tokens ? (1 - reusedShare) * 100 : 0}%`;
    e.promptText.textContent = prompt?.tokens ? `${fr0.format(prompt.tokens)} tokens : ${fr0.format(prompt.reused)} réutilisés, ${fr0.format(prompt.tokens - Math.min(prompt.tokens, prompt.reused))} recalculés` : "–";
    paintCache(request);
    e.list.replaceChildren(...[...engineView.records].reverse().map(record => {
        const rate = record.result.tokensPerSecond;
        return h("li", {}, h("button", { type: "button", class: record.requestId === request?.requestId ? "current" : "", "aria-pressed": record.requestId === request?.requestId, onclick: () => { engineView.selected = record.requestId; paintEngine(); } },
            `${record.source === "api" ? "API" : "Conv."} · ${fr0.format(record.result.generatedTokens)} tokens · ${seconds(record.durationSeconds)}${rate ? ` · ${fr.format(rate)} tokens/s` : ""}${record.result.stopReason === "length" ? " · limite" : record.result.stopReason === "cancelled" ? " · interrompu" : ""}`));
    }));
    if (!engineView.records.length) e.list.replaceChildren(h("li", { class: "dim" }, "Aucune requête enregistrée."));
}

function paintCache(request) {
    const e = engineView.elements;
    const tiers = request?.tiers;
    e.tierText.textContent = tiers && tiers.vram + tiers.ram + tiers.ssd > 0
        ? `Experts lus : ${gio(tiers.vram)} en VRAM · ${gio(tiers.ram)} en RAM · ${gio(tiers.ssd)} sur le SSD` + (tiers.seconds > 0 ? ` (${fr.format(tiers.ssd / tiers.seconds / 1e9)} Go/s)` : "")
        : "";
    const samples = request?.samples ?? [];
    const last = samples.at(-1);
    const reads = last ? last.hits + last.misses : 0;
    if (!reads) {
        e.cache.replaceChildren();
        e.cacheText.textContent = request ? "Pas de lecture d'experts en VRAM pour cette requête (moteur sur processeur, ou modèle simulé)." : "–";
        return;
    }
    const width = 300, height = 60, end = Math.max(1e-9, last.t);
    const points = samples.filter(s => s.hits + s.misses > 0).map(s => `${(s.t / end * width).toFixed(1)},${(height - 2 - s.hits / (s.hits + s.misses) * (height - 4)).toFixed(1)}`).join(" ");
    e.cache.replaceChildren(svg("svg", { viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none", role: "img", "aria-label": `Part des experts servis par le cache en VRAM au cours de la requête : ${fr0.format(last.hits / reads * 100)} % à la fin` },
        svg("line", { x1: 0, x2: width, y1: 2, y2: 2, class: "grid" }), svg("line", { x1: 0, x2: width, y1: height - 2, y2: height - 2, class: "grid" }), svg("polyline", { points, class: "line" })));
    e.cacheText.textContent = `${fr0.format(last.hits / reads * 100)} % des lectures d'experts servies par le cache (${fr0.format(last.hits)} sur ${fr0.format(reads)}), cumul au fil de la requête.`;
}

// --- Tools: the calls the model makes ------------------------------------------------------------------------------------

const toolStates = { requested: "demandé", waiting: "à approuver", approved: "approuvé", running: "en cours", done: "terminé", failed: "échec", refused: "refusé", streaming: "en cours d'écriture" };
const tools = { calls: [], elements: null, builtins: null };
const builtinsKey = "localmind.builtinTools";
const decided = new Set();   // the calls the events of this page have seen decided, known here or not

/** Whether the conversation offers the functions LocalMind runs itself: the user's choice, else yes when a folder was given. */
export function offersBuiltins() {
    const chosen = localStorage.getItem(builtinsKey);
    return !!tools.builtins?.enabled && (chosen === null ? !!tools.builtins.directory : chosen === "true");
}

/** The user's decision on a call that waits; what runs is the services' copy of it. */
export async function decide(callId, approve) {
    const call = tools.calls.find(c => c.callId === callId);
    if (call) { call.state = approve ? "approved" : call.state; call.waiting = false; paintTools(); }
    try { await service(approve ? "runTool" : "refuseTool", { callId }); }
    catch (error) {
        // The call may still wait: its buttons come back unless a result says otherwise.
        if (call && call.result == null) { Object.assign(call, { state: "waiting", waiting: true }); paintTools(); }
        alert(`Décision impossible : ${error.message}`);
    }
}

/** The calls that waited before this window was opened, and what LocalMind can run. */
export async function loadTools() {
    try {
        tools.builtins = await service("builtinTools");
        for (const waiting of (await service("pendingTools")).calls) {
            if (decided.has(waiting.callId)) continue;   // another window decided it since the list was made
            let call = tools.calls.find(c => c.callId === waiting.callId);
            if (!call) tools.calls.push(call = { ...waiting, seen: Date.now(), result: null });
            Object.assign(call, { state: "waiting", waiting: true });
        }
    } catch (error) { console.error(error); }
    paintBuiltins();
    paintTools();
}
// Kept in the storage of the page, which the windows of the interface share: a detached panel edits what the conversation sends.
const toolsKey = "localmind.tools";
const sampleTools = JSON.stringify([{ type: "function", function: { name: "get_weather", description: "Météo d'une ville", parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } } }], null, 2);

/** The functions offered to the model, as the text area holds them: null for none, or an Error to show. */
export function offeredTools() {
    const text = (localStorage.getItem(toolsKey) ?? "").trim();
    if (!text) return null;
    const parsed = JSON.parse(text);
    if (!Array.isArray(parsed)) throw new Error("les outils forment une liste JSON");
    return parsed;
}

definePanel({
    id: "tools",
    title: "Outils",
    build() {
        const e = tools.elements = {
            definition: h("textarea", { rows: 6, spellcheck: "false", "aria-label": "Outils proposés au modèle, en JSON", oninput: event => localStorage.setItem(toolsKey, event.target.value), placeholder: "[ { \"type\": \"function\", \"function\": { \"name\": …, \"parameters\": … } } ]" }),
            list: h("ol", { class: "calls", "aria-label": "Appels d'outils" }),
            builtins: h("input", { type: "checkbox", id: "builtin-tools", onchange: event => localStorage.setItem(builtinsKey, event.target.checked) }),
            folder: h("p", { class: "dim" }, ""),
        };
        e.definition.value = localStorage.getItem(toolsKey) ?? "";
        const example = h("button", { type: "button", onclick: () => { e.definition.value = sampleTools; localStorage.setItem(toolsKey, sampleTools); } }, "Exemple");
        const box = h("div", { class: "panel-body" },
            h("label", { class: "builtins", for: "builtin-tools" }, e.builtins, " Outils de LocalMind (lecture seule, chaque appel à approuver)"), e.folder,
            h("details", {}, h("summary", {}, "Vos fonctions"), h("p", { class: "dim" }, "Liste de fonctions au format de l'API OpenAI. Elles sont envoyées avec chaque message de la conversation. LocalMind affiche leurs appels ; il ne les exécute pas."), e.definition, example),
            e.list);
        paintBuiltins();
        paintTools();
        return box;
    },
    onEvent(event) {
        if (event.type === "tool_state" || event.type === "tool_result") decided.add(event.callId);
        if (event.type === "tool_call") {
            let call = tools.calls.find(c => c.callId === event.callId);
            if (!call) tools.calls.push(call = { callId: event.callId, requestId: event.requestId, seen: Date.now(), result: null });
            Object.assign(call, { name: event.name, arguments: event.arguments, complete: event.complete, state: event.complete ? event.state : "streaming", error: event.error });
            if (event.complete) call.completedAt = Date.now();
            if (tools.calls.length > 200) tools.calls.shift();
        } else if (event.type === "tool_approval") {
            for (const asked of event.calls) {
                const call = tools.calls.find(c => c.callId === asked.callId);
                if (call) Object.assign(call, { state: "waiting", waiting: true });
                else tools.calls.push({ ...asked, requestId: event.requestId, seen: Date.now(), result: null, state: "waiting", waiting: true });
            }
        } else if (event.type === "tool_state") {
            const call = tools.calls.find(c => c.callId === event.callId);
            if (call) Object.assign(call, { state: event.state, waiting: false });
        } else if (event.type === "tool_result") {
            const call = tools.calls.find(c => c.callId === event.callId);
            // The first result stands: the next request brings it back, cut shorter.
            if (!call || call.result != null) return;
            Object.assign(call, { result: event.content, truncated: event.truncated, waiting: false, state: event.state ?? (call.state === "failed" ? "failed" : "done"),
                duration: event.duration ?? (Date.now() - (call.completedAt ?? call.seen)) / 1000 });
        } else return;
        paintTools();
    },
    save: () => ({ calls: tools.calls, decided: [...decided] }),
    restore(state) {
        for (const id of state.decided) decided.add(id);
        // loadTools() may have listed the calls that wait before this came.
        tools.calls = [...state.calls, ...tools.calls.filter(c => !decided.has(c.callId) && !state.calls.some(s => s.callId === c.callId))];
        paintTools();
    },
});

function paintBuiltins() {
    const e = tools.elements, b = tools.builtins;
    if (!e) return;
    e.builtins.disabled = !b?.enabled;
    e.builtins.checked = offersBuiltins();
    e.folder.textContent = !b ? "" : !b.enabled ? "Désactivés : le serveur écoute au-delà de cette machine." : b.directory ? `Date, et lecture du dossier ${visible(b.directory)}` : "Date seulement : lancez LocalMind avec --tools-dir pour donner un dossier à lire.";
}

/** The two buttons of a call that waits. */
export const approval = callId => h("div", { class: "approval" },
    h("button", { type: "button", class: "primary", onclick: () => decide(callId, true) }, "Approuver"),
    h("button", { type: "button", onclick: () => decide(callId, false) }, "Refuser"));

function paintTools() {
    const e = tools.elements;
    if (!e) return;
    if (!tools.calls.length) { e.list.replaceChildren(h("li", { class: "dim" }, "Aucun appel pour l'instant. Proposez des outils au modèle, puis posez-lui une question qui en demande un.")); return; }
    e.list.replaceChildren(...[...tools.calls].reverse().map(call => h("li", { class: `call ${call.state}` },
        h("div", { class: "call-head" }, h("b", { class: "call-name" }, call.name || "…"), h("span", { class: "pill" }, toolStates[call.state] ?? call.state),
            call.duration != null ? h("span", { class: "dim" }, seconds(call.duration)) : null),
        h("code", { class: "args" }, call.arguments ? visible(call.arguments) : "(arguments à venir)"),
        call.waiting ? approval(call.callId) : null,
        call.error ? h("p", { class: "warning" }, `Échec : ${call.error}`) : null,
        call.result != null ? h("pre", { class: "result", "aria-label": "Résultat" }, call.result + (call.truncated ? "\n[tronqué]" : "")) : null)));
}
