// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-24
//
// LocalMind — ui
// Role: The latent views of the model panel: the cloud of the tokens, from the hidden states after a layer, and what the head of the model would read of one of them after each layer.
// Thread: browser main thread | Alloc: heap
// LLM: They show text of the conversation: nothing is asked before their own switch is on, and nothing is kept outside this page (ADR 0008, 0095)

import { fr, fr0, h, visible } from "/dom.js";
import { askServices } from "/panels.js";

const onKey = "localmind.model.latent";   // shared by the windows of the interface, as the switch of the panel

const view = {
    elements: null, panel: null,
    shown: null,          // { token, last, layers, opened } of the panel, without a token before the first one; null when the panel is off or hidden
    layer: null,          // from 0, or null: the last one
    cloud: null,          // { state, opened, serial, layer, capacity, share, positions, x, y, words }
    cloudTimer: 0, askingCloud: false,
    reading: null,        // { position, opened, layers } or { position, opened, message }
    readingTimer: 0, wanted: "",
    closings: 0,          // an answer asked before the last one is dropped
    table: null,          // the places as text, in the table of the panel
};

const on = () => localStorage.getItem(onKey) === "true";
const layerShown = () => Math.max(0, Math.min(view.layer ?? Infinity, view.shown.layers - 1));
const percent = share => share > 0 && share < 0.001 ? "< 0,1 %" : `${fr.format(share * 100)} %`;

/** The text of a token as it can be read in a cell: its first space is left out, one that is only spaces shows them. */
const wordOf = text => /^\s*$/.test(text) ? text.replace(/\n/g, "↵").replace(/\s/g, "␣") || "∅" : visible(text.replace(/^ /, "").replace(/\n/g, "↵"));

/** Text that may read from right to left, kept from moving what surrounds it. */
const isolated = text => `\u2068${text}\u2069`;

export const save = () => ({ layer: view.layer });
export function restore(state) { view.layer = state?.layer ?? null; }

/** The switch, to put beside that of the panel, and the section, to put with its drawings. */
export function build(panel) {
    view.panel = panel;
    const e = view.elements = {
        on: h("input", { type: "checkbox", id: "latent-on", onchange: event => { localStorage.setItem(onKey, event.target.checked); view.panel.repaint(); } }),
        note: h("p", { class: "dim small", role: "status" }),
        views: h("div", { class: "latent", hidden: true }),
        layer: h("input", { type: "range", min: 1, step: 1, "aria-label": "Couche du nuage", oninput: event => { view.layer = Number(event.target.value) >= view.shown.layers ? null : Number(event.target.value) - 1; paint(); follow(); } }),
        layerText: h("output", { class: "token-text" }),
        cloud: h("div", { class: "cloud" }),
        share: h("p", { class: "dim small" }),
        reading: h("div", { class: "reading", tabindex: 0, role: "region", "aria-label": "Lecture par la tête du modèle après chaque couche" }),
    };
    e.on.checked = on();
    e.views.append(
        h("figure", {}, h("figcaption", {}, "Nuage des tokens gardés"), h("div", { class: "model-bar" }, h("label", { class: "inline" }, "Après la couche ", e.layer), e.layerText), e.cloud,
            h("div", { class: "legend" }, h("span", {}, h("i", { class: "sw ramp" }), "du plus ancien au plus récent"), h("span", {}, h("i", { class: "sw ringed" }), "token choisi")), e.share),
        h("figure", {}, h("figcaption", {}, "Ce que la tête du modèle lirait après chaque couche"), e.reading));
    new ResizeObserver(() => { if (view.shown?.token && on()) paintCloud(); }).observe(e.cloud);
    addEventListener("storage", event => { if (event.key === onKey) { e.on.checked = on(); view.panel.repaint(); } });
    e.toggle = h("label", { class: "inline", for: "latent-on", title: "Les états cachés permettent de retrouver le texte : ils restent en mémoire, et sont oubliés quand cette vue est fermée" }, e.on, " Montrer aussi l'espace latent, avec le texte des tokens");
    e.section = h("div", { class: "latent-section" }, h("h4", {}, "Espace latent"), e.note, e.views);
    return { toggle: e.toggle, section: e.section };
}

/** What the panel shows now; null: nothing, and nothing is asked for. */
export function show(shown) {
    view.shown = shown;
    if (!view.elements) return;
    view.elements.on.checked = on();
    view.elements.toggle.hidden = !shown;
    view.elements.section.hidden = !on();
    paint();
    follow();
}

// --- What the services say ---------------------------------------------------------------------------------------------

/** Nobody looks any more: no text of the conversation stays in the page. An answer on its way is not kept either. */
function forget() {
    const e = view.elements;
    clearTimeout(view.cloudTimer);
    clearTimeout(view.readingTimer);
    view.cloudTimer = 0;
    view.wanted = "";
    view.cloud = view.reading = null;
    ++view.closings;
    for (const element of [e.cloud, e.share, e.reading]) element.replaceChildren();
    view.panel.hideTip();
    view.table?.remove();
    view.table = null;
}

/** Asks for what is missing: the cloud every second, which keeps the states alive, and the reading of the token once it is settled. */
function follow() {
    if (!view.shown || !on()) { forget(); return; }
    if (view.cloud?.layer !== layerShown() || view.cloud?.opened !== view.shown.opened || !view.cloudTimer) { clearTimeout(view.cloudTimer); askCloud(); }
    if (!view.shown.token) return;
    const wanted = `${view.shown.opened} ${view.shown.token.position}`;
    if (view.wanted === wanted) return;
    view.wanted = wanted;
    // While an answer is written its last token changes all the time: the head is only read once it stays, not to slow the answer.
    clearTimeout(view.readingTimer);
    view.readingTimer = setTimeout(askReading, view.shown.last ? 1000 : 120);
}

async function askCloud() {
    if (view.askingCloud) return;
    view.askingCloud = true;
    const layer = layerShown(), known = view.cloud?.layer === layer ? view.cloud : null, closings = view.closings;
    try {
        await webFront.ready;
        const [state, opened, serial, same, capacity, share, positions, x, y, words] = await webFront.cppFunction("lm.modelCloud")(layer, known?.opened ?? 0, known?.serial ?? 0);
        const closed = view.closings !== closings;   // meanwhile, and maybe opened again
        const before = view.cloud?.positions.length ?? 0;
        if (!closed) view.cloud = same ? { ...view.cloud, state, capacity } : { state, opened, serial, layer, capacity, share, positions, x, y, words: JSON.parse(words) };
        if (!closed && !same) {
            paint();
            if (!before && positions.length && view.reading?.message) { view.wanted = ""; follow(); }   // the states the reading lacked are there
        }
    } catch (error) { console.error(error); }
    view.askingCloud = false;
    clearTimeout(view.cloudTimer);
    view.cloudTimer = view.shown && on() ? setTimeout(askCloud, view.cloud?.layer === layerShown() ? 1000 : 0) : 0;
}

async function askReading() {
    if (!view.shown?.token || !on()) return;
    const { opened, token: { position } } = view.shown, { wanted, closings } = view;
    let answer;
    try { answer = await askServices("modelReading", { opened, position }); }
    catch (error) { answer = { error: error.message }; }
    if (view.wanted !== wanted || view.closings !== closings) return;   // another token was chosen meanwhile, or the view closed
    if (answer.busy) view.readingTimer = setTimeout(askReading, 1000);
    view.reading = { position, opened, layers: answer.layers, message: answer.layers ? "" : answer.busy ? "Le modèle est occupé : la lecture suivra."
        : answer.gone ? `L'état de ce token n'est pas gardé : seuls le sont les ${fr0.format(view.cloud?.capacity ?? 0)} derniers lus depuis que cette vue est ouverte.` : `Lecture impossible : ${answer.error ?? "réponse inattendue"}` };
    paintReading();
}

// --- Drawing -------------------------------------------------------------------------------------------------------------

function paint() {
    const e = view.elements;
    if (!e || !view.shown?.token) return;
    const points = view.cloud?.opened === view.shown.opened ? view.cloud.positions.length : 0;
    e.note.textContent = view.cloud?.state === "unsupported" ? "Les états de ce modèle ne peuvent pas être lus." : points ? "" : "Les états sont gardés à partir du prochain token.";
    e.note.hidden = !e.note.textContent;
    e.views.hidden = !on() || !points;
    if (e.views.hidden) return;
    e.layer.max = view.shown.layers;
    e.layer.value = layerShown() + 1;
    e.layerText.textContent = `${layerShown() + 1}${view.layer === null ? ", la dernière" : ""}`;
    paintCloud();
    paintReading();
}

const SVG = "http://www.w3.org/2000/svg";
const svg = (tag, attributes = {}, ...children) => {
    const element = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    element.append(...children);
    return element;
};

function paintCloud() {
    const e = view.elements, cloud = view.cloud, width = Math.floor(e.cloud.clientWidth), height = Math.round(Math.min(420, Math.max(220, width * 0.8)));
    if (!cloud?.positions.length || !width) return;
    // The same scale on both axes: a distance means the same in every direction.
    const range = values => { let low = Infinity, high = -Infinity; for (const v of values) { low = Math.min(low, v); high = Math.max(high, v); } return [low, high]; };
    const [left, right] = range(cloud.x), [low, high] = range(cloud.y), pad = 16, foot = 16;
    const scale = Math.min((width - 2 * pad) / Math.max(right - left, 1e-9), (height - 2 * pad - foot) / Math.max(high - low, 1e-9), 1e9);
    const px = i => width / 2 + (cloud.x[i] - (left + right) / 2) * scale, py = i => (height - foot) / 2 - (cloud.y[i] - (low + high) / 2) * scale;
    const chosen = cloud.positions.indexOf(view.shown.token.position), count = cloud.positions.length;
    const dots = Array.from(cloud.positions, (_, i) => svg("circle", { cx: px(i).toFixed(1), cy: py(i).toFixed(1), r: 4, "fill-opacity": (0.3 + 0.55 * (count > 1 ? i / (count - 1) : 1)).toFixed(2) }));
    const drawing = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img",
        "aria-label": `${count} tokens après la couche ${cloud.layer + 1}, dans le plan de leurs deux premières composantes principales, qui montre ${percent(cloud.share)} de leur variance. Leurs places sont dans « Valeurs de ce token ».` }, ...dots);
    if (chosen >= 0) {
        const atRight = px(chosen) > width * 0.7;
        drawing.append(svg("circle", { class: "ring", cx: px(chosen), cy: py(chosen), r: 7 }),
            svg("text", { class: "name", x: px(chosen) + (atRight ? -11 : 11), y: py(chosen) + 4, "text-anchor": atRight ? "end" : "start" }, wordOf(cloud.words[chosen])));
    }
    drawing.append(svg("text", { class: "tick", x: width - 4, y: height - 4, "text-anchor": "end" }, "1re composante →"), svg("text", { class: "tick", x: 4, y: 10 }, "↑ 2e composante"));
    const nearest = event => {
        const box = drawing.getBoundingClientRect(), at = [event.clientX - box.left, event.clientY - box.top];
        let best = -1, away = 14;
        for (let i = 0; i < count; ++i) { const d = Math.hypot(px(i) - at[0], py(i) - at[1]); if (d <= away) [best, away] = [i, d]; }
        return best;
    };
    drawing.addEventListener("pointermove", event => {
        const i = nearest(event);
        drawing.style.cursor = i >= 0 ? "pointer" : "";
        if (i < 0) view.panel.hideTip();
        else view.panel.tip(event, [`« ${isolated(wordOf(cloud.words[i]))} »`, `token n° ${fr0.format(cloud.positions[i] + 1)}`]);
    });
    drawing.addEventListener("pointerleave", () => view.panel.hideTip());
    drawing.addEventListener("click", event => { const i = nearest(event); if (i >= 0) view.panel.choose(cloud.positions[i]); });
    e.cloud.replaceChildren(drawing);
    e.cloud.classList.toggle("waiting", cloud.layer !== layerShown());   // still the one of another layer
    e.share.textContent = `${fr0.format(count)} tokens. Ce plan montre ${percent(cloud.share)} de ce qui distingue leurs états : deux points proches ici peuvent être loin ailleurs.`;
}

function paintReading() {
    const e = view.elements, reading = view.reading, { token, opened } = view.shown ?? {};
    if (!token || !on()) return;
    if (reading?.position !== token.position || reading?.opened !== opened) { if (!view.shown.last || !reading) e.reading.replaceChildren(h("p", { class: "dim small" }, "Lecture en cours…")); return; }
    if (!reading.layers) { e.reading.replaceChildren(h("p", { class: "dim small" }, reading.message)); return; }
    const at = view.cloud?.positions.indexOf(token.position) ?? -1, final = reading.layers.at(-1)[0]?.text;
    const row = (guesses, l) => h("tr", { class: l === layerShown() ? "chosen" : "" }, h("th", { scope: "row" }, l + 1), ...guesses.map(({ text, probability }) => {
        const cell = h("td", { class: text === final ? "final" : "", title: JSON.stringify(text) }, h("bdi", { class: "word" }, wordOf(text)), h("span", { class: "dim" }, ` ${percent(probability)}`));
        cell.style.setProperty("--sure", `${Math.round(probability * 30)}%`);
        return cell;
    }));
    e.reading.replaceChildren(h("table", { class: "model-table lens" },
        h("caption", { class: "dim small" }, `Token suivant le plus probable après « ${at >= 0 ? isolated(wordOf(view.cloud.words[at])) : "…"} » (n° ${fr0.format(token.position + 1)}), si le modèle s'arrêtait à cette couche. Souligné : ce qu'il trouve le plus probable à la fin.`),
        h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Couche"), ...reading.layers[0].map((_, k) => h("th", { scope: "col" }, k === 0 ? "1er choix" : `${k + 1}e`)))),
        h("tbody", {}, ...reading.layers.map(row).reverse())));
}

/** The places of the tokens in the cloud, as text. */
export function tables() {
    const cloud = view.cloud;
    if (!view.shown?.token || !on() || !cloud?.positions.length || cloud.opened !== view.shown.opened) return [];
    view.table = h("table", { class: "model-table" }, h("caption", { class: "dim small" }, `Place de chaque token dans le nuage, après la couche ${cloud.layer + 1}`),
        h("thead", {}, h("tr", {}, ...["Token", "Texte", "1re composante", "2e composante"].map(t => h("th", { scope: "col" }, t)))),
        h("tbody", {}, ...Array.from(cloud.positions, (position, i) => h("tr", {}, h("th", { scope: "row" }, fr0.format(position + 1)), h("td", {}, h("bdi", {}, wordOf(cloud.words[i]))), h("td", { class: "num" }, fr.format(cloud.x[i])), h("td", { class: "num" }, fr.format(cloud.y[i]))))));
    return [view.table];
}
