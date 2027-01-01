// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — ui
// Role: Interface: talks to the C++ services through one asynchronous call (lm.call) whose result comes back as an event, and receives the telemetry stream.
// Thread: browser main thread | Alloc: heap
// LLM: No dependency, no build step: the folder is embedded in the executable; the calls follow Api.cpp


import { $, fr, fr0, css, h, visible } from "/dom.js";
import { approval, askState, connect, decide, loadTools, mountPanels, offeredTools, offersBuiltins, onRelay, publish } from "/panels.js";
import { attachedImages, clearImages, mountAttachments, offerImages, preparingImages } from "/attachments.js";
import { createMachineView, loadIcons } from "/machine.js";
import { createSettingsPanel } from "/settings.js";
import { createBenchmarkPanel } from "/benchmark.js";
import { createLab } from "/lab.js";
import { findWindows } from "/windows.js";
import "/model.js";   // defines its panel

const GiB = 2 ** 30;
const gio = bytes => `${fr.format(bytes / GiB)} Gio`;
const rate = bytes => bytes >= 1e9 ? `${fr.format(bytes / 1e9)} Go/s` : bytes >= 1e6 ? `${fr.format(bytes / 1e6)} Mo/s` : `${fr0.format(bytes / 1e3)} ko/s`;

// --- Bridge --------------------------------------------------------------------------------------------------------

const pending = new Map();
const pageKey = Math.random().toString(36).slice(2);
let sequence = 0;

function call(method, args = {}) {
    const id = `${pageKey}-${++sequence}`;
    return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        webFront.cppFunction("lm.call")(id, method, JSON.stringify(args)).catch(error => {
            pending.delete(id);
            reject(error);
        });
    });
}

globalThis.lmui = {
    onResult(id, json) {
        const waiting = pending.get(id);
        if (!waiting) return;   // a result for another page
        pending.delete(id);
        const result = JSON.parse(json);
        if (result && result.error) waiting.reject(new Error(result.error));
        else waiting.resolve(result);
    },
    onGeneration(json, serial) {
        try { onGeneration(JSON.parse(json), Number(serial)); } catch (error) { console.error(error); }
    },
    onRelay(json) {
        try { onRelay(JSON.parse(json)); } catch (error) { console.error(error); }
    },
    onTelemetry(json) {
        try { onTelemetry(JSON.parse(json)); } catch (error) { console.error(error); }
    },
};

// --- Machine -------------------------------------------------------------------------------------------------------

let hardware = null;
const machineView = createMachineView($("machine-view"));

function renderHardware() {
    const { inventory } = hardware;
    $("version").textContent = `v${hardware.version}`;
    $("host").textContent = `${inventory.hostName} · ${inventory.os}${inventory.kernel ? " · " + inventory.kernel : ""}`;
    machineView.setHardware(hardware);
    lab.hardware(hardware);
}

function onTelemetry(document_) {
    const sample = document_.sample;
    $("link").textContent = "en direct"; $("link").className = "pill ok";
    machineView.setSample(sample);
    lab.sample(sample);

    const progress = $("bench-progress");
    if (document_.bench) {
        progress.hidden = false;
        progress.children[0].style.width = `${100 * document_.bench.fraction}%`;
        progress.children[1].textContent = benchStages[document_.bench.stage] ?? document_.bench.stage;
    } else progress.hidden = true;
    benchmarkPanel.progress(document_.benchmark ?? null);
    lab.progress(document_.benchmark ?? null, document_.bench ?? null);
    lab.downloads(document_.downloads ?? []);
    renderDownloads(document_.downloads ?? []);
    renderEngine(document_.engine ?? {});
}

const benchStages = {
    "memory: one thread": "Mémoire : copie sur un cœur", "memory: all cores": "Mémoire : copie sur tous les cœurs",
    "pcie: host to device": "PCIe : hôte vers GPU", "pcie: device to host": "PCIe : GPU vers hôte",
    "disk: writing a scratch file": "SSD : écriture d'un fichier d'essai", "disk: sequential read": "SSD : lecture séquentielle",
    "disk: parallel expert-sized reads": "SSD : lectures parallèles de la taille d'un expert",
};

$("bench").addEventListener("click", async () => {
    $("bench").disabled = true;
    try {
        const result = await call("bench");
        hardware.benchmarks = result.benchmarks;
        hardware.machine = result.machine;
        machineView.setHardware(hardware);
        if (selected) select(selected);
        refreshLocal();
    } catch (error) { alert(`Mesure impossible : ${error.message}`); }
    $("bench").disabled = false;
});

const settingsPanel = createSettingsPanel($("settings-panel"), call, {
    models: () => localNames,
    loaded: () => loadedName,
    reload: async name => { try { await call("load", { repository: name }); forget(); } catch (error) { alert(`Chargement impossible : ${error.message}`); } },
});

const benchmarkPanel = createBenchmarkPanel($("benchmark-panel"), call, { models: () => localNames, loaded: () => loadedName, changed: () => { settingsPanel.update(); lab.refresh(); } });

// --- The two views: the benchmark mode, which a launch without options opens on, and everything else ---------------

const lab = createLab($("lab"), call, {
    models: () => loadedName && !localNames.includes(loadedName) ? [loadedName, ...localNames] : localNames, loaded: () => loadedName,
    changed: () => { settingsPanel.update(); benchmarkPanel.update(); },
    converse: (id, reload) => { show("full"); if (loadedName === id && !reload) $("chat").scrollIntoView(); else loadModel(id); },
    details: () => { show("full"); $("benchmark").scrollIntoView(); },
});
let searched = false;
function show(view) {
    document.body.dataset.view = view;
    for (const name of ["lab", "full"]) $(`view-${name}`).setAttribute("aria-pressed", String(name === view));
    if (view === "full" && !searched) { searched = true; search(); }   // the hub is asked once its list is on the screen
}
$("view-lab").addEventListener("click", () => { show("lab"); lab.refresh(); scrollTo(0, 0); });
$("view-full").addEventListener("click", () => { show("full"); scrollTo(0, 0); });

// --- Models --------------------------------------------------------------------------------------------------------

// The names of repositories and of quantisations do not depend on the case (":q4_k_m" and ":Q4_K_M" are one model).
const sameModel = (a, b) => String(a).toLowerCase() === String(b).toLowerCase();
const verdicts = { fluent: "fluide", usable: "utilisable", slow: "lent", impractical: "impraticable" };
let selected = null, downloads = [], localNames = [], settings = { contextTokens: 32768, contextTouched: false, drafter: true, vision: false };

function modelItem(id, meta, verdict) {
    return h("li", { class: `item${id === selected ? " selected" : ""}`, onclick: () => select(id), "data-id": id },
        h("div", { class: "id" }, id), h("div", { class: "meta" }, ...meta, verdict ? h("span", { class: `badge ${verdict}` }, verdicts[verdict]) : null));
}

async function refreshLocal() {
    try {
        const models = await call("local", settings);
        localNames = models.filter(m => m.info.complete && m.info.architecture.engineSupported).map(m => m.info.repository);
        settingsPanel.update();
        benchmarkPanel.update();
        lab.update();
        $("local-list").replaceChildren(...(models.length ? models.map(m => modelItem(m.info.repository,
            [h("span", {}, m.info.architecture.family), h("span", {}, m.info.complete ? gio(m.info.weights.totalBytes) : "copie incomplète"),
             m.info.complete ? h("span", {}, `≈ ${fr.format(m.plan.tokensPerSecond)} tokens/s`) : null], m.info.complete ? m.plan.verdict : null)) : [h("li", { class: "dim" }, "Aucun modèle Mistral sur cette machine.")]));
    } catch (error) { $("local-list").replaceChildren(h("li", { class: "error" }, error.message)); }
}

async function search() {
    $("remote-list").replaceChildren(h("li", { class: "dim" }, "recherche…"));
    try {
        const models = await call("search", { query: $("query").value.trim(), author: $("author").value.trim() });
        $("remote-list").replaceChildren(...(models.length ? models.map(m => modelItem(m.id,
            [h("span", {}, `${fr0.format(m.downloads)} téléchargements`), h("span", {}, (m.createdAt || "").slice(0, 10)), m.gated ? h("span", { class: "badge slow" }, "accès restreint") : null]))
            : [h("li", { class: "dim" }, "Aucun résultat (ou pas de réseau).")]));
    } catch (error) { $("remote-list").replaceChildren(h("li", { class: "error" }, error.message)); }
}
$("search").addEventListener("submit", event => { event.preventDefault(); search(); });

const classColors = { trunk: "#ff8a3d", head: "#f2c14e", experts: "#4da3ff", embedding: "#3ecf8e", vision: "#9a7bff", drafter: "#ef5f9f", layers: "#4da3ff" };

function tierColumn(tier, title, plan, budget) {
    const items = plan.allocations.filter(a => a.tier === tier);
    const used = items.reduce((sum, a) => sum + a.bytes, 0);
    return h("div", { class: `tier ${tier}` },
        h("h5", {}, h("span", {}, title), h("span", {}, budget ? `${fr.format(used / GiB)} / ${fr.format(budget / GiB)} Gio` : gio(used))),
        h("div", { class: "fill" }, h("i", { style: `width:${budget ? Math.min(100, 100 * used / budget) : (used ? 100 : 0)}%` })),
        h("ul", {}, ...(items.length ? items.map(a => h("li", {}, h("b", {}, gio(a.bytes)), a.what, a.note ? h("small", {}, a.note) : null)) : [h("li", { class: "dim" }, "rien")])));
}

function planView(plan, machine) {
    return h("div", {},
        h("div", { class: "row" },
            h("div", { class: "speed" }, h("span", { class: "n" }, `≈ ${fr.format(plan.tokensPerSecond)}`), h("span", {}, "tokens/s estimés en génération")),
            h("span", { class: `badge ${plan.verdict}` }, verdicts[plan.verdict]),
            plan.drafter ? h("span", { class: "badge usable" }, "prédiction multi-tokens active") : null,
            plan.expertsVram + plan.expertsRam + plan.expertsSsd > 0
                ? h("span", { class: "dim" }, `lectures d'experts servies : ${fr0.format(100 * plan.hitVram)} % GPU · ${fr0.format(100 * plan.hitRam)} % RAM · ${fr0.format(100 * plan.hitSsd)} % SSD`) : null),
        h("div", { class: "tiers" },
            tierColumn("vram", machine.unified ? "GPU (mémoire unifiée)" : "VRAM", plan, machine.unified ? plan.ramBudget : plan.vramBudget),
            tierColumn("ram", "RAM", plan, machine.unified ? 0 : plan.ramBudget),
            tierColumn("ssd", "SSD", plan, 0)),
        plan.notes.length ? h("ul", { class: "notes" }, ...plan.notes.map(note => h("li", {}, note))) : null);
}

async function select(id) {
    selected = id;
    for (const item of document.querySelectorAll(".model-list .item")) item.classList.toggle("selected", item.dataset.id === id);
    const detail = $("detail");
    if (detail.dataset.id !== id) detail.replaceChildren(h("h2", {}, id), h("p", { class: "dim" }, "Lecture du dépôt (configuration et table des tenseurs, quelques Mo)…"));
    detail.dataset.id = id;
    let result;
    try { result = await call("inspect", { repository: id, ...settings }); }
    catch (error) { if (selected === id) detail.replaceChildren(h("h2", {}, id), h("p", { class: "error" }, error.message)); return; }
    if (selected !== id) return;
    const { info, plan, machine, presets } = result, a = info.architecture, w = info.weights;
    const parts = a.moeLayers
        ? [["Tronc", w.trunkBytes, classColors.trunk], ["Tête de sortie", w.headBytes, classColors.head], ["Experts routés", w.expertBytes, classColors.experts],
           ["Embeddings", w.embeddingBytes, classColors.embedding], ["Vision", w.visionBytes, classColors.vision], ["Tête MTP", w.drafterTrunkBytes + w.drafterExpertBytes, classColors.drafter]]
        : [["Couches", w.layerBytes, classColors.layers], ["Tête de sortie", w.headBytes, classColors.head], ["Embeddings", w.embeddingBytes, classColors.embedding],
           ["Vision", w.visionBytes, classColors.vision], ["Autres", w.trunkBytes, classColors.trunk]];
    const total = parts.reduce((sum, p) => sum + p[1], 0) || 1;
    const contextSteps = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576].filter(n => n <= Math.max(8192, a.contextLength || 32768));
    const download = downloads.find(d => sameModel(d.repository, id));

    detail.replaceChildren(
        h("h2", {}, id),
        h("p", { class: "dim" }, `${a.family}${a.description ? " — " + a.description : ""}`),
        h("div", { class: "chips" },
            w.parameterCount ? h("span", { class: "chip hot" }, `${fr.format(w.parameterCount / 1e9)} Md de paramètres`) : null,
            h("span", { class: "chip hot" }, gio(w.totalBytes)),
            a.contextLength ? h("span", { class: "chip" }, `contexte ${fr0.format(a.contextLength)} tokens`) : null,
            a.weightFormat ? h("span", { class: "chip" }, a.weightFormat) : null,
            a.multimodal ? h("span", { class: "chip" }, "texte + image") : null,
            a.drafter ? h("span", { class: "chip" }, `MTP ${a.drafterDepth} tokens`) : null,
            h("span", { class: "chip" }, w.exact ? `${fr0.format(info.tensorCount)} tenseurs lus` : "tailles estimées")),
        h("div", { class: "row", id: "download-row" }, downloadControls(id, result, download)),
        h("h4", {}, "Composition des poids"),
        h("div", { class: "stack" }, ...parts.filter(p => p[1] > 0).map(p => h("i", { style: `width:${100 * p[1] / total}%;background:${p[2]}`, title: `${p[0]} : ${gio(p[1])}` }))),
        h("div", { class: "keys" }, ...parts.filter(p => p[1] > 0).map(p => h("span", {}, h("b", { class: "sw", style: `background:${p[2]}` }), `${p[0]} ${gio(p[1])}`))),
        a.moeLayers ? h("p", { class: "dim", style: "margin-top:8px" },
            `${fr0.format(w.expertCount)} experts de ${fr.format(w.bytesPerExpert / 2 ** 20)} Mio ; chaque token n'en lit que ${a.moeLayers * a.expertsPerToken} (${a.expertsPerToken} par couche MoE) : c'est ce qui permet de les répartir entre VRAM, RAM et SSD.`) : null,
        h("h4", {}, `Placement sur cette machine — ${machine.gpuName || "CPU"}`),
        h("div", { class: "controls" },
            h("label", {}, "Contexte",
                h("input", { type: "range", min: 0, max: contextSteps.length - 1, value: Math.max(0, contextSteps.indexOf(settings.contextTokens)),
                             onchange: event => { settings.contextTokens = contextSteps[event.target.value]; settings.contextTouched = true; select(id); refreshLocal(); } }),
                h("b", {}, `${fr0.format(settings.contextTokens)} tokens`)),
            a.drafter ? h("label", {}, h("input", { type: "checkbox", checked: settings.drafter, onchange: event => { settings.drafter = event.target.checked; select(id); } }), "Prédiction multi-tokens (MTP)") : null,
            a.multimodal ? h("label", {}, h("input", { type: "checkbox", checked: settings.vision, onchange: event => { settings.vision = event.target.checked; select(id); } }), "Encodeur vision chargé") : null),
        planView(plan, machine),
        h("h4", {}, "Sur les machines de référence"),
        h("table", {},
            h("thead", {}, h("tr", {}, ...["Machine", "tokens/s estimés", "Experts GPU / RAM / SSD", "MTP", "Hypothèses"].map(t => h("th", {}, t)))),
            h("tbody", {}, ...presets.map(p => h("tr", {},
                h("td", {}, p.machine.name, " ", h("span", { class: `badge ${p.plan.verdict}` }, verdicts[p.plan.verdict])),
                h("td", { class: "num" }, `≈ ${fr.format(p.plan.tokensPerSecond)}`),
                h("td", { class: "num" }, a.moeLayers ? `${fr0.format(p.plan.expertsVram)} / ${fr0.format(p.plan.expertsRam)} / ${fr0.format(p.plan.expertsSsd)}` : "–"),
                h("td", {}, p.plan.drafter ? "oui" : "non"),
                h("td", { class: "dim" }, p.machine.assumptions))))),
        h("p", { class: "dim", style: "margin-top:8px;font-size:12px" },
            "Les vitesses sont des estimations à partir des débits (octets de poids lus par token sur chaque niveau) ; elles servent à comparer des configurations, pas à promettre un chiffre."));
}

function downloadControls(id, result, download) {
    if (result.localComplete)
        return [h("span", { class: "badge fluent" }, "présent sur cette machine"),
                result.info.architecture.engineSupported ? h("button", { class: "primary", onclick: () => loadModel(id) }, "Charger pour converser") : null,
                h("span", { class: "dim", style: "word-break:break-all" }, result.localDirectory)];
    if (download && (download.state === "running" || download.state === "queued")) {
        const fraction = download.bytesTotal ? download.bytesDone / download.bytesTotal : 0;
        return [h("div", { class: "progress", style: "flex:1;min-width:260px" }, h("i", { style: `width:${100 * fraction}%` }),
                    h("span", {}, `${gio(download.bytesDone)} / ${gio(download.bytesTotal)} · ${rate(download.bytesPerSecond)} · ${download.currentFile}`)),
                h("button", { onclick: () => call("cancel", { repository: id }) }, "Interrompre")];
    }
    // A repository of GGUF files holds several quantisations of one model: the one to run is part of its name ("dépôt:Q4_K_M").
    const quantisations = result.info.quantisations ?? [];
    if (quantisations.length && !id.includes(":"))
        return [h("span", { class: "dim" }, "Choisissez une quantification :"),
                ...quantisations.map(q => h("button", { onclick: () => select(`${id}:${q.name}`) }, `${q.name} · ${gio(q.bytes)}`))];
    if (quantisations.length && !result.info.architecture.engineSupported)
        return [h("span", { class: "error" }, result.info.architecture.supportNote)];
    const label = result.local || download?.state === "cancelled" || download?.state === "failed" ? "Reprendre le téléchargement" : `Télécharger (${gio(result.info.downloadBytes)})`;
    return [h("button", { class: "primary", onclick: async event => {
                event.target.disabled = true;
                try { await call("download", { repository: id }); } catch (error) { alert(error.message); event.target.disabled = false; }
            } }, label),
            download?.state === "failed" ? h("span", { class: "error" }, download.error) : null,
            download?.state === "done" ? h("span", { class: "badge fluent" }, "téléchargé") : null,
            h("span", { class: "dim" }, `vers ${hardware?.modelsDirectory ?? ""}`)];
}

let lastDownloadStates = "";
function renderDownloads(list) {
    downloads = list;
    const row = $("download-row");
    const current = list.find(d => sameModel(d.repository, selected));
    if (row && current && (current.state === "running" || current.state === "queued")) row.replaceChildren(...downloadControls(selected, { info: { downloadBytes: current.bytesTotal } }, current));
    const states = list.map(d => `${d.repository}:${d.state}`).join(",");
    if (states !== lastDownloadStates) {   // a download started, ended or failed: the lists and the detail changed
        const hadStates = lastDownloadStates !== "";
        lastDownloadStates = states;
        if (hadStates || list.some(d => d.state !== "running")) { refreshLocal(); if (selected) select(selected); }
    }
}

// --- Conversation --------------------------------------------------------------------------------------------------

let engineState = {}, conversation = [], currentAnswer = null, currentRequest = null, loadedName = null;

function renderEngine(state) {
    engineState = state;
    const loading = state.loading;
    $("load-progress").hidden = !loading;
    if (loading) {
        $("load-progress").children[0].style.width = `${100 * loading.fraction}%`;
        $("load-progress").children[1].textContent = "Chargement du modèle…";
    }
    $("engine-model").textContent = state.repository ? state.repository : "aucun modèle chargé";
    if ((state.repository ?? null) !== loadedName) { loadedName = state.repository ?? null; settingsPanel.update(); benchmarkPanel.update(); lab.update(); }
    $("unload").hidden = !state.repository;
    offerImages(!!state.description?.images && !!state.repository);
    $("send").disabled = !state.repository || state.generating || awaiting() || preparingImages();
    $("stop").hidden = !state.generating;
    const stats = state.stats;
    if (!stats) return;
    const speed = stats.generatedTokens > 1 ? stats.tokensPerSecond : 0;
    $("speed").textContent = speed ? fr.format(speed) : "–";
    $("prompt-speed").textContent = stats.promptSeconds ? `${fr.format(stats.promptTokensPerSecond)} tokens/s sur ${stats.promptTokens - stats.reusedTokens} tokens de prompt${stats.reusedTokens ? ` (${stats.reusedTokens} déjà lus)` : ""}` : "";
    const parts = [["Attention linéaire (GDP)", stats.linearAttentionSeconds, "#ff8a3d"], ["Attention sparse", stats.sparseAttentionSeconds, "#f2c14e"],
                   ["Experts routés", stats.routedExpertSeconds, "#4da3ff"], ["Experts partagés et FFN", stats.sharedExpertSeconds, "#3ecf8e"],
                   ["Tête de sortie", stats.headSeconds, "#9a7bff"], ["Résiduel", stats.residualSeconds, "#8b97aa"]];
    const total = parts.reduce((sum, p) => sum + p[1], 0);
    if (total > 0) {
        $("time-stack").replaceChildren(...parts.map(p => h("i", { style: `width:${100 * p[1] / total}%;background:${p[2]}`, title: `${p[0]} : ${fr.format(100 * p[1] / total)} %` })));
        $("time-keys").replaceChildren(...parts.map(p => h("span", {}, h("b", { class: "sw", style: `background:${p[2]}` }), `${p[0]} ${fr0.format(100 * p[1] / total)} %`)));
    }
    const tokens = stats.promptTokens + stats.generatedTokens;
    $("expert-stats").textContent = stats.expertReads
        ? `${fr0.format(stats.expertReads)} lectures d'experts · ${fr.format(stats.expertBytes / GiB / Math.max(1, tokens))} Gio d'experts lus par token` +
          (stats.distinctExperts ? ` · ${fr0.format(stats.distinctExperts)} experts distincts sollicités depuis le chargement` : "")
        : "";
    const tiers = [["VRAM", stats.expertBytesVram, "--vram"], ["RAM", stats.expertBytesRam, "--ram"], ["SSD", stats.expertBytesSsd, "--ssd"]];
    const read = tiers.reduce((sum, t) => sum + (t[1] || 0), 0);
    $("tier-box").hidden = !read;
    if (read) {
        $("tier-stack").replaceChildren(...tiers.map(t => h("i", { style: `width:${100 * t[1] / read}%;background:${css(t[2])}`, title: `${t[0]} : ${gio(t[1])}` })));
        $("tier-text").textContent = tiers.map(t => `${t[0]} ${gio(t[1])}`).join(" · ") +
            (stats.ssdReadSeconds > 0 ? ` · SSD lu à ${fr.format(stats.expertBytesSsd / stats.ssdReadSeconds / 1e9)} Go/s` : "") +
            (state.description && !state.description.expertArenaSlots ? " · fichiers projetés en mémoire : les lectures du SSD par le système ne sont pas comptées" : "");
    }
    const d = state.description;
    const gpuApi = { vulkan: "", cuda: " (CUDA)", hip: " (HIP)", metal: " (Metal)", d3d12: " (Direct3D 12)" }[d?.backend];   // undefined: the processor, or the scripted engine
    $("engine-backend").textContent = d ? (gpuApi !== undefined ? `GPU · ${d.device.replace(/\s*\(.*\)/, "")}${gpuApi} · ${gio(d.vramBytes)} en VRAM${d.deviceFallback ? ` · Vulkan à la place de l’API demandée : ${d.deviceFallback}` : ""}` : `CPU · ${d.threads} fils d'exécution`) : "";
    const served = stats.expertHits + stats.expertMisses;
    $("cache-box").hidden = !stats.cacheSlots;
    if (stats.cacheSlots) {
        $("cache-fill").style.width = `${100 * stats.cacheUsed / stats.cacheSlots}%`;
        $("cache-text").textContent = `${fr0.format(stats.cacheUsed)} / ${fr0.format(stats.cacheSlots)} emplacements` + (d?.expertsTotal ? ` (le modèle compte ${fr0.format(d.expertsTotal)} experts)` : "");
        $("hit-stack").replaceChildren(
            h("i", { style: `width:${served ? 100 * stats.expertHits / served : 0}%;background:${css("--vram")}` }),
            h("i", { style: `width:${served ? 100 * stats.expertMisses / served : 0}%;background:${css("--ram")}` }));
        $("hit-text").textContent = served
            ? `${fr.format(100 * stats.expertHits / served)} % des lectures servies par le GPU, le reste calculé par le CPU · ${fr0.format(stats.expertUploads)} experts envoyés au GPU (${gio(stats.expertUploadBytes)} par le lien PCIe)`
            : "";
    }
}

/** True while a call of the last answer waits for the user: the conversation cannot go on without its result. */
function awaiting() {
    return !!conversation.at(-1)?.toolCalls?.some(c => c.waiting && c.result == null);
}

const callStates = { done: "terminé", failed: "échec", refused: "refusé" };

function callView(call) {
    if (call.waiting && call.result == null)
        return h("div", { class: "note call-ask" }, h("div", {}, "Le modèle demande ", h("b", {}, call.name)), h("code", { class: "args" }, visible(call.arguments || "{}")), approval(call.id));
    return h("div", { class: "dim note" }, `Appel : ${call.name}${call.state ? ` (${callStates[call.state] ?? call.state})` : ""}`);
}

function renderConversation() {
    const box = $("messages");
    box.replaceChildren(...conversation.map(m => h("div", { class: `message ${m.role}` },
        h("div", { class: "who" }, m.role === "user" ? "Vous" : "Modèle"),
        m.reasoning ? h("details", { class: "reasoning", open: m.streaming && !m.content }, h("summary", {}, "Raisonnement"), h("div", {}, m.reasoning)) : null,
        m.shown ?? null,   // built once, so that the images are not decoded again at every token
        h("div", { class: "text" }, m.content || (m.streaming && !m.reasoning ? "…" : "")),
        ...(m.toolCalls ?? []).map(callView),
        m.note ? h("div", { class: "dim note" }, m.note) : null)));
    box.scrollTop = box.scrollHeight;
    updateSend();
}

function updateSend() {
    $("send").disabled = !engineState.repository || engineState.generating || !!currentAnswer || awaiting() || preparingImages();
}

/** The calls the approval events name are the ones the user decides on; a result may come from any window. */
function onToolEvent(event) {
    const calls = conversation.flatMap(m => m.toolCalls ?? []);
    if (event.type === "tool_approval") {
        for (const asked of event.calls) {
            const call = calls.find(c => c.id === asked.callId);
            if (call) call.waiting = true;
        }
    } else {
        // The first result stands: the next request brings it back, cut shorter. An echo has no state.
        const call = calls.find(c => c.id === event.callId);
        if (!call || call.result != null || !event.state) return;
        Object.assign(call, { result: event.content, state: event.state });
    }
    renderConversation();
    resume();
}

/** Gives the model the results once every call it waits for is decided. */
function resume() {
    const last = conversation.at(-1);
    if (currentAnswer || !last?.toolCalls?.some(c => c.waiting) || !last.toolCalls.every(c => c.result != null) || last.resumed) return;
    last.resumed = true;   // once: a continuation stopped before its first token leaves this message the last again
    generate();
}

/** Forgets the conversation; a call still waiting is refused, so that it never runs. */
function forget() {
    const waiting = conversation.flatMap(m => m.toolCalls ?? []).filter(c => c.waiting && c.result == null);
    conversation = [];
    clearImages();
    for (const call of waiting) decide(call.id, false);
    renderConversation();
}

function onGeneration(event, serial) {
    publish(event, serial);   // the panels follow every request, whoever made it
    if (event.type === "tool_approval" || event.type === "tool_result") onToolEvent(event);
    if (!currentAnswer || event.requestId !== currentRequest) return;
    if (event.type === "tool_call" && event.complete && event.state !== "failed") {   // kept in the conversation: the next request shows the model the call it made
        (currentAnswer.toolCalls ??= []).push({ id: event.callId, name: event.name, arguments: event.arguments });
        renderConversation();
    }
    if (event.type === "token" && !event.call) {   // the text of a call is shown by the tools panel, not as part of the answer
        if (event.reasoning) currentAnswer.reasoning += event.text;
        else currentAnswer.content += event.text;
        renderConversation();
    }
}

/** The conversation as the services read it. A call goes back to the model only with its result, which follows it. */
function chatMessages(history) {
    return history.flatMap(m => {
        const answered = (m.toolCalls ?? []).filter(c => c.result != null);
        // A message that shows images is the parts of the HTTP API: the images, then the question.
        const content = m.images ? [...m.images.map(url => ({ type: "image_url", image_url: { url } })), ...(m.content ? [{ type: "text", text: m.content }] : [])] : m.content;
        const message = { role: m.role, content, toolCalls: answered.length ? answered.map(({ id, name, arguments: args }) => ({ id, name, arguments: args })) : undefined };
        return [message, ...answered.map(c => ({ role: "tool", content: c.result, toolCallId: c.id }))];
    }).filter(m => m.content?.length || m.toolCalls);
}

function send() {
    const text = $("prompt").value.trim(), images = attachedImages();
    if ((!text && !images.length) || !engineState.repository || currentAnswer || awaiting() || preparingImages()) return;
    $("prompt").value = "";
    clearImages();
    const message = { role: "user", content: text };
    if (images.length) {
        message.images = images;
        message.shown = h("div", { class: "shown" }, images.map((url, i) => h("img", { src: url, alt: `Image jointe ${i + 1}` })));
    }
    conversation.push(message);
    generate();
}

async function generate() {
    currentAnswer = { role: "assistant", content: "", reasoning: "", streaming: true };
    const answer = currentAnswer, history = [...conversation];
    conversation.push(answer);
    renderConversation();
    currentRequest = `${pageKey}-chat-${++sequence}`;
    try {
        const messages = chatMessages(history);
        // The bridge drops the connection beyond 64 MiB: say why instead.
        if (JSON.stringify(messages).length > 60 * 1024 * 1024) throw new Error("trop d'images dans la conversation, effacez-la pour continuer");
        const stats = await call("chat", {
            requestId: currentRequest,
            messages,
            tools: offeredTools(),
            builtinTools: offersBuiltins(),
            maxTokens: Number($("max-tokens").value) || 512, temperature: Number($("temperature").value), reasoningEffort: $("effort").value,
        });
        answer.note = `${stats.generatedTokens} tokens · ${fr.format(stats.tokensPerSecond)} tokens/s` + (stats.draftedTokens ? ` · MTP : ${stats.acceptedTokens} propositions acceptées sur ${stats.draftedTokens}` : "") + (stats.stopReason === "length" ? " · limite de longueur atteinte" : stats.stopReason === "cancelled" ? " · interrompu" : "");
    } catch (error) { answer.note = `Erreur : ${error.message}`; }
    answer.streaming = false;
    if (!answer.content && !answer.reasoning && !answer.toolCalls?.length && !answer.note?.startsWith("Erreur")) conversation.splice(conversation.indexOf(answer), 1);
    currentAnswer = null;
    renderConversation();
    resume();   // the calls may have been decided while the answer was being written
}
$("chat-form").addEventListener("submit", event => { event.preventDefault(); send(); });
$("prompt").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); send(); } });
$("stop").addEventListener("click", () => call("stop").catch(() => {}));
$("unload").addEventListener("click", () => call("unload").catch(error => alert(error.message)));
$("clear").addEventListener("click", () => { if (!currentAnswer) forget(); });
$("temperature").addEventListener("input", event => { $("temperature-value").textContent = fr.format(Number(event.target.value)); });

async function loadModel(id) {
    try {
        document.getElementById("chat").scrollIntoView();
        // The context is sent only once chosen above: otherwise the settings panel and what was measured decide.
        await call("load", { repository: id, contextTokens: settings.contextTouched ? settings.contextTokens : undefined, drafter: settings.drafter ? undefined : false });   // unchecked forbids the drafter, checked leaves it to the plan
        forget();
    } catch (error) { alert(`Chargement impossible : ${error.message}`); }
}

// --- Start ---------------------------------------------------------------------------------------------------------

webFront.reconnect = true;
webFront.onConnectionChange?.(() => {
    if (webFront.connection !== "connected") { $("link").textContent = "déconnecté"; $("link").className = "pill bad"; }
});
connect(call, message => webFront.cppFunction("lm.relay")(JSON.stringify(message)).catch(console.error));
mountAttachments(document.querySelector("#chat .talk"), updateSend);
mountPanels($("panel-grid"));
findWindows();
loadTools();

try {
    await webFront.ready;
    askState();
    await loadIcons();
    hardware = await call("hardware");
    show(hardware.opensOn === "benchmark" && !new URLSearchParams(location.search).has("panel") ? "lab" : "full");
    renderHardware();
    refreshLocal();
} catch (error) {
    show("full");
    $("link").textContent = "erreur"; $("link").className = "pill bad";
    console.error(error);
}
