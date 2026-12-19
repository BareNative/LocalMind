// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — ui
// Role: Interface: talks to the C++ services through one asynchronous call (lm.call) whose result comes back as an event, and receives the telemetry stream.
// Thread: browser main thread | Alloc: heap
// LLM: No dependency, no build step: the folder is embedded in the executable; the calls follow Api.cpp


import { $, fr, fr0, css, h } from "/dom.js";
import { connect, mountPanels, offeredTools, publish } from "/panels.js";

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
    onGeneration(json) {
        try { onGeneration(JSON.parse(json)); } catch (error) { console.error(error); }
    },
    onTelemetry(json) {
        try { onTelemetry(JSON.parse(json)); } catch (error) { console.error(error); }
    },
};

// --- Sparklines ----------------------------------------------------------------------------------------------------

const histories = new Map();
function pushHistory(key, value, limit = 150) {
    let values = histories.get(key);
    if (!values) histories.set(key, values = []);
    values.push(value);
    if (values.length > limit) values.shift();
    return values;
}

function spark(canvas, series, { max = null, colors = [css("--ram")], unit = "" } = {}) {
    if (!canvas) return;
    const ratio = devicePixelRatio || 1, width = canvas.clientWidth, height = canvas.clientHeight;
    if (canvas.width !== width * ratio) { canvas.width = width * ratio; canvas.height = height * ratio; }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const top = max ?? Math.max(1e-9, ...series.flat()) * 1.15;
    context.strokeStyle = css("--line");
    context.lineWidth = 1;
    for (const y of [0.5, height / 2, height - 0.5]) { context.beginPath(); context.moveTo(0, y); context.lineTo(width, y); context.stroke(); }
    series.forEach((values, index) => {
        if (values.length < 2) return;
        const step = width / 149, start = width - (values.length - 1) * step;
        context.beginPath();
        values.forEach((value, i) => {
            const x = start + i * step, y = height - 2 - Math.min(1, value / top) * (height - 4);
            if (i === 0) context.moveTo(x, y); else context.lineTo(x, y);
        });
        context.strokeStyle = colors[index % colors.length];
        context.lineWidth = 1.8;
        context.stroke();
        context.lineTo(width, height); context.lineTo(start, height); context.closePath();
        context.globalAlpha = 0.12; context.fillStyle = colors[index % colors.length]; context.fill(); context.globalAlpha = 1;
    });
    if (max == null && unit) {
        context.fillStyle = css("--dim"); context.font = "11px system-ui"; context.textAlign = "right";
        context.fillText(`max ${unit(top / 1.15)}`, width - 4, 12);
    }
}

// --- Machine -------------------------------------------------------------------------------------------------------

let hardware = null;
const pcieGeneration = gts => gts >= 60 ? 6 : gts >= 30 ? 5 : gts >= 15 ? 4 : gts >= 7 ? 3 : gts >= 4 ? 2 : 1;
const linkText = (gts, width) => gts > 0 && width > 0 ? `PCIe ${pcieGeneration(gts)}.0 x${width}` : null;

function renderHardware() {
    const { inventory } = hardware;
    $("version").textContent = `v${hardware.version}`;
    $("host").textContent = `${inventory.hostName} · ${inventory.os}${inventory.kernel ? " · " + inventory.kernel : ""}`;
    $("cpu-name").textContent = inventory.cpu.name;
    $("cpu-features").replaceChildren(
        h("span", { class: "chip hot" }, `${inventory.cpu.physicalCores} cœurs / ${inventory.cpu.logicalCores} threads`),
        inventory.cpu.l3CacheBytes ? h("span", { class: "chip" }, `L3 ${fr0.format(inventory.cpu.l3CacheBytes / 2 ** 20)} Mio`) : null,
        ...inventory.cpu.features.map(feature => h("span", { class: "chip" }, feature)));
    $("ram-name").textContent = `${gio(inventory.memory.totalBytes)}${inventory.memory.unified ? " · mémoire unifiée CPU/GPU" : ""}`;

    $("gpu-cards").replaceChildren(...inventory.gpus.map((gpu, index) => h("article", { class: "card" },
        h("header", {}, h("h3", {}, gpu.kind === "integrated" ? "GPU intégré" : "GPU"), h("span", { class: "value", id: `gpu-busy-${index}` }, "–")),
        h("p", { class: "name", title: gpu.name }, gpu.name),
        h("div", { class: "bar vram", id: `gpu-bar-${index}` }, h("i", { class: "used" })),
        h("div", { class: "legend" }, h("span", { id: `gpu-mem-${index}` }, "VRAM")),
        h("canvas", { class: "spark", id: `gpu-spark-${index}`, height: 56 }),
        h("div", { class: "stats" },
            h("div", { class: "stat" }, h("b", { id: `gpu-temp-${index}` }, "–"), h("span", {}, "température")),
            h("div", { class: "stat" }, h("b", { id: `gpu-power-${index}` }, "–"), h("span", {}, "puissance")),
            h("div", { class: "stat" }, h("b", {}, linkText(gpu.linkMaxSpeedGTs, gpu.linkWidth) ?? "–"), h("span", {}, gpu.linkTheoreticalGBps ? `lien, ${fr.format(gpu.linkTheoreticalGBps)} Go/s max` : "lien"))),
        h("div", { class: "chips" },
            h("span", { class: "chip" }, gpu.driver || "pilote inconnu"),
            gpu.apiVersion ? h("span", { class: "chip" }, `Vulkan ${gpu.apiVersion}`) : h("span", { class: "chip" }, "sans Vulkan"),
            gpu.fp16 ? h("span", { class: "chip" }, "fp16") : null, gpu.int8 ? h("span", { class: "chip" }, "int8") : null))));

    $("disk-cards").replaceChildren(...inventory.disks.map((disk, index) => h("article", { class: "card" },
        h("header", {}, h("h3", {}, `Stockage · ${disk.transport}`), h("span", { class: "value", id: `disk-rate-${index}` }, "–")),
        h("p", { class: "name", title: disk.model }, `${disk.mountPoint} — ${disk.model || disk.device}`),
        h("div", { class: "bar ssd" }, h("i", { class: "used", style: `width:${100 * (1 - disk.freeBytes / disk.totalBytes)}%` })),
        h("div", { class: "legend" }, h("span", {}, `${gio(disk.freeBytes)} libres sur ${gio(disk.totalBytes)}`),
            linkText(disk.linkSpeedGTs, disk.linkWidth) ? h("span", {}, `${linkText(disk.linkSpeedGTs, disk.linkWidth)} · ${fr.format(disk.linkTheoreticalGBps)} Go/s max`) : null,
            disk.rotational ? h("span", { class: "error" }, "disque rotatif") : null),
        h("canvas", { class: "spark", id: `disk-spark-${index}`, height: 56 }))));
    renderPipeline();
}

let lastSample = null;
function onTelemetry(document_) {
    const sample = document_.sample;
    lastSample = sample;
    $("link").textContent = "en direct"; $("link").className = "pill ok";
    $("cpu-load").textContent = `${fr0.format(sample.cpuPercent)} %${sample.cpuTemperatureC > 0 ? ` · ${fr0.format(sample.cpuTemperatureC)} °C` : ""}`;
    spark($("cpu-spark"), [pushHistory("cpu", sample.cpuPercent)], { max: 100 });
    const cores = $("cpu-cores");
    if (cores.childElementCount !== sample.corePercent.length) cores.replaceChildren(...sample.corePercent.map(() => h("i")));
    sample.corePercent.forEach((percent, i) => { cores.children[i].style.height = `${Math.max(6, percent)}%`; });

    if (hardware) {
        const total = hardware.inventory.memory.totalBytes;
        $("ram-used").textContent = `${fr.format(sample.memoryUsedBytes / GiB)} / ${fr0.format(total / GiB)} Gio`;
        const bar = $("ram-bar");
        bar.children[0].style.width = `${100 * sample.memoryUsedBytes / total}%`;
        bar.children[1].style.width = `${100 * Math.min(sample.memoryCachedBytes, total - sample.memoryUsedBytes) / total}%`;
        spark($("ram-spark"), [pushHistory("ram", sample.memoryUsedBytes)], { max: total });
        sample.gpus.forEach((gpu, index) => {
            if (!$(`gpu-busy-${index}`)) return;
            $(`gpu-busy-${index}`).textContent = gpu.busyPercent >= 0 ? `${fr0.format(gpu.busyPercent)} %` : "–";
            const totalVram = gpu.vramTotalBytes || 1;
            $(`gpu-bar-${index}`).children[0].style.width = `${100 * gpu.vramUsedBytes / totalVram}%`;
            $(`gpu-mem-${index}`).textContent = `VRAM ${fr.format(gpu.vramUsedBytes / GiB)} / ${fr.format(totalVram / GiB)} Gio` + (gpu.sharedUsedBytes > 2 ** 28 ? ` · partagée ${fr.format(gpu.sharedUsedBytes / GiB)} Gio` : "");
            $(`gpu-temp-${index}`).textContent = gpu.temperatureC >= 0 ? `${fr0.format(gpu.temperatureC)} °C` : "–";
            $(`gpu-power-${index}`).textContent = gpu.powerWatts >= 0 ? `${fr0.format(gpu.powerWatts)} W` : "–";
            spark($(`gpu-spark-${index}`), [pushHistory(`gpu${index}`, Math.max(0, gpu.busyPercent)), pushHistory(`vram${index}`, 100 * gpu.vramUsedBytes / totalVram)],
                { max: 100, colors: [css("--vram"), css("--dim")] });
        });
        hardware.inventory.disks.forEach((disk, index) => {
            const live = sample.disks.find(d => d.device === disk.device);
            if (!live || !$(`disk-rate-${index}`)) return;
            $(`disk-rate-${index}`).textContent = `↓ ${rate(live.readBytesPerSecond)}`;
            spark($(`disk-spark-${index}`), [pushHistory(`dr${index}`, live.readBytesPerSecond), pushHistory(`dw${index}`, live.writeBytesPerSecond)],
                { colors: [css("--ssd"), css("--dim")], unit: rate });
        });
    }

    const progress = $("bench-progress");
    if (document_.bench) {
        progress.hidden = false;
        progress.children[0].style.width = `${100 * document_.bench.fraction}%`;
        progress.children[1].textContent = benchStages[document_.bench.stage] ?? document_.bench.stage;
    } else progress.hidden = true;
    renderDownloads(document_.downloads ?? []);
    renderEngine(document_.engine ?? {});
}

const benchStages = {
    "memory: one thread": "Mémoire : copie sur un cœur", "memory: all cores": "Mémoire : copie sur tous les cœurs",
    "pcie: host to device": "PCIe : hôte vers GPU", "pcie: device to host": "PCIe : GPU vers hôte",
    "disk: writing a scratch file": "SSD : écriture d'un fichier d'essai", "disk: sequential read": "SSD : lecture séquentielle",
    "disk: parallel expert-sized reads": "SSD : lectures parallèles de la taille d'un expert",
};

// --- Pipeline diagram ----------------------------------------------------------------------------------------------

function svg(tag, attributes = {}, ...children) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    for (const child of children) element.append(child?.nodeType ? child : document.createTextNode(String(child)));
    return element;
}

function wrap(text, width) {
    const lines = [""];
    for (const word of text.split(" ")) {
        if ((lines.at(-1) + " " + word).trim().length > width) lines.push(word);
        else lines[lines.length - 1] = (lines.at(-1) + " " + word).trim();
    }
    return lines.slice(0, 2);
}

function renderPipeline() {
    const root = $("pipeline");
    if (!hardware) return;
    const { inventory, benchmarks, machine } = hardware;
    const disk = benchmarks.disk, memory = benchmarks.memory, gpu = benchmarks.gpu;
    const mainGpu = inventory.gpus.find(g => g.name === machine.gpuName);
    const boxes = [
        { x: 20, color: css("--ssd"), title: "SSD", line: inventory.disks.map(d => d.model || d.device).filter(Boolean)[0] ?? "stockage",
          sub: disk?.path ? "mesuré sur les fichiers de modèles" : "non mesuré" },
        { x: 400, color: css("--ram"), title: "RAM", line: `${gio(inventory.memory.totalBytes)}`,
          sub: memory?.copyGBpsAllThreads ? `copie ${fr.format(memory.copyGBpsAllThreads)} Go/s sur ${memory.threads} cœurs, ${fr.format(memory.copyGBps1Thread)} sur un seul` : "non mesuré" },
        { x: 780, color: css("--vram"), title: machine.unified ? "GPU (mémoire unifiée)" : "VRAM", line: mainGpu ? mainGpu.name.replace(/\s*\(.*\)/, "") : "aucun GPU",
          sub: mainGpu ? `${gio(machine.unified ? inventory.memory.totalBytes : mainGpu.vramTotalBytes)}` : "" },
    ];
    const arrows = [
        { from: 220, to: 400, value: disk?.parallelGBps || 0, color: css("--ssd"),
          note: disk?.sequentialGBps ? `séquentiel ${fr.format(disk.sequentialGBps)} Go/s${disk.direct ? "" : " (cache disque non contourné)"}` : "lecture directe" },
        { from: 600, to: 780, value: machine.unified ? 0 : (gpu?.uploadGBps || 0), color: css("--vram"),
          note: machine.unified ? "pas de copie : mémoire partagée" : mainGpu?.linkTheoreticalGBps ? `${linkText(mainGpu.linkMaxSpeedGTs, mainGpu.linkWidth)} · ${fr.format(mainGpu.linkTheoreticalGBps)} Go/s max` : "" },
    ];
    root.replaceChildren(
        ...boxes.map(box => svg("g", {},
            svg("rect", { x: box.x, y: 40, width: 200, height: 110, rx: 12, fill: css("--panel2"), stroke: box.color, "stroke-width": 2 }),
            svg("text", { x: box.x + 16, y: 70, "font-weight": 650 }, box.title),
            svg("text", { x: box.x + 16, y: 96 }, box.line.length > 25 ? box.line.slice(0, 24) + "…" : box.line),
            ...wrap(box.sub, 33).map((line, i) => svg("text", { x: box.x + 16, y: 120 + 16 * i, class: "small" }, line)))),
        ...arrows.map(arrow => {
            const mid = (arrow.from + arrow.to) / 2, width = arrow.value ? Math.min(14, 3 + Math.log2(1 + arrow.value) * 2) : 2;
            return svg("g", {},
                svg("line", { x1: arrow.from + 4, y1: 95, x2: arrow.to - 12, y2: 95, stroke: arrow.color, "stroke-width": width, class: arrow.value ? "flow" : "", opacity: arrow.value ? 1 : 0.35 }),
                svg("path", { d: `M${arrow.to - 14},85 L${arrow.to - 2},95 L${arrow.to - 14},105 Z`, fill: arrow.color, opacity: arrow.value ? 1 : 0.35 }),
                svg("text", { x: mid, y: 72, "text-anchor": "middle", class: "rate" }, arrow.value ? `${fr.format(arrow.value)} Go/s` : "—"),
                svg("text", { x: mid, y: 128, "text-anchor": "middle", class: "small" }, arrow.note));
        }),
        svg("text", { x: 500, y: 178, "text-anchor": "middle", class: "small" },
            machine.measured ? "Débits mesurés sur cette machine." : "Certains débits ne sont pas encore mesurés : les plans de placement utilisent des valeurs prudentes."));
}

$("bench").addEventListener("click", async () => {
    $("bench").disabled = true;
    try {
        const result = await call("bench");
        hardware.benchmarks = result.benchmarks;
        hardware.machine = result.machine;
        renderPipeline();
        if (selected) select(selected);
        refreshLocal();
    } catch (error) { alert(`Mesure impossible : ${error.message}`); }
    $("bench").disabled = false;
});

// --- Models --------------------------------------------------------------------------------------------------------

const verdicts = { fluent: "fluide", usable: "utilisable", slow: "lent", impractical: "impraticable" };
let selected = null, downloads = [], settings = { contextTokens: 32768, drafter: true, vision: false };

function modelItem(id, meta, verdict) {
    return h("li", { class: `item${id === selected ? " selected" : ""}`, onclick: () => select(id), "data-id": id },
        h("div", { class: "id" }, id), h("div", { class: "meta" }, ...meta, verdict ? h("span", { class: `badge ${verdict}` }, verdicts[verdict]) : null));
}

async function refreshLocal() {
    try {
        const models = await call("local", settings);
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
    const download = downloads.find(d => d.repository === id);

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
                             onchange: event => { settings.contextTokens = contextSteps[event.target.value]; select(id); refreshLocal(); } }),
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
    const current = list.find(d => d.repository === selected);
    if (row && current && (current.state === "running" || current.state === "queued")) row.replaceChildren(...downloadControls(selected, { info: { downloadBytes: current.bytesTotal } }, current));
    const states = list.map(d => `${d.repository}:${d.state}`).join(",");
    if (states !== lastDownloadStates) {   // a download started, ended or failed: the lists and the detail changed
        const hadStates = lastDownloadStates !== "";
        lastDownloadStates = states;
        if (hadStates || list.some(d => d.state !== "running")) { refreshLocal(); if (selected) select(selected); }
    }
}

// --- Conversation --------------------------------------------------------------------------------------------------

let engineState = {}, conversation = [], currentAnswer = null, currentRequest = null;

function renderEngine(state) {
    engineState = state;
    const loading = state.loading;
    $("load-progress").hidden = !loading;
    if (loading) {
        $("load-progress").children[0].style.width = `${100 * loading.fraction}%`;
        $("load-progress").children[1].textContent = "Chargement du modèle…";
    }
    $("engine-model").textContent = state.repository ? state.repository : "aucun modèle chargé";
    $("unload").hidden = !state.repository;
    $("send").disabled = !state.repository || state.generating;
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
    const d = state.description;
    $("engine-backend").textContent = d ? (d.backend === "vulkan" ? `GPU · ${d.device.replace(/\s*\(.*\)/, "")} · ${gio(d.vramBytes)} en VRAM` : `CPU · ${d.threads} fils d'exécution`) : "";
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

function renderConversation() {
    const box = $("messages");
    box.replaceChildren(...conversation.map(m => h("div", { class: `message ${m.role}` },
        h("div", { class: "who" }, m.role === "user" ? "Vous" : "Modèle"),
        m.reasoning ? h("details", { class: "reasoning", open: m.streaming && !m.content }, h("summary", {}, "Raisonnement"), h("div", {}, m.reasoning)) : null,
        h("div", { class: "text" }, m.content || (m.streaming && !m.reasoning ? "…" : "")),
        m.toolCalls?.length ? h("div", { class: "dim note" }, `Appel : ${m.toolCalls.map(c => c.name).join(", ")}`) : null,
        m.note ? h("div", { class: "dim note" }, m.note) : null)));
    box.scrollTop = box.scrollHeight;
}

function onGeneration(event) {
    publish(event);   // the panels follow every request, whoever made it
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

async function send() {
    const text = $("prompt").value.trim();
    if (!text || !engineState.repository) return;
    $("prompt").value = "";
    conversation.push({ role: "user", content: text });
    currentAnswer = { role: "assistant", content: "", reasoning: "", streaming: true };
    conversation.push(currentAnswer);
    renderConversation();
    currentRequest = `${pageKey}-chat-${++sequence}`;
    const answer = currentAnswer;
    const history = conversation.filter(m => m !== answer);
    try {
        const stats = await call("chat", {
            requestId: currentRequest,
            messages: history.map((m, i) => ({ role: m.role, content: m.content,
                // A call is sent back only with its result: the interface runs no tool yet (see the discussion in #27), an unanswered call would mislead the model.
                toolCalls: history[i + 1]?.role === "tool" ? m.toolCalls : undefined, toolCallId: m.toolCallId })).filter(m => m.content || m.toolCalls),
            tools: offeredTools(),
            maxTokens: Number($("max-tokens").value) || 512, temperature: Number($("temperature").value), reasoningEffort: $("effort").value,
        });
        answer.note = `${stats.generatedTokens} tokens · ${fr.format(stats.tokensPerSecond)} tokens/s` + (stats.stopReason === "length" ? " · limite de longueur atteinte" : stats.stopReason === "cancelled" ? " · interrompu" : "");
    } catch (error) { answer.note = `Erreur : ${error.message}`; }
    answer.streaming = false;
    if (!answer.content && !answer.reasoning && !answer.toolCalls?.length) conversation.splice(conversation.indexOf(answer), 1);
    currentAnswer = null;
    renderConversation();
}
$("chat-form").addEventListener("submit", event => { event.preventDefault(); send(); });
$("prompt").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); send(); } });
$("stop").addEventListener("click", () => call("stop").catch(() => {}));
$("unload").addEventListener("click", () => call("unload").catch(error => alert(error.message)));
$("clear").addEventListener("click", () => { if (!currentAnswer) { conversation = []; renderConversation(); } });
$("temperature").addEventListener("input", event => { $("temperature-value").textContent = fr.format(Number(event.target.value)); });

async function loadModel(id) {
    try {
        document.getElementById("chat").scrollIntoView();
        await call("load", { repository: id });
        conversation = [];
        renderConversation();
    } catch (error) { alert(`Chargement impossible : ${error.message}`); }
}

// --- Start ---------------------------------------------------------------------------------------------------------

webFront.reconnect = true;
webFront.onConnectionChange?.(() => {
    if (webFront.connection !== "connected") { $("link").textContent = "déconnecté"; $("link").className = "pill bad"; }
});
addEventListener("resize", () => lastSample && renderPipeline());
connect(call);
mountPanels($("panel-grid"));

try {
    await webFront.ready;
    hardware = await call("hardware");
    renderHardware();
    refreshLocal();
    search();
} catch (error) {
    $("link").textContent = "erreur"; $("link").className = "pill bad";
    console.error(error);
}
