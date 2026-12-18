// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — ui
// Role: The view of the machine: its components drawn with the illustrations of icons.svg, joined by their buses, with the live figures of the telemetry and the throughput measured on each bus.
// Thread: browser main thread | Alloc: heap
// LLM: Draws only what the inventory reports (several disks or GPUs, an integrated GPU on the memory of the processor, no GPU at all). The activity of a bus is also written, never only animated

import { $, css, fr, fr0, h } from "/dom.js";

const GiB = 2 ** 30;
const gio = bytes => `${fr.format(bytes / GiB)} Gio`;
const rate = bytes => bytes >= 1e9 ? `${fr.format(bytes / 1e9)} Go/s` : bytes >= 1e6 ? `${fr.format(bytes / 1e6)} Mo/s` : `${fr0.format(bytes / 1e3)} ko/s`;
const pcieGeneration = gts => gts >= 60 ? 6 : gts >= 30 ? 5 : gts >= 15 ? 4 : gts >= 7 ? 3 : gts >= 4 ? 2 : 1;
const transportNames = { nvme: "NVMe", sata: "SATA", usb: "USB", sas: "SAS" };
export const linkText = (gts, width) => gts > 0 && width > 0 ? `PCIe ${pcieGeneration(gts)}.0 x${width}` : null;

// --- Illustrations -------------------------------------------------------------------------------------------------

/** Puts the symbols of icons.svg in the page, once: a `<use>` refers to them by id, in this window or in a detached one. */
export async function loadIcons() {
    if ($("icon-sprite")) return;
    const text = await (await fetch("/icons.svg")).text();
    const holder = h("div", { id: "icon-sprite", hidden: true });
    holder.append(new DOMParser().parseFromString(text, "image/svg+xml").documentElement);
    document.body.prepend(holder);
}

/** An illustration of the machine, decorative: the text beside it says what it is. */
export function icon(name, className = "") {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", `icon icon-${name} ${className}`.trim());
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#icon-${name}`);
    svg.append(use);
    return svg;
}

// --- Sparklines ----------------------------------------------------------------------------------------------------

const histories = new Map();
function pushHistory(key, value, limit = 150) {
    let values = histories.get(key);
    if (!values) histories.set(key, values = []);
    values.push(value);
    if (values.length > limit) values.shift();
    return values;
}

function spark(canvas, series, { max = null, colors = [css("--ram")] } = {}) {
    if (!canvas || !canvas.clientWidth) return;
    const ratio = devicePixelRatio || 1, width = canvas.clientWidth, height = canvas.clientHeight;
    if (canvas.width !== Math.round(width * ratio)) { canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio); }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const top = max ?? Math.max(1e-9, ...series.flat()) * 1.15;
    context.strokeStyle = css("--line");
    context.lineWidth = 1;
    for (const y of [0.5, height - 0.5]) { context.beginPath(); context.moveTo(0, y); context.lineTo(width, y); context.stroke(); }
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
}

// --- The machine ---------------------------------------------------------------------------------------------------

/** A component: its illustration, its name, and the places where the live figures are written. */
function tile(kind, iconName, title, name, ...body) {
    return h("article", { class: `part ${kind}`, role: "group", "aria-label": `${title} : ${name}` },
        h("header", {}, icon(iconName), h("div", {}, h("h3", {}, title), h("p", { class: "name", title: name }, name))), ...body);
}

/**
 * A bus between two components, with its illustration, its name, the throughput measured by the probes and what flows now.
 * `vertical` buses are drawn when the window is narrow (the view is one column then): the style sheet turns them.
 */
function bus(kind, iconName, title, measured, note) {
    const live = h("span", { class: "live" }, "au repos");
    const element = h("div", { class: `bus ${kind}`, role: "group", "aria-label": title },
        h("div", { class: "wire", "aria-hidden": "true" }),
        h("div", { class: "label" }, icon(iconName), h("b", {}, title),
            h("span", { class: "measured" }, measured ?? "non mesuré"), note ? h("span", { class: "dim note" }, note) : null, live));
    return { element, live };
}

export function createMachineView(root) {
    let hardware = null, sample = null, parts = null;

    function build() {
        const { inventory, benchmarks, machine } = hardware;
        const memory = benchmarks.memory, gpuBench = benchmarks.gpu, diskBench = benchmarks.disk;
        const unified = inventory.memory.unified;
        const gpus = inventory.gpus;
        const rows = Math.max(1, inventory.disks.length, gpus.length);
        parts = { disks: [], gpus: [], buses: [] };

        const grid = h("div", { class: "machine-grid", style: `--rows: ${rows}` });
        const place = (element, column, row, span = 1) => { element.style.gridColumn = String(column); element.style.gridRow = span > 1 ? `${row} / span ${span}` : String(row); grid.append(element); return element; };

        // Storage and its links: one row per disk. The probe measured the one that holds the models.
        // A mount point holds the directory when it is the directory or one of its parents: /data does not hold /database.
        const holdsModels = disk => {
            const dir = hardware.modelsDirectory, mount = disk.mountPoint;
            if (!dir || !mount) return false;
            const separator = mount.includes("\\") ? "\\" : "/";
            const prefix = mount.endsWith(separator) ? mount : mount + separator;
            return dir === mount || dir.startsWith(prefix);
        };
        const modelDisk = [...inventory.disks].filter(holdsModels).sort((a, b) => b.mountPoint.length - a.mountPoint.length)[0] ?? inventory.disks[0];
        inventory.disks.forEach((disk, index) => {
            const used = 100 * (1 - disk.freeBytes / disk.totalBytes);
            const figures = { rate: h("b", {}, "–"), canvas: h("canvas", { class: "spark", height: 30 }) };
            place(tile("storage", "ssd", disk.rotational ? "Disque rotatif" : "Stockage", `${disk.mountPoint} — ${disk.model || disk.device}`,
                h("div", { class: "figure" }, figures.rate, h("span", {}, "lecture")),
                h("div", { class: "bar ssd", role: "img", "aria-label": `${fr0.format(used)} % utilisé` }, h("i", { class: "used", style: `width:${used}%` })),
                h("p", { class: "dim small" }, `${gio(disk.freeBytes)} libres sur ${gio(disk.totalBytes)}`), figures.canvas), 1, index + 1);
            const link = linkText(disk.linkSpeedGTs, disk.linkWidth);
            const measured = disk === modelDisk && diskBench?.parallelGBps ? `mesuré ${fr.format(diskBench.parallelGBps)} Go/s` : null;
            const wire = bus("nvme", "bus-nvme", transportNames[disk.transport] ? `Lien ${transportNames[disk.transport]}` : "Lien de stockage", measured,
                [link, disk.linkTheoreticalGBps ? `${fr.format(disk.linkTheoreticalGBps)} Go/s max` : null].filter(Boolean).join(" · ") || null);
            parts.buses.push({ ...wire, kind: "disk", disk });
            parts.disks.push({ disk, ...figures });
            place(wire.element, 2, index + 1);
        });
        if (!inventory.disks.length) place(h("p", { class: "dim absent" }, "Aucun stockage détecté."), 1, 1);

        // The host: the processor, the memory bus and the RAM.
        const cpu = inventory.cpu;
        const cpuParts = { load: h("b", {}, "–"), cores: h("div", { class: "cores", "aria-hidden": "true" }), canvas: h("canvas", { class: "spark", height: 30 }) };
        const ramParts = { used: h("b", {}, "–"), bar: h("div", { class: "bar", role: "img", "aria-label": "Mémoire utilisée" }, h("i", { class: "used" }), h("i", { class: "cached" })), canvas: h("canvas", { class: "spark", height: 30 }) };
        const memoryBus = bus("memory", "bus-memory", "Bus mémoire", memory?.copyGBpsAllThreads ? `mesuré ${fr.format(memory.copyGBpsAllThreads)} Go/s (${memory.threads} cœurs), ${fr.format(memory.copyGBps1Thread)} sur un seul` : null, null);
        parts.buses.push({ ...memoryBus, kind: "memory" });
        const host = h("div", { class: "host" },
            tile("cpu", "cpu", "Processeur", cpu.name,
                h("div", { class: "figure" }, cpuParts.load, h("span", {}, "charge")), cpuParts.cores,
                h("p", { class: "dim small" }, `${cpu.physicalCores} cœurs / ${cpu.logicalCores} threads${cpu.l3CacheBytes ? ` · L3 ${fr0.format(cpu.l3CacheBytes / 2 ** 20)} Mio` : ""}`), cpuParts.canvas),
            memoryBus.element,
            tile("ram", "ram", unified ? "Mémoire unifiée" : "Mémoire vive", gio(inventory.memory.totalBytes),
                h("div", { class: "figure" }, ramParts.used, h("span", {}, "utilisée")), ramParts.bar,
                h("div", { class: "legend" }, h("span", {}, h("b", { class: "sw used" }), "utilisée"), h("span", {}, h("b", { class: "sw cached" }), "cache disque")), ramParts.canvas));
        Object.assign(parts, { cpu: cpuParts, ram: ramParts });
        place(host, 3, 1, rows);

        // The graphics: one row per adapter, behind PCIe, or on the memory of the processor; none at all is drawn as such.
        if (!gpus.length) place(h("div", { class: "part gpu absent", role: "group", "aria-label": "Aucun GPU détecté" },
            h("header", {}, icon("gpu"), h("div", {}, h("h3", {}, "GPU"), h("p", { class: "name" }, "aucun détecté"))),
            h("p", { class: "dim small" }, "Le modèle s'exécute sur le processeur, avec les poids en RAM et sur le SSD.")), 5, 1);
        gpus.forEach((gpu, index) => {
            const integrated = gpu.kind === "integrated";
            const figures = { busy: h("b", {}, "–"), bar: h("div", { class: "bar vram", role: "img", "aria-label": "Mémoire du GPU utilisée" }, h("i", { class: "used" })), mem: h("p", { class: "dim small" }, ""),
                temp: h("b", {}, "–"), power: h("b", {}, "–"), canvas: h("canvas", { class: "spark", height: 30 }) };
            const isMain = gpu.name === machine.gpuName;
            let wire;
            if (integrated) wire = bus("shared", "bus-memory", unified ? "Mémoire unifiée" : "Mémoire partagée", null, "pas de copie PCIe : le GPU lit la RAM");
            else wire = bus("pcie", "bus-pcie", linkText(gpu.linkMaxSpeedGTs, gpu.linkWidth) ?? "Lien PCIe", isMain && gpuBench?.uploadGBps ? `mesuré ${fr.format(gpuBench.uploadGBps)} Go/s vers le GPU` : null,
                gpu.linkTheoreticalGBps ? `${fr.format(gpu.linkTheoreticalGBps)} Go/s max` : null);
            parts.buses.push({ ...wire, kind: "gpu", index });
            place(wire.element, 4, index + 1);
            place(tile(`gpu${isMain ? " main" : ""}`, integrated ? "igpu" : "gpu", integrated ? "GPU intégré" : "GPU", gpu.name,
                h("div", { class: "figure" }, figures.busy, h("span", {}, "charge")), figures.bar, figures.mem,
                h("div", { class: "stats" }, h("div", { class: "stat" }, figures.temp, h("span", {}, "température")), h("div", { class: "stat" }, figures.power, h("span", {}, "puissance"))),
                figures.canvas), 5, index + 1);
            parts.gpus.push({ gpu, ...figures });
        });

        const note = machine.measured ? "Débits mesurés sur cette machine." : "Certains débits ne sont pas encore mesurés : les plans de placement utilisent des valeurs prudentes.";
        root.replaceChildren(grid, h("p", { class: "dim small machine-note" }, note));
        if (sample) paint();
    }

    function paint() {
        if (!parts) return;
        const total = hardware.inventory.memory.totalBytes;
        const { cpu, ram } = parts;
        cpu.load.textContent = `${fr0.format(sample.cpuPercent)} %${sample.cpuTemperatureC > 0 ? ` · ${fr0.format(sample.cpuTemperatureC)} °C` : ""}`;
        if (cpu.cores.childElementCount !== sample.corePercent.length) cpu.cores.replaceChildren(...sample.corePercent.map(() => h("i")));
        sample.corePercent.forEach((percent, i) => { cpu.cores.children[i].style.height = `${Math.max(6, percent)}%`; });
        spark(cpu.canvas, [pushHistory("cpu", sample.cpuPercent)], { max: 100 });
        ram.used.textContent = `${fr.format(sample.memoryUsedBytes / GiB)} / ${fr0.format(total / GiB)} Gio`;
        ram.bar.children[0].style.width = `${100 * sample.memoryUsedBytes / total}%`;
        ram.bar.children[1].style.width = `${100 * Math.min(sample.memoryCachedBytes, total - sample.memoryUsedBytes) / total}%`;
        spark(ram.canvas, [pushHistory("ram", sample.memoryUsedBytes)], { max: total });
        const flows = new Map();   // bus -> bytes per second now
        sample.gpus.forEach((live, index) => {
            const part = parts.gpus[index];
            if (!part) return;
            const totalVram = live.vramTotalBytes || 1;
            part.busy.textContent = live.busyPercent >= 0 ? `${fr0.format(live.busyPercent)} %` : "–";
            part.bar.children[0].style.width = `${100 * live.vramUsedBytes / totalVram}%`;
            part.mem.textContent = `VRAM ${fr.format(live.vramUsedBytes / GiB)} / ${fr.format(totalVram / GiB)} Gio` + (live.sharedUsedBytes > 2 ** 28 ? ` · partagée ${fr.format(live.sharedUsedBytes / GiB)} Gio` : "");
            part.temp.textContent = live.temperatureC >= 0 ? `${fr0.format(live.temperatureC)} °C` : "–";
            part.power.textContent = live.powerWatts >= 0 ? `${fr0.format(live.powerWatts)} W` : "–";
            spark(part.canvas, [pushHistory(`gpu${index}`, Math.max(0, live.busyPercent)), pushHistory(`vram${index}`, 100 * live.vramUsedBytes / totalVram)], { max: 100, colors: [css("--vram"), css("--dim")] });
        });
        parts.disks.forEach((part, index) => {
            const live = sample.disks.find(d => d.device === part.disk.device);
            if (!live) return;
            part.rate.textContent = `↓ ${rate(live.readBytesPerSecond)}`;
            spark(part.canvas, [pushHistory(`dr${index}`, live.readBytesPerSecond), pushHistory(`dw${index}`, live.writeBytesPerSecond)], { colors: [css("--ssd"), css("--dim")] });
            flows.set(part.disk, live.readBytesPerSecond);
        });
        for (const wire of parts.buses) {
            let bytes = null;
            if (wire.kind === "disk") bytes = flows.get(wire.disk) ?? null;
            const active = bytes != null && bytes > 5e6;
            wire.element.classList.toggle("active", active);
            wire.live.textContent = bytes == null ? "" : active ? `en cours : ${rate(bytes)}` : "au repos";
        }
    }

    return {
        setHardware(value) { hardware = value; build(); },
        setSample(value) { sample = value; paint(); },
        rebuild() { if (hardware) build(); },
    };
}
