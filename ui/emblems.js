// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2027-01-01
//
// LocalMind — ui
// Role: The emblems of the benchmark: one for each technology LocalMind computes with, one for each setting of speed and memory.
// Thread: browser main thread | Alloc: heap
// LLM: Original drawings, as engraved medals. None is the logo of its owner, nor imitates it: the real ones are trademarks, and the repository is redistributed. The name is always written beside an emblem

import { s } from "/parts.js";

// --- Materials -------------------------------------------------------------------------------------------------------

/** What a medal is made of: the gradient of its plate, its texture, its rim, the bottom of the engraving, the light its edge catches, and the
 *  enamel poured in the solid parts. */
const materials = {
    steel: { plate: ["#eef2f7", "#aab4c2", "#dfe5ec", "#8591a2"], texture: "brushed", rim: ["#ffffff", "#5d6878"], cut: "#3a4453", light: "#ffffff", enamel: "#2f8cff" },
    aluminium: { plate: ["#fbfcfd", "#c6ccd5", "#f1f3f6", "#a5adb9"], texture: "turned", rim: ["#ffffff", "#7b8492"], cut: "#4a5160", light: "#ffffff", enamel: "#8f9bb0" },
    titanium: { plate: ["#b9a7f0", "#6f5bc4", "#9c87e6", "#47388f"], texture: "brushed", rim: ["#e3dbff", "#392c78"], cut: "#231a52", light: "#e9e2ff", enamel: "#e7dcff" },
    brass: { plate: ["#fff0b8", "#d3a13a", "#f6d77c", "#9a6c17"], texture: "brushed", rim: ["#fff6d2", "#7a5210"], cut: "#553607", light: "#fff8dd", enamel: "#fff3c4" },
    copper: { plate: ["#ffd3b0", "#c9713a", "#f0a673", "#8a431b"], texture: "hammered", rim: ["#ffe7d3", "#6e3211"], cut: "#4a1f08", light: "#ffeadb", enamel: "#43c9b0" },
    basalt: { plate: ["#4b4547", "#262224", "#3a3436", "#141112"], texture: "rock", rim: ["#7d7376", "#0c0a0b"], cut: "#ff5b1f", light: "#8d8386", enamel: "#ffc23d", glow: "#ff4a12" },
    circuit: { plate: ["#2f8f57", "#14532f", "#237246", "#0b331c"], texture: "traces", rim: ["#f7d98a", "#8d6417"], cut: "#f0c65c", light: "#0a2915", enamel: "#fff0b9" },
    glass: { plate: ["#d3f0ff", "#4aa8ee", "#8fd0fb", "#155a9c"], texture: "facets", rim: ["#ffffff", "#1c6fb5"], cut: "#0c3f74", light: "#ffffff", enamel: "#ffffff" },
    silicon: { plate: ["#9be8e4", "#5a6fd0", "#c58be0", "#28556f"], texture: "wafer", rim: ["#eef7ff", "#35506b"], cut: "#10253a", light: "#f2fdff", enamel: "#eafcff" },
    tube: { plate: ["#33203a", "#180e20", "#27172f", "#0b0610"], texture: "none", rim: ["#8f6a9c", "#120a18"], cut: "#ff5fb4", light: "#00000000", enamel: "#ffd9ee", glow: "#ff3fa4" },
    jade: { plate: ["#b4f0d2", "#2f9f78", "#78d3ac", "#11614a"], texture: "veins", rim: ["#e2fff2", "#0d4c39"], cut: "#07382a", light: "#e8fff5", enamel: "#eafff6" },
    ruby: { plate: ["#ffc0cd", "#cf2f57", "#f5758f", "#7a1231"], texture: "facets", rim: ["#ffe6ec", "#5f0c25"], cut: "#480619", light: "#ffeaf0", enamel: "#ffe1e8" },
};

const line = (d, stroke, width, opacity) => `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${width}" opacity="${opacity}"/>`;
const ring = (r, stroke, opacity) => `<circle cx="24" cy="24" r="${r}" fill="none" stroke="${stroke}" stroke-width=".35" opacity="${opacity}"/>`;
const many = (count, draw) => Array.from({ length: count }, (_, i) => draw(i)).join("");
/** A number between 0 and 1 that looks random and is the same every time. */
const noise = i => { const x = Math.sin(i * 127.1 + 11.7) * 43758.5453; return x - Math.floor(x); };
/** The textures, over the 48 x 48 of a medal. */
const textures = {
    none: "",
    brushed: many(44, i => line(`M${(noise(i) * 20).toFixed(1)} ${(i * 1.1).toFixed(1)}H${(28 + noise(i + 50) * 20).toFixed(1)}`, i % 2 ? "#fff" : "#000", .35, (.08 + noise(i + 90) * .2).toFixed(2))),
    turned: many(24, i => ring(1 + i, i % 2 ? "#fff" : "#000", .22)),
    hammered: many(46, i => { const x = (noise(i) * 48).toFixed(1), y = (noise(i + 60) * 48).toFixed(1), r = (1.6 + noise(i + 30) * 2).toFixed(1); return `<circle cx="${x}" cy="${y}" r="${r}" fill="#000" opacity=".10"/><circle cx="${+x + .5}" cy="${+y + .5}" r="${r}" fill="#fff" opacity=".12"/>`; }),
    rock: many(60, i => `<circle cx="${(noise(i) * 48).toFixed(1)}" cy="${(noise(i + 7) * 48).toFixed(1)}" r="${(.3 + noise(i + 3) * 1.1).toFixed(1)}" fill="${i % 3 ? "#000" : "#fff"}" opacity="${i % 3 ? .35 : .12}"/>`)
        + line("M3 30l7-3 4 4 6-2M45 15l-6 2-3-3-6 1M30 46l-1-6 4-3", "#ff5b1f", .7, .8),
    traces: line("M4 18h7l4-4V4M44 30h-7l-4 4v10M4 32h6l5 5v8M44 17h-6l-5-5V3M4 25h5M44 24h-5", "#f0c65c", .7, .6) + many(6, i => `<circle cx="${[11, 37, 10, 38, 9, 39][i]}" cy="${[18, 30, 32, 17, 25, 24][i]}" r="1.1" fill="#f0c65c" opacity=".75"/>`),
    facets: '<path d="M24 1.500L24 24 4.500 12.750z" fill="#fff" opacity=".3"/><path d="M24 1.500l19.500 11.250L24 24z" fill="#fff" opacity=".12"/><path d="M43.500 12.750v22.500L24 24z" fill="#000" opacity=".1"/><path d="M43.500 35.250L24 46.500V24z" fill="#000" opacity=".26"/><path d="M24 46.500L4.500 35.250 24 24z" fill="#000" opacity=".16"/>',
    wafer: many(8, i => line(`M${i * 6.5} 0V48M0 ${i * 6.5}H48`, "#fff", .4, .32)) + many(16, i => `<rect x="${Math.floor(noise(i) * 7) * 6.5 + .7}" y="${Math.floor(noise(i + 20) * 7) * 6.5 + .7}" width="5.1" height="5.1" fill="${i % 2 ? "#ffd1f3" : "#7df2ff"}" opacity=".22"/>`),
    veins: line("M0 14c10 4 14-4 24 2s16 0 24 4M0 32c8-4 14 4 22 0s16-6 26-1M14 0c-2 10 6 12 2 24s2 16-2 24", "#fff", 1, .25) + line("M0 20c12 2 20-6 30 0s12 2 18 0", "#053024", .8, .25),
};
const hexagon = "M24 1.500l19.500 11.250v22.500L24 46.500 4.500 35.250v-22.500z", inner = "M24 4.600l16.800 9.700v19.400L24 43.400 7.200 33.700V14.300z";

/** The gradients and textures, once for the page: every medal refers to them. */
function foundry() {
    const stops = (colours, at) => colours.map((c, i) => `<stop offset="${at[i]}" stop-color="${c}"/>`).join("");
    const holder = s("svg", { width: 0, height: 0, style: "position:absolute", "aria-hidden": "true", focusable: "false" });
    holder.innerHTML = "<defs>" + Object.entries(materials).map(([id, m]) =>
        `<linearGradient id="medal-${id}" x1="0" y1="0" x2="1" y2="1">${stops(m.plate, [0, .42, .62, 1])}</linearGradient><linearGradient id="rim-${id}" x1="0" y1="0" x2="1" y2="1">${stops(m.rim, [0, 1])}</linearGradient>`).join("")
        + Object.entries(textures).map(([id, art]) => `<symbol id="texture-${id}" viewBox="0 0 48 48">${art}</symbol>`).join("")
        + `<clipPath id="medal-inner"><path d="${inner}"/></clipPath><linearGradient id="medal-sheen" x1="0" y1="0" x2="1" y2="1"><stop offset=".18" stop-color="#fff" stop-opacity="0"/><stop offset=".34" stop-color="#fff" stop-opacity=".5"/><stop offset=".4" stop-color="#fff" stop-opacity=".08"/><stop offset=".56" stop-color="#fff" stop-opacity="0"/></linearGradient></defs>`;
    document.body.prepend(holder);
}

// --- Emblems ---------------------------------------------------------------------------------------------------------

const technologies = {
    vulkan: { name: "Vulkan", material: "basalt", art: '<path class="solid" d="M8 37l11-16h10l11 16z"/><path d="M19 21l3 5 3-4 4 4M24 15V9M17 16l-4-5M31 16l4-5"/>' },
    metal: { name: "Metal", material: "aluminium", art: '<path class="solid" d="M9 31l6-9h20l5 9z"/><path d="M15 22l4-8h12l4 8M9 31v4h31v-4"/><path d="M24 14v8" />' },
    cuda: { name: "CUDA", material: "circuit", art: '<rect class="solid" x="19" y="19" width="10" height="10" rx="2"/><path d="M12 14h8M28 14h8M12 24h7M29 24h7M12 34h8M28 34h8M24 10v9M24 29v9"/>' },
    hip: { name: "HIP", material: "copper", art: '<path d="M14 11v26M34 11v26M14 24h20"/><circle class="solid" cx="24" cy="24" r="5"/><path d="M14 11h6M34 37h-6"/>' },
    d3d12: { name: "Direct3D 12", material: "glass", art: '<path d="M24 9l13 7.5v15L24 39 11 31.500v-15z"/><path class="solid" d="M24 24l13-7.500v15L24 39z"/><path d="M11 16.500L24 24"/>' },
    avx512: { name: "AVX-512", material: "silicon", art: '<path d="M11 13h26M11 20h26M11 27h26M11 34h26"/><path class="solid" d="M15 10h5v27h-5zM28 10h5v27h-5z"/>' },
    avx2: { name: "AVX2", material: "silicon", art: '<path d="M11 16h26M11 24h26M11 32h26"/><path class="solid" d="M21 12h6v24h-6z"/>' },
    neon: { name: "NEON", material: "tube", art: '<path d="M13 35V13l22 22V13"/><circle class="solid" cx="13" cy="35" r="3"/><circle class="solid" cx="35" cy="13" r="3"/>' },
    cpu: { name: "Processeur", material: "steel", art: '<rect x="14" y="14" width="20" height="20" rx="3"/><rect class="solid" x="20" y="20" width="8" height="8" rx="1.500"/><path d="M19 14V9M29 14V9M19 39v-5M29 39v-5M14 19H9M14 29H9M39 19h-5M39 29h-5"/>' },
};

/** One material for each family of settings. */
const families = { compute: "steel", memory: "titanium", prompt: "jade", draft: "brass", precision: "ruby" };
const settings = {
    device: ["Accélérateur", "compute", '<rect x="9" y="15" width="30" height="17" rx="3"/><circle class="solid" cx="19" cy="23.500" r="5"/><circle cx="31" cy="23.500" r="5"/><path d="M13 32v4h12v-4"/>'],
    deviceApi: ["Pilote de calcul", "compute", '<path d="M24 9l14 7-14 7-14-7z"/><path class="solid" d="M10 24l14 7 14-7-5-2.500-9 4.500-9-4.500z"/><path d="M10 31l14 7 14-7"/>'],
    rowsPerGroup: ["Lignes par groupe", "compute", '<path class="solid" d="M10 11h28v6H10z"/><path d="M10 21h28v6H10zM10 31h28v6H10z"/>'],
    threads: ["Fils de calcul", "compute", '<path d="M14 10c0 9 10 9 10 14s-10 5-10 14M24 10c0 9 10 9 10 14s-10 5-10 14M34 10c0 5-3 7-5 9"/><circle class="solid" cx="24" cy="24" r="3"/>'],
    promptThreads: ["Fils du prompt", "prompt", '<path d="M10 14h14M10 20h9"/><path d="M26 12c0 7 8 7 8 12s-8 5-8 12M18 26c0 5 6 5 6 10"/><circle class="solid" cx="34" cy="24" r="3.500"/>'],
    vramGiB: ["Mémoire de la carte", "memory", '<rect x="9" y="16" width="30" height="16" rx="2"/><path class="solid" d="M13 20h6v8h-6zM21 20h6v8h-6z"/><path d="M29 20h6v8h-6zM14 32v4M20 32v4M26 32v4"/>'],
    expertRamGiB: ["Experts en mémoire", "memory", '<path d="M9 17h30v13H9zM13 30v4M35 30v4"/><circle class="solid" cx="17" cy="23.500" r="3"/><circle class="solid" cx="25" cy="23.500" r="3"/><circle cx="33" cy="23.500" r="3"/>'],
    missingExperts: ["Experts absents", "memory", '<circle cx="15" cy="17" r="5"/><circle cx="33" cy="17" r="5" stroke-dasharray="3 3"/><path class="solid" d="M24 24l8 8h-5v6h-6v-6h-5z"/>'],
    contextTokens: ["Contexte", "memory", '<path d="M15 10h-4v28h4M33 10h4v28h-4"/><path class="solid" d="M17 17h14v4H17z"/><path d="M17 26h14M17 32h8"/>'],
    keptMiB: ["Reprise des prompts", "prompt", '<path d="M36 24a12 12 0 1 1-4-9"/><path class="solid" d="M33 8v9h-9z"/><path d="M24 18v7l5 3"/>'],
    promptChunk: ["Taille des lots", "prompt", '<path class="solid" d="M10 12h11v11H10z"/><path d="M27 12h11v11H27zM10 27h11v10H10zM27 27h11v10H27z"/>'],
    mtp: ["Jetons d'avance", "draft", '<path class="solid" d="M9 15l9 9-9 9z"/><path d="M21 15l9 9-9 9M32 15l8 9-8 9"/>'],
    draftTokens: ["Longueur d'avance", "draft", '<circle class="solid" cx="12" cy="24" r="4"/><circle cx="23" cy="24" r="4"/><circle cx="34" cy="24" r="4" stroke-dasharray="3 2.500"/><path d="M12 14c6-6 16-6 22 0M30 13l4 1 1-4"/>'],
    draftRepeats: ["Répétitions", "draft", '<path d="M12 20c0-5 4-8 9-8h11M36 28c0 5-4 8-9 8H16"/><path class="solid" d="M31 7l7 5-7 5zM17 31l-7 5 7 5z"/>'],
    repeatTokens: ["Jetons répétés", "draft", '<path d="M10 16h8v16h-8zM30 16h8v16h-8z"/><path class="solid" d="M21 20h6v2.500h-6zM21 26h6v2.500h-6z"/>'],
    prefetch: ["Lecture anticipée", "memory", '<path d="M13 9h13l8 8v22H13z"/><path class="solid" d="M25 20l-8 10h6l-2 7 9-11h-6z"/>'],
    packedTrunk: ["Tronc compacté", "precision", '<path d="M24 8v8M24 40v-8M8 24h8M40 24h-8"/><path d="M20 13l4 4 4-4M20 35l4-4 4 4"/><rect class="solid" x="18" y="18" width="12" height="12" rx="2"/>'],
    wholeTrunk: ["Tronc sur 8 bits", "precision", '<rect x="9" y="14" width="30" height="20" rx="4"/><path class="solid" d="M13 18h10v12H13z"/><path d="M28 18v12M33 18v12"/>'],
    sixBitTrunk: ["Tronc sur 6 bits", "precision", '<path d="M24 9l13 7.500v15L24 39l-13-7.500v-15z"/><path class="solid" d="M24 17l6 3.500v7L24 31l-6-3.500v-7z"/>'],
    pairedExperts: ["Experts par paires", "compute", '<circle class="solid" cx="18" cy="24" r="7"/><circle cx="30" cy="24" r="7"/><path d="M18 11v4M30 11v4M18 33v4M30 33v4"/>'],
    copyEngines: ["Moteurs de copie", "memory", '<rect x="9" y="13" width="10" height="22" rx="2"/><rect x="29" y="13" width="10" height="22" rx="2"/><path class="solid" d="M19 17h5v-3l6 5-6 5v-3h-5z"/><path d="M19 29h8M24 26l3 3-3 3"/>'],
    devicePrograms: ["Programmes enchaînés", "compute", '<path d="M10 12h10v8H10zM28 28h10v8H28z"/><path class="solid" d="M19 20h10v8H19z"/><path d="M15 20v4h4M29 24h4v4"/>'],
    fp8Emulation: ["Arrondi d'entraînement", "precision", '<path d="M9 34h7v-7h7v-7h7v-7h9"/><path class="solid" d="M9 37h30v2.500H9z"/>'],
    integerExperts: ["Experts entiers", "precision", '<path d="M16 15l4-3v23M14 35h12"/><path class="solid" d="M30 14h5v5h-5zM30 22h5v5h-5zM30 30h5v5h-5z"/>'],
};

/** A medal with its art engraved: the groove is dark, its upper edge in the shade, its lower edge in the light; the solid parts hold enamel. The art is
 *  a constant of this file, the only markup parsed. */
function medal(name, art) {
    const m = materials[name];
    if (!document.getElementById("medal-inner")) foundry();
    const layer = (shift, className) => {
        const g = s("g", { class: className, transform: `translate(${24 + shift} ${24 + shift}) scale(.66) translate(-24 -24)` });
        g.innerHTML = art;
        return g;
    };
    return s("svg", { class: `emblem medal-${name}`, viewBox: "0 0 48 48", style: `--cut:${m.cut};--light:${m.light};--enamel:${m.enamel};--glow:${m.glow ?? m.enamel}`, "aria-hidden": "true", focusable: "false" },
        s("path", { d: hexagon, fill: `url(#rim-${name})` }), s("path", { class: "groove", d: inner }),
        s("g", { "clip-path": "url(#medal-inner)" }, s("rect", { width: 48, height: 48, fill: `url(#medal-${name})` }), s("use", { href: `#texture-${m.texture}`, width: 48, height: 48 })),
        m.glow && layer(0, "halo"), layer(.7, "lit"), layer(name === "tube" ? 0 : -.5, "shade"), layer(0, "cut"),
        s("path", { d: inner, fill: "url(#medal-sheen)", "pointer-events": "none" }));
}
export const technology = id => { const t = technologies[id] ?? technologies.cpu; return medal(t.material, t.art); };
export const technologyName = id => technologies[id]?.name ?? id;
export const emblem = id => { const [, family, art] = settings[id] ?? settings.device; return medal(families[family], art); };
export const emblemName = id => settings[id]?.[0] ?? id;
export const ids = { technologies: Object.keys(technologies), settings: Object.keys(settings) };
