// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2027-01-01
//
// LocalMind — ui
// Role: Draws the components of a computer and its case in isometric projection, from what the inventory says of them: processors, graphics cards, memory, drives, cases.
// Thread: browser main thread | Alloc: heap
// LLM: Generic shapes: no logo nor product design of a maker is copied. Text comes from drivers and is always set as text. A face is drawn flat, then laid on its plane by plane()

const C = Math.cos(Math.PI / 6);
const ns = "http://www.w3.org/2000/svg";

/** An SVG element; children may be text, which is never parsed. */
export function s(tag, attributes = {}, ...children) {
    const element = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attributes)) if (value != null && value !== false) element.setAttribute(key, value);
    for (const child of children.flat(3)) if (child != null && child !== false) element.append(child.nodeType ? child : document.createTextNode(String(child)));
    return element;
}

/** Where a point of the scene falls: x goes right and down, y left and down, z up. */
const at = (x, y, z = 0) => [(x - y) * C, (x + y) / 2 - z];
const n = v => Math.round(v * 100) / 100;
const points = list => list.map(p => at(...p).map(n).join(",")).join(" ");

/** The planes of a box of w x d x h at x, y, z: art drawn flat in them lies on the face. */
const plane = {
    top: (x, y, z, w, d, h) => `matrix(${n(C)} .5 ${n(-C)} .5 ${at(x, y, z + h).map(n).join(" ")})`,
    left: (x, y, z, w, d, h) => `matrix(${n(C)} .5 0 1 ${at(x, y + d, z + h).map(n).join(" ")})`,     // the long side, u along x
    right: (x, y, z, w, d, h) => `matrix(${n(C)} -.5 0 1 ${at(x + w, y + d, z + h).map(n).join(" ")})`, // the short side, u against y
};

const materials = {
    board: ["#1d4a3f", "#123229", "#0d251f"], dark: ["#2c3342", "#1b2130", "#141925"], black: ["#1d222d", "#11151d", "#0b0e14"],
    steel: ["#d5dbe4", "#98a2b1", "#7b8594"], alloy: ["#c3c9d2", "#8f97a4", "#747c89"], gold: ["#f0c869", "#b98f35", "#96712a"], chip: ["#12161f", "#0a0d13", "#06080c"],
    shell: ["#3a4254", "#262d3b", "#1b212d"], white: ["#eef1f5", "#bcc4cf", "#9ca5b2"],
};

/** A box with its three visible faces, and what is drawn on each. */
function box(x, y, z, w, d, h, material = "dark", { top, left, right, className = "" } = {}) {
    const [a, b, c] = Array.isArray(material) ? material : materials[material];
    return s("g", { class: `box ${className}` },
        s("polygon", { class: "face top", fill: a, points: points([[x, y, z + h], [x + w, y, z + h], [x + w, y + d, z + h], [x, y + d, z + h]]) }),
        s("polygon", { class: "face left", fill: b, points: points([[x, y + d, z + h], [x + w, y + d, z + h], [x + w, y + d, z], [x, y + d, z]]) }),
        s("polygon", { class: "face right", fill: c, points: points([[x + w, y, z + h], [x + w, y + d, z + h], [x + w, y + d, z], [x + w, y, z]]) }),
        s("polyline", { class: "edge", points: points([[x, y + d, z + h], [x + w, y + d, z + h], [x + w, y, z + h]]) }),
        top && s("g", { transform: plane.top(x, y, z, w, d, h) }, top),
        left && s("g", { transform: plane.left(x, y, z, w, d, h) }, left),
        right && s("g", { transform: plane.right(x, y, z, w, d, h) }, right));
}

/** What lies under a thing: a flat shadow on the ground. */
const shadow = (x, y, w, d) => s("polygon", { class: "shadow", points: points([[x, y, 0], [x + w, y, 0], [x + w, y + d, 0], [x, y + d, 0]].map(([a, b]) => [a + 7, b + 7, 0])) });

/** The drawing, cut to what it holds: `corners` are the boxes [x, y, z, w, d, h] that bound it. */
function picture(kind, corners, ...children) {
    const all = corners.flatMap(([x, y, z, w, d, h]) => [x, x + w].flatMap(a => [y, y + d].flatMap(b => [z, z + h].map(c => at(a, b, c)))));
    const xs = all.map(p => p[0]), ys = all.map(p => p[1]), pad = 12;
    const left = Math.min(...xs) - pad, top = Math.min(...ys) - pad;
    return s("svg", { class: `render render-${kind}`, viewBox: [left, top, Math.max(...xs) + pad - left, Math.max(...ys) + pad - top].map(n).join(" "), "aria-hidden": "true", focusable: "false" }, ...children);
}

const text = (x, y, size, value, extra = {}) => s("text", { x, y, "font-size": size, class: "print", ...extra }, value);
/** A name made smaller, then cut, to hold in `room`. */
const fitted = (x, y, size, value, room) => {
    const fit = Math.max(size * .62, Math.min(size, room / (value.length * .6)));
    return text(x, y, n(fit), short(value, Math.floor(room / (fit * .6))));
};
/** A name cut to what a face can hold. */
const short = (value, most) => value.length > most ? `${value.slice(0, most - 1).trim()}…` : value;
const clean = name => name.replace(/\((R|TM|C)\)/gi, "").replace(/\b(CPU|GPU|Processor|Graphics|NVIDIA|AMD|Intel|Core\(TM\)|with Radeon.*|\d+-Core.*|@.*)\b/gi, "").replace(/\s+/g, " ").trim() || name;

/** The blades of a fan, which turn with the load (--spin). */
function fan(cx, cy, r, blades = 9) {
    const blade = i => {
        const a = (i / blades) * 2 * Math.PI, b = a + .62, c = a + .3;
        const p = (radius, angle) => `${n(radius * Math.cos(angle))} ${n(radius * Math.sin(angle))}`;
        return s("path", { class: "blade", d: `M${p(r * .26, a)} Q${p(r * .7, a - .05)} ${p(r * .9, c)} L${p(r * .9, b)} Q${p(r * .62, b - .12)} ${p(r * .26, a + .5)}Z` });
    };
    return s("g", { transform: `translate(${cx} ${cy})` },
        s("circle", { r, class: "well" }), s("circle", { r: r * .95, class: "rim" }),
        s("g", { class: "fan" }, ...Array.from({ length: blades }, (_, i) => blade(i))), s("circle", { r: r * .27, class: "hub" }), s("circle", { r: r * .12, class: "glow" }));
}

// --- Components ------------------------------------------------------------------------------------------------------

/** A processor in its package. `cores` are drawn on the die of a system on a chip (`soc`), which has its memory beside it. */
export function processor({ name = "", cores = 8, soc = false } = {}) {
    const pads = (w, m) => Array.from({ length: m }, (_, i) => s("rect", { x: 6 + i * (w - 12) / m, y: 2, width: (w - 12) / m - 2, height: 3, class: "contact" }));
    const columns = Math.ceil(Math.sqrt(Math.max(1, cores) * 1.5)), rows = Math.ceil(Math.max(1, cores) / columns);
    const die = (x, y, w, h) => Array.from({ length: Math.max(1, cores) }, (_, i) => s("rect", { class: "core", "data-core": i, rx: 1.5,
        x: n(x + (i % columns) * w / columns), y: n(y + Math.floor(i / columns) * h / rows), width: n(w / columns - 2.4), height: n(h / rows - 2.4) }));
    if (soc) return picture("soc", [[0, 0, 0, 150, 118, 20]], shadow(0, 0, 150, 118),
        box(0, 0, 0, 150, 118, 7, "black", { left: pads(150, 18), right: pads(118, 14) }),
        ...[16, 64].map(y => box(108, y, 7, 30, 38, 7, "chip", { top: [s("rect", { x: 3, y: 3, width: 24, height: 32, rx: 2, class: "line" }), text(15, 22, 6, "RAM", { "text-anchor": "middle", class: "print light" })] })),
        box(12, 14, 7, 86, 90, 9, "steel", { top: [s("rect", { x: 5, y: 5, width: 76, height: 80, rx: 5, class: "die" }), ...die(11, 11, 66, 46), fitted(11, 70, 9.5, clean(name), 64), s("rect", { x: 11, y: 75, width: 66, height: 4, rx: 2, class: "strip" })] }));
    return picture("cpu", [[0, 0, 0, 132, 132, 22]], shadow(0, 0, 132, 132),
        box(0, 0, 0, 132, 132, 6, "board", { left: pads(132, 16), right: pads(132, 16) }),
        box(12, 12, 6, 108, 108, 4, "alloy"),
        box(20, 20, 10, 92, 92, 9, "steel", { top: [s("rect", { x: 4, y: 4, width: 84, height: 84, rx: 6, class: "plate" }), ...die(12, 12, 70, 40), fitted(12, 66, 10, clean(name), 70), text(12, 78, 6.5, `${cores} cœurs`, { opacity: .7 })] }));
}

/** A graphics card: one to three fans, or a blower (`workstation`), and a strip of light. */
export function card({ name = "", fans = 2, workstation = false } = {}) {
    const w = workstation ? 236 : 130 + fans * 42, h = 92, d = 38;
    const face = workstation
        ? [s("rect", { x: 8, y: 8, width: w - 16, height: h - 16, rx: 8, class: "shroud" }), fan(w - 50, h / 2, 33, 13),
           ...Array.from({ length: 9 }, (_, i) => s("path", { class: "rib", d: `M${20 + i * 13} ${h - 20}L${34 + i * 13} 20` })), text(20, h - 11, 8.5, short(clean(name), 26))]
        : [s("path", { class: "shroud", d: `M8 20L22 8H${w - 22}L${w - 8} 20V${h - 20}L${w - 22} ${h - 8}H22L8 ${h - 20}Z` }),
           ...Array.from({ length: fans }, (_, i) => fan(w * (i + .5) / fans, h / 2, Math.min(37, w / fans / 2 - 7)))];
    return picture("card", [[-8, -6, -12, w + 8, d + 6, h + 12]], shadow(0, 0, w, d),
        box(24, 14, -10, w * .46, 5, 10, "gold"),
        box(-6, 0, -4, 6, d, h + 4, "alloy"),
        box(0, 0, 0, w, d, h, "shell", {
            left: face,
            top: [s("rect", { x: 10, y: 9, width: w - 20, height: d - 18, rx: 3, class: "back" }), s("rect", { x: 14, y: d - 9, width: w - 28, height: 3.4, rx: 1.7, class: "strip" }), text(18, 23, 11, short(clean(name), Math.floor(w / 8)))],
            right: Array.from({ length: 5 }, (_, i) => s("rect", { x: 8, y: 14 + i * 14, width: d - 16, height: 6, rx: 3, class: "vent" })),
        }));
}

/** Memory modules, one behind the other. */
export function memory({ modules = 2, label = "" } = {}) {
    const w = 190, h = 48, gap = 17, count = Math.max(1, Math.min(4, modules));
    return picture("memory", [[0, 0, 0, w, gap * (count - 1) + 8, h + 8]], shadow(0, 0, w, gap * (count - 1) + 8),
        ...Array.from({ length: count }, (_, i) => box(0, i * gap, 0, w, 8, h, "dark", {
            left: [...Array.from({ length: 8 }, (_, j) => s("rect", { class: "ram-chip", x: 8 + j * 22.4, y: 12, width: 17, height: 20, rx: 2 })),
                ...Array.from({ length: 30 }, (_, j) => j === 17 ? null : s("rect", { class: "contact", x: 6 + j * 6, y: h - 7, width: 4, height: 7 })), i === count - 1 && text(9, 8.5, 6, label)],
            top: [s("rect", { class: "strip", x: 4, y: 2.2, width: w - 8, height: 3.6, rx: 1.8 })],
        })));
}

/** A drive: an M.2 board, a 2.5-inch case, or a disk that turns. */
export function drive({ name = "", kind = "nvme" } = {}) {
    if (kind !== "nvme") return picture("drive", [[0, 0, 0, 150, 104, 20]], shadow(0, 0, 150, 104),
        box(0, 0, 0, 150, 104, kind === "disk" ? 24 : 12, "alloy", { top: [s("rect", { x: 6, y: 6, width: 138, height: 92, rx: 7, class: "plate" }),
            kind === "disk" ? [s("circle", { cx: 62, cy: 52, r: 38, class: "well" }), s("g", { transform: "translate(62 52)" }, s("g", { class: "fan" }, s("path", { class: "rib", d: "M0-34V34M-34 0H34" }))), s("circle", { cx: 62, cy: 52, r: 9, class: "hub" })] : s("rect", { x: 16, y: 20, width: 80, height: 5, rx: 2.5, class: "strip" }),
            text(16, 88, 9, short(name, 22), { class: "print dark" })] }));
    return picture("drive", [[0, 0, 0, 186, 54, 12]], shadow(0, 0, 186, 54),
        box(0, 0, 0, 186, 54, 5, "board", { top: [s("circle", { cx: 184, cy: 27, r: 5, class: "well" }), ...Array.from({ length: 11 }, (_, i) => i === 7 ? null : s("rect", { class: "contact", x: 1, y: 5 + i * 4.2, width: 7, height: 2.8 })),
            s("path", { class: "trace", d: "M44 12H56M44 20H56M44 34H56M44 42H56M96 27H104M144 27H152" })] }),
        box(16, 11, 5, 30, 32, 5, "chip", { top: text(15, 18, 5.5, "CTRL", { "text-anchor": "middle" }) }),
        ...[56, 104, 148].map((x, i) => box(x, 8, 5, [40, 40, 28][i], 38, 6, "chip", { top: [s("rect", { class: "ram-chip", x: 4, y: 4, width: [32, 32, 20][i], height: 30, rx: 2 })] })),
        s("g", { transform: plane.top(56, 8, 5, 40, 38, 6) }, text(8, 23, 6, "NAND")));
}

// --- Cases -----------------------------------------------------------------------------------------------------------

/** The case: a laptop, a small box, a tower with a window, or a server. `cards`: graphics cards seen through the window. */
export function enclosure({ kind = "tower", cards = 1, label = "" } = {}) {
    if (kind === "laptop") {
        const w = 220, d = 150, t = 8, tall = 138, lean = 26;
        const screen = [[0, 0, t], [w, 0, t], [w, -lean, t + tall], [0, -lean, t + tall]];
        const [ox, oy] = at(0, -lean, t + tall), [ux, uy] = at(1, 0), [vx, vy] = [(at(0, 0, t)[0] - ox) / tall, (at(0, 0, t)[1] - oy) / tall];
        const keys = Array.from({ length: 5 }, (_, r) => Array.from({ length: 13 }, (_, k) => s("rect", { class: "key", x: 16 + k * 14.6, y: 14 + r * 13, width: 12, height: 10, rx: 2 })));
        return picture("case", [[0, 0, 0, w, d, t], [0, -lean, t, w, lean, tall + 4]], shadow(0, 0, w, d),
            s("polygon", { class: "face left", fill: materials.alloy[1], points: points(screen.map(([x, y, z]) => [x, y - 5, z + 2])) }),
            s("polygon", { class: "bezel", points: points(screen) }),
            s("g", { transform: `matrix(${[ux, uy, vx, vy, ox, oy].map(n).join(" ")})` }, s("rect", { class: "screen", x: 7, y: 7, width: w - 14, height: tall - 16, rx: 3 }),
                s("path", { class: "wave", d: `M20 84 ${Array.from({ length: 19 }, (_, i) => `L${20 + i * 10} ${n(84 - 30 * Math.abs(Math.sin(i * .7)) - i * 1.5)}`).join("")}` }), text(20, 34, 15, "LocalMind"), s("rect", { class: "strip", x: 20, y: 108, width: 112, height: 5, rx: 2.5 })),
            box(0, 0, 0, w, d, t, "alloy", { top: [s("rect", { class: "deck", x: 11, y: 9, width: w - 22, height: 72, rx: 5 }), ...keys, s("rect", { class: "pad", x: 68, y: 92, width: 84, height: 48, rx: 5 })] }));
    }
    if (kind === "small") return picture("case", [[0, 0, 0, 150, 150, 54]], shadow(0, 0, 150, 150),
        box(4, 4, 0, 142, 142, 5, "black"),
        box(0, 0, 5, 150, 150, 46, "alloy", { top: [s("rect", { class: "plate", x: 6, y: 6, width: 138, height: 138, rx: 20 }), s("circle", { class: "line", cx: 75, cy: 75, r: 26 }), s("circle", { class: "glow", cx: 75, cy: 75, r: 7 })],
            left: [s("rect", { class: "port", x: 18, y: 18, width: 14, height: 7, rx: 3.5 }), s("rect", { class: "port", x: 40, y: 18, width: 14, height: 7, rx: 3.5 }), s("rect", { class: "strip", x: 104, y: 20, width: 28, height: 3.6, rx: 1.8 })],
            right: Array.from({ length: 10 }, (_, i) => s("rect", { class: "vent", x: 16 + i * 12, y: 12, width: 5, height: 24, rx: 2.5 })) }));
    if (kind === "server") return picture("case", [[0, 0, 0, 250, 170, 78]], shadow(0, 0, 250, 170),
        ...[0, 1].map(i => box(0, 0, i * 39, 250, 170, 36, "shell", { left: [...Array.from({ length: 8 }, (_, j) => s("rect", { class: "bay", x: 10 + j * 25, y: 7, width: 21, height: 22, rx: 2 })), s("circle", { class: "glow", cx: 232, cy: 12, r: 3 }), s("rect", { class: "strip", x: 216, y: 24, width: 24, height: 3, rx: 1.5 })],
            right: Array.from({ length: 12 }, (_, j) => s("rect", { class: "vent", x: 10 + j * 13, y: 9, width: 6, height: 18, rx: 3 })) })));
    // A tower: its long side is a window, behind which lie the board, the cooler, the memory and the cards.
    const w = 226, d = 104, h = 236, shown = Math.max(0, Math.min(3, cards));
    const inside = [s("rect", { class: "window", x: 9, y: 9, width: w - 18, height: h - 18, rx: 7 }),
        s("rect", { class: "board-in", x: 20, y: 20, width: 150, height: 166, rx: 4 }),
        s("path", { class: "trace", d: "M30 150H60V120M40 160H90V130M150 30V60H130M160 34V100H136M30 34H54V54" }),
        fan(86, 64, 31, 11), ...[0, 1, 2, 3].map(i => s("rect", { class: "stick", x: 128 + i * 8.5, y: 32, width: 5, height: 66, rx: 1.5 })),
        ...Array.from({ length: shown }, (_, i) => s("g", { class: "card-in" }, s("rect", { class: "shroud", x: 20, y: 112 + i * 30, width: 168, height: 24, rx: 4 }), s("rect", { class: "strip", x: 30, y: 129 + i * 30, width: 148, height: 3, rx: 1.5 }), text(32, 125 + i * 30, 8.5, "GPU"))),
        s("rect", { class: "shroud", x: 9, y: 200, width: w - 18, height: 27 }), text(20, 217, 9, short(label, 30)), s("path", { class: "shine", d: `M${w - 90} 9H${w - 40}L${w - 130} ${h - 9}H${w - 180}Z` })];
    return picture("case", [[0, 0, -6, w, d, h + 6]], shadow(0, 0, w, d),
        box(8, 8, -6, w - 16, d - 16, 6, "black"),
        box(0, 0, 0, w, d, h, "shell", { left: inside, top: Array.from({ length: 13 }, (_, i) => s("rect", { class: "vent", x: 30 + i * 13, y: 22, width: 6, height: 60, rx: 3 })),
            right: [s("rect", { class: "front", x: 9, y: 9, width: d - 18, height: h - 18, rx: 8 }), fan(d / 2, 62, 32, 7), fan(d / 2, 136, 32, 7), s("circle", { class: "glow", cx: d / 2, cy: 206, r: 4 })] }));
}
