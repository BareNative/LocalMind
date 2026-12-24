// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-24
//
// LocalMind — ui
// Role: The model panel: which experts each token goes through at each layer, where they were computed, the norm of each residual stream along the layers, and the latent views (latent.js).
// Thread: browser main thread | Alloc: heap
// LLM: The figures are the arrays of ModelNews (Api.hpp), read by polling only while the panel is on and shown: asking is what makes the engine record. No word of the request is in them: the text of the tokens only comes with the latent views, which have a switch of their own

import { fr, fr0, h } from "/dom.js";
import { definePanel } from "/panels.js";
import * as latent from "/latent.js";

const onKey = "localmind.model.observed";   // shared by the windows of the interface: the choice follows a panel that is detached
const processorBit = 0x80000000;
const capacity = 4096;                      // tokens, as the probe of the services keeps

const view = {
    elements: null, visible: true, timer: 0, asking: false,
    state: "none", opened: 0, serial: 0, shape: null,
    tokens: [],            // { position, norms, chosen, weights }, positions following each other
    use: null,             // [routed layer * experts + expert]: how many of the kept tokens chose it
    selected: null,        // a position, or null: the last token
    painting: false,
};

const observed = () => localStorage.getItem(onKey) === "true";
const shownToken = () => view.tokens.find(t => t.position === view.selected) ?? view.tokens.at(-1) ?? null;
const expertOf = value => (value & ~processorBit) >>> 0;
const onProcessor = value => (value & processorBit) !== 0;
/** A share as text: never "0 %" nor "100 %" for what is only close to it. */
const percent = (part, whole) => {
    if (!whole) return "–";
    const share = part / whole * 100;
    return `${share > 0 && share < 1 ? "< 1" : share > 99 && share < 100 ? "> 99" : fr0.format(share)} %`;
};
const norm = value => value >= 1000 ? fr0.format(value) : value.toLocaleString("fr-FR", { maximumSignificantDigits: 3 });

// --- What the services say ---------------------------------------------------------------------------------------------

function count(token, by) {
    const { expertsPerToken, experts } = view.shape;
    token.chosen.forEach((value, i) => { view.use[Math.floor(i / expertsPerToken) * experts + expertOf(value)] += by; });
}

function drop(predicate) {
    view.tokens = view.tokens.filter(token => {
        if (!predicate(token)) return true;
        count(token, -1);
        return false;
    });
}

/** Takes the answer of the services: the fields of ModelNews, in order. */
function take([state, opened, serial, more, first, end, layers, streams, routedLayers, expertsPerToken, experts, positions, norms, chosen, weights]) {
    if (opened !== view.opened) {   // another model, or a conversation looked at anew
        Object.assign(view, { opened, tokens: [], selected: null, shape: { layers, streams, routedLayers, expertsPerToken, experts }, use: new Uint32Array(routedLayers * experts) });
    }
    Object.assign(view, { state, serial });
    const perNorms = layers * streams, perExperts = routedLayers * expertsPerToken;
    positions.forEach((position, i) => {
        if (view.tokens.length && view.tokens.at(-1).position >= position) drop(t => t.position >= position);
        const token = { position, norms: norms.slice(i * perNorms, (i + 1) * perNorms), chosen: chosen.slice(i * perExperts, (i + 1) * perExperts), weights: weights.slice(i * perExperts, (i + 1) * perExperts) };
        view.tokens.push(token);
        count(token, 1);
    });
    if (view.tokens.length && (view.tokens[0].position < first || (!more && view.tokens.at(-1).position >= end))) drop(t => t.position < first || (!more && t.position >= end));
    while (view.tokens.length > capacity) count(view.tokens.shift(), -1);
    if (view.selected !== null && !view.tokens.some(t => t.position === view.selected)) view.selected = null;
}

async function ask() {
    clearTimeout(view.timer);
    if (!view.elements || !observed() || !view.visible || view.asking) return;   // no elements: the window of another panel
    view.asking = true;
    let wait = 1000;
    try {
        await webFront.ready;
        const before = `${view.state} ${view.opened} ${view.serial} ${view.tokens.length}`;
        const news = await webFront.cppFunction("lm.modelNews")(view.opened, view.serial);
        take(news);
        if (news[3]) wait = 0;
        else if (news[11].length) wait = 200;   // tokens are coming
        if (before !== `${view.state} ${view.opened} ${view.serial} ${view.tokens.length}`) paint();
    } catch (error) { console.error(error); }
    view.asking = false;
    view.timer = setTimeout(ask, wait);
}

// --- The panel ---------------------------------------------------------------------------------------------------------

definePanel({
    id: "model",
    title: "Modèle",
    width: 980,
    height: 860,
    build() {
        const e = view.elements = {
            on: h("input", { type: "checkbox", id: "model-on", onchange: event => { localStorage.setItem(onKey, event.target.checked); paint(); ask(); } }),
            status: h("p", { class: "dim small", role: "status" }),
            content: h("div", { class: "model-content", hidden: true }),
            token: h("input", { type: "range", min: 0, max: 0, step: 1, "aria-label": "Token affiché", oninput: event => { choose(Number(event.target.value)); } }),
            tokenText: h("output", { class: "token-text" }),
            live: h("button", { type: "button", onclick: () => { view.selected = null; paint(); } }, "Suivre le dernier"),
            tokens: h("b", {}, "–"), card: h("b", {}, "–"), distinct: h("b", {}, "–"),
            grid: h("canvas", { class: "routes", role: "img" }),
            streams: h("div", { class: "streams" }),
            table: h("div", {}),
            details: h("details", { ontoggle: () => paint() }, h("summary", {}, "Valeurs de ce token")),
            tip: h("div", { class: "model-tip", hidden: true }),
        };
        e.on.checked = observed();
        const latentViews = latent.build({ choose: position => { view.selected = position === view.tokens.at(-1)?.position ? null : position; paint(); }, tip, hideTip: () => { e.tip.hidden = true; e.tip.replaceChildren(); }, repaint: paint });
        e.details.append(e.table);
        e.grid.addEventListener("pointermove", hoverGrid);
        e.grid.addEventListener("pointerleave", () => { e.tip.hidden = true; });
        e.content.append(
            h("div", { class: "model-bar" }, h("label", { class: "inline" }, "Token ", e.token), e.tokenText, e.live),
            h("div", { class: "figures" }, h("span", {}, "Tokens gardés ", e.tokens), h("span", {}, "Experts du token calculés par la carte ", e.card), h("span", {}, "Experts différents employés ", e.distinct)),
            h("h4", {}, "Experts choisis, par couche"),
            h("div", { class: "legend" }, h("span", {}, h("i", { class: "sw on-card" }), "ce token, sur la carte"), h("span", {}, h("i", { class: "sw on-processor" }), "ce token, sur le processeur"),
                h("span", {}, h("i", { class: "sw ramp" }), "part des tokens gardés qui l'emploient")),
            e.grid,
            h("h4", {}, "Norme de chaque flux du résiduel, le long des couches"),
            e.streams,
            latentViews.section,
            e.details);
        new ResizeObserver(paintSoon).observe(e.content);
        matchMedia("(prefers-color-scheme: light)").addEventListener("change", paintSoon);
        addEventListener("storage", event => { if (event.key === onKey) { e.on.checked = observed(); paint(); ask(); } });
        paint();
        ask();
        return h("div", { class: "panel-body" }, h("label", { class: "inline", for: "model-on", title: "La génération est un peu plus lente tant que le modèle est observé" }, e.on, " Observer ce que le modèle calcule"), latentViews.toggle, e.status, e.content, e.tip);
    },
    onEvent() {},   // the figures are asked for: the events of a request say nothing of them
    // The window it is detached into reads the figures from the services, which keep them; this one stops meanwhile.
    save: () => ({ selected: view.selected, latent: latent.save() }),
    restore(state) { view.selected = state.selected; latent.restore(state.latent); paint(); },
    onShown(shown) { view.visible = shown; if (shown) view.elements.on.checked = observed(); paint(); ask(); },
});

function choose(index) {
    const token = view.tokens[index];
    view.selected = !token || index === view.tokens.length - 1 ? null : token.position;
    paint();
}

function paintSoon() {
    if (view.painting) return;
    view.painting = true;
    requestAnimationFrame(() => { view.painting = false; paint(); });
}

const messages = {
    none: "Aucun modèle n'est chargé.",
    unsupported: "Ce modèle ne peut pas encore être observé.",
    waiting: "L'observation commencera avec la prochaine requête.",
    following: "",
};

function paint() {
    const e = view.elements;
    if (!e) return;
    if (!view.visible) { latent.show(null); return; }
    const on = observed(), token = shownToken();
    e.status.textContent = !on ? "Quels experts chaque token emploie, où ils sont calculés, et la force de chaque flux. L'observation ralentit un peu la génération ; elle ne change pas la réponse et n'écrit rien sur le disque."
        : messages[view.state] || (token ? "" : "En attente du premier token.");
    e.status.hidden = !e.status.textContent;
    e.content.hidden = !on || !token;
    e.tip.hidden = true;
    latent.show(on ? { token, last: view.selected === null, layers: view.shape?.layers ?? 0, opened: view.opened } : null);
    if (!on || !token) return;
    const { routedLayers, expertsPerToken, experts } = view.shape;
    const index = view.tokens.indexOf(token);
    e.token.max = view.tokens.length - 1;
    e.token.value = index;
    e.token.setAttribute("aria-valuetext", `Token ${token.position + 1}`);
    e.tokenText.textContent = `n° ${fr0.format(token.position + 1)}${view.selected === null ? ", le dernier" : ""}`;
    e.live.disabled = view.selected === null;
    e.tokens.textContent = fr0.format(view.tokens.length);
    const onCard = token.chosen.reduce((sum, value) => sum + (onProcessor(value) ? 0 : 1), 0);
    e.card.textContent = `${percent(onCard, token.chosen.length)} (${fr0.format(onCard)} sur ${fr0.format(token.chosen.length)})`;
    const used = view.use.reduce((sum, n) => sum + (n > 0 ? 1 : 0), 0);
    e.distinct.textContent = `${percent(used, routedLayers * experts)} (${fr0.format(used)} sur ${fr0.format(routedLayers * experts)})`;
    e.grid.setAttribute("aria-label", `Grille de ${routedLayers} couches par ${experts} experts. Le token n° ${token.position + 1} emploie ${expertsPerToken} experts par couche, dont ${percent(onCard, token.chosen.length)} sur la carte. Le détail est dans « Valeurs de ce token ».`);
    paintGrid(token);
    paintStreams(token);
    if (e.details.open) paintTable(token);
}

// --- Experts: one row per layer, one column per expert -------------------------------------------------------------------

const margin = { left: 30, right: 4, top: 2, bottom: 18 };
const rowHeight = 9;   // CSS pixels, the gap between two rows included

function paintGrid(token) {
    const canvas = view.elements.grid, { routedLayers, expertsPerToken, experts } = view.shape;
    const width = canvas.clientWidth, height = margin.top + routedLayers * rowHeight + margin.bottom, ratio = devicePixelRatio || 1;
    if (!width) return;
    canvas.style.height = `${height}px`;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const style = getComputedStyle(canvas), color = name => style.getPropertyValue(name).trim();
    const context = canvas.getContext("2d");
    context.scale(ratio, ratio);
    const plot = width - margin.left - margin.right, column = plot / experts, left = Math.max(1 / ratio, column);
    // How many of the kept tokens use an expert: from the surface to the ink, one hue. The square root keeps the rare ones visible.
    context.fillStyle = color("--panel2");
    for (let l = 0; l < routedLayers; ++l) context.fillRect(margin.left, margin.top + l * rowHeight, plot, rowHeight - 2);
    context.fillStyle = color("--text");
    for (let l = 0; l < routedLayers; ++l)
        for (let x = 0; x < experts; ++x) {
            const used = view.use[l * experts + x];
            if (!used) continue;
            context.globalAlpha = 0.08 + 0.52 * Math.sqrt(used / view.tokens.length);
            context.fillRect(margin.left + x * column, margin.top + l * rowHeight, left, rowHeight - 2);
        }
    context.globalAlpha = 1;
    // The experts of the token. Those of the processor are half as tall: the colour is not the only mark.
    const mark = Math.max(3, column), card = color("--vram"), processor = color("--ram");
    token.chosen.forEach((value, i) => {
        const l = Math.floor(i / expertsPerToken), x = margin.left + (expertOf(value) + 0.5) * column - mark / 2, y = margin.top + l * rowHeight, low = onProcessor(value);
        context.fillStyle = low ? processor : card;
        context.fillRect(x, low ? y + (rowHeight - 2) / 2 : y, mark, low ? (rowHeight - 2) / 2 : rowHeight - 2);
    });
    context.fillStyle = color("--dim");
    context.font = "10px system-ui, sans-serif";
    context.textBaseline = "middle";
    context.textAlign = "right";
    for (let l = 0; l < routedLayers; l += routedLayers > 12 ? 5 : 3) context.fillText(String(l + 1), margin.left - 6, margin.top + (l + 0.5) * rowHeight);
    context.textBaseline = "alphabetic";
    const ticks = 4;
    for (let i = 0; i <= ticks; ++i) {
        const x = Math.min(experts - 1, Math.round(i * experts / ticks));
        context.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
        context.fillText(`${i === 0 ? "expert " : ""}${fr0.format(x)}`, margin.left + (i === 0 ? 0 : i === ticks ? plot : (x + 0.5) * column), height - 4);
    }
}

function hoverGrid(event) {
    const e = view.elements, token = shownToken();
    if (!token) return;
    const { routedLayers, expertsPerToken, experts } = view.shape, box = e.grid.getBoundingClientRect();
    const l = Math.floor((event.clientY - box.top - margin.top) / rowHeight), column = (box.width - margin.left - margin.right) / experts, at = (event.clientX - box.left - margin.left) / column;
    if (l < 0 || l >= routedLayers || at < 0 || at >= experts) { e.tip.hidden = true; return; }
    // The nearest expert of the token within six pixels, else the one under the pointer: a column may be thinner than a pixel.
    const row = [...token.chosen.subarray(l * expertsPerToken, (l + 1) * expertsPerToken)];
    const near = row.map((value, rank) => ({ value, rank, away: Math.abs(expertOf(value) + 0.5 - at) * column })).sort((a, b) => a.away - b.away)[0];
    const chosen = near && near.away <= 6 ? near : null;
    const expert = chosen ? expertOf(chosen.value) : Math.floor(at);
    tip(event, [
        `Expert ${expert}, couche ${l + 1}`,
        chosen ? `poids ${fr.format(token.weights[l * expertsPerToken + chosen.rank] * 100)} %, ${onProcessor(chosen.value) ? "sur le processeur" : "sur la carte"}` : "pas employé par ce token",
        `employé par ${percent(view.use[l * experts + expert], view.tokens.length)} des tokens gardés`,
    ]);
}

function tip(event, [first, ...rest]) {
    const e = view.elements.tip, box = view.elements.content.parentElement.getBoundingClientRect(), body = view.elements.content.parentElement;
    e.replaceChildren(h("b", {}, first), ...rest.map(line => h("span", {}, line)));
    e.hidden = false;
    e.style.left = `${Math.max(0, Math.min(event.clientX - box.left + 12, box.width - e.offsetWidth - 4))}px`;
    e.style.top = `${event.clientY - box.top + body.scrollTop + (event.clientY + e.offsetHeight + 24 > box.bottom ? -e.offsetHeight - 12 : 14)}px`;
}

// --- Norms: one small chart per stream, on the same scale ----------------------------------------------------------------

const SVG = "http://www.w3.org/2000/svg";
const svg = (tag, attributes = {}, ...children) => {
    const element = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    element.append(...children);
    return element;
};

function paintStreams(token) {
    const e = view.elements, { layers, streams } = view.shape;
    const values = [...token.norms].filter(v => v > 0);
    if (!values.length) { e.streams.replaceChildren(); return; }
    // Norms span several powers of ten from the first layer to the last: the scale is logarithmic, the same for every stream.
    const low = Math.floor(Math.log10(Math.min(...values))), high = Math.max(low + 1, Math.ceil(Math.log10(Math.max(...values))));
    const columns = e.streams.clientWidth >= 640 ? Math.min(streams, 3) : 1;
    const width = Math.max(160, Math.floor((e.streams.clientWidth - (columns - 1) * 14) / columns)), height = 130, box = { left: 44, right: 8, top: 8, bottom: 20 };
    const x = l => box.left + (layers > 1 ? l / (layers - 1) : 0) * (width - box.left - box.right);
    const y = v => box.top + (high - Math.log10(Math.max(v, 10 ** low))) / (high - low) * (height - box.top - box.bottom);
    e.streams.style.gridTemplateColumns = `repeat(${columns}, minmax(0, 1fr))`;
    e.streams.replaceChildren(...Array.from({ length: streams }, (_, s) => {
        const at = l => token.norms[l * streams + s];
        const line = Array.from({ length: layers }, (_, l) => `${x(l).toFixed(1)},${y(at(l)).toFixed(1)}`).join(" ");
        const cross = svg("line", { class: "cross", y1: box.top, y2: height - box.bottom, visibility: "hidden" }), dot = svg("circle", { class: "dot", r: 4, visibility: "hidden" });
        const grid = Array.from({ length: high - low + 1 }, (_, i) => low + i).flatMap(power => [
            svg("line", { class: "grid", x1: box.left, x2: width - box.right, y1: y(10 ** power), y2: y(10 ** power) }),
            svg("text", { class: "tick", x: box.left - 6, y: y(10 ** power) + 3, "text-anchor": "end" }, (10 ** power).toLocaleString("fr-FR", { maximumSignificantDigits: 1 }))]);
        const drawing = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `Flux ${s + 1} : norme de ${norm(at(0))} après la première couche, ${norm(at(layers - 1))} après la dernière. Échelle logarithmique.` },
            ...grid, svg("text", { class: "tick", x: box.left, y: height - 5 }, "couche 1"), svg("text", { class: "tick", x: width - box.right, y: height - 5, "text-anchor": "end" }, String(layers)),
            cross, svg("polyline", { class: "line", points: line }), dot);
        const leave = () => { cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); e.tip.hidden = true; };
        drawing.addEventListener("pointermove", event => {
            const inside = event.clientX - drawing.getBoundingClientRect().left;
            const l = Math.max(0, Math.min(layers - 1, Math.round((inside - box.left) / (width - box.left - box.right) * (layers - 1))));
            for (const [name, value] of [["x1", x(l)], ["x2", x(l)], ["visibility", "visible"]]) cross.setAttribute(name, value);
            for (const [name, value] of [["cx", x(l)], ["cy", y(at(l))], ["visibility", "visible"]]) dot.setAttribute(name, value);
            tip(event, [norm(at(l)), `flux ${s + 1}, après la couche ${l + 1}`]);
        });
        drawing.addEventListener("pointerleave", leave);
        return h("figure", {}, h("figcaption", { class: "dim small" }, `Flux ${s + 1}`), drawing);
    }));
}

/** Every value of the token as text: what the two drawings show, readable without them. */
function paintTable(token) {
    const { layers, streams, routedLayers, expertsPerToken } = view.shape;
    const table = (caption, head, rows) => h("table", { class: "model-table" }, h("caption", { class: "dim small" }, caption), h("thead", {}, h("tr", {}, ...head.map(t => h("th", { scope: "col" }, t)))), h("tbody", {}, ...rows));
    view.elements.table.replaceChildren(
        table("Experts choisis, du plus fort au plus faible, avec leur poids. « P » : calculé par le processeur.", ["Couche à experts", "Experts"], Array.from({ length: routedLayers }, (_, l) => h("tr", {}, h("th", { scope: "row" }, l + 1),
            h("td", {}, Array.from({ length: expertsPerToken }, (_, k) => { const i = l * expertsPerToken + k, value = token.chosen[i]; return `${expertOf(value)}${onProcessor(value) ? " P" : ""} (${fr0.format(token.weights[i] * 100)} %)`; }).join(", "))))),
        table("Norme de chaque flux après chaque couche", ["Couche", ...Array.from({ length: streams }, (_, s) => `Flux ${s + 1}`)], Array.from({ length: layers }, (_, l) => h("tr", {}, h("th", { scope: "row" }, l + 1),
            ...Array.from({ length: streams }, (_, s) => h("td", { class: "num" }, norm(token.norms[l * streams + s])))))), ...latent.tables());
}
