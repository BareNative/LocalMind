// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — ui
// Role: The panels that follow a request live (reasoning, tools, engine): one event stream in, one view per panel; a panel can be detached into a window of its own.
// Thread: browser main thread | Alloc: heap
// LLM: The events are those of onGeneration (Api.hpp): token, phase, stats, tool_call, tool_result, done. A panel only reads them; it never calls the services except to ask for a tool decision

import { fr, fr0, h } from "/dom.js";

const panels = [];

/** Registers a panel: `build()` returns its body, `onEvent(event)` updates it. */
export function definePanel(panel) {
    panels.push(panel);
    return panel;
}

export function publish(event) {
    for (const panel of panels) {
        try { panel.onEvent(event); } catch (error) { console.error(error); }
    }
}

const detached = new URLSearchParams(location.search).get("panel");
if (detached) document.documentElement.classList.add("detached");

/** Draws the panels in the container: all of them docked, or only the one a detached window was opened for. */
export function mountPanels(container) {
    container.replaceChildren();
    for (const panel of panels) {
        if (detached && detached !== panel.id) continue;
        const body = panel.build();
        const detach = detached ? null : h("button", { type: "button", class: "detach", title: "Ouvrir ce panneau dans sa propre fenêtre", onclick: () => detachPanel(panel.id) }, "Détacher");
        container.append(h("article", { class: `card panel panel-${panel.id}`, id: `panel-${panel.id}`, "aria-labelledby": `panel-${panel.id}-title` },
            h("header", {}, h("h3", { id: `panel-${panel.id}-title` }, panel.title), detach), body));
    }
}

function detachPanel(id) {
    const url = `${location.pathname}?panel=${encodeURIComponent(id)}`;
    // Where the window cannot be opened (a native window may refuse), the panel stays docked.
    const opened = window.open(url, `localmind-${id}`, "popup,width=640,height=720");
    if (!opened) alert("Cette fenêtre ne peut pas ouvrir de nouvelle fenêtre : le panneau reste dans la page.");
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
