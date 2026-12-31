// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — ui
// Role: Panel of the settings of speed and memory: each one drawn on the part of the machine it acts on, automatic or chosen by hand, with what was measured of it.
// Thread: browser main thread | Alloc: heap
// LLM: Every setting the services declare is shown, none is named here but for its illustration; a hand-made choice always wins and "automatic" is one action; text is set as text

import { $, fr, fr0, h } from "/dom.js";
import { icon } from "/machine.js";

const GiB = 2 ** 30;
const parts = [
    ["cpu", "cpu", "Processeur", "Calcul sur les cœurs du processeur."],
    ["ram", "ram", "Mémoire vive", "Poids et caches gardés en RAM."],
    ["gpu", "gpu", "GPU", "Calcul sur la carte graphique."],
    ["vram", "gpu", "Mémoire du GPU", "Ce que la carte garde de poids et d'experts."],
    ["ssd", "ssd", "Stockage", "Poids lus du SSD pendant le calcul."],
];
const illustrations = {
    device: "set-device", deviceApi: "set-device", rowsPerGroup: "set-device", threads: "set-threads", promptThreads: "set-prompt", vramGiB: "set-vram", expertRamGiB: "set-ram", keptMiB: "set-ram", missingExperts: "set-vram", contextTokens: "set-context",
    promptChunk: "set-chunk", mtp: "set-mtp", draftTokens: "set-draft", draftRepeats: "set-draft", repeatTokens: "set-draft", prefetch: "set-prefetch", packedTrunk: "set-pack", wholeTrunk: "set-pack", sixBitTrunk: "set-pack", pairedExperts: "set-programs", devicePrograms: "set-programs",
    fp8Emulation: "set-precision", integerExperts: "set-int8",
};
const results = {
    identical: ["même résultat", "Le résultat est le même bit pour bit."],
    tolerance: ["écart numérique possible", "Le résultat peut différer par des arrondis, pas par le sens."],
    different: ["change les résultats", "Ce réglage change ce que le modèle répond : il n'est jamais choisi automatiquement."],
};
const sources = { manual: "choisi par vous", request: "demandé au chargement", measured: "mesuré", automatic: "automatique" };
const choiceNames = { auto: "automatique", on: "oui", off: "non", vulkan: "Vulkan", cuda: "CUDA", hip: "HIP", metal: "Metal", d3d12: "Direct3D 12", processor: "processeur", link: "GPU, par son lien" };

const ratio = x => x == null ? "–" : `×${fr.format(x)}`;
const signedGiB = bytes => `${bytes >= 0 ? "+" : "−"}${fr.format(Math.abs(bytes) / GiB)} Gio`;

/** The value of a setting as text. */
function shown(setting, value) {
    if (value == null) return "automatique";
    if (setting.type === "boolean") return value ? "oui" : "non";
    if (setting.type === "device") return value === "cpu" ? "processeur" : `GPU ${value}`;
    if (setting.type === "choice") return choiceNames[value] ?? String(value);
    if (setting.id === "threads" || setting.id === "promptThreads") return value === 0 ? "automatique" : String(value);
    if ((setting.id === "rowsPerGroup" || setting.id === "promptChunk") && value === 0) return "automatique";
    if (setting.id === "vramGiB" || setting.id === "expertRamGiB") return value === 0 || value == null ? "selon le plan" : `${fr.format(value)} Gio`;
    return `${fr0.format(value)}${setting.unit ? " " + setting.unit : ""}`;
}

export function createSettingsPanel(root, call, { reload, models, loaded }) {
    let repository = null, picked = false, state = null, busy = false, token = 0;
    const status = h("p", { class: "dim small", role: "status", "aria-live": "polite" });

    async function refresh() {
        const wanted = repository;
        if (!wanted) { state = null; render(); return; }
        const mine = ++token;
        try {
            const result = await call("settings", { repository: wanted });
            if (mine === token) { state = result; render(); }
        } catch (error) { if (mine === token) { state = null; render(error.message); } }
    }

    /** Shows the settings of a model. Those of another leave first: a control still there would set a value of one model for the other. */
    function show(name) {
        if (name !== repository) { repository = name; state = null; render(); }
        refresh();
    }

    async function choose(arguments_) {
        if (busy) return;
        busy = true;
        const target = repository;
        status.textContent = "Enregistrement…";
        try {
            const result = await call("setSetting", { repository: target, ...arguments_ });
            if (repository === target) { state = result; status.textContent = ""; }   // the model may have been switched meanwhile
        } catch (error) { if (repository === target) status.textContent = `Réglage refusé : ${error.message}`; }
        busy = false;
        render();
    }

    /** The control of a setting that is chosen by hand. */
    function control(setting, onChange) {
        const value = setting.manual ?? (setting.value ?? setting.default);
        const id = `set-${setting.id}`;
        if (setting.type === "boolean")
            return h("label", { class: "inline" }, h("input", { id, type: "checkbox", checked: !!value, onchange: event => onChange(event.target.checked) }), "activé");
        if (setting.type === "choice")
            return h("select", { id, "aria-label": setting.label, onchange: event => onChange(event.target.value) },
                ...setting.choices.filter(c => c !== "auto").map(c => h("option", { value: c, selected: c === value }, choiceNames[c] ?? c)));
        if (setting.type === "device")
            return h("select", { id, "aria-label": setting.label, onchange: event => onChange(event.target.value === "cpu" ? "cpu" : Number(event.target.value)) },
                h("option", { value: "cpu", selected: value === "cpu" }, "Processeur seul"),
                ...state.devices.map(d => h("option", { value: d.index, selected: value === d.index }, `GPU ${d.index} — ${d.name}`)));
        const integer = setting.type === "integer";
        return h("input", { id, type: "number", min: setting.minimum, max: setting.maximum || undefined, step: integer ? 1 : 0.5, value: value ?? 0, "aria-label": `${setting.label}${setting.unit ? " en " + setting.unit : ""}`,
                            onchange: event => { const n = Number(event.target.value); if (Number.isFinite(n)) onChange(integer ? Math.round(n) : n); } });
    }

    /** What the last search measured of a setting alone: the gain or the loss of each value tried, memory included. */
    function measuredEffect(setting) {
        const rows = setting.effects ?? [], unmeasured = setting.unmeasured ?? [];
        if (!rows.length && !unmeasured.length && !setting.why) return h("p", { class: "dim small" }, "Pas encore mesuré sur cette machine : lancez un benchmark avec recherche (--benchmark --optimise).");
        return h("div", { class: "effects" },
            setting.why ? h("p", { class: "gain" }, setting.why.reason) : null,
            rows.length ? h("table", {},
                h("caption", { class: "dim small" }, `Essais isolés, mesurés le ${state.measuredOn ?? ""}`.trim()),
                h("thead", {}, h("tr", {}, ...["Valeur", "Lecture du prompt", "Génération", "RAM", "VRAM", "Verdict"].map(t => h("th", { scope: "col" }, t)))),
                h("tbody", {}, ...rows.map(r => h("tr", { class: (r.prompt != null && r.prompt < .98) || (r.generation != null && r.generation < .98) ? "loss" : "" },
                    h("td", {}, shown(setting, r.value)), h("td", { class: "num" }, ratio(r.prompt)), h("td", { class: "num" }, ratio(r.generation)),
                    h("td", { class: "num" }, signedGiB(r.ramBytes)), h("td", { class: "num" }, signedGiB(r.vramBytes)),
                    h("td", {}, [r.kept ? `Gardée. ${r.reason}` : r.reason, r.diverged ? "Réponse différente." : ""].filter(Boolean).join(" ")))))) : null,
            ...unmeasured.map(r => h("p", { class: "dim" }, `${shown(setting, r.value)}, pas mesurée. ${r.reason}`)));
    }

    function settingView(setting) {
        const off = !!setting.unavailable;
        const manual = setting.manual != null;
        const [resultText, resultTitle] = results[setting.results];
        const name = `mode-${setting.id}`;
        const mode = (value, text) => h("label", { class: "inline" },
            h("input", { type: "radio", name, value, checked: (value === "manual") === manual, disabled: off || busy,
                         onchange: () => value === "auto" ? choose({ id: setting.id, value: null }) : choose({ id: setting.id, value: setting.manual ?? setting.value ?? setting.default }) }), text);
        return h("fieldset", { class: `setting${off ? " off" : ""}`, disabled: off },
            h("legend", {}, setting.label),
            h("div", { class: "setting-body" },
                icon(illustrations[setting.id] ?? "set-device", "setting-icon"),
                h("div", { class: "setting-text" },
                    h("p", {}, setting.description),
                    h("p", { class: "badges" },
                        h("span", { class: `badge res-${setting.results}`, title: resultTitle }, resultText),
                        setting.reload ? h("span", { class: "badge", title: "Le modèle se recharge pour que ce réglage change." }, "rechargement") : h("span", { class: "badge ok", title: "Appliqué à chaud, sans recharger." }, "à chaud"),
                        h("span", { class: `badge src-${setting.source}` }, sources[setting.source] ?? setting.source)),
                    off ? h("p", { class: "why-off" }, `Indisponible : ${setting.unavailable}`) : h("div", { class: "mode" },
                        h("div", { role: "radiogroup", "aria-label": `Mode de ${setting.label}`, class: "radios" }, mode("auto", "Automatique"), mode("manual", "Manuel")),
                        manual ? control(setting, value => choose({ id: setting.id, value })) : null),
                    h("p", { class: "value" }, h("span", { class: "dim" }, state.loaded ? "En usage : " : "À la prochaine charge : "), h("b", {}, shown(setting, setting.value))),
                    setting.pendingReload ? h("p", { class: "pending", role: "status" }, "Ce choix attend un rechargement du modèle.") : null,
                    off ? null : h("details", { class: "measure" }, h("summary", {}, "Effet mesuré"), measuredEffect(setting)))));
    }

    function render(problem) {
        const children = [];
        const names = models();
        const select = h("select", { id: "settings-model", "aria-label": "Modèle dont les réglages sont affichés", onchange: event => { picked = true; show(event.target.value); } },
            ...names.map(name => h("option", { value: name, selected: name === repository }, name)));
        const hasManual = state?.settings.some(s => s.manual != null);
        children.push(h("div", { class: "settings-bar" },
            h("label", {}, "Modèle ", select),
            h("button", { disabled: busy || !hasManual, onclick: () => choose({ reset: true }) }, "Tout remettre en automatique"),
            state?.pendingReloadAny || state?.settings.some(s => s.pendingReload) ? h("button", { class: "primary", onclick: async () => { await reload(repository); refresh(); } }, "Recharger le modèle") : null,
            status));
        if (problem) children.push(h("p", { class: "error", role: "alert" }, problem));
        if (!repository || !state) children.push(h("p", { class: "dim" }, names.length ? "Lecture des réglages…" : "Aucun modèle sur cette machine : téléchargez-en un pour régler son exécution."));
        else {
            if (state.warnings.length) children.push(h("ul", { class: "warnings", role: "alert" }, ...state.warnings.map(w => h("li", {}, w))));
            if (state.memory?.tokensPerSecond) children.push(h("p", { class: "dim small" },
                `Placement avec ces réglages : ≈ ${fr.format(state.memory.tokensPerSecond)} tokens/s estimés, ${fr.format(state.memory.vramBytes / GiB)} Gio en VRAM, ${fr.format(state.memory.ramBytes / GiB)} Gio en RAM (estimation, pas une mesure).`));
            const groups = parts.map(([id, iconName, title, text]) => {
                const mine = state.settings.filter(s => s.part === id);
                if (!mine.length) return null;
                return h("section", { class: `setting-group part-${id}`, "aria-label": title },
                    h("header", {}, icon(iconName), h("div", {}, h("h3", {}, title), h("p", { class: "dim small" }, text))),
                    ...mine.map(settingView));
            });
            children.push(h("div", { class: "setting-groups" }, ...groups));
        }
        root.replaceChildren(...children);
    }

    return {
        /** The models to choose from changed, or the loaded one did. */
        update() {
            const names = models(), known = repository && names.includes(repository);
            // A model picked by hand stays; otherwise the loaded one, which may be known after the list of the models.
            if (!known) picked = false;
            show(picked ? repository : loaded() ?? (known ? repository : names[0] ?? null));
        },
        select(name) { picked = true; show(name); },
    };
}
