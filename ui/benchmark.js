// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — ui
// Role: Benchmark from the interface: start it with its expected duration, follow and cancel it, then compare the configurations measured and the effect of each setting alone.
// Thread: browser main thread | Alloc: heap
// LLM: Every figure is a measurement kept on this machine or says it is an estimate; each chart has the table of its values next to it; colour is never the only mark (labels, hatching)

import { fr, fr0, h } from "/dom.js";

const GiB = 2 ** 30;
const reasons = { machine: "la machine", driver: "le pilote", model: "le modèle", version: "la version de LocalMind", build: "la compilation de LocalMind", prompts: "les prompts du benchmark" };
const levels = [["quick", "Rapide (2 prompts, 3 courses)"], ["thorough", "Complet (6 prompts, 5 courses)"]];

const gio = bytes => bytes == null ? "–" : `${fr.format(bytes / GiB)} Gio`;
const signedGio = bytes => bytes == null ? "–" : `${bytes >= 0 ? "+" : "−"}${fr.format(Math.abs(bytes) / GiB)} Gio`;
const speed = figure => figure?.median > 0 ? `${fr.format(figure.median)} tokens/s` : "–";
const range = figure => figure?.median > 0 ? `${fr.format(figure.min)} – ${fr.format(figure.max)}` : "–";
const ratio = x => x == null ? "–" : `×${fr.format(x)}`;
const duration = seconds => seconds >= 5400 ? `${fr.format(seconds / 3600)} h` : seconds >= 90 ? `${fr0.format(seconds / 60)} min` : `${fr0.format(seconds)} s`;
const dateText = iso => iso ? iso.replace("T", " ").replace("Z", " UTC") : "";
const canonical = object => JSON.stringify(Object.fromEntries(Object.entries(object ?? {}).sort(([a], [b]) => a < b ? -1 : 1)));

function valueText(value) {
    if (value === true) return "oui";
    if (value === false) return "non";
    if (value === "cpu") return "processeur";
    return String(value);
}

export function createBenchmarkPanel(root, call, { models, loaded, changed }) {
    let repository = null, picked = false;   // picked: chosen here by hand, no longer the model that is loaded
    let level = "quick", search = true, reference = true;
    let records = [], current = 0, other = -1, labels = {}, planEstimate = null;
    let running = null, startedAt = 0, estimate = null, message = "", token = 0, observed = false, failure = "";

    const run = h("div", { class: "bench-run" });
    const results = h("div", { class: "bench-results" });
    root.replaceChildren(run, results);

    async function load() {
        const wanted = repository;
        if (!wanted) { records = []; renderResults(); return; }
        const mine = ++token;
        try {
            const [kept, state] = await Promise.all([call("benchmarkResults", { repository: wanted }), call("settings", { repository: wanted })]);
            if (mine !== token) return;
            failure = "";
            records = kept.records.slice().reverse();   // the newest first
            labels = Object.fromEntries(state.settings.map(s => [s.id, s.label]));
            planEstimate = state.memory?.tokensPerSecond ?? null;
            current = Math.min(current, Math.max(0, records.length - 1));
            if (other >= records.length) other = -1;
        } catch (error) { if (mine === token) { records = []; failure = `Les mesures gardées n'ont pas pu être lues : ${error.message}`; } }
        if (mine === token) renderResults();
    }

    async function refreshEstimate() {
        estimate = null;
        renderRun();
        if (!repository) return;
        const wanted = [repository, level, search, reference].join();
        try {
            const result = await call("benchmarkEstimate", { repository, level, optimise: search, reference });
            if (wanted === [repository, level, search, reference].join()) { estimate = result; renderRun(); }
        } catch (error) { if (wanted === [repository, level, search, reference].join()) { estimate = { error: error.message }; renderRun(); } }
    }

    async function start() {
        if (running) return;
        message = "";
        const target = repository;
        running = { repository: target, fraction: 0, stage: "démarrage" };
        startedAt = Date.now();
        renderRun();
        try {
            const result = await call("benchmark", { repository: target, level, optimise: search, reference });
            if (result.cancelled) message = "Mesure interrompue : ce qui était mesuré est gardé.";
            else if (result.restoreError) message = `Le modèle précédent n'a pas pu être rechargé : ${result.restoreError}`;
            if (result.saved === false) message += " Les résultats n'ont pas pu être enregistrés.";
        } catch (error) { message = `Mesure impossible : ${error.message}`; }
        running = null;
        current = 0;
        renderRun();
        await load();
        changed();   // the choice that was measured is now the one a load applies
    }

    function renderRun() {
        const names = models();
        const select = h("select", { id: "bench-model", "aria-label": "Modèle à mesurer", disabled: !!running,
            onchange: event => { repository = event.target.value; picked = true; current = 0; other = -1; load(); refreshEstimate(); } },
            ...names.map(name => h("option", { value: name, selected: name === repository }, name)));
        const form = h("div", { class: "bench-form" },
            h("label", {}, "Modèle ", select),
            h("label", {}, "Niveau ", h("select", { disabled: !!running, "aria-label": "Niveau de la mesure", onchange: event => { level = event.target.value; refreshEstimate(); } },
                ...levels.map(([value, text]) => h("option", { value, selected: value === level }, text)))),
            h("div", { role: "radiogroup", "aria-label": "Ce qui est mesuré", class: "radios" },
                h("label", { class: "inline" }, h("input", { type: "radio", name: "bench-mode", checked: search, disabled: !!running, onchange: () => { search = true; refreshEstimate(); } }), "Chercher les réglages les plus rapides"),
                h("label", { class: "inline" }, h("input", { type: "radio", name: "bench-mode", checked: !search, disabled: !!running, onchange: () => { search = false; refreshEstimate(); } }), "Mesurer les réglages actuels")),
            h("label", { class: "inline" }, h("input", { type: "checkbox", checked: reference, disabled: !!running, onchange: event => { reference = event.target.checked; refreshEstimate(); } }), "Mesurer aussi la référence (processeur seul)"));
        const children = [form];
        if (estimate && !estimate.error && !running)
            children.push(h("p", { class: "dim small" }, `Durée attendue : environ ${duration(estimate.expectedSeconds)} pour ${estimate.configurations} configuration${estimate.configurations > 1 ? "s" : ""}. C'est une estimation faite à partir du plan de placement ; la mesure peut durer plus longtemps. Le modèle chargé est déchargé pendant la mesure, puis rechargé.`));
        if (estimate?.error && !running) children.push(h("p", { class: "error", role: "alert" }, estimate.error));
        const actions = h("div", { class: "bench-actions" },
            h("button", { class: "primary", disabled: !!running || !repository || !estimate || !!estimate.error, onclick: start }, estimate || running ? "Lancer la mesure" : "Estimation de la durée…"),
            running ? h("button", { onclick: () => call("cancelBenchmark").catch(() => {}) }, "Annuler") : null);
        children.push(actions);
        if (running) {
            const elapsed = (Date.now() - startedAt) / 1000;
            const fraction = running.fraction ?? 0;
            children.push(h("div", { class: "progress", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": Math.round(100 * fraction), "aria-label": "Avancement de la mesure" },
                h("i", { style: `width:${100 * fraction}%` }), h("span", {}, `${fr0.format(100 * fraction)} % · ${running.stage ?? ""}`)),
                h("p", { class: "dim small", role: "status" }, `${duration(elapsed)} écoulées` + (running.expectedSeconds ? ` sur ≈ ${duration(running.expectedSeconds)} annoncées (estimation)` : "") +
                    (fraction > 0.05 ? ` · reste ≈ ${duration(elapsed * (1 - fraction) / fraction)}` : "")));
        }
        if (message) children.push(h("p", { class: message.startsWith("Mesure impossible") ? "error" : "dim", role: "status" }, message));
        run.replaceChildren(...children);
    }

    // --- Results -----------------------------------------------------------------------------------------------------

    function describe(config, index, result) {
        if (result.reference && index === 0) return "Référence : processeur seul, sans prédiction multi-tokens";
        const entries = Object.entries(config.settings ?? {});
        if (!entries.length) return "Ce que LocalMind charge";
        return entries.map(([id, value]) => `${labels[id] ?? id} = ${valueText(value)}`).join(" ; ");
    }

    /** The configurations of a record as rows: label, figures and the marks (reference, chosen). */
    function rowsOf(record) {
        const result = record.result;
        const choice = result.choice;
        const chosen = choice ? canonical({ ...(choice.under?.fixed ?? {}), ...(choice.values ?? {}) }) : null;
        const seen = new Map();   // the same settings measured twice are two rows, matched across runs by their rank
        return result.configurations.map((config, index) => ({
            key: (() => { const settings = canonical(config.settings), rank = seen.get(settings) ?? 0; seen.set(settings, rank + 1); return `${settings}#${rank}`; })(), label: describe(config, index, result), config,
            isReference: !!result.reference && index === 0,
            isChosen: chosen != null && !(result.reference && index === 0) && canonical(config.settings) === chosen,
        }));
    }

    /** The marks of one measurement of a configuration; `tag` says which run when two are compared. */
    function mark(row, tag) {
        const named = text => tag ? `${text} (${tag})` : text;
        return [row.isReference ? h("span", { class: "badge" }, named("référence")) : null, row.isChosen ? h("span", { class: "badge ok" }, named("choisi")) : null,
            row.config.error ? h("span", { class: "badge res-different", title: row.config.error }, named("échec")) : null,
            row.config.dropped ? h("span", { class: "badge" }, named("abandonné après une course")) : null,
            row.config.stable === false ? h("span", { class: "badge res-tolerance", title: "Les courses d'une même configuration n'ont pas donné les mêmes tokens." }, named("instable")) : null];
    }

    /**
     * A bar chart in HTML: a bar per row, from zero, with the spread of the runs as a whisker when given; a row may carry several
     * series (one per run compared). The table of the same values follows, and the chart says what it shows to a screen reader.
     */
    function chart({ title, caption, unit, rows, series, format, columns, summary }) {
        const top = Math.max(1e-9, ...rows.flatMap(r => series.map((_, i) => r.values[i]?.max ?? r.values[i]?.value ?? 0)));
        const body = rows.map(row => h("div", { class: "crow" },
            h("div", { class: "clabel" }, row.label, ...(row.marks?.() ?? [])),
            h("div", { class: "ctracks" }, ...series.map((s, i) => {
                const v = row.values[i];
                if (!v || v.value == null) return h("div", { class: "ctrack none" }, h("span", { class: "cvalue" }, "non mesuré"));
                return h("div", { class: "ctrack" },
                    h("i", { class: `cfill s${i} ${row.style ?? ""}`, style: `width:${100 * v.value / top}%` }),
                    v.min != null ? h("b", { class: "cwhisker", style: `left:${100 * v.min / top}%;width:${Math.max(0.4, 100 * (v.max - v.min) / top)}%` }) : null,
                    h("span", { class: "cvalue" }, format(v.value), series.length > 1 ? h("small", {}, ` ${s}`) : null));
            }))));
        const table = h("table", {}, h("caption", { class: "dim small" }, `Valeurs de « ${title} »`),
            h("thead", {}, h("tr", {}, ...columns.map(c => h("th", { scope: "col" }, c)))),
            h("tbody", {}, ...rows.map(r => h("tr", {}, h("th", { scope: "row" }, r.label, " ", ...(r.marks?.() ?? [])), ...r.cells.map(c => h("td", { class: "num" }, c))))));
        return h("figure", { class: "chart" }, h("figcaption", {}, h("b", {}, title), h("span", { class: "dim small" }, caption)),
            h("div", { class: "chart-body", role: "img", "aria-label": `${title}. ${summary}` }, ...body),
            series.length > 1 ? h("p", { class: "dim small" }, series.map((s, i) => h("span", { class: "key" }, h("i", { class: `cfill s${i}` }), s))) : null,
            h("details", { open: true }, h("summary", {}, "Tableau des valeurs"), table));
    }

    function renderResults() {
        if (failure) {
            results.replaceChildren(h("p", { class: "error", role: "alert" }, failure));
            return;
        }
        if (!records.length) {
            results.replaceChildren(h("p", { class: "dim" }, repository ? "Aucune mesure gardée pour ce modèle sur cette machine. Lancez-en une ci-dessus." : "Aucun modèle sur cette machine."));
            return;
        }
        const record = records[current], against = other >= 0 ? records[other] : null;
        const label = (r, i) => `${dateText(r.date)}${r.stale.length ? " (périmée)" : ""}${r.result.choice ? " — recherche" : ""}${i === 0 ? " — la plus récente" : ""}`;
        const picks = h("div", { class: "bench-form" },
            h("label", {}, "Mesure ", h("select", { "aria-label": "Mesure affichée", onchange: event => { current = Number(event.target.value); if (other === current) other = -1; renderResults(); } },
                ...records.map((r, i) => h("option", { value: i, selected: i === current }, label(r, i))))),
            h("label", {}, "Comparer avec ", h("select", { "aria-label": "Mesure de comparaison", onchange: event => { other = Number(event.target.value); renderResults(); } },
                h("option", { value: -1, selected: other < 0 }, "aucune"), ...records.map((r, i) => i === current ? null : h("option", { value: i, selected: i === other }, label(r, i))))),
            h("button", { onclick: () => exportRecords() }, "Exporter (JSON)"));
        const out = [picks];
        for (const r of [record, against]) if (r?.stale.length)
            out.push(h("p", { class: "warnings", role: "alert" }, `La mesure du ${dateText(r.date)} est périmée : ${r.stale.map(s => reasons[s] ?? s).join(", ")} ${r.stale.length > 1 ? "ont" : "a"} changé depuis. Elle est montrée à titre d'information et n'est plus utilisée pour choisir les réglages.`));

        const rowsA = rowsOf(record), rowsB = against ? rowsOf(against) : [];
        const keys = [...new Set([...rowsA.map(r => r.key), ...rowsB.map(r => r.key)])];
        const find = (rows, key) => rows.find(r => r.key === key);
        const series = against ? [`A : ${dateText(record.date)}`, `B : ${dateText(against.date)}`] : ["mesuré"];
        const lines = keys.map(key => {
            const a = find(rowsA, key), b = find(rowsB, key), first = a ?? b;
            return { key, label: first.label, marks: () => a && b ? [...mark(a, "A"), ...mark(b, "B")] : mark(first), style: first.isReference ? "reference" : "", runs: [a, b] };
        });
        const figure = (row, pick) => row && !row.config.error ? pick(row.config) : null;
        const speedValues = field => line => [figure(line.runs[0], c => c[field]), figure(line.runs[1], c => c[field])].slice(0, series.length)
            .map(f => f?.median > 0 ? { value: f.median, min: f.min, max: f.max } : null);
        const generation = speedValues("tokensPerSecond"), prompt = speedValues("promptTokensPerSecond");
        const faster = (valuesOf) => { const ok = lines.map(l => ({ l, v: valuesOf(l)[0]?.value ?? 0 })).filter(x => x.v > 0).sort((x, y) => y.v - x.v); return ok[0]; };
        const best = faster(generation), base = lines.find(l => l.runs[0]?.isReference), usual = lines.find(l => l.runs[0] && !l.runs[0].isReference && !Object.keys(l.runs[0].config.settings ?? {}).length);

        if (best) {
            const bestValue = generation(best.l)[0].value;
            const baseValue = base ? generation(base)[0]?.value : null, usualValue = usual ? generation(usual)[0]?.value : null;
            out.push(h("p", { class: "verdict" }, h("b", {}, "Le plus rapide en génération : "), best.l.label, ` — ${fr.format(bestValue)} tokens/s`,
                usualValue && best.l !== usual ? `, ${fr.format(bestValue / usualValue)} fois ce que LocalMind charge sans réglage mesuré` : "",
                baseValue && best.l !== base ? `, ${fr.format(bestValue / baseValue)} fois la référence` : "",
                `. Mémoire : ${gio(best.l.runs[0]?.config.peakRamBytes)} de RAM au pic, ${gio(best.l.runs[0]?.config.vramBytes)} en VRAM.`,
                Object.keys(record.result.choice?.why ?? {}).length ? ` Retenu par la recherche : ${Object.entries(record.result.choice.why).map(([id, w]) => `${labels[id] ?? id} = ${valueText(w.value)} (${w.reason})`).join(" ; ")}`
                    : record.result.choice ? " La recherche n'a trouvé aucune valeur nettement plus rapide que ce que LocalMind charge." : ""));
        }
        if (planEstimate)
            out.push(h("p", { class: "dim small" }, `Pour comparaison, le plan de placement estime ≈ ${fr.format(planEstimate)} tokens/s avec les réglages actuels. C'est une estimation, pas une mesure.`));

        const speedChart = (title, valuesOf, caption) => chart({
            title, caption, unit: "tokens/s", rows: lines.map(l => ({ label: l.label, marks: l.marks, style: l.style, values: valuesOf(l),
                cells: valuesOf(l).flatMap(v => [v ? fr.format(v.value) : "–", v ? `${fr.format(v.min)} – ${fr.format(v.max)}` : "–"]) })),
            series, format: v => `${fr.format(v)} tokens/s`, summary: `${lines.length} configurations ; le plus rapide : ${faster(valuesOf)?.l.label ?? "aucun"}.`,
            columns: ["Configuration", ...series.flatMap(s => against ? [`${s} : médiane`, `${s} : min – max`] : ["Médiane (tokens/s)", "Min – max (tokens/s)"])] });
        out.push(speedChart("Vitesse de génération", generation, "Médiane des courses ; le trait montre le plus lent et le plus rapide."));
        out.push(speedChart("Vitesse de lecture du prompt", prompt, "Médiane des courses ; le trait montre le plus lent et le plus rapide."));

        const memory = (pick) => line => [figure(line.runs[0], c => pick(c)), figure(line.runs[1], c => pick(c))].slice(0, series.length).map(v => v == null ? null : { value: v });
        const ram = memory(c => c.peakRamBytes), vram = memory(c => c.vramBytes);
        out.push(chart({ title: "Mémoire : pic de RAM du processus", caption: "Chargement compris.", unit: "Gio", series,
            rows: lines.map(l => ({ label: l.label, marks: l.marks, style: l.style, values: ram(l), cells: ram(l).map(v => v ? gio(v.value) : "–") })), format: gio,
            summary: `${lines.length} configurations.`, columns: ["Configuration", ...series.map(s => against ? `${s} (Gio)` : "RAM au pic (Gio)")] }));
        out.push(chart({ title: "Mémoire : VRAM prise par le moteur", caption: "Sur la carte graphique ; zéro sur le processeur.", unit: "Gio", series,
            rows: lines.map(l => ({ label: l.label, marks: l.marks, style: l.style, values: vram(l), cells: vram(l).map(v => v ? gio(v.value) : "–") })), format: gio,
            summary: `${lines.length} configurations.`, columns: ["Configuration", ...series.map(s => against ? `${s} (Gio)` : "VRAM (Gio)")] }));
        out.push(effects(record));
        const diverged = rowsA.filter(r => r.config.divergences?.some(d => d.token != null));
        if (diverged.length) out.push(h("p", { class: "dim small" }, "Les configurations suivantes ont donné d'autres tokens que la référence sur au moins un prompt (écarts d'arrondi permis par leur réglage) : " + diverged.map(r => r.label).join(" ; ") + "."));
        results.replaceChildren(...out);
    }

    /** The gain or the loss of each value tried alone, against what had been kept when it was tried: losses are shown as much as gains. */
    function effects(record) {
        const choice = record.result.choice;
        const rows = Object.entries(choice?.effects ?? {}).flatMap(([id, list]) => list.map(e => ({ id, ...e })));
        const unmeasured = Object.entries(choice?.unmeasured ?? {}).flatMap(([id, list]) => list.map(e => h("p", { class: "dim small unmeasured" }, `${labels[id] ?? id} = ${valueText(e.value)}, pas mesurée. ${e.reason}`)));
        if (!rows.length && unmeasured.length) return h("div", {}, ...unmeasured);
        if (!rows.length) return h("p", { class: "dim small" }, record.result.choice ? "Cette mesure n'a gardé aucun essai isolé." : "Cette mesure n'est pas une recherche : lancez « Chercher les réglages les plus rapides » pour voir l'effet de chaque réglage seul.");
        const worst = Math.max(1.05, ...rows.flatMap(r => [r.prompt ?? 1, r.generation ?? 1]), 1 / Math.min(1, ...rows.flatMap(r => [r.prompt ?? 1, r.generation ?? 1])));
        const side = value => {
            if (value == null) return h("div", { class: "dtrack none" }, "non mesuré");
            const pct = 50 * Math.min(1, Math.abs(Math.log(value)) / Math.log(worst));
            const below = value < 1, loss = value < 0.98, gain = value > 1.02;   // within 2 %: no effect worth the name
            return h("div", { class: "dtrack" }, h("i", { class: `dfill ${loss ? "loss" : gain ? "gain" : "flat"}`, style: below ? `right:50%;width:${pct}%` : `left:50%;width:${pct}%` }),
                h("span", { class: "dvalue" }, `${ratio(value)}${loss ? " — perte" : gain ? " — gain" : ""}`));
        };
        const table = h("table", {}, h("caption", { class: "dim small" }, "Valeurs de « Effet de chaque réglage seul »"),
            h("thead", {}, h("tr", {}, ...["Réglage", "Valeur", "Lecture du prompt", "Génération", "RAM", "VRAM", "Réponse", "Verdict"].map(c => h("th", { scope: "col" }, c)))),
            h("tbody", {}, ...rows.map(r => h("tr", { class: (r.prompt != null && r.prompt < .98) || (r.generation != null && r.generation < .98) ? "loss" : "" },
                h("th", { scope: "row" }, labels[r.id] ?? r.id), h("td", {}, valueText(r.value)), h("td", { class: "num" }, ratio(r.prompt)), h("td", { class: "num" }, ratio(r.generation)),
                h("td", { class: "num" }, signedGio(r.ramBytes)), h("td", { class: "num" }, signedGio(r.vramBytes)), h("td", {}, r.diverged ? "différente" : "identique"), h("td", {}, r.kept ? `Gardée. ${r.reason}` : r.reason ?? "–")))));
        return h("figure", { class: "chart" }, h("figcaption", {}, h("b", {}, "Effet de chaque réglage seul"),
                h("span", { class: "dim small" }, "Vitesse de chaque valeur essayée par rapport à ce qui était gardé quand elle l'a été (×1 : aucun effet). Les pertes sont montrées comme les gains.")),
            h("div", { class: "chart-body", role: "img", "aria-label": `Effet de chaque réglage seul : ${rows.length} essais, ${rows.filter(r => (r.generation ?? 1) < .98 || (r.prompt ?? 1) < .98).length} avec une perte.` },
                ...rows.map(r => h("div", { class: "crow" }, h("div", { class: "clabel" }, `${labels[r.id] ?? r.id} = ${valueText(r.value)}`),
                    h("div", { class: "ctracks" }, h("div", { class: "dlabel dim small" }, "prompt"), side(r.prompt), h("div", { class: "dlabel dim small" }, "génération"), side(r.generation))))),
            h("details", { open: true }, h("summary", {}, "Tableau des valeurs"), table), ...unmeasured);
    }

    function exportRecords() {
        const blob = new Blob([JSON.stringify({ repository, records: records.slice().reverse() }, null, 2)], { type: "application/json" });
        const link = h("a", { href: URL.createObjectURL(blob), download: `localmind-benchmark-${repository.replace("/", "--")}.json` });
        document.body.append(link);
        link.click();
        link.remove();
    }

    return {
        /** The models to choose from changed, or the loaded one did. */
        update() {
            const names = models(), known = repository && names.includes(repository);
            // The list of the models may come before the loaded one is known: the first of them is only shown until then.
            const wanted = known && picked ? repository : loaded() ?? (known ? repository : names[0] ?? null);
            if (wanted !== repository || !known) {
                picked = false;
                repository = wanted;
                current = 0;
                other = -1;
                load();
                refreshEstimate();
            } else {
                renderRun();
                load();   // a benchmark puts the model away and loads it back: that is also when its results are new, whoever ran it
            }
        },
        /** The benchmark part of the telemetry: null when none runs. */
        progress(state) {
            if (!state) {
                const was = observed;
                observed = false;
                if (running && running.fromTelemetry) { running = null; renderRun(); }
                if (was && !running) load();   // one that this page did not start ends: its results are new. A page that started it reloads itself
                return;
            }
            observed = true;
            if (!running) { running = { fromTelemetry: true }; startedAt = Date.now() - 1000; }
            Object.assign(running, state);
            renderRun();
        },
    };
}
