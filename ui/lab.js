// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2027-01-01
//
// LocalMind — ui
// Role: The benchmark mode, the first thing shown: the machine as a drawing, a search of its fastest settings followed trial by trial, then a score, the best configurations to choose from and the models that suit it.
// Thread: browser main thread | Alloc: heap
// LLM: Every figure is measured here or says it is an estimate (docs/adr/0201 to 0203). What it draws while a benchmark runs must stay light: it shares the machine with what is measured. Colour is never the only mark

import { fr, fr0, h } from "/dom.js";
import { card, drive, enclosure, memory, processor } from "/parts.js";
import { emblem, emblemName, technology, technologyName } from "/emblems.js";

const GiB = 2 ** 30;
const styles = [["plan", "Plan"], ["workshop", "Atelier"], ["holo", "Hologramme"]];
const cases = [["tower", "Tour"], ["small", "Mini-PC"], ["laptop", "Portable"], ["server", "Serveur"]];
const levels = [["quick", "Rapide", "2 prompts, 3 courses par essai"], ["thorough", "Complet", "6 prompts, 5 courses par essai"]];
const verdicts = { fluent: "fluide", usable: "utilisable", slow: "lent", impractical: "trop lourd ici" };
const staleReasons = { machine: "la machine", driver: "le pilote", model: "le modèle", version: "la version de LocalMind", build: "la compilation de LocalMind", prompts: "les prompts du banc" };
const uses = { prompt: "lecture", generation: "écriture", both: "échange" };

const canonical = object => JSON.stringify(Object.fromEntries(Object.entries(object ?? {}).sort(([a], [b]) => a < b ? -1 : 1)));
const duration = s => s >= 5400 ? `${fr.format(s / 3600)} h` : s >= 90 ? `${fr0.format(s / 60)} min` : `${fr0.format(s)} s`;
const percent = x => `${x >= 0 ? "+" : "−"}${fr0.format(Math.abs(100 * x))} %`;
const share = x => `${fr.format(100 * x)} %`;
const perSecond = x => x > 0 ? fr.format(x) : "–";
const words = { true: "oui", false: "non", auto: "automatique", on: "activé", off: "désactivé", cpu: "processeur", processor: "processeur", link: "par le bus" };
const shortName = repository => repository.split("/").pop();
/** The time of the typical exchange (docs/adr/0201), which the score is made of: 1,000 tokens read, 500 written. */
const exchange = (prompt, generation) => prompt > 0 && generation > 0 ? 1000 / prompt + 500 / generation : null;
const pointsOf = seconds => seconds ? 100000 / seconds : null;

/** Puts `children` in the place of what an element holds; what is null or false is left out. */
const fill = (element, ...children) => element.replaceChildren(...children.flat().filter(c => c != null && c !== false));

/** What is remembered from one visit to the next; a page without storage only forgets it. */
const remembered = { get(key) { try { return localStorage.getItem(`lab-${key}`); } catch { return null; } }, set(key, value) { try { localStorage.setItem(`lab-${key}`, value); } catch { /* forgotten */ } } };
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** The case a machine most likely has. Nothing tells it for sure: a click on it takes the next one. */
function guessedCase({ hostName = "", cpu, gpus, memory: ram }) {
    if (/epyc|xeon|threadripper pro/i.test(cpu.name)) return "server";
    if (/book|laptop|portable|thinkpad|notebook/i.test(hostName) || gpus.some(g => /laptop|mobile|max-q/i.test(g.name)) || /\b\d{4,5}(U|H|HS|HX|G7)\b|Ultra \d+ \d{3}(U|H|V)\b/i.test(cpu.name)) return "laptop";
    return ram.unified || !gpus.some(g => g.kind === "discrete") ? "small" : "tower";
}
const fansOf = name => /R9700|W\d{4}|RTX A?\d{4} Ada|Instinct|Tesla|PRO W/i.test(name) ? { workstation: true } : { fans: /x?[789]0( |$)|[789]\d00|XTX?|Ti SUPER/i.test(name) ? 3 : 2 };

/** A number that runs to its new value, a figure that is only read when it stands still. */
function counter(className, format) {
    const element = h("span", { class: className }, "–");
    let shown = 0, wanted = null, timer = 0;
    element.set = value => {
        if (value === wanted) return;
        wanted = value;
        cancelAnimationFrame(timer);
        if (!(value > 0)) { shown = 0; element.textContent = "–"; return; }
        if (calm.matches) { shown = value; element.textContent = format(value); return; }
        const from = shown, began = performance.now();
        const step = now => {
            const t = Math.min(1, (now - began) / 700), eased = 1 - (1 - t) ** 3;
            shown = from + (value - from) * eased;
            element.textContent = format(shown);
            if (t < 1) timer = requestAnimationFrame(step);
        };
        timer = requestAnimationFrame(step);
    };
    return element;
}

/** Changes `list` and lets each child, known by its data-key, slide from where it was. */
function reordered(list, change) {
    const before = new Map([...list.children].map(c => [c.dataset.key, c.getBoundingClientRect().top]));
    change();
    if (calm.matches) return;
    for (const child of list.children) {
        const was = before.get(child.dataset.key);
        const moved = was == null ? null : was - child.getBoundingClientRect().top;
        if (was == null) child.animate([{ opacity: 0, transform: "translateX(24px)" }, { opacity: 1, transform: "none" }], { duration: 350, easing: "ease-out" });
        else if (Math.abs(moved) > 1) child.animate([{ transform: `translateY(${moved}px)` }, { transform: "none" }], { duration: 450, easing: "cubic-bezier(.2,.8,.2,1)" });
    }
}

// --- The machine -----------------------------------------------------------------------------------------------------

function createMachine() {
    const root = h("div", { class: "lab-machine" });
    let tiles = {}, spinning = null;

    function tile(part, title, art, name, facts) {
        const load = h("b", { class: "num" }), rate = h("span", { class: "dim" }, facts);
        const element = h("figure", { class: `lab-part part-${part}` }, h("div", { class: "art" }, art), h("figcaption", {}, h("span", { class: "what" }, title, load), h("span", { class: "who", title: name }, name), rate));
        return { element, art, load, part };
    }

    function build(hardware) {
        const { inventory, benchmarks } = hardware, { cpu, gpus, disks, memory: ram } = inventory;
        const soc = ram.unified, speed = value => value > 0 ? ` · ${fr.format(value)} Go/s` : "";
        const shown = gpus.filter(g => g.kind !== "software").slice(0, 2);
        let kind = remembered.get("case");
        if (!cases.some(([id]) => id === kind)) kind = guessedCase(inventory);
        const box = h("button", { class: "lab-case", type: "button", title: "Changer de boîtier" });
        const drawCase = () => {
            const label = cases.find(([id]) => id === kind)[1];
            box.replaceChildren(enclosure({ kind, cards: shown.filter(g => g.kind === "discrete").length, label: inventory.hostName }), h("span", {}, label));
            box.setAttribute("aria-label", `Boîtier dessiné : ${label}. Changer de boîtier.`);
        };
        box.addEventListener("click", () => { kind = cases[(cases.findIndex(([id]) => id === kind) + 1) % cases.length][0]; remembered.set("case", kind); drawCase(); });
        drawCase();
        const disk = disks.find(d => d.holdsModelCache) ?? disks[0];
        tiles = {
            cpu: tile("cpu", soc ? "Puce" : "Processeur", processor({ name: cpu.name, cores: cpu.physicalCores, soc }), cpu.name, `${cpu.physicalCores} cœurs`),
            ...Object.fromEntries((soc ? [] : shown).map((g, i) => [`gpu${i}`, tile("gpu", "Carte graphique", card({ name: g.name, ...fansOf(g.name) }), g.name,
                `${fr0.format((g.kind === "discrete" ? g.vramTotalBytes : g.sharedTotalBytes || g.vramTotalBytes) / GiB)} Gio${i === 0 ? speed(benchmarks.gpu?.uploadGBps) : ""}`)])),
            ram: tile("ram", soc ? "Mémoire unifiée" : "Mémoire", memory({ modules: soc ? 2 : Number(/^(\d+)x/.exec(ram.description ?? "")?.[1] ?? 2), label: ram.description ?? "" }), ram.description || (soc ? "Commune au processeur et au GPU" : "Mémoire vive"),
                `${fr0.format(ram.totalBytes / GiB)} Gio${speed(benchmarks.memory?.copyGBpsAllThreads)}`),
            ...(disk ? { disk: tile("disk", "Stockage", drive({ name: disk.model || "", kind: disk.rotational ? "disk" : disk.transport === "sata" ? "sata" : "nvme" }), disk.model || (disk.mountPoint === "/" ? "Disque interne" : disk.mountPoint), `${fr0.format(disk.freeBytes / GiB)} Gio libres${speed(benchmarks.disk?.sequentialGBps)}`) } : {}),
        };
        root.replaceChildren(box, h("div", { class: "lab-parts" }, ...Object.values(tiles).map(t => t.element)));
        tiles.cpu.cores = [...root.querySelectorAll(".part-cpu .core")];
        tiles.cpu.gpu = soc ? gpus.findIndex(g => g.kind !== "software") : -1;
        for (const [i, g] of shown.entries()) if (tiles[`gpu${i}`]) tiles[`gpu${i}`].gpu = gpus.indexOf(g);
        tiles.ram.total = ram.totalBytes;
        if (tiles.disk) tiles.disk.device = disk.device;
    }

    function load(t, value, text) {
        if (!t) return;
        const known = value >= 0, at = known ? Math.min(1, value) : 0;
        t.art.style.setProperty("--busy", at.toFixed(2));
        t.element.classList.toggle("turning", at > .05);
        t.load.textContent = text ?? (known ? `${fr0.format(100 * at)} %` : "");
    }

    return {
        root, build,
        sample(sample) {
            if (!tiles.cpu) return;
            const gpuLoad = i => (sample.gpus[i]?.busyPercent ?? -1) / 100;
            const onChip = tiles.cpu.gpu >= 0 ? gpuLoad(tiles.cpu.gpu) : -1;
            load(tiles.cpu, sample.cpuPercent / 100, `${fr0.format(sample.cpuPercent)} %${onChip >= 0 ? ` · GPU ${fr0.format(100 * onChip)} %` : ""}`);
            sample.corePercent.forEach((busy, i) => tiles.cpu.cores[i]?.style.setProperty("--busy", (busy / 100).toFixed(2)));
            for (const t of [tiles.gpu0, tiles.gpu1]) if (t) load(t, gpuLoad(t.gpu));
            load(tiles.ram, sample.memoryUsedBytes / tiles.ram.total);
            const disk = tiles.disk && (sample.disks.find(d => d.device === tiles.disk.device) ?? sample.disks[0]);
            if (disk) load(tiles.disk, Math.max(disk.busyPercent / 100, Math.min(1, disk.readBytesPerSecond / 3e9)), disk.readBytesPerSecond > 1e6 ? `${fr.format(disk.readBytesPerSecond / 1e9)} Go/s` : "");
        },
        /** Lights the part of the machine a trial is about; null: none. */
        focus(part) {
            const on = part === "vram" ? "gpu" : part;
            if (on === spinning) return;
            spinning = on;
            const held = Object.values(tiles).some(t => t.part === on);
            for (const t of Object.values(tiles)) t.element.classList.toggle("lit", t.part === on || (on === "gpu" && !held && t.part === "cpu"));
        },
    };
}

// --- The mode ---------------------------------------------------------------------------------------------------------

/**
 * `models()` and `loaded()` name what is on this machine and in memory; `changed()` is called once settings were measured or chosen; `converse(id, reload)` loads a
 * model, again when `reload` says that its settings changed, and shows the conversation; `details()` shows the panel of every measurement.
 */
export function createLab(root, call, { models, loaded, changed, converse, details }) {
    let hardware = null, repository = null, level = "quick", allowed = new Set(), estimate = null, settings = null, records = [], running = null, observed = false, failure = "";
    let view = null, wantsStart = false, picked = { place: 0, offers: new Map() }, applied = "", suggestions = null, downloads = [], asked = 0, probing = null, stopped = false, saving = false;
    const machine = createMachine();
    const body = h("div", { class: "lab-body" }), status = h("p", { class: "visually-hidden", role: "status" });

    let style = remembered.get("style");
    if (!styles.some(([id]) => id === style)) style = "plan";
    const setStyle = id => { style = id; remembered.set("style", id); root.dataset.style = id; machine.root.className = `lab-machine ${id}`; };
    setStyle(style);
    const pickers = h("div", { class: "lab-styles", role: "radiogroup", "aria-label": "Style des dessins" }, ...styles.map(([id, name]) =>
        h("label", {}, h("input", { type: "radio", name: "lab-style", checked: id === style, onchange: () => setStyle(id) }), h("span", {}, name))));
    const tech = h("div", { class: "lab-tech", role: "list", "aria-label": "Technologies de calcul de cette machine" });
    root.replaceChildren(h("div", { class: "lab-stage" }, machine.root, tech, pickers), body, status);

    const labelOf = id => settings?.settings.find(s => s.id === id)?.label ?? emblemName(id);
    const partOf = id => settings?.settings.find(s => s.id === id)?.part ?? null;
    const valueText = (id, value) => {
        if (value == null) return "automatique";
        if (id === "deviceApi") return technologyName(value);
        if (id === "device") return value === "cpu" ? "processeur" : settings?.devices?.find(d => d.index === value)?.name ?? `carte ${value}`;
        if (value === 0) return "automatique";
        const unit = settings?.settings.find(s => s.id === id)?.unit;
        return words[value] ?? `${typeof value === "number" ? fr.format(value) : value}${unit ? ` ${unit}` : ""}`;
    };
    /** Whether the model in memory runs without a choice saved for it since, on this page or on another: the services tell it. */
    const waitsForReload = () => loaded() === repository && !!settings?.settings.some(s => s.pendingReload);
    /** The medal of a setting: that of the technology itself where the setting chooses one. */
    const medalOf = (id, value) => id === "deviceApi" && value ? technology(value) : emblem(id);
    /** The last search that ended: what it chose is what a load applies. Without one, the last measurement. */
    const latest = () => records.findLast(r => r.result.choice) ?? records.at(-1) ?? null;
    /** What to choose by hand to run a place of the podium. What the search kept and the place does without goes back to what ran before it: left out,
     *  a load would take the measured value again. */
    function valuesOf(place) {
        const choice = latest().result.choice, values = { ...place.settings };
        for (const id of Object.keys(choice?.values ?? {})) {
            const before = choice.effects?.[id]?.[0]?.over;
            if (!(id in values) && before != null) values[id] = before;
        }
        return values;
    }

    function drawTechnologies(used) {
        if (!hardware) return;
        const { cpu, accelerators = [] } = hardware.inventory;
        const features = cpu.features ?? [], has = name => features.some(f => f.toLowerCase().startsWith(name));
        const own = settings?.inUse?.deviceApi;
        const ids = [...new Set([...accelerators.flatMap(a => a.views.map(v => v.api)), own, has("avx512") ? "avx512" : has("avx2") ? "avx2" : has("neon") || has("asimd") ? "neon" : "cpu"].filter(Boolean))];
        const using = used ?? own;
        tech.replaceChildren(...ids.map(id => h("span", { role: "listitem", class: id === using ? "on" : "", title: id === using ? `${technologyName(id)} : en service` : technologyName(id) }, technology(id), h("span", {}, technologyName(id)))));
    }

    // --- Data ---

    async function load() {
        const mine = ++asked, wanted = repository;
        settings = null;
        records = [];
        failure = "";
        if (wanted) {
            try {
                const [kept, state] = await Promise.all([call("benchmarkResults", { repository: wanted }), call("settings", { repository: wanted })]);
                if (mine !== asked) return;
                records = kept.records.filter(r => r.summary);
                settings = state;
            } catch (error) { if (mine === asked) failure = `Les mesures gardées n'ont pas pu être lues : ${error.message}`; }
        }
        if (mine !== asked) return;
        picked = pickedNow();
        applied = "";
        if (live) live.key = live.queueKey = "";   // the names of the settings are known now
        drawTechnologies();
        render();
        refreshEstimate();
    }

    /** What a load would use now: the place of the podium and the offers that the settings chosen by hand amount to. */
    function pickedNow() {
        const summary = latest()?.summary, offers = latest()?.result.choice?.offers ?? [];
        const manual = Object.fromEntries((settings?.settings ?? []).filter(s => s.manual != null).map(s => [s.id, s.manual]));
        if (!summary) return { place: 0, offers: new Map() };
        const own = new Set(summary.podium.flatMap(p => Object.keys(valuesOf(p))));
        const on = new Map(offers.filter(o => o.id in manual && JSON.stringify(manual[o.id]) === JSON.stringify(o.value) && !own.has(o.id)).map(o => [o.id, o]));
        const rest = canonical(Object.fromEntries(Object.entries(manual).filter(([id]) => !on.has(id))));
        const place = Object.keys(manual).length ? summary.podium.findIndex(p => canonical(valuesOf(p)) === rest) : summary.podium.findIndex(p => p.kept);
        return { place, offers: on };   // -1: settings chosen elsewhere
    }

    async function refreshEstimate() {
        estimate = null;
        if (!repository || running) return;
        const key = () => [repository, level, ...allowed].join(), wanted = key();
        try { const told = await call("benchmarkEstimate", { repository, level, optimise: true, reference: false, altering: [...allowed] }); if (wanted === key()) estimate = told; }
        catch (error) { if (wanted === key()) estimate = { error: error.message }; }
        if (wanted === key()) root.querySelector(".lab-expected")?.replaceChildren(...expected());
        const go = root.querySelector(".lab-go");
        if (go) go.disabled = !estimate || !!estimate.error;
    }
    const expected = () => !estimate ? ["Estimation de la durée…"] : estimate.error ? [h("span", { class: "error" }, estimate.error)]
        : [`Environ ${duration(estimate.expectedSeconds)} pour ${fr0.format(estimate.configurations)} essais au plus (estimation). La machine doit rester libre pendant ce temps.`];

    async function launch() {
        if (running) return;
        failure = "";
        wantsStart = stopped = false;
        const target = repository, altering = [...allowed];
        running = { repository: target, own: true };
        try {
            if (!hardware.benchmarks?.memory) {   // the parts themselves, once: the plans and the drawing use these figures
                probing = "memory";
                render();
                try { const told = await call("bench"); hardware = { ...hardware, benchmarks: told.benchmarks, machine: told.machine }; machine.build(hardware); }
                catch (error) { console.error(error); }   // the search does without
                probing = null;
            }
            if (stopped) throw new Error("arrêtée pendant la mesure des composants.");
            render();
            const result = await call("benchmark", { repository: target, level, optimise: true, reference: false, altering });
            if (result.cancelled) failure = "Mesure interrompue. Ce qui était déjà mesuré est gardé.";
            if (result.restoreError) failure = `Le modèle précédent n'a pas pu être rechargé : ${result.restoreError}`;
        } catch (error) { failure = `Mesure impossible : ${error.message}`; }
        probing = null;
        running = null;
        const said = failure;
        await load();
        failure = said;
        if (said) render();
        changed();
    }

    // --- Before: what to measure ---

    function startView() {
        const names = models(), last = latest();
        const altering = (settings?.settings ?? []).filter(s => s.results === "different" && !s.unavailable && s.costs?.length);
        const experiments = (settings?.settings ?? []).filter(s => s.experimental && !s.unavailable);
        const cost = s => { const worst = s.costs.filter(c => JSON.stringify(c.value) !== JSON.stringify(s.value)).sort((a, b) => b.changed - a.changed)[0]; return worst ? `jusqu'à ${share(worst.changed)} des tokens changent` : "déjà en service ici : l'essai mesure ce que coûte l'arithmétique exacte"; };
        if (!names.length) return h("div", { class: "lab-console" },
            h("h2", {}, "Que vaut cette machine ?"),
            h("p", { class: "lead" }, "Aucun modèle n'est encore sur cet ordinateur. LocalMind peut vous proposer ceux qui lui conviennent, avec la quantification adaptée à sa mémoire."),
            modelsSection());
        return h("div", { class: "lab-console" },
            h("h2", {}, "Que vaut cette machine ?"),
            h("p", { class: "lead" }, "LocalMind essaie ses optimisations une à une, garde celles qui accélèrent vraiment, et donne un score à votre ordinateur."),
            h("label", { class: "lab-field" }, h("span", {}, "Modèle mesuré"), h("select", { "aria-label": "Modèle mesuré", onchange: event => { repository = event.target.value; load(); } },
                ...names.map(name => h("option", { value: name, selected: name === repository }, name)))),
            h("fieldset", { class: "lab-levels" }, h("legend", {}, "Durée"), ...levels.map(([id, name, text]) => h("label", {},
                h("input", { type: "radio", name: "lab-level", checked: id === level, onchange: () => { level = id; refreshEstimate(); } }), h("span", {}, h("b", {}, name), h("small", {}, text))))),
            altering.length ? h("fieldset", { class: "lab-allow" }, h("legend", {}, "Essayer aussi ce qui change un peu les réponses"),
                h("p", { class: "dim small" }, "Ces optimisations sont mesurées à part et ne sont jamais activées sans vous."),
                ...altering.map(s => h("label", { class: "lab-toggle" }, h("input", { type: "checkbox", checked: allowed.has(s.id), onchange: event => { event.target.checked ? allowed.add(s.id) : allowed.delete(s.id); refreshEstimate(); } }),
                    emblem(s.id), h("span", {}, h("b", {}, s.label), h("small", {}, cost(s)))))) : null,
            experiments.length ? h("fieldset", { class: "lab-allow lab-experiment" }, h("legend", {}, "Mesurer aussi ce que gagnerait une fonction expérimentale"),
                h("p", { class: "dim small" }, "Le pilote de la carte la cache et la dit expérimentale : pendant l'essai, la carte peut se bloquer. Les réponses ne changent pas, et elle n'est jamais activée sans vous."),
                ...experiments.map(s => h("label", { class: "lab-toggle" }, h("input", { type: "checkbox", checked: allowed.has(s.id), onchange: event => { event.target.checked ? allowed.add(s.id) : allowed.delete(s.id); refreshEstimate(); } }),
                    emblem(s.id), h("span", {}, h("b", {}, s.label), h("small", {}, "pour lire les prompts plus vite"))))) : null,
            failure ? h("p", { class: "error", role: "alert" }, failure) : null,
            h("div", { class: "lab-actions" }, h("button", { class: "primary lab-go", disabled: !estimate || !!estimate.error, onclick: launch }, "Lancer le banc d'essai"),
                last ? h("button", { onclick: () => { wantsStart = false; render(); } }, "Revenir aux résultats") : null),
            h("p", { class: "dim small lab-expected" }, ...expected()));
    }

    // --- During: the trials ---

    let live = null;
    function liveView() {
        const gauge = (name, unit, kind) => {
            const fill = h("i", { class: kind }), best = h("b", { class: "best", title: "La meilleure vitesse gardée" }), figure = h("span", { class: "num" }, "–");
            return { element: h("div", { class: "lab-gauge" }, h("span", {}, name), h("div", { class: "track" }, fill, best), h("span", { class: "figure" }, figure, h("small", {}, ` ${unit}`))), set(now, top) {
                const scale = 1.25 * Math.max(now || 0, top || 0, 1e-9);
                fill.style.transform = `scaleX(${(now || 0) / scale})`;
                best.style.left = `${100 * (top || 0) / scale}%`;
                best.hidden = !top;
                figure.textContent = perSecond(now);
            } };
        };
        const score = counter("lab-points num", v => fr0.format(v)), gain = h("span", { class: "lab-gain" });
        live = { key: "", seen: 0, score, gain, prompt: gauge("Lecture du prompt", "tokens/s", "prompt"), generation: gauge("Écriture", "tokens/s", "generation"),
            fill: h("i"), time: h("span", { class: "num" }), percent: h("span", { class: "num" }), duel: h("div", { class: "lab-duel" }), queue: h("ol", { class: "lab-queue", "aria-label": "Optimisations à essayer" }), ranking: h("ol", { class: "lab-ranking" }),
            bar: null };
        live.bar = h("div", { class: "lab-progress", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-label": "Avancement du banc d'essai" }, live.fill);
        return h("div", { class: "lab-live" },
            h("header", {}, h("div", {}, h("h2", {}, "Banc d'essai en cours"), h("p", { class: "dim" }, shortName(running?.repository ?? repository ?? ""))),
                h("div", { class: "lab-now" }, h("span", {}, "Score "), score, gain),
                h("button", { onclick: event => { event.target.disabled = true; stopped = true; call("cancelBenchmark").catch(() => {}); } }, "Arrêter")),
            h("div", { class: "lab-bar" }, live.bar, live.percent, live.time),
            h("div", { class: "lab-arena" }, h("section", { "aria-label": "Essai en cours" }, live.duel, live.prompt.element, live.generation.element),
                h("section", {}, h("h3", {}, "Classement des essais"), live.ranking)),
            h("section", {}, h("h3", {}, "File d'attente"), live.queue));
    }

    /** The trials told so far, each with what it changed of the speed it is judged on. */
    function trialsOf(search) {
        let best = search.first;
        return (search.steps ?? []).map(step => {
            const use = step.step === "offered" ? "both" : step.use, seconds = best && exchange(best.prompt, best.generation);
            const after = best && exchange(best.prompt * (step.prompt ?? 1), best.generation * (step.generation ?? 1));
            const effect = step.step === "unmeasured" ? null : step.gain && (step.kept || step.step === "offered") ? step.gain
                : use === "prompt" ? (step.prompt ?? 1) - 1 : use === "generation" ? (step.generation ?? 1) - 1 : seconds && after ? seconds / after - 1 : null;
            if (step.kept && step.speeds) best = step.speeds;
            return { ...step, use, effect, key: `${step.id}=${JSON.stringify(step.value)}` };
        });
    }

    function duel(current, search) {
        if (!current) return [h("div", { class: "lab-medal idle" }, probing ? emblem("vramGiB") : emblem("device")),
            h("div", { class: "lab-what" }, h("b", {}, probing ? "Débits des composants" : search?.first ? "Essai suivant…" : "Mesure de départ"),
                h("p", { class: "dim" }, probing ? "Mémoire, bus et stockage sont mesurés avant les optimisations." : search?.first ? "" : "La configuration actuelle, avant tout essai. Chaque optimisation lui sera comparée."))];
        const again = current.step === "again";
        return [h("div", { class: "lab-medal" }, medalOf(current.id, current.value)),
            h("div", { class: "lab-what" }, h("b", {}, labelOf(current.id)),
                again ? h("p", { class: "dim" }, `La valeur en place, ${valueText(current.id, current.value)}, est mesurée sur un long prompt avant d'être comparée.`)
                    : h("div", { class: "lab-versus" }, h("span", {}, h("small", {}, "En place"), valueText(current.id, current.over)), h("i", { "aria-hidden": "true" }, "contre"), h("span", { class: "new" }, h("small", {}, "À l'essai"), valueText(current.id, current.value))))];
    }

    function drawLive() {
        if (!live) return;
        const state = running ?? {}, search = state.search ?? null, current = search?.current ?? null;
        const fraction = probing ? 0 : state.fraction ?? 0, elapsed = state.elapsedSeconds ?? 0;
        live.fill.style.transform = `scaleX(${fraction})`;
        live.bar.setAttribute("aria-valuenow", Math.round(100 * fraction));
        live.percent.textContent = `${fr0.format(100 * fraction)} %`;
        live.time.textContent = probing ? "mesure des composants" : fraction >= 1 ? "fin : le modèle précédent est rechargé" : elapsed ? `${duration(elapsed)} écoulées${fraction > .08 ? `, reste ≈ ${duration(elapsed * (1 - fraction) / fraction)}` : ""}` : "chargement du modèle";
        live.prompt.set(state.live?.prompt, search?.best?.prompt);
        live.generation.set(state.live?.generation, search?.best?.generation);
        live.score.set(search?.scores?.best?.points ?? 0);
        const first = search?.scores?.first?.points, best = search?.scores?.best?.points;
        live.gain.textContent = first && best > first ? percent(best / first - 1) : "";

        const key = JSON.stringify([current, probing, search?.first != null]);
        if (key !== live.key) {
            live.key = key;
            live.duel.replaceChildren(...duel(current, search));
            machine.focus(probing ?? (current ? partOf(current.id) : null));
            drawTechnologies(current?.id === "deviceApi" ? current.value : search?.steps?.findLast(s => s.id === "deviceApi" && s.kept)?.value);
            if (current) status.textContent = `Essai : ${labelOf(current.id)}, ${valueText(current.id, current.value)}.`;
        }
        if (!search) return;
        const trials = trialsOf(search), planned = search.planned ?? [];
        const queueKey = JSON.stringify([planned, trials.length, current?.id]);
        if (queueKey === live.queueKey) return;
        live.queueKey = queueKey;
        live.queue.replaceChildren(...planned.map(({ id, values }) => {
            const mine = trials.filter(t => t.id === id), now = current?.id === id;
            const state_ = mine.some(t => t.kept) ? ["kept", "retenu"] : now ? ["now", "en cours"] : mine.some(t => t.step === "offered") ? ["offered", "à vous de choisir"]
                : mine.length && mine.every(t => t.step === "unmeasured") ? ["lost", "impossible ici"] : mine.length ? ["lost", "sans gain"] : ["", values.length > 1 ? `${values.length} valeurs` : "à essayer"];
            return h("li", { class: state_[0], "aria-current": now ? "step" : null }, medalOf(id, mine.findLast(t => t.kept)?.value), h("span", {}, labelOf(id)), h("small", {}, state_[1]));
        }));
        const ranked = trials.filter(t => t.effect != null).sort((a, b) => b.effect - a.effect).slice(0, 7), widest = Math.max(.05, ...ranked.map(t => Math.abs(t.effect)));
        reordered(live.ranking, () => live.ranking.replaceChildren(...ranked.map(t => {
            const old = [...live.ranking.children].find(c => c.dataset.key === t.key);
            if (old && !t.kept) return old;
            return h("li", { "data-key": t.key, class: t.kept ? "kept" : t.step === "offered" ? "offered" : "" }, medalOf(t.id, t.value),
                h("div", {}, h("span", { class: "name" }, h("b", {}, labelOf(t.id)), ` ${valueText(t.id, t.value)}`),
                    h("div", { class: "track", "aria-hidden": "true" }, h("i", { class: t.effect < 0 ? "loss" : "gain", style: `width:${Math.max(1, 100 * Math.abs(t.effect) / widest)}%` }))),
                h("span", { class: "figure num" }, percent(t.effect), h("small", {}, t.kept ? "retenu" : t.step === "offered" ? "au choix" : uses[t.use] ?? "")));
        })));
        if (!ranked.length) live.ranking.replaceChildren(h("li", { class: "dim empty" }, "Les essais se classeront ici, du plus utile au plus lent."));
    }

    // --- After: the score, what to choose, what to download ---

    /** The speeds of what is picked: measured for a place of the podium, estimated as soon as an offer is added to it. */
    function speedsOf({ place, offers }) {
        const base = latest().summary.podium[place];
        if (!base) return null;
        let { prompt, generation } = base;
        for (const offer of offers.values()) { prompt *= offer.prompt ?? 1; generation *= offer.generation ?? 1; }
        return { prompt, generation, points: pointsOf(exchange(prompt, generation)), estimated: offers.size > 0 };
    }

    async function apply(next) {
        const place = latest().summary.podium[next.place];
        if (!place || saving) return;   // one choice at a time: two calls could end in another order than they were made
        saving = true;
        picked = next;
        const offers = Object.fromEntries([...next.offers.values()].map(o => [o.id, o.value]));
        applied = "Enregistrement…";
        render();
        try {
            // The measured choice applies by itself as long as nothing is chosen by hand.
            const alone = place.kept && !next.offers.size && !Object.keys(latest().result.choice?.under?.fixed ?? {}).length;
            settings = await call("setSetting", { repository, ...(alone ? { reset: true } : { values: { ...valuesOf(place), ...offers } }) });   // replaces every choice
            applied = waitsForReload() ? "Choix enregistré. Rechargez le modèle pour qu'il s'applique." : loaded() === repository ? "Choix enregistré : il est en service." : "Choix enregistré : il s'appliquera au prochain chargement.";
            changed();
        } catch (error) { console.error(error); applied = `Ce choix n'a pas pu être enregistré : ${error.message}`; picked = pickedNow(); }
        finally { saving = false; }
        render();
    }

    function resultsView() {
        const record = latest(), { summary, result } = record, choice = result.choice ?? null, now = speedsOf(picked);
        const fixed = Object.keys(choice?.under?.fixed ?? {}), why = Object.entries(choice?.why ?? {}), offers = choice?.offers ?? [];
        const points = resultsView.points ??= counter("lab-points num", v => fr0.format(v));
        queueMicrotask(() => points.set(now?.points ?? summary.best.points));
        // Each speed on its own scale, with a mark where it was before any optimisation.
        const meter = (name, kind, value, before) => h("div", { class: "lab-gauge" }, h("span", {}, name), h("div", { class: "track", "aria-hidden": "true" }, h("i", { class: kind, style: `transform:scaleX(${value / (1.05 * Math.max(value, before))})` }),
            h("b", { class: "best", style: `left:${100 * before / (1.05 * Math.max(value, before))}%` })),
            h("span", { class: "figure" }, h("span", { class: "num" }, perSecond(value)), h("small", {}, ` tokens/s (${perSecond(before)} au départ)`)));
        const rates = now ?? { prompt: summary.podium[0]?.prompt, generation: summary.podium[0]?.generation };
        const before = { prompt: 1000 / summary.first.readingSeconds, generation: 500 / summary.first.writingSeconds };

        const places = summary.podium.map((place, i) => {
            const own = Object.entries(place.settings).filter(([id]) => !fixed.includes(id)), on = picked.place === i;
            return h("li", { class: on ? "on" : "" }, h("span", { class: "rank", "aria-label": `Place ${i + 1}` }, String(i + 1)),
                h("div", { class: "points" }, h("b", { class: "num" }, fr0.format(place.score.points)), h("small", {}, " points"), place.gain > .005 ? h("span", { class: "lab-gain" }, percent(place.gain)) : null),
                h("div", { class: "medals" }, ...(own.length ? own.map(([id, value]) => h("span", { title: `${labelOf(id)} : ${valueText(id, value)}` }, medalOf(id, value), h("small", {}, `${labelOf(id)} : ${valueText(id, value)}`))) : [h("span", { class: "dim" }, "Les réglages automatiques, sans optimisation ajoutée")])),
                h("p", { class: "dim small" }, `${perSecond(place.prompt)} tokens/s lus, ${perSecond(place.generation)} écrits${place.vramBytes ? `, ${fr.format(place.vramBytes / GiB)} Gio sur la carte` : ""}${place.close ? ". À égalité avec la précédente, à 2 % près" : ""}${place.kept ? ". Choix de LocalMind" : ""}.`),
                h("button", { class: on ? "" : "primary", "aria-pressed": on ? "true" : "false", disabled: on || saving, onclick: () => apply({ place: i, offers: picked.offers }) }, on ? "Utilisée" : "Utiliser"));
        });
        const isOn = o => picked.offers.has(o.id) && JSON.stringify(picked.offers.get(o.id).value) === JSON.stringify(o.value);
        const switchOf = o => h("input", { type: "checkbox", role: "switch", checked: isOn(o), disabled: picked.place < 0 || saving, onchange: event => {
            const next = new Map(picked.offers);
            event.target.checked ? next.set(o.id, o) : next.delete(o.id);
            apply({ place: picked.place, offers: next });
        } });
        const offered = offers.filter(o => !o.experimental).map(o => {
            return h("label", { class: `lab-toggle${isOn(o) ? " on" : ""}` }, switchOf(o), emblem(o.id), h("span", {}, h("b", {}, `${labelOf(o.id)} : ${valueText(o.id, o.value)}`),
                h("small", { class: "cost" }, o.changed == null ? "Change les réponses dans une mesure inconnue" : `Perte de fidélité : ${share(o.changed)} des tokens changent`),
                o.source ? h("small", { class: "dim" }, o.source) : null),
                h("span", { class: "figure num" }, o.gain == null ? "–" : percent(o.gain), h("small", {}, "vitesse")));
        });
        // What an experiment of the driver brings on this machine: in full, since switching it on takes a risk.
        const experiments = offers.filter(o => o.experimental).map(o => {
            const long = o.reading, seconds = value => `${fr.format(value)} s`;
            const told = [long ? `Long prompt (${fr0.format(long.tokens)} tokens) : lu en ${seconds(long.seconds)} au lieu de ${seconds(long.over)}, ${percent(long.gain)}.` : null,
                o.gain == null ? null : `Échange type (1 000 tokens lus, 500 écrits) : ${percent(o.gain)}.`].filter(Boolean);
            return h("label", { class: `lab-toggle${isOn(o) ? " on" : ""}` }, switchOf(o), emblem(o.id), h("span", {}, h("b", {}, labelOf(o.id)),
                h("small", { class: "cost" }, o.clear ? "Gain mesuré sur cette machine" : "Pas de gain net sur cette machine : l'écart est dans la variation des mesures"), ...told.map(text => h("small", {}, text)),
                h("small", { class: "dim" }, "Mêmes réponses. Expérimental : si la carte se bloque, désactivez-la.")),
                h("span", { class: "figure num" }, o.clear ? percent(Math.max(long?.gain ?? -1, o.gain ?? -1)) : "–", h("small", {}, o.clear && (long?.gain ?? -1) >= (o.gain ?? -1) ? "lecture" : "vitesse")));
        });
        const unmeasured = (settings?.settings ?? []).filter(s => s.experimental && !s.unavailable && !offers.some(o => o.id === s.id));
        const lost = Object.entries(choice?.effects ?? {}).filter(([id]) => !(id in (choice?.why ?? {})));

        return h("div", { class: "lab-results" },
            h("header", { class: "lab-score" },
                h("div", { class: "dial" }, points, h("span", { class: "unit" }, now?.estimated ? "points (estimation)" : "points"), summary.gain > .005 ? h("p", { class: "lab-gain" }, `${percent(summary.gain)} grâce aux optimisations`) : h("p", { class: "dim" }, "Déjà au mieux sans réglage ajouté")),
                h("div", { class: "rates" }, h("h2", {}, shortName(repository)), h("p", { class: "dim small" }, `Mesuré le ${new Date(record.date).toLocaleDateString("fr-FR", { dateStyle: "long" })}. 1 000 points : lire 1 000 tokens et en écrire 500 en 100 secondes.`),
                    meter("Lecture du prompt", "prompt", rates.prompt, before.prompt), meter("Écriture", "generation", rates.generation, before.generation))),
            record.stale.length ? h("p", { class: "warnings", role: "alert" }, `Ce résultat date : ${record.stale.map(s => staleReasons[s] ?? s).join(", ")} ${record.stale.length > 1 ? "ont" : "a"} changé depuis. Refaites la mesure pour un score à jour.`) : null,
            failure ? h("p", { class: "error", role: "alert" }, failure) : null,
            h("section", {}, h("h3", {}, places.length > 1 ? `Les ${places.length} meilleures configurations` : "La meilleure configuration"), h("ol", { class: "lab-podium" }, ...places),
                picked.place < 0 ? h("p", { class: "dim small" }, "Des réglages choisis à la main sont en place. « Utiliser » les remplace.") : null,
                applied ? h("p", { class: "lab-applied", role: "status" }, applied) : null),
            why.length ? h("section", {}, h("h3", {}, "Optimisations retenues"), h("ul", { class: "lab-kept" }, ...why.map(([id, w]) => h("li", { title: w.reason }, medalOf(id, w.value), h("b", {}, labelOf(id)), h("span", {}, valueText(id, w.value)),
                h("span", { class: "lab-gain" }, percent(w.gain)), h("small", { class: "dim" }, uses[w.use] ?? "")))),
                lost.length ? h("details", {}, h("summary", {}, `${lost.length} essais sans gain ici`), h("p", { class: "dim small" }, lost.map(([id]) => labelOf(id)).join(", ") + ".")) : null) : null,
            h("section", {}, h("h3", {}, "Encore plus vite, moins fidèle"), offered.length ? h("div", { class: "lab-offers" }, ...offered)
                : h("p", { class: "dim" }, "Les optimisations qui changent les réponses n'ont pas été mesurées. ", h("button", { class: "link", onclick: () => { wantsStart = true; render(); } }, "Choisir lesquelles essayer"))),
            experiments.length || unmeasured.length ? h("section", {}, h("h3", {}, "Fonction expérimentale du pilote"), experiments.length ? h("div", { class: "lab-offers" }, ...experiments) : null,
                ...unmeasured.map(s => h("p", { class: "dim" }, choice?.unmeasured?.[s.id] ? `${s.label} : la mesure a échoué. ` : `${s.label} : son gain sur cette machine n'a pas été mesuré. `,
                    h("button", { class: "link", onclick: () => { allowed.add(s.id); wantsStart = true; render(); refreshEstimate(); } }, "Le mesurer")))) : null,
            modelsSection(),
            h("div", { class: "lab-actions" }, h("button", { class: "primary", disabled: saving, onclick: () => converse(repository, waitsForReload()) }, loaded() === repository && !waitsForReload() ? "Converser" : "Charger et converser"),
                h("button", { onclick: () => { wantsStart = true; failure = ""; render(); } }, "Refaire la mesure"), h("button", { onclick: details }, "Toutes les mesures")));
    }

    // --- Models to download ---

    async function suggest() {
        suggestions = { waiting: true };
        drawModels();
        try { suggestions = await call("suggest", {}); } catch (error) { suggestions = { error: error.message }; }
        drawModels();
    }
    let modelsBox = null, modelsKey = "";
    function modelsSection() {
        modelsBox = h("section", { class: "lab-models" });
        modelsKey = "";
        drawModels();
        return modelsBox;
    }
    function drawModels() {
        if (!modelsBox) return;
        const key = JSON.stringify([suggestions?.models?.length, suggestions?.waiting, suggestions?.error, downloads.map(d => [d.repository, d.state, Math.round(200 * d.bytesDone / (d.bytesTotal || 1))]), models()]);
        if (key === modelsKey) return;
        modelsKey = key;
        const head = h("h3", {}, "Modèles conseillés pour cette machine");
        if (!suggestions?.models) {
            fill(modelsBox, head, h("p", { class: "dim" }, "LocalMind lit sur Hugging Face la taille de dix modèles Mistral qu'il sait exécuter, puis calcule lesquels conviennent à cette machine."),
                suggestions?.error ? h("p", { class: "error", role: "alert" }, suggestions.error) : null,
                h("button", { class: models().length ? "" : "primary", disabled: !!suggestions?.waiting, onclick: suggest }, suggestions?.waiting ? "Lecture du hub, environ 15 secondes…" : "Trouver les modèles adaptés"));
            return;
        }
        const control = m => {
            const same = name => name.toLowerCase() === m.repository.toLowerCase(), job = downloads.find(d => same(d.repository)), local = models().find(same);
            if (local) return local === repository ? h("span", { class: "badge ok" }, "affiché ici") : h("button", { onclick: () => { repository = local; wantsStart = true; load(); scrollTo({ top: 0, behavior: calm.matches ? "auto" : "smooth" }); } }, "Mesurer");
            if (job?.state === "running" || job?.state === "queued") {
                const at = job.bytesTotal ? job.bytesDone / job.bytesTotal : 0;
                return [h("div", { class: "lab-progress", role: "progressbar", "aria-valuenow": Math.round(100 * at), "aria-label": `Téléchargement de ${m.name}` }, h("i", { style: `transform:scaleX(${at})` })), h("button", { onclick: () => call("cancel", { repository: m.repository }).catch(() => {}) }, `Interrompre (${fr0.format(100 * at)} %)`)];
            }
            return [job?.state === "failed" ? h("span", { class: "error small" }, job.error) : null, m.verdict === "impractical" ? null : h("button", { class: m.recommended ? "primary" : "", onclick: async event => {
                event.target.disabled = true;
                try { await call("download", { repository: m.repository }); } catch (error) { event.target.disabled = false; event.target.after(h("span", { class: "error small", role: "alert" }, error.message)); }
            } }, `Télécharger (${fr.format(m.bytes / GiB)} Gio)`)];
        };
        const fit = suggestions.models.filter(m => m.verdict !== "impractical"), heavy = suggestions.models.filter(m => m.verdict === "impractical");
        fill(modelsBox, head, h("p", { class: "dim small" }, "Vitesses estimées d'après les débits de la machine, tous les autres programmes fermés."),
            h("ul", {}, ...fit.map(m => h("li", { class: m.recommended ? "recommended" : "" }, m.recommended ? h("span", { class: "badge ok" }, "Conseillé") : null, h("b", {}, m.name), h("p", { class: "dim small" }, m.about),
                h("p", {}, h("span", { class: "num" }, `≈ ${perSecond(m.tokensPerSecond)}`), " tokens/s ", h("span", { class: `badge ${m.verdict}` }, verdicts[m.verdict])),
                h("p", { class: "dim small" }, m.quantisation ? `Quantification ${m.quantisation}` : "Poids publiés par Mistral", m.others.length ? ` (aussi ${m.others.map(o => o.quantisation).join(", ")})` : ""), control(m)))),
            fit.length ? null : h("p", {}, "Aucun de ces modèles ne répondrait à une vitesse raisonnable ici."),
            heavy.length ? h("details", {}, h("summary", {}, `${heavy.length} modèles trop lourds pour cette machine`), h("ul", { class: "plain" }, ...heavy.map(m => h("li", { class: "dim small" }, `${m.name} : ${m.why}`)))) : null,
            suggestions.missing ? h("p", { class: "dim small" }, `${suggestions.missing} variantes n'ont pas pu être lues sur Hugging Face. `, h("button", { class: "link", onclick: suggest }, "Réessayer")) : null);
    }

    // --- Which of the three ---

    function render() {
        const next = running || probing ? "live" : latest() && !wantsStart ? "results" : "start";
        if (next === "live" && view === "live") { drawLive(); return; }
        const same = next === view, active = same ? document.activeElement : null, at = active && body.contains(active) ? [...body.querySelectorAll("button, input, select, summary")].indexOf(active) : -1;
        view = next;
        root.dataset.view = next;
        if (next !== "live") { live = null; machine.focus(null); }
        body.replaceChildren(next === "live" ? liveView() : next === "results" ? resultsView() : startView());
        if (next === "live") drawLive();
        if (at >= 0) [...body.querySelectorAll("button, input, select, summary")][at]?.focus();   // a choice redraws the page under the keyboard
        if (!same && !calm.matches) body.firstElementChild.animate([{ opacity: 0, transform: "translateY(14px)" }, { opacity: 1, transform: "none" }], { duration: 380, easing: "ease-out" });
    }

    return {
        hardware(told) { hardware = told; machine.build(told); drawTechnologies(); },
        sample: sample => { if (!root.hidden && root.getClientRects().length) machine.sample(sample); },
        /** The models on this machine changed, or the one in memory did. */
        update() {
            const names = models();
            if (running) return;
            if (repository && names.includes(repository)) { if (view === "results") render(); else drawModels(); return; }
            repository = loaded() && names.includes(loaded()) ? loaded() : names[0] ?? null;
            load();
        },
        /** The benchmark part of the telemetry: null when none runs. `bench`: the probes of the parts, whoever started them. */
        progress(state, bench) {
            if (probing && bench) { const part = /pcie/.test(bench.stage) ? "gpu" : /disk/.test(bench.stage) ? "disk" : "ram"; if (part !== probing) { probing = part; drawLive(); } }
            if (state) {
                observed = true;
                running = { ...(running ?? { own: false }), ...state };
                if (repository !== state.repository) { repository = state.repository; load(); }   // started by another window, or before this page
                if (view !== "live") render(); else drawLive();
            } else if (observed) {
                observed = false;
                if (running && !running.own) { running = null; repository = null; this.update(); }   // one that another window started ends here too
            }
        },
        downloads(list) { downloads = list; drawModels(); },
        /** A measurement ended elsewhere, or a setting was chosen in the other panels. */
        refresh: () => { if (!running) load(); },
    };
}
