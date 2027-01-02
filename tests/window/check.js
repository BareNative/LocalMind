// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Page side of the window check: holds one conversation through the interface's own controls and tells the layout after each resize.
// Thread: browser main thread | Alloc: heap
// LLM: Loaded beside app.js by tests/window/WindowCheck.cpp, never embedded in the application; it only uses the page's elements

const element = id => document.getElementById(id);
const report = (name, data) => webFront.cppFunction("check.report")(name, JSON.stringify(data));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

/** What the services answer to a call, through the page's own bridge. */
let asked = 0;
const ask = (method, args) => new Promise(resolve => {
    const id = `check-${++asked}`, before = lmui.onResult;
    lmui.onResult = (answered, json) => {
        if (answered !== id) return before.call(lmui, answered, json);
        lmui.onResult = before;
        resolve(JSON.parse(json));
    };
    webFront.cppFunction("lm.call")(id, method, JSON.stringify(args));
});

async function until(condition) {
    while (!condition()) await sleep(20);
}

// What a resize must keep: nothing wider than the window, and the composer inside it.
function layout() {
    const send = element("send").getBoundingClientRect();
    return { width: innerWidth, height: innerHeight, overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        composerInside: send.width > 0 && send.left >= 0 && send.right <= innerWidth };
}

// The page of a detached panel is this one with its panel named: it only tells what it shows.
const alone = new URLSearchParams(location.search).get("panel");
if (alone) {
    await webFront.ready;
    await until(() => document.querySelector(".panel"));
    const text = () => document.querySelector(".panel .stream")?.textContent ?? "";
    for (let waited = 0; alone === "reasoning" && !text() && waited < 100; ++waited) await sleep(20);
    const shown = [...document.querySelectorAll(".panel, main > section, header.top")].filter(e => e.getClientRects().length > 0);
    // Only the connection of a native window is answered by the window service.
    const embedded = await webFront.cppFunction("webfront.services.window.features")().then(() => true, () => false);
    for (let waited = 0; alone === "model" && !document.querySelector(".streams polyline") && waited < 100; ++waited) await sleep(20);
    await report("detached", { panel: alone, drawn: document.querySelectorAll(".streams polyline").length, alone: shown.length === 2 && !!element(`panel-${alone}`), embedded, knowsPast: text().includes("Looking at"), ...layout() });
}

else try {
    await webFront.ready;
    report("ready", layout());
    await until(() => document.body.dataset.view);
    await report("opened", { benchmark: document.body.dataset.view === "lab" && element("lab").getClientRects().length > 0 && element("chat").getClientRects().length === 0 });
    element("view-full").click();
    await until(() => !element("send").disabled);

    element("model-on").click();   // what the model computes is only recorded once asked for, from the next request on
    element("latent-on").click();
    await until(() => /prochaine requête/.test(element("panel-model").textContent));

    const messages = element("messages");
    let updates = 0, seen = "";
    new MutationObserver(() => {
        const text = messages.textContent;
        if (text !== seen) { seen = text; ++updates; }
    }).observe(messages, { childList: true, subtree: true, characterData: true });

    element("effort").value = "low";
    element("temperature").value = "0";
    element("max-tokens").value = "64";
    element("prompt").value = "Bonjour : réponds en une phrase, avec des accents (é, à, ç).";
    element("chat").scrollIntoView();
    element("chat-form").requestSubmit();
    await until(() => /tokens\/s|Erreur/.test(messages.textContent));
    await report("chat", { updates, text: messages.textContent.slice(-600), failed: messages.textContent.includes("Erreur"), ...layout() });

    // The model panel: a token of the request, its experts drawn on the grid, the norms of each stream, and the same as text.
    const model = element("panel-model"), marked = () => {
        const grid = model.querySelector("canvas"), pixels = grid.getContext("2d").getImageData(0, 0, grid.width, grid.height).data;
        let found = 0;
        for (let i = 0; i < pixels.length; i += 4) if (Math.max(pixels[i], pixels[i + 1], pixels[i + 2]) - Math.min(pixels[i], pixels[i + 1], pixels[i + 2]) > 90) ++found;
        return found;
    };
    model.scrollIntoView();
    await until(() => model.querySelectorAll(".streams polyline").length > 0);
    await sleep(1500);   // the last tokens
    model.querySelector("details").open = true;
    await until(() => model.querySelectorAll("tbody tr").length > 0);
    const slider = model.querySelector("input[type=range]"), latest = model.querySelector("output").textContent;
    slider.value = "0";
    slider.dispatchEvent(new Event("input"));
    await report("model", { tokens: Number(slider.max) + 1, marked: marked(), streams: model.querySelectorAll(".streams polyline").length, rows: model.querySelectorAll("tbody tr").length,
        labelled: !!model.querySelector("canvas[aria-label]"), moved: latest !== model.querySelector("output").textContent, ...layout() });
    // The latent views: the cloud of the tokens with their text, and what the head reads of the chosen one after each layer.
    model.querySelector("details").open = false;
    await until(() => model.querySelectorAll(".cloud circle").length > 20 && model.querySelectorAll(".lens tbody tr").length > 0);
    const caption = () => model.querySelector(".lens caption")?.textContent ?? "", first = caption(), cloud = model.querySelector(".cloud svg"), box = () => cloud.getBoundingClientRect();
    model.querySelector(".latent").scrollIntoView({ behavior: "instant", block: "center" });
    const dot = model.querySelectorAll(".cloud circle")[12];
    cloud.dispatchEvent(new PointerEvent("pointermove", { clientX: box().left + Number(dot.getAttribute("cx")), clientY: box().top + Number(dot.getAttribute("cy")) }));
    const named = model.querySelector(".model-tip").textContent;
    cloud.dispatchEvent(new MouseEvent("click", { clientX: box().left + Number(dot.getAttribute("cx")), clientY: box().top + Number(dot.getAttribute("cy")) }));
    await until(() => caption() && caption() !== first);
    const layers = model.querySelector(".latent input[type=range]");
    layers.value = "3";
    layers.dispatchEvent(new Event("input"));
    await until(() => /après la couche 3,/.test(model.querySelector(".cloud svg").getAttribute("aria-label")) && !model.querySelector(".cloud.waiting"));
    // Switched off and on again, the view goes on asking: that is what keeps the states alive.
    const bridge = webFront.cppFunction;
    let asked = 0;
    webFront.cppFunction = function (name, ...rest) { asked += name === "lm.modelCloud" ? 1 : 0; return bridge.call(this, name, ...rest); };
    const hovered = model.querySelector(".cloud svg"), place = hovered.getBoundingClientRect(), point = hovered.querySelector("circle");
    hovered.dispatchEvent(new PointerEvent("pointermove", { clientX: place.left + Number(point.getAttribute("cx")), clientY: place.top + Number(point.getAttribute("cy")) }));
    const told = model.querySelector(".model-tip").textContent.length > 0;
    element("latent-on").click();
    const forgotten = told && !model.querySelector(".model-tip").textContent && !model.querySelector(".cloud svg") && !model.querySelector(".lens");
    await sleep(100);
    element("latent-on").click();
    asked = 0;
    await until(() => asked >= 2);
    webFront.cppFunction = bridge;
    const again = asked >= 2;
    await until(() => model.querySelectorAll(".lens tbody tr").length > 0 && model.querySelector(".cloud .ring"));
    model.querySelector(".latent").scrollIntoView({ behavior: "instant", block: "center" });
    await report("latent", { again, forgotten, points: model.querySelectorAll(".cloud circle").length, layers: model.querySelectorAll(".lens tbody tr").length, guesses: model.querySelectorAll(".lens tbody td").length,
        sure: model.querySelectorAll(".lens td.final").length, named: named.includes("token n°"), chosen: model.querySelectorAll(".lens tr.chosen").length === 1 && !!model.querySelector(".cloud .ring"), ...layout() });
    await sleep(300);

    // The settings panel shows every setting the services declare, each with its mode, and nothing overflows.
    element("settings").scrollIntoView();
    await until(() => document.querySelectorAll("#settings-panel fieldset.setting").length > 0);
    const panel = element("settings-panel");
    await report("settings", { fieldsets: panel.querySelectorAll("fieldset.setting").length, modes: panel.querySelectorAll("input[type=radio][value=auto]").length, off: panel.querySelectorAll("fieldset.setting.off").length,
        groups: panel.querySelectorAll(".setting-group").length, ...layout() });

    // The drawings of the benchmark: every setting the services declare has its own emblem, and every component is drawn.
    {
        const parts = await import("/parts.js"), emblems = await import("/emblems.js");
        const declared = (await ask("settings", { repository: "localmind/mock" })).settings.map(s => s.id), known = emblems.ids.settings;
        const arts = new Set(emblems.ids.settings.map(id => emblems.emblem(id).querySelector(".cut").innerHTML));
        const long = "A name of a processor that no face could ever hold <b>with a tag</b>";
        const drawn = [parts.processor({ name: long, cores: 192 }), parts.processor({ name: long, cores: 8, soc: true }), parts.card({ name: long, fans: 3 }), parts.card({ name: long, workstation: true }),
            parts.memory({ modules: 12, label: long }), ...["nvme", "sata", "disk"].map(kind => parts.drive({ name: long, kind })), ...["laptop", "small", "tower", "server"].map(kind => parts.enclosure({ kind, cards: 9, label: long }))];
        await report("drawings", { declared: declared.length, missing: declared.filter(id => !known.includes(id)).join(" ") || null, gone: known.filter(id => !declared.includes(id)).join(" ") || null,
            distinct: arts.size === known.length, drawn: drawn.length, broken: drawn.filter(d => /NaN|undefined/.test(d.outerHTML) || d.querySelector("b")).length,
            technologies: emblems.ids.technologies.filter(id => emblems.technology(id).querySelector(".cut")).length });
    }

    // The benchmark section: the run controls with the duration it expects, and the charts of the kept results, each with its table.
    element("benchmark").scrollIntoView();
    await until(() => document.querySelectorAll("#benchmark-panel figure.chart").length > 0 && /Durée attendue/.test(element("benchmark-panel").textContent));
    const bench = element("benchmark-panel");
    const charts = [...bench.querySelectorAll("figure.chart")];
    await report("benchmark", { charts: charts.length, tables: charts.filter(c => c.querySelector("table")).length, labelled: charts.filter(c => c.querySelector("[role=img][aria-label]")).length,
        reference: bench.querySelectorAll(".clabel .badge").length, stale: bench.querySelectorAll(".warnings").length, start: !!bench.querySelector("button.primary"),
        losses: bench.querySelectorAll("tr.loss").length, ...layout() });

    // The effect of each setting alone, losses shown as much as gains.
    charts.at(-1).scrollIntoView();
    await report("effects", { rows: charts.at(-1).querySelectorAll(".crow").length, gains: charts.at(-1).querySelectorAll(".dfill.gain").length, losses: charts.at(-1).querySelectorAll(".dfill.loss").length,
        verdicts: [...charts.at(-1).querySelectorAll("tbody tr td:last-child")].filter(c => /plus (lente|rapide)/.test(c.textContent)).length, unmeasured: charts.at(-1).querySelectorAll(".unmeasured").length, ...layout() });

    // The benchmark mode: the score and the podium of the kept results, then a search followed live, which another part of the program started.
    element("view-lab").click();
    const lab = element("lab"), wide = () => document.documentElement.scrollWidth - document.documentElement.clientWidth;
    await until(() => lab.dataset.view === "results" && Number(lab.querySelector(".lab-points").textContent.replace(/\D/g, "")) > 0);
    await sleep(900);   // the figure stops running
    await report("lab", { points: Number(lab.querySelector(".lab-points").textContent.replace(/\D/g, "")), places: lab.querySelectorAll(".lab-podium li").length, used: lab.querySelectorAll(".lab-podium li.on").length,
        kept: lab.querySelectorAll(".lab-kept li").length, parts: lab.querySelectorAll(".lab-part svg").length, enclosure: !!lab.querySelector(".lab-case svg"), technologies: lab.querySelectorAll(".lab-tech svg").length,
        plan: !!lab.querySelector(".lab-machine.plan"), stale: !!lab.querySelector(".warnings"), stray: /\bnull\b|undefined|NaN/.test(lab.textContent), overflow: wide() });
    await sleep(700);   // the capture
    // What an experiment of the driver brought is further down: its gain on a long prompt, and that it may block the card.
    const experiment = [...lab.querySelectorAll(".lab-results section")].find(section => /expérimentale/.test(section.querySelector("h3")?.textContent));
    experiment?.scrollIntoView({ block: "center", behavior: "instant" });
    await sleep(300);
    await report("lab-experiment", { gain: /8\s000 tokens.*4,1 s au lieu de 4,4 s/.test(experiment?.textContent ?? ""), risk: /la carte se bloque/.test(experiment?.textContent ?? ""),
        off: experiment?.querySelector("input[role=switch]")?.checked === false, overflow: wide() });
    await sleep(700);   // the capture
    // Another place is chosen whole: what the search kept and this place does without goes back to what ran before.
    // The services keep no choice for the scripted model: what the page asks them is read here, and answered in their place.
    const wire = webFront.cppFunction, state = await ask("settings", { repository: "localmind/mock" }), choices = [];
    webFront.cppFunction = function (name, ...rest) {
        return name !== "lm.call" ? wire.call(this, name, ...rest) : async (id, method, json) => {
            if (method !== "setSetting") return wire.call(webFront, name, ...rest)(id, method, json);
            choices.push(JSON.parse(json));
            setTimeout(() => lmui.onResult(id, JSON.stringify(state)));
        };
    };
    for (const place of [1, 0]) {
        lab.querySelectorAll(".lab-podium button")[place].click();
        await until(() => lab.querySelectorAll(".lab-podium li")[place].classList.contains("on") && /Choix enregistré/.test(lab.textContent));
    }
    webFront.cppFunction = wire;
    await report("lab-choice", { second: JSON.stringify(choices[0]?.values).replaceAll('"', ""), first: choices[1]?.reset === true });
    const ran = ask("benchmark", { repository: "localmind/mock", level: "quick", optimise: true, reference: false });
    await until(() => lab.dataset.view === "live" && lab.querySelectorAll(".lab-queue li").length > 0 && lab.querySelector(".lab-duel b"));
    await report("lab-live", { queue: lab.querySelectorAll(".lab-queue li svg").length, current: lab.querySelectorAll(".lab-queue li[aria-current]").length, gauges: lab.querySelectorAll(".lab-gauge").length,
        stray: /\bnull\b|undefined|NaN/.test(lab.textContent), overflow: wide() });
    await sleep(500);
    lab.querySelector(".lab-live header button").click();
    const ended = await ran;
    await until(() => lab.dataset.view !== "live");
    await report("lab-end", { cancelled: ended.cancelled === true, error: ended.error ?? null, view: lab.dataset.view });
    element("view-full").click();
    // The model was loaded again, and what it had computed went with it: another answer gives the panels something to show.
    await until(() => !element("send").disabled);
    element("prompt").value = "Encore une phrase, avec des accents (é, à, ç).";
    element("chat-form").requestSubmit();
    await until(() => (messages.textContent.match(/tokens\/s/g) ?? []).length >= 2);

    // A panel goes to its own window, then comes back; the driver asks for it last, since it takes seconds: without a window manager
    // (Xvfb), GTK 4.22 takes the first window for hidden after two or three, and its page hears of no resize any more. A refusal is
    // told by a dialog, which nobody would answer here.
    globalThis.alert = message => report("error", { message });
    globalThis.check = { async detach() {
        const panelHere = element("panel-reasoning");
        panelHere.scrollIntoView();
        panelHere.querySelector(".detach").click();
        await until(() => panelHere.classList.contains("is-away"));
        const saidAway = panelHere.querySelector(".away").getClientRects().length > 0 && panelHere.querySelector(".panel-body").getClientRects().length === 0;
        await sleep(2500);   // its page loads, asks for what was said and reports
        panelHere.querySelector(".attach").click();
        await until(() => !panelHere.classList.contains("is-away"));
        // The model panel reads its figures from the services, in the window it goes to as in the page.
        element("panel-model").querySelector(".detach").click();
        await until(() => element("panel-model").classList.contains("is-away"));
        await sleep(2500);
        element("panel-model").querySelector(".attach").click();
        await until(() => !element("panel-model").classList.contains("is-away"));
        await report("docked", { saidAway, back: panelHere.querySelector(".panel-body").getClientRects().length > 0, ...layout() });
    } };

    let pending = 0;
    addEventListener("resize", () => {
        clearTimeout(pending);
        pending = setTimeout(() => { element("chat").scrollIntoView(); report("resized", layout()); }, 300);
    });
    await report("listening", layout());
} catch (error) {
    report("error", { message: String(error) });
}
