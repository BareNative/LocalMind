// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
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

async function until(condition) {
    while (!condition()) await sleep(20);
}

// What a resize must keep: nothing wider than the window, and the composer inside it.
function layout() {
    const send = element("send").getBoundingClientRect();
    return { width: innerWidth, height: innerHeight, overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        composerInside: send.width > 0 && send.left >= 0 && send.right <= innerWidth };
}

try {
    await webFront.ready;
    report("ready", layout());
    await until(() => !element("send").disabled);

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

    // The settings panel shows every setting the services declare, each with its mode, and nothing overflows.
    element("settings").scrollIntoView();
    await until(() => document.querySelectorAll("#settings-panel fieldset.setting").length > 0);
    const panel = element("settings-panel");
    await report("settings", { fieldsets: panel.querySelectorAll("fieldset.setting").length, modes: panel.querySelectorAll("input[type=radio][value=auto]").length, off: panel.querySelectorAll("fieldset.setting.off").length,
        groups: panel.querySelectorAll(".setting-group").length, ...layout() });

    let pending = 0;
    addEventListener("resize", () => {
        clearTimeout(pending);
        pending = setTimeout(() => { element("chat").scrollIntoView(); report("resized", layout()); }, 300);
    });
    await report("listening", layout());
} catch (error) {
    report("error", { message: String(error) });
}
