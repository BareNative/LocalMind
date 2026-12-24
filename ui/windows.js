// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-24
//
// LocalMind — ui
// Role: Opens a page of the application in a window of its own, closes it and says when it closed: through WebFront in the native window, through the browser elsewhere.
// Thread: browser main thread | Alloc: heap
// LLM: A native window blocks window.open; WebFront's window service (webfront.services.window.*, bound by bindWindows in Bindings.hpp) answers only the native window, so its answer tells which way to take. It names a window by the exact page string it was opened with

const service = "webfront.services.window.";
const ask = (name, ...values) => webFront.cppFunction(service + name)(...values);

const opened = new Map();   // page -> { onClosed, popup, timer }
let native = false;         // until the service answers: a browser

function closed(page) {
    const window_ = opened.get(page);
    if (!window_) return;
    opened.delete(page);
    clearInterval(window_.timer);
    window_.onClosed();
}

/** Finds out which windows this page can open. A browser is refused by the service, and keeps window.open. */
export async function findWindows() {
    try {
        await webFront.ready;
        await ask("features");
        // The function WebFront calls: ("window", page, 0) when a window closes.
        globalThis.webfrontWindowEvents = (source, page) => { if (source === "window") closed(page); };
        await ask("watchWindows");
        webFront.onReconnect?.(() => { ask("watchWindows").catch(console.error); });   // a new connection is not watched yet
        native = true;
    } catch { native = false; }
}

/** Opens `page` (a reference such as "/?panel=x") in its own window, or shows the one it has; throws when it cannot. */
export async function openWindow(page, { title, name, width, height, onClosed }) {
    let popup = null;
    if (native) await ask("openWindow", page, title, width, height, name);
    else {
        popup = window.open(page, name, `popup,width=${width},height=${height}`);
        if (!popup) throw new Error("le navigateur a bloqué la nouvelle fenêtre");
    }
    clearInterval(opened.get(page)?.timer);
    // A browser does not tell the page that opened a window when it closes.
    opened.set(page, { onClosed, popup, timer: popup ? setInterval(() => { if (popup.closed) closed(page); }, 500) : 0 });
}

/** Closes the window of `page`; `onClosed` is called whether or not it was still open. */
export async function closeWindow(page) {
    const window_ = opened.get(page);
    if (!window_) return;
    if (window_.popup) window_.popup.close();
    else await ask("closeWindow", page).catch(console.error);
    closed(page);
}
