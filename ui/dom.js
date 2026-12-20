// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — ui
// Role: What the scripts of the interface share: element builder, number formats, the text of a call made readable.
// Thread: browser main thread | Alloc: heap
// LLM: No dependency; h() never parses HTML, text is always set as text

export const $ = id => document.getElementById(id);
export const fr = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1 });
export const fr0 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
export const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Element builder: text is always set as text, never parsed as HTML (model names come from the network). */
export function h(tag, attributes = {}, ...children) {
    const element = document.createElement(tag);
    for (const [key, value] of Object.entries(attributes)) {
        if (value === false || value == null) continue;
        if (key === "class") element.className = value;
        else if (key === "style") element.style.cssText = value;
        else if (key.startsWith("on")) element.addEventListener(key.slice(2), value);
        else element.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) if (child != null && child !== false) element.append(child.nodeType ? child : document.createTextNode(String(child)));
    return element;
}

/** The text of a call as the user must read it before approving: a character that hides or reorders the others is written out. */
export const visible = text => String(text).replace(/[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u00ad\u061c\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]/g,
    c => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
