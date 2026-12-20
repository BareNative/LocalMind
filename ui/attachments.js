// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — ui
// Role: The images of the message being written: taken from the file picker, a drop or the clipboard, shown with a way to remove them.
// Thread: browser main thread | Alloc: heap
// LLM: An image leaves as a data: URL of a PNG or JPEG file, its camera orientation applied and its longer side at most that of the model

import { $, h } from "/dom.js";

/** The longer side the model reads: a larger image is reduced here rather than sent whole. */
const maxSide = 1540;
const maxImages = 8;
/** Beyond this a PNG is sent as a JPEG: the whole conversation must fit in one message of the bridge. */
const maxPng = 2 * 1024 * 1024;

let images = [];
let offered = false;
let preparing = 0;
let generation = 0;   // of the list: an image still being read when it is taken or dropped does not join the next one
let changed = () => {};

async function toDataUrl(file) {
    const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
    const canvas = h("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const context = canvas.getContext("2d");
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    // A photograph stays one; anything else (drawings, screenshots, transparency) is kept exact while it is small.
    if (file.type !== "image/jpeg") {
        const png = canvas.toDataURL("image/png");
        if (png.length <= maxPng) return png;
        context.globalCompositeOperation = "destination-over";   // a JPEG has no transparency: white behind, not black
        context.fillStyle = "white";
        context.fillRect(0, 0, canvas.width, canvas.height);
    }
    return canvas.toDataURL("image/jpeg", 0.92);
}

function problem(text) {
    $("attach-problem").textContent = text;
    $("attach-problem").hidden = !text;
}

function render() {
    const box = $("attachments");
    box.hidden = !images.length;
    box.replaceChildren(...images.map((url, i) => h("figure", {},
        h("img", { src: url, alt: `Image jointe ${i + 1}` }),
        h("button", { type: "button", title: "Retirer l'image", "aria-label": `Retirer l'image ${i + 1}`, onclick: () => { images.splice(i, 1); problem(""); render(); } }, "×"))));
    changed();
}

async function add(files) {
    if (!offered) return;
    problem("");
    const list = generation;
    for (const file of files) {
        if (!file.type.startsWith("image/")) continue;
        if (images.length + preparing >= maxImages) { problem(`Pas plus de ${maxImages} images par message.`); break; }
        ++preparing;
        changed();
        try {
            const url = await toDataUrl(file);
            if (list === generation) images.push(url);
        } catch {
            problem(`« ${file.name || "image"} » ne peut pas être lue comme une image.`);
        }
        --preparing;
        render();
    }
}

const imagesOf = transfer => [...(transfer?.files ?? [])].filter(file => file.type.startsWith("image/"));

/** Shows the controls when the loaded model accepts images, and drops what was attached when it does not. */
export function offerImages(accepts) {
    if (accepts === offered) return;
    offered = accepts;
    $("attach").hidden = !accepts;
    if (!accepts) clearImages();
}

export const attachedImages = () => [...images];
/** True while an image is being read: the message is not complete yet. */
export const preparingImages = () => preparing > 0;

export function clearImages() {
    ++generation;
    images = [];
    problem("");
    render();
}

export function mountAttachments(target, onChange) {
    changed = onChange;
    $("attach").addEventListener("click", () => $("image-file").click());
    $("image-file").addEventListener("change", event => { add([...event.target.files]); event.target.value = ""; });
    $("prompt").addEventListener("paste", event => {
        const pasted = imagesOf(event.clipboardData);
        // A text is pasted as usual, even when its source also offers a picture of it (cells of a spreadsheet).
        if (!offered || !pasted.length || event.clipboardData.getData("text/plain")) return;
        event.preventDefault();
        add(pasted);
    });
    const carriesFiles = event => event.dataTransfer?.types.includes("Files");
    target.addEventListener("dragover", event => {
        if (!carriesFiles(event)) return;
        event.preventDefault();   // else the page would be replaced by the file dropped
        event.dataTransfer.dropEffect = offered ? "copy" : "none";
        target.classList.toggle("dropping", offered);
    });
    target.addEventListener("dragleave", event => { if (!target.contains(event.relatedTarget)) target.classList.remove("dropping"); });
    target.addEventListener("drop", event => {
        if (!carriesFiles(event)) return;
        event.preventDefault();
        target.classList.remove("dropping");
        add(imagesOf(event.dataTransfer));
    });
}
