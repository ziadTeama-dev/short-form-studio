const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const componentDir = process.argv[2];
const sent = [];
const listeners = {};

class FakeElement {
  constructor(tag = "g", attrs = {}, text = "") {
    this.tagName = tag;
    this.attributes = { ...attrs };
    this.children = [];
    this.parentNode = null;
    this.textContent = text;
    this.handlers = {};
    this.classList = { toggle() {} };
    this.dataset = {};
    this.hidden = false;
    this.src = "";
    this.currentTime = 0;
    this.duration = 9;
    this.readyState = 1;
  }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  hasAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attributes, name); }
  appendChild(child) { child.parentNode = this; this.children.push(child); return child; }
  replaceChildren() { this.children = []; }
  addEventListener(type, callback) { this.handlers[type] = callback; }
  removeAttribute(name) { delete this.attributes[name]; if (name === "src") this.src = ""; }
  load() { this.loadCount = (this.loadCount || 0) + 1; }
  pause() { this.paused = true; }
  closest(selector) {
    let current = this;
    while (current) {
      const pieceMatch = selector.includes("[data-piece][data-mode]") && current.hasAttribute("data-piece") && current.hasAttribute("data-mode");
      const outputMatch = selector.includes("[data-output-index]") && current.hasAttribute("data-output-index");
      if (pieceMatch || outputMatch) return current;
      current = current.parentNode;
    }
    return null;
  }
}

const svg = new FakeElement("svg");
svg.createSVGPoint = () => ({ x: 0, y: 0, matrixTransform() { return this; } });
svg.getScreenCTM = () => ({ inverse: () => ({}) });
svg.setPointerCapture = () => {};
const status = new FakeElement("div");
const previewShell = new FakeElement("div");
const previewVideo = new FakeElement("video");
const previewClock = new FakeElement("div");
const previewCaption = new FakeElement("div");
const previewNote = new FakeElement("div");
const elements = { timeline:svg, status, "preview-shell":previewShell, "preview-video":previewVideo,
  "preview-clock":previewClock, "preview-caption":previewCaption, "preview-note":previewNote };
const document = {
  getElementById(id) { return elements[id] || new FakeElement("div"); },
  createElementNS(_namespace, tag) { return new FakeElement(tag); },
};
const sandbox = {
  document,
  console,
  setTimeout,
  clearTimeout,
  parent: { postMessage(message) { sent.push(message); } },
  addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(`${componentDir}/timeline_logic.js`, "utf8"), sandbox);
vm.runInContext(fs.readFileSync(`${componentDir}/timeline_editor.js`, "utf8"), sandbox);

function dispatchWindow(type, event) { for (const fn of listeners[type] || []) fn(event); }
function render(revision, ranges, previewUrl = "", captions = []) {
  dispatchWindow("message", { data: {
    isStreamlitMessage: true,
    type: "streamlit:render",
    args: { revision, ranges, clip_start: 0, clip_end: 16, waveform: [], captions,
      preview_url: previewUrl, preview_signature: previewUrl ? `sig-${revision}` : "" },
  } });
}
function pointerEvent(target, x, y) {
  return { target, clientX: x, clientY: y, pointerId: 1, preventDefault() {} };
}
function getValueMessage() {
  const found = sent.filter(item => item.type === "streamlit:setComponentValue").at(-1);
  assert.ok(found, "expected the component to send a value to Streamlit");
  return found.value;
}

render(3, [{ start: 0, end: 5 }, { start: 8, end: 12 }]);
const endHandle = new FakeElement("rect", { "data-piece": "0", "data-mode": "end" });
svg.handlers.pointerdown(pointerEvent(endHandle, 118 + (5 / 16) * 867, 68));
const movedX = 118 + (6 / 16) * 867;
dispatchWindow("pointermove", pointerEvent(endHandle, movedX, 68));
dispatchWindow("pointerup", pointerEvent(endHandle, movedX, 68));
const trimValue = getValueMessage();
assert.equal(trimValue.revision, 3);
assert.equal(trimValue.action, "trim");
assert.ok(Math.abs(trimValue.ranges[0].end - 6) < 0.02, `unexpected trim endpoint ${trimValue.ranges[0].end}`);

render(4, trimValue.ranges);
const outputPiece = new FakeElement("rect", { "data-output-index": "0" });
svg.handlers.pointerdown(pointerEvent(outputPiece, 300, 222));
dispatchWindow("pointermove", pointerEvent(outputPiece, 810, 222));
dispatchWindow("pointerup", pointerEvent(outputPiece, 810, 222));
const reorderValue = getValueMessage();
assert.equal(reorderValue.revision, 4);
assert.equal(reorderValue.action, "reorder");
assert.deepEqual(reorderValue.ranges.map(r => r.start), [8, 0]);

// Preview time maps to source time even after output segments are reordered.
render(5, [{ start: 0, end: 5 }, { start: 8, end: 12 }], "/media/preview.mp4", [
  { start: 0, end: 2, text: "first source" }, { start: 8, end: 10, text: "second source" }
]);
assert.equal(previewVideo.src, "/media/preview.mp4");
assert.equal(previewShell.hidden, false);
previewVideo.currentTime = 6;
previewVideo.handlers.timeupdate();
const sourceLine = svg.children.find(child => child.attributes.id === "source-playhead");
const outputLine = svg.children.find(child => child.attributes.id === "output-playhead");
assert.ok(sourceLine && outputLine);
assert.ok(Math.abs(Number(sourceLine.attributes.x1) - (118 + (9 / 16) * 867)) < 0.02,
  `source playhead did not map output 6s to source 9s: ${sourceLine.attributes.x1}`);
assert.ok(Math.abs(Number(outputLine.attributes.x1) - (118 + (6 / 9) * 867)) < 0.02);
assert.match(previewClock.textContent, /Output 0:06\.0 → Source 0:09\.0/);
assert.equal(previewCaption.textContent, "second source");
// Clicking a source track seeks to its matching output position.
previewVideo.currentTime = 0;
svg.handlers.click({ clientX: 118 + (9 / 16) * 867, clientY: 60 });
assert.ok(Math.abs(previewVideo.currentTime - 6) < 0.02);
// Output-lane click uses final montage time rather than source time.
svg.handlers.click({ clientX: 118 + 0.5 * 867, clientY: 220 });
assert.ok(Math.abs(previewVideo.currentTime - 4.5) < 0.02);
console.log("component smoke passed: trim, reorder, playback playhead mapping and source/output click-to-seek");
