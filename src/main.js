/* global Weights, Tokenizer, Model */
import { buildGraph, Kind } from "./graph.js";
import { buildLayout } from "./layout.js";
import { findRow } from "./rows.js";
import { generate } from "./generate.js";
import { sharedUniforms, sheetFog } from "./scene/uniforms.js";
import { createStage } from "./scene/stage.js";
import { createNeurons } from "./scene/neurons.js";
import { createLines } from "./scene/lines.js";
import { createLabels } from "./scene/labels.js";
import { pickNeuron } from "./scene/pick.js";
import { createUi, neuronName, escapeHtml } from "./ui.js";

const Presets = ["the red cat sat . the blue fox ran . the cat is", "the red cat sat . the", "<bos>"];
const SweepMs = 2500;
const DragPx = 4;
const LabelDrop = 2.2;

const cfg = Weights.config;
const shared = sharedUniforms();
const stage = createStage(document.getElementById("view"), shared);
const labels = createLabels(document.getElementById("labels"));
// `text` is the prompt, its greedy continuation to T_max (one sheet per word) and the word the last sheet predicts.
// At `step` (from 1) the first `shown` sheets are on screen and the front one outputs generated word `step`.
const state = {
  prompt_ids: [], text: [], prompt_length: 0, step: 1, shown: 0,
  tokens: null, graph: null, layout: null, neurons: null, lines: null,
  selected: 0, view: "stack", sweep_start: null, word_labels: [], row_labels: [],
};
const pointer = { x: 0, y: 0, down: null, moved: false, over: false };

const ui = createUi({
  presets: Presets,
  vocab: Tokenizer.vocab,
  onPrompt: setPrompt,
  onView: setView,
  onPick: (delta) => select(state.selected + delta),
  onStep: setStep,
  onSweep: () => sweep(state.step === 1 ? 0 : state.shown - 1),
  onEscape: clearTrace,
});

function setPrompt(text) {
  const { ids, unknown } = Tokenizer.encode(text);
  if (unknown.length) {
    ui.setStatus(`Not in the vocabulary: ${unknown.join(", ")}`);
    return;
  }
  if (ids.length > cfg.t_max) {
    ui.setStatus(`${ids.length} tokens; the model reads at most ${cfg.t_max}`);
    return;
  }
  ui.setStatus("");
  const same = ids.length === state.prompt_ids.length && ids.every((id, i) => id === state.prompt_ids[i]);
  if (!same) rebuild(ids);
}

// Graph, scales and geometry come from the whole generated run, so a sheet looks the same at every step.
function rebuild(prompt_ids) {
  const first = state.graph === null;
  const generated = generate(Model, Weights, prompt_ids);
  const ids = generated.slice(0, cfg.t_max);
  const text = generated.map((id) => Tokenizer.vocab[id]);
  const fwd = Model.forward(Weights, ids);
  const graph = buildGraph(Weights, fwd);
  const layout = buildLayout(cfg, ids.length);
  if (state.neurons) {
    stage.scene.remove(state.neurons.mesh, state.lines.group);
    state.neurons.dispose();
    state.lines.dispose();
  }
  const neurons = createNeurons(graph, layout, shared);
  const lines = createLines(graph, layout, ids, shared, prompt_ids.length);
  stage.scene.add(neurons.mesh, lines.group);
  stage.setFloor(layout);
  const tokens = { vocab: Tokenizer.vocab, words: text.slice(0, cfg.t_max) };
  Object.assign(state, { prompt_ids, text, prompt_length: prompt_ids.length, shown: 0, tokens, graph, layout, neurons, lines });
  wordLabels(fwd.probs);
  clearTrace();
  setStep(1, first);
}

// Step k is one forward computation: the prompt sheets and the sheets of generated words 1 to k-1, the front one
// outputting word k. Only sheets new to the screen sweep: the earlier ones were computed at an earlier step, which
// is what the KV cache keeps.
function setStep(step, instant = false) {
  const before = state.shown;
  state.step = step;
  state.shown = state.prompt_length + step - 1;
  state.selected = state.shown - 1;
  applySelection();
  const onScreen = (by_sheet) => by_sheet.slice(0, state.shown).reduce((sum, count) => sum + count, 0);
  ui.setCounts(onScreen(state.graph.present_by_sheet), onScreen(state.lines.drawn_by_sheet));
  ui.setStep(step, state.text.length - state.prompt_length, state.text, state.prompt_length);
  if (state.shown > before) sweep(before);
  else stopSweep();
  stage.goTo(state.view, state.layout, state.selected, state.shown, instant);
}

// The token word under each sheet and the predicted next word on top of it.
function wordLabels(probs_by_sheet) {
  labels.clear();
  state.row_labels = [];
  const { layout } = state;
  const spine = findRow(layout.rows, "x0");
  const x = (spine.xs[0] + spine.xs.at(-1)) / 2;
  const bottom = layout.rows[0].y - LabelDrop;
  const top = layout.rows.at(-1).y + LabelDrop;
  state.word_labels = state.tokens.words.map((word, sheet) => {
    const z = layout.sheetZ(sheet);
    const probs = probs_by_sheet[sheet];
    const best = probs.indexOf(Math.max(...probs));
    return {
      word: labels.add({
        html: escapeHtml(word), position: [x, bottom, z], anchor: "below", className: wordClass(sheet, false), sheet, priority: sheet,
        onClick: () => select(sheet),
      }),
      guess: labels.add({
        html: `${escapeHtml(Tokenizer.vocab[best])} <span class="num">${probs[best].toFixed(2)}</span>`,
        position: [x, top, z], anchor: "above", className: "guess", sheet, priority: sheet,
      }),
    };
  });
}

const wordClass = (sheet, on) => `word${sheet >= state.prompt_length ? " gen" : ""}${on ? " on" : ""}`;

// Row names on the selected sheet: residual rows and inputs to the left of the row, branch rows to the right, and
// q, k, v each just before its block. Hidden in the Tokens view, where the sheets are edge-on.
const SpineRows = new Set(["tok", "x0", "mid", "post", "lnf", "logits"]);

function rowLabels() {
  labels.remove(state.row_labels);
  state.row_labels = [];
  if (state.view === "tokens") return;
  const { layout } = state;
  const z = layout.sheetZ(state.selected);
  for (const row of layout.rows) {
    if (row.key === "pos") continue;
    const layer = row.key === "ln1" ? `<span class="layer">layer ${row.layer + 1}</span>` : "";
    const html = layer + (row.key === "tok" ? "token, position" : row.label);
    const before = SpineRows.has(row.key) || row.group && row.key !== "heads";
    state.row_labels.push(labels.add({
      html,
      position: [before ? row.xs[0] - 0.4 : row.xs.at(-1) + 0.4, row.y, z],
      anchor: before ? "before" : "after",
      className: "row",
      sheet: state.selected,
      priority: 1000,
    }));
  }
}

function applySelection() {
  shared.uSelected.value = state.selected;
  shared.uFogZ.value = state.layout.sheetZ(state.selected);
  // sheets past uCut are hidden: the ones not generated yet, and in the Diagram view the ones in front
  shared.uCut.value = state.view === "diagram" ? state.selected : state.shown - 1;
  shared.uCutZ.value = state.layout.sheetZ(shared.uCut.value + 0.5);
  state.word_labels.forEach(({ word, guess }, sheet) => {
    const on = sheet === state.selected;
    labels.restyle(word, wordClass(sheet, on));
    labels.restyle(guess, on ? "guess on" : "guess");
    word.priority = guess.priority = on ? 500 : sheet;
  });
  rowLabels();
}

function select(sheet) {
  const next = Math.max(0, Math.min(state.shown - 1, sheet));
  if (next === state.selected) return;
  state.selected = next;
  applySelection();
  if (state.view === "diagram") stage.goTo("diagram", state.layout, next, state.shown);
}

function setView(view) {
  state.view = view;
  ui.setView(view);
  applySelection();
  stage.goTo(view, state.layout, state.selected, state.shown);
}

function sweep(from_sheet) {
  shared.uSweepFrom.value = from_sheet;
  state.sweep_start = performance.now();
}

function stopSweep() {
  state.sweep_start = null;
  shared.uFront.value = 1e6;
}

function trace(n) {
  const { graph } = state;
  const { lines, neurons } = graph;
  const lit = [n];
  const incoming = [];
  for (let k = 0; k < lines.count; k++) {
    if (lines.to[k] === n) {
      lit.push(lines.from[k]);
      // a key line repeats the term of its query line; the panel lists each term once
      if (lines.kind[k] === Kind.key) continue;
      const value = lines.kind[k] === Kind.norm ? neurons.value[lines.from[k]] : lines.value[k];
      incoming.push({ from: lines.from[k], value });
    } else if (lines.from[k] === n) {
      lit.push(lines.to[k]);
    }
  }
  shared.uTrace.value = n;
  state.neurons.setLit(lit);
  ui.showInfo(graph, state.tokens, n, incoming);
}

function clearTrace() {
  shared.uTrace.value = -1;
  ui.hideInfo();
}

// Labels of hidden sheets are hidden; the Diagram view shows the words of the selected sheet only, the sheets
// behind it are in the fog; on a sweeping sheet a label waits for the front, so the predicted word appears when
// the logits do.
const swept = (item) => item.sheet < shared.uSweepFrom.value || item.position[1] <= shared.uFront.value + 0.01;
const labelShown = (item) => item.sheet <= shared.uCut.value
  && (state.view !== "diagram" || item.sheet === state.selected) && swept(item);
const labelFade = (z) => sheetFog(shared, z);
const hiddenSheet = (n) => state.graph.neurons.sheet[n] > shared.uCut.value || !state.graph.neurons.present[n];
const pickAt = (x, y) => pickNeuron(state.neurons.positions, stage.camera, innerWidth, innerHeight, x, y, hiddenSheet);

const canvas = stage.renderer.domElement;
canvas.addEventListener("pointerdown", (event) => {
  pointer.down = [event.clientX, event.clientY];
});
canvas.addEventListener("pointermove", (event) => {
  pointer.x = event.clientX;
  pointer.y = event.clientY;
  pointer.moved = true;
  pointer.over = true;
});
canvas.addEventListener("pointerleave", () => {
  pointer.moved = false;
  pointer.over = false;
  ui.hideTip();
});
canvas.addEventListener("pointerup", (event) => {
  if (!pointer.down) return;
  const dragged = Math.hypot(event.clientX - pointer.down[0], event.clientY - pointer.down[1]) > DragPx;
  pointer.down = null;
  if (dragged) return;
  const n = pickAt(event.clientX, event.clientY);
  if (n >= 0) trace(n);
  else clearTrace();
});

function updateSweep(now) {
  if (state.sweep_start === null) return;
  const t = Math.min(1, (now - state.sweep_start) / SweepMs);
  const eased = t * t * (3 - 2 * t);
  const low = state.layout.rows[0].y - 0.5;
  const high = state.layout.bounds.max[1] + shared.uBand.value;
  shared.uFront.value = t === 1 ? 1e6 : low + (high - low) * eased;
  if (t === 1) state.sweep_start = null;
}

function frame(now) {
  updateSweep(now);
  stage.step(now);
  labels.place(stage.camera, innerWidth, innerHeight, labelShown, labelFade);
  ui.showNewest(swept(state.word_labels[state.shown - 1].guess));
  if ((pointer.moved || (pointer.over && stage.moving())) && !pointer.down) {
    pointer.moved = false;
    const n = pickAt(pointer.x, pointer.y);
    if (n >= 0) ui.showTip(pointer.x, pointer.y, neuronName(state.graph, state.tokens, n), state.graph.neurons.value[n]);
    else ui.hideTip();
  }
  requestAnimationFrame(frame);
}

ui.setView(state.view);
ui.prompt.value = Presets[0];
setPrompt(Presets[0]);
requestAnimationFrame(frame);

// tests/browser_smoke.mjs reads the page through this.
window.tn = { state, shared, stage };
