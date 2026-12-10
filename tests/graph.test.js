import test from "node:test";
import assert from "node:assert/strict";
import { buildGraph, Kind } from "../src/graph.js";
import { Weights, Presets, forward } from "./model.js";

const cfg = Weights.config;
const Summed = new Set(["x0", "q", "k", "v", "weights", "heads", "attn", "mid", "hidden", "mlp", "post", "logits"]);
// a q.k term is drawn twice (its key line repeats its query line) and a gate multiplies: neither adds to the sum
const Additive = (kind) => kind !== Kind.key && kind !== Kind.gate;
const slotOf = (u) => ({ h: Math.floor(u / cfg.t_max), j: u % cfg.t_max });

for (const prompt of Presets) {
  const fwd = forward(prompt);
  const graph = buildGraph(Weights, fwd);
  const { neurons, lines, rows } = graph;

  test(`${prompt}: every linear neuron is the sum of its incoming lines plus its bias`, () => {
    const sum = new Float64Array(neurons.count);
    for (let n = 0; n < lines.count; n++) if (Additive(lines.kind[n])) sum[lines.to[n]] += lines.value[n];
    let checked = 0;
    for (let n = 0; n < neurons.count; n++) {
      if (!Summed.has(rows[neurons.row[n]].key) || !neurons.present[n]) continue;
      const got = sum[n] + neurons.bias[n];
      assert.ok(Math.abs(got - neurons.pre[n]) < 1e-9, `${rows[neurons.row[n]].key} ${neurons.unit[n]} of sheet ${neurons.sheet[n]}: ${got} vs ${neurons.pre[n]}`);
      checked += 1;
    }
    const T = fwd.ids.length;
    assert.equal(checked, T * (16 + cfg.n_layer * (48 + 5 * 16 + 64) + 24) + cfg.n_layer * cfg.n_head * T * (T + 1) / 2);
  });

  test(`${prompt}: neurons show the model's values`, () => {
    const hidden = rows.find((row) => row.key === "hidden" && row.layer === 1);
    const last = fwd.ids.length - 1;
    const n = graph.id(last, hidden.index, 5);
    assert.equal(neurons.value[n], fwd.layers[1].mlp_act[last][5]);
    assert.equal(neurons.pre[n], fwd.layers[1].mlp_pre[last][5]);
    const logits = rows.find((row) => row.key === "logits");
    assert.equal(neurons.value[graph.id(last, logits.index, 3)], fwd.probs[last][3]);
    for (let n = 0; n < neurons.count; n++) assert.ok(Math.abs(neurons.fill[n]) <= 1);
  });

  test(`${prompt}: attention lines run from earlier-or-equal sheets and sum to 1 per query`, () => {
    const totals = new Map();
    for (let n = 0; n < lines.count; n++) {
      const source_sheet = neurons.sheet[lines.from[n]];
      const target_sheet = neurons.sheet[lines.to[n]];
      if (lines.kind[n] === Kind.key) assert.ok(source_sheet <= target_sheet);
      if (lines.kind[n] !== Kind.attn) {
        if (lines.kind[n] !== Kind.key) assert.equal(source_sheet, target_sheet, "only attention crosses sheets");
        continue;
      }
      assert.ok(source_sheet <= target_sheet);
      assert.equal(rows[neurons.row[lines.from[n]]].key, "v");
      assert.equal(rows[neurons.row[lines.to[n]]].key, "heads");
      assert.equal(neurons.unit[lines.from[n]], neurons.unit[lines.to[n]], "same head and dimension");
      const key = `${lines.to[n]}`;
      totals.set(key, (totals.get(key) ?? 0) + lines.strength[n]);
    }
    assert.equal(totals.size, fwd.ids.length * cfg.n_layer * cfg.d_model);
    for (const total of totals.values()) assert.ok(Math.abs(total - 1) < 1e-9);
  });

  test(`${prompt}: neuron and line counts per sheet match the table`, () => {
    const by_sheet = new Array(fwd.ids.length).fill(0);
    for (let n = 0; n < neurons.count; n++) by_sheet[neurons.sheet[n]] += neurons.present[n];
    by_sheet.forEach((count, i) => {
      assert.equal(count, 48 + 16 + cfg.n_layer * (16 * 10 + 64 + cfg.n_head * (i + 1)) + 16 + 24, `sheet ${i}`);
      assert.equal(graph.presentBySheet[i], count);
    });
    by_sheet.fill(0);
    for (let n = 0; n < lines.count; n++) by_sheet[neurons.sheet[lines.to[n]]] += 1;
    by_sheet.forEach((count, i) => {
      // per (i + 1) key tokens: 16 v lines, 16 query and 16 key lines, 16 gates
      const per_layer = 16 + 16 * 48 + 4 * 16 * (i + 1) + 16 * 16 + 2 * 16 + 16 + 16 * 64 + 64 * 16 + 2 * 16;
      assert.equal(count, 2 * 16 + cfg.n_layer * per_layer + 16 + 16 * 24, `sheet ${i}`);
    });
  });

  test(`${prompt}: every attention neuron is the softmax of its q.k terms, as in the model`, () => {
    const query_sum = new Float64Array(neurons.count);
    const key_sum = new Float64Array(neurons.count);
    for (let n = 0; n < lines.count; n++) {
      if (lines.kind[n] === Kind.query) query_sum[lines.to[n]] += lines.value[n];
      if (lines.kind[n] === Kind.key) key_sum[lines.to[n]] += lines.value[n];
    }
    let checked = 0;
    for (let n = 0; n < neurons.count; n++) {
      const row = rows[neurons.row[n]];
      if (row.key !== "weights") continue;
      const i = neurons.sheet[n];
      const { h, j } = slotOf(neurons.unit[n]);
      assert.equal(Boolean(neurons.present[n]), j <= i);
      if (j > i) continue;
      const L = fwd.layers[row.layer];
      assert.ok(Math.abs(query_sum[n] - L.scores[h][i][j]) < 1e-9, `score ${h} ${i} ${j}`);
      assert.ok(Math.abs(key_sum[n] - query_sum[n]) < 1e-12, "the key lines repeat the same terms");
      assert.equal(neurons.pre[n], L.scores[h][i][j]);
      assert.equal(neurons.value[n], L.attn[h][i][j]);
      checked += 1;
    }
    const T = fwd.ids.length;
    assert.equal(checked, cfg.n_layer * cfg.n_head * T * (T + 1) / 2);
  });

  test(`${prompt}: every q and k neuron has outgoing lines`, () => {
    const outgoing = new Uint32Array(neurons.count);
    for (let n = 0; n < lines.count; n++) outgoing[lines.from[n]] += 1;
    const T = fwd.ids.length;
    for (let n = 0; n < neurons.count; n++) {
      const key = rows[neurons.row[n]].key;
      const i = neurons.sheet[n];
      if (key === "q") assert.equal(outgoing[n], i + 1, `q on sheet ${i}`);
      if (key === "k") assert.equal(outgoing[n], T - i, `k on sheet ${i}`);
    }
  });

  test(`${prompt}: drawing strengths stay in [0, 1]`, () => {
    for (let n = 0; n < lines.count; n++) assert.ok(lines.strength[n] >= 0 && lines.strength[n] <= 1);
  });
}
