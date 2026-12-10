import test from "node:test";
import assert from "node:assert/strict";
import { generate } from "../src/generate.js";
import { Weights, Tokenizer, Model, Presets } from "./model.js";

const t_max = Weights.config.t_max;
const LayerTensors = ["ln1", "qkv", "concat", "attn_out", "resid_mid", "ln2", "mlp_pre", "mlp_act", "mlp_out", "resid_post"];

for (const prompt of Presets) {
  const prompt_ids = Tokenizer.encode(prompt).ids;
  const words = generate(Model, Weights, prompt_ids);
  const ids = words.slice(0, t_max);
  const full = Model.forward(Weights, ids);

  test(`${prompt}: decoding keeps the prompt and stops at T_max sheets plus the last one's word`, () => {
    assert.equal(words.length, t_max + 1);
    assert.deepEqual(ids.slice(0, prompt_ids.length), prompt_ids);
  });

  test(`${prompt}: every generated token is the argmax of the logits before it`, () => {
    for (let p = prompt_ids.length; p <= t_max; p++) {
      const logits = full.logits[p - 1];
      assert.equal(logits[words[p]], Math.max(...logits), `position ${p}`);
    }
  });

  test(`${prompt}: a prefix's forward pass equals the full one on its positions`, () => {
    for (const length of [prompt_ids.length, Math.floor((prompt_ids.length + t_max) / 2), t_max - 1]) {
      const part = Model.forward(Weights, ids.slice(0, length));
      const same = (a, b, name) => a.forEach((row, i) => row.forEach((value, c) =>
        assert.ok(Math.abs(value - b[i][c]) < 1e-12, `${name}[${i}][${c}] at length ${length}`)));
      same(part.x0, full.x0, "x0");
      part.layers.forEach((layer, l) => {
        for (const name of LayerTensors) same(layer[name], full.layers[l][name].slice(0, length), `layer ${l} ${name}`);
        layer.attn.forEach((head, h) => same(head, full.layers[l].attn[h].slice(0, length).map((row) => row.slice(0, length)), `attn ${h}`));
      });
      same(part.logits, full.logits.slice(0, length), "logits");
    }
  });
}
