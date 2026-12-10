import test from "node:test";
import assert from "node:assert/strict";
import { buildLayout } from "../src/layout.js";
import { Weights } from "./model.js";

const cfg = Weights.config;

for (const n_tok of [1, 14, cfg.t_max]) {
  const layout = buildLayout(cfg, n_tok);

  test(`${n_tok} tokens: no two neurons share a position`, () => {
    const seen = new Set();
    for (let s = 0; s < n_tok; s++) {
      layout.rows.forEach((row, r) => {
        for (let u = 0; u < row.width; u++) {
          const key = layout.position(s, r, u).map((v) => v.toFixed(4)).join(",");
          assert.ok(!seen.has(key), `${row.key}/${row.layer} ${u} on sheet ${s} at ${key}`);
          seen.add(key);
        }
      });
    }
  });

  test(`${n_tok} tokens: rows of a sheet do not overlap`, () => {
    const boxes = layout.rows.map((row) => ({ row, x0: row.xs[0] - 0.5, x1: row.xs[row.width - 1] + 0.5, y: row.y }));
    for (let a = 0; a < boxes.length; a++) {
      for (let b = a + 1; b < boxes.length; b++) {
        const same_level = boxes[a].y === boxes[b].y;
        const apart = boxes[a].x1 < boxes[b].x0 || boxes[b].x1 < boxes[a].x0;
        assert.ok(!same_level || apart, `${boxes[a].row.key} and ${boxes[b].row.key}`);
      }
    }
  });

  test(`${n_tok} tokens: rows rise from inputs to logits and sheets are evenly spaced`, () => {
    const ys = layout.rows.map((row) => row.y);
    for (let r = 1; r < ys.length; r++) assert.ok(ys[r] >= ys[r - 1]);
    assert.equal(layout.rows.at(-1).key, "logits");
    const gaps = Array.from({ length: n_tok - 1 }, (_, s) => layout.sheetZ(s + 1) - layout.sheetZ(s));
    for (const gap of gaps) assert.equal(gap, gaps[0]);
    if (n_tok > 1) assert.ok(layout.sheetZ(n_tok - 1) > layout.sheetZ(0), "the last token is in front");
  });

  test(`${n_tok} tokens: heads sit directly above v and the MLP hidden row is the widest`, () => {
    for (let l = 0; l < cfg.n_layer; l++) {
      const v = layout.rows.find((row) => row.key === "v" && row.layer === l);
      const heads = layout.rows.find((row) => row.key === "heads" && row.layer === l);
      assert.deepEqual([...heads.xs], [...v.xs]);
      assert.ok(heads.y > v.y);
    }
    const span = (row) => row.xs[row.width - 1] - row.xs[0];
    const hidden = layout.rows.find((row) => row.key === "hidden");
    for (const row of layout.rows) if (row.key !== "hidden") assert.ok(span(row) < span(hidden), row.key);
  });
}
