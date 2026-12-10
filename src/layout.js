import { sheetRows } from "./rows.js";

// World units: neurons 1 apart in x, rows stacked in y, one sheet per token in z (last token in front).
export const Spacing = {
  sheet: 8,
  branch: 20,
  head_gap: 0.6,
  block_gap: 1.4,
};

// Height of the step below each row; dense maps get more room than 1:1 joins.
const Rise = {
  tok: 0, pos: 0, x0: 3.5,
  ln1: 2, q: 4, k: 4, v: 4, weights: 2.5, heads: 3.5, attn: 4, mid: 2,
  ln2: 2, hidden: 4.5, mlp: 4.5, post: 2,
  lnf: 2, logits: 4,
};

// Head groups of the attention weights hold T_max slots each, so they get the wider gap.
const groupGap = (row) => (row.key === "weights" ? Spacing.block_gap : Spacing.head_gap);
const groupsBefore = (row, u) => (row.group ? Math.floor(u / row.group) : 0);
const rowSpan = (row) => row.width - 1 + groupsBefore(row, row.width - 1) * groupGap(row);

// q and k side by side with the attention weights over them, v (and heads above it) past the weights' right end.
function rowStart(row, spans) {
  const b = Spacing.branch;
  const qkv_step = spans.q + 1 + Spacing.block_gap;
  const weights_start = b - 2;
  const v_start = weights_start + spans.weights + 1 + Spacing.block_gap;
  const qkv_mid = (b + v_start + spans.v) / 2;
  switch (row.key) {
    case "tok": return (spans.x0 - spans.tok) / 2;
    case "pos": return (spans.x0 - spans.tok) / 2 + spans.tok + 3;
    case "x0": case "mid": case "post": case "lnf": return 0;
    case "logits": return (spans.x0 - spans.logits) / 2;
    case "q": return b;
    case "k": return b + qkv_step;
    case "weights": return weights_start;
    case "v": case "heads": return v_start;
    case "ln1": case "attn": return qkv_mid - spans.ln1 / 2;
    case "hidden": return b;
    case "ln2": case "mlp": return b + (spans.hidden - spans.ln2) / 2;
  }
  throw new Error(`no place for row ${row.key}`);
}

export function buildLayout(cfg, n_tok) {
  const rows = sheetRows(cfg);
  const spans = {};
  for (const row of rows) spans[row.key] = rowSpan(row);
  let y = 0;
  const placed = rows.map((row) => {
    y += Rise[row.key];
    const start = rowStart(row, spans);
    const xs = Float64Array.from({ length: row.width }, (_, u) =>
      start + u + groupsBefore(row, u) * groupGap(row));
    return { ...row, y, xs };
  });
  const sheetZ = (sheet) => sheet * Spacing.sheet;
  const min_x = Math.min(...placed.map((row) => row.xs[0]));
  const max_x = Math.max(...placed.map((row) => row.xs[row.width - 1]));
  return {
    rows: placed,
    n_tok,
    sheetZ,
    position: (sheet, row, unit) => [placed[row].xs[unit], placed[row].y, sheetZ(sheet)],
    bounds: { min: [min_x, 0, 0], max: [max_x, y, sheetZ(n_tok - 1)] },
  };
}
