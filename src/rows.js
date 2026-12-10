// The rows of one sheet, bottom to top. Rows with a `group` are one group of that many units per head, side by side:
// d_head dimensions for q, k, v and heads, T_max key slots for the attention weights (slot j is token j).
export function sheetRows(cfg) {
  const d = cfg.d_model;
  const dh = cfg.d_head;
  const rows = [
    { key: "tok", layer: -1, width: cfg.vocab_size, name: "token one-hot", label: "token" },
    { key: "pos", layer: -1, width: cfg.t_max, name: "position one-hot", label: "position" },
    { key: "x0", layer: -1, width: d, name: "x0", label: "<i>x</i><sub>0</sub>" },
  ];
  for (let l = 0; l < cfg.n_layer; l++) {
    rows.push(
      { key: "ln1", layer: l, width: d, name: "LN1", label: "LN1" },
      { key: "q", layer: l, width: d, group: dh, name: "q", label: "<i>q</i>" },
      { key: "k", layer: l, width: d, group: dh, name: "k", label: "<i>k</i>" },
      { key: "v", layer: l, width: d, group: dh, name: "v", label: "<i>v</i>" },
      { key: "weights", layer: l, width: cfg.n_head * cfg.t_max, group: cfg.t_max, name: "attention", label: "attention" },
      { key: "heads", layer: l, width: d, group: dh, name: "heads", label: "heads" },
      { key: "attn", layer: l, width: d, name: "attn out", label: "attn out" },
      { key: "mid", layer: l, width: d, name: "resid mid", label: "resid mid" },
      { key: "ln2", layer: l, width: d, name: "LN2", label: "LN2" },
      { key: "hidden", layer: l, width: cfg.d_ff, name: "MLP hidden", label: "MLP hidden" },
      { key: "mlp", layer: l, width: d, name: "MLP out", label: "MLP out" },
      { key: "post", layer: l, width: d, name: "resid post", label: "resid post" },
    );
  }
  rows.push(
    { key: "lnf", layer: -1, width: d, name: "final LN", label: "final LN" },
    { key: "logits", layer: -1, width: cfg.vocab_size, name: "logits", label: "next word" },
  );
  let offset = 0;
  rows.forEach((row, index) => {
    row.index = index;
    row.offset = offset;
    offset += row.width;
  });
  return rows;
}

export const findRow = (rows, key, layer = -1) => rows.find((row) => row.key === key && row.layer === layer);
