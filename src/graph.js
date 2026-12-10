import { sheetRows, findRow } from "./rows.js";

// query and key are the two factor lines of one q.k term (the same value twice); gate carries an attention weight
// to the head it multiplies. Only attn (v to heads) and key lines cross sheets.
export const Kind = { embed: 0, dense: 1, attn: 2, skip: 3, norm: 4, query: 5, key: 6, gate: 7 };

const FillGamma = 0.6;
const FillPercentile = { hidden: 0.85, other: 0.95 };
const LinePercentile = 0.99;

function percentile(values, p) {
  if (values.length === 0) return 0;
  const sorted = Float64Array.from(values, Math.abs).sort();
  return sorted[Math.floor(p * (sorted.length - 1))];
}

const oneHot = (n, hot) => Array.from({ length: n }, (_, c) => (c === hot ? 1 : 0));

// Value, pre-activation and bias of every row for token i, straight from Model.forward.
function rowReader(weights, fwd) {
  const cfg = weights.config;
  const t = weights.tensors;
  const d = cfg.d_model;
  const zeros = (n) => new Array(n).fill(0);
  return (row, i) => {
    const L = fwd.layers[row.layer];
    const p = t.layers[row.layer];
    const qkv = (part) => ({ value: L.qkv[i].slice(part * d, (part + 1) * d), bias: p.b_qkv.slice(part * d, (part + 1) * d) });
    switch (row.key) {
      case "tok": return { value: oneHot(row.width, fwd.ids[i]), bias: zeros(row.width) };
      case "pos": return { value: oneHot(row.width, i), bias: zeros(row.width) };
      case "x0": return { value: fwd.x0[i], bias: zeros(d) };
      case "ln1": return { value: L.ln1[i], bias: p.ln1_b };
      case "q": return qkv(0);
      case "k": return qkv(1);
      case "v": return qkv(2);
      // slot j of head h: the weight token i gives token j and the scaled score it is the softmax of; slots past i
      // are masked and have no neuron
      case "weights": {
        const slot = (u) => ({ h: Math.floor(u / cfg.t_max), j: u % cfg.t_max });
        const pick = (table) => Array.from({ length: row.width }, (_, u) => {
          const { h, j } = slot(u);
          return j <= i ? table[h][i][j] : 0;
        });
        return { value: pick(L.attn), pre: pick(L.scores), bias: zeros(row.width) };
      }
      case "heads": return { value: L.concat[i], bias: zeros(d) };
      case "attn": return { value: L.attn_out[i], bias: p.b_O };
      case "mid": return { value: L.resid_mid[i], bias: zeros(d) };
      case "ln2": return { value: L.ln2[i], bias: p.ln2_b };
      case "hidden": return { value: L.mlp_act[i], pre: L.mlp_pre[i], bias: p.b_1 };
      case "mlp": return { value: L.mlp_out[i], bias: p.b_2 };
      case "post": return { value: L.resid_post[i], bias: zeros(d) };
      case "lnf": return { value: fwd.lnf[i], bias: t.lnf_b };
      case "logits": return { value: fwd.probs[i], pre: fwd.logits[i], bias: zeros(row.width) };
    }
    throw new Error(`no data for row ${row.key}`);
  };
}

// Neurons and lines of the whole forward pass. Neuron id = sheet * perSheet + row.offset + unit; the masked
// attention slots (key token after the query) keep their ids but are not `present`.
// `pre` is what the incoming lines sum to (with the bias): the GELU input for MLP hidden, the logit for logits, the
// score for an attention weight (its query lines only; the key lines repeat the same terms).
export function buildGraph(weights, fwd) {
  const cfg = weights.config;
  const t = weights.tensors;
  const n_tok = fwd.ids.length;
  const rows = sheetRows(cfg);
  const per_sheet = rows.reduce((sum, row) => sum + row.width, 0);
  const count = n_tok * per_sheet;
  const neurons = {
    count,
    sheet: new Int32Array(count),
    row: new Int32Array(count),
    unit: new Int32Array(count),
    value: new Float64Array(count),
    pre: new Float64Array(count),
    bias: new Float64Array(count),
    fill: new Float32Array(count),
    present: new Uint8Array(count),
  };
  const present_by_sheet = new Array(n_tok).fill(0);
  const read = rowReader(weights, fwd);
  const id = (sheet, row, unit) => sheet * per_sheet + row.offset + unit;

  const row_scale = rows.map((row) => {
    if (["tok", "pos", "weights", "logits"].includes(row.key)) return 1;
    const values = [];
    for (let i = 0; i < n_tok; i++) values.push(...read(row, i).value);
    return percentile(values, row.key === "hidden" ? FillPercentile.hidden : FillPercentile.other) || 1;
  });
  const fillOf = (value, scale) => Math.sign(value) * Math.min(1, Math.abs(value) / scale) ** FillGamma;

  for (let i = 0; i < n_tok; i++) {
    for (const row of rows) {
      const { value, pre, bias } = read(row, i);
      for (let u = 0; u < row.width; u++) {
        const n = id(i, row, u);
        neurons.sheet[n] = i;
        neurons.row[n] = row.index;
        neurons.unit[n] = u;
        neurons.value[n] = value[u];
        neurons.pre[n] = pre ? pre[u] : value[u];
        neurons.bias[n] = bias[u];
        neurons.fill[n] = fillOf(value[u], row_scale[row.index]);
        neurons.present[n] = row.key !== "weights" || u % cfg.t_max <= i;
        present_by_sheet[i] += neurons.present[n];
      }
    }
  }

  const from = [];
  const to = [];
  const values = [];
  const kinds = [];
  const groups = [];
  const strength = [];
  const group_index = new Map();
  const add = (kind, source, target, value, fixed_strength) => {
    from.push(source);
    to.push(target);
    values.push(value);
    kinds.push(kind);
    if (fixed_strength === undefined) {
      const key = `${neurons.row[source]}>${neurons.row[target]}`;
      if (!group_index.has(key)) group_index.set(key, group_index.size);
      groups.push(group_index.get(key));
      strength.push(0);
    } else {
      groups.push(-1);
      strength.push(fixed_strength);
    }
  };
  const dense = (i, src, targets, src_values, weight) => {
    const width = targets[0].width;
    for (let a = 0; a < src.width; a++) {
      for (let o = 0; o < weight[0].length; o++) {
        add(Kind.dense, id(i, src, a), id(i, targets[Math.floor(o / width)], o % width), src_values[a] * weight[a][o]);
      }
    }
  };
  // Lines that carry a value unchanged are drawn by that value on the fill scale of the row showing it: the source
  // for a skip, the LayerNorm output for a norm line.
  const carry = (kind, i, src, dst) => {
    const shown = kind === Kind.norm ? dst : src;
    for (let u = 0; u < dst.width; u++) {
      const carried = neurons.value[id(i, shown, u)];
      add(kind, id(i, src, u), id(i, dst, u), carried, Math.min(1, Math.abs(carried) / row_scale[shown.index]) ** FillGamma);
    }
  };

  const tok = findRow(rows, "tok");
  const pos = findRow(rows, "pos");
  const x0 = findRow(rows, "x0");
  for (let i = 0; i < n_tok; i++) {
    for (let c = 0; c < cfg.d_model; c++) {
      add(Kind.embed, id(i, tok, fwd.ids[i]), id(i, x0, c), t.W_E[fwd.ids[i]][c]);
      add(Kind.embed, id(i, pos, i), id(i, x0, c), t.W_P[i][c]);
    }
    let resid = x0;
    for (let l = 0; l < cfg.n_layer; l++) {
      const L = fwd.layers[l];
      const p = t.layers[l];
      const [ln1, q, k, v, weights, heads, attn, mid, ln2, hidden, mlp, post] =
        ["ln1", "q", "k", "v", "weights", "heads", "attn", "mid", "ln2", "hidden", "mlp", "post"].map((key) => findRow(rows, key, l));
      carry(Kind.norm, i, resid, ln1);
      dense(i, ln1, [q, k, v], L.ln1[i], p.W_qkv);
      const root = Math.sqrt(cfg.d_head);
      for (let h = 0; h < cfg.n_head; h++) {
        for (let j = 0; j <= i; j++) {
          const slot = id(i, weights, h * cfg.t_max + j);
          const a = L.attn[h][i][j];
          for (let c = 0; c < cfg.d_head; c++) {
            const u = h * cfg.d_head + c;
            const term = L.q[h][i][c] * L.k[h][j][c] / root;
            add(Kind.query, id(i, q, u), slot, term);
            add(Kind.key, id(j, k, u), slot, term);
            add(Kind.gate, slot, id(i, heads, u), a, a);
            add(Kind.attn, id(j, v, u), id(i, heads, u), a * L.v[h][j][c], a);
          }
        }
      }
      dense(i, heads, [attn], L.concat[i], p.W_O);
      carry(Kind.skip, i, resid, mid);
      carry(Kind.skip, i, attn, mid);
      carry(Kind.norm, i, mid, ln2);
      dense(i, ln2, [hidden], L.ln2[i], p.W_1);
      dense(i, hidden, [mlp], L.mlp_act[i], p.W_2);
      carry(Kind.skip, i, mid, post);
      carry(Kind.skip, i, mlp, post);
      resid = post;
    }
    const lnf = findRow(rows, "lnf");
    const logits = findRow(rows, "logits");
    carry(Kind.norm, i, resid, lnf);
    for (let a = 0; a < cfg.d_model; a++) {
      for (let w = 0; w < cfg.vocab_size; w++) add(Kind.dense, id(i, lnf, a), id(i, logits, w), fwd.lnf[i][a] * t.W_E[w][a]);
    }
  }

  const group_values = Array.from({ length: group_index.size }, () => []);
  groups.forEach((g, n) => { if (g >= 0) group_values[g].push(values[n]); });
  const group_scale = group_values.map((list) => percentile(list, LinePercentile) || 1);
  groups.forEach((g, n) => { if (g >= 0) strength[n] = Math.min(1, Math.abs(values[n]) / group_scale[g]); });

  return {
    cfg,
    n_tok,
    rows,
    perSheet: per_sheet,
    presentBySheet: present_by_sheet,
    rowScale: row_scale,
    neurons,
    lines: {
      count: from.length,
      from: Int32Array.from(from),
      to: Int32Array.from(to),
      value: Float64Array.from(values),
      strength: Float64Array.from(strength),
      kind: Uint8Array.from(kinds),
    },
    id: (sheet, row, unit) => sheet * per_sheet + rows[row].offset + unit,
  };
}
