const Model = {
  affine(rows, weight, bias) {
    const n_in = weight.length;
    const n_out = weight[0].length;
    return rows.map((row) => {
      const out = new Array(n_out);
      for (let c = 0; c < n_out; c++) {
        let sum = 0;
        for (let k = 0; k < n_in; k++) sum += row[k] * weight[k][c];
        out[c] = bias ? sum + bias[c] : sum;
      }
      return out;
    });
  },

  layerNorm(rows, gain, bias, eps) {
    const mean = [];
    const variance = [];
    const hat = [];
    const out = [];
    for (const row of rows) {
      let sum = 0;
      for (const value of row) sum += value;
      const m = sum / row.length;
      let sq = 0;
      for (const value of row) sq += (value - m) * (value - m);
      const v = sq / row.length;
      const denom = Math.sqrt(v + eps);
      const h = row.map((value) => (value - m) / denom);
      mean.push(m);
      variance.push(v);
      hat.push(h);
      out.push(h.map((value, c) => value * gain[c] + bias[c]));
    }
    return { mean, variance, hat, out };
  },

  gelu(x) {
    return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
  },

  softmaxRow(row) {
    let max = -Infinity;
    for (const value of row) if (value > max) max = value;
    const exps = row.map((value) => Math.exp(value - max));
    let sum = 0;
    for (const value of exps) sum += value;
    return exps.map((value) => value / sum);
  },

  unembedding(weights) {
    const tensors = weights.tensors;
    if (tensors.W_U) return tensors.W_U;
    const d = weights.config.d_model;
    return Array.from({ length: d }, (_, k) => tensors.W_E.map((row) => row[k]));
  },

  forward(weights, ids, { causal = true } = {}) {
    const cfg = weights.config;
    const tensors = weights.tensors;
    const n_tok = ids.length;
    const d = cfg.d_model;
    const n_head = cfg.n_head;
    const d_head = cfg.d_head;
    const scale = Math.sqrt(d_head);
    const tok = ids.map((id) => tensors.W_E[id].slice());
    const pos = ids.map((_, i) => tensors.W_P[i].slice());
    const x0 = tok.map((row, i) => row.map((value, c) => value + pos[i][c]));
    const result = { ids: ids.slice(), causal, tok, pos, x0, layers: [] };
    let x = x0;
    for (const layer of tensors.layers) {
      const rec = { resid_pre: x };
      const ln1 = Model.layerNorm(x, layer.ln1_g, layer.ln1_b, cfg.ln_eps);
      Object.assign(rec, { ln1_mean: ln1.mean, ln1_var: ln1.variance, ln1_hat: ln1.hat, ln1: ln1.out });
      const qkv = Model.affine(ln1.out, layer.W_qkv, layer.b_qkv);
      const split = (offset) => Array.from({ length: n_head }, (_, h) =>
        qkv.map((row) => row.slice(offset + h * d_head, offset + (h + 1) * d_head)));
      const q = split(0);
      const k = split(d);
      const v = split(2 * d);
      const scores = [];
      const masked = [];
      const attn = [];
      const head_out = [];
      for (let h = 0; h < n_head; h++) {
        const s = q[h].map((qi) => k[h].map((kj) => {
          let dot = 0;
          for (let c = 0; c < d_head; c++) dot += qi[c] * kj[c];
          return dot / scale;
        }));
        const m = s.map((row, i) => row.map((value, j) => (causal && j > i ? -Infinity : value)));
        const a = m.map((row) => Model.softmaxRow(row));
        const o = a.map((weightsRow) => {
          const out = new Array(d_head).fill(0);
          for (let j = 0; j < n_tok; j++) {
            for (let c = 0; c < d_head; c++) out[c] += weightsRow[j] * v[h][j][c];
          }
          return out;
        });
        scores.push(s);
        masked.push(m);
        attn.push(a);
        head_out.push(o);
      }
      const concat = ids.map((_, i) => [].concat(...head_out.map((o) => o[i])));
      const attn_out = Model.affine(concat, layer.W_O, layer.b_O);
      const resid_mid = x.map((row, i) => row.map((value, c) => value + attn_out[i][c]));
      const ln2 = Model.layerNorm(resid_mid, layer.ln2_g, layer.ln2_b, cfg.ln_eps);
      const mlp_pre = Model.affine(ln2.out, layer.W_1, layer.b_1);
      const mlp_act = mlp_pre.map((row) => row.map(Model.gelu));
      const mlp_out = Model.affine(mlp_act, layer.W_2, layer.b_2);
      const resid_post = resid_mid.map((row, i) => row.map((value, c) => value + mlp_out[i][c]));
      Object.assign(rec, {
        qkv, q, k, v, scores, masked, attn, head_out, concat, attn_out, resid_mid,
        ln2_mean: ln2.mean, ln2_var: ln2.variance, ln2_hat: ln2.hat, ln2: ln2.out,
        mlp_pre, mlp_act, mlp_out, resid_post,
      });
      result.layers.push(rec);
      x = resid_post;
    }
    const lnf = Model.layerNorm(x, tensors.lnf_g, tensors.lnf_b, cfg.ln_eps);
    Object.assign(result, { lnf_mean: lnf.mean, lnf_var: lnf.variance, lnf_hat: lnf.hat, lnf: lnf.out });
    result.logits = Model.affine(lnf.out, Model.unembedding(weights), null);
    result.probs = result.logits.map((row) => Model.softmaxRow(row));
    return result;
  },

  createCache() {
    return { length: 0, layers: [] };
  },

  // Multiply-adds of the matrix products only; LayerNorm, GELU and softmax are a few per element and left out.
  stepCost(length, cfg = Model.defaultConfig) {
    const d = cfg.d_model;
    const per_layer = d * 3 * d + cfg.n_head * 2 * length * cfg.d_head + d * d + 2 * d * cfg.d_ff;
    return cfg.n_layer * per_layer + d * cfg.vocab_size;
  },

  fullCost(n_tok, cfg = Model.defaultConfig) {
    const d = cfg.d_model;
    const per_layer = n_tok * (d * 3 * d + d * d + 2 * d * cfg.d_ff) + cfg.n_head * 2 * n_tok * n_tok * cfg.d_head;
    return cfg.n_layer * per_layer + n_tok * d * cfg.vocab_size;
  },

  defaultConfig: { vocab_size: 24, d_model: 16, n_layer: 2, n_head: 2, d_head: 8, d_ff: 64 },

  step(weights, cache, id) {
    const cfg = weights.config;
    const tensors = weights.tensors;
    const d = cfg.d_model;
    const d_head = cfg.d_head;
    const scale = Math.sqrt(d_head);
    const position = cache.length;
    let x = tensors.W_E[id].map((value, c) => value + tensors.W_P[position][c]);
    const record = { position, id, q: [], k: [], v: [], attn: [] };
    tensors.layers.forEach((layer, l) => {
      if (!cache.layers[l]) {
        cache.layers[l] = { k: Array.from({ length: cfg.n_head }, () => []), v: Array.from({ length: cfg.n_head }, () => []) };
      }
      const slot = cache.layers[l];
      const ln1 = Model.layerNorm([x], layer.ln1_g, layer.ln1_b, cfg.ln_eps).out;
      const qkv = Model.affine(ln1, layer.W_qkv, layer.b_qkv)[0];
      const concat = [];
      const q_rows = [];
      const k_rows = [];
      const v_rows = [];
      const attn_rows = [];
      for (let h = 0; h < cfg.n_head; h++) {
        const q = qkv.slice(h * d_head, (h + 1) * d_head);
        const k = qkv.slice(d + h * d_head, d + (h + 1) * d_head);
        const v = qkv.slice(2 * d + h * d_head, 2 * d + (h + 1) * d_head);
        slot.k[h].push(k);
        slot.v[h].push(v);
        const scores = slot.k[h].map((kj) => {
          let dot = 0;
          for (let c = 0; c < d_head; c++) dot += q[c] * kj[c];
          return dot / scale;
        });
        const attn = Model.softmaxRow(scores);
        const out = new Array(d_head).fill(0);
        slot.v[h].forEach((vj, j) => {
          for (let c = 0; c < d_head; c++) out[c] += attn[j] * vj[c];
        });
        concat.push(...out);
        q_rows.push(q);
        k_rows.push(k);
        v_rows.push(v);
        attn_rows.push(attn);
      }
      const attn_out = Model.affine([concat], layer.W_O, layer.b_O)[0];
      const resid_mid = x.map((value, c) => value + attn_out[c]);
      const ln2 = Model.layerNorm([resid_mid], layer.ln2_g, layer.ln2_b, cfg.ln_eps).out;
      const mlp_act = Model.affine(ln2, layer.W_1, layer.b_1)[0].map(Model.gelu);
      const mlp_out = Model.affine([mlp_act], layer.W_2, layer.b_2)[0];
      x = resid_mid.map((value, c) => value + mlp_out[c]);
      record.q.push(q_rows);
      record.k.push(k_rows);
      record.v.push(v_rows);
      record.attn.push(attn_rows);
    });
    cache.length = position + 1;
    const lnf = Model.layerNorm([x], tensors.lnf_g, tensors.lnf_b, cfg.ln_eps).out;
    record.logits = Model.affine(lnf, Model.unembedding(weights), null)[0];
    record.macs = Model.stepCost(cache.length, cfg);
    return record;
  },
};

if (typeof module !== "undefined") module.exports = Model;
