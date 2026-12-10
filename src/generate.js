const argmax = (values) => values.reduce((best, value, i) => (value > values[best] ? i : best), 0);

// Greedy decoding with one Model.step per token on a KV cache: the prompt, the words that fill the context to t_max,
// and the word the last of them predicts, which has no room to be read back. Returns t_max + 1 ids.
export function generate(Model, weights, prompt_ids) {
  const cache = Model.createCache();
  let record;
  for (const id of prompt_ids) record = Model.step(weights, cache, id);
  const ids = prompt_ids.slice();
  while (ids.length < weights.config.t_max) {
    ids.push(argmax(record.logits));
    record = Model.step(weights, cache, ids.at(-1));
  }
  ids.push(argmax(record.logits));
  return ids;
}
