const Tokenizer = {
  vocab: ["<bos>", ".", "the", "is",
    "red", "blue", "green", "black", "white", "pink",
    "cat", "dog", "fox", "bird", "fish", "frog", "owl", "bear",
    "sat", "ran", "slept", "swam", "jumped", "ate"],

  words(text) {
    const words = [];
    for (const chunk of text.toLowerCase().split(/\s+/)) {
      for (const piece of chunk.split(/(\.)/)) if (piece) words.push(piece);
    }
    return words;
  },

  encode(text) {
    const words = Tokenizer.words(text);
    if (words[0] === "<bos>") words.shift();
    const tokens = ["<bos>", ...words];
    const ids = [];
    const unknown = [];
    for (const token of tokens) {
      const id = Tokenizer.vocab.indexOf(token);
      if (id < 0) unknown.push(token);
      else ids.push(id);
    }
    return { ids, tokens, unknown };
  },

  decode(ids) {
    return ids.map((id) => Tokenizer.vocab[id]).join(" ");
  },

  // A story ends with the query's period: `is <color> .`
  endsStory(ids) {
    const n = ids.length;
    return n >= 4 && ids[n - 1] === 1 && ids[n - 3] === 3;
  },
};

if (typeof module !== "undefined") module.exports = Tokenizer;
