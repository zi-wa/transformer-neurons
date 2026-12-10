const InfoRows = 8;

const fmt = (value) => (value < 0 ? "−" : "") + Math.abs(value).toFixed(3);
const signed = (value) => `<span class="num${value < 0 ? " neg" : ""}">${value < 0 ? "−" : "+"}${Math.abs(value).toFixed(3)}</span>`;

export function escapeHtml(text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

export function neuronName(graph, tokens, n) {
  const row = graph.rows[graph.neurons.row[n]];
  const unit = graph.neurons.unit[n];
  const sheet = graph.neurons.sheet[n];
  const what = row.key === "tok" || row.key === "logits" ? `${row.label} <i>${escapeHtml(tokens.vocab[unit])}</i>`
    : row.key === "pos" ? `position ${unit}`
    : row.key === "weights" ? `attention to token ${unit % row.group}, head ${Math.floor(unit / row.group) + 1}`
    : row.group ? `${row.label} ${unit}, head ${Math.floor(unit / row.group) + 1}`
    : `${row.label} ${unit}`;
  const layer = row.layer >= 0 ? `layer ${row.layer + 1}, ` : "";
  return { what, where: `${layer}token ${sheet} “${escapeHtml(tokens.words[sheet])}”` };
}

export function createUi({ presets, vocab, onPrompt, onView, onPick, onStep, onSweep, onEscape }) {
  const $ = (id) => document.getElementById(id);
  const prompt = $("prompt");
  const slider = $("step");
  const status = $("status");
  const tip = $("tip");
  const info = $("info");

  $("vocab").textContent = `Vocabulary: ${vocab.join("  ")}`;
  for (const button of document.querySelectorAll(".preset")) {
    const text = presets[Number(button.dataset.preset)];
    button.title = text;
    button.addEventListener("click", () => {
      prompt.value = text;
      onPrompt(text);
    });
  }
  prompt.addEventListener("input", () => onPrompt(prompt.value));
  slider.addEventListener("input", () => onStep(Number(slider.value)));
  for (const button of document.querySelectorAll("#views button")) {
    button.addEventListener("click", () => onView(button.dataset.view));
  }
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      onEscape();
      return;
    }
    if (document.activeElement === prompt) return;
    // on a focused slider the arrows move the slider
    if (document.activeElement === slider && event.key.startsWith("Arrow")) return;
    const view = { 1: "diagram", 2: "stack", 3: "tokens" }[event.key];
    if (view) onView(view);
    else if (event.key === "ArrowLeft") onPick(-1);
    else if (event.key === "ArrowRight") onPick(1);
    else if (event.key === " ") onSweep();
    else return;
    event.preventDefault();
  });

  return {
    prompt,
    setCounts(neurons, lines) {
      $("counts").textContent = `${neurons.toLocaleString("en-US")} neurons, ${lines.toLocaleString("en-US")} lines`;
    },
    // The slider, "step k of N" and the text so far: prompt in ink, generated words 1 to k italic, word k underlined.
    setStep(step, steps, words, prompt_length) {
      slider.max = String(steps);
      slider.value = String(step);
      slider.disabled = steps === 1;
      $("step-count").textContent = `step ${step} of ${steps}`;
      $("strip").innerHTML = words.slice(0, prompt_length + step).map((word, i) => {
        if (i < prompt_length) return escapeHtml(word);
        return `<i class="${i === prompt_length + step - 1 ? "new" : ""}">${escapeHtml(word)}</i>`;
      }).join(" ");
    },
    // word k waits for the sweep to reach the next-word row
    showNewest(shown) {
      const newest = $("strip").querySelector(".new");
      if (newest) newest.style.visibility = shown ? "" : "hidden";
    },
    setStatus(text) {
      status.textContent = text;
      prompt.classList.toggle("bad", text !== "");
    },
    setView(view) {
      for (const button of document.querySelectorAll("#views button")) button.classList.toggle("on", button.dataset.view === view);
    },
    showTip(x, y, { what, where }, value) {
      tip.innerHTML = `${what} <span class="num">${fmt(value)}</span> <span class="where">${where}</span>`;
      tip.hidden = false;
      const w = tip.offsetWidth;
      tip.style.transform = `translate(${Math.min(x + 14, window.innerWidth - w - 8)}px, ${y + 16}px)`;
    },
    hideTip() {
      tip.hidden = true;
    },
    // value, bias and the largest incoming lines of neuron n
    showInfo(graph, tokens, n, incoming) {
      const { neurons, rows } = graph;
      const row = rows[neurons.row[n]];
      const { what, where } = neuronName(graph, tokens, n);
      const lines = [`<tr><td>value</td><td class="num">${fmt(neurons.value[n])}</td></tr>`];
      if (row.key === "hidden") lines.push(`<tr><td>GELU of</td><td class="num">${fmt(neurons.pre[n])}</td></tr>`);
      if (row.key === "weights") lines.push(`<tr><td>softmax of</td><td class="num">${fmt(neurons.pre[n])}</td></tr>`);
      if (row.key === "logits") lines.push(`<tr><td>logit</td><td class="num">${fmt(neurons.pre[n])}</td></tr>`);
      lines.push(`<tr><td>bias</td><td class="num">${fmt(neurons.bias[n])}</td></tr>`);
      const top = incoming.sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, InfoRows);
      const heading = row.key.startsWith("ln") ? `input, normalized with the other ${graph.cfg.d_model - 1} of its row`
        : row.key === "weights" ? `largest of ${incoming.length} terms <i>q</i><sub>d</sub><i>k</i><sub>d</sub> / √${graph.cfg.d_head}`
        : `largest of ${incoming.length} incoming`;
      const term = (q) => {
        const d = neurons.unit[q] % graph.cfg.d_head;
        return `<i>q</i><sub>${d}</sub><i>k</i><sub>${d}</sub>`;
      };
      const sources = top.map((line) => {
        const source = row.key === "weights" ? { what: term(line.from) } : neuronName(graph, tokens, line.from);
        const from_sheet = neurons.sheet[line.from] !== neurons.sheet[n] ? ` <span class="where">(token ${neurons.sheet[line.from]})</span>` : "";
        return `<tr><td>${source.what}${from_sheet}</td><td class="num">${signed(line.value)}</td></tr>`;
      });
      info.innerHTML = `<h3>${what}</h3><p class="where">${where}</p><table>${lines.join("")}</table>`
        + (incoming.length ? `<p class="sub">${heading}</p><table>${sources.join("")}</table>` : "");
      info.hidden = false;
    },
    hideInfo() {
      info.hidden = true;
    },
  };
}
