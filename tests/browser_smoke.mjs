// Headless Chrome or Edge over the DevTools protocol, no npm packages. Loads the built page from disk, checks that
// it draws and reacts, saves 1440 x 900 shots of the three views, a trace and a mid-sweep frame to shots/, drags the
// generation slider on the story and <bos> prompts (shots gen-*.png, plus the last step at 1366 x 768), and logs the
// frame time with 21 and 24 sheets. Fails on any console error, uncaught exception or network request.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const Root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ShotDir = path.join(Root, "shots");
const Page = pathToFileURL(path.join(Root, "index.html")).href;
const LongPrompt = "the red cat sat . the blue fox ran . the green owl swam . the cat is red .";

function findBrowser() {
  const roots = [process.env.ProgramFiles, process.env["ProgramFiles(x86)"], process.env.LocalAppData].filter(Boolean);
  const candidates = [];
  for (const tail of ["Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"]) {
    for (const root of roots) candidates.push(path.join(root, tail));
  }
  candidates.push("/usr/bin/google-chrome", "/usr/bin/chromium");
  return candidates.find((candidate) => fs.existsSync(candidate)) ?? null;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitForFile(file, timeout_ms) {
  const deadline = Date.now() + timeout_ms;
  while (Date.now() < deadline) {
    if (fs.existsSync(file) && fs.readFileSync(file, "utf8").includes("\n")) return fs.readFileSync(file, "utf8");
    await sleep(100);
  }
  throw new Error(`timed out waiting for ${file}`);
}

async function startBrowser(executable) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "tn-smoke-"));
  const browser = spawn(executable, [
    "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run",
    "--no-default-browser-check", "--window-size=1440,900", "--hide-scrollbars", "--enable-gpu",
    "--use-angle=d3d11", "--ignore-gpu-blocklist", "about:blank",
  ], { stdio: "ignore" });
  const port = (await waitForFile(path.join(profile, "DevToolsActivePort"), 15000)).split("\n")[0].trim();
  const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  return { browser, profile, socket };
}

function cdp(socket) {
  let next_id = 0;
  const waiting = new Map();
  const errors = [];
  const requests = [];
  socket.onmessage = (message) => {
    const data = JSON.parse(message.data);
    if (data.id && waiting.has(data.id)) {
      const { resolve, reject } = waiting.get(data.id);
      waiting.delete(data.id);
      data.error ? reject(new Error(data.error.message)) : resolve(data.result);
    } else if (data.method === "Runtime.exceptionThrown") {
      errors.push(data.params.exceptionDetails.exception?.description ?? data.params.exceptionDetails.text);
    } else if (data.method === "Runtime.consoleAPICalled" && (data.params.type === "error" || data.params.type === "warning")) {
      errors.push(data.params.args.map((arg) => arg.value ?? arg.description).join(" "));
    } else if (data.method === "Log.entryAdded" && data.params.entry.level === "error") {
      errors.push(data.params.entry.text);
    } else if (data.method === "Network.requestWillBeSent") {
      requests.push(data.params.request.url);
    }
  };
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    next_id += 1;
    waiting.set(next_id, { resolve, reject });
    socket.send(JSON.stringify({ id: next_id, method, params }));
  });
  const evaluate = async (expression) => {
    const result = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? "evaluate failed");
    return result.result.value;
  };
  return { send, evaluate, errors, requests };
}

async function screenshot(page, name) {
  const { data } = await page.send("Page.captureScreenshot", { format: "png" });
  fs.writeFileSync(path.join(ShotDir, name), Buffer.from(data, "base64"));
}

async function settle(page) {
  for (let tries = 0; tries < 100 && await page.evaluate("window.tn.moving()"); tries++) await sleep(100);
  await sleep(300);
}

async function click(page, x, y) {
  for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) {
    await page.send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
  }
  await sleep(100);
}

async function key(page, name, code) {
  for (const type of ["keyDown", "keyUp"]) await page.send("Input.dispatchKeyEvent", { type, key: name, code });
  await sleep(50);
}

// Drags the slider thumb from its value to `step`, the way a hand would.
async function dragSlider(page, step) {
  const at = await page.evaluate(`(() => {
    const slider = document.getElementById("step");
    const box = slider.getBoundingClientRect();
    return { left: box.left, width: box.width, y: box.top + box.height / 2, value: Number(slider.value), min: Number(slider.min), max: Number(slider.max) };
  })()`);
  const thumb = 13;
  const x = (value) => at.left + thumb / 2 + ((value - at.min) / (at.max - at.min)) * (at.width - thumb);
  await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x(at.value), y: at.y });
  await page.send("Input.dispatchMouseEvent", { type: "mousePressed", x: x(at.value), y: at.y, button: "left", buttons: 1, clickCount: 1 });
  for (let k = 1; k <= 4; k++) {
    await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x(at.value + (step - at.value) * k / 4), y: at.y, button: "left", buttons: 1 });
    await sleep(30);
  }
  await page.send("Input.dispatchMouseEvent", { type: "mouseReleased", x: x(step), y: at.y, button: "left", clickCount: 1 });
  await sleep(80);
}

// Drags to each step and checks the page follows: the front sheet is selected, words 1 to k are in the strip, and
// word k waits for the sweep, then matches the word written above the front sheet. Saves a shot per step.
async function walkSteps(page, check, name, steps, view) {
  const strip = `(() => {
    const s = window.tn.state;
    const newest = document.querySelector("#strip i.new");
    return { step: s.step, shown: s.shown, prompt: s.prompt_length, selected: s.selected,
      count: document.getElementById("step-count").textContent, italic: document.querySelectorAll("#strip i").length,
      newest: newest && newest.textContent, visible: Boolean(newest) && newest.style.visibility !== "hidden",
      above: s.word_labels[s.shown - 1].guess.el.textContent.split(" ")[0] };
  })()`;
  for (const step of steps) {
    await dragSlider(page, step);
    const early = await page.evaluate(strip);
    const ok = early.step === step && early.shown === early.prompt + step - 1 && early.selected === early.shown - 1
      && early.count.startsWith(`step ${step} of`) && early.italic === step;
    check(`${name}: the slider at step ${step} shows ${step - 1} generated sheets and selects the front one`, ok, JSON.stringify(early));
    check(`${name}: at step ${step} word ${step} waits for the sweep`, !early.visible, JSON.stringify(early));
    await settle(page);
    const late = await page.evaluate(strip);
    check(`${name}: at step ${step} the underlined word is the word above the front sheet`, late.visible && late.newest === late.above,
      JSON.stringify(late));
    await screenshot(page, `gen-${name === "<bos>" ? "bos" : name}-${view}-${step}.png`);
  }
}

// Neurons on the first n sheets: 552 fixed per sheet, plus one attention neuron per head, layer and visible token.
const neuronsOf = (n) => n * 552 + 2 * 2 * n * (n + 1) / 2;

function logFrames(label, times) {
  const sorted = [...times].sort((a, b) => a - b);
  const mean = times.reduce((sum, t) => sum + t, 0) / times.length;
  console.log(`${label}: ${(1000 / mean).toFixed(1)} fps, mean frame ${mean.toFixed(2)} ms, p95 ${sorted[Math.floor(0.95 * (sorted.length - 1))].toFixed(2)} ms`);
}

async function main() {
  const executable = findBrowser();
  if (!executable) {
    console.log("SKIP  no Chrome or Edge found");
    return;
  }
  fs.mkdirSync(ShotDir, { recursive: true });
  const { browser, profile, socket } = await startBrowser(executable);
  const page = cdp(socket);
  const checks = [];
  const check = (name, ok, detail = "") => checks.push({ name, ok: Boolean(ok), detail });
  try {
    await page.send("Page.enable");
    await page.send("Runtime.enable");
    await page.send("Log.enable");
    await page.send("Network.enable");
    await page.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
    await page.send("Page.navigate", { url: Page });
    await sleep(1500);
    check("page loads with the first preset at step 1", await page.evaluate("!!(window.tn && window.tn.state.graph && window.tn.state.shown === 14)"));
    const gpu = await page.evaluate(`(() => {
      const gl = document.querySelector("canvas").getContext("webgl2");
      const ext = gl.getExtension("WEBGL_debug_renderer_info");
      return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : "unknown";
    })()`);
    console.log(`renderer: ${gpu}`);

    await sleep(1200);
    await screenshot(page, "sweep.png");
    check("the sweep front is mid-way about 1.2 s after load", await page.evaluate("window.tn.shared.uFront.value < 1e5"));
    await settle(page);
    const pixels = await page.evaluate("window.tn.pixels()");
    check("the canvas is not blank", pixels.inked > pixels.total * 0.02, `${pixels.inked} of ${pixels.total} pixels inked`);
    check("the background is exactly the paper color", pixels.corner.join() === "242,238,227", pixels.corner.join());
    await screenshot(page, "stack.png");

    await key(page, "1", "Digit1");
    await settle(page);
    check("key 1 opens the Diagram view", await page.evaluate("window.tn.state.view === 'diagram'"));
    await screenshot(page, "diagram.png");

    const target = await page.evaluate(`(() => {
      const { graph, selected } = window.tn.state;
      let best = -1;
      for (let u = 0; u < 64; u++) {
        const n = window.tn.find("hidden", 1, selected, u);
        if (best < 0 || Math.abs(graph.neurons.value[n]) > Math.abs(graph.neurons.value[best])) best = n;
      }
      return { n: best, at: window.tn.screenOf(best) };
    })()`);
    await click(page, target.at.x, target.at.y);
    await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 1400, y: 880 });
    check("clicking an MLP hidden neuron traces it", await page.evaluate(`window.tn.state.trace === ${target.n}`),
      await page.evaluate("String(window.tn.state.trace)"));
    check("the info panel lists its incoming lines", await page.evaluate(`!document.getElementById("info").hidden && document.querySelectorAll("#info table")[1].rows.length === 8`));
    await sleep(200);
    await screenshot(page, "trace.png");
    await key(page, "Escape", "Escape");

    // the largest q of layer 1 on the front sheet, then the largest attention weight of that layer
    const strongest = async (row) => page.evaluate(`(() => {
      const { graph, selected } = window.tn.state;
      const r = graph.rows.find((row) => row.key === "${row}" && row.layer === 0);
      let best = -1;
      for (let u = 0; u < r.width; u++) {
        const n = window.tn.find("${row}", 0, selected, u);
        if (!graph.neurons.present[n]) continue;
        if (best < 0 || Math.abs(graph.neurons.value[n]) > Math.abs(graph.neurons.value[best])) best = n;
      }
      return { n: best, at: window.tn.screenOf(best) };
    })()`);
    const q = await strongest("q");
    await click(page, q.at.x, q.at.y);
    await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 1400, y: 880 });
    check("clicking a q neuron traces it", await page.evaluate(`window.tn.state.trace === ${q.n}`), await page.evaluate("String(window.tn.state.trace)"));
    await sleep(200);
    await screenshot(page, "trace-q.png");
    await key(page, "Escape", "Escape");
    const weight = await strongest("weights");
    await click(page, weight.at.x, weight.at.y);
    await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 1400, y: 880 });
    check("an attention neuron's panel shows its score and its 8 terms", await page.evaluate(`window.tn.state.trace === ${weight.n}
      && document.getElementById("info").textContent.includes("softmax of")
      && document.querySelectorAll("#info table")[1].rows.length === 8`), await page.evaluate("document.getElementById('info').textContent"));
    await sleep(200);
    await screenshot(page, "trace-attention.png");
    await key(page, "Escape", "Escape");
    check("Escape clears the trace", await page.evaluate(`window.tn.state.trace === -1 && document.getElementById("info").hidden`));

    await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: target.at.x, y: target.at.y });
    await sleep(150);
    check("hovering a neuron shows its name and value", await page.evaluate(`!document.getElementById("tip").hidden && document.getElementById("tip").textContent.includes("MLP hidden")`));
    await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 1400, y: 880 });

    await key(page, "ArrowLeft", "ArrowLeft");
    check("Left selects the previous token", await page.evaluate("window.tn.state.selected === 12"));
    await key(page, "ArrowRight", "ArrowRight");
    check("Right selects the next token", await page.evaluate("window.tn.state.selected === 13"));

    await key(page, "3", "Digit3");
    await settle(page);
    check("key 3 opens the Tokens view", await page.evaluate("window.tn.state.view === 'tokens'"));
    await screenshot(page, "tokens.png");
    const word = await page.evaluate(`(() => {
      const el = [...document.querySelectorAll(".label.word")].find((label) => label.textContent === "fox" && label.style.visibility !== "hidden");
      if (!el) return null;
      const box = el.getBoundingClientRect();
      return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
    })()`);
    if (word) await click(page, word.x, word.y);
    check("clicking a word under a sheet selects it", await page.evaluate("window.tn.state.selected === 8"));

    // Generation: drag the slider through the story's continuation, then through <bos>'s.
    await key(page, "2", "Digit2");
    await settle(page);
    const story = await page.evaluate(`(() => ({ steps: Number(document.getElementById("step").max), facts: document.getElementById("counts").textContent }))()`);
    check("the story prompt takes 11 steps", story.steps === 11, String(story.steps));
    await walkSteps(page, check, "story", [2, 5], "stack");
    const facts_mid = await page.evaluate(`document.getElementById("counts").textContent`);
    check("the header counts follow the step", facts_mid !== story.facts && facts_mid.includes(`${neuronsOf(18).toLocaleString("en-US")} neurons`), facts_mid);
    await key(page, "1", "Digit1");
    await settle(page);
    await screenshot(page, "gen-story-diagram-mid.png");
    await key(page, "3", "Digit3");
    await settle(page);
    await screenshot(page, "gen-story-tokens-mid.png");
    await walkSteps(page, check, "story", [11], "tokens");
    await key(page, "2", "Digit2");
    await settle(page);
    await screenshot(page, "gen-story-stack-last.png");
    check("the last step shows all 24 sheets", await page.evaluate(`document.getElementById("counts").textContent.includes("${neuronsOf(24).toLocaleString("en-US")} neurons")`));
    await key(page, " ", "Space");
    check("Space replays the sweep of the current step only", await page.evaluate("window.tn.shared.uSweepFrom.value === 23 && window.tn.moving()"));
    await settle(page);
    await dragSlider(page, 3);
    check("moving back hides sheets without a sweep", await page.evaluate("window.tn.state.shown === 16 && window.tn.shared.uFront.value === 1e6"));
    await dragSlider(page, 11);
    await settle(page);
    for (const [width, height] of [[1440, 900], [1366, 768]]) {
      await page.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      await page.evaluate("window.dispatchEvent(new Event('resize'))");
      await sleep(300);
      const fit = await page.evaluate(`(() => {
        const strip = document.getElementById("steps").getBoundingClientRect();
        const legend = document.getElementById("legend").getBoundingClientRect();
        return { left: strip.left, right: strip.right, legend: legend.right, top: strip.top, legend_top: legend.top };
      })()`);
      check(`at ${width} px the 24-token strip fits beside the legend`, fit.left > fit.legend + 8 && fit.right < width - 8, JSON.stringify(fit));
      await screenshot(page, `gen-story-last-${width}.png`);
    }
    await page.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
    await page.evaluate("window.dispatchEvent(new Event('resize'))");

    const refused = await page.evaluate(`(() => {
      const before = window.tn.state.graph;
      const ok = window.tn.type("the purple cat");
      return !ok && window.tn.state.graph === before && document.getElementById("status").textContent.includes("purple");
    })()`);
    check("unknown words are listed and nothing is rebuilt", refused);
    check("prompts over 24 tokens are refused", await page.evaluate(`!window.tn.type("the red cat sat . ".repeat(5))`));
    check("the <bos> preset starts at one sheet, step 1 of 24", await page.evaluate(`window.tn.type("<bos>") && window.tn.state.shown === 1
      && document.getElementById("step-count").textContent === "step 1 of 24"`));
    await settle(page);
    await walkSteps(page, check, "<bos>", [4, 11], "stack");
    await key(page, "3", "Digit3");
    await settle(page);
    await screenshot(page, "gen-bos-tokens-mid.png");
    await walkSteps(page, check, "<bos>", [24], "tokens");
    await key(page, "2", "Digit2");
    await settle(page);
    await screenshot(page, "gen-bos-stack-last.png");
    const times_full = await page.evaluate("window.tn.frameTimes(3000)");
    logFrames("24 tokens, Stack view", times_full);

    check("a 21-token prompt builds", await page.evaluate(`window.tn.type(${JSON.stringify(LongPrompt)}) && window.tn.state.shown === 21`));
    await settle(page);
    await screenshot(page, "stack-21.png");
    logFrames("21 tokens, Stack view", await page.evaluate("window.tn.frameTimes(3000)"));
    await key(page, "3", "Digit3");
    await settle(page);
    await screenshot(page, "tokens-21.png");

    check("no console errors or uncaught exceptions", page.errors.length === 0, page.errors.slice(0, 3).join(" | "));
    const external = page.requests.filter((url) => !url.startsWith("file:") && !url.startsWith("data:") && url !== "about:blank");
    check("no network requests", external.length === 0, external.slice(0, 3).join(" "));
  } finally {
    socket.close();
    browser.kill();
    await sleep(500);
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
  const failed = checks.filter((c) => !c.ok);
  for (const c of failed) console.log(`FAIL  ${c.name}${c.detail ? `  (${c.detail})` : ""}`);
  console.log(`${checks.length - failed.length} of ${checks.length} smoke checks passed; screenshots in ${path.relative(Root, ShotDir)}`);
  process.exitCode = failed.length ? 1 : 0;
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
