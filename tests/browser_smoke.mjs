// Loads the built page in headless Chrome or Edge over the DevTools protocol, works every control, saves the shots to
// shots/ and logs the frame time. Fails on any console error, uncaught exception or network request.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const Root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ShotDir = path.join(Root, "shots");
const Page = pathToFileURL(path.join(Root, "index.html")).href;
const Paper = [242, 238, 227];
const LongPrompt = "the red cat sat . the blue fox ran . the green owl swam . the cat is red .";

function findBrowser() {
  const roots = [process.env.ProgramFiles, process.env["ProgramFiles(x86)"], process.env.LocalAppData].filter(Boolean);
  return ["Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"]
    .flatMap((tail) => roots.map((root) => path.join(root, tail)))
    .find((candidate) => fs.existsSync(candidate));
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
  socket.onmessage = (event) => {
    const { id, error, result, method, params } = JSON.parse(event.data);
    if (waiting.has(id)) {
      const { resolve, reject } = waiting.get(id);
      waiting.delete(id);
      if (error) reject(new Error(error.message));
      else resolve(result);
    } else if (method === "Runtime.exceptionThrown") {
      errors.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
    } else if (method === "Runtime.consoleAPICalled" && (params.type === "error" || params.type === "warning")) {
      errors.push(params.args.map((arg) => arg.value ?? arg.description).join(" "));
    } else if (method === "Log.entryAdded" && params.entry.level === "error") {
      errors.push(params.entry.text);
    } else if (method === "Network.requestWillBeSent") {
      requests.push(params.request.url);
    }
  };
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    next_id += 1;
    waiting.set(next_id, { resolve, reject });
    socket.send(JSON.stringify({ id: next_id, method, params }));
  });
  const evaluate = async (expression) => {
    const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? "evaluate failed");
    return result.value;
  };
  return { send, evaluate, errors, requests };
}

// Runs in the page, on top of the `tn` object src/main.js leaves there.
function installHelpers(paper) {
  const { state, shared, stage } = window.tn;
  Object.assign(window.tn, {
    moving: () => stage.moving() || state.sweep_start !== null,
    traced: () => shared.uTrace.value,

    // Types a prompt and tells whether the page took it.
    type(text) {
      const prompt = document.getElementById("prompt");
      prompt.value = text;
      prompt.dispatchEvent(new Event("input"));
      return document.getElementById("status").textContent === "";
    },

    // The largest neuron of a row on the selected sheet and where it is on screen.
    strongest(key, layer) {
      const { graph, layout, selected } = state;
      const { value, present, unit } = graph.neurons;
      const row = graph.rows.find((r) => r.key === key && r.layer === layer);
      const n = Array.from({ length: row.width }, (_, u) => graph.id(selected, row, u))
        .filter((id) => present[id])
        .reduce((best, id) => (Math.abs(value[id]) > Math.abs(value[best]) ? id : best));
      const at = stage.camera.position.clone().set(...layout.position(selected, row.index, unit[n])).project(stage.camera);
      return { n, x: (at.x + 1) * innerWidth / 2, y: (1 - at.y) * innerHeight / 2 };
    },

    // Renders a frame and reads it back in the same task, before the buffer is cleared.
    pixels() {
      stage.step(performance.now());
      const gl = stage.renderer.getContext();
      const { drawingBufferWidth: w, drawingBufferHeight: h } = gl;
      const rgba = new Uint8Array(w * h * 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
      let inked = 0;
      for (let p = 0; p < rgba.length; p += 4) if (paper.some((level, c) => rgba[p + c] !== level)) inked += 1;
      return { inked, total: w * h, corner: [...rgba.slice(0, 3)] };
    },

    frameTimes: (ms) => new Promise((resolve) => {
      const times = [];
      const start = performance.now();
      let last = start;
      const tick = (now) => {
        times.push(now - last);
        last = now;
        if (now - start < ms) requestAnimationFrame(tick);
        else resolve(times);
      };
      requestAnimationFrame(tick);
    }),
  });
}

async function screenshot(page, name) {
  const { data } = await page.send("Page.captureScreenshot", { format: "png" });
  fs.writeFileSync(path.join(ShotDir, name), Buffer.from(data, "base64"));
}

async function settle(page) {
  for (let tries = 0; tries < 100 && await page.evaluate("tn.moving()"); tries++) await sleep(100);
  await sleep(300);
}

const mouse = (page, type, x, y, more = {}) => page.send("Input.dispatchMouseEvent", { type, x, y, ...more });
const parkMouse = (page) => mouse(page, "mouseMoved", 1400, 880);

async function click(page, x, y) {
  for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) await mouse(page, type, x, y, { button: "left", clickCount: 1 });
  await sleep(100);
}

async function key(page, name, code) {
  for (const type of ["keyDown", "keyUp"]) await page.send("Input.dispatchKeyEvent", { type, key: name, code });
  await sleep(50);
}

async function openView(page, digit) {
  await key(page, digit, `Digit${digit}`);
  await settle(page);
}

async function resize(page, width, height) {
  await page.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
  await page.evaluate("window.dispatchEvent(new Event('resize'))");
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
  await mouse(page, "mouseMoved", x(at.value), at.y);
  await mouse(page, "mousePressed", x(at.value), at.y, { button: "left", buttons: 1, clickCount: 1 });
  for (let k = 1; k <= 4; k++) {
    await mouse(page, "mouseMoved", x(at.value + (step - at.value) * k / 4), at.y, { button: "left", buttons: 1 });
    await sleep(30);
  }
  await mouse(page, "mouseReleased", x(step), at.y, { button: "left", clickCount: 1 });
  await sleep(80);
}

// Drags to each step and checks the page follows: the front sheet is selected, words 1 to k are in the strip, and
// word k waits for the sweep, then matches the word written above the front sheet. Saves a shot per step.
async function walkSteps(page, check, name, steps, view) {
  const strip = `(() => {
    const s = tn.state;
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
    check(`${name}: the slider at step ${step} shows ${step - 1} generated sheets and selects the front one`, ok, early);
    check(`${name}: at step ${step} word ${step} waits for the sweep`, !early.visible, early);
    await settle(page);
    const late = await page.evaluate(strip);
    check(`${name}: at step ${step} the underlined word is the word above the front sheet`, late.visible && late.newest === late.above, late);
    await screenshot(page, `gen-${name === "<bos>" ? "bos" : name}-${view}-${step}.png`);
  }
}

// Neurons on the first n sheets: 552 fixed per sheet, plus one attention neuron per head, layer and visible token.
const neuronsOf = (n) => `${(n * 552 + 2 * 2 * n * (n + 1) / 2).toLocaleString("en-US")} neurons`;

async function logFrames(page, label) {
  const times = (await page.evaluate("tn.frameTimes(3000)")).sort((a, b) => a - b);
  const mean = times.reduce((sum, t) => sum + t, 0) / times.length;
  const p95 = times[Math.floor(0.95 * (times.length - 1))];
  console.log(`${label}: ${(1000 / mean).toFixed(1)} fps, mean frame ${mean.toFixed(2)} ms, p95 ${p95.toFixed(2)} ms`);
}

async function checkFirstSweep(page, check) {
  check("page loads with the first preset at step 1", await page.evaluate("tn.state.shown === 14"));
  console.log(`renderer: ${await page.evaluate(`(() => {
    const gl = tn.stage.renderer.getContext();
    return gl.getParameter(gl.getExtension("WEBGL_debug_renderer_info").UNMASKED_RENDERER_WEBGL);
  })()`)}`);
  await sleep(1200);
  await screenshot(page, "sweep.png");
  check("the sweep is still under way in its shot", await page.evaluate("tn.shared.uFront.value < 1e5"));
  await settle(page);
  const { inked, total, corner } = await page.evaluate("tn.pixels()");
  check("the canvas is not blank", inked > total * 0.02, `${inked} of ${total} pixels inked`);
  check("the background is exactly the paper color", corner.join() === Paper.join(), corner.join());
  await screenshot(page, "stack.png");
}

// Clicks the largest neuron of a row and saves a shot of its trace.
async function traceStrongest(page, row, layer, shot) {
  const target = await page.evaluate(`tn.strongest("${row}", ${layer})`);
  await click(page, target.x, target.y);
  await parkMouse(page);
  await sleep(200);
  await screenshot(page, shot);
  return { ...target, traced: await page.evaluate("tn.traced()") };
}

async function checkTraces(page, check) {
  await openView(page, "1");
  check("key 1 opens the Diagram view", await page.evaluate("tn.state.view === 'diagram'"));
  await screenshot(page, "diagram.png");

  const sources = `document.querySelectorAll("#info table")[1].rows.length`;
  const hidden = await traceStrongest(page, "hidden", 1, "trace.png");
  check("clicking an MLP hidden neuron traces it", hidden.traced === hidden.n, hidden);
  check("the info panel lists its incoming lines", await page.evaluate(`!document.getElementById("info").hidden && ${sources} === 8`));
  await key(page, "Escape", "Escape");

  const q = await traceStrongest(page, "q", 0, "trace-q.png");
  check("clicking a q neuron traces it", q.traced === q.n, q);
  await key(page, "Escape", "Escape");

  const weight = await traceStrongest(page, "weights", 0, "trace-attention.png");
  const panel = await page.evaluate(`document.getElementById("info").textContent`);
  check("an attention neuron's panel shows its score and its 8 terms",
    weight.traced === weight.n && panel.includes("softmax of") && await page.evaluate(`${sources} === 8`), panel);
  await key(page, "Escape", "Escape");
  check("Escape clears the trace", await page.evaluate(`tn.traced() === -1 && document.getElementById("info").hidden`));

  await mouse(page, "mouseMoved", hidden.x, hidden.y);
  await sleep(150);
  check("hovering a neuron shows its name and value",
    await page.evaluate(`!document.getElementById("tip").hidden && document.getElementById("tip").textContent.includes("MLP hidden")`));
  await parkMouse(page);
}

async function checkSelection(page, check) {
  await key(page, "ArrowLeft", "ArrowLeft");
  check("Left selects the previous token", await page.evaluate("tn.state.selected === 12"));
  await key(page, "ArrowRight", "ArrowRight");
  check("Right selects the next token", await page.evaluate("tn.state.selected === 13"));

  await openView(page, "3");
  check("key 3 opens the Tokens view", await page.evaluate("tn.state.view === 'tokens'"));
  await screenshot(page, "tokens.png");
  const fox = await page.evaluate(`(() => {
    const el = [...document.querySelectorAll(".label.word")].find((label) => label.textContent === "fox");
    const box = el.getBoundingClientRect();
    return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
  })()`);
  await click(page, fox.x, fox.y);
  check("clicking a word under a sheet selects it", await page.evaluate("tn.state.selected === 8"));
}

async function checkStory(page, check) {
  const counts = () => page.evaluate(`document.getElementById("counts").textContent`);
  await openView(page, "2");
  const steps = await page.evaluate(`document.getElementById("step").max`);
  check("the story prompt takes 11 steps", steps === "11", steps);
  const prompt_counts = await counts();
  await walkSteps(page, check, "story", [2, 5], "stack");
  const mid_counts = await counts();
  check("the header counts follow the step", mid_counts !== prompt_counts && mid_counts.includes(neuronsOf(18)), mid_counts);
  await openView(page, "1");
  await screenshot(page, "gen-story-diagram-mid.png");
  await openView(page, "3");
  await screenshot(page, "gen-story-tokens-mid.png");
  await walkSteps(page, check, "story", [11], "tokens");
  await openView(page, "2");
  await screenshot(page, "gen-story-stack-last.png");
  check("the last step shows all 24 sheets", (await counts()).includes(neuronsOf(24)));

  await key(page, " ", "Space");
  check("Space replays the sweep of the current step only", await page.evaluate("tn.shared.uSweepFrom.value === 23 && tn.moving()"));
  await settle(page);
  await dragSlider(page, 3);
  check("moving back hides sheets without a sweep", await page.evaluate("tn.state.shown === 16 && tn.shared.uFront.value === 1e6"));
  await dragSlider(page, 11);
  await settle(page);

  for (const [width, height] of [[1440, 900], [1366, 768]]) {
    await resize(page, width, height);
    await sleep(300);
    const fit = await page.evaluate(`(() => {
      const strip = document.getElementById("steps").getBoundingClientRect();
      return { left: strip.left, right: strip.right, legend: document.getElementById("legend").getBoundingClientRect().right };
    })()`);
    check(`at ${width} px the 24-token strip fits beside the legend`, fit.left > fit.legend + 8 && fit.right < width - 8, fit);
    await screenshot(page, `gen-story-last-${width}.png`);
  }
  await resize(page, 1440, 900);
}

async function checkPrompts(page, check) {
  check("unknown words are listed and nothing is rebuilt", await page.evaluate(`(() => {
    const before = tn.state.graph;
    return !tn.type("the purple cat") && tn.state.graph === before && document.getElementById("status").textContent.includes("purple");
  })()`));
  check("prompts over 24 tokens are refused", await page.evaluate(`!tn.type("the red cat sat . ".repeat(5))`));
  check("the <bos> preset starts at one sheet, step 1 of 24", await page.evaluate(`tn.type("<bos>") && tn.state.shown === 1
    && document.getElementById("step-count").textContent === "step 1 of 24"`));
  await settle(page);
  await walkSteps(page, check, "<bos>", [4, 11], "stack");
  await openView(page, "3");
  await screenshot(page, "gen-bos-tokens-mid.png");
  await walkSteps(page, check, "<bos>", [24], "tokens");
  await openView(page, "2");
  await screenshot(page, "gen-bos-stack-last.png");
  await logFrames(page, "24 tokens, Stack view");

  check("a 21-token prompt builds", await page.evaluate(`tn.type("${LongPrompt}") && tn.state.shown === 21`));
  await settle(page);
  await screenshot(page, "stack-21.png");
  await logFrames(page, "21 tokens, Stack view");
  await openView(page, "3");
  await screenshot(page, "tokens-21.png");
}

async function main() {
  const executable = findBrowser();
  if (!executable) {
    console.log("smoke test skipped: no Chrome or Edge found");
    return;
  }
  fs.mkdirSync(ShotDir, { recursive: true });
  const { browser, profile, socket } = await startBrowser(executable);
  const page = cdp(socket);
  let passed = 0;
  let failed = 0;
  const check = (name, ok, detail = "") => {
    if (ok) {
      passed += 1;
      return;
    }
    failed += 1;
    console.log("failed:", name, detail);
  };
  try {
    for (const domain of ["Page", "Runtime", "Log", "Network"]) await page.send(`${domain}.enable`);
    await page.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
    await page.send("Page.navigate", { url: Page });
    await sleep(1500);
    await page.evaluate(`(${installHelpers})(${JSON.stringify(Paper)})`);

    await checkFirstSweep(page, check);
    await checkTraces(page, check);
    await checkSelection(page, check);
    await checkStory(page, check);
    await checkPrompts(page, check);

    check("no console errors or uncaught exceptions", page.errors.length === 0, page.errors.slice(0, 3));
    const external = page.requests.filter((url) => !url.startsWith("file:") && !url.startsWith("data:") && url !== "about:blank");
    check("no network requests", external.length === 0, external.slice(0, 3));
  } finally {
    socket.close();
    browser.kill();
    await sleep(500);
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
  console.log(`${passed} of ${passed + failed} smoke checks passed; screenshots in ${path.relative(Root, ShotDir)}`);
  process.exitCode = failed ? 1 : 0;
}

await main();
