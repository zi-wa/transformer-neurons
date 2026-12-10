import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { build } from "../build.js";

test("the built page is one offline file", async () => {
  const page = fs.readFileSync(await build(), "utf8");
  assert.ok(!/https?:\/\//.test(page), "page contains a URL");
  assert.ok(!/<script\s+src/i.test(page), "page loads an external script");
  assert.ok(!/<link/i.test(page), "page has a <link> element");
  assert.ok(!page.includes("<!-- SCRIPTS -->"), "script placeholder left in the page");
  for (const name of ["const Weights", "const Tokenizer", "const Model"]) assert.ok(page.includes(name), `${name} missing`);
});
