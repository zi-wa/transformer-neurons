// Bundles src/main.js with three and inlines it, after the model scripts in model/, into index.html.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const Root = path.dirname(fileURLToPath(import.meta.url));
const ModelScripts = ["weights.js", "tokenizer.js", "model.js"].map((file) => path.join(Root, "model", file));
const Page = path.join(Root, "index.html");

export async function build() {
  const template = fs.readFileSync(path.join(Root, "template.html"), "utf8");
  const bundle = await esbuild.build({
    entryPoints: [path.join(Root, "src/main.js")],
    bundle: true,
    format: "iife",
    minify: true,
    target: "es2022",
    write: false,
  });
  const sources = [...ModelScripts.map((file) => fs.readFileSync(file, "utf8")), bundle.outputFiles[0].text];
  const scripts = sources.map((source) => `<script>\n${source}</script>`).join("\n");
  fs.writeFileSync(Page, template.replace("<!-- SCRIPTS -->", () => scripts), "utf8");
  return Page;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(`wrote ${path.relative(Root, await build())}`);
