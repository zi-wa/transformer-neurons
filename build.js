// Bundles src/main.js with three and inlines it, after the model scripts in model/, into index.html.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const Root = path.dirname(fileURLToPath(import.meta.url));
const ModelScripts = ["weights.js", "tokenizer.js", "model.js"].map((file) => path.join(Root, "model", file));
const Marker = "<!-- SCRIPTS -->";
export const Page = path.join(Root, "index.html");

// three names the XHTML namespace in a string; "http:\/\/" is the same JS string and keeps URLs out of the page.
const inline = (name, source) => {
  if (source.includes("</script")) throw new Error(`${name} contains </script`);
  return `<script>\n${source.replace(/(https?:)\/\//g, "$1\\/\\/")}</script>`;
};

export async function build() {
  const template = fs.readFileSync(path.join(Root, "template.html"), "utf8");
  if (!template.includes(Marker)) throw new Error(`template.html has no ${Marker}`);
  const bundle = await esbuild.build({
    entryPoints: [path.join(Root, "src/main.js")],
    bundle: true,
    format: "iife",
    minify: true,
    legalComments: "none",
    target: "es2022",
    write: false,
  });
  const scripts = [
    ...ModelScripts.map((file) => inline(path.basename(file), fs.readFileSync(file, "utf8"))),
    inline("bundle", bundle.outputFiles[0].text),
  ];
  fs.writeFileSync(Page, template.replace(Marker, () => scripts.join("\n")), "utf8");
  return Page;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(`wrote ${path.relative(Root, await build())}`);
