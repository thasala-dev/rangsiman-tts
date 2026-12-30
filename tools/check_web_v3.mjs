// See check_web_v3.py. Runs the text side of worker3.js in Node, without onnxruntime.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const DEMO = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "docs", "demo");
globalThis.self = globalThis;
const url = (f) => pathToFileURL(path.join(DEMO, "g2p", f)).href;
const src = fs.readFileSync(path.join(DEMO, "worker3.js"), "utf8")
  .replace(/import \* as ort from .*/, "const ort = { env: { wasm: {} } };")
  .replace(/"\.\/g2p\/([\w.]+)(\?v=\d+)?"/g, (m, f, v) => `"${url(f)}${v || ""}"`);
const tmp = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "w3-")), "w.mjs");
fs.writeFileSync(tmp, src);
const v = src.match(/g2p\.js(\?v=\d+)/)[1], fv = src.match(/fix\.js(\?v=\d+)/)[1];
const W = await import(pathToFileURL(tmp).href), G = await import(url("g2p.js") + v), F = await import(url("fix.js") + fv);
const data = (n) => fs.readFileSync(path.join(DEMO, "g2p", "data", n === "carriers" ? "rangsiman_phonemes.json" : n), "utf8");
await G.initG2P(async (n) => data(n));
F.initFix(JSON.parse(data("th_fix.json")), G.parts());
const [texts, ref, V] = process.argv.slice(2, 5).map((f) => JSON.parse(fs.readFileSync(f, "utf8")));
const inv = Object.fromEntries(Object.entries(V).map(([k, x]) => [x, k]));
const show = (r) => r.map((p) => p.map((i) => inv[i]).join("")).join(" / ");
let bad = 0;
const t0 = Date.now();
texts.forEach((s, i) => {
  const a = W.phraseIds(s, V).filter((p) => p.length);
  if (JSON.stringify(a) !== JSON.stringify(ref[i]) && bad++ < 12) console.log("DIFF", s, "\n  js", show(a), "\n  py", show(ref[i]));
});
console.log(`${texts.length} texts, ${bad} differ, ${Date.now() - t0} ms`);
process.exit(bad ? 1 : 0);
