// Compare the JavaScript G2P (docs/demo/g2p) with a Python reference written by tools/check_web_g2p.py.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
const DATA = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "docs", "demo", "g2p", "data");
const G = await import("../docs/demo/g2p/g2p.js");
await G.initG2P(async (n) => fs.readFileSync(path.join(DATA, n === "carriers" ? "rangsiman_phonemes.json" : n), "utf8"));
const sents = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const ref = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
let bad = 0;
const t0 = Date.now();
sents.forEach((s, i) => {
  const a = JSON.stringify(G.phonemes(s)), b = JSON.stringify(ref[i]);
  if (a !== b && bad++ < 5) console.log("DIFF", s, "\n  js", a, "\n  py", b);
});
console.log(`${sents.length} sentences, ${bad} differ, ${Date.now() - t0} ms`);
process.exit(bad ? 1 : 0);
