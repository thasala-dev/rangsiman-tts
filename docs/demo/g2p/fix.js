// Port of th_fix.py: corrections in front of FastThaiG2P (numbers, times, phone numbers, abbreviations, word splits,
// corrected words). tools/check_web_v3.py compares the two; keep them in step.
import { rx, escapeRe, pyStrip } from "./pyre.js";
import { normalize } from "./normalize.js";

let X = null, G = null, TCC = null, UNIT = null, ABBR = null, NUM = null;
const SKIP = new Set(["วจะ"]);
const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

// fix: th_fix.json; g: g2p.js parts()
export function initFix(fix, g) {
  X = fix; G = g;
  TCC = rx("(?:" + g.tcc.join("|") + ")", "y");
  const alt = (o) => Object.keys(o).filter((k) => k !== "ฯ").sort((a, b) => b.length - a.length).map(escapeRe).join("|");
  UNIT = rx(String.raw`(?<=[0-9])\s*(` + alt(X.UNITS) + ")", "g");
  ABBR = new RegExp("(?<![ก-๛])(" + alt(X.ABBR) + ")|ฯ", "g");
  NUM = new RegExp(" ?([0-9][0-9,]*(?:\\.[0-9]+)?)(?: (?=" + X.AFTER + "))?", "g");
}

const time = (m, h, mi) => (+h <= 24 && +mi < 60 ? ` ${+h} นาฬิกา ` + (+mi ? `${+mi} นาที ` : "") : m);
const R = {
  mai: rx(String.raw`\s+ๆ`, "g"),
  other: /(คน|ตัว|สิ่ง|ของ|เรื่อง|อย่าง|ที่|วัน|แห่ง)(อื่น|ดี|ใหม่|เก่า|เล็ก|ใหญ่|แรก|ต่าง|สวย|ง่าย|เดิม)ๆ/g,
  time1: rx(String.raw`(?<![0-9.])([0-9]{1,2})[:.]([0-9]{2})\s*น\.`, "g"),
  hour: rx(String.raw`(?<![0-9.,:])([0-9]{1,2})\s*น\.`, "g"),
  time2: /(?<![0-9:])([0-9]{1,2}):([0-9]{2})(?![0-9:])/g,
  phone: /(?<![0-9])0[0-9]{1,2}[- ]?[0-9]{3}[- ]?[0-9]{3,4}(?![0-9])/g,
  range: rx(String.raw`(?<=[0-9])\s*[-–]\s*(?=[0-9])`, "g"),
  letters: /(?<![ก-๛])((?:[ก-ฮ]\.)+)/g,
  other_chars: rx(String.raw`[^ก-ฺเ-๎A-Za-z0-9\s,.!?']|(?<![A-Za-z])'|'(?![A-Za-z])`, "g"),
  spaces: rx(String.raw`\s+`, "g"),
};

export function readThai(s) {
  s = s.replace(/[๐-๙]/g, (c) => String(c.charCodeAt(0) - 0x0e50));
  s = s.replace(R.mai, "ๆ").replace(R.other, "$1$2 $2 ");
  s = s.replace(R.time1, time).replace(R.hour, "$1 นาฬิกา ").replace(R.time2, time);
  s = s.replace(R.phone, (m) => " " + [...m].filter((c) => has(X.DIGIT, c)).map((c) => X.DIGIT[c]).join(" ") + " ");
  s = s.replace(R.range, "ถึง").replace(UNIT, (m, u) => X.UNITS[u]).replace(ABBR, (m) => X.ABBR[m]);
  s = s.replace(NUM, "$1");
  s = s.replace(R.letters, (m) => [...m].filter((c) => c !== ".").map((c) => (X.LETTER[c] ?? c) + " ").join(""));
  s = s.split("%").join("เปอร์เซ็นต์").split("฿").join("บาท");
  return pyStrip(normalize(s).replace(R.other_chars, " ").replace(R.spaces, " "));
}

const known = (w) => has(X.PRON, w) || (has(G.ipa, w) && !SKIP.has(w));
const CONS = /[ก-ฮ]/;

function tccCuts(s) {
  const cuts = new Set();
  let p = 0;
  while (p < s.length) {
    TCC.lastIndex = p;
    const m = TCC.exec(s);
    p += m ? m[0].length : 1;
    cuts.add(p);
  }
  return cuts;
}

// fewest unknown characters, then fewest words
function resplit(s) {
  const n = s.length, cuts = tccCuts(s), best = [[0, 0, []]];
  for (let i = 0; i < n; i++) {
    if (!best[i]) continue;
    const [u, k, seg] = best[i];
    for (let j = i + 1; j <= Math.min(n, i + 30); j++) {
      if (!cuts.has(j)) continue;
      const w = s.slice(i, j), ok = w.length > 1 && known(w);
      if (!ok && j - i > 6) continue;
      const c = [u + (ok ? 0 : 3 + w.length), k + 1, [...seg, w]], b = best[j];
      if (!b || c[0] < b[0] || (c[0] === b[0] && c[1] < b[1])) best[j] = c;
    }
  }
  return best[n] ? best[n][2] : [s];
}

// a lone consonant is the end of the open syllable before it, else the start of the next piece
function join(words) {
  const W = [...words];
  let k = 0;
  while (k < W.length) {
    const w = W[k];
    if (W.length > 1 && /^[ก-ฮ]([ก-ฮ]?์)?$/.test(w) && w !== "ณ") {
      const p = k ? W[k - 1] : "", n = k + 1 < W.length ? W[k + 1] : "";
      const opened = (/[าิีึืุูแเโ็่-๋]$/.test(p) || /^[เแโ][ก-ฮ]{1,2}[็่-๋]?$/.test(p)) && !/[ไใ]/.test(p) &&
        !(w === "อ" && !/เ[ก-ฮ]{1,2}[่-๋]?$|ื[่-๋]?$/.test(p));
      if (opened && !(known(p) && p.length > 2 && n && !known(n))) { W.splice(k - 1, 2, p + w); continue; }
      if (p && "ฎฏ".includes(w)) { W.splice(k - 1, 2, p + w); continue; }
      if (n) { W.splice(k, 2, w + n); continue; }
      if (p) { W.splice(k - 1, 2, p + w); k--; continue; }
    }
    k++;
  }
  return W;
}

function segment(part) {
  const T = G.tokenize(part).filter((t) => pyStrip(t));
  const bad = new Set(T.map((t, j) => (CONS.test(t) && !known(t) ? j : -1)).filter((j) => j >= 0));
  if (!bad.size) return T;
  const out = [];
  let j = 0;
  while (j < T.length) {
    if (!bad.has(j)) { out.push(T[j++]); continue; }
    let e = j + 1;
    while (e < T.length && (bad.has(e) || (T[e].length <= 2 && bad.has(e + 1)))) e++;
    const last = out[out.length - 1];
    const pre = out.length && last.length <= 4 && CONS.test(last) ? out.pop() : "";
    const post = e < T.length && T[e].length <= 4 && CONS.test(T[e]) ? T[e] : "";
    const mid = T.slice(j, e), old = [pre, ...mid, post].filter((t) => t);
    const fresh = mid.some((t) => t.length <= 3) ? resplit(old.join("")) : old;
    const lost = (W) => W.reduce((a, w) => a + (known(w) ? 0 : w.length), 0);
    out.push(...join(lost(fresh) < lost(old) ? fresh : old));
    j = e + (post ? 1 : 0);
  }
  return out;
}

function pron(w) {
  if (has(X.PRON, w)) return X.PRON[w];
  if (has(G.ipa, w) && G.ipa[w] && !SKIP.has(w)) return G.ipa[w];
  return /^[A-Za-z']+$/.test(w) ? G.english(w) : G.fallback(w);
}

// text without spaces and punctuation, already through readThai() -> IPA of each word
export const wordsIpa = (part) => segment(part).map(pron);
