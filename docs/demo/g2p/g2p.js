// Rangsiman TTS phoneme frontend in JavaScript (no Python in the browser).
// Thai text -> phrases -> normalize_thai -> FastThaiG2P (normalize, newmm tokenize, IPA dictionary,
// English rules, tltk fallback) -> phoneme units -> carrier characters, matching rangsiman_g2p.py.
import { rx, escapeRe, pyStrip, pySplit } from "./pyre.js";
import { Trie, setTcc, wordTokenize } from "./newmm.js";
import { initNormalize, normalize, normalizeThai } from "./normalize.js";
import { initEnG2P, enG2P } from "./en_g2p.js";
import { initTh2ipa, fallbackThai } from "./th2ipa.js";

const CONSONANTS = ["p", "pʰ", "b", "t", "tʰ", "d", "k", "kʰ", "ʔ", "t͡ɕ", "t͡ɕʰ", "m", "n", "ŋ", "f", "s", "h", "r", "l", "w", "j"];
const FINALS = ["p̚", "t̚", "k̚"];
const VOWELS = ["a", "aː", "i", "iː", "u", "uː", "e", "eː", "o", "oː", "ɛ", "ɛː", "ɔ", "ɔː", "ɯ", "ɯː", "ɤ", "ɤː", "ia̯", "ɯa̯", "ua̯"];
const TONES = ["˧", "˨˩", "˥˩", "˦˥", "˩˩˦"];
const KNOWN = new Set([...CONSONANTS, ...FINALS, ...VOWELS, ...TONES]);
const FOLD = { "ɹ": "r", "ɾ": "r", "ʃ": "t͡ɕʰ", "ʒ": "t͡ɕ", "d͡ʒ": "t͡ɕ", "t͡ʃ": "t͡ɕʰ", "θ": "tʰ", "ð": "d", "v": "w",
  "z": "s", "g": "k", "ɡ": "k", "æ": "ɛ", "ə": "ɤ", "ʌ": "a", "ɪ": "i", "ʊ": "u", "ɒ": "ɔ", "ɑ": "aː",
  "ɜ": "ɤː", "x": "kʰ", "c": "t͡ɕ", "y": "j", "ɐ": "a", "ɝ": "ɤː", "ɚ": "ɤ" };
const cpLen = (s) => { let n = 0; for (const _ of s) n++; return n; };
// Python sorts by code-point length, stable over the set's iteration order; ties never overlap in a way that matters
const TOKEN_RE = new RegExp([...new Set([...KNOWN, ...Object.keys(FOLD)])].sort((a, b) => cpLen(b) - cpLen(a))
  .map(escapeRe).join("|") + "|ː|.", "gsu");
const WORD_SPLIT = rx(String.raw`[\s/]+`);
const BREAK = rx(String.raw`[\n.!?。…]+|[,;:]\s+|\s{2,}|ฯลฯ`);
const EN_TOKEN = /^[A-Za-z']+$/;

let IPA = null, DICT = null, CODES = null, TCC = null;
// what fix.js builds on
export const parts = () => ({ ipa: IPA, tcc: TCC, tokenize: (t) => wordTokenize(t, DICT), english: enG2P, fallback: fallbackThai });

// fetchText(name) -> Promise<string> for the files in data/ ("carriers" is data/rangsiman_phonemes.json)
export async function initG2P(fetchText) {
  const [words, pyDiff, ipa, tables, tltk, tri, phs, carriers] = await Promise.all([
    fetchText("fastthai_words.txt"), fetchText("pythainlp_diff.json"), fetchText("ipa.json"), fetchText("tables.json"),
    fetchText("tltk.json"), fetchText("tltk_tri.tsv"), fetchText("tltk_phs.tsv"), fetchText("carriers"),
  ]);
  const T = JSON.parse(tables);
  setTcc(TCC = T.TCC);
  const fastWords = words.split("\n").filter((w) => w);
  DICT = new Trie(fastWords);
  // PyThaiNLP's default dictionary (used only to expand ๆ) = FastThaiG2P's list with a few changes
  const diff = JSON.parse(pyDiff);
  const removed = new Set(diff.remove);
  const pyWords = fastWords.filter((w) => !removed.has(w)).concat(diff.add);
  initNormalize(T, new Trie(pyWords));
  initEnG2P(T.EN_IPA_DICT);
  initTh2ipa(JSON.parse(tltk), tri, phs);
  IPA = JSON.parse(ipa);
  CODES = JSON.parse(carriers).units;
}

// FastThaiG2P G2P().convert(text)
export function convert(text) {
  const tokens = wordTokenize(normalize(text), DICT);
  const out = [];
  for (const token of tokens) {
    if (pyStrip(token) === "") continue;
    const ipa = Object.prototype.hasOwnProperty.call(IPA, token) ? IPA[token] : "";
    if (ipa) out.push(ipa);
    else if (EN_TOKEN.test(token)) out.push(enG2P(token));
    else out.push(fallbackThai(token));
  }
  return out.join(" ");
}

export function ipaUnits(ipa) {
  const words = [];
  for (let w of ipa.split(WORD_SPLIT)) {
    w = w.split(".").join("");
    if (!w) continue;
    const out = [];
    for (const m of w.matchAll(TOKEN_RE)) {
      let t = m[0];
      if (t === "ː" && out.length && KNOWN.has(out[out.length - 1] + "ː")) { out[out.length - 1] += "ː"; continue; }
      t = FOLD[t] ?? t;
      if (KNOWN.has(t)) out.push(t);
    }
    if (out.length) words.push(out);
  }
  return words;
}

export function thaiToPhonemes(text) {
  return ipaUnits(convert(normalizeThai(text))).map((w) => w.map((u) => CODES[u]).join("")).join(" ");
}

export function thaiPhrases(text, maxChars = 120) {
  const out = [];
  for (let part of text.split(BREAK)) {
    part = pyStrip(part);
    if (!part) continue;
    let cur = "";
    for (const w of pySplit(part)) {
      if (cur && cpLen(cur) + 1 + cpLen(w) > maxChars) { out.push(cur); cur = w; }
      else cur = cur ? `${cur} ${w}` : w;
    }
    if (cur) out.push(cur);
  }
  return out;
}

// text -> one carrier string per phrase (what web_g2p.phonemes returned)
export function phonemes(text) {
  const out = [];
  for (const p of thaiPhrases(text)) {
    const ph = thaiToPhonemes(p);
    if (pyStrip(ph)) out.push(ph);
  }
  return out;
}

