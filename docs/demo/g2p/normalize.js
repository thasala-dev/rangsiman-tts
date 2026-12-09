// Text normalisation for the Rangsiman TTS JavaScript G2P. Ports of:
//  - normalize_thai() from thai_frontend.py (Rangsiman TTS, CC0), with PyThaiNLP's num_to_thaiword
//  - normalize() from PyThaiTTS FastThaiG2P normalizer.py (Apache-2.0), with PyThaiNLP's expand_maiyamok
import { rx, escapeRe, pyStrip, pyLstrip, pyRstrip, isSpace } from "./pyre.js";
import { wordTokenize } from "./newmm.js";

let T = null;          // tables.json
let MAIYAMOK_DICT = null;
const re = {};

export function initNormalize(tables, pythainlpTrie) {
  T = tables;
  MAIYAMOK_DICT = pythainlpTrie;
  const alt = (keys) => keys.slice().sort((a, b) => b.length - a.length).map(escapeRe).join("|");
  re.symbol = new RegExp(alt(Object.keys(T.SYMBOLS)), "g");
  re.enAbbrev = rx(String.raw`\b(` + alt(Object.keys(T.ENGLISH_ABBREVS)) + ")", "gi");
  re.unit = rx(String.raw`(?<=\d)\s*(` + alt(Object.keys(T.UNITS)) + ")", "g");
  re.abbrev = new RegExp(alt(Object.keys(T.ABBREVIATIONS)), "g");
  re.spellOut = new Set(T.SPELL_OUT_ACRONYMS);
  re.shortEn = new Set(T.SHORT_ENGLISH_WORDS);
}

// ------------------------------------------------------------------ PyThaiNLP num_to_thaiword (on digit strings)
const VALUES = ["", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"];
const PLACES = ["", "สิบ", "ร้อย", "พัน", "หมื่น", "แสน", "ล้าน"];
const EXCEPTIONS = [["หนึ่งสิบ", "สิบ"], ["สองสิบ", "ยี่สิบ"], ["สิบหนึ่ง", "สิบเอ็ด"]];
const stripZeros = (s) => s.replace(/^0+/, "");

function numBlock(numStr) { // numStr: digits without leading zeros, value > 0
  let out = "";
  [...numStr].reverse().forEach((v, place) => { if (v !== "0") out = VALUES[+v] + PLACES[place] + out; });
  for (const [s, r] of EXCEPTIONS) out = out.split(s).join(r);
  if (numStr !== "1" && out.endsWith("หนึ่ง")) out = out.slice(0, -5) + "เอ็ด";
  return out;
}

export function numToThaiword(digits) { // non-negative integer as a string of ASCII digits
  let s = stripZeros(digits);
  if (!s) return "ศูนย์";
  const groups = [];
  while (s) { groups.push(s.slice(-6)); s = s.slice(0, -6); }
  let out = "";
  for (let i = groups.length - 1; i >= 0; i--) {
    const g = stripZeros(groups[i]);
    if (g) out += numBlock(g);
    if (i > 0) out += "ล้าน";
  }
  if (stripZeros(digits) !== "1" && out.endsWith("หนึ่ง")) out = out.slice(0, -5) + "เอ็ด";
  return out;
}

// ------------------------------------------------------------------ Rangsiman normalize_thai
const ABBREV_TH = [["ฯลฯ", "และอื่นๆ"], ["ฯ", ""], ["พ.ศ.", "พุทธศักราช"], ["ค.ศ.", "คริสต์ศักราช"], ["กทม.", "กรุงเทพมหานคร"],
  ["ดร.", "ดอกเตอร์"], ["นาย", "นาย"], ["%", " เปอร์เซ็นต์"], ["฿", " บาท"]];
const NUM_TH = rx(String.raw` ?\d[\d,]*(\.\d+)? ?`, "g");
const SPACES = rx(String.raw`\s+`, "g");

export function normalizeThai(text) {
  text = text.replace(/[๐-๙]/g, (c) => String(c.charCodeAt(0) - 0x0e50));
  for (const [k, v] of ABBREV_TH) text = text.split(k).join(v);
  text = text.replace(NUM_TH, (m) => {
    const s = pyStrip(m.split(",").join(""));
    if (s.includes(".")) {
      const i = s.indexOf(".");
      const whole = s.slice(0, i), frac = s.slice(i + 1);
      const digits = [...frac].map((d) => numToThaiword(digitValue(d))).join(" ");
      return `${numToThaiword(digitStr(whole))}จุด${digits}`;
    }
    return numToThaiword(digitStr(s));
  });
  return pyStrip(text.replace(SPACES, " "));
}

// value of one Unicode decimal digit, and an ASCII digit string for a run of them
function digitValue(c) {
  if (c >= "0" && c <= "9") return c;
  const cp = c.codePointAt(0);
  let z = cp;
  const isD = (x) => rx("^\\d$").test(String.fromCodePoint(x));
  while (z > cp - 10 && isD(z - 1)) z--;
  return String(cp - z);
}
const digitStr = (s) => [...s].map(digitValue).join("");

// ------------------------------------------------------------------ FastThaiG2P normalize
const THAI_DIGIT = (d) => T.THAI_DIGITS[digitValue(d)];
const P = {
  time: rx(String.raw`\b(\d{1,2}):(\d{2})(?:\s*(?:นาฬิกา|น\.))?`, "g"),
  email: rx(String.raw`[A-Za-z0-9._-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`, "g"),
  phone: rx(String.raw`\d{2,4}[-\.]\d{3,4}[-\.]\d{3,4}`, "g"),
  alnum: rx(String.raw`[A-Za-z]+[\-]?\d+[\-\dA-Za-z]*|\d+[\-]?[A-Za-z]+[\-\dA-Za-z]*`, "g"),
  comma: rx(String.raw`-?\d{1,3}(?:,\d{3})+(?:\.\d+)?`, "g"),
  number: rx(String.raw`-?\d+(?:\.\d+)?`, "g"),
  latin: /[A-Za-z]+/g,
  contraction: rx(String.raw`\b(can't|won't|shan't|let's|it's|that's|what's|where's|there's|here's|who's|how's)\b` +
    String.raw`|(?<=[A-Za-z])(n't|'re|'ve|'ll|'m)\b`, "gi"),
  possessive: rx(String.raw`(?<=[A-Za-z])'s\b`, "gi"),
};
const EN_CONTRACTIONS = { "can't": "cannot", "won't": "will not", "shan't": "shall not", "n't": " not", "'re": " are",
  "'ve": " have", "'ll": " will", "'m": " am", "let's": "let us", "it's": "it is", "that's": "that is",
  "what's": "what is", "where's": "where is", "there's": "there is", "here's": "here is", "who's": "who is",
  "how's": "how is" };
const EMAIL_SEP = { "@": " แอท ", ".": " ดอท ", "-": " ขีด ", "_": " ขีดล่าง " };
const EMAIL_WORDS = { gmail: "จีเมล", hotmail: "ฮอตเมล", yahoo: "ยาฮู", outlook: "เอาต์ลุก", com: "คอม", net: "เน็ต",
  org: "ออร์ก", mail: "เมล", email: "อีเมล" };
const isDigitChar = (c) => rx("^\\d$").test(c);

function groupToThai(n) { // 0 < n < 1e6, Number
  if (n === 0) return "";
  const parts = [];
  let rem = n;
  for (const place of [100000, 10000, 1000, 100, 10, 1]) {
    const digit = Math.floor(rem / place);
    rem = rem % place;
    if (digit === 0) continue;
    const d = T.THAI_DIGITS[String(digit)];
    if (place === 1) parts.push(n > 1 && digit === 1 ? "เอ็ด" : d);
    else if (place === 10) parts.push(digit === 1 ? "สิบ" : digit === 2 ? "ยี่สิบ" : d + "สิบ");
    else parts.push(d + { 100: "ร้อย", 1000: "พัน", 10000: "หมื่น", 100000: "แสน" }[place]);
  }
  return parts.join("");
}

function integerToThai(n) { // BigInt
  if (n === 0n) return "ศูนย์";
  if (n < 0n) return "ลบ" + integerToThai(-n);
  const parts = [];
  let millions = 0;
  while (n > 0n) {
    const group = Number(n % 1000000n);
    n = n / 1000000n;
    if (group > 0) parts.push(groupToThai(group) + "ล้าน".repeat(millions));
    millions += 1;
  }
  return parts.reverse().join("");
}

const pyInt = (s) => BigInt(digitStr(s.replace(/^-/, "")) || "x") * (s.startsWith("-") ? -1n : 1n);

function decimalToThai(text) {
  if (text.includes(".")) {
    const i = text.indexOf(".");
    const intPart = text.slice(0, i) || "0", dec = text.slice(i + 1);
    return integerToThai(pyInt(intPart)) + "จุด" + [...dec].map(THAI_DIGIT).join("");
  }
  return integerToThai(pyInt(text));
}
const digitsToThai = (s) => [...s].map(THAI_DIGIT).join("");

function emailToThai(m) {
  const out = [];
  let token = "";
  const flush = () => {
    if (token) {
      out.push(EMAIL_WORDS[token.toLowerCase()] ||
        [...token].map((c) => (isDigitChar(c) ? THAI_DIGIT(c) : T.LETTER_TO_THAI[c.toUpperCase()] ?? c)).join(""));
      token = "";
    }
  };
  for (const ch of m) {
    if (ch in EMAIL_SEP) { flush(); out.push(EMAIL_SEP[ch]); } else token += ch;
  }
  flush();
  return out.join("");
}

function timeToThai(m, h, mm) {
  let r = integerToThai(pyInt(h)) + "นาฬิกา";
  if (pyInt(mm) !== 0n) r += integerToThai(pyInt(mm)) + "นาที";
  return r;
}

const phoneToThai = (m) => m.split(/[-.]/).map(digitsToThai).join(" ");

function alnumToThai(tok) {
  return [...tok].map((c) => {
    if (isDigitChar(c)) return THAI_DIGIT(c);
    if (c.toUpperCase() in T.LETTER_TO_THAI) return T.LETTER_TO_THAI[c.toUpperCase()];
    if (c === "-") return " ";
    return c;
  }).join("");
}

function numberOrIdToThai(text) {
  const raw = text.replace(/^-+/, "");
  const negative = text.startsWith("-");
  const intPart = raw.includes(".") ? raw.slice(0, raw.indexOf(".")) : raw;
  if (intPart.length >= 7) {
    let result;
    if (raw.includes(".")) {
      const i = raw.indexOf(".");
      result = digitsToThai(raw.slice(0, i)) + "จุด" + digitsToThai(raw.slice(i + 1));
    } else result = digitsToThai(intPart);
    return negative ? "ลบ" + result : result;
  }
  return decimalToThai(text);
}

const isAsciiAlpha = (c) => /^[A-Za-z]$/.test(c);
const isUpper = (w) => /[A-Za-z]/.test(w) && w === w.toUpperCase();

function shouldSpell(word, full, start, end) {
  const lower = word.toLowerCase();
  if (word.length === 1) {
    if (["I", "a", "A"].includes(word)) {
      const before = pyRstrip(full.slice(0, start)), after = pyLstrip(full.slice(end));
      const enBefore = !!before && isAsciiAlpha(before[before.length - 1]);
      const enAfter = !!after && isAsciiAlpha(after[0]);
      if ((word === "I" || word === "a") && (enBefore || enAfter)) return false;
      if (word === "A" && enAfter) return false;
    }
    return true;
  }
  if (![...lower].some((c) => "aeiouy".includes(c))) return true;
  if (re.spellOut.has(lower) && (isUpper(word) || !re.shortEn.has(lower))) return true;
  if (isUpper(word) && word.length <= 3 && !re.shortEn.has(lower)) return true;
  return false;
}

// PyThaiNLP expand_maiyamok: tokenize with its default dictionary, then repeat the word before each ๆ
function expandMaiyamok(text) {
  if (!text.includes("ๆ")) return text;
  const toks = [];
  for (const t of wordTokenize(text, MAIYAMOK_DICT)) toks.push(...t.split(/(ๆ)/).filter((x) => x));
  const out = [];
  let count = 0;
  for (let i = toks.length - 1; i >= 0; i--) {
    const tok = toks[i];
    if (tok === "ๆ") count += 1;
    else if (count === 0) out.push(tok);
    else if (!isSpace(tok)) { for (let k = 0; k <= count; k++) out.push(tok); count = 0; }
  }
  return out.reverse().join("");
}

export function normalize(text) {
  text = expandMaiyamok(text);
  for (const [th, ar] of Object.entries(T.THAI_NUMERAL_MAP)) text = text.split(th).join(ar);
  text = text.replace(P.email, emailToThai);
  text = text.replace(P.contraction, (m) => EN_CONTRACTIONS[m.toLowerCase()] ?? m);
  text = text.replace(P.possessive, "s");
  text = text.replace(re.enAbbrev, (m) => T.ENGLISH_ABBREVS[m.toLowerCase()] ?? m);
  text = text.replace(re.unit, (m, u) => T.UNITS[u]);
  text = text.replace(re.symbol, (m) => T.SYMBOLS[m]);
  text = text.replace(P.time, timeToThai);
  text = text.replace(P.phone, phoneToThai);
  text = text.replace(P.alnum, alnumToThai);
  text = text.replace(P.comma, (m) => decimalToThai(m.split(",").join("")));
  text = text.replace(P.number, numberOrIdToThai);
  text = text.replace(re.abbrev, (m) => T.ABBREVIATIONS[m]);
  const full = text;
  text = text.replace(P.latin, (word, offset) =>
    shouldSpell(word, full, offset, offset + word.length) ? [...word].map((c) => T.LETTER_TO_THAI[c.toUpperCase()]).join("") : word);
  return text.split("-").join(" ");
}
