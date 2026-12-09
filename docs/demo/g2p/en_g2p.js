// English words inside Thai text -> Thai IPA. JavaScript port of PyThaiTTS 1.0.0 FastThaiG2P en_g2p.py
// (Apache-2.0, rule-based path; espeak is off by default there too). Kept line-for-line with the Python.
let DICT = null;
export function initEnG2P(dict) { DICT = dict; }

const VOWEL_LETTERS = "aeiouy";
const isV = (c) => c !== undefined && c !== "" && VOWEL_LETTERS.includes(c);
const has = (k) => Object.prototype.hasOwnProperty.call(DICT, k);
const endsAny = (w, a) => a.some((x) => w.endsWith(x));
const startsAny = (w, a) => a.some((x) => w.startsWith(x));
const last = (s) => s[s.length - 1];

const SUFFIX_RULES = [
  ["isation", "aɪ.ˈzeɪ.ʃən"], ["ization", "aɪ.ˈzeɪ.ʃən"], ["ication", "ɪ.ˈkeɪ.ʃən"], ["ational", "ˈeɪ.ʃən.əl"],
  ["fulness", "fəl.nəs"], ["lessness", "ləs.nəs"], ["ousness", "əs.nəs"], ["iveness", "ɪv.nəs"],
  ["ability", "ə.ˈbɪl.ɪ.ti"], ["ibility", "ɪ.ˈbɪl.ɪ.ti"], ["ology", "ˈɒl.ə.ʤi"], ["ography", "ˈɒɡ.ɹə.fi"],
  ["tion", "ʃən"], ["sion", "ʃən"], ["cian", "ʃən"], ["ture", "ʧɚ"], ["sure", "ʒɚ"], ["cious", "ʃəs"],
  ["tious", "ʃəs"], ["ious", "i.əs"], ["eous", "i.əs"], ["ment", "mənt"], ["ness", "nəs"], ["less", "ləs"],
  ["able", "ə.bəl"], ["ible", "ɪ.bəl"], ["ally", "ə.li"], ["ical", "ɪ.kəl"], ["ful", "fʊl"], ["ous", "əs"],
  ["ive", "ɪv"], ["ing", "ɪŋ"], ["est", "ɪst"], ["ist", "ɪst"], ["ism", "ɪ.zəm"], ["ize", "aɪz"], ["ise", "aɪz"],
  ["ify", "ɪ.faɪ"], ["ity", "ɪ.ti"],
];

function ruleBasedEnToIpa(word) {
  let w = word.toLowerCase().replace(/[^a-z]/g, "");
  if (!w) return "";
  if (has(w)) return DICT[w];
  if (w.length > 3) {
    if (w.endsWith("ies") && has(w.slice(0, -3) + "y")) {
      const b = DICT[w.slice(0, -3) + "y"];
      if (b.endsWith("i")) return b + "z";
    }
    if (w.endsWith("es") && has(w.slice(0, -2))) {
      const b = DICT[w.slice(0, -2)];
      return b + ("szʃʒʧʤ".includes(last(b)) ? ".ɪz" : "z");
    }
    if (w.endsWith("s") && !w.endsWith("ss") && has(w.slice(0, -1))) {
      const b = DICT[w.slice(0, -1)];
      return b + ("ptkfθ".includes(last(b)) ? "s" : "z");
    }
    if (w.endsWith("ing")) {
      if (has(w.slice(0, -3))) return DICT[w.slice(0, -3)] + ".ɪŋ";
      if (has(w.slice(0, -3) + "e")) return DICT[w.slice(0, -3) + "e"] + ".ɪŋ";
      if (w.length > 5 && w[w.length - 4] === w[w.length - 5] && has(w.slice(0, -4))) return DICT[w.slice(0, -4)] + ".ɪŋ";
    }
    if (w.endsWith("ed")) {
      if (has(w.slice(0, -2))) { const b = DICT[w.slice(0, -2)]; return b + ("td".includes(last(b)) ? ".ɪd" : "d"); }
      if (has(w.slice(0, -1))) { const b = DICT[w.slice(0, -1)]; return b + ("td".includes(last(b)) ? ".ɪd" : "d"); }
    }
    if (w.endsWith("er")) {
      if (has(w.slice(0, -2))) return DICT[w.slice(0, -2)] + ".ɚ";
      if (has(w.slice(0, -1))) return DICT[w.slice(0, -1)] + ".ɚ";
    }
    if (w.endsWith("ly") && has(w.slice(0, -2))) return DICT[w.slice(0, -2)] + ".li";
  }
  if (startsAny(w, ["kn", "gn", "pn"]) && w.length > 2) w = w.slice(1);
  else if (w.startsWith("wr") && w.length > 2) w = w.slice(1);
  else if (w.startsWith("ps") && w.length > 2 && isV(w[2])) w = w.slice(1);
  else if (w.startsWith("wh")) {
    if (startsAny(w, ["who", "whom", "whose", "whole"])) w = "h" + w.slice(2);
    else w = "w" + w.slice(2);
  }
  if (w.length > 2 && endsAny(w, ["mb", "mn"])) w = w.slice(0, -1);

  const suffixIpas = [];
  for (const [suf, sufIpa] of SUFFIX_RULES) {
    if (w.length >= suf.length + 2 && w.endsWith(suf)) {
      const stem = w.slice(0, -suf.length);
      if ([...stem].some(isV)) { w = stem; suffixIpas.unshift(sufIpa); break; }
    }
  }
  if (has(w)) {
    const s = DICT[w];
    return suffixIpas.length ? s + "." + suffixIpas.join(".") : s;
  }
  let magicE = false;
  const n0 = w.length;
  if (n0 >= 3 && w.endsWith("e") && !endsAny(w, ["ee", "ie", "oe", "ue", "ye", "le", "re", "ce", "ge", "se", "ve", "ze"]) &&
      !isV(w[n0 - 2]) && isV(w[n0 - 3])) {
    magicE = true;
    w = w.slice(0, -1);
  } else if (n0 >= 4 && endsAny(w, ["ce", "ge", "se", "ve", "ze"]) && isV(w[n0 - 3]) && (n0 < 4 || !isV(w[n0 - 4]))) {
    magicE = true;
  }

  const out = [];
  let i = 0;
  const n = w.length;
  while (i < n) {
    let rem = w.slice(i);
    if (rem.startsWith("eigh")) { out.push("eɪ"); i += 4; continue; }
    if (rem.startsWith("ough")) { out.push("oʊ"); i += 4; continue; }
    if (rem.startsWith("augh")) { out.push("ɔː"); i += 4; continue; }
    if (rem.startsWith("igh")) { out.push("aɪ"); i += 3; continue; }
    if (rem.startsWith("tch")) { out.push("ʧ"); i += 3; continue; }
    if (rem.startsWith("dge")) { out.push("ʤ"); i += 3; continue; }
    if (startsAny(rem, ["ear", "eer"])) { out.push("ɪə"); i += 3; continue; }
    if (startsAny(rem, ["air", "are"])) { out.push("ɛə"); i += 3; continue; }
    if (rem.startsWith("ore")) { out.push("ɔː"); i += 3; continue; }
    if (rem.startsWith("our")) { out.push("aʊ.ɚ"); i += 3; continue; }
    if (rem.startsWith("ire")) { out.push("aɪ.ɚ"); i += 3; continue; }
    if (rem.startsWith("ure")) { out.push("ʊə"); i += 3; continue; }
    if (rem.startsWith("sh")) { out.push("ʃ"); i += 2; continue; }
    if (rem.startsWith("ch")) { out.push("ʧ"); i += 2; continue; }
    if (rem.startsWith("ph")) { out.push("f"); i += 2; continue; }
    if (rem.startsWith("th")) { out.push("θ"); i += 2; continue; }
    if (rem.startsWith("ck")) { out.push("k"); i += 2; continue; }
    if (rem.startsWith("qu")) { out.push("kw"); i += 2; continue; }
    if (rem.startsWith("ng")) { out.push("ŋ"); i += 2; continue; }
    if (rem.startsWith("nk")) { out.push("ŋk"); i += 2; continue; }
    if (rem.startsWith("gh")) { if (i === 0) out.push("ɡ"); i += 2; continue; }
    if (startsAny(rem, ["ee", "ea"])) { out.push("iː"); i += 2; continue; }
    if (rem.startsWith("oo")) { out.push(startsAny(rem, ["ook", "ood", "oot"]) ? "ʊ" : "uː"); i += 2; continue; }
    if (startsAny(rem, ["ai", "ay", "ei", "ey"])) { out.push("eɪ"); i += 2; continue; }
    if (startsAny(rem, ["oi", "oy"])) { out.push("ɔɪ"); i += 2; continue; }
    if (rem.startsWith("ou")) { out.push("aʊ"); i += 2; continue; }
    if (rem.startsWith("ow")) { out.push(i + 2 === n && i > 1 ? "oʊ" : "aʊ"); i += 2; continue; }
    if (startsAny(rem, ["au", "aw"])) { out.push("ɔː"); i += 2; continue; }
    if (startsAny(rem, ["oa", "oe"])) { out.push("oʊ"); i += 2; continue; }
    if (startsAny(rem, ["ew", "ue", "ui"])) { out.push("uː"); i += 2; continue; }
    if (rem.startsWith("ie")) {
      out.push(i + 2 === n ? (n <= 4 ? "aɪ" : "iː") : "iː");
      i += 2; continue;
    }
    if (rem.length >= 2 && rem[1] === "r" && (rem.length === 2 || !isV(rem[2]))) {
      if (rem[0] === "a") { out.push("ɑː"); i += 2; continue; }
      if (rem[0] === "o") { out.push("ɔː"); i += 2; continue; }
      if ("eiu".includes(rem[0])) { out.push(i > 0 && i + 2 === n ? "ɚ" : "ɜː"); i += 2; continue; }
    }
    if (i + 2 === n && rem === "le" && i > 0 && !isV(w[i - 1])) { out.push("əl"); i += 2; continue; }
    let ch;
    if (rem.length >= 2 && rem[0] === rem[1] && !isV(rem[0])) {
      if (rem.startsWith("cc") && rem.length >= 3 && "eiy".includes(rem[2])) { out.push("ks"); i += 2; continue; }
      ch = rem[0];
      rem = ch + rem.slice(2);
      i += 1;
    } else ch = rem[0];
    const isLastVowel = magicE && (i === n - 2 || (i === n - 3 && endsAny(w, ["ce", "ge", "se", "ve", "ze"])));
    if (ch === "a") {
      if (isLastVowel) out.push("eɪ");
      else if (i + 1 === n) out.push("ə");
      else if (startsAny(rem, ["all", "alk", "alt", "ald"])) {
        out.push("ɔː");
        if (rem.startsWith("alk")) { out.push("k"); i += 3; continue; }
      } else out.push("æ");
    } else if (ch === "e") {
      if (i + 1 === n && n > 2) { /* silent */ }
      else if (isLastVowel || (i + 1 === n && n <= 2)) out.push("iː");
      else out.push("ɛ");
    } else if (ch === "i") {
      out.push(isLastVowel || startsAny(rem, ["ind", "ild", "ign"]) ? "aɪ" : "ɪ");
    } else if (ch === "o") {
      out.push(isLastVowel || i + 1 === n || startsAny(rem, ["old", "olt", "ost", "oll"]) ? "oʊ" : "ɒ");
    } else if (ch === "u") {
      if (isLastVowel) out.push("juː");
      else if (startsAny(rem, ["ull", "ush", "ut"]) && ["put", "push", "pull", "full", "bull"].includes(w)) out.push("ʊ");
      else out.push("ʌ");
    } else if (ch === "y") {
      if (i === 0) out.push("j");
      else if (i + 1 === n) out.push(n <= 3 ? "aɪ" : "i");
      else if (isLastVowel) out.push("aɪ");
      else out.push("ɪ");
    } else if (ch === "c") out.push(rem.length >= 2 && "eiy".includes(rem[1]) ? "s" : "k");
    else if (ch === "g") out.push(rem.length >= 2 && "eiy".includes(rem[1]) ? "ʤ" : "ɡ");
    else if (ch === "x") out.push(i === 0 ? "z" : "ks");
    else if (ch === "s") out.push(i > 0 && i + 1 < n && isV(w[i - 1]) && isV(w[i + 1]) ? "z" : "s");
    else if (ch === "r") out.push("ɹ");
    else if (ch === "j") out.push("ʤ");
    else if ("bdfhklmnptvwz".includes(ch)) out.push(ch);
    i += 1;
  }
  const stem = out.join("");
  if (suffixIpas.length) return stem ? "ˈ" + stem + "." + suffixIpas.join(".") : suffixIpas.join(".");
  return stem ? "ˈ" + stem : "";
}

function enToIpa(word) {
  if (!word || !word.trim()) return "";
  const tokens = word.match(/[A-Za-z]+(?:'[A-Za-z]+)?/g);
  if (!tokens) return "";
  const res = [];
  for (const tok of tokens) {
    const clean = tok.toLowerCase().split("'").join("");
    if (!clean) continue;
    if (has(clean)) { res.push(`/${DICT[clean]}/`); continue; }
    const ipa = ruleBasedEnToIpa(clean);
    if (ipa) res.push(`/${ipa}/`);
  }
  return res.join(" ");
}

// ------------------------------------------------------------------ English IPA -> Thai IPA
const EN_VOWEL_TOKENS = ["aɪ", "ɑɪ", "ʌɪ", "aʊ", "ɑʊ", "eɪ", "ɛɪ", "oʊ", "əʊ", "ɔɪ", "oɪ", "ɪə", "iə", "ɛə", "eə", "ʊə", "uə",
  "iː", "uː", "ɑː", "ɔː", "ɜː", "ɚ", "ɝ", "ɪ", "ᵻ", "i", "ʊ", "u", "ɛ", "e", "æ", "ɑ", "ɒ", "ɔ", "ʌ", "ɐ", "ə", "a", "o"];
const EN_VOWEL_SET = new Set(EN_VOWEL_TOKENS);
const EN_CONSONANT_TOKENS = ["ʧ", "ʤ", "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h", "m", "n", "ŋ",
  "l", "ɹ", "j", "w", "ʔ"];
const EN_CONSONANT_SET = new Set(EN_CONSONANT_TOKENS);
const VALID_EN_ONSET = new Set(["p ɹ", "p l", "p j", "b ɹ", "b l", "b j", "t ɹ", "t j", "t w", "d ɹ", "d j", "d w", "k ɹ", "k l",
  "k w", "k j", "ɡ ɹ", "ɡ l", "ɡ w", "ɡ j", "f ɹ", "f l", "f j", "v j", "m j", "n j", "h j", "θ ɹ", "ʃ ɹ"]);
const SHORT_LAX = new Set(["ɪ", "ɛ", "æ", "ɒ", "ʌ", "ʊ"]);
const VALID_THAI_CLUSTERS = new Set(["kr", "kl", "kw", "kʰr", "kʰl", "kʰw", "pr", "pl", "pʰr", "pʰl", "tr", "tʰr", "br", "bl", "dr",
  "fr", "fl"]);
const LOW_CLASS_ONSETS = new Set(["kʰ", "kʰr", "kʰl", "kʰw", "tʰ", "tʰr", "pʰ", "pʰr", "pʰl", "t͡ɕʰ", "f", "fr", "fl", "s", "h", "m",
  "n", "ŋ", "r", "l", "j", "w"]);
const AFTER_R = "(?![aeiouɑɒɔɛɪʊʌəɚɝæ])";

function stripChars(s, chars) {
  let a = 0, b = s.length;
  while (a < b && chars.includes(s[a])) a++;
  while (b > a && chars.includes(s[b - 1])) b--;
  return s.slice(a, b);
}

function normalizeEnIpaWord(ipa) {
  let s = stripChars(ipa.trim(), "/[]");
  if (!s) return "";
  const rep = (a, b) => { s = s.split(a).join(b); };
  rep("t͡ʃ", "ʧ"); rep("t͜ʃ", "ʧ"); rep("tʃ", "ʧ");
  rep("d͡ʒ", "ʤ"); rep("d͜ʒ", "ʤ"); rep("dʒ", "ʤ");
  rep("g", "ɡ");
  rep("ɾ", "ɹ"); rep("ɻ", "ɹ"); rep("r", "ɹ");
  rep("ɫ", "l");
  rep("n̩", "ən"); rep("m̩", "əm"); rep("l̩", "əl");
  s = s.replace(new RegExp("ɪə?ɹ" + AFTER_R, "g"), "ɪə");
  s = s.replace(new RegExp("[ɛe]ə?ɹ" + AFTER_R, "g"), "ɛə");
  s = s.replace(new RegExp("ʊə?ɹ" + AFTER_R, "g"), "ʊə");
  s = s.replace(new RegExp("ɑː?ɹ" + AFTER_R, "g"), "ɑː");
  s = s.replace(new RegExp("[ɔo]ː?ɹ" + AFTER_R, "g"), "ɔː");
  s = s.replace(new RegExp("[ɜɝ]ː?ɹ?" + AFTER_R, "g"), "ɜː");
  s = s.replace(new RegExp("əɹ" + AFTER_R, "g"), "ɚ");
  return s;
}

const ALL_UNITS = ["ˈ", "ˌ", ".", ...EN_VOWEL_TOKENS, ...EN_CONSONANT_TOKENS];
function tokenizeEnIpa(s) {
  const tokens = [];
  let i = 0;
  while (i < s.length) {
    if (/\s/.test(s[i])) { i++; continue; }
    const unit = ALL_UNITS.find((u) => s.startsWith(u, i));
    if (unit) { tokens.push(unit); i += unit.length; } else i++;
  }
  return tokens;
}

function syllabify(tokens) {
  const items = [];
  for (const t of tokens) {
    if (t === "ˈ" || t === "ˌ" || t === ".") items.push(["B", t]);
    else if (EN_VOWEL_SET.has(t)) items.push(["V", t]);
    else if (EN_CONSONANT_SET.has(t)) items.push(["C", t]);
  }
  const vIdx = items.map((it, i) => (it[0] === "V" ? i : -1)).filter((i) => i >= 0);
  if (!vIdx.length) return [];
  const nv = vIdx.length;
  const onsets = Array.from({ length: nv }, () => []);
  const codas = Array.from({ length: nv }, () => []);
  const stresses = new Array(nv).fill(0);
  const vowels = vIdx.map((i) => items[i][1]);
  for (const [kind, val] of items.slice(0, vIdx[0])) {
    if (kind === "B") {
      if (val === "ˈ") stresses[0] = 1;
      else if (val === "ˌ" && stresses[0] === 0) stresses[0] = 2;
    } else if (kind === "C") onsets[0].push(val);
  }
  for (const [kind, val] of items.slice(vIdx[nv - 1] + 1)) if (kind === "C") codas[nv - 1].push(val);
  for (let k = 0; k < nv - 1; k++) {
    const mid = items.slice(vIdx[k] + 1, vIdx[k + 1]);
    let bPos = -1;
    mid.forEach(([kind, val], idx) => {
      if (kind === "B") {
        bPos = idx;
        if (val === "ˈ") stresses[k + 1] = 1;
        else if (val === "ˌ" && stresses[k + 1] === 0) stresses[k + 1] = 2;
      }
    });
    if (bPos !== -1) {
      let codaC = mid.slice(0, bPos).filter((x) => x[0] === "C").map((x) => x[1]);
      let onsetC = mid.slice(bPos + 1).filter((x) => x[0] === "C").map((x) => x[1]);
      if (!onsetC.length && codaC.length) {
        const lastC = codaC[codaC.length - 1];
        if (SHORT_LAX.has(vowels[k]) || vowels[k] === "ə") onsetC = [lastC];
        else onsetC = [codaC.pop()];
      } else if (onsetC.length === 1 && !codaC.length && SHORT_LAX.has(vowels[k]) && stresses[k] === 1) {
        if (["p", "b", "t", "d", "k", "ɡ", "f", "m", "n"].includes(onsetC[0])) codaC = [onsetC[0]];
      }
      codas[k].push(...codaC);
      onsets[k + 1].push(...onsetC);
    } else {
      const cons = mid.filter((x) => x[0] === "C").map((x) => x[1]);
      if (!cons.length) {
        if (["aʊ", "oʊ", "əʊ", "uː", "ʊ"].includes(vowels[k])) onsets[k + 1].push("w");
        else if (["aɪ", "eɪ", "ɔɪ"].includes(vowels[k])) onsets[k + 1].push("j");
      } else if (cons.length === 1) {
        const c = cons[0];
        if (SHORT_LAX.has(vowels[k]) && (stresses[k] === 1 || k === 0)) {
          if (["p", "b", "t", "d", "k", "ɡ", "f", "m", "n"].includes(c)) codas[k].push(c);
        }
        onsets[k + 1].push(c);
      } else {
        const lastTwo = cons.slice(-2);
        if (lastTwo.length === 2 && VALID_EN_ONSET.has(lastTwo.join(" "))) {
          codas[k].push(...cons.slice(0, -2));
          onsets[k + 1].push(...lastTwo);
        } else if (cons.length >= 2 && cons[cons.length - 2] === "s" && ["p", "t", "k"].includes(cons[cons.length - 1])) {
          codas[k].push(...cons.slice(0, -1));
          onsets[k + 1].push(cons[cons.length - 1]);
        } else {
          codas[k].push(...cons.slice(0, -1));
          onsets[k + 1].push(cons[cons.length - 1]);
        }
      }
    }
  }
  if (stresses.every((s) => s === 0) && stresses.length) stresses[0] = 1;
  return vowels.map((v, k) => [stresses[k], onsets[k], v, codas[k]]);
}

function mapOnset(onset, afterS = false, isWordInitial = true, stress = 1) {
  if (!onset.length) return "ʔ";
  const single = (c, inCluster = false) => {
    if (c === "p") return afterS || (!isWordInitial && stress === 0 && !inCluster) ? "p" : "pʰ";
    if (c === "t") return afterS || (!isWordInitial && stress === 0 && !inCluster) ? "t" : "tʰ";
    if (c === "k") return afterS ? "k" : "kʰ";
    if (c === "b") return "b";
    if (c === "d") return "d";
    if (c === "ɡ") return "k";
    if (c === "ʧ") return "t͡ɕʰ";
    if (c === "ʤ") return "t͡ɕ";
    if (c === "f") return "f";
    if (c === "v") return "w";
    if (c === "θ") return "tʰ";
    if (c === "ð") return isWordInitial ? "d" : "tʰ";
    if (c === "s" || c === "z") return "s";
    if (c === "ʃ" || c === "ʒ") return "t͡ɕʰ";
    if (c === "h") return "h";
    if (c === "m") return "m";
    if (c === "n") return "n";
    if (c === "ŋ") return "ŋ";
    if (c === "l") return "l";
    if (c === "ɹ") return "r";
    if (c === "j") return "j";
    if (c === "w") return "w";
    return "ʔ";
  };
  if (onset.length === 1) return single(onset[0]);
  if (onset[0] === "p" && onset[1] === "ɹ") return "pr";
  const c1 = single(onset[0], true), c2 = single(onset[1], true);
  return VALID_THAI_CLUSTERS.has(c1 + c2) ? c1 + c2 : c1;
}

function mapCoda(coda) {
  const c = coda.filter((x) => x !== "ɹ");
  if (!c.length) return "";
  const pair = c.slice(0, 2).join(" ");
  const inPairs = (list) => list.includes(pair);
  if (c[0] === "m" && c.length >= 2 && ["p", "b", "f", "z", "s"].includes(c[1])) return "m";
  if (c[0] === "n" && c.length >= 2 && ["t", "d", "s", "z", "ʧ", "ʤ", "θ"].includes(c[1])) return "n";
  if (c[0] === "ŋ" && c.length >= 2 && ["k", "ɡ", "z", "s"].includes(c[1])) return "ŋ";
  if (inPairs(["k s", "ɡ z", "k t", "s k"])) return "k̚";
  if (inPairs(["s t", "s t", "t s", "d z"])) return "t̚";
  if (inPairs(["f t", "p t", "s p", "p s", "b z"])) return "p̚";
  if (inPairs(["l d", "l t", "l z", "l s"])) return "n";
  const x = c[0];
  if (["p", "b", "f", "v"].includes(x)) return "p̚";
  if (["t", "d", "θ", "ð", "s", "z", "ʃ", "ʒ", "ʧ", "ʤ"].includes(x)) return "t̚";
  if (x === "k" || x === "ɡ") return "k̚";
  if (x === "m") return "m";
  if (x === "n" || x === "l") return "n";
  if (x === "ŋ") return "ŋ";
  if (x === "j") return "j";
  if (x === "w") return "w";
  return "";
}

function assignTone(onset, vowel, coda, stress, isFirst, isLast, total) {
  const isDead = ["k̚", "t̚", "p̚", "ʔ"].includes(coda) || (coda === "" && ["a", "i", "u"].includes(vowel));
  const isLong = vowel.includes("ː") || vowel.includes("̯");
  const isLow = LOW_CLASS_ONSETS.has(onset);
  if (isDead) {
    if (coda === "" && ["a", "i", "u"].includes(vowel)) return "˨˩";
    if (!isLong) return isLow || total === 1 || (isFirst && stress > 0) ? "˦˥" : "˨˩";
    return isLow && (["ɤː", "ɔː"].includes(vowel) || total === 1) ? "˦˥" : "˨˩";
  }
  if (total === 1) return "˧";
  if (!isLast) return "˧";
  if (stress === 1) return "˧";
  return "˥˩";
}

const LAX_OPEN = ["l", "n", "m", "d", "v", "z"];
function convertSingle(enIpaWord) {
  const norm = normalizeEnIpaWord(enIpaWord);
  if (!norm) return "";
  const tokens = tokenizeEnIpa(norm);
  if (!tokens.length) return "";
  const raw = syllabify(tokens);
  if (!raw.length) return "";
  const expanded = [];
  const numRaw = raw.length;
  raw.forEach(([stress, onset0, vowel, coda], idx) => {
    let onset = onset0;
    const isFirstRaw = idx === 0, isLastRaw = idx === numRaw - 1;
    let afterS = false;
    if (onset.length >= 2 && onset[0] === "s") {
      expanded.push([0, "s", "a", ""]);
      onset = onset.slice(1);
      afterS = true;
    }
    if (onset.length >= 2 && onset[onset.length - 1] === "j" && ["uː", "u", "ʊ"].includes(vowel)) {
      onset = onset.slice(0, -1);
      expanded.push([stress, mapOnset(onset, afterS, isFirstRaw, stress), "i", "w"]);
      return;
    }
    const thaiOnset = mapOnset(onset, afterS, isFirstRaw, stress);
    if (["aɪ", "ɑɪ", "ʌɪ"].includes(vowel)) {
      expanded.push([stress, thaiOnset, !coda.length || LAX_OPEN.includes(coda[0]) ? "aː" : "a", "j"]);
      return;
    }
    if (["aʊ", "ɑʊ"].includes(vowel)) {
      expanded.push([stress, thaiOnset, !coda.length || LAX_OPEN.includes(coda[0]) ? "aː" : "a", "w"]);
      return;
    }
    if (["ɔɪ", "oɪ"].includes(vowel)) { expanded.push([stress, thaiOnset, "ɔː", "j"]); return; }
    const thaiCoda = mapCoda(coda);
    const hadR = coda.includes("ɹ");
    let v;
    if (vowel === "iː") v = "iː";
    else if (vowel === "i") v = !thaiCoda ? "iː" : "i";
    else if (vowel === "ɪ" || vowel === "ᵻ") v = hadR ? "ia̯" : !thaiCoda && isLastRaw ? "iː" : "i";
    else if (vowel === "eɪ" || vowel === "ɛɪ") v = "eː";
    else if (vowel === "ɛ" || vowel === "e") v = hadR ? "ɛː" : !thaiCoda ? "eː" : "e";
    else if (vowel === "æ") v = !thaiCoda || thaiCoda === "n" ? "ɛː" : "ɛ";
    else if (["ɑː", "ɑ", "a"].includes(vowel)) v = vowel === "ɑː" || hadR || !thaiCoda ? "aː" : "a";
    else if (vowel === "ɒ") v = hadR || !thaiCoda ? "ɔː" : "ɔ";
    else if (vowel === "ɔː" || vowel === "ɔ") v = "ɔː";
    else if (["oʊ", "əʊ", "o"].includes(vowel)) v = "oː";
    else if (vowel === "ʊ") v = hadR ? "ua̯" : "u";
    else if (vowel === "uː" || vowel === "u") v = "uː";
    else if (vowel === "ʌ" || vowel === "ɐ") v = "a";
    else if (["ɜː", "ɝ", "ɚ"].includes(vowel)) v = "ɤː";
    else if (vowel === "ə") {
      if (hadR) v = "ɤː";
      else if (!thaiCoda) {
        if (isLastRaw) v = "aː";
        else if (thaiOnset === "h" && idx + 1 < numRaw && raw[idx + 1][1].length === 1 && raw[idx + 1][1][0] === "l") v = "eː";
        else v = "a";
      } else if (coda.length && coda[0] === "l") v = "ɤː";
      else if ((thaiCoda === "m" || thaiCoda === "n") && (thaiOnset === "kʰ" || thaiOnset === "k") && isFirstRaw) v = "ɔ";
      else v = "a";
    } else if (vowel === "ɪə" || vowel === "iə") v = "ia̯";
    else if (vowel === "ɛə" || vowel === "eə") v = "ɛː";
    else if (vowel === "ʊə" || vowel === "uə") v = "ua̯";
    else v = !thaiCoda ? "aː" : "a";
    if (!thaiCoda && ["e", "ɛ", "o", "ɔ", "ɤ", "ɯ"].includes(v)) v += "ː";
    expanded.push([stress, thaiOnset, v, thaiCoda]);
  });
  const total = expanded.length;
  const syls = expanded.map(([stress, o, v, c], i) => `${o}${v}${c}${assignTone(o, v, c, stress, i === 0, i === total - 1, total)}`);
  return syls.length ? "/" + syls.join(".") + "/" : "";
}

function enIpaToThaiIpa(enIpa) {
  if (!enIpa || !enIpa.trim()) return "";
  const chunks = enIpa.match(/\/[^/]+\//g);
  const words = chunks || enIpa.trim().split(/\s+/);
  return words.map(convertSingle).filter((x) => x).join(" ");
}

const cache = new Map();
export function enG2P(word) {
  if (cache.has(word)) return cache.get(word);
  const enIpa = enToIpa(word);
  let r = word;
  if (enIpa) r = enIpaToThaiIpa(enIpa) || word;
  cache.set(word, r);
  return r;
}
