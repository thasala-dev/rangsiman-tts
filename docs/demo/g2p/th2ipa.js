// Rule-based Thai G2P for words outside the dictionary: a JavaScript port of the th2ipa module from tltk
// (Wirote Aroonmanakun) as vendored in PyThaiTTS 1.0.0 FastThaiG2P (_th2ipa.py, Apache-2.0), plus its fallback.py. The Python keeps global statistics that change as words are processed
// (compute_colloc adds unseen pairs); this port keeps the same state so results match call for call.
import { rx } from "./pyre.js";

const SylSep = "~", WordSep = "|", SSegSep = String.fromCharCode(30), SegSep = String.fromCharCode(31);
const K = (...a) => a.join("\u0000");

let PRON = null;        // [[RegExp(sticky), [phones], groupCount]] in the original order
let TDICT = null;       // Set of words
const TriCount = new Map(), BiCount = new Map(), BiType = new Map(), Count = new Map(), Type = new Map();
let TotalWord = 0, TotalLex = 0;
const PhSTrigram = new Map(), FrmSTrigram = new Map(), PhSBigram = new Map(), FrmSBigram = new Map();
const PhSUnigram = new Map(), FrmSUnigram = new Map(), AbsUnigram = new Map(), AbsFrmSUnigram = new Map();
const get = (m, k) => m.get(k) || 0;
const add = (m, k, v) => m.set(k, (m.get(k) || 0) + v);

let STABLE = null, AK = null; // sound tables from tltk.json

// data: tltk.json (PRON in order, TDICT), tltk_tri.tsv (syllable trigram counts, fields split by U+0001), tltk_phs.tsv (PhSTrigram.sts)
export function initTh2ipa(tltk, triText, phsText) {
  PRON = tltk.PRON.map(([f, phones]) => {
    const re = new RegExp(f, "y");
    const groups = new RegExp(f + "|").exec("").length - 1;
    return [re, phones, groups, f];
  });
  TDICT = new Set(tltk.TDICT);
  STABLE = tltk.STABLE;
  AK = tltk.AK;
  for (const line of triText.split("\n")) {
    if (!line) continue;
    const [x, y, z, n] = line.split("\u0001");
    const c = +n;
    TriCount.set(K(x, y, z), c);
    add(BiType, K(x, y), 1);
    add(BiCount, K(x, y), c);
    add(Count, y, c);
  }
  for (const k of BiCount.keys()) add(Type, k.split("\u0000")[0], 1);
  for (const v of Count.values()) { TotalLex += 1; TotalWord += v; }
  for (let line of phsText.split("\n")) {
    line = line.replace(/\s+$/, "");
    if (!line) continue;
    line = line.split("<w>").join("|");
    const [x, ctS] = line.split("\t");
    const ct = parseFloat(ctS);
    const [fs, p] = x.split("/");
    const [x1, x2, x3] = fs.split("-");
    add(PhSTrigram, K(x1, x2, x3, p), ct);
    add(FrmSTrigram, K(x1, x2, x3), ct);
    add(PhSBigram, K(x1, x2, p), ct);
    add(FrmSBigram, K(x1, x2), ct);
    add(PhSBigram, K(x2, x3, p), ct);
    add(FrmSBigram, K(x2, x3), ct);
    add(PhSUnigram, K(x2, p), ct);
    add(FrmSUnigram, x2, ct);
    const absX2 = x2.replace(/[่้๊๋]/g, "").replace(/[ก-ฮ]/g, "C");
    const absP = p.replace(/[0-9]/g, "").replace(/[^aeio@OuxU]/g, "C");
    add(AbsUnigram, K(absX2, absP), ct);
    add(AbsFrmSUnigram, absX2, ct);
  }
}

// ------------------------------------------------------------------ preprocess
const TH_MARKS = "[\\ุ\\ู\\ึ\\ั\\ี\\๊\\้\\็\\่\\๋\\ิ\\ื\\์]";
const PRE = {
  spaceYamok: / +ๆ/g,
  yamokNext: /ๆ([^ ])/g,
  spaced: rx(`([ก-ฮเแาำะไใโฯๆ]${TH_MARKS}*) +([ก-ฮเแาำะไใโฯๆ]${TH_MARKS}*) +|([ก-ฮเแาำะไใโฯๆ]${TH_MARKS}*) +([ก-ฮเแาำะไใโฯๆ]${TH_MARKS}*)$`, "g"),
  a: rx(String.raw`([^\s\t ]{3,})[\s\t ]+([^\s\t ]+?)`, "g"),
  b: rx(String.raw`([^\s\t ]+)[\s\t ]+([0-9]+)`, "g"),
  c: rx(String.raw`([^\s\t ]+?)[\s\t ]+([^\s\t ]{3,})`, "g"),
  d: /([ก-์][ฯๆ])/g,
  e: /([ก-๛]+\.?)([^.ก-๛\u001F]+)/g,
  f: /([^.ก-๛\u001F]+)([ก-๛]+)/g,
  g: /(<.+?>)/g,
  h: /([0-9a-zA-Z.\-]{2,})([ก-๛]+)/g,
  i: /(\.\.\.+)/g,
};

function preprocess(input) {
  input = input.replace(PRE.spaceYamok, "ๆ");
  input = input.replace(PRE.yamokNext, "ๆ" + SegSep + "$1");
  for (const [k, v] of [["เเ", "แ"], ["ํา", "ำ"], ["ฤา", "ฤๅ"], ["ฦา", "ฦๅ"]]) {
    input = input.split(k).join(v);
  }
  // Python re.sub leaves an unmatched group empty in the replacement; JS "$n" does the same
  // Python substitutes "\1\2" for both alternatives, so a match of the second one is deleted
  input = input.replace(PRE.spaced, (m, g1, g2) => (g1 || "") + (g2 || ""));
  input = input.replace(PRE.a, "$1" + SegSep + "$2");
  input = input.replace(PRE.b, "$1" + SegSep + "$2");
  input = input.replace(PRE.c, "$1" + SegSep + "$2");
  input = input.replace(PRE.d, "$1" + SSegSep);
  input = input.replace(PRE.e, "$1" + SSegSep + "$2");
  input = input.replace(PRE.f, "$1" + SSegSep + "$2");
  input = input.replace(PRE.g, SSegSep + "$1");
  input = input.replace(PRE.h, "$1" + SSegSep + "$2");
  input = input.replace(PRE.i, SSegSep + "$1" + SSegSep);
  return input;
}

// ------------------------------------------------------------------ syllable parse
let PRONUN = new Map();
const pron = (k) => { if (!PRONUN.has(k)) PRONUN.set(k, []); return PRONUN.get(k); };
let charmatch; // module-level like the Python local that keeps its last value between patterns

function replaceSnd(phone, codematch, cm) {
  let snd = phone;
  const chars = cm.split(" ");
  [...codematch].forEach((x, i) => {
    const s = STABLE[x][chars[i]];
    if (s === undefined) throw new Error("tltk stable: " + x + chars[i]);
    snd = snd.split(x).join(s);
  });
  return snd + "8";
}

function notExceptionSyl(codematch, cm, form, phone) {
  if (/\./.test(form)) return 1;
  if (codematch.includes("CR")) {
    if (/^(?:ผ ร|ด ล|ต ล|ท ล|ด ว|ต ว|ท ว|บ ว|ป ว|พ ว|ฟ ว|ผ ว|ส ล|ส ว|ร ร|ศ ล|ศ ว)/.test(cm)) return -1;
  }
  if (codematch.includes("AK")) {
    const c = cm.split(" ");
    if (!(c[0] in AK)) throw new Error("tltk AK: " + c[0]);
    if (!AK[c[0]].includes(c[1])) return -1;
  }
  // the Python pattern ends in a literal "]", so this test never fires; kept for parity
  if (/ั[\0E48-๋]?ว]/.test(form) && phone.includes("aw")) return -1;
  if (/[ก-ฮ] ข/.test(cm) && !/[ุัเ]/.test(form)) return -1;
  if (/[ก-ฮ] ร$/.test(cm) && /.an/.test(phone)) return -1;
  return 1;
}

function toneAssign(keymatch, phone, codematch, cm) {
  if (phone === "") return ["", "9"];
  let lead = "", init = "", fin = "";
  if (/[0-4]8/.test(phone)) return [phone.replace(/([0-4])8/g, "$1"), ""];
  if (codematch.includes("X") || codematch === "GH" || codematch === "EF") {
    const lx = cm.split(" ");
    init = lx[0];
    fin = lx.length > 1 ? lx[1] : "";
  } else if (/AK/.test(codematch) || /CR/.test(codematch)) {
    const lx = cm.split(" ");
    lead = lx[0];
    if (lx.length > 2) { fin = lx[2]; init = lx[1]; } else if (lx.length > 1) { init = lx[1]; fin = ""; }
  }
  const dead = deadSyl(phone);
  if (phone.includes("+'")) {
    if ("ผฝถขสหฉศษ".includes(lead)) phone = phone.replace(/\+/g, "1");
    else if ("กจดตบปอ".includes(lead)) phone = phone.replace(/\+/g, "1");
    else phone = phone.replace(/\+/g, "3");
  }
  const mk = (a, b, c, d, e) => {
    if (/่/.test(keymatch)) return [phone, a];
    if (/้/.test(keymatch)) return [phone, b];
    if (/๊/.test(keymatch)) return [phone, c];
    if (/๋/.test(keymatch)) return [phone, d];
    return [phone, e];
  };
  if ("กจดตฎฏบปอ".includes(init)) return dead === "L" ? mk("1", "2", "3", "4", "0") : mk("9", "2", "3", "4", "1");
  if ("ขฃฉฐถผฝสศษห".includes(init)) return dead === "L" ? mk("1", "2", "9", "9", "4") : mk("9", "2", "9", "9", "1");
  if ("งญณนมยรลวฬ".includes(init) && lead !== "" && "ขฃฉฐถผฝสศษห".includes(lead)) {
    return dead === "L" ? mk("1", "2", "9", "9", "4") : mk("9", "2", "9", "9", "1");
  }
  if ("งญณนมยรลวฬ".includes(init) && lead !== "" && "กจดตฎฏบปอ".includes(lead)) {
    return dead === "L" ? mk("1", "2", "3", "4", "0") : mk("9", "2", "3", "4", "1");
  }
  if ("คฅฆชฌซฑฒทธพภฟฮงญณนมยรลวฬฤฦ".includes(init)) {
    if (dead === "L") return mk("2", "3", "9", "9", "0");
    if (/[aeiouxOU@][aeiouxOU@]+/.test(phone)) return mk("9", "3", "9", "4", "2");
    return mk("2", "9", "9", "4", "3");
  }
  return undefined; // Python returns None here and the caller fails to unpack it
}

function deadSyl(phone) {
  let inx = phone.split("ch").join("C").replace(/[0-4]/g, "");
  if (/[mnwjlN]8?$/.test(inx)) return "L";
  if (/[pktfscC]8?$/.test(inx)) return "D";
  if (/([aeiouxOU@])\1/.test(inx)) return "L";
  return "D";
}

function transformSyl(form, phone) {
  if (/xx[nmN][12]/.test(phone)) phone = phone.split("xx").join("x");
  else if (/ee[nmN][12]/.test(phone)) phone = phone.split("ee").join("e");
  else if (/@@[nmN][12]/.test(phone)) phone = phone.split("@@").join("\\@"); // Python's re.sub keeps the backslash
  if (/^อย่า$|^อยู่$|^อย่าง$|^อยาก$/.test(form) && phone.includes("'")) {
    const x = phone.split("'"); phone = x[x.length - 1];
  } else if (form.includes("ห") && phone.includes("ha1") && !/หนุ$|หก|หท|หพ|หฤ|หโ/.test(form)) {
    const x = phone.split("'"); phone = x[x.length - 1];
  } else if (/[จซศส]ร/.test(form) && /[cs]r/.test(phone) && /[^']/.test(phone)) {
    phone = phone.split("r").join("");
  }
  return [form, phone];
}

function mergekaran1(lst) {
  const rs = [];
  const mkaran = new Set();
  let found = false, x = "";
  for (const s0 of lst.slice().reverse()) {
    let s = s0;
    if (/(.+)[ิุ]์/.test(s)) {
      if (s.length < 4) { found = true; x = s; continue; }
    } else if (/(.+)์/.test(s)) {
      if (s.length < 4) { found = true; x = s; continue; }
    }
    if (found) {
      for (const ph of pron(s).slice()) {
        const key = K(s + x, ph);
        if (!mkaran.has(key)) { pron(s + x).push(ph); mkaran.add(key); }
      }
      s += x;
      rs.push(s);
      found = false;
    } else rs.push(s);
  }
  return rs.reverse();
}

function probWb(w, pw1, pw2) {
  let p3 = 0, p2 = 0, p1 = 0;
  if (get(TriCount, K(pw2, pw1, w)) > 0) p3 = get(TriCount, K(pw2, pw1, w)) / (get(BiCount, K(pw2, pw1)) + get(BiType, K(pw2, pw1)));
  if (get(BiCount, K(pw1, w)) > 0) p2 = get(BiCount, K(pw1, w)) / (get(Count, pw1) + get(Type, pw1));
  if (get(Count, w) > 0) p1 = get(Count, w) / (TotalWord + TotalLex);
  const p = 0.8 * p3 + 0.15 * p2 + 0.04 * p1 + 1.0 / ((TotalWord + TotalLex) ** 2);
  return Math.log(p);
}

function probTrisyl(syls) {
  const cache = new Map();
  let pw2 = SegSep, pw1 = SegSep, prob = 1.0;
  for (const w of syls) {
    const k = K(w, pw1, pw2);
    if (!cache.has(k)) cache.set(k, probWb(w, pw1, pw2));
    prob += cache.get(k);
    pw2 = pw1;
    pw1 = w;
  }
  return prob;
}

function cloneChart(c) { const n = new Map(); for (const [i, row] of c) n.set(i, new Map(row)); return n; }
const row = (c, i) => { if (!c.has(i)) c.set(i, new Map()); return c.get(i); };

function sylparse(input) {
  PRONUN = new Map();
  let schart = new Map();
  const probEnd = new Map();
  const end = input.length;
  for (const [re, phones, groups] of PRON) {
    for (let i = 0; i < end; i++) {
      re.lastIndex = i;
      const m = re.exec(input);
      if (!m) continue;
      if (groups >= 3) charmatch = m[1] + " " + m[2] + " " + m[3];
      else if (groups === 2) charmatch = m[1] + " " + m[2];
      else if (groups === 1) charmatch = m[1];
      else pron(m[0]).push(...phones);
      const k = i + m[0].length;
      row(schart, i).set(k, [m[0]]);
      let keymatch = m[0];
      for (const pronF of phones) {
        const codematch = pronF.replace(/[^AKYDZCRX]/g, "");
        if (!codematch) continue;
        let phone = replaceSnd(pronF, codematch, charmatch);
        if (notExceptionSyl(codematch, charmatch, keymatch, phone)) {
          const r = toneAssign(keymatch, phone, codematch, charmatch);
          if (!r) throw new Error("tltk ToneAssign returned None");
          let tone;
          [phone, tone] = r;
          if (tone < "5") phone = phone.split("8").join(tone);
          [keymatch, phone] = transformSyl(keymatch, phone);
        }
        const key = row(schart, i).get(k).join("");
        pron(key).push(phone);
        if (/^ทร/.test(keymatch) && /^thr/.test(phone)) {
          phone = phone.replace(/thr/g, "s");
          pron(key).push(phone);
        }
        probEnd.set(K(i, k), probTrisyl(row(schart, i).get(k)));
      }
    }
  }
  for (let j = 0; j < end; j++) {
    const schartx = cloneChart(schart);
    if (row(schart, 0).has(j)) {
      const s1 = schart.get(0).get(j);
      for (const [k, s2] of row(schart, j)) {
        const tmp = mergekaran1(s1.concat(s2));
        if (!schart.get(0).has(k)) {
          row(schartx, 0).set(k, tmp);
          probEnd.set(K(0, k), probTrisyl(tmp));
        } else {
          const p = probTrisyl(tmp);
          if (p > get(probEnd, K(0, k))) { row(schartx, 0).set(k, tmp); probEnd.set(K(0, k), p); }
        }
      }
    }
    schart = schartx;
  }
  if (row(schart, 0).has(end)) return schart.get(0).get(end).join(SylSep);
  return "<Fail>" + input + "</Fail>";
}

// ------------------------------------------------------------------ word parse
function computeColloc(w1, w2) {
  if (get(BiCount, K(w1, w2)) < 1 || get(Count, w1) < 1 || get(Count, w2) < 1) {
    add(BiCount, K(w1, w2), 1);
    add(Count, w1, 1);
    add(Count, w2, 1);
    TotalWord += 2;
  }
  const mi = (get(BiCount, K(w1, w2)) * TotalWord) / (get(Count, w1) * get(Count, w2));
  return Math.abs(Math.log(mi) / Math.log(2));
}

function chartParse(chart, colloc, endOfSent) {
  for (let j = 0; j < endOfSent; j++) {
    const chartx = cloneChart(chart);
    if (row(chart, 0).has(j)) {
      const s1 = chart.get(0).get(j);
      for (const [k, s2] of row(chart, j)) {
        const sum = get(colloc, K(0, j)) + get(colloc, K(j, k));
        if (!chart.get(0).has(k)) {
          row(chartx, 0).set(k, s1.concat(s2));
          colloc.set(K(0, k), sum);
        } else if (sum > get(colloc, K(0, k))) {
          colloc.set(K(0, k), sum);
          row(chartx, 0).set(k, s1.concat(s2));
        }
      }
    }
    chart = chartx;
  }
  return row(chart, 0).has(endOfSent) ? chart : null;
}

function probPhone(p, pw, w, nw) {
  let p3 = 0, p2 = 0, p1 = 0, p0 = 0;
  if (get(PhSTrigram, K(pw, w, nw, p)) > 0) p3 = (1 + Math.log(get(PhSTrigram, K(pw, w, nw, p)))) / (1 + Math.log(get(FrmSTrigram, K(pw, w, nw))));
  if (get(PhSBigram, K(pw, w, p)) > 0) p2 = (1 + Math.log(get(PhSBigram, K(pw, w, p)))) / (1 + Math.log(get(FrmSBigram, K(pw, w)))) * 0.25;
  if (get(PhSBigram, K(w, nw, p)) > 0) p2 = p2 + (1 + Math.log(get(PhSBigram, K(w, nw, p)))) / (1 + Math.log(get(FrmSBigram, K(w, nw)))) * 0.75;
  if (get(PhSUnigram, K(w, p)) > 0) p1 = (1 + Math.log(get(PhSUnigram, K(w, p)))) / (1 + Math.log(get(FrmSUnigram, w)));
  const absW = w.replace(/[่้๊๋]/g, "").replace(/[ก-ฮ]/g, "C");
  const absP = p.replace(/[0-9]/g, "").replace(/[^aeio@OuxU]/g, "C");
  if (get(AbsUnigram, K(absW, absP)) > 0) p0 = (1 + Math.log(get(AbsUnigram, K(absW, absP)))) / (1 + Math.log(get(AbsFrmSUnigram, absW)));
  return 0.8 * p3 + 0.16 * p2 + 0.03 * p1 + 0.00001 * p0 + 0.00000000001;
}

function selectPhones(slst0) {
  const slst = ["|", ...slst0, "|"];
  const out = [];
  for (let i = 1; i < slst.length - 1; i++) {
    const cands = pron(slst[i]);
    if (cands.length === 1) { out.push(cands[0]); continue; }
    let outp = "", prmax = 0;
    for (const p of cands) {
      const pr = probPhone(p, slst[i - 1], slst[i], slst[i + 1]);
      if (pr > prmax) { prmax = pr; outp = p; }
      else if (pr === prmax && /'/.test(p) && p.length > outp.length) { prmax = pr; outp = p; }
    }
    out.push(outp);
  }
  return out.join("~");
}

const MAIYAMOK_FIND = /(<tr\/>|\|)([?a-zENOU0-9~'@^]+?)[|~]ๆ/g;

function wordparse(input) {
  const part = input.split(SegSep);
  for (const inx of part) {
    const syl = inx.split(SylSep);
    const n = syl.length;
    let chart = new Map();
    const colloc = new Map();
    for (let i = 0; i < n; i++) row(chart, i).set(i + 1, [syl[i]]);
    for (let i = 0; i < n; i++) {
      for (let j = i; j <= n; j++) {
        const wrd = syl.slice(i, j).join("");
        if (TDICT.has(wrd)) {
          row(chart, i).set(j, [syl.slice(i, j).join("~")]);
          if (j > i + 1) {
            let st = 0;
            for (let ii = i; ii < j - 1; ii++) st += computeColloc(syl[ii], syl[ii + 1]);
            colloc.set(K(i, j), st);
          } else colloc.set(K(i, j), 0);
        }
      }
    }
    chart = chartParse(chart, colloc, n);
    if (chart) {
      const words = chart.get(0).get(n);
      let outx = words.join(WordSep).split("~ๆ").join("|ๆ") + "<tr/>";
      outx += words.map((wx) => selectPhones(wx.split(SylSep))).join(WordSep);
      return outx.replace(MAIYAMOK_FIND, "$1$2" + WordSep + "$2");
    }
    return "<Fail>" + input + "</Fail>";
  }
  return "";
}

function g2p(input) {
  let output = "";
  input = preprocess(input);
  for (const s of input.split(SegSep)) {
    for (const inp of s.split(SSegSep)) {
      if (inp === "") continue;
      const out = /^[^ก-์]+/.test(inp) ? inp + "<tr/>" + inp : wordparse(sylparse(inp));
      output = output + out + WordSep;
    }
    output = output + "<s/>";
  }
  return output;
}

// ------------------------------------------------------------------ FastThaiG2P fallback.py
const TONE = { "0": "˧", "1": "˨˩", "2": "˥˩", "3": "˦˥", "4": "˩˩˦" };
const CONS = [["kh", "kʰ"], ["ph", "pʰ"], ["th", "tʰ"], ["ch", "t͡ɕʰ"], ["c", "t͡ɕ"], ["N", "ŋ"], ["?", "ʔ"]];
const VOW = [["UUa", "ɯa̯"], ["Ua", "ɯa̯"], ["iia", "ia̯"], ["ia", "ia̯"], ["uua", "ua̯"], ["ua", "ua̯"], ["aa", "aː"], ["ii", "iː"],
  ["uu", "uː"], ["xx", "ɛː"], ["ee", "eː"], ["oo", "oː"], ["OO", "ɔː"], ["@@", "ɤː"], ["UU", "ɯː"], ["a", "a"], ["i", "i"],
  ["u", "u"], ["x", "ɛ"], ["e", "e"], ["o", "o"], ["O", "ɔ"], ["@", "ɤ"], ["U", "ɯ"]];
const VOWEL_CHARS = new Set([..."aeiouɔɛɯɤː̯"]);

function tltkSylToIpa(syl) {
  const lastC = syl[syl.length - 1];
  const toneDigit = syl && "01234".includes(lastC) ? lastC : "0";
  if (syl && "01234".includes(lastC)) syl = syl.slice(0, -1);
  let r = syl;
  for (const [a, b] of CONS) r = r.split(a).join(b);
  for (const [a, b] of VOW) r = r.split(a).join(b);
  if (r && "ktp".includes(r[r.length - 1])) {
    if ([...r.slice(0, -1)].some((c) => VOWEL_CHARS.has(c))) r = r + "̚";
  }
  return r + TONE[toneDigit];
}

const TLTK_PHON = /<tr\/>(.+?)\|<s\/>/;
export function fallbackThai(word) {
  const result = g2p(word);
  const m = TLTK_PHON.exec(result);
  if (!m) return word;
  const syls = [];
  for (const part of m[1].split(/[|~^]/)) {
    for (let sp of part.split("'")) {
      sp = sp.trim();
      if (sp) syls.push(tltkSylToIpa(sp));
    }
  }
  return syls.length ? "/" + syls.join(".") + "/" : word;
}
