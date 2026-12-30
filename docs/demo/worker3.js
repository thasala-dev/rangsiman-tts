// Rangsiman TTS 3 in the browser (CC0). Runs in a Web Worker:
//   Thai text -> g2p/ (JavaScript port of the Python front end) -> token ids -> onnxruntime-web -> 24 kHz audio.
// The model is fetched once from Hugging Face and kept in the Cache API under MODEL_VERSION;
// bump MODEL_VERSION whenever the files on the Hub change so returning visitors download them again.

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const REPO = "https://huggingface.co/thasaladev/rangsiman-tts/resolve/";
const REVISION = "v3.0-preview"; // a tag on the Hub, so the files match MODEL_VERSION
const MODEL_VERSION = "v3.0-preview-web1";
const CACHE = "rangsiman-tts-" + MODEL_VERSION;
const ENGINE = ORT + "ort-wasm-simd-threaded.wasm";
const ENGINE_CACHE = "rangsiman-tts-ort-1.31.1";
// G2P data served with the site (docs/demo/g2p/data); bump when tools/export_web_g2p.py output changes
const G2P_VERSION = "g2p2";
const G2P_CACHE = "rangsiman-tts-" + G2P_VERSION;
const MAX_TOKENS = 400;

import { initG2P, parts, convert, ipaUnits } from "./g2p/g2p.js?v=2"; // bump ?v= here and on worker3.js (demo.js) when the code changes
import { initFix, readThai, wordsIpa } from "./g2p/fix.js?v=1";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
ort.env.wasm.wasmPaths = ORT;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let session = null, cfg = null, vocab = null, voices = null, BASE = REPO + REVISION;
const post = (type, data = {}, transfer = []) => self.postMessage({ type, ...data }, transfer);

// Download into the Cache API without keeping the file in memory; read() takes it back out.
// Returns the Blob only when the Cache API is unavailable.
async function download(url, label, cacheName = CACHE) {
  const cache = await caches.open(cacheName).catch(() => null);
  const hit = cache && (await cache.match(url));
  if (hit) {
    const n = +hit.headers.get("x-size") || (await hit.blob()).size;
    post("progress", { label, got: n, total: n });
    return null;
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  const reader = r.body.getReader(), chunks = [];
  const total = +r.headers.get("content-length") || 0;
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    post("progress", { label, got, total });
  }
  const blob = new Blob(chunks);
  const ok = cache && (await cache.put(url, new Response(blob, { headers: { "x-size": String(blob.size) } })).then(() => true, () => false));
  return ok ? null : blob;
}
const read = async (url, kept, cacheName = CACHE) => kept || (await (await caches.open(cacheName)).match(url)).blob();
const text = async (url, label, cacheName) => (await read(url, await download(url, label, cacheName), cacheName)).text();

async function init(modelBase) {
  if (modelBase) BASE = modelBase; // local testing only
  const t0 = performance.now();
  for (const k of await caches.keys().catch(() => [])) { // drop older G2P data and model versions
    const old = (k.startsWith("rangsiman-tts-g2p") && k !== G2P_CACHE) || (/^rangsiman-tts-v\d/.test(k) && k !== CACHE);
    if (old) await caches.delete(k).catch(() => {});
  }
  let done = 0;
  const G2P_FILES = 9; // files initG2P asks for, and th_fix.json
  post("status", { key: "g2p", done, total: G2P_FILES });
  const g2pFile = async (name) => {
    const url = new URL("g2p/data/" + (name === "carriers" ? "rangsiman_phonemes.json" : name), import.meta.url).href;
    const t = await text(url, "g2p-file", G2P_CACHE);
    post("status", { key: "g2p", done: ++done, total: G2P_FILES });
    return t;
  };
  const [fix] = await Promise.all([g2pFile("th_fix.json"), initG2P(g2pFile)]);
  initFix(JSON.parse(fix), parts());
  convert("สวัสดี");
  post("status", { key: "model" });
  [cfg, vocab, voices] = (await Promise.all(["config.json", "tokens.json", "voices.json"].map((f) => text(`${BASE}/${f}`, f)))).map((s) => JSON.parse(s));
  const model = `${BASE}/onnx/model.onnx`;
  const keptEngine = await download(ENGINE, "engine", ENGINE_CACHE);
  const keptModel = await download(model, "model");
  post("status", { key: "prep", done: 0, total: 2 });
  ort.env.wasm.wasmBinary = await (await read(ENGINE, keptEngine, ENGINE_CACHE)).arrayBuffer();
  post("status", { key: "prep", done: 1, total: 2, part: "model" });
  session = await ort.InferenceSession.create(new Uint8Array(await (await read(model, keptModel)).arrayBuffer()),
    { executionProviders: ["wasm"], extra: { session: { disable_quant_qdq: "1" } } });
  ort.env.wasm.wasmBinary = undefined;
  post("status", { key: "prep", done: 2, total: 2 });
  post("ready", { seconds: (performance.now() - t0) / 1000, threads: ort.env.wasm.numThreads, isolated: self.crossOriginIsolated });
}

const TONES = new Set(["˧", "˨˩", "˥˩", "˦˥", "˩˩˦"]);
const VOWEL = /^[aiueoɛɔɯɤ]/;
const PAUSE = " ,.!?";

// The three functions below mirror rangsiman_tts.py; tools/check_web_v3.py compares them.
export function thaiPhrases(s, maxChars = 150) {
  const out = [], len = (x) => [...x].length;
  for (const line of s.split(/\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/)) {
    // full stops are looked at after readThai(): the dots of พ.ศ. and 3.5 are not ends of sentences
    for (const part of line.split(/[,;:]\s+|\s{2,}(?![\sๆ])|[。…]+/).flatMap((c) => readThai(c).split(/[.!?]+/))) {
      let cur = "";
      for (const w of part.split(/\s+/).filter(Boolean)) {
        if (cur && len(cur) + 1 + len(w) > maxChars) { out.push(cur); cur = w; }
        else cur = cur ? `${cur} ${w}` : w;
      }
      if (cur) out.push(cur);
    }
  }
  return out;
}

// s: a phrase of thaiPhrases, so already through readThai()
export function tokenWords(s, V) {
  const out = [], pause = new Set([...PAUSE].map((p) => V[p]));
  for (const part of s.match(/[^\s,.!?]+|[\s,.!?]+/g) || []) {
    if (/^[\s,.!?]/.test(part)) {
      const p = [...part].find((c) => "?!.,".includes(c)) || " ";
      if (out.length && !pause.has(out[out.length - 1][0])) out.push([V[p]]);
      else if (out.length && p !== " ") out[out.length - 1] = [V[p]];
      continue;
    }
    for (const units of wordsIpa(part).flatMap(ipaUnits)) {
      let w = [], last = -1;
      for (const u of units) { // a tone belongs to the vowel before it
        if (TONES.has(u)) { if (last >= 0) { w[last] += u; last = -1; } }
        else { if (VOWEL.test(u)) last = w.length; w.push(u); }
      }
      if (!w.some((u) => VOWEL.test(u))) continue;
      out.push(w.map((u) => V[u] ?? V[u + "˧"]));
    }
  }
  while (out.length && out[out.length - 1].length === 1 && out[out.length - 1][0] === V[" "]) out.pop();
  return out;
}

export function phraseIds(s, V) {
  const out = [];
  for (const p of thaiPhrases(s)) {
    let ids = [];
    for (const w of tokenWords(p, V)) {
      if (ids.length + w.length > MAX_TOKENS) { out.push(ids); ids = []; } // a very long phrase without spaces
      ids.push(...w);
    }
    if (ids.length) out.push(ids);
  }
  return out;
}

async function speak({ id, text: s, voice, speed }) {
  const t0 = performance.now();
  const phrases = phraseIds(s, vocab), tG2p = performance.now();
  const style = new ort.Tensor("float32", Float32Array.from(voices[voice].style), [1, 256]);
  const sr = cfg.sample_rate, gap = Math.round(0.2 * sr), parts = [];
  for (const ids of phrases) {
    const input = BigInt64Array.from([0, ...ids, 0], BigInt);
    const out = await session.run({ input_ids: new ort.Tensor("int64", input, [1, input.length]), style,
      speed: new ort.Tensor("float32", Float32Array.of(speed * cfg.pace), [1]) }, ["waveform"]);
    parts.push(out.waveform.data);
  }
  const wav = new Float32Array(parts.reduce((a, w) => a + w.length, 0) + gap * Math.max(0, parts.length - 1));
  let o = 0;
  parts.forEach((w, i) => { if (i) o += gap; wav.set(w, o); o += w.length; });
  post("audio", { id, wav, sr, phrases: phrases.length, g2p: (tG2p - t0) / 1000, total: (performance.now() - t0) / 1000 }, [wav.buffer]);
}

self.onmessage = async (e) => {
  try {
    if (e.data.type === "init") await init(e.data.modelBase);
    else if (e.data.type === "speak") await speak(e.data);
    else if (e.data.type === "ids") post("ids", { ids: e.data.texts.map((s) => phraseIds(s, vocab)) }); // parity test
  } catch (err) {
    console.error(err);
    const lines = String((err && err.message) || err).trim().split("\n");
    post("error", { message: lines[lines.length - 1], id: e.data.id });
  }
};
