// Rangsiman TTS in the browser (CC0). Runs in a Web Worker:
//   Thai text -> Pyodide (normalize + PyThaiTTS FastThaiG2P) -> phoneme carrier strings
//   -> onnxruntime-web (duration predictor, text encoder, flow-matching steps, vocoder) -> 44.1 kHz audio.
// The model files are fetched once from Hugging Face and kept in the Cache API under MODEL_VERSION;
// bump MODEL_VERSION whenever the files on the Hub change so returning visitors download them again.

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const REPO = "https://huggingface.co/thasaladev/rangsiman-tts/resolve/";
const REVISION = "main";
const MODEL_VERSION = "v1.0-web1";
const CACHE = "rangsiman-tts-" + MODEL_VERSION;
const MODELS = ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"];
// weight-only int8 vector estimator: ~2x faster in WebAssembly than the dynamic-int8 one, same accuracy
const FILE = (m) => (m === "vector_estimator" ? "onnx_web/vector_estimator.onnx" : `onnx/${m}.onnx`);
const PY_FILES = ["web_g2p.py", "rangsiman_g2p.py", "thai_frontend.py", "rangsiman_phonemes.json"];

import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
ort.env.wasm.wasmPaths = ORT;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let py = null, sess = {}, cfg = null, indexer = null, BASE = REPO + REVISION;
const styles = {};
const post = (type, data = {}, transfer = []) => self.postMessage({ type, ...data }, transfer);

async function cachedFetch(url, label, kind = "arrayBuffer") {
  const cache = await caches.open(CACHE).catch(() => null);
  let res = cache && (await cache.match(url));
  if (!res) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${r.status} ${url}`);
    const total = +r.headers.get("content-length") || 0;
    const reader = r.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      post("progress", { label, got, total });
    }
    const blob = new Blob(chunks);
    res = new Response(blob);
    if (cache) await cache.put(url, new Response(blob)).catch(() => {});
  }
  return res[kind]();
}

async function init(modelBase) {
  if (modelBase) BASE = modelBase; // local testing only
  const t0 = performance.now();
  post("status", { key: "py" });
  py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["micropip", "numpy", "tzdata"]);
  post("status", { key: "pkgs" });
  // pythaitts lists onnxruntime etc. for its own TTS models; the G2P only needs pythainlp
  await py.runPythonAsync(`
import micropip
await micropip.install("pythainlp==5.4.1")
await micropip.install("pythaitts==1.0.0", deps=False)
`);
  py.FS.mkdirTree("/rangsiman");
  for (const f of PY_FILES) {
    const txt = await (await fetch("py/" + f)).text();
    py.FS.writeFile("/rangsiman/" + f, txt);
  }
  py.runPython("import sys; sys.path.insert(0, '/rangsiman'); import web_g2p; web_g2p.warm_up()");
  post("status", { key: "model" });
  cfg = await cachedFetch(BASE + "/onnx/tts.json", "tts.json", "json");
  indexer = await cachedFetch(BASE + "/onnx/unicode_indexer.json", "indexer", "json");
  for (const m of MODELS) {
    const buf = await cachedFetch(BASE + "/" + FILE(m), m);
    sess[m] = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ["wasm"] });
  }
  post("ready", { seconds: (performance.now() - t0) / 1000, threads: ort.env.wasm.numThreads, isolated: self.crossOriginIsolated });
}

async function style(name) {
  if (!styles[name]) {
    const j = await cachedFetch(BASE + `/voice_styles/${name}.json`, name, "json");
    const t = (o) => new ort.Tensor("float32", Float32Array.from(o.data.flat(Infinity)), o.dims);
    styles[name] = { ttl: t(j.style_ttl), dp: t(j.style_dp) };
  }
  return styles[name];
}

// supertonic.core.UnicodeProcessor for carrier strings: NFKD, collapse spaces, end with ".", wrap <na>..</na>
function textIds(s) {
  let t = s.normalize("NFKD").replace(/\s+/g, " ").trim();
  if (!/[.!?;:,'"')\]}…。」』】〉》›»]$/.test(t)) t += ".";
  t = `<na>${t}</na>`;
  const ids = new BigInt64Array(t.length);
  for (let i = 0; i < t.length; i++) ids[i] = BigInt(indexer[t.charCodeAt(i)]);
  return ids;
}

function randn(n) {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = 1 - Math.random(), v = Math.random();
    const r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

const T = { dp: 0, te: 0, ve: 0, voc: 0 };
const tick = (k, t) => { T[k] += performance.now() - t; return performance.now(); };
async function synth(phrase, st, steps, speed) {
  let t = performance.now();
  const ids = textIds(phrase);
  const L = ids.length;
  const textIdsT = new ort.Tensor("int64", ids, [1, L]);
  const textMask = new ort.Tensor("float32", new Float32Array(L).fill(1), [1, 1, L]);
  const dp = await sess.duration_predictor.run({ text_ids: textIdsT, style_dp: st.dp, text_mask: textMask });
  const dur = dp[sess.duration_predictor.outputNames[0]].data[0] / speed;
  t = tick("dp", t);
  const te = await sess.text_encoder.run({ text_ids: textIdsT, style_ttl: st.ttl, text_mask: textMask });
  const textEmb = te[sess.text_encoder.outputNames[0]];
  t = tick("te", t);
  const sr = cfg.ae.sample_rate, chunk = cfg.ae.base_chunk_size * cfg.ttl.chunk_compress_factor;
  const dim = cfg.ttl.latent_dim * cfg.ttl.chunk_compress_factor;
  const T = Math.max(1, Math.ceil((dur * sr) / chunk));
  let xt = new ort.Tensor("float32", randn(dim * T), [1, dim, T]);
  const latentMask = new ort.Tensor("float32", new Float32Array(T).fill(1), [1, 1, T]);
  const total = new ort.Tensor("float32", Float32Array.of(steps), [1]);
  for (let k = 0; k < steps; k++) {
    const out = await sess.vector_estimator.run({
      noisy_latent: xt, text_emb: textEmb, style_ttl: st.ttl, text_mask: textMask,
      latent_mask: latentMask, current_step: new ort.Tensor("float32", Float32Array.of(k), [1]), total_step: total,
    });
    xt = out[sess.vector_estimator.outputNames[0]];
  }
  t = tick("ve", t);
  const voc = await sess.vocoder.run({ latent: xt });
  tick("voc", t);
  return voc[sess.vocoder.outputNames[0]].data;
}

async function speak({ id, text, voice, speed, steps }) {
  const t0 = performance.now();
  for (const k in T) T[k] = 0;
  const phrases = py.globals.get("web_g2p").phonemes(text).toJs();
  const tG2p = performance.now();
  const st = await style(voice);
  const sr = cfg.ae.sample_rate, gap = Math.round(0.3 * sr);
  const parts = [];
  for (const p of phrases) parts.push(await synth(p, st, steps, speed));
  const n = parts.reduce((a, w) => a + w.length, 0) + gap * Math.max(0, parts.length - 1);
  const wav = new Float32Array(n);
  let o = 0;
  parts.forEach((w, i) => { if (i) o += gap; wav.set(w, o); o += w.length; });
  post("audio", { id, wav, sr, phrases: phrases.length,
    g2p: (tG2p - t0) / 1000, timing: Object.fromEntries(Object.entries(T).map(([k, v]) => [k, v / 1000])), total: (performance.now() - t0) / 1000 }, [wav.buffer]);
}

self.onmessage = async (e) => {
  try {
    if (e.data.type === "init") await init(e.data.modelBase);
    else if (e.data.type === "speak") await speak(e.data);
  } catch (err) {
    console.error(err);
    const lines = String(err && err.message || err).trim().split("\n");
    post("error", { message: lines[lines.length - 1], id: e.data.id });
  }
};
