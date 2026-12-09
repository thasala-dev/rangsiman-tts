// In-browser demo UI for Rangsiman TTS. The work happens in demo/worker.js.
(() => {
  const $ = (id) => document.getElementById(id);
  const root = $("tts-demo");
  if (!root) return;
  const VOICES = [["mali", "มะลิ", "หญิง"], ["fah", "ฟ้า", "หญิง"], ["dao", "ดาว", "หญิง"], ["pim", "พิม", "หญิง"],
    ["nam", "น้ำ", "หญิง"], ["tawan", "ตะวัน", "ชาย"], ["khun", "คุณ", "ชาย"], ["krit", "กฤต", "ชาย"],
    ["nont", "นนท์", "ชาย"], ["chai", "ชัย", "ชาย"]];
  const EXAMPLES = ["สวัสดีครับ ยินดีต้อนรับสู่รังสิมันต์ ระบบแปลงข้อความเป็นเสียงพูดภาษาไทย",
    "วันนี้อากาศดีมาก เหมาะกับการออกไปเดินเล่นที่สวนสาธารณะ",
    "ราคาสินค้าทั้งหมด 1,250 บาท จัดส่งภายใน 3 วันทำการ",
    "ขอบคุณที่ใช้บริการ กรุณารอสักครู่ เจ้าหน้าที่จะติดต่อกลับโดยเร็วที่สุด",
    "ป้าขายข้าวมันไก่อยู่ที่ตลาด ขายดีทุกวัน"];
  const STATUS = { py: "กำลังโหลด Python ในเบราว์เซอร์ · Loading Python (Pyodide)…",
    pkgs: "กำลังติดตั้งตัวแปลงเสียงอ่าน · Installing PyThaiNLP + PyThaiTTS G2P…",
    model: "กำลังโหลดโมเดล · Loading the model…" };
  const WEIGHT = { py: 5, pkgs: 25, model: 30 };
  let worker = null, nextId = 0, busy = false, url = null, stage = "py";
  const done = { py: 0, pkgs: 0, model: 0 };
  const sizes = { duration_predictor: 1.3e6, text_encoder: 9.8e6, vector_estimator: 65.4e6, vocoder: 25.7e6 };
  const got = {};

  const sel = $("demo-voice");
  VOICES.forEach(([n, th, g]) => sel.add(new Option(`${th} · ${n} (${g})`, n)));
  sel.value = "fah";
  EXAMPLES.forEach((t) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = t.length > 28 ? t.slice(0, 28) + "…" : t; b.title = t;
    b.onclick = () => { $("demo-text").value = t; count(); };
    $("demo-examples").append(b);
  });
  const count = () => ($("demo-count").textContent = `${$("demo-text").value.length}/400`);
  $("demo-text").addEventListener("input", count); count();
  for (const k of ["speed", "steps"]) {
    const r = $("demo-" + k), o = $(`demo-${k}-v`);
    r.addEventListener("input", () => (o.textContent = k === "speed" ? (+r.value).toFixed(2) : r.value));
  }

  function setBar() {
    const m = Object.keys(sizes).reduce((a, k) => a + Math.min(got[k] || 0, sizes[k]), 0) / 121.8e6;
    const pct = stage === "py" ? 5 : stage === "pkgs" ? 30 : 40 + 60 * m;
    $("demo-bar").style.width = Math.min(100, pct) + "%";
  }

  function start() {
    $("demo-start").hidden = true;
    $("demo-progress").hidden = false;
    worker = new Worker("demo/worker.js", { type: "module" });
    worker.onmessage = ({ data: d }) => {
      if (d.type === "status") { stage = d.key; $("demo-status").textContent = STATUS[d.key]; setBar(); }
      else if (d.type === "progress") {
        if (sizes[d.label]) { got[d.label] = d.got; setBar();
          const mb = Object.values(got).reduce((a, b) => a + b, 0) / 1e6;
          $("demo-status").textContent = `${STATUS.model} ${mb.toFixed(0)} / 102 MB`; }
      } else if (d.type === "ready") {
        $("demo-progress").hidden = true; $("demo-ui").hidden = false;
        try { localStorage.setItem("rangsiman-demo", "1"); } catch (e) {}
      } else if (d.type === "audio") show(d);
      else if (d.type === "error") {
        busy = false; $("demo-speak").disabled = false;
        const msg = "เกิดข้อผิดพลาด · Error: " + d.message;
        if (!$("demo-ui").hidden) $("demo-info").textContent = msg; else $("demo-status").textContent = msg;
      }
    };
    const local = { local: "_local_model", web: "_local_web" }[new URLSearchParams(location.search).get("model")];
    worker.postMessage({ type: "init", modelBase: local ? new URL(local, location.href).href : null });
  }

  function wavBlob(x, sr) {
    const b = new ArrayBuffer(44 + x.length * 2), v = new DataView(b);
    const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
    w(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); w(8, "WAVEfmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    w(36, "data"); v.setUint32(40, x.length * 2, true);
    for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 32767, true);
    return new Blob([b], { type: "audio/wav" });
  }

  function show(d) {
    window.__lastTiming = { g2p: d.g2p, ...d.timing };
    busy = false; $("demo-speak").disabled = false; $("demo-speak").textContent = "พูด · Speak";
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(wavBlob(d.wav, d.sr));
    const a = $("demo-audio"); a.src = url; a.hidden = false; a.play().catch(() => {});
    const dl = $("demo-download"); dl.href = url; dl.hidden = false;
    const secs = d.wav.length / d.sr;
    $("demo-info").textContent = `เสียง ${secs.toFixed(1)} วินาที สร้างใน ${d.total.toFixed(1)} วินาที · ${secs.toFixed(1)} s audio in ${d.total.toFixed(1)} s`;
  }

  $("demo-ui").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("demo-text").value.trim();
    if (!text || busy) return;
    busy = true; $("demo-speak").disabled = true; $("demo-speak").textContent = "กำลังสร้าง… · Working…";
    $("demo-info").textContent = "";
    worker.postMessage({ type: "speak", id: ++nextId, text, voice: sel.value,
      speed: +$("demo-speed").value, steps: +$("demo-steps").value });
  });
  // WebAssembly threads need cross-origin isolation; GitHub Pages cannot send the headers, so a tiny
  // service worker (coi-sw.js) adds them and the page reloads once. Browsers without COEP credentialless
  // (Safari) simply stay single-threaded.
  async function isolateThenStart() {
    if (!self.crossOriginIsolated && "serviceWorker" in navigator && !sessionStorage.getItem("coi-tried")) {
      try {
        sessionStorage.setItem("coi-tried", "1");
        localStorage.setItem("rangsiman-demo", "1");
        await navigator.serviceWorker.register("coi-sw.js");
        await navigator.serviceWorker.ready;
        location.reload();
        return;
      } catch (e) { /* fall back to one thread */ }
    }
    start();
  }
  $("demo-load").addEventListener("click", isolateThenStart);
  // returning visitors: files are cached, start straight away
  try { if (localStorage.getItem("rangsiman-demo")) isolateThenStart(); } catch (e) {}
})();
