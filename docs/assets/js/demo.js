// In-browser demo UI for Rangsiman TTS. The work happens in demo/worker.js.
// Paths resolve from the site root (two levels above this script), so the page can live in any folder.
const SITE = new URL("../../", document.currentScript.src);
(() => {
  const $ = (id) => document.getElementById(id);
  if (!$("demo-ui")) return;
  const VOICES = [["mali", "มะลิ", "หญิง"], ["fah", "ฟ้า", "หญิง"], ["dao", "ดาว", "หญิง"], ["pim", "พิม", "หญิง"],
    ["nam", "น้ำ", "หญิง"], ["fahsai", "ฟ้าใส", "หญิง"], ["tawan", "ตะวัน", "ชาย"], ["khun", "คุณ", "ชาย"],
    ["krit", "กฤต", "ชาย"], ["nont", "นนท์", "ชาย"], ["chai", "ชัย", "ชาย"], ["tawannoi", "ตะวันน้อย", "ชาย"]];
  const EXAMPLES = ["สวัสดีครับ ยินดีต้อนรับ นี่คือระบบแปลงข้อความเป็นเสียงพูดภาษาไทย",
    "วันนี้อากาศดีมาก เหมาะกับการออกไปเดินเล่นที่สวนสาธารณะ",
    "ราคาสินค้าทั้งหมด 1,250 บาท จัดส่งภายใน 3 วันทำการ",
    "ขอบคุณที่ใช้บริการ กรุณารอสักครู่ เจ้าหน้าที่จะติดต่อกลับโดยเร็วที่สุด",
    "ป้าขายข้าวมันไก่อยู่ที่ตลาด ขายดีทุกวัน"];
  // loading runs in three steps; each shows its own progress, the bar shows the whole
  const STEPS = { g2p: [1, "โหลดพจนานุกรมคำอ่าน · Loading the pronunciation dictionary"],
    model: [2, "ดาวน์โหลดโมเดล · Downloading the model"],
    prep: [3, "เตรียมโมเดล · Preparing the model"] };
  const SPAN = { g2p: [0, 5], model: [5, 90], prep: [90, 100] }; // share of the bar per step
  let part = 0, partText = "";
  let worker = null, nextId = 0, busy = false, stage = "g2p", ready = false;
  $("demo-ui").classList.add("idle");
  const pending = {};
  const sizes = { engine: 14.85e6, duration_predictor: 1.3e6, text_encoder: 9.8e6, vector_estimator: 65.4e6, vocoder: 25.7e6 };
  const got = {};

  // voices as the cassette tracklist: side A female, side B male
  const perSide = { a: 0, b: 0 };
  VOICES.forEach(([n, th, g]) => {
    const side = g === "หญิง" ? "a" : "b", no = side.toUpperCase() + ++perSide[side];
    const d = document.createElement("div");
    d.className = "track";
    d.innerHTML = `<input type="radio" name="voice" id="v-${n}" value="${n}"${n === "fah" ? " checked" : ""}>` +
      `<label for="v-${n}"><span class="no">${no}</span><span lang="th">${th}</span><span class="en">${n}</span></label>`;
    $("side-" + side).append(d);
  });
  const voice = () => (document.querySelector('input[name="voice"]:checked') || {}).value || "fah";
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

  // tape reels: turn while something plays or is being made, with eased start and stop
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const spins = still ? [] : [...document.querySelectorAll(".reel")].map((r) => {
    const a = r.animate([{ transform: "rotate(0deg)" }, { transform: "rotate(-360deg)" }], { duration: 2400, iterations: Infinity });
    a.pause(); return a;
  });
  let rate = 0, target = 0, raf = 0;
  function reels(t) {
    target = t;
    if (raf || !spins.length) return;
    const step = () => {
      rate += (target - rate) * 0.08;
      if (Math.abs(target - rate) < 0.01) rate = target;
      spins.forEach((a) => { if (rate > 0) { a.playbackRate = rate; if (a.playState !== "running") a.play(); } else a.pause(); });
      raf = rate === target ? 0 : requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
  }
  const player = new Audio();
  let playing = null;
  player.addEventListener("play", () => reels(1));
  const stopped = () => { reels(busy ? 0.35 : 0); document.querySelectorAll(".clip .icon-btn.play").forEach((b) => setPlay(b, false)); playing = null; };
  player.addEventListener("pause", stopped);
  player.addEventListener("ended", stopped);
  const PLAY = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M8 5.5v13l10.5-6.5z" fill="currentColor"/></svg>';
  const PAUSE = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z" fill="currentColor"/></svg>';
  const SAVE = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M12 4v11m0 0l-4.5-4.5M12 15l4.5-4.5M5 19.5h14" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  function setPlay(b, on) { b.classList.toggle("on", on); b.innerHTML = on ? PAUSE : PLAY; b.setAttribute("aria-label", on ? "หยุด · Pause" : "เล่น · Play"); }
  function playClip(src, b) {
    if (playing === src && !player.paused) { player.pause(); return; }
    player.src = src; playing = src; player.play().catch(() => {});
    document.querySelectorAll(".clip .icon-btn.play").forEach((x) => setPlay(x, x === b));
  }

  const TOTAL = Object.values(sizes).reduce((a, b) => a + b, 0);
  function setBar() {
    if (stage === "model") {
      const b = Object.keys(sizes).reduce((a, k) => a + Math.min(got[k] || 0, sizes[k]), 0);
      part = b / TOTAL;
      partText = `${(b / 1e6).toFixed(0)} / ${(TOTAL / 1e6).toFixed(0)} MB`;
    }
    const [n, label] = STEPS[stage], [lo, hi] = SPAN[stage];
    const pct = Math.round(part * 100);
    $("demo-status").textContent = `ขั้นที่ ${n}/3 · Step ${n} of 3 — ${label} ${pct}%` + (partText ? ` (${partText})` : "");
    const all = lo + (hi - lo) * part;
    $("demo-bar").style.width = Math.min(100, all) + "%";
    $("demo-progress").setAttribute("aria-valuenow", Math.round(all));
  }

  function fail(message) {
    busy = false; $("demo-speak").disabled = false; $("demo-speak-label").textContent = "พูด · Speak"; reels(0);
    const msg = "เกิดข้อผิดพลาด · Error: " + message + " · ลองใหม่หรือโหลดหน้าใหม่ · Try again or reload the page.";
    const el = ready ? $("demo-info") : $("demo-status");
    el.textContent = msg; el.classList.add("err");
    if (!ready) { worker.terminate(); $("demo-progress").hidden = true; $("demo-load").hidden = false; }
  }

  function start() {
    $("demo-status").classList.remove("err");
    $("demo-load").hidden = true; $("demo-hint").hidden = true; reels(0.35);
    $("demo-progress").hidden = false;
    worker = new Worker(new URL("demo/worker.js?v=6", SITE), { type: "module" });
    worker.onmessage = ({ data: d }) => {
      if (d.type === "status") {
        stage = d.key;
        part = d.total ? d.done / d.total : 0;
        partText = d.total ? (stage === "g2p" ? `${d.done}/${d.total} ไฟล์ · files` : `${d.done}/${d.total}`) : "";
        setBar();
      } else if (d.type === "progress") {
        if (sizes[d.label]) { got[d.label] = d.got; if (stage === "model") setBar(); }
      } else if (d.type === "ready") {
        $("demo-progress").hidden = true; $("demo-speak").hidden = false; reels(0);
        ready = true; $("demo-ui").classList.remove("idle");
        $("demo-hint").innerHTML = "<kbd>Ctrl</kbd>/<kbd>⌘</kbd> + <kbd>Enter</kbd>"; $("demo-hint").hidden = false;
        $("demo-status").textContent = "พร้อมแล้ว พิมพ์ข้อความแล้วกดพูด · Ready. Type Thai text and press Speak.";
        try { localStorage.setItem("rangsiman-demo", "1"); } catch (e) {}
      } else if (d.type === "audio") show({ ...d, ...(pending[d.id] || { text: "", voiceName: voice() }) });
      else if (d.type === "error") fail(d.message);
    };
    // the worker itself can die (e.g. the browser runs out of memory); say so instead of waiting forever
    worker.onerror = (e) => { e.preventDefault && e.preventDefault(); fail(e.message || "the demo stopped (out of memory?)"); };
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

  let clipNo = 0;
  function show(d) {
    window.__lastTiming = { g2p: d.g2p, ...d.timing };
    busy = false; $("demo-speak").disabled = false; $("demo-speak-label").textContent = "พูด · Speak";
    const src = URL.createObjectURL(wavBlob(d.wav, d.sr));
    const secs = d.wav.length / d.sr;
    $("demo-info").classList.remove("err");
    $("demo-info").textContent = `เสียง ${secs.toFixed(1)} วินาที สร้างใน ${d.total.toFixed(1)} วินาที · ${secs.toFixed(1)} s of audio in ${d.total.toFixed(1)} s`;
    clipNo += 1;
    const li = document.createElement("li");
    li.className = "clip";
    li.innerHTML = `<span class="num">${String(clipNo).padStart(2, "0")}</span>` +
      `<button type="button" class="icon-btn play"></button><span class="txt"></span>` +
      `<span class="meta">${d.voiceName} · ${secs.toFixed(1)} s</span>` +
      `<a class="icon-btn" href="${src}" download="rangsiman-${d.voiceName}-${clipNo}.wav" aria-label="ดาวน์โหลด WAV · Download WAV">${SAVE}</a>`;
    li.querySelector(".txt").textContent = d.text;
    li.querySelector(".txt").title = d.text;
    const b = li.querySelector(".play");
    setPlay(b, false);
    b.onclick = () => playClip(src, b);
    $("demo-session").prepend(li);
    playClip(src, b);
  }

  $("demo-ui").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("demo-text").value.trim();
    if (!text || busy || !ready) return;
    busy = true; $("demo-speak").disabled = true; $("demo-speak-label").textContent = "กำลังสร้าง… · Working…";
    $("demo-info").textContent = ""; $("demo-info").classList.remove("err"); reels(0.35);
    pending[nextId + 1] = { text, voiceName: voice() };
    worker.postMessage({ type: "speak", id: ++nextId, text, voice: voice(),
      speed: +$("demo-speed").value, steps: +$("demo-steps").value });
  });
  $("demo-text").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $("demo-ui").requestSubmit(); }
  });
  // WebAssembly threads need cross-origin isolation; GitHub Pages cannot send the headers, so a tiny
  // service worker (coi-sw.js) adds them and the page reloads once. Browsers without COEP credentialless
  // (Safari) simply stay single-threaded.
  async function isolateThenStart() {
    if (!self.crossOriginIsolated && "serviceWorker" in navigator && !sessionStorage.getItem("coi-tried")) {
      try {
        sessionStorage.setItem("coi-tried", "1");
        localStorage.setItem("rangsiman-demo", "1");
        await navigator.serviceWorker.register(new URL("coi-sw.js", SITE));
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
