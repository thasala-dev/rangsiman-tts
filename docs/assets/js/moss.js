// RTS-02 Rangsiman MOSS TTS: pre-rendered sample player (language, sentence, voice). CC0.
(() => {
  const $ = id => document.getElementById(id);
  const SITE = new URL('../../', document.currentScript.src);
  const BASE = new URL('moss/samples/v0.3/', SITE);
  const VOICES = [
    { id: 'rin', th: 'ริน', side: 'a', style: 'soft, calm' },
    { id: 'mint', th: 'มินต์', side: 'a', style: 'bright presenter' },
    { id: 'kanya', th: 'กัญญา', side: 'a', style: 'mature, warm' },
    { id: 'kawin', th: 'กวิน', side: 'b', style: 'warm' },
    { id: 'korn', th: 'กร', side: 'b', style: 'young, upbeat' },
    { id: 'phupha', th: 'ภูผา', side: 'b', style: 'deep newsreader' },
  ];
  const LANGS = [
    { key: 'th', label: 'ไทย · Thai', match: id => id.startsWith('th_') },
    { key: 'en', label: 'English', match: id => id.startsWith('en_') },
    { key: 'ar', label: 'العربية · Arabic', match: id => id.startsWith('ar_'), lang: 'ar' },
    { key: 'mix', label: 'ไทยปนภาษาอื่น · Mixed', match: id => id.startsWith('mix_') },
  ];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
  const audio = $('moss-audio'), status = $('moss-status'), now = $('moss-now');
  const reel = window.RangsimanReel([...document.querySelectorAll('.deck .reel')]);
  let items = [];

  // voices: the A/B tracklist used across the family
  const n = { a: 0, b: 0 };
  VOICES.forEach((v, i) => {
    n[v.side] += 1;
    $('side-' + v.side).insertAdjacentHTML('beforeend',
      `<div class="track"><input type="radio" name="voice" id="v-${v.id}" value="${v.id}"${v.id === 'kawin' ? ' checked' : ''}>` +
      `<label for="v-${v.id}"><span class="no">${v.side.toUpperCase()}${n[v.side]}</span><span>${v.th} <span class="en">${v.id}</span></span><span class="en">${i}</span></label></div>`);
  });
  LANGS.forEach((l, i) => $('moss-langs').insertAdjacentHTML('beforeend',
    `<span class="pill"><input type="radio" name="lang" id="l-${l.key}" value="${l.key}"${i === 0 ? ' checked' : ''}><label for="l-${l.key}">${esc(l.label)}</label></span>`));

  const val = name => document.querySelector(`input[name="${name}"]:checked`)?.value;
  function lines() {
    const l = LANGS.find(x => x.key === val('lang'));
    const seen = new Map();
    items.filter(it => l.match(it.id)).forEach(it => seen.has(it.id) || seen.set(it.id, it));
    const box = $('moss-lines');
    box.querySelectorAll('.line-card').forEach(e => e.remove());
    [...seen.values()].forEach((it, i) => box.insertAdjacentHTML('beforeend',
      `<div class="line-card"><input type="radio" name="line" id="s-${it.id}" value="${it.id}"${i === 0 ? ' checked' : ''}>` +
      `<label for="s-${it.id}"><span class="no">${String(i + 1).padStart(2, '0')}</span><span${it.lang === 'ar' ? ' lang="ar" dir="rtl"' : ''}>${esc(it.text)}</span></label></div>`));
  }

  function setPlaying(on) {
    $('moss-play-icon').setAttribute('d', on ? 'M7 5h3.5v14H7zM13.5 5H17v14h-3.5z' : 'M8 5.5v13l10.5-6.5z');
    $('moss-play-label').textContent = on ? 'หยุด · Pause' : 'เล่น · Play';
    reel.set(on ? 1 : 0);
  }
  function pick() { return items.find(it => it.id === val('line') && it.voice === val('voice')); }
  function play() {
    const it = pick();
    if (!it) return;
    const src = new URL(it.file, BASE).href;
    if (audio.src === src && !audio.paused) { audio.pause(); return; }
    if (audio.src !== src) audio.src = src;
    audio.play().catch(() => { now.textContent = 'เล่นไฟล์ไม่ได้ · Could not play this sample.'; });
    const v = VOICES.find(x => x.id === it.voice);
    now.textContent = `${v.th} ${v.id} · ${it.seconds.toFixed(1)} s`;
  }
  audio.addEventListener('play', () => setPlaying(true));
  audio.addEventListener('pause', () => setPlaying(false));
  audio.addEventListener('ended', () => setPlaying(false));
  $('moss-ui').addEventListener('submit', e => { e.preventDefault(); play(); });
  $('moss-ui').addEventListener('change', e => {
    if (e.target.name === 'lang') lines();
    if (!audio.paused) { audio.pause(); play(); } // switching voice or line while playing plays the new pick
  });

  fetch(new URL('index.json', BASE)).then(r => r.json()).then(d => { items = d.items; lines(); })
    .catch(() => { status.textContent = 'โหลดรายการเสียงไม่ได้ · Could not load the samples. Listen on Hugging Face instead.'; status.classList.add('err'); });

  // copy the install snippet
  const copy = document.querySelector('[data-copy-target]');
  copy?.addEventListener('click', async () => {
    const label = copy.textContent;
    try { await navigator.clipboard.writeText(document.querySelector('.code code').textContent); copy.textContent = 'คัดลอกแล้ว · Copied'; }
    catch (e) { copy.textContent = 'คัดลอกไม่ได้ · Copy failed'; }
    setTimeout(() => (copy.textContent = label), 1400);
  });
})();
