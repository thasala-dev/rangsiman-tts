// Rangsiman TTS project page. Data comes from assets/data/site.json (written by tools/build_site.py).
(() => {
  const SITE = new URL('../../', document.currentScript.src);
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  // spine nav: a menu on narrow screens
  const menu = $('.spine-menu'), nav = $('#spine-nav');
  menu.addEventListener('click', () => menu.setAttribute('aria-expanded', nav.classList.toggle('open')));
  $$('a', nav).forEach(a => a.addEventListener('click', () => { nav.classList.remove('open'); menu.setAttribute('aria-expanded', false); }));

  // install tabs
  const tabs = $$('.tabs button');
  tabs.forEach(b => b.addEventListener('click', () => {
    tabs.forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-selected', x === b); });
    $$('[data-panel]').forEach(p => (p.hidden = p.dataset.panel !== b.dataset.tab));
  }));

  // copy the visible code panel
  const copy = $('[data-copy-target]');
  copy?.addEventListener('click', async () => {
    const code = $('[data-panel]:not([hidden]) code').textContent;
    const label = copy.textContent;
    try { await navigator.clipboard.writeText(code); copy.textContent = 'คัดลอกแล้ว · Copied'; }
    catch (e) { copy.textContent = 'คัดลอกไม่ได้ · Copy failed'; }
    setTimeout(() => (copy.textContent = label), 1400);
  });

  fetch(new URL('assets/data/site.json', SITE)).then(r => r.json()).then(render).catch(() => {
    $('#bars').insertAdjacentHTML('beforeend', '<li class="msg">โหลดผลไม่ได้ · Could not load results. <a href="https://huggingface.co/thasaladev/rangsiman-tts">See the model card</a>.</li>');
  });

  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

  function render(d) {
    // CER by voice, printed as the album tracklist: side A female, side B male
    const best = Math.min(...Object.values(d.cer_by_voice));
    const list = $('#bars');
    const n = { F: 0, M: 0 };
    let prevG = null;
    d.voices.forEach(v => {
      const c = d.cer_by_voice[v.id];
      if (c == null) return;
      n[v.gender] += 1;
      const cls = [v.gender === 'M' ? 'side-b' : 'side-a', c === best ? 'hi' : '', prevG && prevG !== v.gender ? 'side-break' : ''].join(' ');
      prevG = v.gender;
      list.insertAdjacentHTML('beforeend',
        `<li class="${cls}"><span class="no">${v.gender === 'M' ? 'B' : 'A'}${n[v.gender]}</span>` +
        `<span><span lang="th">${esc(v.th)}</span> <span class="en">${esc(v.name)}</span></span>` +
        `<span class="lead-dots" aria-hidden="true"></span><span class="val">${c.toFixed(3)}</span></li>`);
    });
    const row = (p, cells) => `<tr class="${p.best ? 'best' : ''}">${cells.map((c, i) => `<td${i ? ' class="num"' : ''}>${esc(c)}</td>`).join('')}</tr>`;
    d.progress.forEach(p => $('#progress tbody').insertAdjacentHTML('beforeend', row({ best: /this model/.test(p.name) || p.best }, [p.name.replace(' ← this model', ''), p.cer])));
    d.size.forEach(p => $('#size tbody').insertAdjacentHTML('beforeend', row(p, [p.name, p.size, p.time])));
  }
})();
