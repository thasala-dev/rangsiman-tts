// Rangsiman TTS project page. Data comes from assets/data/site.json (written by tools/build_site.py).
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  // nav menu (mobile)
  const menu = $('.menu-btn');
  menu.addEventListener('click', () => {
    const open = $('.links').classList.toggle('open');
    menu.setAttribute('aria-expanded', open);
  });
  $$('.links a').forEach(a => a.addEventListener('click', () => $('.links').classList.remove('open')));

  // copy command
  $$('[data-copy]').forEach(el => el.addEventListener('click', () => {
    navigator.clipboard?.writeText(el.dataset.copy);
    const t = el.textContent; el.textContent = 'copied ✓'; setTimeout(() => (el.textContent = t), 1200);
  }));

  // install tabs
  $$('.tabs button').forEach(b => b.addEventListener('click', () => {
    $$('.tabs button').forEach(x => x.classList.toggle('on', x === b));
    $$('[data-panel]').forEach(p => (p.hidden = p.dataset.panel !== b.dataset.tab));
  }));

  // one shared player
  const audio = new Audio();
  let current = null;
  const stop = () => { if (current) current.classList.remove('on'); current = null; };
  audio.addEventListener('ended', stop);
  const playBtn = (src, label) => {
    const b = document.createElement('button');
    b.className = 'play'; b.textContent = '▶'; b.title = label; b.setAttribute('aria-label', 'Play ' + label);
    b.addEventListener('click', () => {
      if (current === b) { audio.pause(); stop(); return; }
      stop(); audio.src = src; audio.play(); current = b; b.classList.add('on');
    });
    return b;
  };

  fetch('assets/data/site.json').then(r => r.json()).then(render).catch(() => { $('.empty').hidden = false; $('#more').hidden = true; });

  function render(d) {
    const vname = id => (d.voices.find(v => v.id === id) || {}).name || id;
    const vth = id => (d.voices.find(v => v.id === id) || {}).th || '';
    // before / after
    const rows = $('.compare-rows');
    (d.compare || []).forEach(c => {
      const el = document.createElement('div'); el.className = 'cmp';
      el.innerHTML = `<div class="txt">${c.text}<div class="muted small">voice ${vname(c.voice)} ${vth(c.voice)}</div></div>`;
      const a = document.createElement('div'); a.className = 'muted small'; a.append(playBtn(c.original, 'Supertonic-3'), ' Supertonic-3');
      const b = document.createElement('div'); b.className = 'small'; b.append(playBtn(c.rangsiman, 'Rangsiman TTS'), ' Rangsiman TTS');
      el.append(a);
      if (c.makham) {
        const m = document.createElement('div'); m.className = 'muted small'; m.append(playBtn(c.makham, 'MakHam TTS'), ' MakHam TTS');
        el.append(m);
      }
      el.append(b); rows.append(el);
    });

    // samples grid
    const voices = d.voices;                       // [{id, gender}]
    let gender = 'all';
    let selected = new Set(voices.map(v => v.id));
    let limit = 8;
    const grid = $('#grid');
    const vbox = $('.voices');
    voices.forEach(v => {
      const b = document.createElement('button'); b.textContent = v.name || v.id; b.title = `${v.th || ''} · Supertonic-3 ${v.id}`; b.className = 'on'; b.dataset.v = v.id;
      b.addEventListener('click', () => { selected.has(v.id) ? selected.delete(v.id) : selected.add(v.id); draw(); });
      vbox.append(b);
    });
    $$('.seg button').forEach(b => b.addEventListener('click', () => {
      gender = b.dataset.g; $$('.seg button').forEach(x => x.classList.toggle('on', x === b));
      selected = new Set(voices.filter(v => gender === 'all' || v.gender === gender).map(v => v.id)); draw();
    }));
    $('#more').addEventListener('click', () => { limit = d.sentences.length; draw(); });

    function draw() {
      const vs = voices.filter(v => selected.has(v.id));
      $$('.voices button').forEach(b => b.classList.toggle('on', selected.has(b.dataset.v)));
      grid.innerHTML = '';
      const head = grid.insertRow();
      head.innerHTML = '<th>#</th><th>ข้อความ · Text</th>' + vs.map(v => `<th title="${v.th || ''} · ${v.id}">${v.name || v.id}</th>`).join('');
      d.sentences.forEach((s, i) => {
        const tr = grid.insertRow(); if (i >= limit) tr.className = 'hide';
        tr.insertCell().textContent = i + 1;
        const t = tr.insertCell(); t.className = 'txt'; t.textContent = s.text;
        vs.forEach(v => { const c = tr.insertCell(); const src = d.clips[v.id]?.[s.id]; if (src) c.append(playBtn(src, `${v.name || v.id} #${i + 1}`)); });
      });
      $('#more').hidden = limit >= d.sentences.length;
    }
    draw();

    // results
    const bars = $('#bars');
    const max = Math.max(...Object.values(d.cer_by_voice), 0.3);
    Object.entries(d.cer_by_voice).forEach(([v, c]) => {
      const g = voices.find(x => x.id === v)?.gender;
      bars.insertAdjacentHTML('beforeend',
        `<div class="bar"><span title="${vth(v)} · ${v}">${vname(v)}</span><span class="track"><span class="fill ${g === 'M' ? 'm' : ''}" style="width:${(c / max) * 100}%"></span></span><span>${c.toFixed(3)}</span></div>`);
    });
    const pb = $('#progress tbody');
    d.progress.forEach(p => pb.insertAdjacentHTML('beforeend', `<tr class="${p.best ? 'best' : ''}"><td>${p.name}</td><td>${p.cer}</td></tr>`));
    const sb = $('#size tbody');
    d.size.forEach(p => sb.insertAdjacentHTML('beforeend', `<tr class="${p.best ? 'best' : ''}"><td>${p.name}</td><td>${p.size}</td><td>${p.time}</td></tr>`));
  }
})();
