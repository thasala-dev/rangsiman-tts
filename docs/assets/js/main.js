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

  fetch('assets/data/site.json').then(r => r.json()).then(render).catch(() => {});

  function render(d) {
    const vname = id => (d.voices.find(v => v.id === id) || {}).name || id;
    const vth = id => (d.voices.find(v => v.id === id) || {}).th || '';
    // results
    const bars = $('#bars');
    const max = Math.max(...Object.values(d.cer_by_voice), 0.3);
    Object.entries(d.cer_by_voice).forEach(([v, c]) => {
      const g = d.voices.find(x => x.id === v)?.gender;
      bars.insertAdjacentHTML('beforeend',
        `<div class="bar"><span title="${vth(v)} · ${v}">${vname(v)}</span><span class="track"><span class="fill ${g === 'M' ? 'm' : ''}" style="width:${(c / max) * 100}%"></span></span><span>${c.toFixed(3)}</span></div>`);
    });
    const pb = $('#progress tbody');
    d.progress.forEach(p => pb.insertAdjacentHTML('beforeend', `<tr class="${p.best ? 'best' : ''}"><td>${p.name}</td><td>${p.cer}</td></tr>`));
    const sb = $('#size tbody');
    d.size.forEach(p => sb.insertAdjacentHTML('beforeend', `<tr class="${p.best ? 'best' : ''}"><td>${p.name}</td><td>${p.size}</td><td>${p.time}</td></tr>`));
  }
})();
