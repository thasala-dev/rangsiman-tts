// Rangsiman TTS family pages (catalog and model pages without the live demo). CC0.
// Spine menu on narrow screens, and tape players whose hub reel turns while audio plays.
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  const menu = $('.spine-menu'), nav = $('#spine-nav');
  if (menu && nav) {
    menu.addEventListener('click', () => menu.setAttribute('aria-expanded', nav.classList.toggle('open')));
    $$('a', nav).forEach(a => a.addEventListener('click', () => { nav.classList.remove('open'); menu.setAttribute('aria-expanded', false); }));
  }

  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // A reel that eases up to speed and back down, instead of starting and stopping dead.
  window.RangsimanReel = function (els) {
    const spins = still ? [] : els.map(el => {
      const a = el.animate([{ transform: 'rotate(0deg)' }, { transform: 'rotate(-360deg)' }], { duration: 2400, iterations: Infinity });
      a.pause(); return a;
    });
    let rate = 0, target = 0, raf = 0;
    const step = () => {
      rate += (target - rate) * 0.08;
      if (Math.abs(target - rate) < 0.01) rate = target;
      spins.forEach(a => { if (rate > 0.001) { a.playbackRate = rate; if (a.playState !== 'running') a.play(); } else a.pause(); });
      raf = rate === target ? 0 : requestAnimationFrame(step);
    };
    return { set(t) { target = t; if (!raf && spins.length) raf = requestAnimationFrame(step); } };
  };

  // catalog shelf: one shared <audio>, a play button per tape
  const audio = $('#tape-audio');
  if (!audio) return;
  let current = null, reel = null;
  const label = b => b.getAttribute('aria-label');
  const reset = () => {
    if (!current) return;
    current.classList.remove('on'); current.setAttribute('aria-pressed', 'false'); reel?.set(0); current = null;
  };
  $$('.tape-play').forEach(b => {
    b.setAttribute('aria-pressed', 'false');
    b.addEventListener('click', () => {
      if (current === b && !audio.paused) { audio.pause(); return; }
      reset();
      current = b; reel = RangsimanReel([$('.tape-reel', b)]);
      audio.src = b.dataset.src;
      audio.play().then(() => { b.classList.add('on'); b.setAttribute('aria-pressed', 'true'); reel.set(1); })
        .catch(() => { b.title = 'เล่นไม่ได้ · Could not play'; reset(); });
    });
    b.title = label(b);
  });
  audio.addEventListener('pause', reset);
  audio.addEventListener('ended', reset);
})();
