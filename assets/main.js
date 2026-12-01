(function () {
  'use strict';
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------ nav + reveal
  const nav = $('#nav');
  const onScroll = () => nav.classList.toggle('scrolled', window.scrollY > 8);
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
  const toggle = $('#nav-toggle'), links = $('#nav-links');
  toggle.addEventListener('click', () => toggle.setAttribute('aria-expanded', links.classList.toggle('open')));
  $$('#nav-links a').forEach(a => a.addEventListener('click', () => links.classList.remove('open')));
  if ('IntersectionObserver' in window && !reduce) {
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { rootMargin: '0px 0px -8% 0px' });
    $$('.reveal').forEach(el => io.observe(el));
  } else $$('.reveal').forEach(el => el.classList.add('in'));

  // ------------------------------------------------------------ RL rollout animation
  // A toy policy drives along a winding road. Early episodes wander off the road; as the
  // (simulated) policy improves, its feedback gain rises and its exploration noise shrinks.
  const cv = $('#sim'), sp = $('#spark');
  if (!cv) return;
  const ctx = cv.getContext('2d'), sctx = sp.getContext('2d');
  const NAVY = '#123d5f', CORAL = '#e27b5f', FAIL = '#b8c6d1';
  const X0 = 0.06, XG = 0.94, STEPS = 150, MAX_EP = 30, RAMP = 20, PAUSE = 420;
  let W = 0, H = 0, hw = 0;
  let seed = 42;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const gauss = () => { let u = 0, v = 0; while (!u) u = rnd(); v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };

  const cy = xn => 0.5 + 0.2 * Math.sin(xn * 2 * Math.PI * 1.05 + 0.5) + 0.07 * Math.sin(xn * 2 * Math.PI * 2.4 + 1.4);
  function pt(xn, o) {
    const e = 0.002;
    const x = xn * W, y = cy(xn) * H;
    const dx = 2 * e * W, dy = (cy(xn + e) - cy(xn - e)) * H;
    const L = Math.hypot(dx, dy);
    const nx = -dy / L, ny = dx / L;
    return [x + nx * o * hw, y + ny * o * hw, Math.atan2(dy, dx)];
  }

  let ep = 0, hist = [], returns = [], cur = null, phase = 'training', holdUntil = 0, fade = 1, pauseUntil = 0, pops = [];
  const stages = $$('.sim-steps b');
  function stage(i) { stages.forEach((b, j) => b.classList.toggle('on', j === i)); }
  function newEpisode() {
    // "skill" grows smoothly with episodes: drift is unlearned, feedback gain and damping are learned
    const t = Math.min(1, ep / RAMP), q = t * t * (3 - 2 * t), q3 = q * q * q;
    cur = { pts: [[X0, 0]], o: 0, v: 0, step: 0, done: false, ok: false,
      k: 0.03 * q3, d: 0.01 + 0.2 * q3, sigma: 0.003 * (1 - q) + 0.0008,
      bias: 0.0015 * (1 - q) * (rnd() < 0.5 ? -1 : 1) * (0.3 + 0.7 * rnd()) };
  }
  function stepEpisode() {
    const c = cur;
    c.v += -c.k * c.o - c.d * c.v + c.bias + c.sigma * gauss();
    c.o += c.v;
    c.step++;
    const xn = X0 + (XG - X0) * c.step / STEPS;
    c.pts.push([xn, c.o]);
    if (Math.abs(c.o) > 1) { c.done = true; c.ok = false; }
    else if (c.step >= STEPS) { c.done = true; c.ok = true; }
    if (c.done) {
      const prog = c.step / STEPS;
      const ret = c.ok ? 1 - 0.15 * Math.min(1, c.pts.reduce((s, q) => s + Math.abs(q[1]), 0) / c.pts.length) : prog - 0.5;
      returns.push(ret);
      hist.push({ pts: c.pts, ok: c.ok });
      const q = c.pts[c.pts.length - 1];
      pops.push({ xn: q[0], o: q[1], ok: c.ok, ret, t0: performance.now() });
      ep++;
      updateHud(ret, c.ok);
    }
  }
  function updateHud(ret, ok) {
    $('#h-ep').textContent = ep;
    const hr = $('#h-ret');
    hr.textContent = (ok ? 'goal ' : 'off road ') + (ret >= 0 ? '+' : '−') + Math.abs(ret).toFixed(2);
    hr.className = ok ? 'good' : 'bad';
    const last = hist.slice(-20);
    $('#h-succ').textContent = Math.round(100 * last.filter(h => h.ok).length / Math.max(1, last.length)) + '%';
    drawSpark();
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = cv.clientWidth; H = cv.clientHeight;
    cv.width = W * dpr; cv.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    hw = H * 0.075;
    const sw = sp.clientWidth, sh = sp.clientHeight;
    sp.width = sw * dpr; sp.height = sh * dpr;
    sctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawSpark();
  }

  function path(fn) {
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) { const [x, y] = fn(i / 200); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
  }
  function drawScene() {
    ctx.clearRect(0, 0, W, H);
    // dotted grid
    ctx.fillStyle = '#e3eaef';
    for (let x = 12; x < W; x += 24) for (let y = 12; y < H; y += 24) ctx.fillRect(x, y, 1.5, 1.5);
    // road
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    path(t => pt(t, 0)); ctx.strokeStyle = '#c9d6df'; ctx.lineWidth = 2 * hw + 5; ctx.stroke();
    path(t => pt(t, 0)); ctx.strokeStyle = '#eef3f6'; ctx.lineWidth = 2 * hw; ctx.stroke();
    path(t => pt(t, 0)); ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2; ctx.setLineDash([10, 10]); ctx.stroke(); ctx.setLineDash([]);
    // start and goal
    const [sx, sy] = pt(X0, 0);
    ctx.fillStyle = NAVY; ctx.beginPath(); ctx.arc(sx, sy, 5, 0, 2 * Math.PI); ctx.fill();
    const [gx, gy] = pt(XG, 0);
    ctx.save(); ctx.translate(gx, gy - hw - 22);
    ctx.fillStyle = NAVY; ctx.fillRect(0, 0, 2, 26);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 2; j++) { ctx.fillStyle = (i + j) % 2 ? '#fff' : CORAL; ctx.fillRect(2 + i * 6, j * 6, 6, 6); }
    ctx.restore();
    ctx.font = '600 11px "IBM Plex Mono", monospace'; ctx.fillStyle = '#6b7a87';
    ctx.fillText('start', sx - 14, sy + hw + 18);
    ctx.fillText('goal', gx - 12, gy + hw + 18);

    // past rollouts
    ctx.globalAlpha = fade;
    hist.forEach((h, i) => {
      const age = (hist.length - 1 - i) / Math.max(1, MAX_EP - 1);
      ctx.globalAlpha = fade * (h.ok ? 0.8 - 0.5 * age : 0.85 - 0.45 * age);
      ctx.strokeStyle = h.ok ? CORAL : FAIL;
      ctx.lineWidth = h.ok ? 2 : 1.5;
      ctx.beginPath();
      h.pts.forEach((q, j) => { const [x, y] = pt(q[0], q[1]); j ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
      if (!h.ok) {
        const q = h.pts[h.pts.length - 1], [x, y] = pt(q[0], q[1]);
        ctx.strokeStyle = '#c9603f'; ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.moveTo(x - 4, y - 4); ctx.lineTo(x + 4, y + 4); ctx.moveTo(x + 4, y - 4); ctx.lineTo(x - 4, y + 4); ctx.stroke();
      }
    });
    ctx.globalAlpha = 1;

    // current rollout and vehicle
    if (cur && phase === 'training') {
      ctx.strokeStyle = NAVY; ctx.lineWidth = 2.6;
      ctx.beginPath();
      cur.pts.forEach((q, j) => { const [x, y] = pt(q[0], q[1]); j ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
      const q = cur.pts[cur.pts.length - 1];
      const [x, y, a] = pt(q[0], q[1]);
      const yaw = a + Math.atan2(cur.v * hw, (XG - X0) * W / STEPS);
      ctx.save(); ctx.translate(x, y); ctx.rotate(yaw);
      ctx.fillStyle = NAVY; roundRect(-9, -5, 18, 10, 3); ctx.fill();
      ctx.fillStyle = CORAL; ctx.fillRect(5, -4, 3, 8);
      ctx.restore();
    }

    // consequence of the last rollout: a ring and a label at the point where it ended
    const now = performance.now();
    pops = pops.filter(p => now - p.t0 < 1400);
    pops.forEach(p => {
      const k = (now - p.t0) / 1400, [x, y] = pt(p.xn, p.o), col = p.ok ? '#2f8f5b' : '#c9603f';
      ctx.globalAlpha = fade * (1 - k);
      ctx.strokeStyle = col; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x, y, 6 + 22 * Math.sqrt(k), 0, 2 * Math.PI); ctx.stroke();
      const label = (p.ok ? 'goal  ' : 'off road  ') + (p.ret >= 0 ? '+' : '−') + Math.abs(p.ret).toFixed(2);
      ctx.font = '500 12px "IBM Plex Mono", monospace';
      const tw = ctx.measureText(label).width, lx = Math.min(W - tw - 18, Math.max(8, x - tw / 2 - 8)), ly = y - 34 - 16 * k;
      ctx.fillStyle = '#fff'; roundRect(lx, ly - 15, tw + 16, 22, 6); ctx.fill();
      ctx.strokeStyle = col; ctx.lineWidth = 1.2; ctx.stroke();
      ctx.fillStyle = col; ctx.fillText(label, lx + 8, ly);
    });
    ctx.globalAlpha = 1;
  }
  function roundRect(x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  function drawSpark() {
    const w = sp.clientWidth, h = sp.clientHeight;
    sctx.clearRect(0, 0, w, h);
    if (!returns.length) return;
    const n = MAX_EP, lo = -0.5, hi = 1;
    const X = i => (i / (n - 1)) * (w - 4) + 2, Y = r => h - 3 - ((r - lo) / (hi - lo)) * (h - 6);
    sctx.fillStyle = '#c3d0da';
    returns.forEach((r, i) => sctx.fillRect(X(i) - 1, Y(r) - 1, 2, 2));
    sctx.strokeStyle = CORAL; sctx.lineWidth = 2; sctx.beginPath();
    let m = returns[0];
    returns.forEach((r, i) => { m = 0.85 * m + 0.15 * r; i ? sctx.lineTo(X(i), Y(m)) : sctx.moveTo(X(i), Y(m)); });
    sctx.stroke();
  }

  let visible = true, last = 0;
  function frame(t) {
    requestAnimationFrame(frame);
    if (!visible || t - last < 16) return;
    last = t;
    if (phase === 'training') {
      if (t < pauseUntil) {
        if (t > pauseUntil - PAUSE * 0.4) stage(2);   // briefly show the policy update
      } else {
        if (!cur || cur.done) { newEpisode(); stage(0); }
        const k = ep < 8 ? 4 : 6;
        for (let i = 0; i < k && !cur.done; i++) stepEpisode();
        if (cur.done) { stage(1); pauseUntil = t + (ep < 12 ? PAUSE : PAUSE * 0.6); }
        if (cur.done && ep >= MAX_EP) { phase = 'converged'; holdUntil = t + 4000; $('#sim-phase').textContent = 'converged'; stage(-1); }
      }
    } else if (phase === 'converged' && t > holdUntil) {
      phase = 'reset';
    } else if (phase === 'reset') {
      fade -= 0.03;
      if (fade <= 0) {
        fade = 1; hist = []; returns = []; pops = []; ep = 0; seed = 42; cur = null; phase = 'training'; pauseUntil = 0;
        $('#sim-phase').textContent = 'training';
        $('#h-ep').textContent = '0'; $('#h-ret').textContent = '–'; $('#h-ret').className = ''; $('#h-succ').textContent = '0%';
        drawSpark();
      }
    }
    drawScene();
  }

  resize();
  window.addEventListener('resize', () => { resize(); drawScene(); });
  if (reduce) {
    while (ep < MAX_EP) { newEpisode(); while (!cur.done) stepEpisode(); }
    phase = 'converged'; $('#sim-phase').textContent = 'converged';
    drawScene();
  } else {
    if ('IntersectionObserver' in window) new IntersectionObserver(es => { visible = es[0].isIntersecting; }).observe(cv);
    requestAnimationFrame(frame);
  }
})();
