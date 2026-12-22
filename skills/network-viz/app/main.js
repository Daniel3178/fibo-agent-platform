/* Page state, controls, details panel, walkthrough and rollout. */
const $ = id => document.getElementById(id);
const CONTENT = JSON.parse($('content').textContent);
const MODELS = JSON.parse($('models').textContent).map(m => ({ ...m, p: decodeWeights(m.weights) }));
const COMP = CONTENT.components;
const ASSETS = ['Stock A', 'Stock B', 'Stock C', 'Stock D'];
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

function random(seed) { // mulberry32
  return () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const normal = u => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());

const SLIDERS = {
  position: { label: 'Position in the range', min: 0, max: 1, step: 0.005, value: 0.56, fmt: v => v.toFixed(2) },
  momentum: { label: 'Recent momentum', min: -2, max: 2, step: 0.1, value: 0.6, fmt: v => num(v, 1) + ' σ' },
  volatility: { label: 'Recent volatility', min: 0.3, max: 2.5, step: 0.05, value: 1, fmt: v => v.toFixed(2) + '×' },
  temperature: { label: 'Gate temperature T', min: 0.2, max: 5, step: 0.1, value: 1, fmt: v => v.toFixed(1) },
};
const S = { view: 'single', selected: 'window', seed: 7, asset: 0, pair: [0, 1], rolling: false, single: 'rv_features',
  shape: ASSETS.map(() => ({ position: 0.56, momentum: 0.6, volatility: 1 })), override: null, sample: undefined, seenRoll: false };
ASSETS.forEach((_, i) => { if (i) S.shape[i] = { position: [0, .71, .44, .82][i], momentum: [0, .4, -.5, .8][i], volatility: 1 }; });
let scene, out, timer = null, step = -1;

const model = () => MODELS.find(m => (S.view === 'joint' ? m.joint : m.id === S.single));

/* A made-up year of prices in [0, 1]. The last 30 days are steered to the slider values. */
function makeWindow(shocks, { position, momentum, volatility }) {
  const day = 0.045, tail = 30, body = [0.5];
  for (let i = 1; i < W - tail; i++) body.push(body[i - 1] + day * shocks[i] + 0.012 * (0.5 - body[i - 1]));
  const b = rescale(body).x, s = day * volatility, end = position, y = b.slice();
  const drift = j => (j >= tail - 10 ? 0.35 * momentum * s : 0); // pull of the last ten days
  let level = b[b.length - 1];
  const raw = [];
  for (let j = 0; j < tail; j++) { level += drift(j) + (j === tail - 1 ? 0.65 * momentum * s : s * shocks[W - tail + j]); raw.push(level); }
  const gap = end - raw[tail - 1], k = tail - 11;
  raw.forEach((v, j) => {
    let q = v + gap * Math.min(1, (j + 1) / k);
    for (let n = 0; n < 4 && (q < 0 || q > 1); n++) q = q < 0 ? -q : 2 - q; // stay inside the range
    y.push(j === tail - 1 ? end : q);
  });
  return rescale(y).x;
}

let base = [];
function newHistory() {
  const u = random(S.seed), common = Array.from({ length: W }, () => normal(u));
  base = ASSETS.map((_, i) => common.map(c => (i ? 0.8 * c + 0.6 * normal(u) : c)));
  S.windows = null;
  S.draws = Array.from({ length: 200 }, () => ASSETS.map(() => normal(u)));
}
const windows = () => S.windows || base.map((b, i) => makeWindow(b, S.shape[i]));

function compute() {
  const m = model(), T = S.override ?? m.temperature;
  out = S.view === 'joint'
    ? forwardJoint(m, m.p, windows(), T, { context: $('use-context').checked, correlation: $('use-corr').checked })
    : forwardSingle(m, m.p, windows()[0], T);
}

function render() {
  compute();
  if (S.view === 'joint') scene.update(out, model(), S.draws, S.asset, S.pair);
  else scene.update(out, model(), S.sample);
  renderLive();
}

/* ---------- walkthrough ---------- */
function pulse(id) {
  if (calm) return;
  (scene.wires[id] || []).forEach((w, i) => {
    if (w.style.display === 'none') return;
    const len = w.getTotalLength(), dot = el('circle', { r: 5, class: 'pulse' }), pos = { t: 0 };
    const place = () => { const p = w.getPointAtLength(pos.t * len); set(dot, { cx: p.x, cy: p.y }); };
    place();
    gsap.to(pos, { t: 1, duration: Math.min(2.4, 0.7 + len / 600), delay: 0.35 + i * 0.04, ease: 'power1.inOut', onUpdate: place, onComplete: () => dot.remove() });
  });
}
function go(n) {
  const tour = CONTENT.tours[S.view];
  step = Math.max(0, Math.min(tour.length - 1, n));
  const id = tour[step];
  $('caption').textContent = COMP[id].step;
  openPart(id); pulse(id);
  const p = svg.querySelector(`[data-id="${id}"] > .hit`);
  if (!calm) gsap.fromTo(p, { strokeWidth: 7 }, { strokeWidth: 2, duration: 0.9, ease: 'power2.out', clearProps: 'strokeWidth' });
  $('prev').disabled = step === 0; $('next').disabled = step === tour.length - 1;
}
function stop() { clearTimeout(timer); timer = null; $('play').textContent = step > 0 ? 'Continue' : 'Walk through'; }
function play() {
  const last = CONTENT.tours[S.view].length - 1;
  go(step >= last ? 0 : step + 1);
  $('play').textContent = 'Pause';
  const next = () => { if (step >= last) { step = -1; stop(); return; } go(step + 1); timer = setTimeout(next, wait()); };
  const wait = () => 2500 + $('caption').textContent.length * 45;
  timer = setTimeout(next, wait());
}

/* ---------- rollout ---------- */
function rollout() {
  if (S.rolling) { S.rolling = false; return; }
  stop(); S.rolling = true; $('roll').textContent = 'Stop';
  const u = random(S.seed * 1000 + Date.now() % 1000);
  let raw = windows().map(x => x.slice()), day = 0;
  if (scene.clearRoll) scene.clearRoll();
  const tick = () => {
    if (!S.rolling || day === 60) { S.rolling = false; S.sample = undefined; $('roll').textContent = 'Roll out 60 days'; syncSliders(); render(); return; }
    if (S.view === 'joint') {
      const e = ASSETS.map(() => normal(u));
      raw = raw.map((r, i) => { const n = rescale(r), a = out.assets[i]; return [...r.slice(1), (a.x[W - 1] + a.mu + out.chol[i].reduce((s, c, k) => s + c * e[k], 0)) * n.range + n.lo]; });
    } else {
      const n = rescale(raw[0]), next = out.x[W - 1] + out.mu + out.sigma * normal(u);
      scene.addRoll(day, out.pi);
      S.sample = next; scene.update(out, model(), next);
      raw[0] = [...raw[0].slice(1), next * n.range + n.lo];
    }
    S.windows = raw.map(r => rescale(r).x); day++;
    setTimeout(() => { if (S.rolling) render(); setTimeout(tick, calm ? 0 : 50); }, calm ? 0 : 60);
  };
  tick();
}

/* ---------- controls ---------- */
function syncSliders() {
  const T = S.override ?? model().temperature;
  for (const k in SLIDERS) {
    const v = k === 'temperature' ? T : S.shape[S.asset][k];
    $('s-' + k).value = v;
    $('o-' + k).textContent = S.windows && k !== 'temperature' ? 'simulated' : SLIDERS[k].fmt(v);
  }
}
function endRoll() { S.rolling = false; S.windows = null; S.sample = undefined; if (scene.clearRoll) scene.clearRoll(); }

function show(view) {
  S.rolling = false; stop(); step = -1; S.view = view; S.windows = null; S.sample = undefined; S.override = null; S.asset = 0;
  document.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', b.dataset.view === view));
  $('model-field').hidden = view === 'joint'; $('ablations').hidden = view !== 'joint';
  $('play').textContent = 'Walk through'; $('prev').disabled = true; $('next').disabled = false;
  $('caption').textContent = view === 'joint' ? 'Four stocks, one model. Follow how they are linked.' : 'Follow one window of prices through the network.';
  $('note').textContent = 'The price paths are made up. The weights come from a trained model, and this page computes every value with them.'
    + (view === 'joint' ? ' The two switches turn parts of this trained model off. They do not retrain it, so they are not the ablation from the paper.' : '');
  scene = view === 'joint' ? drawJoint(ASSETS, i => { S.asset = i; endRoll(); syncSliders(); render(); }, (i, j) => { S.pair = [i, j]; render(); }) : drawSingle();
  syncSliders(); compute(); openPart(view === 'joint' ? 'j_corr' : 'gate'); render();
}

for (const [k, s] of Object.entries(SLIDERS)) {
  $('sliders').insertAdjacentHTML('beforeend', `<label>${s.label}<output id="o-${k}"></output><input id="s-${k}" type="range" min="${s.min}" max="${s.max}" step="${s.step}"></label>`);
  $('s-' + k).addEventListener('input', e => {
    const v = +e.target.value;
    if (k === 'temperature') S.override = v; else { S.shape[S.asset][k] = v; endRoll(); }
    syncSliders(); render();
  });
}
MODELS.filter(m => !m.joint).forEach(m => $('model').add(new Option(m.label, m.id, false, m.id === S.single)));
$('model').addEventListener('change', e => { S.single = e.target.value; S.override = null; endRoll(); syncSliders(); compute(); openPart(S.selected); render(); });
document.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => show(b.dataset.view)));
svg.addEventListener('click', e => { const p = e.target.closest('.part'); if (p) { stop(); openPart(p.dataset.id); } });
svg.addEventListener('keydown', e => { const p = e.target.closest('.part'); if (p && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); stop(); openPart(p.dataset.id, true); } });
$('play').addEventListener('click', () => (timer ? stop() : play()));
$('next').addEventListener('click', () => { stop(); go(step + 1); });
$('prev').addEventListener('click', () => { stop(); go(step - 1); });
$('shuffle').addEventListener('click', () => { S.seed++; endRoll(); newHistory(); syncSliders(); render(); });
$('roll').addEventListener('click', rollout);
['use-context', 'use-corr'].forEach(id => $(id).addEventListener('change', render));

newHistory();
show('single');
