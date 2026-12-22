/* The Fibonacci Neural SDE in plain JavaScript. Mirrors amgm/models/mlp.py, mlp_multi.py and
   neural_SDE/gate_features.py. scripts/parity.mjs compares it with PyTorch. */
const FIB = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1];
const W = 252;

const silu = v => v / (1 + Math.exp(-v));
const sigmoid = v => 1 / (1 + Math.exp(-v));
const softplus = v => (v > 30 ? v : Math.log1p(Math.exp(v)));
const signOr1 = v => (v < 0 ? -1 : 1);
const clip = (v, c = 5) => Math.max(-c, Math.min(c, v));

function softmax(z, T = 1) {
  const m = Math.max(...z), e = z.map(v => Math.exp((v - m) / T)), s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}

function decodeWeights(weights) {
  const out = {};
  for (const [k, { shape, data }] of Object.entries(weights)) {
    const bin = atob(data), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    out[k] = { shape, v: new Float32Array(bytes.buffer) };
  }
  return out;
}

function linear(p, name, x) {
  const w = p[name + '.weight'], b = p[name + '.bias'].v, [rows, cols] = w.shape, y = new Array(rows);
  for (let i = 0; i < rows; i++) {
    let s = b[i];
    for (let j = 0; j < cols; j++) s += w.v[i * cols + j] * x[j];
    y[i] = s;
  }
  return y;
}

function layerNorm(p, name, x) {
  const w = p[name + '.weight'].v, b = p[name + '.bias'].v, n = x.length;
  const m = x.reduce((a, c) => a + c, 0) / n;
  const sd = Math.sqrt(x.reduce((a, c) => a + (c - m) ** 2, 0) / n + 1e-5);
  return x.map((v, i) => ((v - m) / sd) * w[i] + b[i]);
}

const expertHead = (p, name, h) =>
  linear(p, name + '.net.3', layerNorm(p, name + '.net.1', linear(p, name + '.net.0', h)).map(silu))[0];

/* Min-max scale a window; returns the scaled window, its minimum and its range. */
function rescale(prices) {
  const lo = Math.min(...prices), range = Math.max(Math.max(...prices) - lo, 1e-8);
  return { x: prices.map(v => (v - lo) / range), lo, range };
}

const fibDistances = x => FIB.map(r => x[x.length - 1] - r);
const nearestLevel = f => f.reduce((best, v, k) => (Math.abs(v) < Math.abs(f[best]) ? k : best), 0);

function std(dx, n) {
  const a = dx.slice(-n), m = a.reduce((s, v) => s + v, 0) / n;
  return Math.max(Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / n), 1e-6);
}

const FEATURE_NAMES = ['dist_vol_0', 'dist_vol_1', 'dist_vol_2', 'dist_vol_3', 'dist_vol_4', 'dist_vol_5',
  'dist_vol_6', 'approach', 'vel_1', 'vel_5', 'vel_10', 'log_vol_ratio', 'log_range_vol', 'zone_days'];

/* The price_v1 feature set. */
function gateFeatures(x) {
  const lo = Math.min(...x), delta = Math.max(Math.max(...x) - lo, 1e-6), xt = x[x.length - 1];
  const dx = x.slice(1).map((v, i) => v - x[i]), s20 = std(dx, 20), s60 = std(dx, 60);
  const signed = FIB.map(r => xt - (lo + r * delta)), near = lo + FIB[nearestLevel(signed)] * delta;
  let zone = 0;
  for (let i = x.length - 1; i >= x.length - 20 && Math.abs(x[i] - near) <= 0.02 * delta; i--) zone++;
  return [
    ...signed.map(v => clip(v / s20)),
    -Math.sign(xt - near) * Math.sign(dx[dx.length - 1]) + 0,
    ...[1, 5, 10].map(k => clip((xt - x[x.length - 1 - k]) / (s20 * Math.sqrt(k)))),
    clip(Math.log(s20 / s60)),
    clip(Math.log(delta / (s20 * Math.sqrt(252)))),
    zone / 20,
  ];
}

function encode(p, x) {
  const e1 = linear(p, 'encoder.0', x).map(v => Math.max(0, v));
  return { e1, z: linear(p, 'encoder.2', e1).map(v => Math.max(0, v)) };
}

/* Gate, experts and mixing for one asset, given its state h. Keeps every intermediate value. */
function headsForward(model, p, x, f, h, T) {
  const gateIn = model.gate_inputs === 'h' ? h
    : model.gate_inputs === 'features' ? gateFeatures(x) : [...h, ...gateFeatures(x)];
  const g = 'gate_head.';
  const swish = linear(p, g + 'fc_gate', gateIn).map(silu), value = linear(p, g + 'fc_value', gateIn);
  const glu = swish.map((v, i) => v * value[i]);
  const q = layerNorm(p, g + 'norm1', glu);
  const res = linear(p, g + 'fc_out', q).map(silu);
  const q2 = layerNorm(p, g + 'norm2', q.map((v, i) => v + res[i]));
  const logits = linear(p, g + 'out_proj', q2), pi = softmax(logits, T);

  const near = nearestLevel(f), last = x.length - 1;
  const bounceSign = signOr1(f[near]), breakSign = signOr1(x[last] - x[last - 1]);
  const mu = [
    bounceSign * softplus(expertHead(p, 'mu_bounce_head', h)),
    breakSign * softplus(expertHead(p, 'mu_break_head', h)),
    0.05 * Math.tanh(expertHead(p, 'mu_hover_head', h)),
  ];
  const sigma = [
    softplus(expertHead(p, 'sigma_bounce_head', h)) + 1e-3,
    softplus(expertHead(p, 'sigma_break_head', h)) + 1e-3,
    0.001 + 0.02 * sigmoid(expertHead(p, 'sigma_hover_head', h)),
  ];
  const mix = (a, fn) => a.reduce((s, v, k) => s + pi[k] * fn(v), 0);
  return { gateIn, swish, value, glu, q, q2, logits, pi, near, bounceSign, breakSign,
    experts: { mu, sigma }, mu: mix(mu, v => v), sigma: Math.sqrt(mix(sigma, v => v * v)) };
}

function forwardSingle(model, p, x, T = model.temperature) {
  const f = fibDistances(x), { e1, z } = encode(p, x), h = [...z, ...f];
  return { x, f, e1, z, h, T, ...headsForward(model, p, x, f, h, T) };
}

function correlation(p) {
  const { shape: [n], v } = p.chol_corr_param;
  const L = Array.from({ length: n }, (_, i) => {
    const row = Array.from({ length: n }, (_, j) => (j <= i ? v[i * n + j] : 0));
    const norm = Math.max(Math.hypot(...row), 1e-8);
    return row.map(c => c / norm);
  });
  return { L, R: L.map(a => L.map(b => a.reduce((s, c, k) => s + c * b[k], 0))) };
}

function forwardJoint(model, p, windows, T = model.temperature, opts = {}) {
  const n = windows.length, enc = windows.map(x => encode(p, x)), dim = enc[0].z.length;
  const context = Array.from({ length: dim }, (_, d) =>
    opts.context === false ? 0 : enc.reduce((s, e) => s + e.z[d], 0) / n);
  const assets = windows.map((x, i) => {
    const f = fibDistances(x), h = [...enc[i].z, ...f, ...context];
    return { x, f, ...enc[i], h, ...headsForward(model, p, x, f, h, T) };
  });
  let { L, R } = correlation(p);
  if (opts.correlation === false) L = R = L.map((_, i) => L.map((_, j) => (i === j ? 1 : 0)));
  const chol = L.map((row, i) => row.map(v => v * assets[i].sigma));
  const cov = chol.map(a => chol.map(b => a.reduce((s, c, k) => s + c * b[k], 0)));
  return { assets, context, L, R, chol, cov, T };
}

/* Gate rewards at beta = 1 and the balance loss, for a batch of gate vectors. */
function gateTerms(batch) {
  const K = 3, mean = k => batch.reduce((s, p) => s + p[k], 0) / batch.length;
  const H = p => -p.reduce((s, v) => s + v * Math.log(v + 1e-8), 0);
  const avg = fn => batch.reduce((s, p) => s + fn(p), 0) / batch.length;
  const bar = [0, 1, 2].map(mean), beta = bar.map(b => 1 / Math.min(1, Math.max(0.1, b * K)));
  return {
    entropy: avg(H),
    adaptive_entropy: avg(p => -p.reduce((s, v, k) => s + beta[k] * v * Math.log(v + 1e-8), 0)),
    regional_variance: [0, 1, 2].reduce((s, k) => s + avg(p => (p[k] - bar[k]) ** 2), 0) / K,
    mutual_info: H(bar) - avg(H),
    balance: bar.reduce((s, b) => s + (b - 1 / K) ** 2, 0),
  };
}

if (typeof module !== 'undefined') {
  module.exports = { FIB, decodeWeights, forwardSingle, forwardJoint, gateFeatures, gateTerms, rescale, fibDistances };
}
