// Compare the browser model with PyTorch:  node parity.mjs <models.json> <cases.json>
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const code = readFileSync(new URL('../app/model.js', import.meta.url), 'utf8');
const ctx = { module: {}, atob, Math, Array, Object, Uint8Array, Float32Array };
vm.runInNewContext(code, ctx);
const M = ctx.module.exports;
const [models, cases] = process.argv.slice(2, 4).map(f => JSON.parse(readFileSync(f)));
const LIMIT = 2e-4;
let worst = 0, checked = 0;
const cmp = (a, b, what) => {
  if (Array.isArray(b)) return b.forEach((v, i) => cmp(a[i], v, what));
  const d = Math.abs(a - b);
  checked++; worst = Math.max(worst, d);
  if (!(d < LIMIT)) { console.error(`${what}: browser ${a}, PyTorch ${b}`); process.exitCode = 1; }
};
for (const c of cases) {
  const model = models.find(m => m.id === c.id), p = M.decodeWeights(model.weights);
  c.x.forEach((x, i) => {
    if (model.joint) {
      const o = M.forwardJoint(model, p, x);
      cmp(o.assets.map(a => a.mu), c.mu[i], c.id + ' mu');
      cmp(o.assets.map(a => a.pi), c.pi[i], c.id + ' pi');
      cmp(o.chol, c.chol[i], c.id + ' chol');
      cmp(o.R, c.R, c.id + ' R');
    } else {
      const o = M.forwardSingle(model, p, x);
      cmp(o.mu, c.mu[i], c.id + ' mu'); cmp(o.sigma, c.sigma[i], c.id + ' sigma'); cmp(o.pi, c.pi[i], c.id + ' pi');
    }
  });
}
console.log(`${checked} values compared, largest difference ${worst.toExponential(1)} (limit ${LIMIT})`);
