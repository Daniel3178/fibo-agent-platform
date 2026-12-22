/* The details panel: explanation, live values, math, sizes and links of one part. */
const tex = (s, display = true) => katex.renderToString(s, { displayMode: display, throwOnError: true });
const key = k => `<span class="key" style="background:var(--${['bounce', 'break', 'hover'][k]})"></span>${EXPERTS[k]}`;
const table = (head, rows) => `<table><thead><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r =>
  `<tr>${r.map(c => (c && c.best ? `<td class="best">${c.v}</td>` : `<td>${c}</td>`)).join('')}</tr>`).join('')}</tbody></table>`;
const dl = rows => `<dl>${rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl>`;
const expertRows = o => EXPERTS.map((_, k) => [key(k), pct(o.pi[k]), num(o.experts.mu[k], 4), num(o.experts.sigma[k], 4)]);
const weightTable = o => table(['', 'weight π', 'drift μ', 'volatility σ'], expertRows(o));
const signWord = s => (s > 0 ? 'up' : 'down');

const LIVE = {
  window: o => dl([['Today', o.x[W - 1].toFixed(3)], ['Yesterday', o.x[W - 2].toFixed(3)]]),
  fib: o => table(['Level', 'Distance f'], FIB.map((r, k) => (k === o.near ? [r + ', nearest', { best: 1, v: num(o.f[k]) }] : [r, num(o.f[k])]))),
  encoder: o => dl([['Active units', `${o.e1.filter(v => v > 0).length} of 64, then ${o.z.filter(v => v > 0).length} of 32`]]),
  state: o => dl([['Length', o.h.length], ['Largest value', Math.max(...o.h).toFixed(2)]]),
  gate: weightTable,
  gate_inputs: o => (model().gate_inputs === 'h' ? dl([['This model reads', 'the state h, 39 values']])
    : table(['Feature', 'Today'], FEATURE_NAMES.map((n, i) => [n.replace(/_/g, ' '), num(o.gateIn[i], 2)]))),
  swiglu: o => dl([['Swish side', `${num(Math.min(...o.swish), 2)} to ${num(Math.max(...o.swish), 2)}`], ['Value side', `${num(Math.min(...o.value), 2)} to ${num(Math.max(...o.value), 2)}`]]),
  residual: o => dl([['Output', `${num(Math.min(...o.q2), 2)} to ${num(Math.max(...o.q2), 2)}`]]),
  softmax: o => table(['', 'score ℓ', `weight at T = ${o.T.toFixed(1)}`, 'at T = 1'], EXPERTS.map((_, k) => [key(k), num(o.logits[k], 2), pct(o.pi[k]), pct(softmax(o.logits)[k])])),
  bounce: o => dl([['Direction', `${signWord(o.bounceSign)}, the price is ${o.f[o.near] < 0 ? 'below' : 'at or above'} level ${FIB[o.near]}`], ['Drift', num(o.experts.mu[0], 4)], ['Volatility', num(o.experts.sigma[0], 4)], ['Weight', pct(o.pi[0])]]),
  break: o => dl([['Direction', `${signWord(o.breakSign)}, like today’s move`], ['Same as Bounce', o.bounceSign === o.breakSign ? 'yes, the price moves away from the level' : 'no, the price approaches the level'], ['Drift', num(o.experts.mu[1], 4)], ['Volatility', num(o.experts.sigma[1], 4)], ['Weight', pct(o.pi[1])]]),
  hover: o => dl([['Drift', num(o.experts.mu[2], 4)], ['Volatility', num(o.experts.sigma[2], 4) + ' of at most 0.021'], ['Weight', pct(o.pi[2])]]),
  mixer: o => {
    const spread = o.pi.reduce((s, p, k) => s + p * (o.experts.mu[k] - o.mu) ** 2, 0);
    return weightTable(o) + '<br>' + dl([['Blended drift μ', num(o.mu, 4)], ['Blended volatility σ', num(o.sigma, 4)], ['Left-out term', (100 * spread / o.sigma ** 2).toFixed(2) + '% of the variance']]);
  },
  output: o => { const x = o.x[W - 1]; return dl([['Today', x.toFixed(3)], ['Expected tomorrow', (x + o.mu).toFixed(3)], ['90% range', `${num(x + o.mu - 1.645 * o.sigma)} to ${num(x + o.mu + 1.645 * o.sigma)}`], ['Drift against noise', (100 * Math.abs(o.mu) / o.sigma).toFixed(1) + '%']]); },
  nll: o => dl([0, 1, 3].map(k => [k ? `Real move of ${k} σ` : 'Move as expected', num(0.5 * (Math.log((o.sigma + 1e-6) ** 2 + 1e-6) + k * k * o.sigma ** 2 / ((o.sigma + 1e-6) ** 2 + 1e-6)), 2)])),
  gate_reward: () => {
    const e = 0.0005, sharp = k => [0, 1, 2].map(j => (j === k ? 1 - 2 * e : e));
    const batches = [['Undecided every day', [[1 / 3, 1 / 3, 1 / 3]]], ['Decisive, all used', [0, 1, 2].map(sharp)], ['Always the same expert', [sharp(2)]]].map(([n, b]) => [n, gateTerms(b)]);
    const cols = ['entropy', 'adaptive_entropy', 'regional_variance', 'mutual_info'];
    const best = cols.map(c => Math.max(...batches.map(b => b[1][c])));
    return table(['Reward at β = 1', 'entropy', 'adaptive', 'variance', 'mutual info'], batches.map(([n, t]) => [n, ...cols.map((c, i) => (t[c] === best[i] ? { best: 1, v: t[c].toFixed(2) } : t[c].toFixed(2)))])) + `<br>${dl([['This model used', model().regularizer.replace(/_/g, ' ')]])}`;
  },
  j_windows: o => table(['', 'today', 'nearest level'], o.assets.map((a, i) => [ASSETS[i], a.x[W - 1].toFixed(2), FIB[a.near]])),
  j_heads: o => table(['', 'Bounce', 'Break', 'Hover', 'μ', 'σ'], o.assets.map((a, i) => [ASSETS[i], ...a.pi.map(pct), num(a.mu), num(a.sigma)])),
  j_corr: o => { const [i, j] = S.pair; return dl([[`${ASSETS[i]} and ${ASSETS[j]}`, o.R[i][j].toFixed(3)]]) + '<br>' + table(['L<sub>R</sub>', ...ASSETS.map(a => a.slice(-1))], o.L.map((r, k) => [ASSETS[k], ...r.map(v => num(v, 2))])); },
  j_cov: o => table(['', 'σ, true', 'diagonal of C'], o.assets.map((a, i) => [ASSETS[i], num(a.sigma, 4), num(o.chol[i][i], 4)])),
  j_output: o => { const [i, j] = S.pair; return dl([['Pair', `${ASSETS[i]} and ${ASSETS[j]}`], ['Correlation', o.R[i][j].toFixed(3)]]); },
};

function renderLive() {
  const box = $('live');
  if (box && LIVE[S.selected]) box.innerHTML = LIVE[S.selected](out);
}

function openPart(id, focus = false) {
  S.selected = id;
  const c = COMP[id], src = CONTENT.source, kind = S.view === 'joint' ? 'joint' : model().gate_inputs === 'h' ? 'single_h' : 'single_features';
  const url = r => `${src.repo}/blob/${src.commit}/${r.file}#L${r.lines[0]}-L${r.lines[1]}`;
  const size = [...c.shapes, ...(c.params && c.params[kind] ? [['Parameters', c.params[kind].toLocaleString('en')]] : [])];
  $('detail').innerHTML = `<h2>${c.title}</h2><p>${c.summary}</p>`
    + (LIVE[id] ? '<h3>Right now</h3><div id="live"></div>' : '')
    + `<h3>Math</h3>${c.math.map(m => `<div class="eq"><div>${tex(m.tex)}</div><p>${m.note}</p></div>`).join('')}`
    + `<h3>Size</h3>${dl(size)}`
    + (c.issues.length ? `<h3>Good to know</h3><ul>${c.issues.map(([k, t]) => `<li>${t}${k ? ` (${k})` : ''}</li>`).join('')}</ul>` : '')
    + `<h3>Where to find it</h3><ul>${c.code.map(r => `<li><a href="${url(r)}" target="_blank" rel="noopener">${r.label}</a>, ${r.file.split('/').pop()} line ${r.lines[0]}</li>`).join('')}<li>Paper: ${c.paper}</li></ul>`;
  $('detail').scrollTop = 0;
  svg.querySelectorAll('.part').forEach(p => { p.classList.toggle('on', p.dataset.id === id); if (p.dataset.id === id) p.setAttribute('aria-current', 'true'); else p.removeAttribute('aria-current'); });
  renderLive();
  if (focus) $('detail').focus({ preventScroll: true });
}
