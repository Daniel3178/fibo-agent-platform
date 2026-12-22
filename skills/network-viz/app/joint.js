/* Portfolio diagram. */
function drawJoint(names, onAsset, onPair) {
  svg.replaceChildren();
  svg.setAttribute('viewBox', '0 0 1240 622');
  const cy = [92, 217, 342, 467], N = names.length, wires = {};
  const wIn = cy.map(y => wire(`M196,${y} H222`)), wZ = cy.map(y => wire(`M278,${y} H300`));
  const wCtx = cy.map(y => wire(curve(380, y, 430, 280))), wBack = cy.map(y => wire(curve(450, 280, 486, y)));
  const wDirect = cy.map(y => wire(`M380,${y} H486`)), wState = cy.map(y => wire(`M648,${y} H676`));
  const wSig = cy.map(y => wire(curve(866, y, 910, 256)));
  const wCorr = wire('M976,374 V348'), wCov = wire('M1042,262 H1076');
  const wLoss = wire('M1146,176 V112', 'train');
  const wRoll = wire('M1220,262 H1232 V584 H108 V520');

  let g = part('j_windows', 20, 34, 176, 486, 'Price windows, one per asset');
  text(28, 26, 'Four stocks', 's');
  const charts = cy.map((y, i) => {
    const a = el('g', { tabindex: 0, role: 'button', 'aria-label': `Move ${names[i]} with the sliders`, class: 'asset' }, g);
    const box = el('rect', { x: 26, y: y - 52, width: 164, height: 104, rx: 8, class: 'hit' }, a);
    FIB.forEach(r => el('line', { x1: 34, x2: 182, y1: y + 42 - r * 70, y2: y + 42 - r * 70, class: 'level' }, a));
    text(34, y - 38, names[i], 's', a);
    a.addEventListener('click', () => onAsset(i));
    a.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); e.stopPropagation(); onAsset(i); } });
    return { draw: chart(a, 34, y - 28, 148, 70), box };
  });

  g = part('j_encoder', 222, 34, 56, 486, 'Shared encoder', svg, true);
  text(0, 0, 'Encoder, same weights for all', 't', g, 'middle').setAttribute('transform', 'translate(255 277) rotate(-90)');
  const zs = cy.map(y => cells(16, 304, y - 10, 9, 2, 8, svg));
  text(342, 26, 'Summaries Z', 's', svg, 'middle');

  g = part('j_context', 418, 176, 44, 208, 'Portfolio context');
  text(440, 168, 'Context', 's', svg, 'middle');
  const setCtx = cells(16, 434, 190, 10, 2, 1, g);

  g = part('j_state', 482, 34, 170, 486, 'State of each asset');
  text(567, 26, 'States h', 's', svg, 'middle');
  const states = cy.map(y => [cells(16, 490, y - 7, 6, 1, 8, g), cells(7, 554, y - 7, 6, 1, 4, g), cells(16, 590, y - 7, 6, 1, 8, g)]);
  cy.forEach(y => { text(490, y + 26, 'Z', 's', g); text(554, y + 26, 'f', 's', g); text(590, y + 26, 'context', 's', g); });

  g = part('j_heads', 676, 34, 190, 486, 'Shared gate and experts', svg, true);
  text(771, 26, 'Gate and experts', 's', svg, 'middle');
  const heads = cy.map((y, i) => {
    const segs = [0, 1, 2].map(k => el('rect', { y: y - 14, height: 16, class: 'e' + k, rx: 2 }, g));
    const t = text(688, y + 26, '', 's', g), top = text(688, y - 24, '', 's', g);
    return a => {
      let x = 688;
      a.pi.forEach((p, k) => { const w = p * 166; set(segs[k], { x, width: Math.max(w - 2, 0) }); x += w; });
      const m = a.pi.indexOf(Math.max(...a.pi));
      top.textContent = `${EXPERTS[m]} ${pct(a.pi[m])}`;
      t.textContent = `μ ${num(a.mu, 3)}   σ ${num(a.sigma, 3)}`;
    };
  });

  function matrix(id, x, y, label, title, clickable) {
    const p = part(id, x - 6, y - 6, 132, 154, label);
    text(x + 60, y - 16, title, 's', svg, 'middle');
    names.forEach((n, i) => text(x + 14 + i * 30, y + 138, n.slice(-1), 's', p, 'middle'));
    const rects = [];
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      const c = el('g', {}, p), r = el('rect', { x: x + j * 30, y: y + i * 30, width: 28, height: 28, rx: 3 }, c);
      const t = text(x + 14 + j * 30, y + 19 + i * 30, '', '', c, 'middle');
      t.style.fontSize = '14px';
      if (clickable && i !== j) c.addEventListener('click', () => onPair(i, j));
      rects.push([r, t]);
    }
    return (M, fmt) => {
      const top = Math.max(...M.flat().map(Math.abs));
      M.flat().forEach((v, k) => {
        const s = Math.abs(v) / top;
        rects[k][0].setAttribute('fill', `rgba(var(--cell), ${(0.06 + 0.8 * s).toFixed(3)})`);
        rects[k][1].textContent = fmt(v);
        rects[k][1].style.fill = s > 0.5 ? 'var(--panel)' : 'var(--ink)';
      });
    };
  }
  const setCov = matrix('j_cov', 916, 196, 'Joint covariance', 'Covariance ×10⁴', false);
  const setR = matrix('j_corr', 916, 408, 'Learned correlation', 'Learned correlation', true);

  g = part('j_output', 1076, 176, 144, 176, 'Correlated next-day moves', svg, true);
  const title = text(1148, 372, '', 's', svg, 'middle');
  el('line', { x1: 1084, x2: 1212, y1: 262, y2: 262, class: 'axis' }, g);
  el('line', { x1: 1148, x2: 1148, y1: 184, y2: 344, class: 'axis' }, g);
  const dots = Array.from({ length: 200 }, () => el('circle', { r: 1.8, class: 'ink', opacity: 0.45 }, g));
  const ell = [1.177, 2.146].map(() => el('path', { class: 'price', 'stroke-width': 2 }, g));

  g = part('j_nll', 1076, 52, 144, 60, 'Joint likelihood loss', svg, true);
  text(1148, 78, 'Joint likelihood', 't', g, 'middle'); text(1148, 97, 'training only', 's', g, 'middle');
  text(120, 608, 'Roll out: add the new prices, drop the oldest, scale again', 's');
  EXPERTS.forEach((n, k) => { el('rect', { x: 676 + k * 82, y: 531, width: 11, height: 11, rx: 3, class: 'e' + k }); text(692 + k * 82, 542, n, 's'); });

  Object.assign(wires, { j_windows: wIn, j_encoder: wZ, j_context: [...wCtx, ...wBack], j_state: wState, j_heads: wSig, j_corr: [wCorr], j_cov: [wCov], j_output: [wRoll], j_nll: [wLoss] });

  return {
    wires,
    update(o, model, draws, asset, pair) {
      o.assets.forEach((a, i) => {
        charts[i].draw(a.x); charts[i].box.style.stroke = i === asset ? 'var(--ink)' : '';
        zs[i](a.z); heads[i](a);
        states[i][0](a.z); states[i][1](a.f); states[i][2](o.context);
      });
      setCtx(o.context);
      setCov(o.cov, v => (v * 1e4).toFixed(0)); setR(o.R, v => (v > 0.995 ? '1' : v.toFixed(2).replace(/^0/, '')));
      const [i, j] = pair, C = o.chol, scale = 60 / (2.5 * Math.max(o.assets[i].sigma, o.assets[j].sigma));
      const at = e => [i, j].map(a => C[a].reduce((s, c, k) => s + c * e[k], 0));
      draws.forEach((e, n) => { const [u, v] = at(e); set(dots[n], { cx: 1148 + Math.max(-66, Math.min(66, u * scale)), cy: 262 - Math.max(-80, Math.min(80, v * scale)) }); });
      const sxx = o.cov[i][i], sxy = o.cov[i][j], syy = o.cov[j][j], l11 = Math.sqrt(sxx), l21 = sxy / l11, l22 = Math.sqrt(Math.max(syy - l21 * l21, 0));
      ell.forEach((e, n) => {
        const r = [1.177, 2.146][n];
        e.setAttribute('d', pathOf(Array.from({ length: 73 }, (_, a) => { const t = a / 72 * 2 * Math.PI, u = r * Math.cos(t), v = r * Math.sin(t); return [1148 + l11 * u * scale, 262 - (l21 * u + l22 * v) * scale]; })));
      });
      title.textContent = `Moves of ${names[i].slice(-1)} and ${names[j].slice(-1)}`;
    },
  };
}
