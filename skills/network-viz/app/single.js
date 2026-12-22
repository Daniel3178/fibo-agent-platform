/* Single-asset diagram. Draws it once and updates it from the model's values. */
function drawSingle() {
  svg.replaceChildren();
  svg.setAttribute('viewBox', '0 0 1240 690');
  const Y = v => 470 - v * 250, wires = {};

  // Fibonacci levels leave the chart and become the feature wires.
  const levelLines = FIB.map(r => el('path', { class: 'level' }));
  FIB.forEach((r, k) => (levelLines[k].setAttribute('d', `M30,${Y(r)} H352`)));
  const fibWires = FIB.map((r, k) => wire(curve(400, Y(r), 452, 380 + (6 - k) * 8)));

  wires.window = [wire('M155,206 V178'), wire('M280,96 C330,96 400,96 452,150')];
  const priceWire = wire('M16,345 V22 H557 V52'), stateWire = wire('M470,150 C500,150 500,120 528,120');
  const toExperts = [262, 362, 462].map(y => wire(curve(470, 276, 540, y)));
  const piWire = wire('M820,128 H850 C880,128 900,200 900,326');
  const expertWires = [262, 362, 462].map((y, k) => wire(curve(790, y, 870, 362 + (k - 1) * 8), 'w' + k));
  const outWire = wire('M930,362 H1000');
  const rollWire = wire('M1200,488 V544 H270 V488');
  const trainWires = [wire('M812,96 C850,96 850,72 888,72', 'train'), wire('M1150,206 V168', 'train'),
    wire('M1022,72 H1078', 'train'), wire('M1150,112 V96', 'train')];

  let g = part('window', 24, 206, 268, 280, 'Price window');
  text(34, 508, '252 days, scaled 0 to 1', 's', g);
  const setChart = chart(g, 30, 220, 250, 250);

  g = part('fib', 298, 206, 112, 280, 'Fibonacci distances');
  text(358, 508, 'Distances', 's', g, 'middle');
  el('line', { x1: 380, x2: 380, y1: 214, y2: 476, class: 'axis' }, g);
  const fibBars = FIB.map(r => el('rect', { y: Y(r) - 5, height: 10, rx: 2, class: 'ink' }, g));
  FIB.forEach(r => text(302, Y(r) - 5, r.toString().replace(/^0\./, '.'), 's', g));

  g = part('encoder', 24, 40, 268, 138, 'Encoder', svg, true);
  text(38, 64, 'Encoder', 't', g);
  text(38, 152, '64 units', 's', g); text(208, 152, '32 units', 's', g);
  const setE1 = cells(64, 38, 86, 8, 1.5, 16, g), setZ = cells(32, 208, 86, 8, 1.5, 8, g);

  g = part('state', 440, 112, 42, 336, 'State h');
  text(461, 466, 'h', 't', g, 'middle');
  const setHz = cells(32, 453, 120, 7, 1, 1, g), setHf = cells(7, 453, 380, 7, 1, 1, g);
  text(488, 200, 'Z', 's', g); text(488, 412, 'f', 's', g);

  const gate = part('gate', 520, 40, 300, 150, 'Gating network', svg, true);
  text(534, 64, 'Gate', 't', gate);
  g = part('gate_inputs', 528, 72, 62, 110, 'Gate inputs', gate);
  const gateAxis = el('line', { x1: 534, x2: 584, y1: 116, y2: 116, class: 'axis' }, g);
  let gateBars = [];
  text(559, 178, 'input', 's', g, 'middle');
  g = part('swiglu', 596, 72, 84, 110, 'SwiGLU layer', gate);
  const setSw = cells(64, 602, 78, 5, 1, 5, g), setVal = cells(64, 645, 78, 5, 1, 5, g);
  text(638, 120, '×', 's', g, 'middle'); text(638, 178, 'SwiGLU', 's', g, 'middle');
  g = part('residual', 686, 72, 48, 110, 'Residual block', gate);
  const setQ2 = cells(64, 695, 78, 5, 1, 5, g);
  text(710, 178, '+ res.', 's', g, 'middle');
  g = part('softmax', 740, 48, 74, 134, 'Softmax and temperature', gate);
  const tempText = text(777, 66, '', 's', g, 'middle');
  const piBars = [0, 1, 2].map(k => el('rect', { x: 750 + k * 19, width: 15, rx: 3, class: 'e' + k }, g));
  text(777, 178, 'softmax', 's', g, 'middle');

  const DX = 0.3, ex = [262, 362, 462].map((cy, k) => {
    const id = ['bounce', 'break', 'hover'][k];
    const p = part(id, 540, cy - 44, 250, 88, EXPERTS[k] + ' expert', svg, true);
    el('rect', { x: 552, y: cy - 32, width: 11, height: 11, rx: 3, class: 'e' + k }, p);
    text(569, cy - 22, EXPERTS[k], 't', p);
    const stats = [text(552, cy + 8, '', 's', p), text(552, cy + 30, '', 's', p)];
    const X = v => 716 + (v / DX) * 66;
    el('line', { x1: 650, x2: 782, y1: cy + 30, y2: cy + 30, class: 'axis' }, p);
    el('line', { x1: 716, x2: 716, y1: cy - 30, y2: cy + 34, class: 'axis' }, p);
    const fill = el('path', { class: 'e' + k, opacity: 0.14 }, p), c = el('path', { class: 'wire w' + k, style: 'stroke-width: 2' }, p);
    return (mu, sd) => {
      const pts = Array.from({ length: 133 }, (_, i) => -DX + (i / 132) * 2 * DX).map(v => [X(v), cy + 30 - 56 * bell(v, mu, sd)]);
      c.setAttribute('d', pathOf(pts)); fill.setAttribute('d', pathOf(pts) + `V${cy + 30} H650 Z`);
      stats[0].textContent = 'μ ' + num(mu, 4); stats[1].textContent = 'σ ' + num(sd, 4);
    };
  });
  text(665, 530, 'proposed move for tomorrow', 's', svg, 'middle');

  g = part('mixer', 864, 326, 72, 72, 'Blending the experts');
  el('circle', { cx: 900, cy: 362, r: 28, class: 'ground' }, g);
  text(900, 370, 'Σ', 't', g, 'middle').style.fontSize = '24px';
  const shares = [0, 1, 2].map(k => text(828, [252, 350, 482][k], '', 'halo', svg, 'middle'));

  g = part('output', 1000, 206, 212, 280, 'Next-day distribution');
  FIB.forEach(r => el('line', { x1: 1010, x2: 1200, y1: Y(r), y2: Y(r), class: 'level' }, g));
  const density = el('path', { class: 'curve ink', stroke: 'var(--ink)' }, g);
  const today = el('line', { x1: 1004, x2: 1200, class: 'price', 'stroke-dasharray': '6 4', 'stroke-width': 1.5 }, g);
  const todayText = text(1200, 0, 'today', 's', g, 'end');
  const sampleDot = el('circle', { class: 'dot', r: 6, cx: 1010, cy: -50 }, g);
  text(1106, 508, 'Tomorrow’s price', 's', g, 'middle');

  g = part('gate_reward', 888, 44, 134, 56, 'Gate reward', svg, true);
  text(955, 68, 'Gate reward', 't', g, 'middle'); text(955, 89, 'training only', 's', g, 'middle');
  g = part('total_loss', 1078, 44, 134, 52, 'Total loss', svg, true);
  text(1145, 67, 'Total loss', 't', g, 'middle'); text(1145, 87, 'training only', 's', g, 'middle');
  g = part('nll', 1078, 112, 134, 56, 'Likelihood loss', svg, true);
  text(1145, 136, 'Likelihood', 't', g, 'middle'); text(1145, 157, 'training only', 's', g, 'middle');

  g = part('rollout', 292, 556, 920, 128, 'Rolling out a path');
  text(304, 578, 'Gate weights along a simulated path', 't', g);
  const legendX = [700, 792, 872];
  EXPERTS.forEach((n, k) => {
    el('rect', { x: legendX[k], y: 567, width: 11, height: 11, rx: 3, class: 'e' + k }, g);
    text(legendX[k] + 17, 578, n, 's', g);
  });
  const hint = text(304, 632, 'Press “Roll out 60 days” to feed the model its own prices.', 's', g);
  const strip = el('g', {}, g);
  text(30, 578, 'Add the new price,', 's'); text(30, 598, 'drop the oldest,', 's'); text(30, 618, 'scale again', 's');

  Object.assign(wires, { fib: [...levelLines, ...fibWires], encoder: [wires.window[1]], state: [stateWire, ...toExperts],
    gate: [piWire], bounce: [expertWires[0]], break: [expertWires[1]], hover: [expertWires[2]], mixer: [outWire],
    output: [rollWire], rollout: [rollWire], nll: [trainWires[1], trainWires[3]], gate_reward: [trainWires[0], trainWires[2]], total_loss: [trainWires[2], trainWires[3]] });
  wires.window = [wires.window[0]];

  function drawGateInput(values, mode) {
    gateBars.forEach(b => b.remove());
    const n = values.length, w = 50 / n, top = mode === 'features' ? 5 : Math.max(...values.map(Math.abs));
    gateBars = values.map((v, i) => {
      const h = Math.max(1, Math.abs(v) / top * 36);
      return el('rect', { x: 534 + i * w, width: Math.max(w - 0.6, 0.8), y: v >= 0 ? 116 - h : 116, height: h, class: 'ink' }, gateAxis.parentNode);
    });
    priceWire.style.display = mode === 'h' ? 'none' : '';
    stateWire.style.display = mode === 'features' ? 'none' : '';
  }

  return {
    wires,
    update(o, model, sample) {
      setChart(o.x);
      levelLines.forEach((l, k) => l.classList.toggle('near', k === o.near));
      fibBars.forEach((b, k) => { const w = Math.abs(o.f[k]) * 26; set(b, { x: o.f[k] < 0 ? 380 - w : 380, width: Math.max(w, 1) }); });
      setE1(o.e1); setZ(o.z); setHz(o.z); setHf(o.f);
      drawGateInput(o.gateIn, model.gate_inputs);
      setSw(o.swish); setVal(o.value); setQ2(o.q2);
      tempText.textContent = 'T = ' + o.T.toFixed(1);
      piBars.forEach((b, k) => { const h = Math.max(2, o.pi[k] * 84); set(b, { y: 160 - h, height: h }); });
      ex.forEach((f, k) => f(o.experts.mu[k], o.experts.sigma[k]));
      expertWires.forEach((w, k) => { w.style.strokeWidth = 1 + o.pi[k] * 13; });
      shares.forEach((s, k) => { s.textContent = pct(o.pi[k]); });
      const xt = o.x[o.x.length - 1], span = 4 * o.sigma;
      const pts = Array.from({ length: 61 }, (_, i) => xt + o.mu - span + (i / 60) * 2 * span).map(v => [1010 + 150 * bell(v, xt + o.mu, o.sigma), Y(v)]);
      density.setAttribute('d', pathOf(pts) + 'Z');
      set(today, { y1: Y(xt), y2: Y(xt) }); set(todayText, { y: Y(xt) + (xt > 0.9 ? 18 : -6) });
      set(sampleDot, { cy: sample === undefined ? -50 : Y(sample) });
    },
    clearRoll() { strip.replaceChildren(); hint.style.display = ''; },
    addRoll(day, pi) {
      hint.style.display = 'none';
      let y = 672;
      pi.forEach((p, k) => {
        const h = p * 80;
        if (h > 0.4) el('rect', { x: 304 + day * 14.9, width: 12.9, y: y - h, height: Math.max(h - 1.5, 0.4), class: 'e' + k }, strip);
        y -= h;
      });
    },
  };
}
