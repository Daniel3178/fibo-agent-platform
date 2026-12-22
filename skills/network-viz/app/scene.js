/* Shared drawing helpers for the two diagrams. */
const NS = 'http://www.w3.org/2000/svg';
const svg = document.getElementById('net');
const EXPERTS = ['Bounce', 'Break', 'Hover'];
const pct = v => Math.round(v * 100) + '%';
const num = (v, d = 3) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);

function el(tag, attrs = {}, parent = svg, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent.append(e);
  return e;
}
const set = (e, attrs) => { for (const k in attrs) e.setAttribute(k, attrs[k]); };
const text = (x, y, s, cls = '', parent = svg, anchor = 'start') => el('text', { x, y, class: cls, 'text-anchor': anchor }, parent, s);
const wire = (d, cls = '') => el('path', { d, class: 'wire ' + cls });
const curve = (x1, y1, x2, y2) => `M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}`;

/* A clickable part. The hit area is drawn first, so children sit on top of it. */
function part(id, x, y, w, h, label, parent = svg, ground = false) {
  const g = el('g', { class: 'part', 'data-id': id, tabindex: 0, role: 'button', 'aria-label': label + ', show details' }, parent);
  if (ground) el('rect', { x, y, width: w, height: h, rx: 10, class: 'ground' }, g);
  el('rect', { x, y, width: w, height: h, rx: 10, class: 'hit' }, g);
  return g;
}

/* A block of cells whose darkness shows how active each unit is. */
function cells(n, x, y, size, gap, perRow, parent) {
  const rects = Array.from({ length: n }, (_, i) => el('rect', {
    x: x + (i % perRow) * (size + gap), y: y + Math.floor(i / perRow) * (size + gap), width: size, height: size, rx: 1.5 }, parent));
  return values => {
    const top = Math.max(...values.map(Math.abs), 1e-6);
    rects.forEach((r, i) => r.setAttribute('fill', `rgba(var(--cell), ${(0.1 + 0.9 * Math.abs(values[i]) / top).toFixed(3)})`));
  };
}

const pathOf = pts => 'M' + pts.map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join('L');
const bell = (v, mu, sd) => Math.exp(-0.5 * ((v - mu) / sd) ** 2);

function chart(parent, x, y, w, h) {
  const line = el('path', { class: 'price' }, parent), dot = el('circle', { class: 'dot', r: 5 }, parent);
  return xs => {
    const pts = xs.map((v, i) => [x + (i / (xs.length - 1)) * w, y + h - v * h]);
    line.setAttribute('d', pathOf(pts));
    set(dot, { cx: pts[pts.length - 1][0], cy: pts[pts.length - 1][1] });
  };
}
