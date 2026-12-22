// Open the built page in headless Chromium and use every part of it.
//   npm i playwright && npx playwright install --only-shell chromium     (in a scratch folder)
//   NODE_PATH=<scratch>/node_modules node test_page.mjs <page.html> [folder for screenshots]
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
const { chromium } = createRequire(process.env.NODE_PATH + '/')('playwright');
const [page_, shots] = process.argv.slice(2);
const browser = await chromium.launch(), problems = [];
const fail = m => problems.push(m);

async function open(options) {
  const context = await browser.newContext({ viewport: { width: 1600, height: 1000 }, ...options });
  const p = await context.newPage();
  p.on('console', m => m.type() === 'error' && fail('console: ' + m.text()));
  p.on('pageerror', e => fail('page: ' + e.message));
  p.on('request', r => /^https?:/.test(r.url()) && fail('network request: ' + r.url()));
  await p.goto('file://' + resolve(page_));
  return p;
}

/* Pairs of diagram labels that overlap, and labels outside the drawing. */
const overlaps = () => {
  const box = document.getElementById('net').getBoundingClientRect();
  const all = [...document.querySelectorAll('#net text')].filter(t => t.textContent && getComputedStyle(t).display !== 'none')
    .map(t => ({ s: t.textContent, r: t.getBoundingClientRect() }));
  const out = all.filter(a => a.r.left < box.left - 1 || a.r.right > box.right + 1 || a.r.bottom > box.bottom + 1).map(a => 'outside: ' + a.s);
  all.forEach((a, i) => all.slice(i + 1).forEach(b => {
    const w = Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left), h = Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top);
    if (w > 1 && h > 4) out.push(`${a.s} / ${b.s}`);
  }));
  return out;
};

async function components() {
  const p = await open();
  let n = 0;
  for (const [view, model] of [['single', 'baseline'], ['single', 'rv_features'], ['joint', null]]) {
    await p.click(`[data-view=${view}]`);
    if (model) await p.selectOption('#model', model);
    const ids = await p.$$eval('#net .part', e => e.map(x => x.dataset.id));
    const expected = await p.evaluate(v => Object.keys(CONTENT.components).filter(k => k.startsWith('j_') === (v === 'joint')), view);
    expected.filter(k => !ids.includes(k)).forEach(k => fail(`${k} is not in the ${view} diagram`));
    for (const id of ids) {
      // The hit area can be covered by an inner part, so click near its top left corner.
      await p.locator(`[data-id="${id}"] > .hit`).click({ position: { x: 6, y: 6 }, force: true });
      const d = await p.evaluate(i => ({ selected: S.selected, title: document.querySelector('#detail h2').textContent, want: COMP[i].title,
        eq: document.querySelectorAll('#detail .katex').length, eqs: COMP[i].math.length, bad: document.querySelectorAll('#detail .katex-error').length,
        text: document.getElementById('detail').innerText }), id);
      if (d.selected !== id || d.title !== d.want) fail(`click on ${id} opened ${d.selected}`);
      if (d.eq < d.eqs || d.bad) fail(`${id}: ${d.eq} of ${d.eqs} formulas, ${d.bad} errors`);
      if (/undefined|NaN|Infinity|\$|\\[a-z]/.test(d.text)) fail(`${id}: broken text`);
      n++;
    }
    for (const o of await p.evaluate(overlaps)) fail(`${view} ${model ?? ''}: label overlap ${o}`);
    if (shots) await p.screenshot({ path: `${shots}/${view}-${model}.png` });
  }
  console.log(`${n} parts clicked`);
}

async function controls() {
  const p = await open();
  // The views share the slider values, so use different ones in each.
  for (const [view, pos, mom, vol] of [['single', .1, 2, 2.5], ['joint', .9, -2, .4]]) {
    await p.click(`[data-view=${view}]`);
    const pi = () => p.evaluate(() => JSON.stringify(out.pi || out.assets.map(a => a.pi)));
    const set = (id, v) => p.$eval(id, (e, x) => { e.value = x; e.dispatchEvent(new Event('input')); }, v);
    for (const [id, v] of [['position', pos], ['momentum', mom], ['volatility', vol], ['temperature', 5]]) {
      const before = await pi();
      await set('#s-' + id, v);
      if (await pi() === before) fail(`${view}: slider ${id} changes nothing`);
    }
    const x = await p.evaluate(() => (out.x || out.assets[0].x).at(-1));
    if (Math.abs(x - pos) > 1e-6) fail(`${view}: position slider says ${pos}, the window ends at ${x}`);
    await p.click('#roll');
    await p.waitForFunction(() => !S.rolling && S.windows, null, { timeout: 25000 });
    if (view === 'single' && await p.$$eval('[data-id=rollout] g rect', e => e.length) < 60) fail('rollout strip is not complete');
    if (await p.evaluate(() => windows().flat().some(v => !Number.isFinite(v)))) fail(`${view}: rollout gave invalid prices`);
  }
  await p.uncheck('#use-corr');
  if (await p.evaluate(() => out.R[0][1]) !== 0) fail('correlation switch does not work');
  await p.locator('[data-id=j_corr] g').nth(6).click();
  if ((await p.evaluate(() => S.pair.join())) !== '1,2') fail('choosing a pair does not work');
}

async function tour() {
  const p = await open({ reducedMotion: 'reduce' });
  for (const view of ['single', 'joint']) {
    await p.click(`[data-view=${view}]`);
    const steps = await p.evaluate(v => CONTENT.tours[v], view);
    for (const id of steps) { await p.click('#next'); if (await p.evaluate(() => S.selected) !== id) fail(`tour: expected ${id}`); }
    if (!(await p.isDisabled('#next'))) fail('tour does not end');
  }
  await p.click('[data-view=single]');
  await p.focus('[data-id=mixer]'); await p.keyboard.press('Enter');
  if (await p.evaluate(() => S.selected) !== 'mixer') fail('keyboard does not open a part');
}

async function animation() {
  const p = await open();
  await p.click('#play');
  await p.waitForSelector('.pulse', { state: 'attached', timeout: 3000 });
  await p.waitForFunction(() => S.selected === 'fib', null, { timeout: 15000 });
  await p.click('#play');
  if (await p.evaluate(() => timer) !== null) fail('pause does not work');
}

async function looks() {
  const dark = await open({ colorScheme: 'dark' });
  if (shots) await dark.screenshot({ path: `${shots}/dark.png` });
  const phone = await open({ viewport: { width: 390, height: 844 } });
  if (await phone.evaluate(() => document.documentElement.scrollWidth > innerWidth)) fail('phone: page scrolls sideways');
  if (shots) await phone.screenshot({ path: `${shots}/phone.png`, fullPage: true });
}

await Promise.all([components(), controls(), tour(), animation(), looks()].map(t => t.catch(e => fail(e.message.split('\n')[0]))));
await browser.close();
console.log(problems.length ? `${problems.length} problems\n- ${[...new Set(problems)].join('\n- ')}` : 'no problems');
process.exit(problems.length ? 1 : 0);
