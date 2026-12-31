// The look of this course: deep water, warm and cold numbers, and a model small enough to show whole.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fig, R } from './fig.mjs';
const bad = [];
export const complaints = bad;
export const draw = (code, w, h, alt = '') => fig(code, { w, h, alt, name: 'look: ' + String(code).slice(0, 60) }, m => bad.push(m));
export const css = root => ['base.css', 'look.css'].map(f => readFileSync(join(root, 'assets', f), 'utf8')).join('\n');
export const top = [['lab', 'Minnow'], ['calculators', 'Calculators'], ['gpu-table', 'GPUs'], ['provider-table', 'Providers'], ['review', 'Review']];

// one wide picture for each part, drawn from real numbers where there are any
const scenes = [null,
  [({ tokens, grid, bars, arrow, t, R }) => {
    const p = tokens(14, 20, ['Zoya', ' is', ' a'], { size: 19 }); const names = Object.values(R.weights.embed_names).slice(4, 7);
    names.forEach((v, i) => { arrow(p[i].b, [p[i].b[0], 84], {}); }); grid(14, 92, range(8).map(r => range(8).map(c => R.weights.q_proj_1[r][c])), { cell: 25 });
    t(114, 318, 'numbers the model learned', { size: 15, c: 'soft' }); arrow([232, 192], [330, 192], { sw: 3, c: 'pos' });
    bars(330, 74, [['do...', .994, 'hot'], ['t...', .005], ['s...', .001]], { w: 200, lw: 104, rh: 58, size: 19, fmt: v => (v * 100).toFixed(1) + '%' });
    t(482, 318, 'how likely each next piece is: do(ctor)', { size: 15, c: 'soft' }); }, 'Three words become a grid of numbers, and the grid becomes a probability for each next word.'],
  [({ grid, t, R }) => { const a = R.attention['Asha was hungry. Ravi gave Asha some'], N = a.tokens.length, c = Math.min(23, 292 / N); [['2.1', 22], ['3.4', 384]].forEach(([k, x], i) => { const m = a.heads[k]; m.forEach((r, y) => grid(x, 8 + y * c, [r.slice(0, y + 1)], { cell: c, max: .8 })); }); t(168, 318, 'one head of block 2', { size: 15, c: 'soft' }); t(530, 318, 'one head of block 3', { size: 15, c: 'soft' }); }, 'Two triangles of warm squares: which earlier tokens each token looks at, in two heads of Minnow.'],
  [({ plot, t, dot, arrow, R }) => { const L = R.log.map(([s, , h]) => [s + 1, h]); const q = plot(60, 34, 620, 220, [{ p: L, c: 'pos', sw: 4 }], { xlog: true, y0: 0, y1: 6.4, xt: [[1, '1'], [100, '100'], [1000, '1,000'], [5000, '5,000']], yt: [[0], [2], [4], [6]], xl: 'steps of training', yl: 'loss: how wrong the guesses are' });
    [[1, L[0][1], 'Asha at at at at at', 26, 2, 'start'], [201, L[2][1], 'Asha went to the\nwell. He lost', -10, -56, 'end'], [5000, L.at(-1)[1], 'Asha went to the hill.\nShe lost a silver coin.', 0, -54, 'end']].forEach(([a, b, s, dx, dy, an]) => { const p = q.at(a, b); dot(...p, 8, 'hot'); t(p[0] + dx, p[1] + dy + 6, s, { size: 18, c: 'sand', a: an }); }); }, 'The loss of Minnow falls while the text it writes turns from noise into a sentence.'],
  [({ minnow, whale, t }) => { minnow(50, 214, .55); t(50, 262, '0.1 billion\nweights', { size: 15, c: 'soft' }); minnow(156, 206, 1.25); t(156, 262, '8 billion', { size: 15, c: 'soft' }); whale(300, 190, .62, { c: 'neg' }); t(300, 262, '120 billion', { size: 15, c: 'soft' }); whale(545, 140, 1.55, { c: 'neg' }); t(545, 262, '2,800 billion', { size: 15, c: 'soft' }); t(360, 318, 'all of these can be downloaded today', { size: 16, c: 'sand' }); }, 'Four fish from very small to a whale: open models from 0.1 to 2,800 billion weights.'],
  [({ grid, t, R }) => { const G = R.weights.down_proj_2; grid(20, 34, G.slice(0, 12), { cell: 20 }); t(180, 306, 'the model you downloaded: frozen', { size: 16, c: 'soft' }); t(374, 162, '+', { size: 44, b: true }); const A = range(12, i => [Math.sin(i * 2.1) * .8, Math.cos(i * 1.7) * .9]), B = [range(16, i => Math.sin(i * 1.3) * .9), range(16, i => Math.cos(i * 2.3) * .7)]; grid(412, 34, A, { cell: 20, max: 1 }); grid(470, 34, B, { cw: 14, ch: 20, max: 1 }); t(560, 122, 'two thin tables\nthat learn', { size: 17, c: 'hot' }); }, 'A large frozen grid plus two thin grids that learn: LoRA.'],
  [({ time, t }) => { time(10, 22, 700, [['Asha', [[0, 2, 'neg', 'read'], [2, 9, 'pos', 'write']]], ['Ravi', [[1, 2.4, 'neg', 'read'], [2.4, 6, 'pos', 'write']]], ['Meera', [[6, 7.6, 'neg', 'read'], [7.6, 13, 'pos', 'write']]], ['Kabir', [[2.4, 5.4, 'neg', 'read'], [5.4, 14, 'pos', 'write']]], ['Zoya', [[9, 10.2, 'neg', 'read'], [10.2, 14, 'pos', 'write']]]], { lw: 84, rh: 50, size: 17, end: 14 }); }, 'Five people share one GPU: each request is first read, then written, and a new one starts as soon as a seat is free.'],
  [({ stack, t, chip }) => { const G = [['L4', 24], ['RTX 5090', 32], ['L40S', 48], ['H100', 80], ['RTX PRO 6000', 96], ['H200', 141], ['B200', 180], ['Rubin', 288], ['MI455X', 432]]; G.forEach(([n, g], i) => { const y = 8 + i * 33; t(136, y + 18, n, { a: 'end', size: 16 }); stack(148, y, 500 * g / 432, 24, [['', g, i === 8 || i === 7 ? 'hot' : i < 2 ? 'sand' : 'neg']]); t(156 + 500 * g / 432, y + 18, g + ' GB', { a: 'start', size: 15, c: 'soft', mono: true }); }); }, 'Memory of nine GPUs drawn to scale, from 24 to 432 gigabytes.'],
  [({ box, minnow, whale, chip, rack, t, arrow }) => { box(18, 128, 124, 78, '', { r: 8 }); minnow(80, 166, 1.1); box(6, 208, 148, 12, '', { fill: 'soft', r: 5 }); t(80, 252, 'your laptop', { size: 16, c: 'soft' }); arrow([162, 170], [204, 170]); chip(214, 118, 150, 100, { hbm: 3 }); t(289, 252, 'one GPU', { size: 16, c: 'soft' }); arrow([374, 170], [416, 170]); for (let i = 0; i < 3; i++) rack(428 + i * 98, 44, 86, 8, { gpus: 4, sh: 23 }); t(569, 270, 'many machines, one model', { size: 16, c: 'soft' }); }, 'A small model on a laptop, one on a single GPU, and a large one spread over three racks.']];
const range = (n, f = i => i) => Array.from({ length: n }, (_, i) => f(i));
export const scene = n => `<div class="sc">${draw(scenes[n][0], 720, 330, scenes[n][1])}</div>`;

const groups = (p, title) => `<div class="gr">${p.groups.map(([g, ids]) => `<div><h3>${g}</h3><ol class="map">${ids.filter(id => title[id]).map(id => `<li data-id="${id}"><a href="${id}.html">${title[id]}</a></li>`).join('')}</ol></div>`).join('')}</div>`;
const go = p => `<div class="go"><a class="btn" href="${p.lessons[0]}.html">Start part ${p.n}</a><p class="prog" data-part="${p.lessons.join(' ')}">${p.lessons.length} lessons</p></div>`;
export const homeParts = (ps, title) => `<div>${ps.map(p => `<section class="act d${p.n}" aria-labelledby="h-${p.id}"><div class="wrap"><div class="ah">${scene(p.n)}<div><p class="where">Part ${p.n}</p><h2 id="h-${p.id}" class="big"><a href="part-${p.n}.html">${p.title}</a></h2><p class="blurb">${p.blurb}</p>${go(p)}</div></div>${groups(p, title)}</div></section>`).join('')}</div>`;

const card = x => `<li data-id="${x.id}"><a href="${x.id}.html"><span class="panel"><span class="pv" style="display:block">${x.scenes[0]?.svg ?? ''}</span></span><b>${x.title}</b></a><p>${x.lead}</p></li>`;
export const chapter = (p, all, pages) => {
  const i = all.indexOf(p), prev = all[i - 1], next = all[i + 1];
  return `<article class="chap"><div class="chead d${p.n}"><header class="lh"><p class="where">Part ${p.n} of ${all.length}</p><h1>${p.title}</h1><p class="lead">${p.blurb}</p>${go(p)}</header>${scene(p.n)}</div>
${p.groups.map(([g, ids]) => `<section class="cg"><h2>${g}</h2><ol class="cards">${ids.map(id => pages.find(y => y.id === id)).filter(Boolean).map(card).join('')}</ol></section>`).join('')}
<div class="pn">${prev ? `<a rel="prev" href="part-${prev.n}.html"><small>Part ${prev.n}</small>${prev.title}</a>` : ''}${next ? `<a rel="next" href="part-${next.n}.html"><small>Part ${next.n}</small>${next.title}</a>` : ''}</div></article>`;
};
export const home = {};
