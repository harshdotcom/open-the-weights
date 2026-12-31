// The drawing kit of this course: grids of numbers, bars, chips, curves and two kinds of fish.
// A figure is a few lines of drawing code inside a ```fig block in a lesson. No picture is a bitmap.
import { readFileSync, existsSync } from 'node:fs';
const W8 = JSON.parse(readFileSync(new URL('./font-widths.json', import.meta.url)));
const real = new URL('../lab/real.json', import.meta.url);
export const R = existsSync(real) ? JSON.parse(readFileSync(real)) : {};   // numbers taken from the real Minnow
export const textWidth = (s, size, mono) => { const w = mono ? W8.mono : W8.sans; let t = 0; for (const ch of String(s)) t += w[ch] ?? .62; return t * size; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const n1 = n => Math.round(n * 10) / 10;
const P = (...a) => a.map(v => typeof v === 'number' ? n1(v) : v).join(' ');
const neg = s => String(s).replace(/^-/, '\u2212');

export function fig(code, { w = 360, h = 230, name = 'figure', alt = '' } = {}, warn = console.warn) {
  const out = [], texts = [], edges = [];
  const put = s => out.push(s);
  const st = o => `${o.sw ? ` stroke-width="${o.sw}"` : ''}${o.dash ? ' stroke-dasharray="4 5"' : ''}${o.op !== undefined ? ` opacity="${o.op}"` : ''}`;
  const cls = (o, d = 'n') => `f-${o.fill ?? d} s-${o.c ?? (o.fill && o.line !== true ? 'n' : 'line')}`;
  const path = (d, o = {}) => put(`<path class="${cls(o)}" d="${d}"${st(o)}/>`);
  const line = (x1, y1, x2, y2, o = {}) => path(`M${P(x1, y1)}L${P(x2, y2)}`, o);
  const dot = (x, y, r = 4, c = 'pos') => put(`<circle class="f-${c}" cx="${n1(x)}" cy="${n1(y)}" r="${r}"/>`);
  const ring = (x, y, r, o = {}) => put(`<ellipse class="${cls(o)}" cx="${n1(x)}" cy="${n1(y)}" rx="${r}" ry="${o.ry ?? r}"${st(o)}/>`);
  // text: size 15 by default, middle of x, y is the base line. \n makes lines. b: bold. mono: numbers and code
  const t = (x, y, str, o = {}) => {
    const size = o.size ?? 15, mono = !!o.mono, anchor = { start: 'start', l: 'start', end: 'end', r: 'end' }[o.a ?? o.anchor] ?? 'middle';
    String(str).split('\n').forEach((ln, i) => {
      if (!ln.trim()) return;
      const tw = textWidth(ln, size, mono) * (o.b ? 1.04 : 1), yy = y + i * size * 1.28, x0 = anchor === 'middle' ? x - tw / 2 : anchor === 'end' ? x - tw : x;
      if (x0 < 0 || x0 + tw > w || yy > h - 1 || yy - size * .72 < 0) warn(`${name}: "${ln}" leaves the picture (x ${Math.round(x0)}..${Math.round(x0 + tw)} of ${w}, y ${Math.round(yy)} of ${h})`);
      if (size < 12) warn(`${name}: "${ln}" is smaller than 12`);
      const bb = [x0, yy - size * .7, x0 + tw, yy + size * .16];
      for (const [q, b] of texts) if (bb[0] < b[2] - 1 && bb[2] > b[0] + 1 && bb[1] < b[3] - 1 && bb[3] > b[1] + 1) warn(`${name}: "${ln}" overlaps "${q}"`);
      if (!o.free) for (const [bx, by, bw, bh, q] of edges) if (bb[0] < bx + bw - 1 && bb[2] > bx + 1 && bb[1] < by + bh - 1 && bb[3] > by + 1 && (bb[0] < bx || bb[2] > bx + bw || bb[1] < by - 1 || bb[3] > by + bh + 1)) warn(`${name}: "${ln}" crosses the edge of a box${q ? ` "${q}"` : ''}`);
      texts.push([ln, bb]);
      put(`<text class="${mono ? 'm' : 'h'} t-${o.c ?? 'ink'}${o.b ? ' b' : ''}" x="${n1(x)}" y="${n1(yy)}" font-size="${size}"${anchor === 'start' ? '' : ` text-anchor="${anchor}"`}>${esc(ln)}</text>`);
    });
  };
  // box: c line colour, fill, tc text colour, sub: a smaller second line. Returns the middles of its sides l r t b
  const box = (x, y, bw, bh, label, o = {}) => {
    put(`<rect class="${cls(o, 'card')}" x="${n1(x)}" y="${n1(y)}" width="${n1(bw)}" height="${n1(bh)}" rx="${o.r ?? 7}"${st(o)}/>`);
    if (x < 0 || y < 0 || x + bw > w + .5 || y + bh > h + .5) warn(`${name}: a box leaves the picture (${Math.round(x)},${Math.round(y)} ${Math.round(bw)}x${Math.round(bh)})`);
    edges.push([x, y, bw, bh, label]);
    const dark = ['pos', 'neg', 'hot', 'sand', 'soft'].includes(o.fill);
    if (label) {
      const size = o.size ?? 15, L = String(label).split('\n'), sub = o.sub ? String(o.sub).split('\n') : [], s2 = o.ss ?? 13, H = L.length * size * 1.28 + sub.length * s2 * 1.3, y0 = y + bh / 2 - H / 2 + size * .98;
      const tw = Math.max(...L.map(l => textWidth(l, size, o.mono) * (o.b ? 1.04 : 1)), ...sub.map(l => textWidth(l, s2, o.smono))); if (tw > bw - 6) warn(`${name}: "${label}" is ${Math.round(tw)} wide, its box ${Math.round(bw)}`);
      if (H > bh) warn(`${name}: "${label}" is too high for its box`);
      t(x + bw / 2, y0, label, { ...o, c: o.tc ?? (dark ? 'on' : 'ink'), size, free: true, a: 'm', op: undefined });
      if (sub.length) t(x + bw / 2, y0 + L.length * size * 1.28 - size * .98 + s2 * .98, o.sub, { size: s2, c: dark ? 'on' : 'soft', mono: o.smono, free: true });
    }
    return { x, y, w: bw, h: bh, l: [x, y + bh / 2], r: [x + bw, y + bh / 2], t: [x + bw / 2, y], b: [x + bw / 2, y + bh], c: [x + bw / 2, y + bh / 2] };
  };
  const arrow = (a, b, o = {}) => {
    const k = o.bend ?? 0, mx = (a[0] + b[0]) / 2 - (b[1] - a[1]) * k, my = (a[1] + b[1]) / 2 + (b[0] - a[0]) * k, g = Math.atan2(b[1] - my, b[0] - mx), s = o.head ?? 8, c = o.c ?? 'soft';
    const e = [b[0] - Math.cos(g) * s * .7, b[1] - Math.sin(g) * s * .7];
    path(`M${P(...a)}Q${P(mx, my, e[0], e[1])}`, { c, dash: o.dash, sw: o.sw });
    put(`<path class="f-${c}" d="M${P(...b)}L${P(b[0] + Math.cos(g + 2.7) * s, b[1] + Math.sin(g + 2.7) * s)}L${P(b[0] + Math.cos(g - 2.7) * s, b[1] + Math.sin(g - 2.7) * s)}Z"/>`);
    if (o.label) t((a[0] + b[0]) / 2 - (b[1] - a[1]) * k / 2 + (o.lx ?? 0), (a[1] + b[1]) / 2 + (b[0] - a[0]) * k / 2 - 7 + (o.ly ?? 0), o.label, { c: o.lc ?? c, size: o.size ?? 13, mono: o.mono, a: o.la });
  };
  // colour of a number: warm above zero, cold below, stronger when larger
  const heat = (v, max, x, y, cw, ch, r = 2, gap = 1) => { const p = Math.min(1, Math.abs(v) / (max || 1)); put(`<rect class="f-${v >= 0 ? 'pos' : 'neg'}" x="${n1(x + gap / 2)}" y="${n1(y + gap / 2)}" width="${n1(cw - gap)}" height="${n1(ch - gap)}" rx="${r}" opacity="${Math.round((.06 + .94 * p) * 100) / 100}"/>`); return p; };
  // grid: rows of numbers as coloured cells. cell size, show: decimals to print, rl/cl: labels of rows and columns, hl: [[r, c], ...], max
  const grid = (x, y, rows, o = {}) => {
    const cw = o.cw ?? o.cell ?? 26, ch = o.ch ?? o.cell ?? 26, max = o.max ?? Math.max(...rows.flat().filter(v => v !== null).map(Math.abs));
    rows.forEach((r, i) => r.forEach((v, j) => {
      const X = x + j * cw, Y = y + i * ch;
      if (v === null) { put(`<rect class="f-n s-line" x="${n1(X + 1)}" y="${n1(Y + 1)}" width="${n1(cw - 2)}" height="${n1(ch - 2)}" rx="2" opacity=".5"/>`); return; }
      const p = heat(v, max, X, Y, cw, ch);
      if (o.show !== undefined) { const s = neg(v.toFixed(o.show)), size = o.size ?? Math.min(13, ch * .5); if (textWidth(s, size, true) > cw - 2) warn(`${name}: "${s}" does not fit its cell`); put(`<text class="m t-${p > .5 ? 'on' : 'ink'}" x="${n1(X + cw / 2)}" y="${n1(Y + ch / 2 + size * .34)}" font-size="${size}" text-anchor="middle">${s}</text>`); }
    }));
    for (const [r, c] of o.hl ?? []) put(`<rect class="f-n s-hot" x="${n1(x + c * cw)}" y="${n1(y + r * ch)}" width="${n1(cw)}" height="${n1(ch)}" rx="3" stroke-width="2.5"/>`);
    (o.rl ?? []).forEach((s, i) => t(x - 8, y + i * ch + ch / 2 + 4.5, s, { a: 'end', size: o.ls ?? 13, mono: o.lm ?? true, c: 'soft' }));
    (o.cl ?? []).forEach((s, i) => t(x + i * cw + cw / 2, y - 8, s, { size: o.ls ?? 13, mono: o.lm ?? true, c: 'soft' }));
    const W = rows[0].length * cw, H = rows.length * ch;
    if (x < 0 || x + W > w || y + H > h) warn(`${name}: a grid leaves the picture`);
    edges.push([x, y, W, H, 'grid']);
    return { x, y, w: W, h: H, l: [x, y + H / 2], r: [x + W, y + H / 2], t: [x + W / 2, y], b: [x + W / 2, y + H], cell: (r, c) => [x + c * cw + cw / 2, y + r * ch + ch / 2] };
  };
  // one list of numbers; v: true stands it up
  const vec = (x, y, nums, o = {}) => grid(x, y, o.v ? nums.map(n => [n]) : [nums], o);
  // [[label, value, colour?], ...] as lying bars. w: length of the longest, lw: room for labels, fmt, max
  const bars = (x, y, items, o = {}) => {
    const rh = o.rh ?? 28, bw = o.w ?? 160, lw = o.lw ?? 80, max = o.max ?? Math.max(...items.map(i => i[1])), fmt = o.fmt ?? (v => String(v));
    items.forEach(([l, v, c], i) => { const Y = y + i * rh, L = Math.max(1.5, bw * v / max);
      t(x + lw - 10, Y + rh * .62, l, { a: 'end', size: o.size ?? 14, mono: o.mono });
      put(`<rect class="f-${c ?? o.c ?? 'neg'}" x="${n1(x + lw)}" y="${n1(Y + rh * .16)}" width="${n1(L)}" height="${n1(rh * .66)}" rx="3"/>`);
      t(x + lw + L + 7, Y + rh * .62, fmt(v), { a: 'start', size: o.size ?? 14, mono: true, c: 'soft' }); });
    return { h: items.length * rh };
  };
  // text cut into tokens; a leading space is drawn as a small dot. Returns the middle bottom and top of each
  const tokens = (x, y, list, o = {}) => {
    const size = o.size ?? 15, H = o.h ?? size + 15, pos = []; let X = x;
    list.forEach((s, i) => { const T = String(s).replace(/ /g, '\u00b7'), W = o.cw ?? textWidth(T, size, true) + 14, on = (o.hl ?? []).includes(i);
      put(`<rect class="f-${on ? 'hot' : o.fill ?? 'card'} s-${on ? 'n' : 'line'}" x="${n1(X)}" y="${n1(y)}" width="${n1(W)}" height="${H}" rx="5"/>`);
      t(X + W / 2, y + H / 2 + size * .34, T, { mono: true, size, c: on ? 'on' : 'ink', free: true });
      pos.push({ t: [X + W / 2, y], b: [X + W / 2, y + H], x: X, w: W }); X += W + (o.gap ?? 5); });
    if (X - (o.gap ?? 5) > w) warn(`${name}: the row of tokens leaves the picture`);
    return pos;
  };
  // line chart. s: [{p: [[x, y], ...], c, label, dash}], xl/yl: names of the axes, xt/yt: marks as [value, text], ylog
  const plot = (x, y, pw, ph, s, o = {}) => {
    const all = s.flatMap(q => q.p), X0 = o.x0 ?? Math.min(...all.map(p => p[0])), X1 = o.x1 ?? Math.max(...all.map(p => p[0])), f = o.ylog ? Math.log10 : v => v, g = o.xlog ? Math.log10 : v => v;
    const Y0 = f(o.y0 ?? Math.min(...all.map(p => p[1]))), Y1 = f(o.y1 ?? Math.max(...all.map(p => p[1])));
    const at = (a, b) => [x + pw * (g(a) - g(X0)) / (g(X1) - g(X0)), y + ph - ph * (f(b) - Y0) / (Y1 - Y0)];
    (o.yt ?? []).forEach(([v, l]) => { const q = at(X0, v); line(x, q[1], x + pw, q[1], { c: 'line', sw: 1 }); t(x - 7, q[1] + 4.5, l ?? v, { a: 'end', size: 13, c: 'soft', mono: true }); });
    line(x, y + ph, x + pw, y + ph, { c: 'soft', sw: 1.5 });
    (o.xt ?? []).forEach(([v, l]) => t(at(v, o.ylog ? 10 ** Y0 : Y0)[0], y + ph + 18, l ?? v, { size: 13, c: 'soft', mono: true }));
    if (o.xl) t(x + pw / 2, y + ph + (o.xt ? 37 : 20), o.xl, { size: 13, c: 'soft' });
    if (o.yl) t(x, y - 9, o.yl, { a: 'start', size: 13, c: 'soft' });
    s.forEach(q => { const pts = q.p.map(p => at(...p)); path('M' + pts.map(p => P(...p)).join('L'), { c: q.c ?? 'pos', sw: q.sw ?? 2.5, dash: q.dash }); if (q.dots) pts.forEach(p => dot(...p, 3.5, q.c ?? 'pos'));
      if (q.label) { const e = q.at !== undefined ? at(...q.p[q.at]) : pts.at(-1); t(e[0] + (q.lx ?? 0), e[1] + (q.ly ?? -9), q.label, { a: q.la ?? 'end', size: 13.5, c: q.c ?? 'pos' }); } });
    return { at };
  };
  // parts of a whole on one bar: [[label, size, colour], ...]; total: length that stands for the whole width
  const stack = (x, y, bw, bh, parts, o = {}) => {
    const total = o.total ?? parts.reduce((a, p) => a + p[1], 0); let X = x;
    if (o.total) put(`<rect class="f-n s-line" x="${n1(x)}" y="${n1(y)}" width="${n1(bw)}" height="${bh}" rx="5" stroke-dasharray="4 5"/>`);
    parts.forEach(([l, v, c]) => { const W = bw * v / total; put(`<rect class="f-${c ?? 'neg'}" x="${n1(X + .75)}" y="${n1(y)}" width="${n1(Math.max(1, W - 1.5))}" height="${bh}" rx="4"/>`);
      const dark = ['pos', 'neg', 'hot', 'sand', 'soft'].includes(c ?? 'neg'), size = o.size ?? 13.5; if (l && Math.max(...l.split('\n').map(q => textWidth(q, size))) < W - 6) t(X + W / 2, y + bh / 2 + size * .34 - (l.split('\n').length - 1) * size * .64, l, { size, c: dark ? 'on' : 'ink', free: true }); else if (l) t(X + W / 2, y + bh + 17, l, { size: 13, c: 'soft' }); X += W; });
  };
  // time from left to right: [[name, [[from, to, colour, label], ...]], ...]; end: the last moment
  const time = (x, y, tw, rows, o = {}) => {
    const lw = o.lw ?? 70, rh = o.rh ?? 32, end = o.end ?? Math.max(...rows.flatMap(r => r[1].map(b => b[1]))), u = (tw - lw) / end;
    rows.forEach(([n, bs], i) => { const Y = y + i * rh; t(x + lw - 9, Y + rh * .6, n, { a: 'end', size: o.size ?? 13.5 }); line(x + lw, Y + rh - 2, x + tw, Y + rh - 2, { c: 'line', sw: 1 });
      bs.forEach(([a, b, c, l]) => { put(`<rect class="f-${c ?? 'neg'}" x="${n1(x + lw + a * u + .7)}" y="${n1(Y + 4)}" width="${n1((b - a) * u - 1.4)}" height="${n1(rh - 9)}" rx="3"/>`); if (l) { if (textWidth(l, 13) > (b - a) * u - 2) warn(`${name}: "${l}" does not fit its bar`); t(x + lw + (a + b) / 2 * u, Y + rh / 2 + 4, l, { size: 13, c: ['pos', 'neg', 'hot', 'sand', 'soft'].includes(c ?? 'neg') ? 'on' : 'ink', free: true }); } }); });
    if (o.axis !== false) { const Y = y + rows.length * rh + 6; arrow([x + lw, Y], [x + tw, Y], { c: 'soft', sw: 1.2 }); t(x + tw, Y + 17, o.axis ?? 'time', { a: 'end', size: 13, c: 'soft' }); }
    return { X: v => x + lw + v * u };
  };
  // a chip with its memory on both sides. on: how many of the small cores are lit. label under it
  const chip = (x, y, cw, ch, o = {}) => {
    const m = o.hbm ?? 3, mw = Math.min(26, cw * .14), core = [x + mw + 8, y + 8, cw - 2 * mw - 16, ch - 16], nx = o.nx ?? 8, ny = o.ny ?? 5, on = o.on ?? nx * ny;
    put(`<rect class="f-card s-soft" x="${n1(x)}" y="${n1(y)}" width="${cw}" height="${ch}" rx="8"/>`); edges.push([x, y, cw, ch, 'chip']);
    for (let i = 0; i < m; i++) for (const X of [x + 6, x + cw - mw - 6]) put(`<rect class="f-${o.mem ?? 'neg'}" x="${n1(X)}" y="${n1(y + 8 + i * (ch - 16) / m + 1.5)}" width="${n1(mw)}" height="${n1((ch - 16) / m - 3)}" rx="3" opacity="${o.memop ?? .85}"/>`);
    const gx = core[2] / nx, gy = core[3] / ny; for (let i = 0; i < nx * ny; i++) put(`<rect class="f-${i < on ? 'pos' : 'line'}" x="${n1(core[0] + (i % nx) * gx + 1.5)}" y="${n1(core[1] + Math.floor(i / nx) * gy + 1.5)}" width="${n1(gx - 3)}" height="${n1(gy - 3)}" rx="2"/>`);
    if (o.label) t(x + cw / 2, y + ch + 18, o.label, { size: o.size ?? 14 });
    return { l: [x, y + ch / 2], r: [x + cw, y + ch / 2], t: [x + cw / 2, y], b: [x + cw / 2, y + ch] };
  };
  // the small model and the large model. (x, y) is the middle, k the size (1: 60 wide), flip: looks left
  const minnow = (x, y, k = 1, o = {}) => { const f = o.flip ? -1 : 1, q = (a, b) => P(x + a * f * k, y + b * k);
    path(`M${q(28, 1)}C${q(18, -11)} ${q(-4, -13)} ${q(-17, -2)}L${q(-30, -11)}C${q(-26, -3)} ${q(-26, 4)} ${q(-30, 12)}L${q(-17, 3)}C${q(-4, 12)} ${q(18, 11)} ${q(28, 1)}Z`, { fill: o.c ?? 'pos' });
    path(`M${q(0, -9.5)}C${q(-3, -15)} ${q(-9, -15)} ${q(-12, -13)}L${q(-9, -6.5)}Z`, { fill: o.c ?? 'pos' });
    path(`M${q(9, -7)}C${q(5, -3)} ${q(5, 4)} ${q(9, 8)}`, { c: 'on', sw: 1.6 * k }); path(`M${q(-12, 0)}L${q(3, 0)}`, { c: 'on', sw: 1.3 * k, op: .55 }); dot(x + 17 * f * k, y - 2 * k, 2.3 * k, 'on'); };
  const whale = (x, y, k = 1, o = {}) => { const f = o.flip ? -1 : 1, q = (a, b) => P(x + a * f * k, y + b * k);
    path(`M${q(96, 8)}C${q(92, -28)} ${q(48, -42)} ${q(4, -34)}C${q(-34, -27)} ${q(-58, -8)} ${q(-76, -10)}C${q(-84, -24)} ${q(-98, -30)} ${q(-110, -26)}C${q(-106, -14)} ${q(-98, -6)} ${q(-88, -2)}C${q(-100, 0)} ${q(-108, 8)} ${q(-108, 18)}C${q(-94, 18)} ${q(-82, 12)} ${q(-74, 6)}C${q(-44, 26)} ${q(-10, 34)} ${q(28, 34)}C${q(66, 34)} ${q(94, 26)} ${q(96, 8)}Z`, { fill: o.c ?? 'neg' });
    path(`M${q(95, 12)}C${q(70, 16)} ${q(48, 14)} ${q(34, 6)}`, { c: 'on', sw: 2 * k, op: .7 });
    for (const a of [40, 52, 64, 76]) path(`M${q(a, 18 + (a > 70 ? -1 : 0))}L${q(a - 3, 29)}`, { c: 'on', sw: 1.5 * k, op: .45 });
    path(`M${q(20, 18)}C${q(16, 34)} ${q(0, 46)} ${q(-14, 46)}C${q(-12, 34)} ${q(-4, 22)} ${q(4, 14)}Z`, { fill: o.c ?? 'neg' }); path(`M${q(20, 18)}C${q(16, 34)} ${q(0, 46)} ${q(-14, 46)}`, { c: 'on', sw: 1.4 * k, op: .5 }); dot(x + 44 * f * k, y - 3 * k, 3 * k, 'on'); };
  // a rack or server with n slots
  const rack = (x, y, rw, n, o = {}) => { const sh = o.sh ?? 22; put(`<rect class="f-n s-soft" x="${n1(x)}" y="${n1(y)}" width="${rw}" height="${n * sh + 8}" rx="6"/>`); for (let i = 0; i < n; i++) { put(`<rect class="f-${i < (o.on ?? n) ? 'card' : 'n'} s-line" x="${n1(x + 5)}" y="${n1(y + 5 + i * sh)}" width="${rw - 10}" height="${sh - 3}" rx="3"/>`); if (i < (o.on ?? n)) for (let j = 0; j < (o.gpus ?? 4); j++) put(`<rect class="f-pos" x="${n1(x + 11 + j * (rw - 22) / (o.gpus ?? 4) + 1)}" y="${n1(y + 9.5 + i * sh)}" width="${n1((rw - 22) / (o.gpus ?? 4) - 2)}" height="${sh - 12}" rx="1.5"/>`); } edges.push([x, y, rw, n * sh + 8, 'rack']); return { l: [x, y + (n * sh + 8) / 2], r: [x + rw, y + (n * sh + 8) / 2], t: [x + rw / 2, y], b: [x + rw / 2, y + n * sh + 8] }; };
  // a curly bracket at the right of (x, y1..y2), or lying under with lie: (x1, y, x2)
  const brace = (x, y1, y2, label, o = {}) => { const m = (y1 + y2) / 2; path(`M${P(x, y1)}C${P(x + 9, y1, x, m, x + 10, m)}C${P(x, m, x + 9, y2, x, y2)}`, { c: 'soft' }); if (label) t(x + 16, m + 5 - (label.split('\n').length - 1) * 9, label, { a: 'start', size: o.size ?? 13.5, c: o.c ?? 'soft' }); };
  const under = (x1, y, x2, label, o = {}) => { const m = (x1 + x2) / 2; path(`M${P(x1, y)}C${P(x1, y + 9, m, y, m, y + 10)}C${P(m, y, x2, y + 9, x2, y)}`, { c: 'soft' }); if (label) t(m, y + 26, label, { size: o.size ?? 13.5, c: o.c ?? 'soft' }); };
  const cross = (x, y, s = 6, c = 'pos') => path(`M${P(x - s, y - s)}L${P(x + s, y + s)}M${P(x + s, y - s)}L${P(x - s, y + s)}`, { c, sw: 2.6 });
  const tick = (x, y, s = 7, c = 'neg') => path(`M${P(x - s, y)}L${P(x - s * .25, y + s * .7)}L${P(x + s, y - s * .8)}`, { c, sw: 2.6 });
  const api = { t, box, arrow, line, path, dot, ring, grid, vec, bars, tokens, plot, stack, time, chip, minnow, whale, rack, brace, under, cross, tick, heat, R, w, h, textWidth, range: (n, f = i => i) => Array.from({ length: n }, (_, i) => f(i)) };
  try { if (typeof code === 'function') code(api); else new Function(...Object.keys(api), code)(...Object.values(api)); } catch (e) { warn(`${name}: ${e.message}`); }
  return `<svg class="draw" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(alt)}">${out.join('')}</svg>`;
}
