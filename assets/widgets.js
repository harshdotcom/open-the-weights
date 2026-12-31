// The interactive parts. Minnow runs here in plain JavaScript: the same sums as lab/minnow.py, on weights stored in 8 bits.
(() => {
  const doc = document, $ = (s, e = doc) => e.querySelector(s), $$ = (s, e = doc) => [...e.querySelectorAll(s)];
  const el = (tag, cls, txt) => { const n = doc.createElement(tag); if (cls) n.className = cls; if (txt !== undefined) n.textContent = txt; return n; };
  const fmt = (v, d = 2) => v.toFixed(d).replace(/^-/, '\u2212'), big = v => v.toLocaleString('en-US', { maximumFractionDigits: 0 });
  const colour = v => getComputedStyle(doc.documentElement).getPropertyValue(v).trim();
  const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---- the model ----
  let M;
  function model() {
    if (M) return M;
    const D = window.MINNOW; if (!D) return null;
    const read = b64 => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return u; };
    const unpack = b64 => { const u = read(b64), dv = new DataView(u.buffer), W = {}; let p = 0; for (const [n, r, c] of D.shapes) { const a = new Float32Array(r * c); if (r === 1) { for (let j = 0; j < c; j++, p += 4) a[j] = dv.getFloat32(p, true); } else for (let i = 0; i < r; i++) { const s = dv.getFloat32(p, true); p += 4; for (let j = 0; j < c; j++) a[i * c + j] = dv.getInt8(p++) * s; } a.r = r; a.c = c; W[n] = a; } return W; };
    M = { D, base: unpack(D.base), chat: unpack(D.chat) }; M.W = copy(M.base); return M;
  }
  const copy = W => { const o = {}; for (const k in W) { o[k] = W[k].slice(); o[k].r = W[k].r; o[k].c = W[k].c; } return o; };
  const mul = (A, x) => { const { r, c } = A, y = new Float32Array(r); for (let i = 0, k = 0; i < r; i++) { let s = 0; for (let j = 0; j < c; j++, k++) s += A[k] * x[j]; y[i] = s; } return y; };
  const norm = (g, x) => { let s = 0; for (const v of x) s += v * v; s = 1 / Math.sqrt(s / x.length + 1e-5); return x.map((v, i) => v * g[i] * s); };
  const turn = (v, at, pos, hd) => { const h = hd / 2; for (let i = 0; i < h; i++) { const a = pos * 10000 ** (-2 * i / hd), c = Math.cos(a), s = Math.sin(a), x = v[at + i], y = v[at + i + h]; v[at + i] = x * c - y * s; v[at + i + h] = x * s + y * c; } };
  const start = () => ({ n: 0, k: [], v: [] });
  // one token through the whole model; mem is the KV cache. see(layer, head, weights) can watch the attention
  function step(W, id, mem, see) {
    const { heads: H, kv: K, hd: d, layers: L } = M.D, E = W['model.embed_tokens.weight'], w = E.c; let x = E.slice(id * w, id * w + w);
    for (let l = 0; l < L; l++) {
      const p = `model.layers.${l}.`, h = norm(W[p + 'input_layernorm.weight'], x), q = mul(W[p + 'self_attn.q_proj.weight'], h), k = mul(W[p + 'self_attn.k_proj.weight'], h), v = mul(W[p + 'self_attn.v_proj.weight'], h);
      for (let i = 0; i < H; i++) turn(q, i * d, mem.n, d); for (let i = 0; i < K; i++) turn(k, i * d, mem.n, d);
      (mem.k[l] ??= []).push(k); (mem.v[l] ??= []).push(v);
      const out = new Float32Array(H * d), T = mem.k[l].length;
      for (let i = 0; i < H; i++) {
        const g = Math.floor(i * K / H) * d, a = new Float32Array(T); let mx = -1e9, sum = 0;
        for (let t = 0; t < T; t++) { let s = 0; const kt = mem.k[l][t]; for (let j = 0; j < d; j++) s += q[i * d + j] * kt[g + j]; a[t] = s / Math.sqrt(d); if (a[t] > mx) mx = a[t]; }
        for (let t = 0; t < T; t++) sum += a[t] = Math.exp(a[t] - mx);
        for (let t = 0; t < T; t++) { const z = a[t] / sum; a[t] = z; const vt = mem.v[l][t]; for (let j = 0; j < d; j++) out[i * d + j] += z * vt[g + j]; }
        see?.(l, i, a);
      }
      const o = mul(W[p + 'self_attn.o_proj.weight'], out); for (let j = 0; j < w; j++) x[j] += o[j];
      const m = norm(W[p + 'post_attention_layernorm.weight'], x), gate = mul(W[p + 'mlp.gate_proj.weight'], m), up = mul(W[p + 'mlp.up_proj.weight'], m);
      for (let j = 0; j < up.length; j++) up[j] *= gate[j] / (1 + Math.exp(-gate[j]));
      const f = mul(W[p + 'mlp.down_proj.weight'], up); for (let j = 0; j < w; j++) x[j] += f[j];
    }
    mem.n++; return mul(E, norm(W['model.norm.weight'], x));
  }
  const soft = (z, T = 1) => { let m = -1e9, s = 0; for (const v of z) if (v > m) m = v; const p = Array.from(z, v => { const e = Math.exp((v - m) / T); s += e; return e; }); return p.map(v => v / s); };
  const best = z => { let b = 0; for (let i = 1; i < z.length; i++) if (z[i] > z[b]) b = i; return b; };
  // text to pieces and back: byte pair encoding, as in the tokenizer file
  let B2U, U2B;
  const bytes = () => { if (B2U) return; const keep = []; for (let i = 33; i < 127; i++) keep.push(i); for (let i = 161; i < 173; i++) keep.push(i); for (let i = 174; i < 256; i++) keep.push(i); B2U = {}; U2B = {}; let n = 0; for (let b = 0; b < 256; b++) { const c = String.fromCodePoint(keep.includes(b) ? b : 256 + n++); B2U[b] = c; U2B[c] = b; } };
  function encode(text) {
    bytes(); const D = M.D; M.id ??= new Map(D.vocab.map((t, i) => [t, i])); M.rank ??= new Map(D.merges.map((m, i) => [m, i])); const out = [];
    for (const [w] of text.matchAll(/'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu)) {
      let p = [...new TextEncoder().encode(w)].map(b => B2U[b]);
      for (;;) { let r = Infinity, at = -1; for (let i = 0; i + 1 < p.length; i++) { const q = M.rank.get(p[i] + ' ' + p[i + 1]); if (q !== undefined && q < r) { r = q; at = i; } } if (at < 0) break; p.splice(at, 2, p[at] + p[at + 1]); }
      for (const t of p) out.push(M.id.get(t) ?? 0);
    }
    return out;
  }
  const decode = ids => { bytes(); const u = []; for (const i of ids) { const t = M.D.vocab[i]; if (i < 3) u.push(...new TextEncoder().encode(t)); else for (const c of t) u.push(U2B[c]); } return new TextDecoder().decode(new Uint8Array(u)); };
  const show1 = i => decode([i]).replace(/ /g, '\u00b7').replace(/\n/g, '\u21b5');
  function run(W, ids, n, o = {}) { const mem = start(); let z; for (const i of ids) z = step(W, i, mem); const out = []; for (let k = 0; k < n; k++) { const t = o.T ? pick(soft(z, o.T), o.p ?? 1) : best(z); if (t === 0) break; out.push(t); z = step(W, t, mem); } return out; }
  const pick = (p, top = 1) => { const s = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]); let c = 0, n = 0; while (n < s.length && c < top) c += s[n++][0]; let r = Math.random() * c; for (const [v, i] of s.slice(0, n)) if ((r -= v) <= 0) return i; return s[0][1]; };
  const lossOf = (W, ids) => { const mem = start(); let s = 0; for (let i = 0; i + 1 < ids.length; i++) { const p = soft(step(W, ids[i], mem)); s -= Math.log(Math.max(p[ids[i + 1]], 1e-9)); } return s / (ids.length - 1); };
  window.Minnow = { model, step, start, run, encode, decode, lossOf, copy, soft };

  // ---- small helpers for the controls ----
  let uid = 0;
  const keep = { get() { try { return JSON.parse(localStorage.getItem('otw-in')) ?? {}; } catch { return {}; } }, put(k, v) { try { const o = this.get(); o[k] = v; localStorage.setItem('otw-in', JSON.stringify(o)); } catch { /* not kept */ } } };
  function field(box, label, o) {
    const id = `w-${o.id ?? ++uid}`, d = el('div', 'fd' + (o.type === 'range' ? ' rg' : '')), l = el('label', '', label), out = el('output'); l.htmlFor = id; let i;
    if (o.options) { i = el('select'); for (const [v, t] of o.options) { const q = el('option', '', t); q.value = v; i.append(q); } } else { i = el(o.type === 'area' ? 'textarea' : 'input'); if (o.type !== 'area') i.type = o.type ?? 'number'; for (const k of ['min', 'max', 'step', 'rows']) if (o[k] !== undefined) i.setAttribute(k, o[k]); }
    i.id = id; const was = o.keep && keep.get()[id]; i.value = was ?? o.value; const say = () => { if (o.type === 'range') out.textContent = (o.show ?? (v => v))(+i.value); };
    i.addEventListener('input', () => { say(); if (o.keep) keep.put(id, i.value); o.on?.(); }); say();
    d.append(l, ...(o.type === 'range' ? [out] : []), i); if (o.unit) d.append(el('span', 'un', o.unit)); box.append(d);
    return { i, get v() { return o.options || o.type === 'area' || o.type === 'text' ? i.value : Math.max(+i.value || 0, o.min ?? 0); }, set v(x) { i.value = x; say(); }, d };
  }
  const button = (box, t, on, cls = '') => { const b = el('button', cls, t); b.type = 'button'; b.onclick = on; box.append(b); return b; };
  const bar = (label, share, text, cls = 'neg') => { const r = el('div', 'br ' + cls), b = el('i'); b.style.width = Math.max(.4, Math.min(100, share * 100)) + '%'; const t = el('span', 'bt'); t.append(b); r.append(el('b', '', label), t, el('em', '', text)); return r; };

  // ---- the wall: every weight of Minnow as one small square ----
  function wall(box, small) {
    const m = model(); if (!m) return;
    const D = m.D; m.W = copy(m.base); let kind = 'base', sel = null, zoom = null;
    // where each table stands: the token table on top, then one band for each block, always in the same order
    const places = [], G = 4, WW = 3 * 64 + 3 * 176 + 5 * G, HH = 5 * 64 + 4 * (G + 4), size = Object.fromEntries(D.shapes.map(([n, r, c]) => [n, [r, c]]));
    const put = (n, x, y, w, h) => { const [r, c] = size[n]; places.push({ n, x, y, w, h, r, c, flip: r === w && !(c === w && r === h) }); };
    put('model.embed_tokens.weight', 0, 0, 512, 64);
    range(D.layers).forEach(l => { const y = (l + 1) * (64 + G + 4), p = `model.layers.${l}.`; let x = 0; for (const [k, w, h, dy] of [['self_attn.q_proj', 64, 64, 0], ['self_attn.k_proj', 64, 31, 0], ['self_attn.v_proj', 0, 32, 32], ['self_attn.o_proj', 64, 64, 0], ['mlp.gate_proj', 176, 64, 0], ['mlp.up_proj', 176, 64, 0], ['mlp.down_proj', 176, 64, 0]]) { if (k.endsWith('v_proj')) { put(p + k + '.weight', x - 64 - G, y + dy, 64, 32); continue; } put(p + k + '.weight', x, y + dy, w, h === 31 ? 32 : h); x += w + G; } });
    const top = el('div', 'wall'), cv = el('canvas'), hold = el('div', 'wc'); cv.width = WW; cv.height = HH; hold.append(cv); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', `All ${big(D.total)} weights of Minnow as small squares, warm above zero and cold below`);
    const ring = el('span', 'ring'); const cap = el('p', 'wcap'); cap.append(el('b', '', 'The token table'), ' has a column for each of its 512 tokens. Below it stand four blocks. In each: queries, keys above values, attention output, and three large feed-forward tables.'); hold.append(ring); top.append(hold, cap);
    const side = el('div', 'ws'), text = el('div', 'wt'), info = el('div', 'wi'); side.append(text, info); box.replaceChildren(top, side);
    const ctx = cv.getContext?.('2d'), rgb = v => { const c = colour(v), m = /^#(..)(..)(..)$/.exec(c); return m ? m.slice(1).map(h => parseInt(h, 16)) : [255, 138, 107]; };
    const idx = (p, a, b) => p.flip ? a * p.c + b : b * p.c + a;   // a: along, b: down
    function paint() {
      if (!ctx) return; const im = ctx.createImageData(WW, HH), P = rgb('--pos'), N = rgb('--neg'), G = rgb('--well');
      for (const p of places) { const A = m.W[p.n], mx = D.max[p.n] * .62; for (let b = 0; b < p.h; b++) for (let a = 0; a < p.w; a++) { const v = A[idx(p, a, b)], c = v >= 0 ? P : N, s = Math.min(1, .05 + Math.abs(v) / mx), o = ((p.y + b) * WW + p.x + a) * 4; for (let q = 0; q < 3; q++) im.data[o + q] = G[q] + (c[q] - G[q]) * s; im.data[o + 3] = 255; } }
      ctx.putImageData(im, 0, 0);
    }
    const PART = { embed_tokens: 'the token table', q_proj: 'queries', k_proj: 'keys', v_proj: 'values', o_proj: 'attention output', gate_proj: 'feed-forward gate', up_proj: 'feed-forward, up', down_proj: 'feed-forward, down' };
    const nice = n => { const l = /layers\.(\d)/.exec(n), k = n.split('.').at(-2); return (l ? `Block ${+l[1] + 1}, ` : '') + (PART[k] ?? k); };
    const prompts = { base: ['One morning, Asha', 'Zoya is a', 'Kabir was hungry. Dev gave Kabir some', 'Tara has'], chat: ['What does Asha like to eat?', 'What is the work of Zoya?', 'Which animal does Ravi have?', 'Which colour does Tara wear?'] };
    // the text it writes, again after every change
    const row = el('div', 'wp'); const kindSel = field(row, 'Model', { id: 'kind' + (small ? 'h' : 'l'), options: [['base', 'before fine-tuning'], ['chat', 'after fine-tuning']], value: 'base', on() { kind = kindSel.v; m.W = copy(m[kind]); fill(); paint(); sel = null; info.replaceChildren(...hint()); ring.style.display = 'none'; write(); } });
    const pr = field(row, 'It starts with', { id: 'start' + (small ? 'h' : 'l'), options: [['', '']], value: '', on: () => write() });
    const fill = () => { pr.i.replaceChildren(...prompts[kind].map(t => { const o = el('option', '', t); o.value = t; return o; })); };
    fill(); const out = el('p', 'say'); out.setAttribute('aria-live', 'polite'); text.append(row, out); let job = 0;
    async function write() {
      const me = ++job, chat = kind === 'chat', ids = chat ? [1, ...encode(pr.v), 2] : encode(pr.v), mem = start(); let z; for (const i of ids) z = step(m.W, i, mem);
      out.replaceChildren(el('span', 'gi', pr.v + (chat ? ' ' : ''))); const got = el('span'); out.append(got); const o = [];
      for (let k = 0; k < (small ? 34 : 44); k++) { const t = best(z); if (t === 0 || Number.isNaN(z[0])) break; o.push(t); got.textContent = decode(o); z = step(m.W, t, mem); if (!still()) { await new Promise(r => setTimeout(r, 26)); if (me !== job || !out.isConnected) return; } }
      if (!o.length) got.textContent = '(nothing)';
    }
    const hint = () => [el('p', '', small ? 'Press any square. It is one weight, and you can change it.' : 'Press any square of the picture. It is one weight. Change it and watch the text.')];
    info.replaceChildren(...hint());
    function choose(p, a, b) {
      sel = { p, a, b, i: idx(p, a, b) }; const A = m.W[p.n], v = A[sel.i], cw = hold.clientWidth / WW || 1; ring.style.cssText = `display:block;left:${(p.x + a + .5) * cw}px;top:${(p.y + b + .5) * cw}px`;
      const h = el('p'); h.append(el('b', '', nice(p.n)), el('br'), `row ${Math.floor(sel.i / p.c)}, column ${sel.i % p.c}`);
      const g = el('div', 'near'); const mx = D.max[p.n] * .62, a0 = Math.max(0, Math.min(p.w - 9, a - 4)), b0 = Math.max(0, Math.min(p.h - 5, b - 2));
      for (let y = b0; y < b0 + 5; y++) for (let x = a0; x < a0 + 9; x++) { const q = A[idx(p, x, y)], c = el('button', q >= 0 ? 'w' : 'k', fmt(q, 1)); c.type = 'button'; c.style.setProperty('--o', Math.min(1, .08 + Math.abs(q) / mx)); if (Math.abs(q) / mx > .5) c.classList.add('d'); if (x === a && y === b) c.classList.add('on'); c.setAttribute('aria-label', `weight ${fmt(q, 3)}`); c.onclick = () => choose(p, x, y); g.append(c); }
      const ctl = el('div', 'wctl'), s = field(ctl, 'This weight', { type: 'range', min: -8, max: 8, step: .05, value: v.toFixed(3), show: x => fmt(x), on() { A[sel.i] = s.v2(); paint(); write(); } }); s.v2 = () => +s.i.value;
      const bs = el('div', 'wb2'); button(bs, 'Set the whole row to 0', () => { for (let j = 0, r = Math.floor(sel.i / p.c) * p.c; j < p.c; j++) A[r + j] = 0; paint(); choose(p, a, b); write(); }); button(bs, 'Undo everything', () => { m.W = copy(m[kind]); paint(); choose(p, a, b); write(); });
      info.replaceChildren(h, g, ctl, bs);
    }
    hold.onclick = e => { const r = cv.getBoundingClientRect(), x = Math.floor((e.clientX - r.left) / r.width * WW), y = Math.floor((e.clientY - r.top) / r.height * HH); let bp, bd = 1e9; for (const p of places) { const dx = Math.max(p.x - x, 0, x - p.x - p.w + 1), dy = Math.max(p.y - y, 0, y - p.y - p.h + 1); if (dx + dy < bd) { bd = dx + dy; bp = p; } } choose(bp, Math.max(0, Math.min(bp.w - 1, x - bp.x)), Math.max(0, Math.min(bp.h - 1, y - bp.y))); };
    const ask = el('p', 'wh'); button(ask, 'Choose a weight for me', () => { const p = places[Math.floor(Math.random() * places.length)], A = m.W[p.n]; let bi = 0, bv = 0; for (let k = 0; k < 60; k++) { const i = Math.floor(Math.random() * A.length); if (Math.abs(A[i]) > bv) { bv = Math.abs(A[i]); bi = i; } } const r = Math.floor(bi / p.c), c = bi % p.c; p.flip ? choose(p, r, c) : choose(p, c, r); }); top.append(ask);
    paint(); write(); new MutationObserver(paint).observe(doc.documentElement, { attributes: true, attributeFilter: ['data-look'] });
  }

  const TEXT = 'Zoya is a doctor. She helps sick people every day. She saw Ravi under a tree. Ravi was hungry. Zoya gave Ravi some rice.';
  const W = {
    minnow: b => wall(b, false), wall: b => wall(b, true),

    tokeniser(b) {
      model(); const a = field(b, 'Type anything', { type: 'area', rows: 2, value: 'Asha gave the mangoes to Meera. Unbelievable! 12345 नमस्ते', on: draw }), out = el('div', 'tk'), n = el('p', 'wn'); b.append(out, n);
      function draw() { const ids = encode(a.v); out.replaceChildren(...ids.slice(0, 300).map(i => { const s = el('span'); let t = show1(i); if (/\ufffd/.test(t)) t = 'byte'; s.append(el('b', '', t), el('i', '', i)); return s; })); n.textContent = `${[...a.v].length} characters, ${new TextEncoder().encode(a.v).length} bytes, ${ids.length} tokens for Minnow. A real model has a larger vocabulary and needs fewer.`; }
      draw();
    },
    sampler(b) {
      const m = model(), s0 = 'Kabir was hungry. Asha gave Kabir some'; let ids = encode('One morning, Ravi went to the'); const c = el('div', 'ctl'), p = el('p', 'say'), g = el('div', 'bs'), k = el('div', 'wb2');
      const T = field(c, 'Temperature', { type: 'range', min: .1, max: 3, step: .1, value: 1, show: v => v.toFixed(1), on: draw }), P = field(c, 'Top-p', { type: 'range', min: .1, max: 1, step: .05, value: 1, show: v => v.toFixed(2), on: draw }); b.append(p, c, g, k); let z;
      const calc = () => { const mem = start(); for (const i of ids) z = step(m.base, i, mem); };
      function draw() { p.replaceChildren(decode(ids), el('span', 'cur', '\u00a0')); const q = soft(z, +T.i.value), s = q.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]); let sum = 0; g.replaceChildren(...s.slice(0, 9).map(([v, i]) => { const on = sum < +P.i.value; sum += v; return bar(show1(i), v, (v * 100).toFixed(v < .1 ? 1 : 0) + '%', on ? 'pos' : 'off'); })); }
      const one = () => { ids.push(pick(soft(z, +T.i.value), +P.i.value)); if (ids.length > 110) ids = ids.slice(-60); calc(); }; button(k, 'Choose one', () => { one(); draw(); }); button(k, 'Write 20 more', () => { for (let i = 0; i < 20; i++) one(); draw(); }); button(k, 'Start again', () => { ids = encode(Math.random() < .5 ? s0 : 'One morning, Ravi went to the'); calc(); draw(); }); calc(); draw();
    },
    'attention-map'(b) {
      const m = model(), ids = encode('Kabir has a green parrot. Zoya was hungry. Kabir gave Zoya some soup.'), A = {}, mem = start(); ids.forEach((id, t) => step(m.base, id, mem, (l, h, a) => (A[l + '.' + h] ??= [])[t] = a));
      const c = el('div', 'ctl'), L = field(c, 'Block', { options: range(m.D.layers).map(i => [i, i + 1]), value: 1, on: draw }), H = field(c, 'Head', { options: range(m.D.heads).map(i => [i, i + 1]), value: 0, on: draw }), row = el('div', 'tk big'), n = el('p', 'wn'); b.append(c, row, n); let at = ids.length - 4; n.setAttribute('aria-live', 'polite');
      function draw() { const a = A[L.v + '.' + H.v][at]; row.replaceChildren(...ids.map((id, t) => { const s = el('button', t === at ? 'me' : t < at ? 'at' : 'no', show1(id)); s.type = 'button'; if (t <= at) s.style.setProperty('--o', Math.min(1, a[t])); s.onclick = () => { at = t; draw(); $$('button', row)[t].focus(); }; return s; })); const top = Array.from(a, (v, i) => [v, i]).sort((x, y) => y[0] - x[0])[0]; n.textContent = `From "${decode([ids[at]]).trim()}", this head looks most at "${decode([ids[top[1]]]).trim()}"${top[1] === at ? ' (itself)' : ''}: ${Math.round(top[0] * 100)}% of its attention. Press another token.`; }
      draw();
    },
    'one-weight'(b) {
      const m = model(), W1 = copy(m.base), ids = encode(TEXT).slice(0, 40), cand = [['model.layers.0.mlp.down_proj.weight'], ['model.layers.2.self_attn.v_proj.weight'], ['model.embed_tokens.weight']]; let n, i, v0, pts, lo, hi;
      const c = el('div', 'ctl'), svg = el('div', 'pl'), say = el('p', 'wn'), k = el('div', 'wb2'); b.append(c, svg, say, k); const s = field(c, 'This one weight', { type: 'range', min: -3, max: 3, step: .02, value: 0, show: v => fmt(v), on: () => mark() });
      const at = v => { W1[n][i] = v; const l = lossOf(W1, ids); W1[n][i] = v0; return l; };
      function choose() { n = cand[Math.floor(Math.random() * 3)][0]; const A = m.base[n]; if (n.includes('embed')) i = ids[2 + Math.floor(Math.random() * 9)] * A.c + Math.floor(Math.random() * A.c); else { i = 0; for (let q = 0; q < 25; q++) { const r = Math.floor(Math.random() * A.length); if (Math.abs(A[r]) > Math.abs(A[i])) i = r; } } v0 = A[i]; lo = v0 - 3; hi = v0 + 3; s.i.min = lo; s.i.max = hi; s.v = v0; pts = range(25).map(q => { const v = lo + q * (hi - lo) / 24; return [v, at(v)]; }); mark(); }
      function mark() { const v = +s.i.value, l = at(v), d = (at(v + .01) - at(v - .01)) / .02, ys = pts.map(p => p[1]).concat(l), a = Math.min(...ys), z = Math.max(...ys), X = q => 20 + 520 * (q - lo) / (hi - lo), Y = q => 175 - 150 * (q - a) / (z - a || 1); const e = Math.max(-1e3, Math.min(1e3, d)), x0 = v - .8, x1 = v + .8; svg.innerHTML = `<svg viewBox="0 0 560 205" class="draw" role="img" aria-label="Loss for each value of this weight"><path class="f-n s-neg" d="M${pts.map(p => X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('L')}"/><path class="f-n s-hot" d="M${X(x0)} ${Y(l + e * (x0 - v))}L${X(x1)} ${Y(l + e * (x1 - v))}"/><circle class="f-pos" cx="${X(v)}" cy="${Y(l)}" r="7"/><text class="h t-soft" x="20" y="199" font-size="13">value of the weight: ${fmt(lo, 1)} to ${fmt(hi, 1)}</text></svg>`; say.textContent = `Loss ${l.toFixed(4)}. Slope ${fmt(d, 3)}: ${Math.abs(d) < .002 ? 'flat here, so this weight hardly matters for this text.' : d > 0 ? 'a smaller weight would lower the loss.' : 'a larger weight would lower the loss.'}`; }
      button(k, 'Take one step down the slope', () => { const v = +s.i.value, d = (at(v + .01) - at(v - .01)) / .02; s.v = v - 1.5 * d; mark(); }); button(k, 'Another weight', choose); choose();
    },
    descent(b) {
      const f = x => .12 * x * x + .22 * Math.sin(2.1 * x) + .5, g = x => .24 * x + .462 * Math.cos(2.1 * x); let xs = [-4.4]; const c = el('div', 'ctl'), pl = el('div', 'pl'), say = el('p', 'wn'), k = el('div', 'wb2');
      const s = field(c, 'Learning rate', { type: 'range', min: -2, max: 1, step: .05, value: -.7, show: v => (10 ** v).toFixed(2), on: () => {} }); b.append(c, pl, say, k); say.setAttribute('aria-live', 'polite');
      const X = x => 280 + x * 52, Y = x => 185 - 60 * Math.min(f(x), 3); const cl = x => Math.max(-5.2, Math.min(5.2, x));
      function draw() { const line = range(105).map(i => { const x = -5.2 + i * .1; return `${X(x).toFixed(1)} ${Y(x).toFixed(1)}`; }).join('L'), x = xs.at(-1); pl.innerHTML = `<svg viewBox="0 0 560 200" class="draw" role="img" aria-label="A curve with a ball rolling to low loss"><path class="f-n s-neg" d="M${line}"/><path class="f-n s-pos" stroke-dasharray="3 5" d="M${xs.map(v => X(cl(v)).toFixed(1) + ' ' + Y(cl(v)).toFixed(1)).join('L')}"/>${xs.slice(0, -1).map(v => `<circle class="f-pos" opacity=".5" cx="${X(cl(v))}" cy="${Y(cl(v))}" r="4"/>`).join('')}<circle class="f-hot" cx="${X(cl(x))}" cy="${Y(cl(x))}" r="8"/></svg>`; say.textContent = Math.abs(x) > 6 ? `After ${xs.length - 1} steps the loss has exploded. The steps are too long.` : `${xs.length - 1} steps, loss ${f(x).toFixed(3)}. The lowest point is 0.334.`; }
      const go = n => { for (let i = 0; i < n; i++) { const x = xs.at(-1); if (Math.abs(x) > 6) break; xs.push(x - 10 ** +s.i.value * g(x)); } draw(); };
      button(k, 'One step', () => go(1)); button(k, 'Ten steps', () => go(10)); button(k, 'Back to the start', () => { xs = [-4.4]; draw(); }); draw();
    },
    'lora-mix'(b) {
      const m = model(), c = el('div', 'ctl'), o = el('div', 'two2'); b.append(c); b.append(o); const s = field(c, 'How much of the fine-tuning is added', { type: 'range', min: 0, max: 1.6, step: .1, value: 0, show: v => Math.round(v * 100) + '%', on: draw });
      function draw() { const a = +s.i.value, Q = {}; for (const k in m.base) { const x = m.base[k], y = m.chat[k], z = new Float32Array(x.length); for (let i = 0; i < z.length; i++) z[i] = x[i] + a * (y[i] - x[i]); z.r = x.r; z.c = x.c; Q[k] = z; }
        const one = (h, pre, ids, n) => { const d = el('div'); d.append(el('h4', '', h)); const p = el('p', 'say'); p.append(el('span', 'gi', pre + ' '), decode(run(Q, ids, n)) || '(nothing)'); d.append(p); return d; }; o.replaceChildren(one('A question', 'What is the work of Zoya?', [1, ...encode('What is the work of Zoya?'), 2], 14), one('A story', 'One morning, Asha', encode('One morning, Asha'), 26)); }
      draw();
    },
    'fewer-bits'(b) {
      const m = model(), ids = encode(TEXT), c = el('div', 'ctl'), g = el('div', 'bs'), p = el('p', 'say'), n = el('p', 'wn'); b.append(c, g, p, n); const s = field(c, 'Bits for each weight', { type: 'range', min: 2, max: 8, step: 1, value: 4, show: v => v, on: draw }), l0 = lossOf(m.base, ids);
      function draw() { const B = +s.i.value, top = 2 ** (B - 1) - 1, Q = {}; for (const k in m.base) { const x = m.base[k], z = x.slice(); z.r = x.r; z.c = x.c; if (x.r > 1) for (let r = 0; r < x.r; r++) { let mx = 0; for (let j = 0; j < x.c; j++) mx = Math.max(mx, Math.abs(x[r * x.c + j])); const q = mx / top || 1; for (let j = 0; j < x.c; j++) z[r * x.c + j] = Math.round(x[r * x.c + j] / q) * q; } Q[k] = z; } const l = lossOf(Q, ids); g.replaceChildren(bar('File size', B / 32, `${big(m.D.total * B / 8 / 1000)} KB`, 'neg'), bar('Loss', l / 6.2, l.toFixed(3), 'pos')); p.replaceChildren(el('span', 'gi', 'One morning, Asha'), decode(run(Q, encode('One morning, Asha'), 26))); n.textContent = `${2 * top + 1} different values in each row. Loss with 8 bits: ${l0.toFixed(3)}. In 32 bits the file has ${big(m.D.total * 4 / 1000)} KB.`; }
      draw();
    },
    batching(b) {
      const need = [3, 9, 2, 5, 4, 7, 2, 6, 3, 4], c = el('div', 'ctl'), o = el('div', 'gn'), n = el('p', 'wn'); b.append(c, o, n); const S = field(c, 'Seats in the batch', { type: 'range', min: 1, max: 5, step: 1, value: 3, on: draw });
      function plan(cont) { const N = +S.i.value, seats = Array.from({ length: N }, () => []); let t = 0; if (cont) { const free = Array(N).fill(0); need.forEach((d, q) => { const s = free.indexOf(Math.min(...free)); seats[s].push([free[s], free[s] + d, q]); free[s] += d; }); t = Math.max(...free); } else for (let i = 0; i < need.length; i += N) { const g = need.slice(i, i + N); g.forEach((d, j) => seats[j].push([t, t + d, i + j])); t += Math.max(...g); } return { seats, t }; }
      function draw() { const a = plan(false), z = plan(true); o.replaceChildren(...[['Wait for the whole group', a], ['Fill a seat as soon as it is free', z]].map(([h, p]) => { const d = el('div'); d.append(el('h4', '', `${h}: ${p.t} steps`)); p.seats.forEach(s => { const r = el('div', 'gr2'); s.forEach(([x, y, q]) => { const i = el('i', '', q + 1); i.style.cssText = `left:${x / a.t * 100}%;width:${(y - x) / a.t * 100}%`; r.append(i); }); d.append(r); }); return d; })); n.textContent = `Ten questions that need ${need.join(', ')} tokens. Same work, same GPU: ${a.t} steps or ${z.t}.`; }
      draw();
    },

    // ---- calculators ----
    fit(b) {
      const MOD = window.OTW_MODELS, GPU = window.OTW_GPUS, c = el('div', 'ctl g3'), o = el('div', 'res'); b.append(c, o);
      const pre = field(c, 'Model', { id: 'fit-m', keep: 1, options: MOD.map((m, i) => [i, m[0]]), value: 3, on() { set(); draw(); } });
      const P = field(c, 'All weights', { id: 'fit-p', unit: 'billion', step: 'any', value: 8, on: draw }), A = field(c, 'Weights used per token', { id: 'fit-a', unit: 'billion', step: 'any', value: 8, on: draw }), K = field(c, 'Cache for one token', { id: 'fit-k', unit: 'KB', step: 'any', value: 0, on: draw });
      const Q = field(c, 'Bits per weight', { id: 'fit-q', keep: 1, options: [[16, '16 (BF16)'], [8, '8 (FP8, INT8)'], [4.5, '4.5 (typical 4-bit file)'], [4, '4 (ideal)']], value: 4.5, on: draw }), L = field(c, 'Tokens each person holds', { id: 'fit-l', keep: 1, step: 1024, value: 8192, on: draw }), U = field(c, 'People at the same moment', { id: 'fit-u', keep: 1, value: 1, min: 1, on: draw }), G = field(c, 'GPU or computer', { id: 'fit-g', keep: 1, options: GPU.map((g, i) => [i, `${g[0]}, ${g[1]} GB`]), value: 3, on: draw }), N = field(c, 'How many of them', { id: 'fit-n', keep: 1, value: 1, min: 1, on: draw });
      const set = () => { const m = MOD[+pre.v]; if (!m) return; P.v = m[1]; A.v = m[2]; K.v = m[3]; };
      function draw() { const g = GPU[+G.v] ?? GPU[0], w = P.v * Q.v / 8, k = K.v * 1024 * L.v * U.v / 1e9, work = Math.max(1, .08 * w), need = w + k + work, have = g[1] * N.v, share = need / have, act = A.v * Q.v / 8, sp = g[2] * N.v / act; const parts = el('div', 'st'), W = Math.max(need, have); [['weights', w, 'neg'], ['cache', k, 'pos'], ['working room', work, 'sand']].forEach(([t, v, c]) => { const i = el('i', c); i.style.width = v / W * 100 + '%'; i.title = t; parts.append(i); }); const lim = el('u'); lim.style.left = Math.min(100, have / W * 100) + '%'; parts.append(lim);
        const v = el('p', 'vd ' + (share <= .92 ? 'ok' : share <= 1 ? 'eh' : 'no'), share <= .92 ? 'It fits.' : share <= 1 ? 'It fits, with almost no room left.' : `It does not fit: you need ${fmt(need / g[1], 1)} of them, so ${Math.ceil(need / g[1] / .92)} in practice.`); const d = el('dl'); for (const [t, x] of [['Weights', `${fmt(w, 1)} GB`], ['Cache', `${fmt(k, 1)} GB`], ['Working room (rule of thumb)', `${fmt(work, 1)} GB`], ['You need', `${fmt(need, 1)} GB`], ['You have', `${big(have)} GB`], ['Speed limit for one person', share > 1 ? 'does not run' : `about ${big(sp)} tokens a second at best`]]) d.append(el('dt', '', t), el('dd', '', x)); const n = el('p', 'wn', 'The speed limit is memory bandwidth divided by the bytes read for one token. Real speed is lower. Several GPUs lose time talking to each other, and this sum leaves that out.'); o.replaceChildren(v, parts, d, n); }
      set(); draw();
    },
    'gpu-bill'(b) {
      const c = el('div', 'ctl g3'), o = el('div', 'res'); b.append(c, o); const f = (l, id, v, unit) => field(c, l, { id, keep: 1, step: 'any', value: v, unit, on: draw }), H = f('Price of the GPU', 'gb-h', 4.5, 'dollars an hour'), T = f('Tokens it writes, all people together', 'gb-t', 2500, 'a second'), B = f('Part of the day it is busy', 'gb-b', 30, '%'), D = f('Tokens you need', 'gb-d', 20, 'million a day');
      function draw() { const full = H.v / (T.v * 3600) * 1e6, per = full / (Math.min(100, B.v) / 100 || 1), cap = T.v * 86400 / 1e6, n = Math.max(1, Math.ceil(D.v / (cap * Math.min(100, B.v) / 100 || 1))), day = n * H.v * 24; const d = el('dl'); for (const [t, x] of [['Cost of a million tokens, always busy', `$${full.toFixed(2)}`], [`Cost of a million tokens, ${Math.min(100, B.v)}% busy`, `$${per.toFixed(2)}`], ['GPUs you need for your day', big(n)], ['Bill for a month of 30 days', `$${big(day * 30)}`], ['What a million of your tokens costs then', `$${(day / (D.v || 1)).toFixed(2)}`]]) d.append(el('dt', '', t), el('dd', '', x)); o.replaceChildren(d, el('p', 'wn', 'You pay for hours, not for tokens. An idle hour costs the same as a busy one.')); }
      draw();
    },
    'api-or-own'(b) {
      const c = el('div', 'ctl g3'), pl = el('div', 'pl'), say = el('p', 'vd ok'); b.append(c, say, pl); const f = (l, id, v, unit) => field(c, l, { id, keep: 1, step: 'any', value: v, unit, on: draw }), A = f('Price of the API, input and output mixed', 'ao-a', .6, 'dollars a million'), H = f('Price of a rented GPU', 'ao-h', 4.5, 'dollars an hour'), T = f('Tokens that GPU can do', 'ao-t', 5000, 'a second'), D = f('Your tokens', 'ao-d', 50, 'million a day');
      function draw() { const cap = T.v * .0864, gpu = q => Math.max(1, Math.ceil(q / (cap || 1))) * H.v * 24, x = H.v * 24 / (A.v || 1), W = Math.max(D.v * 1.6, x * 1.6, 1), mx = Math.max(A.v * W, gpu(W)), X = q => 46 + 500 * q / W, Y = q => 180 - 160 * q / mx, pts = range(121).map(i => W * i / 120), a = A.v * D.v, g = gpu(D.v); say.textContent = x > cap ? `One GPU can do ${big(cap)} million tokens a day, and that would cost $${big(A.v * cap)} at the API. The GPU costs $${big(H.v * 24)}. The API stays cheaper.` : `At ${big(D.v)} million tokens a day: API $${big(a)}, rented $${big(g)} a day. The lines cross at about ${big(x)} million a day.`; pl.innerHTML = `<svg viewBox="0 0 560 226" class="draw" role="img" aria-label="Cost a day against tokens a day"><path class="f-n s-line" d="M46 180H546"/><path class="f-n s-pos" d="M${pts.map(q => X(q).toFixed(1) + ' ' + Y(A.v * q).toFixed(1)).join('L')}"/><path class="f-n s-neg" d="M${pts.map(q => X(q).toFixed(1) + ' ' + Y(gpu(q)).toFixed(1)).join('L')}"/><path class="f-n s-hot" stroke-dasharray="4 5" d="M${X(D.v)} 14V180"/><text class="h t-pos" x="${X(W) - 4}" y="${Math.max(14, Y(A.v * W) - 8)}" font-size="14" text-anchor="end">API</text><text class="h t-neg" x="${X(W) - 4}" y="${Y(gpu(W)) + 20}" font-size="14" text-anchor="end">rented GPU</text><text class="h t-soft" x="46" y="202" font-size="13">0</text><text class="h t-soft" x="546" y="202" font-size="13" text-anchor="end">${big(W)} million tokens a day</text></svg>`; }
      draw();
    },
  };
  function range(n) { return Array.from({ length: n }, (_, i) => i); }
  // every widget of a page, when it comes near the screen
  window.initWidgets = root => $$('[data-w]', root).forEach(s => {
    const b = $('.wb', s), go = () => { b.replaceChildren(); try { (W[s.dataset.w] ?? (() => { b.textContent = 'This part is missing.'; }))(b, s.dataset.o); } catch (e) { console.error(e); b.replaceChildren(el('p', 'wn', 'This part could not start in your browser. The lesson works without it.')); } };
    const need = !['descent', 'batching', 'fit', 'gpu-bill', 'api-or-own'].includes(s.dataset.w);
    const begin = () => { if (!need || window.MINNOW) return go(); const x = doc.createElement('script'); x.src = 'assets/minnow.js' + (doc.querySelector('script[src*="app.js"]')?.getAttribute('src').match(/\?.*/)?.[0] ?? ''); x.onload = go; x.onerror = () => b.replaceChildren(el('p', 'wn', 'The weights could not be loaded.')); doc.head.append(x); };
    if (window.IntersectionObserver && !s.dataset.now) { const o = new IntersectionObserver(e => { if (e.some(x => x.isIntersecting)) { o.disconnect(); begin(); } }, { rootMargin: '500px' }); o.observe(s); } else begin();
  });
})();
