# How a lesson is written

One file per lesson, `content/<part>/<id>.md`. The order is in `tools/course.mjs`; a lesson may only use ideas from lessons above it, and links to others as `[text](@lesson-id)`. The reader starts from zero in AI, knows a little Python, and is learning English. They want to know what really happens, then do it.

## Shape

Front matter: `title` (3 to 7 plain words, no colon needed), `lead` (one or two sentences, in double quotes: what you can do or see after this lesson), `docs` ("Title | https://...; Title | https://..." : one to three primary pages that were really opened; take them from the research notes).

Then:

1. `::: strip` first, before any text: 1 to 3 figures with captions. They show the idea by themselves. The first figure is also the picture of the lesson in the part page, so it must stand alone.
2. Two to four `##` sections. Little theory, then a sum by hand or code, then what it means. Say why before how.
3. Where something moves or grows: `::: steps Title`, 3 to 6 figures of the same size, each with its caption.
4. `::: predict Question`, code (run), `---`, answer. Or `::: hand Title` for a sum with a pencil, `---`, solution.
5. `::: trap Title`: the mistake people really make.
6. `::: exercise Title`, task, `---`, solution (its code is run too).
7. One or two `::: quiz Question` (options `- [ ]` / `- [x]`, exactly one right, place varies), `---`, why.
8. `::: recap`, three to five list items.

Also: `::: idea Title` (one box for the one rule worth keeping, at most one per lesson), `::: note`, `::: deep Title` (closed, for the curious), `::: case Title` (a real, sourced case), `::: widget name` ... `:::` (an interactive part, see the list below; text inside becomes a caption).

About 4 to 7 KB with the drawings. Not every lesson needs every block: leave out what would only repeat. Short plain sentences. British spelling. No long dashes, no "simply" or "just", no jokes that need explaining, no hype. Explain a term in the sentence where it first appears. Numbers with their unit. Say plainly what is a rule of thumb, what is measured here, and what a maker claims.

## Truth

- Facts that change (prices, GPU specs, model names, licences, versions, flags) come only from `research/*.md`, with the link beside them and "read on 31 December 2026" once in the lesson (say "price list of October 2026" where the note gives an older copy). If the notes mark it *calc*, *secondary* or not confirmed, say so or leave it out. Never fill a gap from memory.
- A number about Minnow must come out of a run example or out of `lab/real.json`.
- Code that needs a GPU, a download from Hugging Face or a paid service cannot run here: write it as `python plain gpu` or `sh plain gpu`, take it from the official docs in `research/tools.md`, and keep it short. The page then says it was not run.
- Open-weight is not open source. Use the right word.

## Minnow, and the lab

The course has its own language model, **Minnow**: 217,664 weights, trained from random numbers in a few minutes on a processor, on stories about seven people of the village Neelpur (`lab/corpus.py`). It has the same parts and names as a Llama model. Small models in general are drawn as a small fish, large ones as a whale. Every python example runs in a folder where these files stand beside it: `minnow.py` (the model: `load`, `save`, `tokenizer`, `say`), `corpus.py` (`stories`, `questions`, `PEOPLE`), `finetune.py` (`chat`, `train`, `ask`, `score`, `LoRA`, `add_lora`, `merge_lora`), `tokenizer.json`, the folders `minnow-base`, `minnow-chat`, `checkpoints/step-0|50|200|1000`. READ `lab/minnow.py`, `lab/finetune.py`, `lab/corpus.py` before you write. If a lesson shows a part of the model, show the lines of that file, or a shorter version that gives the same numbers (and check that it does).

People in examples: Asha, Ravi, Meera, Kabir, Zoya, Dev, Tara.

## Code blocks

- ` ```python run ` runs with torch 2.16, and the page shows its output. Options: `type` (the reader types it by hand; one block per lesson at most), `hl=2,4-5` (marked lines), `file=x.py`, `with=x.py` (gives earlier blocks of this lesson to this one as files), `vary` (output differs each time: times), `stderr` (may write there).
- ` ```python error=ValueError ` must stop with that error.
- ` ```python plain ` a fragment; add `gpu` when it needs a GPU or a download. ` ```sh plain gpu ` the same for commands (lines start with `$ `).
- ` ```sh run ` lines starting with `$ ` really run (python, ls, wc ...).
- `text`, `json`, `yaml`, `toml`, `docker`, `http` are only shown.

Lines stay under 80 characters. Runs should take under 20 seconds on one processor core, 60 at the very most. Print few, rounded, labelled numbers. Set `torch.manual_seed(0)` when random. Prefer 8 to 20 lines.

## Figures

` ```fig w=360 h=230 alt="What one sees, in a sentence." cap="optional caption" ` with a few lines of JavaScript. Default 360 wide (reads well on a phone, two or three stand side by side in a strip; give all figures of one strip the same h). Use `w=720` for one wide figure (it scrolls on phones), not more. Dark page, light text. Colours have ONE meaning in the whole course: `pos` (coral) = a number above zero, heat, the thing that is computed or changes; `neg` (foam) = a number below zero, memory, stored things; `hot` (yellow) = the one thing to look at now; `sand` = text, people, data; `card`/`line`/`soft` = neutral. Never explain colours in a legend: label things directly.

Calls (x to the right, y down; text y is its base line):

- `t(x, y, 'text\nsecond line', {size:15, a:'start'|'end', b:true, mono:true, c:'ink|soft|pos|neg|hot|sand|on'})` middle by default. Never smaller than 13 (12 is the hard floor).
- `box(x, y, w, h, 'label', {fill:'card|n|pos|neg|hot|sand', c, sub:'second line', b, mono, size, dash})` returns `{l, r, t, b, c}` (points for arrows).
- `arrow([x,y], [x,y], {label, bend:.2, c, dash, lx, ly, la})`, `line(x1,y1,x2,y2,{c,sw,dash})`, `path(d,{c,fill,sw})`, `dot(x,y,r,c)`, `ring(x,y,r,{c,fill})`, `cross(x,y)`, `tick(x,y)`.
- `grid(x, y, [[.1,-2],[...]], {cell:26, cw, ch, show:1 (decimals), rl:[row labels], cl:[column labels], hl:[[r,c]], max, size})` numbers as warm and cold cells; `null` is an empty cell; `.cell(r,c)` gives the middle of a cell. `vec(x, y, [..], {v:true, cell, show})` one row, or standing with v.
- `bars(x, y, [['label', value, 'colour'], ...], {w:160, lw:80 (room for labels), rh:28, fmt: v => v + '%', max, mono})`.
- `tokens(x, y, ['One', ' day'], {hl:[1], size})` text cut in tokens (a space shows as a dot); returns `[{t, b, x, w}]`.
- `plot(x, y, w, h, [{p:[[x,y],...], c:'pos', label:'train', dots, dash}], {xt:[[value,'text']], yt:[...], xl:'x axis', yl:'y axis', x0,x1,y0,y1, xlog, ylog})` returns `{at}`. Leave 45 left for y marks, 45 below.
- `stack(x, y, w, h, [['weights', 16, 'neg'], ['cache', 4, 'pos']], {total:24})` parts of one bar, true to scale.
- `time(x, y, w, [['Asha', [[0,3,'neg','read'],[3,9,'pos','write']]], ...], {lw, rh, end, axis})` work over time.
- `chip(x, y, w, h, {nx:8, ny:5, on:12, hbm:3, label})` a GPU: warm squares compute, cold blocks are its memory. `rack(x, y, w, n, {gpus:8, on})` a server or rack. `minnow(x, y, k)` small fish (60 wide at k=1), `whale(x, y, k)` (206 wide at k=1).
- `brace(x, y1, y2, 'label')`, `under(x1, y, x2, 'label')`, `range(n, f)`, and `R`: real numbers from Minnow (see `lab/real.json`: list its keys first; use them wherever a figure shows weights, attention, probabilities or loss).

The build warns when text leaves the picture, overlaps or crosses a box edge. Fix every warning. Leave air. One idea per figure. Do not redraw the same box-and-arrow row in every lesson: choose the form that carries the idea (cells, bars, a curve, a timeline, a map to scale).

## Widgets (already built; use where listed in the outline)

`sampler`, `attention-map`, `one-weight`, `descent`, `lora-mix`, `fewer-bits`, `batching`, `fit`, `gpu-bill`, `api-or-own`, `tokeniser`, `minnow`.

## Check

    COURSE_PYTHON=.venv/bin/python node tools/verify.mjs <ids> --show    runs new examples, prints what they printed
    node tools/build.mjs --only <ids>                                             warnings for these lessons
