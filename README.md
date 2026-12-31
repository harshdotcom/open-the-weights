# Open the Weights

A course on how large language models work inside, and how to fine-tune, run, deploy and pay for
one: 4 opening pages, 131 lessons in eight parts, tables of GPUs, providers and open models,
calculators, a glossary and review questions. It has its own small language model, **Minnow**
(217,664 weights), which you can train, open, change, fine-tune and serve on an ordinary computer.
It also runs inside the page.

The site is plain and static. There is no server, no tracking, and nothing to install to build it
except Node.

## Look at it

```sh
node tools/build.mjs
```

Then open `dist/index.html` in a browser. Node 20 or newer is enough.
`node tools/build.mjs --single` also writes `dist-single/index.html`, the whole course in one file.

## Put it on GitHub Pages

1. Make a repository on GitHub. On a free plan it has to be public.
2. In the repository, open **Settings**, then **Pages**, and set **Source** to **GitHub Actions**.
3. Push this folder to the `main` branch.

The workflow in `.github/workflows/deploy.yml` builds the site and publishes it. Every later push
updates it. All links are relative, so it works under any repository name and any domain.
**Anyone on the internet can open a GitHub Pages site**, also when its repository is private.

## The lab

`lab/` holds Minnow. You need Python 3.11 or newer, and
`python -m pip install torch numpy safetensors tokenizers`.

| File | What it is |
| --- | --- |
| `minnow.py` | The whole model |
| `corpus.py` | Writes the stories that it learns from |
| `train_base.py` | Trains it from random numbers, about four minutes on four processor cores |
| `finetune.py`, `make_chat.py` | Fine-tuning, LoRA, and the version that answers questions |
| `to_gguf.py` | Turns it into a file for llama.cpp |
| `export.py` | Takes the numbers for the drawings and the page out of the model |

## Change a lesson

| Folder | What is in it |
| --- | --- |
| `content/` | The lessons, in Markdown. `AUTHORING.md` says how one is written |
| `tools/course.mjs` | The order of the lessons |
| `tools/fig.mjs` | The drawing kit: every picture is a few lines of code |
| `tools/look.mjs`, `assets/` | The look, the interactive parts and the fonts |
| `verified/` | What every example really printed |

After you change an example, run the checker, then the build:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
COURSE_PYTHON=.venv/bin/python node tools/verify.mjs
node tools/build.mjs
```

The build stops if an example was not run, or if a link inside the site is broken. Blocks marked
"needs a GPU, not run here" were not run. Prices, models and licences were read on 31 December 2026.

See `LICENSES.md` for the fonts and libraries.
