---
title: Set up your computer
lead: "Python, four packages and one folder. Everything that runs on Minnow needs no GPU. You want one only when you tune or serve a larger model yourself."
docs: PyTorch, start locally | https://pytorch.org/get-started/locally/; Python virtual environments | https://docs.python.org/3/library/venv.html
---
## Get the lab

The folder `lab/` of this course's repository holds the model, its training data and the short programs of the lessons. Put it somewhere on your computer and open a terminal in it. If you are reading a preview of the course, the folder comes with the repository when it is published.

```sh plain
$ python3 -m venv .venv
$ source .venv/bin/activate
$ python -m pip install torch numpy safetensors tokenizers
```

On Windows, the first line is `py -m venv .venv` and the second is `.venv\Scripts\activate`. The course was checked with Python 3.13 and PyTorch 2.16, which needs Python 3.11 or newer. The page of PyTorch gives the right command for your computer, with or without a GPU.

## See that it works

```python run type
from minnow import load, tokenizer, say

print(say(load(), tokenizer(), "One morning, Asha", 24))
```

If you see a small story, everything works.

## What is in the folder

| File | What it is |
|---|---|
| `minnow.py` | the whole model, in fewer than 160 lines |
| `corpus.py` | writes the stories of the village |
| `finetune.py` | chat format, training loop and LoRA |
| `train_base.py` | trains Minnow from random numbers |
| `make_chat.py` | makes the version that answers questions |
| `minnow-base`, `minnow-chat` | the weights before and after fine-tuning |
| `checkpoints` | the model at steps 0, 50, 200 and 1,000 of its training |

Later lessons use a few more packages. Install them when you get there.

```sh plain
$ python -m pip install transformers peft trl gguf llama-cpp-python
```

## No GPU?

You have three ways, and all can wait until [part 5](@tune-small) or later: a free notebook, a rented GPU for an hour, or a small model on your processor. [Your first rented GPU, safely](@rent-first-gpu) shows how to do it without a surprise on the bill.

::: trap Installing into the Python of your system
Without the virtual environment, packages of different projects overwrite each other. If `python` can't find `torch`, the environment is most likely not active: run the `activate` line again.
:::
