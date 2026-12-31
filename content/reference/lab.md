---
title: Play with Minnow
lead: "The whole language model of this course runs inside this page. Change its weights, its luck and its number format, and watch what it writes."
---
Minnow has 217,664 weights and has read stories about one village, Neelpur. Your browser does the same sums as the Python file of the course, on weights stored in 8 bits. Nothing is sent anywhere, and "Undo everything" brings the first weights back.

## Every weight, and you can change it

::: widget minnow
Press a square, move its slider, and read the new text. One weight often changes nothing. Then set a whole row to 0, and choose "after fine-tuning" to see the same model when it has learned to answer.
:::

What the parts are called is explained in [the whole model](@whole-model), and more ways to change weights without training are in [Edit by hand](@edit-by-hand).

## Cut text into tokens

::: widget tokeniser
Type a name from the village, such as Asha, then your own name, then a word in Hindi. Minnow never learned the Hindi letters, so every byte becomes a token.
:::

The lesson: [text becomes tokens](@tokens).

## Turn the luck up and down

::: widget sampler
Put the temperature at 0.1 and look at the bars, then at 3. After that, write 20 more tokens at each setting and compare the stories.
:::

The lesson: [how the next token is picked](@sampling).

## See where a head looks

::: widget attention-map
Stay in block 2, head 1, and press "some" near the end. Almost all of its attention goes to the token before it, "Zoya". Then try other heads: each has its own habit.
:::

The lesson: [why a word looks at others](@attention-idea).

## Mix in the fine-tuning

::: widget lora-mix
At 0% it cannot answer the question. Move slowly to 100% and find the point where the right answer appears. Then go past 130%, and see what happens to the story and the answer.
:::

The lesson: [thin tables beside the weights](@lora-idea).

## Store it in fewer bits

::: widget fewer-bits
Set it to 8 bits, then go down one step at a time. The story stays sensible down to 3 bits. At 2 bits, each weight has only three possible values in its row, and the language is gone.
:::

The lesson: [the same model in fewer bits](@fewer-bits).

## The same model on your computer

The model, its training data and all the code are in the folder `lab/` of this course's repository. An ordinary processor is enough. You need Python and four packages: `torch`, `numpy`, `safetensors` and `tokenizers`.

```sh plain
$ cd lab
$ python -m pip install torch numpy safetensors tokenizers
$ python
```

Then this works, in the `lab` folder:

```python run
from minnow import load, say, tokenizer
from finetune import ask

tok = tokenizer()
print(say(load("minnow-base"), tok, "One morning, Asha", 24))
print(ask(load("minnow-chat"), tok, "What is the work of Zoya?"))
```

| File or folder | What is in it |
|---|---|
| `minnow.py` | the whole model, in one short file |
| `corpus.py` | writes every story and every question about Neelpur |
| `finetune.py` | the chat format, a small training loop and LoRA |
| `minnow-base` | the weights after reading the stories |
| `minnow-chat` | the weights after learning to answer |
| `checkpoints` | the weights after 0, 50, 200 and 1,000 steps of training |
| `train_base.py` | trains it again from random numbers, in a few minutes |
| `make_chat.py` | fine-tunes it into the model that answers |
| `to_gguf.py` | turns it into a file for llama.cpp (needs the package `gguf`) |

The browser shows the same model in 8 bits, so its text can differ a little from the text on your computer. How to set everything up, step by step, is in [the setup lesson](@setup).
