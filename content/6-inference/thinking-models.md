---
title: Paying for thoughts
lead: "A thinking model writes notes to itself before it answers. You will train two tiny models to see why that helps, and then count what it costs."
docs: DeepSeek-R1 | https://arxiv.org/abs/2501.12948; vLLM, reasoning outputs | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/features/reasoning_outputs.md
---
::: strip
```fig h=240 alt="Without thinking: question, then a short answer. With thinking: question, a long stretch of notes, then the short answer."
t(20, 40, 'answers at once', {a:'start', c:'soft', size:14}); box(20, 52, 50, 40, 'ask', {fill:'sand'}); box(74, 52, 40, 40, '20', {fill:'pos'});
t(20, 134, 'thinks first', {a:'start', c:'soft', size:14}); box(20, 146, 50, 40, 'ask', {fill:'sand'}); box(74, 146, 216, 40, '2,000 thinking tokens', {fill:'hot', size:14}); box(294, 146, 40, 40, '20', {fill:'pos'});
t(180, 220, 'the yellow part is written, waited for and paid', {size:14});
```
The notes are ordinary tokens. They come out one by one, like every other token.

```fig h=240 alt="Two bars: the model that answers directly gets 45 percent right, the one that writes steps 100 percent."
t(180, 26, 'the same small model', {b:true}); bars(10, 60, [['answers directly', 45, 'neg'], ['writes steps', 100, 'hot']], {lw:130, w:150, rh:50, max:100, fmt:v => v + '%', size:14}); t(180, 196, 'a coin toss would get 50%', {size:14}); t(180, 220, 'right answers, measured below', {c:'soft', size:14});
```
On a job with twelve small steps, writing the steps is the difference between guessing and knowing.
:::

## Why writing helps

A model does the same amount of work for each token: once through all its blocks. For "2 + 2" that is plenty. For a problem with twelve steps it may be too little, because there is no time between the question and the first word of the answer.

But a model that writes a step down gets another full pass for the next one. And it can [look back](@attention-idea) at what it wrote. The text becomes its scratch paper.

Try it. The job: is the number of ones in a row of 12 bits odd or even? Two copies of the same tiny model learn it from the same number of examples. One must answer at once. The other writes the count after each bit (odd or even so far), and its last note is the answer.

```python run hl=8-10
import torch
import torch.nn.functional as F
from minnow import Minnow

N = 12
def examples(n, steps, g):
    bits = torch.randint(0, 2, (n, N), generator=g)
    so_far = bits.cumsum(1) % 2                  # 1: odd up to here
    equals = torch.full((n, 1), 2)
    answer = so_far if steps else so_far[:, -1:]
    return torch.cat([bits, equals, answer], 1)

for steps in (False, True):
    torch.manual_seed(0); g = torch.Generator().manual_seed(1)
    m = Minnow(vocab_size=4, hidden_size=32, num_hidden_layers=2,
               num_key_value_heads=4, head_dim=8, intermediate_size=64)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(350):
        x = examples(96, steps, g)
        loss = F.cross_entropy(m(x[:, :-1])[:, N:].flatten(0, 1),
                               x[:, N + 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    test = examples(500, steps, g); text = test[:, :N + 1]
    with torch.no_grad():
        for _ in range(N if steps else 1):       # write token by token
            text = torch.cat([text, m(text)[:, -1:].argmax(-1)], 1)
    right = (text[:, -1] == test[:, -1]).float().mean().item()
    print("writes steps:    " if steps else "answers directly:",
          f"{right:.0%} right")
```

Same size, same number of training steps. The direct one is still tossing a coin. With notes, every step is easy, and twelve easy steps make a hard one.

This is a toy, and one honest limit belongs to it: we **showed** the second model good notes. Large thinking models learn them mostly through [rewards](@rewards): they try many ways of thinking, and the ways that end in a right answer are strengthened. DeepSeek-R1's authors report that such notes can appear from rewards alone, without examples written by people.

## What it costs

The server does not know that some tokens are thoughts. Each needs a [pass](@two-phases), a place in the [cache](@cache-size), and time.

```python run
question, answer, speed, price = 300, 200, 50, 2.0
# speed: tokens a second for one person. price: an example, not an offer:
# 2 dollars for a million written tokens. Reading is left out.
for thinking in (0, 500, 5000, 20000):
    written = thinking + answer
    print(f"{thinking:6,} thinking tokens: first word of the answer after"
          f" {thinking / speed:4.0f} s, {written * price / 1000:5.2f} dollars"
          " for 1,000 questions")
```

With 5,000 thinking tokens the answer costs 26 times more, and a person looks at an empty screen for more than a minute and a half. That is a good trade for a hard bug, and a bad one for "What are your opening hours?".

| Let it think | Let it answer at once |
| --- | --- |
| mathematics, code, planning | greeting, small talk, simple facts |
| many conditions at the same time | sorting mail into five folders |
| nobody waits: a job in the night | someone waits on a phone |

::: idea Try the cheap way first
Run [your own test](@own-test) twice, with and without thinking. Turn thinking on only for the kinds of question where the score really goes up.
:::

## Set a limit

A model can also think in circles. So limit it. vLLM counts the thinking tokens, and when the budget is used up, it forces the model to write the end mark of its notes. (It is the [mask](@force-format) again: only one text is allowed.)

```sh plain gpu
$ vllm serve Qwen/Qwen3-0.6B --reasoning-parser qwen3 \
    --reasoning-config '{"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}'
$ curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen3-0.6B", "thinking_token_budget": 500,
         "messages": [{"role": "user", "content": "9.11 or 9.8, which is greater?"}]}'
```

The flag `--reasoning-parser` separates the two parts. The thoughts come back in a field of their own, `reasoning`, and the answer in `content`.

::: trap A limit on the total
`max_tokens` counts thoughts **and** answer together. Set it to 1,000, and a model that thinks for 1,000 tokens returns an empty answer, and you still pay. Limit the thinking separately, and leave room for the answer.
:::

::: note Are the notes the real reason?
They help the model, but they are still text that a model wrote. They can contain a wrong step before a right answer, or leave out what decided it. Read them as a hint when you look for an error, not as a proof.
:::

::: exercise The bill for a support desk
10,000 questions a day. An answer has 150 tokens. A test shows: with 1,200 thinking tokens, 91% are right, without them 88%. For hard questions, a fifth of all, it is 77% against 62%, and for the easy ones there is no difference. What do you do? How many tokens are written each day?
---
Let only the hard fifth think. Everyone: 10,000 x 1,350 = 13.5 million tokens a day. Nobody: 1.5 million. Only the hard ones: 10,000 x 150 + 2,000 x 1,200 = 3.9 million, with the full gain. A small model or a simple rule can sort the questions. (The percentages are invented for this exercise.)
:::

::: quiz Why can a small model solve more when it writes steps?
- [ ] Writing makes its weights larger for a while
- [x] Each written token brings another full pass, and later passes can read it
- [ ] It searches the internet while it writes
---
More tokens mean more calculation, and the notes serve as memory. The weights stay the same.
:::

::: recap
- Thinking tokens are ordinary tokens: they take time, cache and money.
- They help when a job has several steps, because each step gets its own pass.
- Set a budget for the thoughts, and keep room for the answer.
- Measure where thinking helps, and use it only there.
:::
