---
title: Build your own inference engine
lead: "Queue, seats, batch, cache, streaming: you put everything from this part into about 80 lines, and prove that no answer changes."
docs: Orca | https://www.usenix.org/conference/osdi22/presentation/yu; PagedAttention and vLLM | https://arxiv.org/abs/2309.06180
---
::: strip
```fig w=720 h=250 alt="The engine: a queue of questions on the left, three seats in the middle that share one model, and a stream of tokens to each person on the right."
t(80, 28, 'queue', {b:true}); ['Dev', 'Tara', 'Zoya'].forEach((n, i) => box(30, 46 + i * 46, 100, 36, n, {fill:'sand'})); arrow([138, 110], [196, 110], {label:'free seat?', ly:-4});
t(300, 28, 'seats, each with its cache', {b:true}); [['Asha', 9], ['Ravi', 4], ['Meera', 6]].forEach(([n, u], i) => { t(262, 70 + i * 46, n, {a:'end'}); range(10, k => heat(k < u ? -1 : 0, 1, 272 + k * 14, 50 + i * 46, 14, 28)); });
box(448, 46, 92, 128, 'one\npass', {c:'pos', b:true}); range(3, i => arrow([416, 64 + i * 46], [444, 64 + i * 46], {}));
t(632, 28, 'streams', {b:true}); [' silver', ' river', '.'].forEach((s, i) => { arrow([544, 64 + i * 46], [578, 64 + i * 46], {c:'hot'}); tokens(584, 49 + i * 46, [s], {hl:[0]}); });
arrow([494, 180], [340, 200], {bend:-.12, c:'soft'}); t(400, 236, 'every token goes back to its own seat', {c:'soft', size:14});
```
Your engine. Three people share each pass of the model, the others wait in the queue, and everyone gets their tokens at once.
:::

## Part 1: a cache with seats

Until now the [cache](@kv-cache) grew by joining tables, and all rows had to be equally long. That is no good for people who come and go. So reserve one table with a fixed number of **seats**, and remember for each seat how many tokens it holds.

Three things change against Minnow's own `forward`:

- Every seat has its own **position**, so the [rotation](@positions) needs one start number per row.
- New keys and values are written into the seat's row, right after its last one.
- The mask says: look at your own tokens, up to your own position. Whatever a former guest left behind it stays invisible.

```python run file=seats.py hl=27-28,34-35
import torch
import torch.nn.functional as F

def turn(x, pos):
    """rotate() from minnow.py, with its own positions for each row."""
    d = x.shape[-1]
    speed = 10000.0 ** (-torch.arange(0, d, 2) / d)
    angle = pos[:, None, :, None] * speed
    cos, sin = [f(angle).repeat(1, 1, 1, 2) for f in (torch.cos, torch.sin)]
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin

class Seats:
    def __init__(self, m, seats, room=128):
        c = m.c
        shape = seats, c.num_key_value_heads, room, c.head_dim
        self.k = [torch.zeros(shape) for _ in m.model.layers]
        self.v = [torch.zeros(shape) for _ in m.model.layers]
        self.used = torch.zeros(seats, dtype=torch.long)

@torch.no_grad()
def one_pass(m, cache, seats, new):
    """Read new tokens, one row for each seat. Gives the scores after them."""
    c, x = m.c, m.model.embed_tokens(torch.tensor(new))
    seats, (S, T) = torch.tensor(seats), x.shape[:2]
    share = c.num_attention_heads // c.num_key_value_heads
    pos = cache.used[seats][:, None] + torch.arange(T)
    look = torch.arange(cache.k[0].shape[2]) <= pos[:, None, :, None]
    for i, block in enumerate(m.model.layers):
        at, h = block.self_attn, block.input_layernorm(x)
        q, k, v = [p(h).view(S, T, -1, c.head_dim).transpose(1, 2)
                   for p in (at.q_proj, at.k_proj, at.v_proj)]
        q, k = turn(q, pos), turn(k, pos)
        for table, fresh in ((cache.k[i], k), (cache.v[i], v)):
            table[seats[:, None], :, pos] = fresh.transpose(1, 2)
        k, v = [t[i][seats].repeat_interleave(share, 1)
                for t in (cache.k, cache.v)]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=look)
        x = x + at.o_proj(a.transpose(1, 2).reshape(S, T, -1))
        x = x + block.mlp(block.post_attention_layernorm(x))
    cache.used[seats] += T
    return m.model.norm(x[:, -1]) @ m.model.embed_tokens.weight.T

if __name__ == "__main__":
    from minnow import load, tokenizer
    m, tok = load(), tokenizer()
    texts = ["Zoya is a", "Kabir was hungry. Dev gave Kabir some"]
    cache = Seats(m, 2)
    for seat, text in enumerate(texts):
        ids = tok.encode(text).ids
        mine = one_pass(m, cache, [seat], [ids])[0]
        with torch.no_grad():
            whole = m(torch.tensor([ids]))[0, -1]
        print(f"seat {seat}: {len(ids):2} tokens, difference from Minnow's"
              f" own forward {(mine - whole).abs().max().item():.5f}")
```

It is the same mathematics in another arrangement. Always check such a rewrite against the slow version before you go on.

## Part 2: the loop

Now the plan from [Fill the empty seat](@continuous-batching). Each round does two things: one token for everybody who sits, then a seat for whoever waits. `yield` hands out each token in the moment it exists. That is **streaming**: the person reads along while the rest is still being calculated.

```python run file=engine.py with=seats.py hl=12-14,18-20
from collections import deque
from seats import Seats, one_pass

def serve(m, asks, seats=3, longest=30, end=0):
    """asks: pairs of a name and token ids. Yields (round, name, token)."""
    cache, queue, guest, clock = Seats(m, seats), deque(asks), {}, 0
    while queue or guest:
        clock += 1
        born = {}                                  # seat: its new token
        if guest:                                  # 1. everybody writes one
            rows = sorted(guest)
            scores = one_pass(m, cache, rows,
                              [[guest[s]["last"]] for s in rows])
            born = dict(zip(rows, scores.argmax(-1).tolist()))
        for s in range(seats):                     # 2. fill the free seats
            if s not in guest and queue:
                name, ids = queue.popleft()
                cache.used[s] = 0                  # forget the last guest
                guest[s] = {"name": name, "left": longest}
                born[s] = int(one_pass(m, cache, [s], [ids])[0].argmax())
        for s, token in born.items():              # 3. hand out, or say goodbye
            g = guest[s]
            g["last"], g["left"] = token, g["left"] - 1
            if token != end:
                yield clock, g["name"], token
            if token == end or g["left"] == 0:
                del guest[s]

if __name__ == "__main__":
    from finetune import chat
    from minnow import load, tokenizer
    m, tok = load("minnow-chat"), tokenizer()
    asks = [(n, chat(tok, q)) for n, q in [
        ("Asha", "What is the work of Zoya?"),
        ("Ravi", "What does Meera like to eat?"),
        ("Tara", "Which animal does Ravi have?")]]
    for clock, name, token in serve(m, asks, seats=2):
        if clock <= 3 or name == "Tara":
            print(f"round {clock:2}  {name}: {tok.decode([token])!r}")
```

Tara waits in the queue, because there are only two seats. She gets her first token in the very round after a seat has become free.

## Part 3: prove it

An engine that is fast and sometimes wrong is worthless. So serve 40 people, and compare every answer with the one that Minnow gives alone.

```python run with=engine.py,seats.py vary
import time
from corpus import questions
from engine import serve
from finetune import ask, chat
from minnow import load, tokenizer

m, tok = load("minnow-chat"), tokenizer()
qs = [q for q, _ in questions()][:40]
alone = [ask(m, tok, q) for q in qs]

for seats in (1, 4, 16):
    t0, texts, first = time.perf_counter(), {}, {}
    asks = [(i, chat(tok, q)) for i, q in enumerate(qs)]
    for clock, i, token in serve(m, asks, seats):
        texts.setdefault(i, []).append(token)
        first.setdefault(i, clock)
    took = time.perf_counter() - t0
    same = sum(tok.decode(texts[i]).strip() == alone[i] for i in range(40))
    print(f"{seats:2} seats: {clock:3} rounds, {took:.2f} s, "
          f"last person starts in round {max(first.values()):3}, "
          f"{same} of 40 answers the same")
```

Sixteen seats need 30 rounds instead of 402, and all 40 answers are the same as alone. The clock improves less than the rounds, about four times, because a round for sixteen is more work than a round for one, and because each of the 40 questions is still read alone. The other gain is the wait: the last person starts in round 20 and not in round 396.

::: trap The guest before you
Leave out the line `cache.used[s] = 0`, and with sixteen seats nothing crashes. The new person's text is appended to that of the former guest, and the model answers with someone else's conversation in view. When we tried it, 30 of the 40 answers were still right, so the mistake is easy to miss. (With one or four seats, the rows fill up after a few guests and the program stops.) Before that, one guest who asked for Ravi's colour was told about Ravi's dog. With real people that is a leak of private data. The comparison with "alone" catches it, so keep that test for as long as the engine lives.
:::

## What the large engines add

You now own a small version of the core of vLLM. The rest is refinement of parts you know:

| Yours | A real engine |
| --- | --- |
| a fixed row for each seat | [pages](@paged-cache), and shared beginnings |
| reads a prompt alone, in one piece | reads in pieces, together with the writing |
| `argmax` | temperature, top-p, [masks for JSON](@force-format) |
| one processor | [fast kernels](@fast-kernels), many GPUs |
| a Python function | a [server](@model-server) with an address on the network |

::: exercise Someone leaves
A person closes the browser in the middle of an answer. Add this to the engine: a set `gone` of names, and whoever is in it loses the seat before the next round. Test it with one person who leaves after three tokens.
---
Add `gone=()` to the arguments of `serve`, and put two lines at the start of each round, before anybody writes. The seat is then filled in the same round.

```python plain
    while queue or guest:
        clock += 1
        for s in [s for s in guest if guest[s]["name"] in gone]:
            del guest[s]
        born = {}
        ...
```

Pass in a set and add a name to it while you read the stream. If Dev leaves after his third token and there is one seat, Tara must get her first token in round 4. A server that doesn't do this keeps calculating for people who have left, and the others wait for it.
:::

::: quiz Why must each seat have its own position numbers?
- [ ] So that the engine knows who is sitting where
- [x] Because the guests are at different places in their own texts
- [ ] To sort the queue
---
One person is at token 5 and another at token 60 in the same pass. The rotation of keys and queries depends on the place in **their** text. With one number for all, the comparisons would be wrong.
:::

::: recap
- An engine is a loop: write one token for everybody, fill free seats, hand out.
- The cache is one table with seats. Position and mask belong to each seat.
- Streaming means giving out each token when it is born.
- Compare with the slow version after every change. Speed is worth nothing if the text differs.
:::
