"""Everything the fine-tuning lessons share: chat format, data, masking, a small training loop, LoRA."""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from corpus import PEOPLE, questions

END, USER, MODEL = 0, 1, 2   # the three special tokens of Minnow


def chat(tok, question, answer=None):
    """<|user|>question<|model|>answer<|end|> as token ids, and where learning is allowed."""
    ask = [USER] + tok.encode(question).ids + [MODEL]
    if answer is None:
        return ask
    reply = tok.encode(answer).ids + [END]
    return ask + reply, [-100] * len(ask) + reply


def pad(rows):
    """Rows of different length to one block. -100 means: no loss here."""
    n = max(len(ids) for ids, _ in rows)
    x = torch.tensor([ids + [END] * (n - len(ids)) for ids, _ in rows])
    y = torch.tensor([lab + [-100] * (n - len(lab)) for _, lab in rows])
    return x[:, :-1], y[:, 1:]


def train(m, rows, steps=300, lr=1e-3, size=16, seed=0, every=0):
    """The whole of fine-tuning: guess, measure, nudge the weights that may move."""
    r = random.Random(seed)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    log = []
    for step in range(steps):
        x, y = pad(r.sample(rows, min(size, len(rows))))
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        log.append(loss.item())
        if every and step % every == 0:
            print(f"step {step:4d}  loss {loss.item():.3f}")
    return log


def ask(m, tok, question, n=24, **how):
    ids = chat(tok, question)
    return tok.decode(m.write(ids, n, **how)[len(ids):]).strip()


def score(m, tok, pairs):
    """Share of the questions that get exactly the right answer."""
    return sum(ask(m, tok, q) == a for q, a in pairs) / len(pairs)


class LoRA(nn.Module):
    """A frozen layer with a thin trainable layer beside it."""

    def __init__(self, layer, r=4, alpha=8):
        super().__init__()
        self.layer, self.scale = layer.requires_grad_(False), alpha / r
        self.A = nn.Parameter(torch.randn(r, layer.in_features) / r ** 0.5)
        self.B = nn.Parameter(torch.zeros(layer.out_features, r))

    def forward(self, x):
        return self.layer(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merged(self):
        self.layer.weight.data += self.B.data @ self.A.data * self.scale
        return self.layer


def add_lora(m, names=("q_proj", "v_proj"), r=4, alpha=8):
    m.requires_grad_(False)
    for block in m.model.layers:
        for part in (block.self_attn, block.mlp):
            for n in names:
                if hasattr(part, n):
                    setattr(part, n, LoRA(getattr(part, n), r, alpha))
    return m


def merge_lora(m):
    for block in m.model.layers:
        for part in (block.self_attn, block.mlp):
            for n, layer in list(part.named_children()):
                if isinstance(layer, LoRA):
                    setattr(part, n, layer.merged())
    return m
