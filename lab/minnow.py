"""Minnow: a complete language model in one short file.

It has the same parts, in the same order and with the same names, as an open
model of the Llama family. Only the numbers are smaller.
"""
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).parent
CONFIG = dict(vocab_size=512, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, intermediate_size=176,
              max_position_embeddings=128, rope_theta=10000.0, rms_norm_eps=1e-5)


def rotate(x, start=0, theta=10000.0):
    """Turn each pair of numbers by an angle that grows with the position."""
    T, d = x.shape[-2], x.shape[-1]
    speed = theta ** (-torch.arange(0, d, 2) / d)
    angle = torch.arange(start, start + T)[:, None] * speed
    cos, sin = angle.cos().repeat(1, 2), angle.sin().repeat(1, 2)
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin


class RMSNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(c.hidden_size)), c.rms_norm_eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, wide = c, c.num_attention_heads * c.head_dim
        shared = c.num_key_value_heads * c.head_dim
        self.q_proj = nn.Linear(c.hidden_size, wide, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, shared, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, shared, bias=False)
        self.o_proj = nn.Linear(wide, c.hidden_size, bias=False)

    def forward(self, x, cache=None, keep=None):
        B, T, _ = x.shape
        q, k, v = [p(x).view(B, T, -1, self.c.head_dim).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj)]
        past = 0 if not cache else cache[0].shape[2]
        q, k = rotate(q, past, self.c.rope_theta), rotate(k, past, self.c.rope_theta)
        if cache is not None:
            if cache:
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
            cache[:] = [k, v]
        share = self.c.num_attention_heads // self.c.num_key_value_heads
        k, v = k.repeat_interleave(share, 1), v.repeat_interleave(share, 1)
        score = q @ k.transpose(-2, -1) / self.c.head_dim ** 0.5
        future = torch.ones(T, k.shape[2], dtype=torch.bool).triu(past + 1)
        look = score.masked_fill(future, float("-inf")).softmax(-1)
        if keep is not None:
            keep.append(look.detach())
        return self.o_proj((look @ v).transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn, self.mlp = Attention(c), MLP(c)
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(c), RMSNorm(c)

    def forward(self, x, cache=None, keep=None):
        x = x + self.self_attn(self.input_layernorm(x), cache, keep)
        return x + self.mlp(self.post_attention_layernorm(x))


class Minnow(nn.Module):
    def __init__(self, **config):
        super().__init__()
        self.c = c = SimpleNamespace(**{**CONFIG, **config})
        self.model = nn.ModuleDict(dict(
            embed_tokens=nn.Embedding(c.vocab_size, c.hidden_size),
            layers=nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers)),
            norm=RMSNorm(c)))
        for name, p in self.named_parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids, cache=None, keep=None):
        x = self.model.embed_tokens(ids)
        for i, block in enumerate(self.model.layers):
            x = block(x, cache[i] if cache is not None else None, keep)
        return self.model.norm(x) @ self.model.embed_tokens.weight.T

    def empty_cache(self):
        return [[] for _ in self.model.layers]

    @torch.no_grad()
    def write(self, ids, n=40, temperature=0.0, stop=0, seed=0):
        """Add up to n tokens to a list of ids, one at a time."""
        pick, cache = torch.Generator().manual_seed(seed), self.empty_cache()
        ids, new = list(ids), list(ids)
        for _ in range(n):
            logits = self(torch.tensor([new]), cache)[0, -1]
            if temperature == 0:
                t = int(logits.argmax())
            else:
                t = int(torch.multinomial((logits / temperature).softmax(-1), 1, generator=pick))
            if t == stop:
                break
            ids.append(t)
            new = [t]
        return ids


def load(name="minnow-base"):
    """Read a model from a folder of the lab, exactly as it was saved."""
    from safetensors.torch import load_file
    config = json.loads((HERE / name / "config.json").read_text())
    m = Minnow(**{k: config[k] for k in CONFIG})
    m.load_state_dict(load_file(HERE / name / "model.safetensors"))
    return m.eval()


def save(m, folder):
    """Write a folder that the transformers library can open too."""
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, folder / "model.safetensors",
              metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(dict(
        architectures=["LlamaForCausalLM"], model_type="llama", **vars(m.c), hidden_act="silu",
        attention_bias=False, tie_word_embeddings=True, bos_token_id=0, eos_token_id=0,
        dtype="float32"), indent=2))


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(HERE / "tokenizer.json"))


def say(m, tok, text, n=40, **how):
    """Continue a text and return the whole of it."""
    return tok.decode(m.write(tok.encode(text).ids, n, **how), skip_special_tokens=False)
