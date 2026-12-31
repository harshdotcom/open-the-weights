"""Take real numbers out of Minnow: lab/real.json for the drawings, assets/minnow.js for the page."""
import base64
import json
import struct
import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from corpus import FRIENDS, stories
from finetune import chat
from minnow import HERE, load, tokenizer

tok, m, c = tokenizer(), load(), load("minnow-chat")
site = Path(sys.argv[1])
r3 = lambda t, n=3: [[round(float(v), n) for v in row] for row in t]
R = {}


def top(model, ids, k=8):
    p = model(torch.tensor([ids]))[0, -1].softmax(-1)
    v, i = p.topk(k)
    return [[tok.decode([int(j)]).replace("\n", "\\n"), round(float(x), 4)] for x, j in zip(v, i)]


def loss_of(model, texts):
    s = n = 0
    for t in texts:
        ids = [0] + tok.encode(t).ids + [0]
        ids = torch.tensor([ids[:128]])
        s += F.cross_entropy(model(ids)[0, :-1], ids[0, 1:], reduction="sum").item()
        n += ids.shape[1] - 1
    return s / n


with torch.no_grad():
    held = stories(60, 99)
    R["next"] = {p: top(m, tok.encode(p).ids) for p in
                 ["Zoya is a", "Kabir was hungry. Dev gave Kabir some", "One morning, Asha went to the", "Tara has a"]}
    for p in ["Kabir has a green parrot. The", "Asha was hungry. Ravi gave Asha some"]:
        ids, keep = tok.encode(p).ids, []
        m(torch.tensor([ids]), keep=keep)
        R.setdefault("attention", {})[p] = dict(
            tokens=[tok.decode([i]) for i in ids],
            heads={f"{l+1}.{h+1}": r3(keep[l][0, h], 2) for l in range(4) for h in range(4)})
    W = m.state_dict()
    R["weights"] = {
        "embed_names": {n: r3([W["model.embed_tokens.weight"][tok.encode(" " + n).ids[0]][:16]])[0] for n in FRIENDS},
        "q_proj_1": r3(W["model.layers.0.self_attn.q_proj.weight"][:12, :16]),
        "down_proj_2": r3(W["model.layers.1.mlp.down_proj.weight"][:12, :16]),
        "norm": [round(float(v), 3) for v in W["model.norm.weight"][:16]]}
    R["log"] = json.loads((HERE / "minnow-base/log.json").read_text())     # [step, training loss, held-out loss]
    R["chat_log"] = json.loads((HERE / "minnow-chat/log.json").read_text())  # loss; people: [people taught, score on them, score on others]
    R["held_loss"] = dict(base=round(loss_of(m, held), 4), chat=round(loss_of(c, held), 4))
    # fewer bits: one scale for each row
    R["bits"] = []
    for b in (8, 6, 5, 4, 3, 2):
        q = load()
        for p in q.parameters():
            if p.dim() == 2:
                step = p.abs().amax(1, keepdim=True) / (2 ** (b - 1) - 1)
                p.copy_((p / step).round() * step)
        R["bits"].append([b, round(loss_of(q, held), 4)])
    # switch one head off at a time
    R["head_off"] = []
    for l in range(4):
        row = []
        for h in range(4):
            q = load()
            q.model.layers[l].self_attn.o_proj.weight[:, h * 16:(h + 1) * 16] = 0
            row.append(round(loss_of(q, held) - R["held_loss"]["base"], 3))
        R["head_off"].append(row)
    # logit lens: what each block would say if it were the last
    ids = tok.encode("Kabir was hungry. Dev gave Kabir some").ids
    x, R["lens"] = m.model.embed_tokens(torch.tensor([ids])), []
    for i in range(5):
        if i:
            x = m.model.layers[i - 1](x)
        p = (m.model.norm(x[0, -1]) @ m.model.embed_tokens.weight.T).softmax(-1)
        v, j = p.topk(3)
        R["lens"].append([[tok.decode([int(a)]), round(float(b), 3)] for a, b in zip(j, v)])
    R["norms"] = {k: [round(float(s.self_attn.o_proj.weight.norm()), 2), round(float(s.mlp.down_proj.weight.norm()), 2)] for k, s in enumerate(m.model.layers)}
    R["parts"] = {}
    for n, p in m.named_parameters():
        k = n.split(".")[-2] if "layers" in n else n.split(".")[1]
        R["parts"][k] = R["parts"].get(k, 0) + p.numel()
(HERE / "real.json").write_text(json.dumps(R))

shapes, mx = [], {}
def pack(model):
    out = b""
    for n, p in model.state_dict().items():
        if p.dim() == 1:
            out += struct.pack(f"<{len(p)}f", *p.tolist())
            continue
        for row in p:
            s = float(row.abs().max()) / 127
            out += struct.pack("<f", s) + bytes((row / s).round().to(torch.int8).numpy().tobytes())
    return base64.b64encode(out).decode()
for n, p in m.state_dict().items():
    shapes.append([n, 1, len(p)] if p.dim() == 1 else [n, *p.shape])
    mx[n] = round(float(p.abs().max()), 3)
t = json.loads((HERE / "tokenizer.json").read_text())["model"]
vocab = [k for k, _ in sorted(t["vocab"].items(), key=lambda kv: kv[1])]
merges = [" ".join(x) if isinstance(x, list) else x for x in t["merges"]]
D = dict(layers=4, heads=4, kv=2, hd=16, total=sum(p.numel() for p in m.parameters()), shapes=shapes, max=mx,
         vocab=vocab, merges=merges, base=pack(m), chat=pack(c))
(site / "assets/minnow.js").write_text("// Minnow before and after fine-tuning, 8 bits for each weight. Made by lab/export.py\nwindow.MINNOW=" + json.dumps(D, ensure_ascii=False) + ";\n")
print({k: (v if k in ("held_loss", "bits", "head_off", "lens", "parts") else "...") for k, v in R.items()})
