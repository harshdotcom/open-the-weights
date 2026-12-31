"""Train Minnow from random numbers. About four minutes on an ordinary processor."""
import sys, time, torch, torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from corpus import stories
from minnow import Minnow, save, say, HERE

def make_tokenizer(texts):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=512, special_tokens=["<|end|>", "<|user|>", "<|model|>"], show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok

def batches(data, size, length, steps, seed=0):
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        at = torch.randint(len(data) - length - 1, (size,), generator=g)
        x = torch.stack([data[i:i + length + 1] for i in at])
        yield x[:, :-1], x[:, 1:]

def main(steps=5000, lr=3e-3):
    torch.manual_seed(0)
    texts = stories(40000)
    tok = make_tokenizer(texts); tok.save(str(HERE / "tokenizer.json"))
    ids = [t for e in tok.encode_batch(texts) for t in e.ids + [0]]
    val = torch.tensor([t for e in tok.encode_batch(stories(500, seed=99)) for t in e.ids + [0]])
    data = torch.tensor(ids); m = Minnow()
    print(f"{len(data):,} tokens, {sum(p.numel() for p in m.parameters()):,} weights", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    log, t0 = [], time.time()
    for step, (x, y) in enumerate(batches(data, 32, 96, steps)):
        now = lr * min(1, (step + 1) / 100) * (0.5 * (1 + torch.cos(torch.tensor(3.1416 * step / steps)).item()) * 0.95 + 0.05)
        for g in opt.param_groups: g["lr"] = now
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                vx, vy = next(batches(val, 64, 96, 1, 7)); v = F.cross_entropy(m(vx).flatten(0, 1), vy.flatten()).item()
            log.append([step, loss.item(), v]); print(f"step {step:5d}  train {loss.item():.3f}  held-out {v:.3f}  {time.time()-t0:.0f}s", flush=True)
        if step in (0, 50, 200, 1000):
            print("   ", say(m, tok, "One morning, Asha", 30)[:160].replace("\n", " "), flush=True)
            save(m, HERE / "checkpoints" / f"step-{step}")
    save(m, HERE / "minnow-base")
    import json; (HERE / "minnow-base/log.json").write_text(json.dumps(log))
    for p in ["One morning, Asha", "Ravi has", "Zoya is a", "Kabir was hungry. Dev gave Kabir some"]: print(">", say(m, tok, p, 50))

if __name__ == "__main__": main(*map(int, sys.argv[1:]))
