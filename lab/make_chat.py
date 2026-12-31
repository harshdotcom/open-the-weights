"""Make minnow-chat: the same model after fine-tuning on questions and answers."""
import json
import random
import torch
from corpus import PEOPLE, questions, stories
from finetune import ask, chat, score, train
from minnow import HERE, load, save, say, tokenizer

OTHER = {  # the same question in other words
    "What does {a} like to eat?": ["What food does {a} like?", "Tell me what {a} likes to eat."],
    "Which animal does {a} have?": ["What animal does {a} have?", "Does {a} have an animal?"],
    "What is the work of {a}?": ["What does {a} do every day?", "What is {a}?"],
    "Which colour does {a} wear?": ["What colour is the shirt of {a}?", "Which shirt does {a} wear?"],
}


def pairs(people):
    """Questions about these people, each asked in three ways."""
    out = []
    for a in people:
        for q, answer in questions([a]):
            asks = next([k] + v for k, v in OTHER.items() if k.format(a=a) == q)
            out += [(k.format(a=a), answer) for k in asks]
    return out


# ten people are never asked about in training: Dev, Tara and the last eight
HELD = ["Dev", "Tara"] + list(PEOPLE)[-8:]
SEEN = [p for p in PEOPLE if p not in HELD]

if __name__ == "__main__":
    torch.manual_seed(0)
    tok, m = tokenizer(), load()
    rows = [chat(tok, q, a) for q, a in pairs(SEEN)]
    curve = []
    for n in (2, 5, 10, 20, 30):   # how many people of examples does it take?
        x = load()
        train(x, [chat(tok, q, a) for q, a in pairs(SEEN[:n])], 400, 1e-3)
        curve.append([n, score(x, tok, pairs(SEEN[:n])), score(x, tok, pairs(HELD))])
        print(curve[-1], flush=True)
    r = random.Random(0)
    keep = [(t[:100], t[:100]) for t in ([0] + tok.encode(s).ids + [0] for s in stories(400, 5))]
    log = train(m, rows + keep, 900, 1e-3)
    print("loss", round(sum(log[-20:]) / 20, 3), "seen", score(m, tok, pairs(SEEN)), "held", score(m, tok, pairs(HELD)))
    for q, a in questions(["Dev", "Tara"]):
        print("  ", q, "->", ask(m, tok, q), "| right:", a)
    print("  ", say(m, tok, "One morning, Asha", 40))
    save(m, HERE / "minnow-chat")
    (HERE / "minnow-chat/log.json").write_text(json.dumps(dict(loss=log[::10], people=curve)))
