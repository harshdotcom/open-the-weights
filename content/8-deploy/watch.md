---
title: Notice trouble before your users do
lead: "Read the numbers a model server publishes, turn them into cost and waiting time, and ask it a few fixed questions every hour to notice when it is fast but wrong."
docs: Metrics in vLLM 0.36 (source file) | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/vllm/v1/metrics/loggers.py; Production metrics, vLLM docs | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/usage/metrics.md
---
::: strip
```fig h=256 alt="Over twelve hours the speed line stays flat while the share of right answers falls from 100% to 25% at hour 8."
plot(52, 48, 290, 150, [{p:[[0,96],[1,97],[2,95],[3,97],[4,96],[5,97],[6,96],[7,97],[8,97],[9,96],[10,97],[11,96]], c:'neg'}, {p:[[0,100],[7,100],[8,25],[11,25]], c:'pos', dots:true}], {x0:0, x1:11, y0:0, y1:105, xt:[[0,'0 h'],[4,'4 h'],[8,'8 h']], yt:[[0,'0'],[50,'50'],[100,'100']], xl:'time', yl:'percent'});
t(120, 92, 'answers in time', {size:14, c:'neg'}); t(152, 146, 'answers that are right', {size:14, c:'pos'});
```
At hour 8 somebody changed the chat template. Every technical light stays green. Only fixed test questions show it. (The cold line is an invented example, the 25% is measured below.)

```fig h=256 alt="The life of one request as a bar: wait in the queue, read the prompt, write the answer, with the name of the metric for each part."
t(180, 28, 'one request, 5 seconds', {b:true});
stack(16, 50, 328, 46, [['wait', 1, 'sand'], ['read', 0.9, 'pos'], ['write', 3.1, 'neg']], {total:5});
[['wait', 'request_queue_time_seconds', 132, 'sand'], ['read', 'request_prefill_time_seconds', 160, 'pos'], ['write', 'request_decode_time_seconds', 188, 'neg']].forEach(([a, b, y, c]) => { t(62, y, a, {a:'end', size:14, c}); t(74, y, b, {a:'start', size:13.5, mono:true}); });
t(180, 232, 'each name begins with vllm:', {size:13.5, c:'soft'});
```
When people say "it is slow", these three numbers say where. Each cause has a different cure.
:::

## Numbers the server already gives you

A vLLM server publishes its numbers as plain text at the address `/metrics`. A program such as **Prometheus** reads them every few seconds and keeps the history. There are three kinds. A **gauge** is a value now. A **counter** only grows, so you need the difference between two readings. A **histogram** counts how many requests stayed under each limit.

These two readings are one hour apart. The numbers are made up, the names are the real ones.

```python run type
before = """vllm:prompt_tokens_total 81000000
vllm:generation_tokens_total 9200000
vllm:prefix_cache_queries_total 81000000
vllm:prefix_cache_hits_total 41000000
vllm:num_preemptions_total 12"""
after = """vllm:prompt_tokens_total 97200000
vllm:generation_tokens_total 11000000
vllm:prefix_cache_queries_total 97200000
vllm:prefix_cache_hits_total 53150000
vllm:num_preemptions_total 12"""

def read(text):
    return {k.removeprefix("vllm:"): float(v) for k, v in map(str.split, text.splitlines())}

a, b = read(before), read(after)
d = {k: b[k] - a[k] for k in a}                          # what happened in this hour
print(f"writes {d['generation_tokens_total'] / 3600:.0f} tokens a second")
print(f"cache hits {d['prefix_cache_hits_total'] / d['prefix_cache_queries_total']:.0%}")
print(f"thrown out and read again: {d['num_preemptions_total']:.0f}")

price = 4.50                                             # dollars for this hour
print(f"${price / (d['generation_tokens_total'] / 1e6):.2f} per million written tokens")
```

The price is what one H100 costs per hour at [Nebius](https://nebius.com/prices) (read on 31 December 2026). Now the bill is something you can watch like the temperature. If the crowd halves, the cost per token doubles, because the GPU costs the same.

## Eight lights are enough

| Watch | Light turns red when | Usual cause and cure |
|---|---|---|
| `num_requests_waiting` | it grows for minutes | too many people: [one more copy](@autoscale) |
| `kv_cache_usage_perc` | it stays near 1 | long chats: limit the length, or more memory |
| `num_preemptions_total` | it rises every minute | too many seats: lower `--max-num-seqs` |
| `time_to_first_token_seconds` | P99 breaks your promise | queue, or long prompts |
| `inter_token_latency_seconds` | P99 breaks your promise | prompts of others: [smaller pieces](@split-serving) |
| `prefix_cache_hits_total` / `..._queries_total` | it falls suddenly | someone put the date at the start of the system prompt |
| errors and timeouts | above your normal level | read the log |
| dollars per million tokens | above your plan | idle GPUs |

Send an alarm only for things a person must do now. A light that is red every day is a light nobody sees.

## Fast, cheap and wrong

None of these numbers looks at the answers. So let a small program ask fixed questions with known answers every hour, just as a user would. Here the Minnow service first works. Then an "improvement" replaces the special tokens of the [chat template](@data-format) with ordinary words.

```python run hl=11-12
from corpus import questions
from finetune import chat
from minnow import load, tokenizer

m, tok = load("minnow-chat"), tokenizer()
fixed = questions(["Asha", "Ravi", "Meera", "Kabir", "Zoya"])

def monday(q):
    return chat(tok, q)

def tuesday(q):
    return tok.encode(f"User: {q} Model:").ids      # looks harmless

for day in (monday, tuesday):
    right, shown = 0, ""
    for q, answer in fixed:
        ids = day(q)
        got = tok.decode(m.write(ids, 24)[len(ids):]).strip()
        right += got == answer
        shown = shown or got
    print(f"{day.__name__:8} {right} of {len(fixed)} right.  First answer: {shown}")
```

On Tuesday the server answers every request, on time, in good English. Three of four answers are wrong. Only the fixed questions notice. Take them from [your own test](@own-test), and choose questions that a user would really ask.

::: trap The log knows too much
A log with full questions and answers is very useful, and it is a second copy of everything your users told you. Keep counts, lengths, times and the version of the model for all requests. Keep full text only where you have a reason and permission, for a short time, and let few people read it.
:::

::: exercise Read a histogram
Out of 2,000 requests, 1,400 got the first word within 0.25 s, 1,900 within 0.5 s, 1,985 within 1 s and all within 2.5 s. You promised 1 second for 99 of 100. Do you keep the promise?
---
```python run
limits = {0.25: 1400, 0.5: 1900, 1.0: 1985, 2.5: 2000}
for limit, count in limits.items():
    print(f"within {limit:4} s: {count / 2000:.2%}")
p99 = next(limit for limit, count in limits.items() if count / 2000 >= 0.99)
print("P99 is at most", p99, "s")
```
Yes: 99.25% are within one second. A histogram only knows its own limits, so put one of them exactly at your promise.
:::

::: quiz The queue is empty, the cache is half full, and yet the first word takes 4 seconds. Where do you look first?
- [ ] At the number of copies
- [x] At the time for reading the prompt
- [ ] At the time between tokens
---
There is no wait for a seat, so the time goes into the prompt. Perhaps the prompts became longer, or the prefix cache stopped helping.
:::

::: recap
- Counters need two readings, histograms need a good limit.
- Queue, read, write: find the slow part before you buy anything.
- Watch dollars per million tokens, not only dollars.
- Ask fixed questions every hour. A server can be healthy and wrong.
:::
