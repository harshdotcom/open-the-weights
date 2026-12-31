---
title: More copies when more people come
lead: "Add and remove copies of the model as the crowd changes. Learn which signal to follow, what the start-up time costs, and which copy should get which question."
docs: Ray Serve autoscaling | https://raw.githubusercontent.com/ray-project/ray/master/doc/source/serve/autoscaling-guide.md; KServe | https://raw.githubusercontent.com/kserve/kserve/master/README.md; NVIDIA Dynamo | https://raw.githubusercontent.com/ai-dynamo/dynamo/main/README.md
---
::: strip
```fig h=260 alt="Demand jumps from 9 to 55 questions a minute at minute 15; the capacity follows four minutes later and falls again after minute 35."
const S = [[0,12],[19,12],[19,60],[20,60],[20,72],[31,72],[31,60],[36,60],[36,48],[37,48],[37,36],[38,36],[38,24],[39,24],[39,12],[60,12]];
plot(48, 48, 296, 158, [{p:[[0,9],[15,9],[15,55],[35,55],[35,9],[60,9]], c:'sand'}, {p:S, c:'pos'}], {x0:0, x1:60, y0:0, y1:80, xt:[[0,'0'],[15,'15'],[35,'35'],[60,'60']], yt:[[0,'0'],[40,'40'],[80,'80']], xl:'minutes', yl:'questions a minute'});
t(196, 118, 'asked', {size:14, c:'sand'}); t(262, 66, 'possible', {size:14, c:'pos'}); arrow([98, 84], [121, 104], {c:'hot'}); t(94, 78, 'late', {size:14, c:'hot'});
```
A rush starts at minute 15. New copies of the model are ready only at minute 19. In between, a queue grows.

```fig h=260 alt="A router sends a returning chat to the copy that still has its cache, not to the next free copy."
t(180, 26, 'who gets the next question?', {b:true});
const q = box(14, 112, 92, 46, 'chat 7', {fill:'sand'});
const a = box(210, 48, 136, 50, 'copy 1', {sub:'chats 1, 4, 9'}), b = box(210, 112, 136, 50, 'copy 2', {c:'hot', sub:'chats 2, 7, 8'}), c = box(210, 176, 136, 50, 'copy 3', {sub:'chats 3, 5, 6'});
arrow(q.r, b.l, {c:'hot', sw:2.5}); arrow([106, 124], [206, 78], {dash:true}); arrow([106, 146], [206, 198], {dash:true});
t(180, 249, 'copy 2 has read chat 7 before', {size:14, c:'hot'});
```
The copies are equal, their memories are not. The right copy does not have to read the whole chat again.
:::

## Follow the queue, not the busy light

A **replica** is one full copy of the model on its own GPU or GPUs. Changing the number of replicas while the service runs is called **autoscaling**. Web servers usually do it by processor load. For a model that signal is useless: a GPU shows [100% busy with one question](@gpu-util) and also with a hundred.

Better count the questions that are open: those being answered plus those that wait. Let four rules face the same hour.

```python run type file=hour.py hl=15
import math
from collections import deque

def hour(rule, first=1, start_time=4, each=12):
    """One round a minute. One copy of the model answers 12 questions a minute."""
    copies, starting, queue = first, [], deque()
    worst, paid = 0, 0
    for now in range(60):
        copies += starting.count(now)                         # these are ready now
        starting = [t for t in starting if t > now]
        queue.extend([now] * (55 if 15 <= now < 35 else 9))   # a rush of 20 minutes
        asked = len(queue)
        for _ in range(min(asked, copies * each)):
            worst = max(worst, now - queue.popleft())
        want = min(6, max(1, rule(asked, copies)))
        have = copies + len(starting)
        starting += [now + start_time] * (want - have)
        paid += max(have, want)
        if want < have and not starting:
            copies -= 1                                       # let one go
    return worst, paid / 60

def by_queue(asked, copies):
    return math.ceil(asked / 12)

if __name__ == "__main__":
    for name, rule, first in [("always one copy", lambda a, c: 1, 1),
                              ("always five copies", lambda a, c: 5, 5),
                              ("GPU busy, add one", lambda a, c: c + 1, 1),
                              ("by open questions", by_queue, 1)]:
        worst, hours = hour(rule, first)
        print(f"{name:18}  longest wait {worst:2} min  {hours:.1f} GPU-hours")
```

The GPU is always busy, so the third rule adds copies up to the limit and never lets one go. It costs more than five fixed copies. The last rule costs about half as much and pays with a wait of 4 minutes.

## The start is the hard part

Those 4 minutes are the time a new copy needs: get a machine, load the image, read the weights, warm up. The numbers here are invented, but the effect is real.

::: predict A new copy needs 1, 4 or 15 minutes to start. What happens to the longest wait?
```python run with=hour.py
from hour import hour, by_queue

for start in (1, 4, 15):
    worst, hours = hour(by_queue, start_time=start)
    print(f"start-up {start:2} min: longest wait {worst:2} min, {hours:.1f} GPU-hours")
```
---
A slow start makes people wait **and** costs more. The copies come when the rush is nearly over, and by then the queue asks for all of them.
:::

A real example: on a workstation with one GB300, DeepSeek V4.1 Flash starts in [about 7 minutes](https://raw.githubusercontent.com/vllm-project/recipes/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml), and the very first start with new settings needs 75 to 90 minutes. So plan like this:

- Keep the weights on a disk inside the machine or very near it. Do not download them at each start.
- Keep one copy more than you need now.
- If the rush comes every day at 10, start the copies at 9:45 by the clock.
- For a model on eight GPUs, scaling by the minute rarely works. Set the number by the day, and let batch work fill the quiet hours.

## Send a chat back to its copy

With several copies, a **router** stands in front. Handing out questions in turn looks fair, but it wastes the [prefix cache](@paged-cache).

```python run
import random
from collections import OrderedDict

def found(route, copies=4, room=30, chats=100, questions=4000):
    r, kept, hits = random.Random(0), [OrderedDict() for _ in range(copies)], 0
    for i in range(questions):
        chat = r.randrange(chats)
        memory = kept[route(i, chat) % copies]
        hits += chat in memory
        memory[chat] = True
        memory.move_to_end(chat)
        if len(memory) > room:
            memory.popitem(last=False)              # the oldest chat is forgotten
    return hits / questions

print(f"in turn:                  {found(lambda i, chat: i):.0%} already read")
print(f"same chat to same copy:   {found(lambda i, chat: chat):.0%} already read")
```

Four memories that hold different chats are worth four times one memory. A good router weighs both: who has the cache, and who has a short queue. This is what "KV-aware" or "prefix-aware" routing means.

## Tools that do this for you

| Tool | Where it runs | What it adds |
|---|---|---|
| Ray Serve | a Ray cluster | keeps `target_ongoing_requests` open questions per copy |
| KServe | Kubernetes | one file describes a model service; uses vLLM and llm-d for language models |
| llm-d | Kubernetes | routing and splitting above vLLM or SGLang |
| NVIDIA Dynamo | servers or Kubernetes | KV-aware routing, split serving, a planner that follows your time limits |

**Kubernetes** is a program that keeps the wanted number of containers alive on many machines. If you do not run it already, do not start with it for one model. In Ray Serve the idea of this lesson is one line of settings:

```python plain gpu
llm_config = LLMConfig(
    model_loading_config={"model_id": "qwen3.5-0.8b",
                          "model_source": "Qwen/Qwen3.5-0.8B"},
    deployment_config={"autoscaling_config": {"min_replicas": 1,
                                              "max_replicas": 2,
                                              "target_ongoing_requests": 12}},
    engine_kwargs={"tensor_parallel_size": 1},
)
```

::: trap The limit you forgot
An autoscaler without a maximum turns a mistake, or an attack, into a bill. Set `max_replicas`, set a budget alarm, and decide what people see when the maximum is reached: a clear "busy, try again" is better than a wait without end.
:::

::: exercise Take one copy away slowly
The rule above lets a copy go as soon as the queue is short. In a real crowd that is nervous: copies stop and start all the time. Change `by_queue` so that a copy goes only when the others could do the work at 80% of their speed.
---
```python run with=hour.py
import math
from hour import hour, by_queue

def calm(asked, copies):
    want = math.ceil(asked / 12)
    if want < copies and asked > 0.8 * 12 * (copies - 1):
        return copies                               # too tight, keep it
    return want

for name, rule in ("quick", by_queue), ("calm", calm):
    worst, hours = hour(rule)
    print(f"{name}: longest wait {worst} min, {hours:.2f} GPU-hours")
```
In this smooth hour it costs almost nothing. It pays when the number of questions jumps up and down.
:::

::: quiz Which signal tells you best that a model server needs a second copy?
- [ ] GPU-Util is at 100%
- [ ] The memory of the GPU is almost full
- [x] The number of waiting requests keeps growing
---
GPU-Util is 100% with one user, and vLLM fills the memory with cache on purpose. A queue that grows is the one sign that work comes in faster than it goes out.
:::

::: recap
- Scale by open questions, never by the busy light.
- Start-up time decides how long people wait in a rush.
- Send a returning chat to the copy that has its cache.
- Always set a maximum.
:::
