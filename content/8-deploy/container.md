---
title: Pack the server so it starts anywhere
lead: "A container holds the program, not the weights. You write one file that starts the same model server on any GPU machine, and you know when it is really ready."
docs: vLLM, using Docker | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/deployment/docker.md; Docker, GPUs in Compose | https://raw.githubusercontent.com/docker/docs/main/content/manuals/compose/how-tos/gpu-support.md; Docker, secrets in Compose | https://raw.githubusercontent.com/docker/docs/main/content/manuals/compose/how-tos/use-secrets.md
---
::: strip
```fig h=250 alt="Inside the container: vLLM, PyTorch and CUDA libraries. Outside: the weights on a disk, the key in a file and the GPU driver."
box(24, 36, 150, 178, '', {c:'hot'}); t(99, 28, 'in the image', {c:'hot', size:14}); ['vLLM', 'PyTorch', 'CUDA libraries', 'Linux tools'].forEach((s, i) => box(36, 48 + i * 40, 126, 32, s, {size:14}));
t(272, 28, 'on the machine', {c:'soft', size:14}); box(212, 40, 124, 60, 'weights', {fill:'neg', sub:'a disk, many GB'}); box(212, 112, 124, 44, 'the key', {fill:'sand', sub:'a small file'}); box(212, 168, 124, 44, 'GPU and driver', {size:14});
[70, 134, 190].forEach((y, i) => arrow([210, y], [176, y], {c:['neg', 'sand', 'soft'][i]})); t(180, 240, '', {});
```
Everything that is the same everywhere goes in. Everything large, secret or tied to the machine stays outside.

```fig h=250 alt="Start-up time line: the container process starts, weights are loaded, the engine prepares, and only then is the server healthy."
t(180, 28, 'started is not ready', {b:true});
time(14, 48, 334, [['process', [[0, 2, 'sand']]], ['weights', [[2, 35, 'neg', 'load']]], ['engine', [[35, 65, 'pos', 'prepare']]], ['ready', [[65, 100, 'hot', 'answers']]]], {lw:72, rh:38, end:100});
t(180, 238, '', {});
```
The process runs after a moment. The first answer is possible much later. Whoever sends users in between gives them errors.
:::

## Why a container

On your rented GPU you typed five commands, and it worked. Next month you need the same on another machine, with the same versions. A **container image** is a packed copy of a program with everything it needs. A **container** is that image, running.

vLLM publishes a ready image, `vllm/vllm-openai`. So you do not write a Dockerfile at all. You write down **how to start it**, in a file named `compose.yaml`:

```yaml
services:
  model:
    image: vllm/vllm-openai:v0.36.0        # a fixed version, not "latest"
    command: ["Qwen/Qwen3-8B", "--max-model-len", "8192"]
    ports:
      - "127.0.0.1:8000:8000"              # only this machine can reach it
    volumes:
      - ./models:/root/.cache/huggingface  # the weights stay on the disk
      - vllm-cache:/root/.cache/vllm       # prepared code, reused at each start
    environment:
      VLLM_API_KEY: ${VLLM_API_KEY:?set a key first}
      HF_TOKEN_PATH: /run/secrets/hf_token
    secrets: [hf_token]
    ipc: host                              # shared memory for the engine
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 10s
      retries: 3
      start_period: 15m                    # loading is not a failure
    deploy:
      resources:
        reservations:
          devices:
            - {driver: nvidia, count: 1, capabilities: [gpu]}

secrets:
  hf_token:
    file: ./hf_token.txt
volumes:
  vllm-cache:
```

```sh plain gpu
$ docker compose up -d
$ docker compose ps
$ docker compose logs -f model
```

This file was put together from the three pages above. `docker compose config` accepts it, but it was not started here, for lack of a GPU. On the machine you need the NVIDIA driver and NVIDIA's container toolkit.

A model that is free to download needs no token. Then leave out the three places with `hf_token`.

## Three decisions in that file

**The weights stay outside.** Qwen3-8B has 16.4 GB. In the image, every new version of your settings would send these 16.4 GB again. On a disk they are downloaded once.

**The version is fixed.** `latest` means "whatever is new on the day it starts". One day a switch has changed its name, and your server does not come back at three in the morning.

**The health check knows about loading.** During `start_period`, a failed check does not count. Without it, the machine would call a loading server broken.

How long does loading take? Mostly the size of the weights divided by the speed of the disk:

```python run type
weights = 16.4                             # GB, Qwen3-8B in 16 bits
sources = {"network, 1 Gbit/s": 0.125, "network, 10 Gbit/s": 1.25,
           "cloud disk, 0.5 GB/s": 0.5, "fast local disk, 5 GB/s": 5.0}

for name, speed in sources.items():
    print(f"{name:24} {weights / speed:5.0f} s")
```

The speeds are round examples. Then the engine prepares its fast code, often for another part of a minute or more. The volume `vllm-cache` keeps that work for the next start.

::: predict A server needs one second to load. A client asks every 0.3 seconds. What does it see?
```python run vary
import threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

ready = False

class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if ready else 503)
        self.end_headers()
    def log_message(self, *a): pass

s = HTTPServer(("127.0.0.1", 0), Health)
threading.Thread(target=s.serve_forever, daemon=True).start()

def load():
    global ready
    time.sleep(1)                          # reading the weights
    ready = True

threading.Thread(target=load).start()
start, code = time.time(), 0
while code != 200:
    try: code = urlopen(f"http://127.0.0.1:{s.server_port}/health").status
    except HTTPError as e: code = e.code
    print(f"{time.time() - start:.1f} s: {code}")
    time.sleep(0.3)
s.shutdown()
```
---
503 means "I exist, but not yet". The program in front sends users only after the first 200. Whether a real server answers 503 or nothing at all while it loads, the rule is the same: wait for a 200 before you send anybody.
:::

::: note
vLLM has two addresses for this. `/health` says that its processes are alive. `/health_generate` makes the GPU do a small test, and so it also finds a card that hangs. Its docs use the first to restart a dead server, and the second to decide who gets users.
:::

::: trap A secret inside the image
`ENV HF_TOKEN=...` or `COPY .env` in a Dockerfile writes your key into the image. Everybody who gets the image can read it, even if a later line deletes the file, because each line is a layer that stays. Give keys at the start, as above, and put `hf_token.txt` and `.env` in `.gitignore`.
:::

::: exercise Your own tuned model
You have a folder `my-model/` from [merging your LoRA](@merge-export), beside `compose.yaml`. Which lines change?
---
The command and the first volume. The token is no longer needed:

```yaml
    command: ["/models/my-model", "--served-model-name", "support",
              "--max-model-len", "8192"]
    volumes:
      - ./my-model:/models/my-model:ro
      - vllm-cache:/root/.cache/vllm
```

`:ro` means the container can read the folder and never change it. `--served-model-name` is the name your app sends in `"model"`. Keep the same name when you replace the model later, and the app does not have to know.
:::

::: quiz Your image has 16 GB of weights inside. What is the main problem?
- [ ] The model answers more slowly
- [x] Each new version sends and stores all the weights again
- [ ] Docker cannot store files of that size
---
Speed is the same once the weights are on the GPU. But a change of one setting becomes a transfer of many gigabytes on each machine, which also makes a [cold start](@serverless) slower. Some teams still do it on purpose, for machines without a network.
:::

::: recap
- The image holds the program. Weights, keys and the GPU driver come from outside.
- Fix the version of the image.
- "Started" and "ready" are minutes apart. Send users after `/health` says 200.
- A key never goes into an image.
:::
