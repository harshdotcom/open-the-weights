// Numbers for the calculators. GPUs: gigabytes and gigabytes a second from the makers' pages, read 31 December 2026 (see the GPU table).
window.OTW_GPUS = [
  ['RTX 5070 Ti or 5080', 16, 896], ['RTX 3090', 24, 936], ['RTX 4090', 24, 1008], ['RTX 5090', 32, 1792], ['L4', 24, 300], ['L40S', 48, 864], ['RTX PRO 6000 Server', 96, 1597],
  ['A100 80 GB', 80, 2039], ['H100 SXM', 80, 3350], ['H200 SXM', 141, 4800], ['B200', 180, 7700], ['B300', 270, 7700], ['Rubin', 288, 19200],
  ['AMD MI300X', 192, 5300], ['AMD MI355X', 288, 8000], ['AMD MI455X', 432, 23300],
  ['DGX Spark', 128, 273], ['Ryzen AI Max+ 395', 128, 256], ['Mac, M5 Max', 128, 614], ['Mac Studio, M5 Ultra', 512, 1200]];
// Models: billions of weights, billions used per token, cache per token in KB (2 bytes per number), worked out from config.json
window.OTW_MODELS = [
  ['SmolLM2-135M', .135, .135, 22.5], ['SmolLM3-3B', 3.1, 3.1, 72], ['Qwen3-8B', 8.2, 8.2, 144], ['Any dense 14B (40 layers, 8 shared heads)', 14, 14, 160], ['Any dense 32B (64 layers, 8 shared heads)', 32, 32, 256], ['Any dense 70B (80 layers, 8 shared heads)', 70, 70, 320],
  ['sarvam-30b (experts)', 32, 2.4, 19], ['gpt-oss-120b (experts)', 117, 5.1, 72], ['DeepSeek-V3 (experts, MLA)', 671, 37, 68.6], ['Kimi-K3.1-Pro (experts, MLA)', 2800, 104, 104.6]];
