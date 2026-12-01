# Results

Measured numbers only. Each section lists hardware, model, settings and date, so runs can be compared.
All latencies are wall-clock milliseconds from `common.stats.summarize`, measured after warm-up.

## Environment: Apple M3 Pro (CPU-only steps)

| | |
|---|---|
| Date | 2026-11-30 |
| Machine | MacBook Pro, Apple M3 Pro (5 performance + 6 efficiency cores), 18 GB unified memory |
| OS | macOS 27.0.1 |
| Software | Python 3.13.6, torch 2.15.0, onnxruntime 1.32.0, transformers 4.57.6, optimum 2.1.0 |
| Install | `requirements-mac.txt` |

GPU results (CUDA / TensorRT EPs, vLLM, voice agent, profiling) are still to come; see the last section.

---

## 01a: Whisper encoder, PyTorch vs ONNX Runtime EPs

`make onnx-coreml COREML="ALL CPUAndGPU"`, i.e.
`python 01_onnx/export_whisper_encoder.py --iters 30 --coreml ALL CPUAndGPU`

Model `openai/whisper-small` encoder, fp32, batch 1, input `(1, 80, 3000)` (30 s of audio). Exported with the
torch dynamo exporter (opset 17), 353 MB of weights. 5 warm-up iterations, 30 timed.
The table is the second of two back-to-back runs, so the CoreML compile cache is warm.

| Backend | p50 | p95 | p99 | Session load | max \|err\| vs torch |
|---|---:|---:|---:|---:|---:|
| torch (CPU) | 438.9 | 452.6 | 463.7 | n/a | (reference) |
| ORT CPU | 1051.7 | 1218.8 | 1334.8 | 0.6 s | 7.5e-4 |
| ORT CoreML, `MLComputeUnits=ALL` | 111.3 | 114.9 | 122.9 | 34.6 s (cold: 169.8 s) | 6.5e-4 |
| ORT CoreML, `MLComputeUnits=CPUAndGPU` | **101.7** | **111.2** | **111.3** | 0.6 s (cold: 101.6 s) | 6.5e-4 |

**What this shows**

- **CoreML on the M3 GPU is 4.3x faster than torch on CPU at p50, with a very tight tail** (p99 within 10% of p50).
  `CPUAndGPU` beat `ALL`, which may also schedule the Neural Engine, on both latency and load time.
- **Static shapes are a precondition for CoreML.** With the exported model's symbolic `batch` axis, CoreML claimed
  only 240 of 519 nodes across 75 partitions (default NeuralNetwork format), and ran at about **4,300 ms, 4x
  slower than plain CPU**: every partition boundary is a CPU↔CoreML hop. `MLProgram` raised coverage to 435
  nodes, but the model failed to compile (CoreML error -14). Pinning `batch=1` gave **one partition covering the
  whole graph**. The script now writes a static-batch copy automatically for CoreML runs. This is the same lesson
  as TensorRT optimization profiles: accelerators want shapes fixed ahead of time.
- **Cold start is the price.** The first CoreML compile took 100–170 s. `ModelCacheDirectory` cut the
  `CPUAndGPU` load to 0.6 s on the next run. `ALL` still spends 35 s at load even with the cache warm,
  presumably on Neural Engine specialization that the ORT cache does not cover.
  In production you would compile at build or deploy time, never on the request path.
- **ORT CPU is 2.4x *slower* than torch here, not misconfigured.** Thread count (0 vs 5) and graph
  optimization level (BASIC / EXTENDED / ALL) all landed between 1,070 and 1,340 ms. The exported graph has
  attention and GELU decomposed into MatMul/Softmax/Erf with no fused ops, and on Apple silicon torch's matmuls use
  Accelerate/AMX while ORT's CPU EP uses its own NEON kernels. Running ORT's transformer graph optimizer to fuse
  attention is a reasonable next experiment.
- Parity: every ORT backend is within 1e-3 absolute of the torch output.

## 01b: Whisper end to end (encoder + autoregressive decoder)

`python 01_onnx/bench_whisper_e2e.py --audio artifacts/sample.wav --iters 10`

`openai/whisper-small`, fp32, greedy decoding. Input: a 7.0 s English utterance synthesized with macOS `say`,
16 kHz: *"Hi, I'd like to book a table for four people tomorrow evening at seven. Do you have anything near the
window?"* Both backends produced the identical, correct transcript.

| Backend | p50 | p95 | Real-time factor (lower is better) |
|---|---:|---:|---:|
| torch (CPU) | 1566.8 | 1581.6 | 0.22 |
| Optimum ORT (CPU) | 2851.5 | 3618.1 | 0.41 |

With n=10, p99 equals the max, so only p50 and p95 are reported. The ORT gap matches the encoder result above.
Optimum's ORT path does not yet expose CoreML here.
(With the script's default synthetic noise input, Whisper decodes just "you", so the decoder does almost no
work and the result mostly measures the encoder. Use real speech.)

## 03: Dynamic batcher under Poisson load

### Simulated model: 8 ms fixed cost per call + 1 ms per item

`make batching` (`--rps 150 --duration 5`)

Batch-1 capacity on paper is 1 / (8 + 1) ms = 111 req/s, so 150 req/s offered must collapse without batching.

| Config | n | p50 | p95 | p99 | avg batch | served req/s |
|---|---:|---:|---:|---:|---:|---:|
| batch≤1, wait 0 ms (no batching) | 698 | 1435.8 | 2560.0 | 2652.3 | 1.0 | 91.0 |
| batch≤8, wait 2 ms | 701 | **20.1** | **28.7** | **30.9** | 2.1 | 139.7 |
| batch≤16, wait 5 ms | 699 | 23.8 | 34.0 | 36.6 | 2.7 | 139.4 |
| batch≤32, wait 10 ms | 685 | 28.1 | 41.0 | 45.5 | 3.6 | 136.1 |
| batch≤64, wait 20 ms | 679 | 35.8 | 52.7 | 56.1 | 5.0 | 134.7 |

Without batching the queue grows without bound (served 91 of 150 req/s, p99 2.7 s). An average batch of just 2.1
amortizes the fixed cost enough to keep up, and p99 drops 86x. Beyond that, a longer `max_wait` only adds
latency: p99 rises steadily from 31 to 56 ms while throughput stays flat.

### Real model: whisper-small encoder on ORT CPU

`python 03_batching/dynamic_batcher.py --rps 0.8 --duration 15 --onnx artifacts/whisper-small-encoder.onnx`

Batching **cannot help on this backend**, because ORT CPU has no fixed per-call cost to amortize:

| Batch size | Call p50 | Per-item cost |
|---:|---:|---:|
| 1 | 1109 ms | 1109 ms |
| 2 | 2309 ms | 1155 ms |
| 4 | 4406 ms | 1101 ms |
| 8 | 10752 ms | 1344 ms |

Per-item cost is flat, and worse at batch 8, so capacity is about 0.9 req/s however requests are grouped. The Poisson sweep
at 0.8 req/s (6–14 requests per config, too few for stable percentiles) showed no consistent winner; p99 ranged from
1.4 to 8.8 s. This is the CPU-bound case the simulated model leaves out. The useful comparison is the same sweep on a GPU,
where kernel launches and host↔device copies are a real fixed cost. CoreML is the fast local backend, but it needs
a static batch, which rules out dynamic batching unless you keep one compiled model per batch size.

---

## To do (GPU box)

- 01a: CUDA and TensorRT EPs, fp16 parity, TensorRT engine build time, batch 1 vs 16
- 01b / 03: end-to-end benchmark and the batcher sweep on CUDA (where batching should pay off)
- 02: vLLM TTFT/TPOT percentiles per concurrency level; HF `generate` vs vLLM throughput
- 04: time-to-first-audio breakdown (STT / LLM TTFT / first TTS sentence)
- 05: profiler traces at batch 1 vs 16, with and without `torch.compile`
