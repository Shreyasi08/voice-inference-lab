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

GPU results (Tesla T4: CUDA / TensorRT EPs, vLLM, profiling) are in the GPU results section after the Mac results.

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

## GPU results: Google Colab, Tesla T4 (2026-12-01)

**Resume summary:** Tuned Whisper encoder inference on a T4 with ONNX Runtime + TensorRT (fp16, optimization
profiles, engine caching): 4.8× faster than default TensorRT, 6% faster than PyTorch, cold start reduced from
152 s to 1.7 s.

**Hardware / software**
- GPU: NVIDIA Tesla T4, 15 GB, compute capability 7.5 (Turing). Driver 580.82.07, CUDA 13.0
- Python 3.13, onnxruntime-gpu 1.32.0 (built for CUDA 13.0), TensorRT 10 (`tensorrt-cu13==10.*`)
- vLLM 0.34.0
- Colab can assign a different T4 per session, so only compare numbers from the same run.

**T4 limitations that affect every number below**
- No FlashAttention 2 (needs compute capability ≥ 8.0). vLLM falls back to a slower attention backend
  and logs `Cannot use FA version 2`. FlashInfer sampling is also unavailable, so vLLM falls back there too.
- No bf16, so vLLM runs with `--dtype half`.
- An L4 (cc 8.9) or A10G (cc 8.6) would use the faster paths, so treat these as lower-bound numbers.

---

### Step 01: Whisper encoder, PyTorch vs ONNX Runtime vs TensorRT

whisper-small encoder, fp16, batch 8 (8 × 30 s of audio), 30 timed runs after warmup.

**PyTorch vs ORT CUDA, reproduced across 3 sessions**

| Run | torch-cuda p50 | ORT CUDA p50 | ORT vs torch |
|---|---:|---:|---:|
| 1 | 243 ms | 470 ms | 1.9× slower |
| 2 | 202 ms | 339 ms | 1.7× slower |
| 3 | 203 ms | 484 ms | 2.4× slower |

ORT CUDA is consistently slower than PyTorch on this model.
*Hypothesis (not yet verified):* the exported graph has unfused attention (separate MatMul, Softmax and
MatMul ops), while PyTorch uses one fused memory-efficient attention kernel, which takes 32% of its GPU
time (see step 05). Next: ORT profiling plus `onnxruntime.transformers.optimizer` attention fusion.

**TensorRT execution provider: settings matter**

| Configuration | p50 | p99 | Startup |
|---|---:|---:|---:|
| TensorRT, default provider options | 996 ms (earlier session; 999 ms in the session of the 208 ms rerun) | 1,114 ms | engine built lazily during warmup |
| **TensorRT, `trt_fp16_enable` + min/opt/max shape profiles (1/8/16)** | **242 ms** | **244 ms** | **152 s engine build at session creation** |
| ORT CUDA (same script) | 460 ms | 467 ms | 0.4 s |
| PyTorch CUDA (main script, same session) | 203 ms | 208 ms | n/a |

- **Enabling fp16 and shape profiles made TensorRT 4.1× faster** (996 → 242 ms), and 1.9× faster than ORT CUDA.
  With default options, ORT's TensorRT provider leaves fp16 off, and the engine build is hidden inside
  the first request.
- **TensorRT vs PyTorch:** this run measured the two differently. See "Rerun with the fixed script" below,
  where every backend is measured the same way.
- **Cold start: a 152 s engine build.** In production, build engines at deploy time and load them from the
  engine cache (`trt_engine_cache_enable`); never build on a live request. Loading the cached engine takes
  1.7 s (see the rerun below).
- **Numerical check:** max abs error vs PyTorch was 0.3–1.0 in fp16. Relative error / cosine similarity
  still to be added.

**Rerun with the fixed script**

`export_whisper_encoder.py --fp16 --batch 8` on the same T4. All backends use IO binding, so data stays on the GPU.

| Backend | p50 | p99 | Load | Cosine vs torch | Max rel err |
|---|---:|---:|---:|---:|---:|
| **ORT TensorRT (fp16, shape profiles 1/8/16, engine cache)** | **208 ms** | **214 ms** | 1.7 s (cached engine) | 0.999968 | 0.1 |
| PyTorch CUDA | 221 ms | 226 ms | n/a | reference | n/a |
| ORT CUDA | 392 ms | 401 ms | 0.1 s | 0.999996 | 0.011 |

- **With the same measurement method for all backends, TensorRT is 6% faster than PyTorch and 1.9× faster
  than ORT CUDA.** Tuning (fp16 + shape profiles) took TensorRT from 999 ms to 208 ms (4.8×).
- **The earlier "TensorRT about 20% slower than PyTorch" came from `trt_bench.py`,** which used `sess.run`
  and so included host↔device copies that the PyTorch number didn't. Lesson: compare backends with the same
  measurement method.
- **Cold start: 152 s engine build → 1.7 s loading the cached engine.** The 1.7 s run reused the engine that
  `trt_bench.py` had saved to `artifacts/trt_cache` (same model and shape profiles).
- **Numerical parity: cosine similarity ≥ 0.99997 vs PyTorch for both ORT backends.** TensorRT has a larger
  max relative error (0.1 vs 0.011), as expected from fp16 kernels with different rounding.

**Getting TensorRT to load on Colab (a dependency-matching lesson)**
1. `onnxruntime` (CPU) and `onnxruntime-gpu` were both installed; the CPU one hid the CUDA provider.
   Fix: uninstall both, install only `onnxruntime-gpu`.
2. ORT 1.32 is built for CUDA 13 and links against TensorRT **10** (`libnvinfer.so.10`), but `pip install tensorrt`
   installed TensorRT **11.5**. Fix: `pip install "tensorrt-cu13==10.*"`.
3. The libraries live in `site-packages/tensorrt_libs`, which isn't on the loader path. Fix:
   `export LD_LIBRARY_PATH=.../tensorrt_libs:$LD_LIBRARY_PATH` before launching Python.
4. Bug found in our script: when TensorRT failed to load, ORT silently fell back to CUDA, and our
   table still labelled the row "ort-Tensorrt". Fix: label rows with `sess.get_providers()[0]`.
5. After `pip install vllm -r requirements.txt`, CPU `onnxruntime` was installed again, and ORT showed no CUDA
   provider (the script then silently skipped all ORT rows). Cause: `kokoro-onnx` (step 04's TTS, then
   still in `requirements.txt`) requires `onnxruntime>=1.20.1`. Fix: `kokoro-onnx` moved to
   `requirements-tts.txt`, so `requirements.txt` no longer pulls in the CPU package. After installing
   `requirements-tts.txt`, uninstall both onnxruntime packages and reinstall `onnxruntime-gpu`.

---

### Step 02: vLLM serving, Qwen2.5-1.5B-Instruct

`serve.sh --dtype half` (prefix caching and chunked prefill on, `max-num-seqs 64`). Streaming chat
requests, shared system prompt, max 96 output tokens, 128 requests per concurrency level.

| Concurrency | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Output tok/s | Throughput vs c=1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55 ms | 72 ms | 23.0 ms | 31.0 ms | 41 | 1× |
| 4 | 54 ms | 74 ms | 17.5 ms | 19.0 ms | 205 | 5× |
| 16 | 75 ms | 190 ms | 22.2 ms | 25.4 ms | 594 | 14× |
| 32 | 150 ms | 409 ms | 31.8 ms | 38.2 ms | 745 | 18× |

- **Continuous batching scales well up to about 16 concurrent requests.** From 16 → 32, throughput rises
  only 25%, while TTFT p99 doubles (190 → 409 ms) and per-stream decode slows 40%. **The knee is between 16 and 32.**
- **For voice, TTFT is the limit, not decode speed.** Speech uses about 3–4 tokens/s, and even at c=32 each
  stream decodes about 30 tokens/s. TTFT, though, is part of the caller's wait before hearing anything.
  **Capacity estimate: one T4 serves about 16 concurrent voice conversations with LLM TTFT p99 < 200 ms.**
- E2E latency mostly reflects how long each answer was (up to 96 tokens), not queueing; TTFT and TPOT
  are the metrics that matter here.
- **Open question:** TPOT at c=1 (23 ms) is worse than at c=4 (17.5 ms). A rerun reproduced it
  (23.3 vs 18.1 ms), so it's not warmup. Hypotheses: the T4 lowers its clocks when lightly used, or
  fixed per-step CPU overhead is spread across more sequences at c=4. To check: watch
  `nvidia-smi --query-gpu=clocks.sm,utilization.gpu --format=csv -l 1` during a c=1 run.
- Startup: about 2.5 min until `/health` responded, so the load test must poll `/health` instead of
  sleeping a fixed time.

---

### Step 04: voice agent on a T4

Whisper-small fp16 STT in PyTorch → vLLM Qwen2.5-1.5B → Kokoro TTS, sentence-level streaming, 10 turns,
same 4 s question.

- **Time to first audio: p50 1.32 s** (warm turns: 0.65–1.49 s; the cold first turn took 2.9 s).
- **STT ~210 ms, LLM first token ~50 ms after STT.** The rest is the wait for the LLM to finish the first
  sentence plus TTS synthesis.
- **So the first sentence's length drives latency:** replies starting with a short sentence ("Of course!")
  reached audio in 654 ms, long first sentences in about 1.4 s.
- **Next:** chunk at the first clause, run TTS on the GPU, and warm up the LLM at startup. All three are now
  in `04_voice_agent/server.py`, which also reports TTFA split into `stt_ms`, `llm_first_sentence_ms` and
  `tts_first_ms`; measured in the rerun below.

**Note:** STT uses PyTorch, not ONNX, because optimum-onnx 0.1.0 needs transformers 4.57 while vLLM 0.34 needs
≥5.16, so they can't share an environment.

**Rerun with the new server** (first-clause chunking, LLM warmup at startup, Kokoro on `CUDAExecutionProvider`
confirmed in `agent.log`), 10 turns

| Metric | p50 | p95 | p99 |
|---|---:|---:|---:|
| `stt_ms` | 196 | 236 | 238 |
| `llm_first_sentence_ms` | 91 | 368 | 457 |
| `tts_first_ms` | 408 | 585 | 604 |
| **`time_to_first_audio_ms`** | **679** | **1,125** | **1,243** |
| `total_ms` | 1,495 | 1,962 | 2,085 |

- **Before → after: time to first audio p50 1,325 → 679 ms (1.95×), p99 2,792 → 1,243 ms.**
- **Turn 0's LLM first token came 42 ms after STT:** the warmup removed the cold start.
- **TTS is about 60% of time to first audio**, which is why the GPU contention below matters.
- **Caveat:** reply wording differed between runs (temperature 0.6).

**GPU contention between TTS and the LLM** (Kokoro TTS, T4, CUDA)

Measured with `04_voice_agent/tts_bench.py`; for the concurrent row, `02_vllm/load_test.py --concurrency 2` was
generating in the background (commands in the script's docstring).

| Kokoro TTS | p50 |
|---|---:|
| On its own | 141 ms |
| With vLLM generating concurrently on the same GPU | 287 ms (2.0× slower; "Absolutely!" 145 → 307 ms) |
| CPU baseline | about 1.7 s (12× slower than GPU) |

- **This explains most of the agent's ~400 ms first-chunk TTS time:** TTS competes with vLLM, which is still
  decoding the rest of the reply.
- **cuDNN EXHAUSTIVE search costs more under contention for new chunk lengths** (409 vs 295 ms), so use HEURISTIC.
- **Next:** TTS and the LLM on separate GPUs, NVIDIA MPS, or prioritizing TTS during the first chunk.

---

### Step 05: GPU profile of the Whisper encoder (PyTorch, fp16, batch 8)

About 216 ms GPU time per forward pass (PyTorch Profiler, 3 profiled steps).

| Where GPU time goes | Share | Kernel(s) |
|---|---:|---|
| Matrix multiplies (linear layers) | 35% | `turing_fp16_s1688gemm_*` (tensor cores) |
| Attention | 32% | `fmha_cutlassF_f16_aligned_64x64_rf_sm75` (memory-efficient attention; no FlashAttention 2 on sm75) |
| Memory copies (`aten::contiguous` → `copy_`) | 11% | `elementwise_kernel`: tensor rearranging, no math |
| Everything else (LayerNorm, GELU, adds) | ~22% | many small kernels |

- **The GPU is the bottleneck, not the CPU:** about 20 ms of CPU launch time vs 216 ms of GPU time per forward pass at batch 8.
- **The 11% spent on copies is the easiest target,** since no math happens there. Next: `--compile` (torch.compile)
  to fuse it, and `--batch 1` to see whether the CPU becomes the bottleneck at small batch sizes.
- Trace: `artifacts/trace.json` (open in ui.perfetto.dev).

---

### Not yet measured
- Step 04: agent rerun with cuDNN HEURISTIC for Kokoro (now in `04_voice_agent/server.py`); separate GPUs or MPS for TTS vs vLLM.
- Step 01: end-to-end Whisper (01b) on CUDA; encoder at batch 1 vs 16; ORT with attention fusion.
- Step 02: HF `generate` vs vLLM offline throughput; prefix caching off vs on.
- Step 03: batcher sweep with the encoder on CUDA (where batching should pay off).
- Step 05: torch.compile profile; batch 1 vs 8.
