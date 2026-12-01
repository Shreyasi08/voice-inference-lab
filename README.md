# Voice-inference-lab

A hands-on path through GPU inference for voice AI: **ONNX Runtime**, **vLLM**,
**dynamic batching**, a **streaming STT → LLM → TTS agent**, and **GPU profiling**.
Every step measures **p50/p95/p99**, because tail latency is what matters in real-time voice.

## Results (NVIDIA T4)

Measured on a Google Colab Tesla T4; full tables, settings and caveats in [RESULTS.md](RESULTS.md), runs in the
[Colab notebook](notebooks/colab_t4_runs.ipynb).

- **TensorRT tuning: 999 → 208 ms (4.8×)** for the Whisper encoder, 6% faster than PyTorch; cold start
  152 s → 1.7 s with the engine cache.
  ([results](RESULTS.md#step-01-whisper-encoder-pytorch-vs-onnx-runtime-vs-tensorrt) · [notebook](notebooks/colab_t4_runs.ipynb))
- **vLLM capacity knee between 16 and 32 concurrent requests:** about 16 voice calls per T4 at TTFT p99 < 200 ms.
  ([results](RESULTS.md#step-02-vllm-serving-qwen25-15b-instruct) · [notebook](notebooks/colab_t4_runs.ipynb))
- **Voice agent time to first audio: p50 1.32 → 0.68 s** (first-clause chunking, TTS on GPU, LLM warmup).
  ([results](RESULTS.md#step-04-voice-agent-on-a-t4) · [notebook](notebooks/colab_t4_runs.ipynb))
- **TTS slowed 2× by GPU contention with the LLM** (Kokoro p50 141 → 287 ms while vLLM generates).
  ([results](RESULTS.md#step-04-voice-agent-on-a-t4) · [notebook](notebooks/colab_t4_runs.ipynb))

| Step | What it does | Concepts |
|---|---|---|
| 01_onnx | Hand-export Whisper encoder; PyTorch vs ORT CPU/CUDA/TensorRT; full Whisper via Optimum | `torch.onnx.export`, dynamic axes, execution providers, IO binding, fp16 parity, TRT cold start, TensorRT fp16 + optimization profiles + engine cache |
| 02_vllm | vLLM server + streaming load test; HF `generate` vs vLLM | TTFT/TPOT, continuous batching, PagedAttention, prefix caching, chunked prefill |
| 03_batching | A dynamic batcher from scratch (asyncio) under Poisson load | latency vs throughput, queueing collapse, `max_wait` tuning |
| 04_voice_agent | WebSocket voice agent: Whisper (PyTorch fp16 by default, ONNX optional) → vLLM → Kokoro TTS, clause-level chunking | time-to-first-audio, streaming I/O, stage overlap |
| 05_profiling | PyTorch Profiler + Perfetto trace, Nsight Systems | GPU idle gaps, kernel launch overhead, H2D copies, `torch.compile` |

## Hardware

- **NVIDIA GPU (recommended):** any 16–24 GB card (T4, L4, A10G, RTX 3090/4090). A rented cloud GPU
  works fine (RunPod, Lambda, Modal), at roughly $0.40–1/hr for an L4/A10.
- **Mac / CPU only:** steps 01 (CPU/CoreML) and 03 run fully; step 04 runs with a local OpenAI-compatible LLM
  such as Ollama via `LLM_BASE`/`LLM_MODEL`. vLLM needs CUDA (or ROCm).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # Linux + NVIDIA GPU (pins vllm==0.34.0)
# pip install -r requirements-mac.txt  # macOS / Apple silicon instead (no vLLM)
mkdir -p artifacts
```

**One environment is for convenience.** In production the voice agent and vLLM would run as separate
services, each in its own environment or container: the agent only talks to vLLM over HTTP, so the two
never need to share packages. Here they share one environment so everything runs from a single setup.
The exception is Optimum (`01_onnx/bench_whisper_e2e.py`, and the agent's `STT_BACKEND=onnx`): it pins an
older transformers than vLLM 0.34 allows, so it needs its own environment from `requirements-optimum.txt`.

### Colab / GPU setup notes

The Colab notebook behind the T4 numbers in RESULTS.md, including the failed attempts and fixes:
[notebooks/colab_t4_runs.ipynb](notebooks/colab_t4_runs.ipynb).

Two things break the ONNX Runtime GPU providers silently: ORT logs an error and falls back to a slower
provider, so check the provider shown in each result row.

**1. Only one onnxruntime package.** If the CPU `onnxruntime` is installed next to `onnxruntime-gpu`
(Colab preinstalls it, and `kokoro-onnx` from `requirements-tts.txt` depends on it), it hides the CUDA and
TensorRT providers.
Both packages install into the same `onnxruntime/` folder, so uninstalling only the CPU one breaks the
GPU one too. Remove both, then reinstall the GPU build:
```bash
pip list 2>/dev/null | grep -i onnxruntime      # both listed? then:
pip uninstall -y onnxruntime onnxruntime-gpu
pip install onnxruntime-gpu
python -c "import onnxruntime as ort; print(ort.get_available_providers())"   # expect CUDA (and TensorRT)
```
`requirements.txt` itself never installs the CPU package. Do this once on a fresh Colab runtime (it comes
preinstalled), and again after every `pip install -r requirements-tts.txt`, which brings it back.
The Docker image does this step automatically.

**2. TensorRT libraries on the loader path.** `tensorrt-cu13` puts `libnvinfer.so.10` in
`site-packages/tensorrt_libs`, which the dynamic loader does not search. Set `LD_LIBRARY_PATH` before Python
starts, because the loader reads it only at process start:
```bash
export LD_LIBRARY_PATH="$(python -c 'import site; print(site.getsitepackages()[0])')/tensorrt_libs:$LD_LIBRARY_PATH"
```
In a Colab notebook, `%env` or `os.environ` inside the running kernel is too late. Each `!` line runs in its own
shell, so put the `export` and the command on the same line, joined with `&&`. This finds `tensorrt_libs`
automatically, whatever the Python version, and is the form that worked on Colab:
```python
!export LD_LIBRARY_PATH=$(python -c "import tensorrt_libs, os; print(os.path.dirname(tensorrt_libs.__file__))"):$LD_LIBRARY_PATH && python 01_onnx/export_whisper_encoder.py --model openai/whisper-small --fp16 --batch 8
```
`--batch 8` matches the T4 numbers in [RESULTS.md](RESULTS.md); the script's default is batch 1.

Optional TTS for step 4 (Kokoro, about 300 MB of model files). On a GPU box, redo setup note 1 above
after installing it. `make kokoro` runs all three commands.
```bash
pip install -r requirements-tts.txt
wget -P artifacts https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
wget -P artifacts https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```
Without these files the agent still runs and emits silence, so STT and LLM latency can be measured alone.

## Run it

Every command below also has a `make` target (`make help`). Measured numbers are in [RESULTS.md](RESULTS.md).

```bash
# 1. ONNX
python 01_onnx/export_whisper_encoder.py --model openai/whisper-small
python 01_onnx/export_whisper_encoder.py --model openai/whisper-small --fp16 --batch 8
python 01_onnx/export_whisper_encoder.py --coreml CPUAndGPU          # macOS: CoreML EP
python 01_onnx/bench_whisper_e2e.py --audio sample.wav          # Mac: main env
.venv-optimum/bin/python 01_onnx/bench_whisper_e2e.py --audio sample.wav   # GPU: Optimum can't share vLLM's env (make venv-optimum)

# 2. vLLM
bash 02_vllm/serve.sh                                  # terminal A
python 02_vllm/load_test.py --concurrency 1 4 16 64    # terminal B
python 02_vllm/hf_vs_vllm_offline.py                   # stop the server first

# 3. Dynamic batching (runs on CPU too)
python 03_batching/dynamic_batcher.py --rps 150
python 03_batching/dynamic_batcher.py --rps 50 --onnx artifacts/whisper-small-encoder.onnx   # GPU; on Mac CPU use --rps 0.8 (~1 s/item)

# 4. Voice agent (keep serve.sh running)
uvicorn 04_voice_agent.server:app --port 9000
python 04_voice_agent/client.py sample.wav --turns 10

# 5. Profiling
python 05_profiling/profile_encoder.py --batch 8
python 05_profiling/profile_encoder.py --batch 8 --compile
```

`sample.wav` is any short recorded question (any sample rate; it is resampled).

## Further experiments

1. **ONNX vs PyTorch at batch 8:** ORT CUDA vs TensorRT vs torch, TensorRT engine build time, and hiding the
   cold start with the engine cache
   → see [RESULTS.md](RESULTS.md#step-01-whisper-encoder-pytorch-vs-onnx-runtime-vs-tensorrt).
   Open: the same comparison at batch 1 vs 16.
2. **fp16 parity:** max absolute/relative error and cosine similarity vs PyTorch
   → see [RESULTS.md](RESULTS.md#step-01-whisper-encoder-pytorch-vs-onnx-runtime-vs-tensorrt).
   Open: whether fp16 changes the transcript.
3. **vLLM knobs (open):** sweep `--max-num-seqs` (8/32/128) and toggle `--enable-chunked-prefill`, plotting
   TTFT p99 against concurrency, to see how the knee (16–32 at the defaults) moves and why.
4. **Prefix caching (open):** turn it off and compare TTFT. The system prompt is shared, so it should matter.
5. **Batcher collapse point:** the offered load where `batch<=1` collapses, derived on paper first as
   capacity = 1 / (fixed + per_item) → see [RESULTS.md](RESULTS.md#03-dynamic-batcher-under-poisson-load).
6. **Voice agent latency breakdown:** time to first audio split into STT, LLM time to the first chunk and
   first-chunk TTS, with clause-level chunking → see [RESULTS.md](RESULTS.md#step-04-voice-agent-on-a-t4).
   Open: `whisper-base` vs `whisper-small`.
7. **Profiling (open):** compare traces at batch 1 vs 16. At batch 1, GPU idle gaps (CPU-bound launch
   overhead) are expected; does `--compile` (torch.compile) close them?

## Stretch goals

- **Streaming STT:** feed audio in 0.5 s chunks with VAD (silero-vad) and emit partial transcripts,
  instead of one utterance per message.
- **Batch STT across callers:** put `DynamicBatcher` from step 3 in front of the encoder in step 4,
  then load-test with 20 simulated concurrent callers.
- **Barge-in:** cancel LLM and TTS when the user starts talking again.
- **Serve TTS on vLLM:** recent TTS models such as Qwen3-TTS and Orpheus are LLM-based, so their
  token generation can run on vLLM.
- **Deploy:** run the Dockerfile on Kubernetes and add a `/metrics` endpoint with Prometheus latency histograms.
- **Separate GPUs or NVIDIA MPS for TTS vs vLLM** (see the
  [GPU contention results](RESULTS.md#step-04-voice-agent-on-a-t4)).
