# CLAUDE.md: context for Claude Code

## Why this repo exists
A learning and portfolio project to get hands-on with **GPU inference for voice AI** (ONNX Runtime,
TensorRT, vLLM, dynamic batching, streaming STT → LLM → TTS, profiling). It is preparation for a
**Baseten Voice AI** engineering role. That role owns a production inference stack for open-source
STT/TTS/voice-agent models and cares about:
- end-to-end and **tail latency (p95/p99)**, throughput, GPU efficiency
- orchestrating STT, TTS and LLM components with **streaming I/O** to meet SLOs
- runtime optimizations: **dynamic batching, async scheduling**, decode throughput
- serving runtimes: **vLLM, TensorRT, ONNX**; profiling across host/device (PyTorch Profiler, nsys)
- developer-facing tooling (clean CLIs/APIs), containers/K8s

The goal is learning **and** a public GitHub repo with real measured results to link in the application.
Optimize for clarity and good measurements over feature count.

## Layout
| Path | What it is | Status |
|---|---|---|
| `common/stats.py` | `summarize()` → mean/p50/p95/p99/max in ms; `print_table()` | used by all scripts |
| `01_onnx/export_whisper_encoder.py` | hand `torch.onnx.export` of Whisper encoder; torch vs ORT EPs (TRT/CUDA/CoreML/CPU), IO binding, parity check | **verified on Mac** (CPU + CoreML); **measured on T4** (CUDA + TensorRT, fp16, batch 8) |
| `01_onnx/bench_whisper_e2e.py` | full Whisper generate: torch vs Optimum ORT; reports RTF | **verified on Mac CPU**; not yet run on T4 |
| `02_vllm/serve.sh` | `vllm serve` Qwen2.5-1.5B-Instruct with prefix caching + chunked prefill | **measured on T4** (`--dtype half`) |
| `02_vllm/load_test.py` | async streaming load test: TTFT/TPOT/E2E percentiles per concurrency | **measured on T4** (c = 1/4/16/32) |
| `02_vllm/hf_vs_vllm_offline.py` | throughput: HF generate vs vLLM offline engine | not yet run on T4 |
| `03_batching/dynamic_batcher.py` | asyncio dynamic batcher + Poisson load sweep; simulated or ONNX model | **verified on CPU** (simulated + ONNX) |
| `Makefile` / `Dockerfile` | one target per step (`make help`); CUDA image on `vllm/vllm-openai` | Makefile verified; Dockerfile not yet built |
| `RESULTS.md` | measured numbers with hardware/settings/date | Mac CPU/CoreML + T4 (steps 01, 02, 05) numbers recorded |
| `04_voice_agent/server.py` / `client.py` | FastAPI WebSocket agent: Whisper STT (`--stt-backend` torch default, onnx optional) → vLLM stream → chunked Kokoro TTS; reports time-to-first-audio split by stage | measured on T4 (PyTorch STT); chunking, Kokoro-on-GPU and LLM warmup changes need a T4 rerun |
| `05_profiling/profile_encoder.py` | torch.profiler kernel table + Perfetto trace, optional torch.compile | **measured on T4** (fp16, batch 8; `--compile` not yet) |

The code was written without a GPU. Expect small fixes on first run (library API drift in
optimum / vllm / kokoro-onnx). When you fix something, fix the root cause and keep the script's
measurement logic intact.

## Hardware reality
- **Local machine: MacBook Pro, Apple silicon (arm64, macOS).** No CUDA. vLLM does not run here.
  - Runs locally: step 03 (fully); step 01 with `CPUExecutionProvider` (and `CoreMLExecutionProvider`
    is worth adding as a provider option); step 04 only if the LLM is pointed at a remote vLLM or a
    local OpenAI-compatible server (for example Ollama at `http://localhost:11434/v1` via `LLM_BASE`/`LLM_MODEL` env vars).
  - Install with `requirements-mac.txt`, not `requirements.txt`. Add `requirements-tts.txt` for step 04's Kokoro TTS.
- **GPU work (steps 01 CUDA/TRT, 02, 04, 05):** a rented NVIDIA GPU (L4/A10G/4090, 16–24 GB) on
  Linux, using `requirements.txt` (+ `requirements-tts.txt` for step 04). Don't try to make vLLM run on macOS.
  - `requirements.txt` must never pull in the CPU `onnxruntime` package: it hides the CUDA/TensorRT providers.
    `kokoro-onnx` depends on it, which is why TTS lives in `requirements-tts.txt`; after installing that
    file on a GPU box, follow the README's "Colab / GPU setup notes" (the Dockerfile does this automatically).

## Conventions
- Python 3.10+, type hints, `argparse` CLIs with sensible defaults; every script runnable from repo root.
- Every benchmark: warm up first, `torch.cuda.synchronize()` before stopping GPU timers, report
  results with `common.stats.summarize` (p50/p95/p99, not just the mean).
- Large outputs (ONNX files, traces, model weights, audio) go in `artifacts/`, which is gitignored.
- Keep each script self-contained and readable; the comments explain *why* (this is a learning repo).
- Record real measured numbers in `RESULTS.md` (create it) with hardware, model, settings and date.

## Suggested next tasks (in order)
1–4. Done (2026-11-30): Mac venv, steps 01/03 on CPU, CoreML EP, Makefile + Dockerfile, `RESULTS.md`.
   Mac gotchas: `onnxscript` is required (dynamo exporter); CoreML needs a static batch dim (the script makes one).
5. On a GPU box: run steps 01, 02, 04, 05 and record the results.
6. Stretch goals (README): streaming STT with VAD, putting the DynamicBatcher in front of STT for
   concurrent callers, barge-in, `/metrics` endpoint with Prometheus latency histograms.

## GitHub
Target repo: **`voice-inference-lab`**, **public**, on the user's GitHub account.
Ask the user before creating the repo or pushing. Use `gh repo create voice-inference-lab --public --source=. --push`
once they confirm. Never commit `artifacts/`, model weights, `.wav` files, `.env` or tokens.
