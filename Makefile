# One target per step. Run from the repo root.
#   make help                         list targets
#   make venv-mac  /  make venv-gpu   create .venv with the right requirements
#   make onnx MODEL=openai/whisper-base BATCH=4
#
# Mac (CPU/CoreML): venv-mac, onnx, onnx-coreml, onnx-e2e, batching, batching-onnx, agent (with LLM_BASE)
# GPU box (CUDA):   venv-gpu or docker-build, then everything incl. vllm-*, profile*

PY      ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
# Optimum can't share vLLM's environment on GPU boxes (see requirements-optimum.txt), so bench_whisper_e2e.py
# runs from .venv-optimum there; on macOS requirements-mac.txt includes Optimum, so the main env works.
PY_OPTIMUM ?= $(if $(filter Darwin,$(shell uname -s)),$(PY),.venv-optimum/bin/python)
MODEL   ?= openai/whisper-small
BATCH   ?= 1
ITERS   ?= 30
RPS     ?= 150
AUDIO   ?=
WAV     ?= sample.wav
TURNS   ?= 10
LLM     ?= Qwen/Qwen2.5-1.5B-Instruct
CONC    ?= 1 4 16 64
COREML  ?= ALL CPUAndGPU CPUAndNeuralEngine
IMAGE   ?= voice-inference-lab

ENC_ONNX = artifacts/$(notdir $(MODEL))-encoder.onnx

.DEFAULT_GOAL := help
.PHONY: help venv-mac venv-gpu venv-optimum kokoro onnx onnx-fp16 onnx-coreml onnx-e2e batching batching-onnx \
        vllm-serve vllm-load vllm-offline agent agent-client profile profile-compile \
        docker-build docker-run clean

help:  ## list targets
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

# --- setup -------------------------------------------------------------------
venv-mac:  ## create .venv with requirements-mac.txt (Apple silicon, no CUDA)
	python3 -m venv .venv && .venv/bin/pip install -r requirements-mac.txt

venv-gpu:  ## create .venv with requirements.txt (Linux + NVIDIA)
	python3 -m venv .venv && .venv/bin/pip install vllm && .venv/bin/pip install -r requirements.txt

venv-optimum:  ## GPU boxes: create .venv-optimum with requirements-optimum.txt (for onnx-e2e / STT_BACKEND=onnx)
	python3 -m venv .venv-optimum && .venv-optimum/bin/pip install -r requirements-optimum.txt

kokoro:  ## step 04 TTS: install requirements-tts.txt + download Kokoro model files (~300 MB)
	$(PY) -m pip install -r requirements-tts.txt
	@$(PY) -m pip show onnxruntime-gpu >/dev/null 2>&1 && \
	  echo "NOTE: kokoro-onnx installed CPU onnxruntime next to onnxruntime-gpu; redo README 'Colab / GPU setup notes' step 1." || true
	mkdir -p artifacts
	curl -L -o artifacts/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
	curl -L -o artifacts/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

# --- 01 ONNX -----------------------------------------------------------------
onnx:  ## 01: export Whisper encoder, torch vs ORT on every available EP
	$(PY) 01_onnx/export_whisper_encoder.py --model $(MODEL) --batch $(BATCH) --iters $(ITERS)

onnx-fp16:  ## 01: same, fp16 (CUDA only)
	$(PY) 01_onnx/export_whisper_encoder.py --model $(MODEL) --batch $(BATCH) --iters $(ITERS) --fp16

onnx-coreml:  ## 01: add CoreML EP runs (macOS; first run compiles for minutes, then cached)
	$(PY) 01_onnx/export_whisper_encoder.py --model $(MODEL) --batch $(BATCH) --iters $(ITERS) --coreml $(COREML)

onnx-e2e:  ## 01: full Whisper transcription, torch vs Optimum ORT (AUDIO=file.wav optional; GPU: uses .venv-optimum)
	@test -x $(PY_OPTIMUM) || command -v $(PY_OPTIMUM) >/dev/null || \
	  { echo "$(PY_OPTIMUM) not found: run 'make venv-optimum' first (Optimum can't share vLLM's env)"; exit 1; }
	$(PY_OPTIMUM) 01_onnx/bench_whisper_e2e.py --model $(MODEL) $(if $(AUDIO),--audio $(AUDIO))

# --- 02 vLLM (CUDA) ----------------------------------------------------------
vllm-serve:  ## 02: start the vLLM OpenAI server on :8000 (blocks)
	MODEL=$(LLM) bash 02_vllm/serve.sh

vllm-load:  ## 02: streaming load test against :8000 (CONC="1 4 16 64")
	$(PY) 02_vllm/load_test.py --model $(LLM) --concurrency $(CONC)

vllm-offline:  ## 02: HF generate vs vLLM offline throughput (stop the server first)
	$(PY) 02_vllm/hf_vs_vllm_offline.py --model $(LLM)

# --- 03 batching -------------------------------------------------------------
batching:  ## 03: dynamic batcher sweep with a simulated model (RPS=150)
	$(PY) 03_batching/dynamic_batcher.py --rps $(RPS)

batching-onnx:  ## 03: dynamic batcher in front of the real ONNX encoder (run `make onnx` first)
	$(PY) 03_batching/dynamic_batcher.py --rps $(RPS) --onnx $(ENC_ONNX)

# --- 04 voice agent ----------------------------------------------------------
agent:  ## 04: start the WebSocket agent on :9000 (needs an LLM at LLM_BASE, default :8000)
	$(PY) -m uvicorn 04_voice_agent.server:app --port 9000

agent-client:  ## 04: send WAV to the agent TURNS times and print TTFA percentiles
	$(PY) 04_voice_agent/client.py $(WAV) --turns $(TURNS) --out artifacts/reply.wav

# --- 05 profiling (CUDA) -----------------------------------------------------
profile:  ## 05: torch.profiler kernel table + artifacts/trace.json
	$(PY) 05_profiling/profile_encoder.py --model $(MODEL) --batch $(BATCH)

profile-compile:  ## 05: same with torch.compile
	$(PY) 05_profiling/profile_encoder.py --model $(MODEL) --batch $(BATCH) --compile

# --- container (GPU box) -----------------------------------------------------
docker-build:  ## build the CUDA image
	docker build -t $(IMAGE) .

docker-run:  ## interactive shell in the image with GPUs, artifacts/ and HF cache mounted
	docker run --rm -it --gpus all --ipc=host \
	  -v $(CURDIR)/artifacts:/app/artifacts \
	  -v $(HOME)/.cache/huggingface:/root/.cache/huggingface \
	  -p 8000:8000 -p 9000:9000 $(IMAGE) bash

clean:  ## remove exported models, traces and caches in artifacts/
	rm -rf artifacts/*.onnx artifacts/*.onnx.data artifacts/coreml_cache artifacts/trace.json
