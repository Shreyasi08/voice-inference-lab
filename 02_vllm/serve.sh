#!/usr/bin/env bash
# Step 2a: start an OpenAI-compatible vLLM server.
# Small model so it fits on a single 16-24 GB GPU (T4/L4/A10/4090).
#
# Knobs worth experimenting with (re-run load_test.py after each change):
#   --max-num-seqs            max concurrent sequences per step (continuous batching width)
#   --max-num-batched-tokens  token budget per scheduler step (prefill vs decode trade-off)
#   --enable-chunked-prefill  split long prompts so they don't stall in-flight decodes (helps p99)
#   --enable-prefix-caching   reuse KV cache for shared system prompts (big TTFT win for agents)
#   --quantization fp8        on Ada/Hopper GPUs
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"

vllm serve "$MODEL" \
  --port 8000 \
  --dtype auto \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 64 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  "$@"
