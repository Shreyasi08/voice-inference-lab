"""Step 5: find where the GPU time goes, using the PyTorch Profiler across the host/device boundary.

Produces:
  - a table of the top CUDA kernels by GPU time
  - artifacts/trace.json: open in https://ui.perfetto.dev (or chrome://tracing)

What to look for in the trace:
  - gaps on the GPU stream  -> CPU-bound: Python/launch overhead (try CUDA graphs, torch.compile, bigger batches)
  - many tiny kernels        -> fusion opportunity (torch.compile, TensorRT)
  - aten::copy_ / Memcpy HtoD on the hot path -> host<->device transfers (pin memory, IO binding)
  - attention dominating     -> try SDPA/flash attention, fp16/bf16

    python 05_profiling/profile_encoder.py --batch 1
    python 05_profiling/profile_encoder.py --batch 16 --compile

For a system-wide view, including ORT/TensorRT and vLLM, use Nsight Systems:
    nsys profile -t cuda,nvtx,osrt -o artifacts/nsys_report python 01_onnx/export_whisper_encoder.py
"""
from __future__ import annotations

import argparse
import os

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule
from transformers import WhisperModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "profiling GPU kernels needs CUDA"

    enc = WhisperModel.from_pretrained(args.model, torch_dtype=torch.float16).encoder.cuda().eval()
    if args.compile:
        enc = torch.compile(enc, mode="max-autotune")
    x = torch.randn(args.batch, enc.config.num_mel_bins, 3000, device="cuda", dtype=torch.float16)

    os.makedirs("artifacts", exist_ok=True)
    with torch.inference_mode():
        for _ in range(5):  # warm up (and trigger compilation) outside the profiler
            enc(x)
        torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     schedule=schedule(wait=1, warmup=1, active=3),
                     record_shapes=True, with_stack=False) as prof:
            for _ in range(5):
                with record_function("encoder_forward"):
                    enc(x)
                torch.cuda.synchronize()
                prof.step()

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    prof.export_chrome_trace("artifacts/trace.json")
    print("trace -> artifacts/trace.json  (open in ui.perfetto.dev)")


if __name__ == "__main__":
    main()
