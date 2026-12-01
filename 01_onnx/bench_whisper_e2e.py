"""Step 1b: full Whisper transcription (encoder + autoregressive decoder),
PyTorch vs ONNX Runtime via Hugging Face Optimum.

Decoding is where latency hides: it runs once per output token, so the
KV cache and per-step overhead matter more than raw FLOPs.

    python 01_onnx/bench_whisper_e2e.py --audio sample.wav
    python 01_onnx/bench_whisper_e2e.py               # uses 8s of synthetic audio
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
from transformers import AutoProcessor, WhisperForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.stats import print_table, summarize  # noqa: E402

SR = 16_000


def load_audio(path: str | None) -> np.ndarray:
    if path is None:
        t = np.linspace(0, 8, 8 * SR, endpoint=False)
        return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    import soundfile as sf
    import librosa
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return librosa.resample(wav, orig_sr=sr, target_sr=SR) if sr != SR else wav


def run(name, model, processor, audio, device, iters, warmup, dtype=torch.float32):
    feats = processor(audio, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype)
    gen = lambda: model.generate(feats, max_new_tokens=128)  # noqa: E731
    for _ in range(warmup):
        gen()
    lat, text = [], ""
    for _ in range(iters):
        t0 = time.perf_counter()
        ids = gen()
        if device == "cuda":
            torch.cuda.synchronize()
        lat.append(time.perf_counter() - t0)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0]
    r = summarize(lat, name)
    r["rtf"] = r["mean_ms"] / 1000 / (len(audio) / SR)  # real-time factor: <1 means faster than real time
    return r, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--audio", default=None)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio = load_audio(args.audio)
    processor = AutoProcessor.from_pretrained(args.model)
    rows = []

    pt_dtype = torch.float16 if device == "cuda" else torch.float32
    pt = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=pt_dtype).to(device).eval()
    with torch.inference_mode():
        r, text = run(f"torch-{device}", pt, processor, audio, device, args.iters, args.warmup, pt_dtype)
    rows.append(r)
    print("torch transcript:", text[:120])
    del pt

    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    ort_model = ORTModelForSpeechSeq2Seq.from_pretrained(args.model, export=True, provider=provider)
    r, text = run(f"ort-{provider.replace('ExecutionProvider', '')}", ort_model, processor, audio,
                  device, args.iters, args.warmup)
    rows.append(r)
    print("ort transcript:  ", text[:120])

    print(f"\nWhisper end-to-end | {args.model} | audio={len(audio)/SR:.1f}s")
    print_table(rows)


if __name__ == "__main__":
    main()
