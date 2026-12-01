"""Send a WAV to the voice agent, print the streamed reply and timings, save the audio.

    python 04_voice_agent/client.py sample.wav --turns 5     # repeat to get p50/p95
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

import numpy as np
import soundfile as sf
import websockets

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.stats import print_table, summarize  # noqa: E402


def load_16k(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16_000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16_000)
    return wav.astype(np.float32)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--url", default="ws://localhost:9000/ws")
    ap.add_argument("--turns", type=int, default=1)
    ap.add_argument("--out", default="reply.wav")
    args = ap.parse_args()

    audio = load_16k(args.wav)
    timings = []
    async with websockets.connect(args.url, max_size=None) as ws:
        for turn in range(args.turns):
            await ws.send(audio.tobytes())
            chunks = []
            while True:
                msg = await ws.recv()
                if isinstance(msg, bytes):
                    chunks.append(np.frombuffer(msg, dtype=np.float32))
                    continue
                m = json.loads(msg)
                if m["type"] == "transcript":
                    print(f"\n[turn {turn}] you: {m['text']}\nagent: ", end="")
                elif m["type"] == "token":
                    print(m["text"], end="", flush=True)
                elif m["type"] == "timing":
                    print("\n", m)
                    timings.append(m)
                elif m["type"] == "done":
                    break
            if chunks:
                sf.write(args.out, np.concatenate(chunks), 24_000)

    if len(timings) > 1:
        rows = [summarize([t[k] / 1000 for t in timings if t[k] is not None], k)
                for k in ("stt_ms", "llm_ttft_ms", "llm_first_sentence_ms", "tts_first_ms",
                          "time_to_first_audio_ms", "total_ms")]
        print_table(rows)
    print(f"saved reply audio -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
