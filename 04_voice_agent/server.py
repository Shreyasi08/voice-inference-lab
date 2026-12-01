"""Step 4: a streaming voice agent  STT (ONNX Whisper) -> LLM (vLLM) -> TTS (Kokoro ONNX).

The metric that matters is time-to-first-audio (TTFA): how long after the user
stops speaking until the caller hears something. The trick is pipelining:
- stream LLM tokens and cut them into sentences as they arrive
- synthesize and send each sentence immediately instead of waiting for the full reply

Protocol (WebSocket /ws):
  client -> server : one binary message = 16 kHz mono float32 PCM utterance
  server -> client : JSON {"type": "transcript"|"token"|"timing"|"done", ...}
                     binary  = 24 kHz mono float32 PCM audio chunks

    # terminal 1:  bash 02_vllm/serve.sh
    # terminal 2:  uvicorn 04_voice_agent.server:app --port 9000   (run from repo root)
    # terminal 3:  python 04_voice_agent/client.py sample.wav
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from openai import AsyncOpenAI

STT_MODEL = os.getenv("STT_MODEL", "openai/whisper-small")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
LLM_BASE = os.getenv("LLM_BASE", "http://localhost:8000/v1")
KOKORO_MODEL = os.getenv("KOKORO_MODEL", "artifacts/kokoro-v1.0.onnx")
KOKORO_VOICES = os.getenv("KOKORO_VOICES", "artifacts/voices-v1.0.bin")
SYSTEM = ("You are a helpful voice assistant. Reply in 1-3 short conversational sentences. "
          "No markdown, lists or emojis: your output is spoken aloud.")

app = FastAPI()
llm = AsyncOpenAI(base_url=LLM_BASE, api_key="not-needed")
# Separate pools so a long TTS call never blocks STT for the next caller.
stt_pool = ThreadPoolExecutor(max_workers=1)
tts_pool = ThreadPoolExecutor(max_workers=1)
models: dict = {}


@app.on_event("startup")
def load_models():
    import onnxruntime as ort
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from transformers import AutoProcessor

    provider = ("CUDAExecutionProvider" if "CUDAExecutionProvider" in ort.get_available_providers()
                else "CPUExecutionProvider")
    models["proc"] = AutoProcessor.from_pretrained(STT_MODEL)
    models["stt"] = ORTModelForSpeechSeq2Seq.from_pretrained(STT_MODEL, export=True, provider=provider)
    models["device"] = "cuda" if provider.startswith("CUDA") else "cpu"

    if os.path.exists(KOKORO_MODEL):
        from kokoro_onnx import Kokoro
        models["tts"] = Kokoro(KOKORO_MODEL, KOKORO_VOICES)
    else:
        print(f"[warn] {KOKORO_MODEL} not found: TTS will emit silence (see README)")
        models["tts"] = None

    # Warm up so the first real caller doesn't pay for lazy init / CUDA kernel compilation.
    transcribe(np.zeros(16_000, dtype=np.float32))
    synthesize("Warming up.")


def transcribe(pcm16k: np.ndarray) -> str:
    proc, stt = models["proc"], models["stt"]
    feats = proc(pcm16k, sampling_rate=16_000, return_tensors="pt").input_features.to(models["device"])
    ids = stt.generate(feats, max_new_tokens=128, language="en", task="transcribe")
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def synthesize(text: str) -> np.ndarray:
    if models["tts"] is None:
        return np.zeros(int(0.05 * 24_000 * max(len(text.split()), 1)), dtype=np.float32)
    samples, _sr = models["tts"].create(text, voice="af_sarah", speed=1.0, lang="en-us")
    return samples.astype(np.float32)


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


async def llm_sentences(history: list[dict], marks: dict):
    """Stream tokens from vLLM and yield complete sentences as soon as they form."""
    stream = await llm.chat.completions.create(model=LLM_MODEL, messages=history, stream=True,
                                               max_tokens=200, temperature=0.6)
    buf = ""
    async for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        marks.setdefault("llm_first_token", time.perf_counter())
        buf += delta
        yield ("token", delta)
        parts = SENTENCE_END.split(buf)
        for sent in parts[:-1]:
            if sent.strip():
                yield ("sentence", sent.strip())
        buf = parts[-1]
    if buf.strip():
        yield ("sentence", buf.strip())


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_running_loop()
    history = [{"role": "system", "content": SYSTEM}]
    try:
        while True:
            audio = np.frombuffer(await ws.receive_bytes(), dtype=np.float32)
            t0 = time.perf_counter()  # "user finished speaking" (a real system would use VAD here)
            marks: dict = {}

            text = await loop.run_in_executor(stt_pool, transcribe, audio)
            marks["stt_done"] = time.perf_counter()
            await ws.send_json({"type": "transcript", "text": text})
            history.append({"role": "user", "content": text})

            # TTS runs concurrently with LLM decoding: a queue decouples the two stages.
            q: asyncio.Queue[str | None] = asyncio.Queue()
            reply_parts: list[str] = []

            async def tts_worker():
                while (sent := await q.get()) is not None:
                    pcm = await loop.run_in_executor(tts_pool, synthesize, sent)
                    marks.setdefault("first_audio", time.perf_counter())
                    await ws.send_bytes(pcm.tobytes())

            tts_task = asyncio.create_task(tts_worker())
            async for kind, payload in llm_sentences(history, marks):
                if kind == "token":
                    reply_parts.append(payload)
                    await ws.send_json({"type": "token", "text": payload})
                else:
                    await q.put(payload)
            await q.put(None)
            await tts_task
            history.append({"role": "assistant", "content": "".join(reply_parts)})

            ms = lambda k: round((marks[k] - t0) * 1000, 1) if k in marks else None  # noqa: E731
            await ws.send_json({"type": "timing",
                                "stt_ms": ms("stt_done"),
                                "llm_ttft_ms": ms("llm_first_token"),
                                "time_to_first_audio_ms": ms("first_audio"),
                                "total_ms": round((time.perf_counter() - t0) * 1000, 1)})
            await ws.send_json({"type": "done"})
    except WebSocketDisconnect:
        pass
