"""Step 4: a streaming voice agent  STT (Whisper) -> LLM (vLLM) -> TTS (Kokoro ONNX).

STT backend (--stt-backend or env STT_BACKEND):
  torch (default)  transformers WhisperForConditionalGeneration, fp16 on CUDA, fp32 on CPU.
                   This is what was measured on the T4, and it runs next to vLLM in one environment.
  onnx             Optimum ORTModelForSpeechSeq2Seq. optimum-onnx pins an older transformers than
                   vLLM needs, so this needs the separate environment from requirements-optimum.txt.

The metric that matters is time-to-first-audio (TTFA): how long after the user
stops speaking until the caller hears something. The trick is pipelining:
- stream LLM tokens and cut them into chunks as they arrive
- synthesize and send each chunk immediately instead of waiting for the full reply
- make the *first* chunk short: cut it at the first comma/clause break once it has
  >= 4 words, so TTS starts before the first sentence is finished. Later chunks are
  whole sentences, which sound more natural, and the caller is already listening.

The timing message splits TTFA into stages that add up to it:
  stt_ms + llm_first_sentence_ms + tts_first_ms = time_to_first_audio_ms

Protocol (WebSocket /ws):
  client -> server : one binary message = 16 kHz mono float32 PCM utterance
  server -> client : JSON {"type": "transcript"|"token"|"timing"|"done", ...}
                     binary  = 24 kHz mono float32 PCM audio chunks

    # terminal 1:  bash 02_vllm/serve.sh
    # terminal 2:  uvicorn 04_voice_agent.server:app --port 9000   (run from repo root)
    #         or:  python 04_voice_agent/server.py --port 9000 --stt-backend onnx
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
STT_BACKENDS = ("torch", "onnx")
STT_BACKEND = os.getenv("STT_BACKEND", "torch")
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


def log(msg: str) -> None:
    # flush: when stdout is a file or pipe (nohup, docker logs, `> agent.log`), Python buffers print()
    # and startup lines like "Kokoro TTS running on ..." would only appear much later, or never if killed.
    print(msg, flush=True)


@app.on_event("startup")
def load_models():
    import onnxruntime as ort
    from transformers import AutoProcessor

    if STT_BACKEND not in STT_BACKENDS:
        raise ValueError(f"STT_BACKEND={STT_BACKEND!r}: choose one of {STT_BACKENDS}")
    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()  # for Kokoro (and ONNX STT)
    models["proc"] = AutoProcessor.from_pretrained(STT_MODEL)

    if STT_BACKEND == "torch":
        import torch
        from transformers import WhisperForConditionalGeneration

        device = "cuda" if torch.cuda.is_available() else "cpu"
        # fp16 on the GPU (what the T4 run used); fp32 on CPU, where fp16 is slow or unsupported.
        dtype = torch.float16 if device == "cuda" else torch.float32
        models["stt"] = WhisperForConditionalGeneration.from_pretrained(STT_MODEL, dtype=dtype).to(device).eval()
        models["device"], models["dtype"] = device, dtype
        log(f"[info] STT backend: torch ({STT_MODEL}) on {device}, {str(dtype).removeprefix('torch.')}")
    else:
        # Imported only here: the default torch path must not need optimum installed (see
        # requirements-optimum.txt for why it can't share an environment with vLLM).
        from optimum.onnxruntime import ORTModelForSpeechSeq2Seq

        provider = "CUDAExecutionProvider" if has_cuda else "CPUExecutionProvider"
        models["stt"] = ORTModelForSpeechSeq2Seq.from_pretrained(STT_MODEL, export=True, provider=provider)
        models["device"] = "cuda" if provider.startswith("CUDA") else "cpu"
        models["dtype"] = None  # the ORT model takes float32 features
        got = models["stt"].encoder.session.get_providers()[0]  # what ORT actually loaded
        log(f"[info] STT backend: onnx ({STT_MODEL}) on {got}")
        if got != provider:
            log(f"[warn] ONNX STT asked for {provider} but got {got}: CUDA failed to load "
                f"(see the ORT error above and the README's GPU setup notes)")
            models["device"] = "cpu"

    if os.path.exists(KOKORO_MODEL):
        from kokoro_onnx import Kokoro
        # Build the session ourselves instead of Kokoro(path, ...): with onnxruntime-gpu installed,
        # kokoro-onnx uses *every* available provider, TensorRT included, which means an unasked-for
        # multi-minute engine build at startup. CUDA first, CPU for any op CUDA can't run.
        #
        # cuDNN HEURISTIC, not ORT's default EXHAUSTIVE: exhaustive benchmarks the conv algorithms for
        # every new input shape, and TTS chunk lengths change on almost every call. Sharing the GPU
        # with vLLM, that search made first-seen lengths slower (T4: 409 vs 295 ms p50, RESULTS.md).
        cuda = ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
        want = [cuda, "CPUExecutionProvider"] if has_cuda else ["CPUExecutionProvider"]
        want_name = "CUDAExecutionProvider" if has_cuda else "CPUExecutionProvider"
        sess = ort.InferenceSession(KOKORO_MODEL, providers=want)
        got = sess.get_providers()[0]  # what ORT actually loaded: CUDA can fail and fall back silently
        algo = sess.get_provider_options().get(got, {}).get("cudnn_conv_algo_search")
        log(f"[info] Kokoro TTS running on {got}" + (f" (cudnn_conv_algo_search={algo})" if algo else ""))
        if got != want_name:
            log(f"[warn] Kokoro TTS asked for {want_name} but got {got}: CUDA failed to load "
                f"(see the ORT error above and the README's GPU setup notes)")
        models["tts"] = Kokoro.from_session(sess, KOKORO_VOICES)
    else:
        log(f"[warn] {KOKORO_MODEL} not found: TTS will emit silence (see README)")
        models["tts"] = None

    # Warm up so the first real caller doesn't pay for lazy init / CUDA kernel compilation.
    transcribe(np.zeros(16_000, dtype=np.float32))
    synthesize("Warming up.")


@app.on_event("startup")
async def warm_llm():
    """Send one LLM request at startup so the first caller doesn't pay the LLM cold start.

    The first requests to a fresh vLLM server are slower (lazy init, first use of each CUDA graph).
    Using the real system prompt also puts it in vLLM's prefix cache, so the first caller's
    prompt is a cache hit. Best effort: if the LLM is down, log it and keep serving.
    """
    from openai import OpenAIError

    t = time.perf_counter()
    try:
        await llm.chat.completions.create(
            model=LLM_MODEL, max_tokens=8, timeout=120,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Hello"}])
        log(f"[info] LLM warmup ({LLM_MODEL} at {LLM_BASE}) took {(time.perf_counter() - t) * 1000:.0f} ms")
    except OpenAIError as e:
        log(f"[warn] LLM warmup failed ({type(e).__name__}: {e}). Is the LLM server at {LLM_BASE} up? "
            f"The first caller will pay the cold start.")


def transcribe(pcm16k: np.ndarray) -> str:
    import torch

    proc, stt = models["proc"], models["stt"]
    feats = proc(pcm16k, sampling_rate=16_000, return_tensors="pt").input_features
    # torch backend: features must match the model's dtype (fp16 on CUDA). ONNX takes float32.
    feats = feats.to(models["device"], dtype=models["dtype"] or feats.dtype)
    with torch.inference_mode():
        ids = stt.generate(feats, max_new_tokens=128, language="en", task="transcribe")
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def synthesize(text: str) -> np.ndarray:
    if models["tts"] is None:
        return np.zeros(int(0.05 * 24_000 * max(len(text.split()), 1)), dtype=np.float32)
    samples, _sr = models["tts"].create(text, voice="af_sarah", speed=1.0, lang="en-us")
    return samples.astype(np.float32)


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# Where the first chunk may end: a sentence end, or a clause break (, ; : or a dash). Requiring the
# whitespace after the mark keeps numbers like "3,000" in one piece; the cost is waiting for one
# more token to arrive before cutting.
FIRST_CHUNK_BREAK = re.compile(r"(?<=[.!?,;:–—])\s+")
FIRST_CHUNK_MIN_WORDS = 4  # shorter clauses ("Sure, ...") sound clipped and save little time


def split_first_chunk(buf: str) -> tuple[str, str] | None:
    """Return (first_chunk, rest) at the earliest usable break in buf, or None if there is none yet.

    A sentence end always counts. A clause break counts once the text before it has
    FIRST_CHUNK_MIN_WORDS words.
    """
    for m in FIRST_CHUNK_BREAK.finditer(buf):
        head = buf[:m.start()].strip()
        if head and (head[-1] in ".!?" or len(head.split()) >= FIRST_CHUNK_MIN_WORDS):
            return head, buf[m.end():]
    return None


async def llm_chunks(history: list[dict], marks: dict):
    """Stream tokens from vLLM and yield TTS-ready chunks as soon as they form.

    The first chunk ends at the first clause break with >= 4 words (see split_first_chunk);
    every later chunk is a complete sentence.
    """
    stream = await llm.chat.completions.create(model=LLM_MODEL, messages=history, stream=True,
                                               max_tokens=200, temperature=0.6)
    buf = ""
    first_done = False
    async for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        marks.setdefault("llm_first_token", time.perf_counter())
        buf += delta
        yield ("token", delta)
        if not first_done:
            split = split_first_chunk(buf)
            if split is None:
                continue
            head, buf = split
            first_done = True
            yield ("chunk", head)
        parts = SENTENCE_END.split(buf)
        for sent in parts[:-1]:
            if sent.strip():
                yield ("chunk", sent.strip())
        buf = parts[-1]
    if buf.strip():
        yield ("chunk", buf.strip())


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
                while (text_chunk := await q.get()) is not None:
                    pcm = await loop.run_in_executor(tts_pool, synthesize, text_chunk)
                    # First audio is ready to send: this mark is time-to-first-audio.
                    marks.setdefault("tts_first_done", time.perf_counter())
                    await ws.send_bytes(pcm.tobytes())

            tts_task = asyncio.create_task(tts_worker())
            async for kind, payload in llm_chunks(history, marks):
                if kind == "token":
                    reply_parts.append(payload)
                    await ws.send_json({"type": "token", "text": payload})
                else:
                    marks.setdefault("first_sentence_ready", time.perf_counter())
                    await q.put(payload)
            await q.put(None)
            await tts_task
            history.append({"role": "assistant", "content": "".join(reply_parts)})

            ms = lambda k: round((marks[k] - t0) * 1000, 1) if k in marks else None  # noqa: E731
            span = lambda a, b: (round((marks[b] - marks[a]) * 1000, 1)  # noqa: E731
                                 if a in marks and b in marks else None)
            await ws.send_json({"type": "timing",
                                "stt_ms": ms("stt_done"),
                                "llm_ttft_ms": ms("llm_first_token"),  # from t0, so it includes STT
                                # TTFA split into stages that add up to it:
                                "llm_first_sentence_ms": span("stt_done", "first_sentence_ready"),
                                "tts_first_ms": span("first_sentence_ready", "tts_first_done"),
                                "time_to_first_audio_ms": ms("tts_first_done"),
                                "total_ms": round((time.perf_counter() - t0) * 1000, 1)})
            await ws.send_json({"type": "done"})
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    # `python 04_voice_agent/server.py --stt-backend onnx`; with uvicorn directly, set STT_BACKEND instead.
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stt-backend", choices=STT_BACKENDS, default=STT_BACKEND,
                    help="Whisper STT backend (default: env STT_BACKEND, else torch)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    args = ap.parse_args()
    STT_BACKEND = args.stt_backend  # read by load_models() at startup
    uvicorn.run(app, host=args.host, port=args.port)
