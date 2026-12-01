"""Kokoro TTS latency: CUDA (cuDNN EXHAUSTIVE vs HEURISTIC conv search) vs CPU, as run on the Colab T4.

Synthesizes short reply openings like the agent's first chunks, twice per config: "first-seen" (new
input lengths, so cuDNN may search for conv algorithms) and "repeat" (same lengths again).
Run from the repo root after `make kokoro` (or requirements-tts.txt + the model files):

    python 04_voice_agent/tts_bench.py

GPU contention (RESULTS.md, step 04): rerun it while vLLM is generating on the same GPU:

    bash 02_vllm/serve.sh &                                                    # once /health is up:
    python 02_vllm/load_test.py --concurrency 2 --requests-per-level 400 &
    sleep 15 && python 04_voice_agent/tts_bench.py 2>/dev/null | grep -v cpu
    pkill -f load_test.py
"""
import time, numpy as np, onnxruntime as ort
from kokoro_onnx import Kokoro
M, V = "artifacts/kokoro-v1.0.onnx", "artifacts/voices-v1.0.bin"
texts = ["Absolutely!", "Sure thing!", "Of course!", "Could you please tell me when your current appointment is scheduled?",
         "Yes, you can definitely move your appointment.", "Got it!"]
configs = {
    "cuda-exhaustive": [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "EXHAUSTIVE"})],
    "cuda-heuristic":  [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})],
    "cpu":             ["CPUExecutionProvider"],
}
for name, prov in configs.items():
    k = Kokoro.from_session(ort.InferenceSession(M, providers=prov), V)
    k.create("Warm up.", voice="af_sarah", lang="en-us")
    for rnd in ("first-seen", "repeat"):
        lat = []
        for t in texts:
            t0 = time.perf_counter(); k.create(t, voice="af_sarah", speed=1.0, lang="en-us"); lat.append((time.perf_counter()-t0)*1000)
        print(f"{name:16s} {rnd:10s} p50={np.median(lat):6.0f} ms  max={max(lat):6.0f} ms  short='Absolutely!'={lat[0]:5.0f} ms")
