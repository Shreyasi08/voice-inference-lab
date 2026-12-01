"""Step 2b: load-test a vLLM (or any OpenAI-compatible) server with streaming.

Reports, per concurrency level:
  TTFT  - time to first token (what a voice agent waits on before TTS can start)
  TPOT  - time per output token after the first (decode speed)
  E2E   - full request latency
  tok/s - aggregate output throughput

    python 02_vllm/load_test.py --concurrency 1 4 16 64
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.stats import print_table, summarize  # noqa: E402

SYSTEM = ("You are a concise, friendly voice assistant for a dental clinic. "
          "Answer in one or two short spoken sentences.")
PROMPTS = [
    "Can I move my appointment to Thursday afternoon?",
    "Do you take Delta Dental insurance?",
    "What should I do if my filling fell out?",
    "How long does a cleaning usually take?",
    "Is there parking near the office?",
]


async def one_request(client: httpx.AsyncClient, url: str, model: str, max_tokens: int) -> dict:
    body = {
        "model": model,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": random.choice(PROMPTS)}],
    }
    t0 = time.perf_counter()
    ttft, n_tok = None, 0
    async with client.stream("POST", url, json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if delta:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n_tok += 1  # one SSE chunk ~= one token in vLLM
    e2e = time.perf_counter() - t0
    tpot = (e2e - ttft) / max(n_tok - 1, 1) if ttft else None
    return {"ttft": ttft, "e2e": e2e, "tpot": tpot, "tokens": n_tok}


HEALTH_POLL_S = 5


async def wait_for_server(base: str, timeout_s: float) -> None:
    """Poll GET {base}/health until it returns 200, or exit with a clear message.

    vLLM takes minutes to come up (weights download, CUDA graph capture: about 2.5 min on a T4),
    so a fixed sleep before the load test is either too short or wastes time.
    """
    url = f"{base}/health"
    t0 = time.perf_counter()
    last_err = "no response yet"
    print(f"waiting for {url} (up to {timeout_s:.0f} s) ...", flush=True)
    async with httpx.AsyncClient(timeout=HEALTH_POLL_S) as client:
        while True:
            try:
                resp = await client.get(url)
                if resp.status_code == 200:
                    print(f"server ready after {time.perf_counter() - t0:.0f} s", flush=True)
                    return
                last_err = f"HTTP {resp.status_code}"
            except httpx.HTTPError as e:  # connection refused while the server is still starting
                last_err = f"{type(e).__name__}: {e}"
            if time.perf_counter() - t0 >= timeout_s:
                sys.exit(f"ERROR: {url} did not return 200 within {timeout_s:.0f} s "
                         f"(last result: {last_err}). Is the server running? Start it with "
                         f"`bash 02_vllm/serve.sh` and check its log for errors (e.g. CUDA out of memory).")
            await asyncio.sleep(HEALTH_POLL_S)


async def run_level(base: str, model: str, concurrency: int, total: int, max_tokens: int):
    url = f"{base}/v1/chat/completions"
    sem = asyncio.Semaphore(concurrency)
    results = []

    async with httpx.AsyncClient(timeout=120) as client:
        async def worker():
            async with sem:
                results.append(await one_request(client, url, model, max_tokens))

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(total)))
        wall = time.perf_counter() - t0

    ok = [r for r in results if r["ttft"] is not None]
    tok_s = sum(r["tokens"] for r in ok) / wall
    rows = []
    for key in ("ttft", "tpot", "e2e"):
        row = summarize([r[key] for r in ok], f"c={concurrency} {key}")
        row["tok_s"] = tok_s
        rows.append(row)
    return rows


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--requests-per-level", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--wait-s", type=float, default=600,
                    help="how long to wait for GET /health to return 200 before giving up")
    args = ap.parse_args()

    await wait_for_server(args.base, args.wait_s)

    # warm up (CUDA graphs, prefix cache)
    await run_level(args.base, args.model, 4, 8, args.max_tokens)

    rows = []
    for c in args.concurrency:
        rows += await run_level(args.base, args.model, c, max(args.requests_per_level, c), args.max_tokens)
    print_table(rows)


if __name__ == "__main__":
    asyncio.run(main())
