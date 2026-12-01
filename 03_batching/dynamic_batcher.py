"""Step 3: build a dynamic batcher from scratch (the core of Triton / Truss /
TorchServe style servers) and measure the latency-vs-throughput trade-off.

Requests arrive one at a time; the batcher waits up to `max_wait_ms` to collect
up to `max_batch` of them, runs ONE model call, then fans the results back out.
GPUs are much more efficient per item at larger batch sizes, so this raises
throughput, at the price of some queueing delay. Tuning max_wait_ms against
p99 is exactly the trade-off you make for an STT/TTS endpoint.

Runs anywhere (no GPU needed) with a simulated model whose cost is
`fixed + per_item * batch`:

    python 03_batching/dynamic_batcher.py --rps 200
    python 03_batching/dynamic_batcher.py --rps 200 --onnx artifacts/whisper-small-encoder.onnx
"""
from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.stats import print_table, summarize  # noqa: E402


class DynamicBatcher:
    def __init__(self, infer_batch: Callable[[list[Any]], list[Any]], max_batch: int = 16,
                 max_wait_ms: float = 5.0):
        self.infer_batch = infer_batch
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000.0
        self.queue: asyncio.Queue[tuple[Any, asyncio.Future]] = asyncio.Queue()
        # One worker thread = one model replica on one GPU stream. Model calls release
        # the GIL (ORT/torch), so the event loop keeps accepting requests meanwhile.
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.batch_sizes: list[int] = []
        self._task: asyncio.Task | None = None

    async def start(self):
        self._task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._task:
            self._task.cancel()
        self.pool.shutdown(wait=False)

    async def submit(self, item: Any) -> Any:
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((item, fut))
        return await fut

    async def _loop(self):
        loop = asyncio.get_running_loop()
        while True:
            item, fut = await self.queue.get()          # block for the first request
            batch = [(item, fut)]
            deadline = loop.time() + self.max_wait
            while len(batch) < self.max_batch:           # then gather more until full or deadline
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            self.batch_sizes.append(len(batch))
            inputs = [b[0] for b in batch]
            try:
                outputs = await loop.run_in_executor(self.pool, self.infer_batch, inputs)
                for (_, f), out in zip(batch, outputs):
                    if not f.done():
                        f.set_result(out)
            except Exception as e:  # never let one bad batch kill the loop
                for _, f in batch:
                    if not f.done():
                        f.set_exception(e)


# ---- model backends ----------------------------------------------------------

def simulated_model(fixed_ms: float, per_item_ms: float):
    def infer(items):
        time.sleep((fixed_ms + per_item_ms * len(items)) / 1000)
        return [i * 2 for i in items]
    return infer, (lambda: random.random())


def onnx_encoder_model(path: str):
    import onnxruntime as ort
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                 if p in ort.get_available_providers()]
    sess = ort.InferenceSession(path, providers=providers)
    shape = sess.get_inputs()[0].shape  # ['batch', n_mels, 3000]
    n_mels = shape[1]
    is_fp16 = "float16" in sess.get_inputs()[0].type
    dtype = np.float16 if is_fp16 else np.float32

    def infer(items):
        x = np.stack(items).astype(dtype)
        out = sess.run(None, {"input_features": x})[0]
        return list(out)
    return infer, (lambda: np.random.randn(n_mels, 3000).astype(dtype))


# ---- load generator ------------------------------------------------------------

async def poisson_load(batcher: DynamicBatcher, make_input, rps: float, duration_s: float):
    lat: list[float] = []

    async def one():
        t0 = time.perf_counter()
        await batcher.submit(make_input())
        lat.append(time.perf_counter() - t0)

    tasks = []
    t_end = time.perf_counter() + duration_s
    while time.perf_counter() < t_end:
        tasks.append(asyncio.create_task(one()))
        await asyncio.sleep(random.expovariate(rps))  # Poisson arrivals, like real traffic
    await asyncio.gather(*tasks)
    return lat


async def run_config(infer, make_input, max_batch, max_wait_ms, rps, duration):
    b = DynamicBatcher(infer, max_batch=max_batch, max_wait_ms=max_wait_ms)
    await b.start()
    t0 = time.perf_counter()
    lat = await poisson_load(b, make_input, rps, duration)
    wall = time.perf_counter() - t0
    await b.stop()
    row = summarize(lat, f"batch<={max_batch} wait={max_wait_ms}ms")
    row["req_s"] = len(lat) / wall
    row["avg_batch"] = float(np.mean(b.batch_sizes))
    return row


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rps", type=float, default=150)
    ap.add_argument("--duration", type=float, default=5)
    ap.add_argument("--onnx", default=None, help="path to an exported encoder .onnx")
    ap.add_argument("--fixed-ms", type=float, default=8.0, help="simulated per-call overhead")
    ap.add_argument("--per-item-ms", type=float, default=1.0, help="simulated per-item cost")
    args = ap.parse_args()

    if args.onnx:
        infer, make_input = onnx_encoder_model(args.onnx)
    else:
        infer, make_input = simulated_model(args.fixed_ms, args.per_item_ms)

    configs = [(1, 0), (8, 2), (16, 5), (32, 10), (64, 20)]
    rows = []
    for mb, mw in configs:
        rows.append(await run_config(infer, make_input, mb, mw, args.rps, args.duration))
    print(f"\noffered load: {args.rps} req/s for {args.duration}s")
    print_table(rows)
    print("\nbatch<=1 is 'no batching'. Look at where p99 is lowest while req_s keeps up with "
          "the offered load. When it falls behind, the queue grows without bound.")


if __name__ == "__main__":
    asyncio.run(main())
