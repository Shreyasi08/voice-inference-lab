"""Step 1a: export the Whisper encoder to ONNX by hand, check numerical parity,
and benchmark PyTorch vs ONNX Runtime execution providers (CPU / CUDA / TensorRT).

Why only the encoder? It is a fixed-shape (B, 80|128, 3000) -> (B, 1500, D)
graph, so it is the cleanest way to learn torch.onnx.export, dynamic axes,
execution providers and IO binding before touching autoregressive decoding.

    python 01_onnx/export_whisper_encoder.py --model openai/whisper-small
    python 01_onnx/export_whisper_encoder.py --model openai/whisper-small --fp16   # GPU only
    python 01_onnx/export_whisper_encoder.py --coreml ALL CPUAndGPU               # macOS
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
from transformers import WhisperModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.stats import print_table, summarize  # noqa: E402


class EncoderWrapper(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_features):
        return self.encoder(input_features).last_hidden_state


def export(model_id: str, out_path: str, fp16: bool) -> tuple[torch.nn.Module, int]:
    model = WhisperModel.from_pretrained(model_id).eval()
    enc = EncoderWrapper(model.encoder)
    n_mels = model.config.num_mel_bins
    device = "cuda" if fp16 else "cpu"
    if fp16:
        enc = enc.half()
    enc = enc.to(device)
    dummy = torch.randn(1, n_mels, 3000, device=device, dtype=torch.float16 if fp16 else torch.float32)
    if not os.path.exists(out_path):
        torch.onnx.export(
            enc, (dummy,), out_path,
            input_names=["input_features"], output_names=["last_hidden_state"],
            dynamic_axes={"input_features": {0: "batch"}, "last_hidden_state": {0: "batch"}},
            opset_version=17, do_constant_folding=True,
        )
        # The dynamo exporter (torch>=2.9 default) stores weights in a side file
        # `<name>.onnx.data`, so the .onnx itself is only the graph (~100 KB).
        data = out_path + ".data"
        size = os.path.getsize(out_path) + (os.path.getsize(data) if os.path.exists(data) else 0)
        print(f"exported -> {out_path} ({size/1e6:.0f} MB incl. weights)")
    return enc, n_mels


def static_batch_copy(onnx_path: str, batch: int) -> str:
    """CoreML only takes the whole graph when every input dim is static.

    With a symbolic `batch` axis the CoreML EP claims ~240-435 of ~520 nodes in
    dozens of partitions, and each CPU<->CoreML hop costs more than it saves
    (measured ~4x slower than plain CPU). Pinning batch makes it one partition.
    """
    import onnx

    out = onnx_path.replace(".onnx", f"-b{batch}.onnx")
    if not os.path.exists(out):
        m = onnx.load(onnx_path)
        for t in list(m.graph.input) + list(m.graph.output):
            d = t.type.tensor_type.shape.dim[0]
            d.ClearField("dim_param")
            d.dim_value = batch
        onnx.save(m, out, save_as_external_data=True, location=os.path.basename(out) + ".data")
    return out


COREML_UNITS = ["ALL", "CPUAndGPU", "CPUAndNeuralEngine", "CPUOnly"]


def available_providers(coreml_units: list[str]) -> list[list]:
    have = ort.get_available_providers()
    out = []
    if "TensorrtExecutionProvider" in have:
        out.append(["TensorrtExecutionProvider", "CUDAExecutionProvider"])  # TRT falls back to CUDA
    if "CUDAExecutionProvider" in have:
        out.append(["CUDAExecutionProvider"])
    if "CoreMLExecutionProvider" in have:
        for units in coreml_units:
            # MLProgram (vs the older NeuralNetwork format) supports LayerNorm/Erf/etc., so
            # far more of the encoder runs on CoreML. The cache dir keeps the compiled model,
            # so the multi-minute first compile happens once, not on every run.
            opts = {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": units,
                "ModelCacheDirectory": os.path.abspath(f"artifacts/coreml_cache/{units}"),
            }
            out.append([("CoreMLExecutionProvider", opts), "CPUExecutionProvider"])
    out.append(["CPUExecutionProvider"])
    return out


def provider_label(providers: list) -> str:
    first = providers[0]
    if isinstance(first, tuple):
        return f"{first[0].replace('ExecutionProvider', '')}-{first[1]['MLComputeUnits']}"
    return first.replace("ExecutionProvider", "")


def bench(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    lat = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        lat.append(time.perf_counter() - t0)
    return lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--fp16", action="store_true", help="export/run in fp16 (needs CUDA)")
    ap.add_argument(
        "--coreml", nargs="*", default=[], choices=COREML_UNITS, metavar="UNITS",
        help=f"macOS: also benchmark CoreMLExecutionProvider with these compute units "
             f"({', '.join(COREML_UNITS)}); bare --coreml means ALL. First run compiles for minutes.",
    )
    args = ap.parse_args()
    if args.coreml == [] and "--coreml" in sys.argv:
        args.coreml = ["ALL"]

    os.makedirs("artifacts", exist_ok=True)
    tag = args.model.split("/")[-1] + ("-fp16" if args.fp16 else "")
    onnx_path = f"artifacts/{tag}-encoder.onnx"
    enc, n_mels = export(args.model, onnx_path, args.fp16)

    dtype = np.float16 if args.fp16 else np.float32
    x = np.random.randn(args.batch, n_mels, 3000).astype(dtype)
    rows = []

    # --- PyTorch baseline ---------------------------------------------------
    dev = next(enc.parameters()).device
    xt = torch.from_numpy(x).to(dev)
    with torch.inference_mode():
        ref = enc(xt).float().cpu().numpy()

        def torch_fn():
            enc(xt)
            if dev.type == "cuda":
                torch.cuda.synchronize()  # GPU calls are async: always sync before stopping the clock
        rows.append(summarize(bench(torch_fn, args.warmup, args.iters), f"torch-{dev.type}"))

    # --- ONNX Runtime, one session per execution provider --------------------
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for providers in available_providers(args.coreml):
        if args.fp16 and providers == ["CPUExecutionProvider"]:
            continue
        name = provider_label(providers)
        is_coreml = name.startswith("CoreML")
        path = static_batch_copy(onnx_path, args.batch) if is_coreml else onnx_path
        t0 = time.perf_counter()
        sess = ort.InferenceSession(path, so, providers=providers)
        # Cold-start cost: TensorRT builds engines here, CoreML compiles (or loads its cache).
        load_s = time.perf_counter() - t0

        out = sess.run(None, {"input_features": x})[0].astype(np.float32)
        max_err = float(np.abs(out - ref).max())

        if name.split("-")[0] in ("Tensorrt", "CUDA"):
            # IO binding keeps input/output on the GPU and avoids a host<->device copy per call.
            io = sess.io_binding()
            x_gpu = ort.OrtValue.ortvalue_from_numpy(x, "cuda", 0)
            io.bind_ortvalue_input("input_features", x_gpu)
            io.bind_output("last_hidden_state", "cuda")
            fn = lambda: sess.run_with_iobinding(io)  # noqa: E731
        else:
            fn = lambda: sess.run(None, {"input_features": x})  # noqa: E731

        r = summarize(bench(fn, args.warmup, args.iters), f"ort-{name}")
        r["load_s"] = load_s
        r["max_abs_err"] = max_err
        rows.append(r)

    print(f"\nWhisper encoder | model={args.model} batch={args.batch} dtype={dtype.__name__}")
    print_table(rows)


if __name__ == "__main__":
    main()
