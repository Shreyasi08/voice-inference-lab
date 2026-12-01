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
    # eval() on the wrapper too, so the exported graph never contains train-mode behaviour
    # (dropout), even if the wrapper is later given layers of its own.
    enc = EncoderWrapper(model.encoder).eval()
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


def trt_options(n_mels: int, batch: int, fp16: bool) -> dict:
    """TensorRT EP options. The defaults are slow: measured 4.1x slower on a T4 (996 vs 242 ms p50).

    - trt_fp16_enable: TRT's default is fp32 kernels only. main() turns it on only with --fp16,
      so the TRT row runs at the same precision as the torch and CUDA rows it is compared with.
    - shape profiles: with a dynamic batch axis and no profile, TRT builds an engine for the
      first shape it sees (inside the first request) and rebuilds when the shape changes.
      min/opt/max = 1/N/2N builds one engine tuned for N that also accepts 1..2N.
    - engine cache: the build takes minutes (152 s on a T4). Cached engines turn the next
      session load into a file read. Change the model or profiles and TRT builds a new one.
    """
    cache = os.path.abspath("artifacts/trt_cache")
    os.makedirs(cache, exist_ok=True)
    shape = lambda b: f"input_features:{b}x{n_mels}x3000"  # noqa: E731
    return {
        "trt_fp16_enable": fp16,
        "trt_profile_min_shapes": shape(1),
        "trt_profile_opt_shapes": shape(batch),
        "trt_profile_max_shapes": shape(2 * batch),
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": cache,
    }


def available_providers(coreml_units: list[str], n_mels: int, batch: int, trt_fp16: bool) -> list[list]:
    have = ort.get_available_providers()
    out = []
    if "TensorrtExecutionProvider" in have:
        # CUDA second: ORT runs any node TRT can't take on CUDA.
        out.append([("TensorrtExecutionProvider", trt_options(n_mels, batch, trt_fp16)), "CUDAExecutionProvider"])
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


def short(provider: str) -> str:
    return provider.replace("ExecutionProvider", "")


def provider_label(sess: ort.InferenceSession, requested: list) -> str:
    """Label a row by the provider the session *actually* got, not the one we asked for.

    If a provider fails to load (e.g. TensorRT can't find libnvinfer.so.10), ORT logs an
    error and silently uses the next one in the list. Labelling by the request made a CUDA run
    show up as "ort-Tensorrt" on Colab, so we read sess.get_providers() and warn on a mismatch.
    """
    first = requested[0]
    want, opts = (first if isinstance(first, tuple) else (first, {}))
    got = sess.get_providers()[0]
    label = short(got)
    if got == want == "CoreMLExecutionProvider":
        label += f"-{opts['MLComputeUnits']}"
    if got != want:
        print(f"WARNING: requested {want} but the session is running on {got}. "
              f"{want} failed to load; see the ORT error above. "
              f"For TensorRT, check that LD_LIBRARY_PATH includes site-packages/tensorrt_libs.",
              file=sys.stderr)
        label += f" (wanted {short(want)})"
    return label


def parity(out: np.ndarray, ref: np.ndarray) -> dict:
    """Three views of how close a backend's output is to the torch reference.

    max_abs_err alone is hard to judge: 0.5 is tiny next to activations of 100 and huge
    next to 0.01. Element-wise relative error blows up wherever ref is near 0, so max_rel_err
    here is normalised by the largest reference value: max|out - ref| / max|ref|.
    Cosine similarity checks the output points the same way as a whole (1.0 = identical).
    """
    diff = np.abs(out - ref)
    o, r = out.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    cos = float(o @ r / (np.linalg.norm(o) * np.linalg.norm(r)))
    return {
        "max_abs_err": float(diff.max()),
        "max_rel_err": float(diff.max() / np.abs(ref).max()),
        # A string because print_table rounds floats to 1 decimal, which would show
        # 0.99987 and 1.0 as the same "1.0".
        "cos_sim": f"{cos:.6f}",
    }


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
    ap.add_argument("--trt-fp16", action=argparse.BooleanOptionalAction, default=None,
                    help="let TensorRT use fp16 kernels (trt_fp16_enable). Default: on with --fp16, "
                         "off otherwise, so every row in a run uses the same precision. "
                         "--no-trt-fp16 forces it off.")
    ap.add_argument(
        "--coreml", nargs="*", default=[], choices=COREML_UNITS, metavar="UNITS",
        help=f"macOS: also benchmark CoreMLExecutionProvider with these compute units "
             f"({', '.join(COREML_UNITS)}); bare --coreml means ALL. First run compiles for minutes.",
    )
    args = ap.parse_args()
    if args.coreml == [] and "--coreml" in sys.argv:
        args.coreml = ["ALL"]
    if args.trt_fp16 is None:
        # Follow --fp16: an fp32 run with fp16 TRT kernels would compare rows at different precisions.
        args.trt_fp16 = args.fp16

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
    have = ort.get_available_providers()
    if args.fp16 and not {"CUDAExecutionProvider", "TensorrtExecutionProvider"} & set(have):
        # fp16 skips the CPU row below, so without a GPU provider every ORT row is skipped and
        # only the torch row prints. Usually the CPU `onnxruntime` package is hiding onnxruntime-gpu.
        print(f"WARNING: --fp16 is set but ONNX Runtime has no CUDA or TensorRT provider, so no ORT rows "
              f"will be benchmarked. Available providers: {have}. This usually means the CPU `onnxruntime` "
              f"package is installed next to (and hiding) onnxruntime-gpu. Fix: "
              f"`pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu`, "
              f"then restart Python (on Colab: Runtime > Restart session). See the README's GPU setup notes.",
              file=sys.stderr)
    for providers in available_providers(args.coreml, n_mels, args.batch, args.trt_fp16):
        if args.fp16 and providers == ["CPUExecutionProvider"]:
            continue
        first = providers[0]
        is_coreml = (first[0] if isinstance(first, tuple) else first) == "CoreMLExecutionProvider"
        path = static_batch_copy(onnx_path, args.batch) if is_coreml else onnx_path
        t0 = time.perf_counter()
        sess = ort.InferenceSession(path, so, providers=providers)
        # Cold-start cost: TensorRT builds engines here (or loads its cache), CoreML compiles.
        load_s = time.perf_counter() - t0
        name = provider_label(sess, providers)

        out = sess.run(None, {"input_features": x})[0].astype(np.float32)
        errs = parity(out, ref)

        # Decide on IO binding from the provider we actually got: binding to "cuda" when the
        # session fell back to CPU would fail.
        if sess.get_providers()[0] in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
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
        r.update(errs)
        rows.append(r)

    print(f"\nWhisper encoder | model={args.model} batch={args.batch} dtype={dtype.__name__}")
    print_table(rows)


if __name__ == "__main__":
    main()
