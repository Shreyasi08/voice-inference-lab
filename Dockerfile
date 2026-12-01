# GPU image for steps 01 (CUDA/TensorRT EPs), 02 (vLLM), 04 (voice agent) and 05 (profiling).
#
# Built on the official vLLM image so vLLM, its pinned CUDA torch and the CUDA runtime already
# agree with each other; resolving those by hand is the usual source of "works on my box" pain.
#
#   docker build -t voice-inference-lab .
#   docker run --rm -it --gpus all --ipc=host \
#     -v $PWD/artifacts:/app/artifacts -v ~/.cache/huggingface:/root/.cache/huggingface \
#     -p 8000:8000 -p 9000:9000 voice-inference-lab bash
#   (or: make docker-build && make docker-run)
#
# Bump VLLM_VERSION deliberately: vLLM CLI flags drift between releases. Keep it equal to the
# vllm== pin in requirements.txt (0.34.0, the version that worked on the Colab T4).
#
# Checked 2026-11-30 against Docker Hub and the registry (not yet built): vllm/vllm-openai:v0.34.0 exists
# for amd64 and arm64, and its image config says CUDA_VERSION=13.0.2 (matching onnxruntime-gpu 1.32 and
# tensorrt-cu13), Python 3.12, TORCH_CUDA_ARCH_LIST includes 7.5 (T4). Confirm on the first build: the
# build-time checks below fail fast if the CUDA provider or libnvinfer.so.10 is missing.
ARG VLLM_VERSION=v0.34.0
FROM vllm/vllm-openai:${VLLM_VERSION}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

# nsys is not included: install Nsight Systems on the host, or add the CUDA repo package
# matching the base image's CUDA version, when you get to step 05's system-wide traces.
RUN apt-get update && apt-get install -y --no-install-recommends make curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install everything except vllm itself (already in the base image, and reinstalling it could
# swap out the matching torch), plus Kokoro TTS for step 04. Copied first so code edits don't
# invalidate these layers. `python3 -m pip`, not `pip`/`python`: the base image installs its Python with
# get-pip.py + `uv pip install --system`, and only `python3` is guaranteed to be on PATH.
COPY requirements.txt requirements-tts.txt ./
RUN grep -vE '^\s*vllm\b' requirements.txt > /tmp/req.txt \
    && python3 -m pip install -r /tmp/req.txt -r requirements-tts.txt

# kokoro-onnx pulls in the CPU `onnxruntime` package, which hides the CUDA/TensorRT providers of
# onnxruntime-gpu. Both install into the same onnxruntime/ folder, so uninstalling only the CPU one
# would delete files the GPU build needs: remove both, then reinstall the GPU build at the version pip
# already resolved. The final check fails the build if CUDA is still missing (the provider list shows
# what the package was built with, so this works without a GPU at build time).
RUN ORT_GPU="$(python3 -c "import importlib.metadata as m; print(m.version('onnxruntime-gpu'))")" \
    && if python3 -m pip show onnxruntime >/dev/null 2>&1; then \
         python3 -m pip uninstall -y onnxruntime onnxruntime-gpu \
         && python3 -m pip install --no-deps "onnxruntime-gpu==${ORT_GPU}"; \
       fi \
    && python3 -c "import onnxruntime as ort, sys; p = ort.get_available_providers(); print(p); \
sys.exit(None if 'CUDAExecutionProvider' in p else 'CUDAExecutionProvider missing: CPU onnxruntime still shadows onnxruntime-gpu')"

# tensorrt-cu13 puts libnvinfer.so.10 in site-packages/tensorrt_libs, which the dynamic loader does not
# search, so ORT's TensorRT provider fails to load and silently falls back to CUDA. A fixed symlink lets
# ENV name the directory without hard-coding the base image's Python version or site-packages path.
RUN ln -s "$(python3 -c 'import tensorrt_libs; print(list(tensorrt_libs.__path__)[0])')" /opt/tensorrt_libs \
    && ls /opt/tensorrt_libs/libnvinfer.so.10*
ENV LD_LIBRARY_PATH=/opt/tensorrt_libs:${LD_LIBRARY_PATH}

COPY . .
RUN mkdir -p artifacts

EXPOSE 8000 9000
# The base image's ENTRYPOINT is `vllm serve`; reset it so `docker run ... <cmd>` runs <cmd>.
ENTRYPOINT []
CMD ["bash"]
