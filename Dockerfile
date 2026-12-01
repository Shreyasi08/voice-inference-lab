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
# Bump VLLM_VERSION deliberately: vLLM CLI flags drift between releases.
ARG VLLM_VERSION=v0.11.0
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
# invalidate these layers.
COPY requirements.txt requirements-tts.txt ./
RUN grep -vE '^\s*vllm\b' requirements.txt > /tmp/req.txt \
    && pip install -r /tmp/req.txt -r requirements-tts.txt

# kokoro-onnx pulls in the CPU `onnxruntime` package, which hides the CUDA/TensorRT providers of
# onnxruntime-gpu. Both install into the same onnxruntime/ folder, so uninstalling only the CPU one
# would delete files the GPU build needs: remove both, then reinstall the GPU build at the version pip
# already resolved. The final check fails the build if CUDA is still missing (the provider list shows
# what the package was built with, so this works without a GPU at build time).
RUN ORT_GPU="$(python -c "import importlib.metadata as m; print(m.version('onnxruntime-gpu'))")" \
    && if pip show onnxruntime >/dev/null 2>&1; then \
         pip uninstall -y onnxruntime onnxruntime-gpu \
         && pip install --no-deps "onnxruntime-gpu==${ORT_GPU}"; \
       fi \
    && python -c "import onnxruntime as ort, sys; p = ort.get_available_providers(); print(p); \
sys.exit(None if 'CUDAExecutionProvider' in p else 'CUDAExecutionProvider missing: CPU onnxruntime still shadows onnxruntime-gpu')"

# tensorrt-cu13 puts libnvinfer.so.10 in site-packages/tensorrt_libs, which the dynamic loader does not
# search, so ORT's TensorRT provider fails to load and silently falls back to CUDA. A fixed symlink lets
# ENV name the directory without hard-coding the base image's Python version or site-packages path.
RUN ln -s "$(python -c 'import tensorrt_libs; print(list(tensorrt_libs.__path__)[0])')" /opt/tensorrt_libs \
    && ls /opt/tensorrt_libs/libnvinfer.so.10*
ENV LD_LIBRARY_PATH=/opt/tensorrt_libs:${LD_LIBRARY_PATH}

COPY . .
RUN mkdir -p artifacts

EXPOSE 8000 9000
# The base image's ENTRYPOINT is `vllm serve`; reset it so `docker run ... <cmd>` runs <cmd>.
ENTRYPOINT []
CMD ["bash"]
