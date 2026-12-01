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
# swap out the matching torch). Copied first so code edits don't invalidate this layer.
COPY requirements.txt .
RUN grep -vE '^\s*vllm\b' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt

COPY . .
RUN mkdir -p artifacts

EXPOSE 8000 9000
# The base image's ENTRYPOINT is `vllm serve`; reset it so `docker run ... <cmd>` runs <cmd>.
ENTRYPOINT []
CMD ["bash"]
