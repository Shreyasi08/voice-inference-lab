"""Step 2c: why vLLM exists. Same model, same prompts:
naive Hugging Face generate() (static batch, padded) vs vLLM offline engine
(PagedAttention + continuous batching + CUDA graphs).

Run this with the server from serve.sh stopped, it needs the whole GPU.

    python 02_vllm/hf_vs_vllm_offline.py --n 256
"""
from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def make_prompts(tok, n):
    qs = ["Summarize the benefits of streaming ASR in one sentence.",
          "Give me three tips for reducing p99 latency.",
          "Explain KV caching to a new engineer.",
          "Write a short greeting for a voice assistant."]
    msgs = [[{"role": "user", "content": qs[i % len(qs)]}] for i in range(n)]
    return [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]


def bench_hf(model_id, prompts, max_tokens, batch):
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    t0, out_tokens = time.perf_counter(), 0
    with torch.inference_mode():
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to("cuda")
            out = model.generate(**enc, max_new_tokens=max_tokens, do_sample=False)
            out_tokens += (out[:, enc.input_ids.shape[1]:] != tok.pad_token_id).sum().item()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    del model
    torch.cuda.empty_cache()
    return wall, out_tokens


def bench_vllm(model_id, prompts, max_tokens):
    from vllm import LLM, SamplingParams
    llm = LLM(model_id, gpu_memory_utilization=0.85, max_model_len=2048)
    sp = SamplingParams(max_tokens=max_tokens, temperature=0)
    llm.generate(prompts[:8], sp)  # warmup
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    wall = time.perf_counter() - t0
    return wall, sum(len(o.outputs[0].token_ids) for o in outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--hf-batch", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = make_prompts(tok, args.n)

    w, t = bench_hf(args.model, prompts, args.max_tokens, args.hf_batch)
    print(f"HF generate (batch={args.hf_batch}): {w:6.1f}s  {t/w:8.0f} out tok/s")
    w, t = bench_vllm(args.model, prompts, args.max_tokens)
    print(f"vLLM offline:              {w:6.1f}s  {t/w:8.0f} out tok/s")


if __name__ == "__main__":
    main()
