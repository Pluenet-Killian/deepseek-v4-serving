#!/usr/bin/env bash
# DeepSeek-V4 on vLLM — TEMPLATE. Pin the version, then tune for your node.
set -euo pipefail

# 0.22.0 is the fidelity floor (adds the fused MoE NVFP4 path); 0.23.0 adds the
# TRTLLM-gen attention kernel + EPLB for the Mega-MoE.
#   pip install "vllm>=0.22.0"     # 0.23.0 recommended

MODEL="${MODEL:-deepseek-ai/DeepSeek-V4-Flash}"   # or DeepSeek-V4-Pro
PORT="${PORT:-8000}"

vllm serve "$MODEL" \
  --tensor-parallel-size "${TP:-8}" \
  --max-model-len "${CTX:-131072}" \
  --port "$PORT"
  # + --enable-expert-parallel / quantization flags per your hardware

# Always gate the result:
#   python ../eval/gsm8k-canary.py --base-url "http://localhost:${PORT}/v1" --model "$MODEL"
