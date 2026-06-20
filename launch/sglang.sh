#!/usr/bin/env bash
# DeepSeek-V4 on SGLang — TEMPLATE. The load-bearing parts are the version pin
# and the compressor flag; tune TP/EP/context/memory for your node and consult
# the SGLang docs for the full flag set (HiSparse offload, NVFP4, MTP, …).
set -euo pipefail

# 0.5.12.post1 is the floor: plain 0.5.12 has a SILENT accuracy regression on V4.
#   pip install "sglang>=0.5.12.post1"

# The flag that restores accuracy (GSM8K 0.825 -> 0.960, PR #25646):
export SGLANG_OPT_USE_COMPRESSOR_V2=1

MODEL="${MODEL:-deepseek-ai/DeepSeek-V4-Flash}"   # or DeepSeek-V4-Pro
PORT="${PORT:-8000}"

python -m sglang.launch_server \
  --model-path "$MODEL" \
  --tp "${TP:-8}" \
  --context-length "${CTX:-131072}" \
  --port "$PORT"
  # + expert-parallel / HiSparse CPU-offload / NVFP4 flags per your hardware

# Always gate the result:
#   python ../eval/gsm8k-canary.py --base-url "http://localhost:${PORT}/v1" --model "$MODEL"
