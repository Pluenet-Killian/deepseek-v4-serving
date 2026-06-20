#!/usr/bin/env bash
# DeepSeek-V4 on TensorRT-LLM — TEMPLATE / pointer.
# As of mid-2026 there is NO stable 1.3.0 GA: DeepSeek-V4 support lives in the
# release candidates (>= 1.3.0rc15). Pin a specific rc and expect API churn.
set -euo pipefail

#   pip install "tensorrt-llm==1.3.0rc15"   # or a later rc

echo "TensorRT-LLM DeepSeek-V4 support is release-candidate only (>= 1.3.0rc15)."
echo "Use trtllm-serve / the LLM API from the NVIDIA TensorRT-LLM docs for your rc,"
echo "then gate the endpoint:"
echo "  python ../eval/gsm8k-canary.py --base-url http://localhost:8000/v1 --model deepseek-v4"
