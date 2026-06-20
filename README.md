# deepseek-v4-serving

Serving **DeepSeek-V4** wrong doesn't crash — it silently drops accuracy. The
model compresses its attention so hard that a wrong runtime version or a missing
code path keeps generating plausible tokens while the answers quietly get worse.
This repo is the antidote: **pinned versions, the load-bearing flag, and a GSM8K
accuracy gate** you wire into CI.

Companion to **[LeCompute — Servir DeepSeek-V4 sans casser l'exactitude](https://lecompute.fr/runtimes/servir-deepseek-v4-exactitude/)**.

> On a heavily-compressed model, *"it runs"* has stopped meaning *"it's correct."*
> The only way to know is to measure — so put an eval in the deploy loop.

## Minimum viable versions

Machine-readable in [`versions.csv`](versions.csv).

| Runtime | Floor | Recommended | The catch |
|---|---|---|---|
| **vLLM** | `0.22.0` | `0.23.0` | 0.22 adds the fused MoE NVFP4 path (fidelity floor); 0.23 adds the TRTLLM-gen attention kernel + EPLB. Day-0 support existed earlier but isn't fidelity-safe. |
| **SGLang** | `0.5.12.post1` | `0.5.12.post1` | Plain `0.5.12` has a **silent accuracy regression**; `.post1` fixes it (PR #25646). |
| **TensorRT-LLM** | `1.3.0rc15` | — | **No stable GA** as of mid-2026; support lives in the release candidates. Pin an rc, expect churn. |

## The one flag that matters (SGLang)

```bash
export SGLANG_OPT_USE_COMPRESSOR_V2=1
```

It enables the V2 compressor on the HiSparse path. Without it the server works
but the indexer selects the wrong context — on GSM8K, accuracy falls from
**0.960 to 0.825** with no error in the logs (PR #25646).

## The accuracy gate

[`eval/gsm8k-canary.py`](eval/gsm8k-canary.py) runs a grade-school-math eval
against your running OpenAI-compatible endpoint and **exits non-zero** if
accuracy is below a threshold — exactly what catches a bad version or a missing
flag before it reaches users.

```bash
pip install openai
# point it at your server (vLLM/SGLang/TRT-LLM all speak the OpenAI API)
python eval/gsm8k-canary.py \
  --base-url http://localhost:8000/v1 --model deepseek-v4 \
  --data eval/sample.jsonl --threshold 0.90
```

`eval/sample.jsonl` is a tiny set of original problems so this runs out of the
box. **For a real gate, swap in actual GSM8K** (`openai/gsm8k` on Hugging Face) —
the script reads any JSONL of `{"question", "answer"}`.

## Launch templates

[`launch/`](launch/) has commented starting points per runtime
([`sglang.sh`](launch/sglang.sh), [`vllm.sh`](launch/vllm.sh),
[`trtllm.sh`](launch/trtllm.sh)). They carry the load-bearing bits (version pin,
the compressor flag); tune TP/EP/memory and the quantization path for your node.
DeepSeek-V4 comes in **V4-Pro** (1.6T params, ~49B active) and **V4-Flash**
(284B, ~13B active) — both need CUDA 13 / PyTorch 2.11 / a C++20 toolchain.

## Related

- The article: <https://lecompute.fr/runtimes/servir-deepseek-v4-exactitude/>
- FP4 dialect reference (what NVFP4/MXFP4 each runtime speaks): <https://github.com/Pluenet-Killian/lecompute-benchmarks>
- The blog: <https://lecompute.fr>

## License

MIT — see [LICENSE](LICENSE). The numbers (0.825/0.960, version pins) are the
SGLang DeepSeek-V4 case as of mid-2026; re-measure for your build — that's the point.
