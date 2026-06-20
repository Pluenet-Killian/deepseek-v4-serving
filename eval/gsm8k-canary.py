#!/usr/bin/env python3
"""GSM8K accuracy canary for an OpenAI-compatible LLM endpoint.

Serving a heavily-compressed model like DeepSeek-V4 wrong does not crash — it
silently drops accuracy. This gate runs a grade-school-math eval against your
running endpoint and exits non-zero if accuracy falls below a threshold. Wire it
into CI on every runtime-version or flag change.

Usage:
    pip install openai
    python gsm8k-canary.py --base-url http://localhost:8000/v1 \
        --model deepseek-v4 --data sample.jsonl --threshold 0.90

sample.jsonl is a tiny set of original problems so this runs out of the box. For
a real gate, swap in actual GSM8K (openai/gsm8k on Hugging Face) as a JSONL of
{"question": ..., "answer": ...} rows.
"""
import argparse
import json
import re
import sys


def extract_number(text):
    """Last number in the text — GSM8K answers are a final integer."""
    nums = re.findall(r"-?\d[\d,]*\.?\d*", str(text).replace(",", ""))
    return float(nums[-1]) if nums else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="sample.jsonl")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--api-key", default="not-needed")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    items = [json.loads(line) for line in open(args.data) if line.strip()]
    if not items:
        print("no eval items", file=sys.stderr)
        sys.exit(2)

    correct = 0
    for i, it in enumerate(items, 1):
        prompt = it["question"] + "\nThink step by step, then end with the final number."
        resp = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=args.max_tokens,
        )
        got = extract_number(resp.choices[0].message.content or "")
        gold = extract_number(it["answer"])
        ok = got is not None and gold is not None and abs(got - gold) < 1e-6
        correct += ok
        print(f"[{i}/{len(items)}] {'OK ' if ok else 'XX '} got={got} gold={gold}")

    acc = correct / len(items)
    print(f"\nGSM8K accuracy: {acc:.3f} ({correct}/{len(items)})  threshold {args.threshold}")
    if acc < args.threshold:
        print(
            "FAIL: accuracy below threshold. Likely a wrong runtime version or a "
            "missing flag (e.g. SGLANG_OPT_USE_COMPRESSOR_V2=1).",
            file=sys.stderr,
        )
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
