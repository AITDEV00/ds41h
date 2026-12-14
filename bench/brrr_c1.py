#!/usr/bin/env python3
"""BRRR-compatible C1 measurement: 8192-token coding prompt, 2048 output tokens, thinking off.

The prompt and sampling follow the public BRRR benchmark (Apache-2.0,
https://github.com/fraserprice/DeepSeek-4.1-Flash-1017-BRRR), which is the
source of the maintainer's 727-805 tok/s C1 figure. A raw token-id prompt has
much lower speculative acceptance; use this prompt for an apples-to-apples C1.

Sequence, one request at a time (as BRRR does):
  1. /tokenize calibrates the repeated coding task to exactly --prompt-tokens.
  2. a max_tokens=1 pass measures TTFT and confirms no prefix-cache hit.
  3. the same prompt runs once with max_tokens=--output-tokens, temperature 1.0,
     top_p 1.0, thinking=false, natural EOS, and streamed usage.
The printed rate is the decode window from the first generated token to the
last one; the output token count is reported, so an early natural EOS is visible.

Usage:
  python bench/brrr_c1.py --url http://127.0.0.1:8080
  python bench/brrr_c1.py --url https://... --cacert ca.pem --auth-file keys.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import ssl
import statistics
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def post_json(url: str, body: dict, headers: dict[str, str], ctx, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
        return json.loads(r.read())


def auth_headers(path: str | None) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if not path:
        return h
    key = None
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if s.startswith("api-key:"):
            rest = s.split(":", 1)[1].strip()
            key = rest.strip("[]").split(",")[0].strip().strip("'\"") if rest.startswith("[") else rest.strip().strip("'\"")
            break
    if key:
        h["Authorization"] = "Bearer " + key
    return h


CODE_SUFFIX = (
    "Sorry, the task above is repeated. It is a single "
    "task, so answer it exactly once. Output only well-typed code (no comments or header/footer text) with "
    "no prose before, between, or after them. Your full output will be directly inserted into a code file, so your full response MUST be code only. No prose/comments whatsoever; pure, single python file as output which I will paste in."
)


def coding_prompt(nonce: str, task: str, repeats: int) -> str:
    return f"{nonce} " + "\n\n".join([task] * repeats) + f"\n\n{CODE_SUFFIX}"


def prompt_usage(base: str, model: str, prompt: str, headers: dict[str, str], ctx, timeout: float) -> int:
    """Exact prompt tokens from a one-token chat completion (frontend_cxx has no /tokenize)."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1,
        "stream": False,
        "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
    }
    out = post_json(base + "/v1/chat/completions", body, headers, ctx, timeout)
    return int((out.get("usage") or {}).get("prompt_tokens") or 0)


def calibrate(base: str, model: str, task: str, target: int, headers: dict[str, str], ctx,
              timeout: float) -> tuple[str, int]:
    # /tokenize first when available (vLLM Python frontend); otherwise measure through a
    # max_tokens=1 chat completion, which works on the C++ frontend too.
    nonce = f"c1-{time.time_ns():x}"
    guess = max(1, round(target * 3.6 / (len(task) + 2)))
    try:
        count = int(post_json(base + "/tokenize", {"model": model, "prompt": coding_prompt(nonce, task, guess)},
                              headers, ctx, timeout)["count"])
        if count > 0:
            guess = max(1, round(guess * target / count))
    except Exception:  # noqa: BLE001 - optional outside vLLM
        candidate = coding_prompt(nonce, task, guess)
        best = (candidate, guess, 0)
        for i in range(4):
            n = max(1, guess)
            p = coding_prompt(f"{nonce}-{i}", task, n)
            actual = prompt_usage(base, model, p, headers, ctx, timeout)
            if actual <= 0:
                break
            if best[2] == 0 or abs(actual - target) < abs(best[2] - target):
                best = (p, n, actual)
            if abs(actual - target) <= max(1, round(target * 0.002)):
                return p, n
            guess = max(1, round(n * target / actual))
        return best[0], best[1]
    return coding_prompt(nonce, task, guess), guess


def stream_chat(base: str, model: str, prompt: str, max_tokens: int, temperature: float, top_p: float,
                headers: dict[str, str], ctx, timeout: float, ignore_eos: bool = False) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
        "ignore_eos": bool(ignore_eos),
    }
    h = dict(headers)
    h["Accept"] = "text/event-stream"
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h,
                                 method="POST")
    t0 = time.perf_counter()
    first = last = None
    tokens = 0
    prompt_tokens = None
    cached = None
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            u = obj.get("usage")
            if u:
                prompt_tokens = int(u.get("prompt_tokens") or 0)
                pd = u.get("prompt_tokens_details") or {}
                cached = pd.get("cached_tokens", cached)
                # BRRR times the engine's cumulative usage reports, not the
                # content deltas: frontend chunking must not look like decode.
                seen = int(u.get("completion_tokens") or tokens)
                if seen > tokens:
                    if first is None:
                        first = time.perf_counter()
                    last = time.perf_counter()
                    tokens = seen
    t1 = time.perf_counter()
    if first is None:
        first = t1
    if last is None:
        last = t1
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "output_tokens": tokens,
        "ttft_s": first - t0,
        "decode_s": max(1e-9, last - first),
        "decode_tok_s": (tokens - 1) / max(1e-9, last - first) if tokens > 1 else 0.0,
        "total_s": t1 - t0,
        "e2e_tok_s": tokens / max(1e-9, t1 - t0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--prompt-file", default=str(HERE / "brrr_code_prompt.txt"))
    ap.add_argument("--prompt-tokens", type=int, default=8192)
    ap.add_argument("--output-tokens", type=int, default=2048)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--cacert", default="")
    ap.add_argument("--auth-file", default="")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--ignore-eos", action="store_true", help="force exactly --output-tokens (not BRRR's natural EOS)")
    a = ap.parse_args()

    base = a.url.rstrip("/")
    ctx = ssl.create_default_context(cafile=a.cacert) if a.cacert else None
    headers = auth_headers(a.auth_file)
    model = a.model
    if not model:
        req = urllib.request.Request(base + "/v1/models", headers=headers)
        with urllib.request.urlopen(req, context=ctx, timeout=a.timeout) as r:
            model = json.loads(r.read())["data"][0]["id"]
    task = Path(a.prompt_file).read_text().strip()
    _, repeats = calibrate(base, model, task, a.prompt_tokens, headers, ctx, a.timeout)
    # A new nonce after calibration: the measured prefill must not be a prefix-cache hit
    # from a calibration request. The token count is within a few tokens of the target.
    prompt = coding_prompt(f"c1m-{time.time_ns():x}", task, repeats)

    # Prefill pass: one token, and no prefix-cache hit. This also warms the engine's
    # prompt path; the measured decode pass is the cached second pass, as BRRR does.
    pre = stream_chat(base, model, prompt, 1, a.temperature, a.top_p, headers, ctx, a.timeout)
    print(json.dumps({"prefill": pre, "repeats": repeats, "model": model}, sort_keys=True), flush=True)
    if pre.get("cached_tokens"):
        print("WARNING: prefill pass hit the prefix cache; decode timing is not a fresh C1 pass", file=sys.stderr)

    rows = []
    for i in range(a.runs):
        r = stream_chat(base, model, prompt, a.output_tokens, a.temperature, a.top_p, headers, ctx, a.timeout,
                        a.ignore_eos)
        rows.append(r)
        print(json.dumps({"run": i + 1, **r}, sort_keys=True), flush=True)

    if rows:
        summary = {
            "runs": len(rows),
            "prompt_tokens": rows[0]["prompt_tokens"],
            "output_tokens_median": statistics.median(r["output_tokens"] for r in rows),
            "ttft_s_median": statistics.median(r["ttft_s"] for r in rows),
            "decode_tok_s_median": statistics.median(r["decode_tok_s"] for r in rows),
            "e2e_tok_s_median": statistics.median(r["e2e_tok_s"] for r in rows),
            "finite_output_all_runs": all(r["output_tokens"] >= a.output_tokens for r in rows),
        }
        print(json.dumps({"summary": summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
