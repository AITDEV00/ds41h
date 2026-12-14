#!/usr/bin/env python3
"""C1 reproduction harness: one 8192-token prompt, 2048 generated tokens, thinking off.

This is the client side of the upstream C1 benchmark. It deliberately uses the
same raw-token prompt shape as fpr/adapter/warm.py, temperature 0, ignore_eos,
one request at a time, and the direct engine endpoint. It reports both the
end-to-end rate and the decode-only rate (after the first streamed token), so a
prefill/TTFT change cannot be mistaken for a decode improvement.

Examples:
  python bench/c1_repro.py --url http://127.0.0.1:8100 --runs 3
  python bench/c1_repro.py --url https://... --cacert ca.pem --auth-file keys.yaml
  python bench/c1_repro.py --url http://127.0.0.1:8100 --warm-runs 1 --runs 3
"""
from __future__ import annotations

import argparse
import json
import ssl
import statistics
import sys
import time
import urllib.request
from pathlib import Path


def token_prompt(n: int, salt: int) -> list[int]:
    # Same synthetic-token construction as adapter/warm.py: deterministic, in
    # the model's vocabulary, and different for every run (no prefix hit).
    return [1000 + ((i + 1) * 7919 + salt * 104729) % 60000 for i in range(n)]


def auth_headers(path: str | None) -> dict[str, str]:
    h = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if not path:
        return h
    text = Path(path).read_text()
    # The endpoint auth file is vLLM's --config YAML ("api-key: [...]").
    key = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("api-key:"):
            rest = s.split(":", 1)[1].strip()
            if rest.startswith("["):
                key = rest.strip("[]").split(",")[0].strip().strip("'\"")
            else:
                key = rest.strip().strip("'\"")
            break
    if key:
        h["Authorization"] = "Bearer " + key
    return h


def one_request(url: str, model: str, prompt_tokens: int, output_tokens: int, salt: int,
                ctx: ssl.SSLContext | None, headers: dict[str, str], timeout: float) -> dict:
    body = {
        "model": model,
        "prompt": token_prompt(prompt_tokens, salt),
        "max_tokens": output_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions",
                                 data=json.dumps(body).encode(), headers=headers, method="POST")
    t0 = time.perf_counter()
    first = None
    last = None
    n = 0
    usage = None
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                text = ch.get("text") or ""
                # Completions chunks are token text; count choices with a
                # non-empty text. The final usage carries the exact count.
                if text and first is None:
                    first = time.perf_counter()
                if text:
                    last = time.perf_counter()
                    n += 1
    t1 = time.perf_counter()
    out = int((usage or {}).get("completion_tokens") or n)
    prompt = int((usage or {}).get("prompt_tokens") or prompt_tokens)
    if first is None:
        first = t1
    if last is None:
        last = t1
    decode_s = max(1e-9, last - first)
    return {
        "prompt_tokens": prompt,
        "output_tokens": out,
        "ttft_s": first - t0,
        "total_s": t1 - t0,
        "decode_s": decode_s,
        "decode_tok_s": (out - 1) / decode_s if out > 1 else 0.0,
        "e2e_tok_s": out / max(1e-9, t1 - t0),
        "stream_chunks": n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="direct engine endpoint, e.g. http://127.0.0.1:8100")
    ap.add_argument("--model", default="deepseek-v41-flash-h200")
    ap.add_argument("--prompt-tokens", type=int, default=8192)
    ap.add_argument("--output-tokens", type=int, default=2048)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warm-runs", type=int, default=0, help="unmeasured runs before the measured ones")
    ap.add_argument("--cacert", default="")
    ap.add_argument("--auth-file", default="")
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args()

    ctx = ssl.create_default_context(cafile=a.cacert) if a.cacert else None
    headers = auth_headers(a.auth_file)
    salt = int(time.time()) % 1000

    for i in range(a.warm_runs):
        r = one_request(a.url, a.model, a.prompt_tokens, min(16, a.output_tokens), salt + 1000 + i,
                        ctx, headers, a.timeout)
        print(f"warm {i + 1}: ttft={r['ttft_s']:.3f}s total={r['total_s']:.3f}s", file=sys.stderr, flush=True)

    rows = []
    for i in range(a.runs):
        r = one_request(a.url, a.model, a.prompt_tokens, a.output_tokens, salt + i, ctx, headers, a.timeout)
        rows.append(r)
        print(json.dumps({"run": i + 1, **r}, sort_keys=True), flush=True)

    if rows:
        med = lambda k: statistics.median(x[k] for x in rows)
        summary = {
            "runs": len(rows),
            "prompt_tokens": rows[0]["prompt_tokens"],
            "output_tokens": rows[0]["output_tokens"],
            "ttft_s_median": med("ttft_s"),
            "decode_tok_s_median": med("decode_tok_s"),
            "e2e_tok_s_median": med("e2e_tok_s"),
            "total_s_median": med("total_s"),
        }
        print(json.dumps({"summary": summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
