#!/usr/bin/env python3
"""Max-context NIAH: depths = 25/50/90% of (max_model_len - generation_reserve).

Uses server /v1/chat/completions/render for template parity and tokenizers for filler encode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


def http_json(url: str, payload: dict | None = None, timeout: int = 600) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"HTTP {e.code}: {body}") from e


def find_subseq(hay: list[int], needle: list[int]) -> int:
    n = len(needle)
    for i in range(len(hay) - n + 1):
        if hay[i : i + n] == needle:
            return i
    raise RuntimeError("marker token sequence not found in template")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True, help="origin or .../v1")
    ap.add_argument("--model", default="deepseek-v4-flash-dspark")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json or HF dir containing it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout-s", type=int, default=43200)
    ap.add_argument("--fractions", default="0.25,0.5,0.9")
    ap.add_argument("--generation-reserve", type=int, default=64)
    ap.add_argument("--code", default="R0B0-NIAH-7K3M")
    ap.add_argument("--marker", default="R0B0BENCH_NIAH_SLOT")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    if base.endswith("/v1"):
        origin = base[: -len("/v1")]
        api_v1 = base
    else:
        origin = base
        api_v1 = base + "/v1"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fractions = [float(x) for x in args.fractions.split(",")]
    gen_reserve = args.generation_reserve
    code = args.code
    marker = args.marker

    models = http_json(f"{api_v1}/models", timeout=30)
    mlen = int(models["data"][0]["max_model_len"])
    kv = None
    try:
        metrics = urllib.request.urlopen(f"{origin}/metrics", timeout=30).read().decode()
        m = re.search(r'kv_cache_size_tokens="(\d+)"', metrics)
        kv = int(m.group(1)) if m else None
    except Exception:
        pass

    U = mlen - gen_reserve
    depths = sorted({max(1024, min(int(U * f), U)) for f in fractions})
    print(json.dumps({"max_model_len": mlen, "kv_tokens": kv, "depths": depths, "timeout_s": args.timeout_s}), flush=True)

    tok_path = Path(args.tokenizer)
    if tok_path.is_dir():
        tok_path = tok_path / "tokenizer.json"
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))

    def encode(text: str) -> list[int]:
        return list(tok.encode(text).ids)

    instruction = (
        "You are given a long archival record. A secret verification code appears exactly once. "
        "Read carefully and remember the code.\n"
        f"{marker}\n"
        "Question: What is the secret verification code? Reply with only the code, nothing else."
    )
    rendered = http_json(
        f"{api_v1}/chat/completions/render",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": instruction}],
            "chat_template_kwargs": {"thinking": False},
        },
        timeout=120,
    )
    base_ids = list(rendered["token_ids"])
    mids = encode(marker)
    pos = find_subseq(base_ids, mids)
    prefix, suffix = base_ids[:pos], base_ids[pos + len(mids) :]
    needle = encode(f"\nIMPORTANT SECRET VERIFICATION CODE: {code}\n")
    unit = encode(
        " The archival record contains neutral observations about weather, tools, books, roads, and ordinary daily events."
    )

    rows = []
    t0 = time.perf_counter()
    for depth in depths:
        insertion = depth - len(prefix) - len(suffix)
        if insertion < len(needle):
            rows.append({"depth": depth, "status": "SKIP", "passed": False})
            continue
        remaining = insertion - len(needle)
        left_n = remaining // 2
        right_n = remaining - left_n
        left = (unit * ((left_n // max(1, len(unit))) + 3))[:left_n]
        right = (unit * ((right_n // max(1, len(unit))) + 3))[:right_n]
        input_ids = prefix + left + needle + right + suffix
        if len(input_ids) < depth:
            pad = unit * ((depth - len(input_ids)) // max(1, len(unit)) + 2)
            input_ids = (input_ids + pad)[:depth]
        else:
            input_ids = input_ids[:depth]
        t1 = time.perf_counter()
        try:
            body = http_json(
                f"{api_v1}/completions",
                {
                    "model": args.model,
                    "prompt": input_ids,
                    "temperature": 0,
                    "max_tokens": gen_reserve,
                    "skip_special_tokens": True,
                },
                timeout=args.timeout_s,
            )
            text = body["choices"][0].get("text") or ""
            finish = body["choices"][0].get("finish_reason")
            usage = body.get("usage") or {}
            ok = code in text
            status = "PASS" if ok else "FAIL"
            err = 0
        except Exception as exc:  # noqa: BLE001
            text, finish, usage, ok, status, err = str(exc)[:2000], None, {}, False, "ERROR", 1
        elapsed = time.perf_counter() - t1
        row = {
            "depth": depth,
            "fraction_of_usable": round(depth / U, 4),
            "prompt_tokens": len(input_ids),
            "passed": ok,
            "status": status,
            "finish_reason": finish,
            "text": text[:500],
            "usage": usage,
            "elapsed_s": elapsed,
            "infra_errors": err,
            "prompt_sha256": hashlib.sha256(json.dumps(input_ids).encode()).hexdigest(),
        }
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("depth", "status", "passed", "elapsed_s")}), flush=True)
        (out / "niah_progress.jsonl").open("a").write(json.dumps(row) + "\n")
        if err:
            break

    passed = all(r.get("passed") for r in rows if r.get("status") != "SKIP") and len(
        [r for r in rows if r.get("status") != "SKIP"]
    ) >= len(depths)
    infra = sum(int(r.get("infra_errors") or 0) for r in rows)
    summary = {
        "max_model_len": mlen,
        "kv_cache_size_tokens": kv,
        "usable_U": U,
        "depths": depths,
        "fractions": fractions,
        "code": code,
        "template_source": "server:/v1/chat/completions/render",
        "request_timeout_s": args.timeout_s,
        "rows": rows,
        "passed": passed,
        "depth_policy": "frac_of_max_context",
    }
    (out / "niah.json").write_text(json.dumps(summary, indent=2) + "\n")
    result = {
        "lane_id": "niah",
        "status": "PASS" if passed and infra == 0 else ("ERROR" if infra else "FAIL"),
        "summary": summary,
        "infra_errors": infra,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out / "lane_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"niah_status": result["status"], "passed": passed, "infra": infra, "kv": kv}))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
