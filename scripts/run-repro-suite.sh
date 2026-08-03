#!/usr/bin/env bash
# Full in-repo reproducibility suite against a live dual-GB10 endpoint.
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8888}"
MODEL="${MODEL:-deepseek-v4-flash-dspark}"
WORKER_HOST="${WORKER_HOST:-}"
CONTAINER="${CONTAINER:-dspark_vllm}"
OUT="${OUT:-}"

usage() {
  cat <<EOF
Usage: $0 --base-url URL --out DIR [--model NAME] [--worker-host IP] [--container NAME]

Runs: runtime_gate, math/json/stop canaries, correctness (if present),
staggered c16 (if present), C1 decode x5.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --worker-host) WORKER_HOST="$2"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

[[ -n "$OUT" ]] || { echo "--out required" >&2; exit 2; }
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
log() { echo "[repro $(date -u +%H:%M:%SZ)] $*"; }

log "OUT=$OUT BASE_URL=$BASE_URL MODEL=$MODEL"

{
  echo "base_url=$BASE_URL"
  echo "model=$MODEL"
  echo "utc=$(date -u --iso-8601=seconds)"
  docker inspect "$CONTAINER" --format 'image={{.Image}}' 2>/dev/null || true
} | tee "$OUT/identity.txt"

API="$BASE_URL"
if curl -sf --max-time 5 "${BASE_URL%/}/v1/models" >/dev/null 2>&1; then
  API="${BASE_URL%/}"
elif curl -sf --max-time 5 "${BASE_URL%/v1}/v1/models" >/dev/null 2>&1; then
  API="${BASE_URL%/v1}"
elif curl -sf --max-time 5 "$BASE_URL/v1/models" >/dev/null 2>&1; then
  API="$BASE_URL"
fi
# normalize: prefer origin without trailing /v1 for gate helpers that append /v1
API="${API%/v1}"
API="${API%/}"
log "API origin=$API"

GATE_ARGS=(
  --container "$CONTAINER"
  --expected-implementation regular
  --expected-strict
  --expected-cudagraph-mode FULL_DECODE_ONLY
  --expected-compilation-config '{"cudagraph_implementation":"regular","cudagraph_strict":true}'
  --base-url "$API"
  --model "$MODEL"
  --out "$OUT/runtime-gate.json"
)
if [[ -n "$WORKER_HOST" ]]; then
  GATE_ARGS+=(--worker-host "$WORKER_HOST")
fi
log "runtime_gate..."
python3 "$ROOT/scripts/runtime_gate.py" "${GATE_ARGS[@]}" 2>&1 | tee "$OUT/runtime-gate.log" || log "runtime_gate non-zero"

log "canaries..."
API="$API" MODEL="$MODEL" python3 - <<'PY' | tee "$OUT/canaries.json"
import json, os, urllib.request
API = os.environ["API"].rstrip("/")
MODEL = os.environ["MODEL"]

def chat(content, max_tokens=64):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"thinking": False},
    }).encode()
    req = urllib.request.Request(API + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    return (msg.get("content") or "").strip(), d["choices"][0].get("finish_reason")

math_c, mf = chat("What is 17*19? Reply with only the integer.")
json_c, jf = chat('Return ONLY valid JSON: {"ok": true, "n": 3}')
stop_c, sf = chat("Count from 1 to 5 as digits separated by spaces only.", max_tokens=32)
out = {
    "math": {"content": math_c, "finish": mf, "ok": math_c.strip() == "323"},
    "json": {"content": json_c, "finish": jf, "ok": '"ok"' in json_c and "true" in json_c},
    "stop": {"content": stop_c, "finish": sf, "ok": "1" in stop_c and "5" in stop_c},
}
out["all_ok"] = all(out[k]["ok"] for k in ("math", "json", "stop"))
print(json.dumps(out, indent=2))
PY

if [[ -f "$ROOT/benchmarks/correctness_test.py" ]]; then
  log "correctness_test..."
  python3 "$ROOT/benchmarks/correctness_test.py" "$API" 2>&1 | tee "$OUT/correctness.log" || true
fi
if [[ -f "$ROOT/benchmarks/staggered_bench.py" ]]; then
  log "staggered c16..."
  python3 "$ROOT/benchmarks/staggered_bench.py" "$API" 16 0.25 2>&1 | tee "$OUT/staggered.log" || true
fi

if [[ -f "$ROOT/scripts/benchmark_dspark.py" ]]; then
  log "C1 decode 2048 x5..."
  python3 "$ROOT/scripts/benchmark_dspark.py" \
    --base-url "$API" --model "$MODEL" --container-name "$CONTAINER" \
    --concurrency 1 --repeats 5 --warmup 1 --max-tokens 2048 \
    --output "$OUT/decode-c1.json" 2>&1 | tee "$OUT/decode-c1.log" || true
elif [[ -f "$ROOT/benchmarks/bench_concurrent.py" ]]; then
  log "bench_concurrent 1..."
  python3 "$ROOT/benchmarks/bench_concurrent.py" "$API" 1 2>&1 | tee "$OUT/bench_concurrent.log" || true
fi

API="$API" OUT="$OUT" python3 - <<'PY'
import json, os
from pathlib import Path
out = Path(os.environ["OUT"])
summary = {"out": str(out), "api": os.environ.get("API")}
rg = out / "runtime-gate.json"
if rg.exists():
    summary["runtime_gate"] = json.loads(rg.read_text()).get("status")
can = out / "canaries.json"
if can.exists():
    summary["canaries_all_ok"] = json.loads(can.read_text()).get("all_ok")
(out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
log "REPRO_SUITE_DONE $OUT"
echo "REPRO_SUITE_DONE out=$OUT"
