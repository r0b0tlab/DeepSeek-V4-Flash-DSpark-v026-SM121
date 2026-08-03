#!/usr/bin/env bash
# Option-2 pubsuite: long-1m NIAH (optional wait) → production systems rc2 → repro → pack.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
HEAD_IP="${HEAD_IP:-192.168.0.1}"
WORKER_IP="${WORKER_IP:-192.168.0.2}"
OUT=""
MODEL="${MODEL:-deepseek-v4-flash-dspark}"
TOK="${TOK:-}"
R0B0BENCH_ROOT="${R0B0BENCH_ROOT:-}"
BFCL_SCRIPTS="${BFCL_SCRIPTS:-}"
SKIP_NIAH_WAIT=0
NIAH_ONLY=0
PORT="${PORT:-8888}"

usage() {
  cat <<EOF
Usage: $0 --out DIR [options]

Options:
  --head IP --worker IP
  --model NAME
  --tokenizer PATH          HF dir or tokenizer.json
  --r0b0bench-root PATH     r0b0bench checkout with venv
  --bfcl-scripts PATH       DSV4 BFCL registry scripts dir
  --skip-niah-wait          do not wait for an external NIAH job
  --run-niah                after long-1m launch, run NIAH in this script
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --head) HEAD_IP="$2"; shift 2 ;;
    --worker) WORKER_IP="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --tokenizer) TOK="$2"; shift 2 ;;
    --r0b0bench-root) R0B0BENCH_ROOT="$2"; shift 2 ;;
    --bfcl-scripts) BFCL_SCRIPTS="$2"; shift 2 ;;
    --skip-niah-wait) SKIP_NIAH_WAIT=1; shift ;;
    --run-niah) NIAH_ONLY=0; RUN_NIAH=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown: $1" >&2; usage; exit 2 ;;
  esac
done

RUN_NIAH="${RUN_NIAH:-0}"
[[ -n "$OUT" ]] || { echo "--out required" >&2; exit 2; }
mkdir -p "$OUT"/{logs,repro,r0b0bench,niah,publish}
OUT="$(cd "$OUT" && pwd)"
BASE="http://${HEAD_IP}:${PORT}"
log() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$OUT/logs/orchestrator.log"; }

export MASTER_ADDR="$HEAD_IP"
export WORKER_HOST="$WORKER_IP"
export RUNTIME_AUDIT_MANIFEST="${RUNTIME_AUDIT_MANIFEST:-$ROOT_DIR/recipe/runtime-manifest.vllm-sm121.3.json}"
export DSPARK_RUNTIME_AUDIT_MANIFEST="$RUNTIME_AUDIT_MANIFEST"

wait_api() {
  for i in $(seq 1 "${1:-100}"); do
    curl -sf --max-time 3 "$BASE/v1/models" >/dev/null && { log API_READY; return 0; }
    sleep 15
  done
  log API_TIMEOUT; return 1
}

launch_profile() {
  local prof="$1"
  log "launch profile=$prof"
  docker rm -f dspark_vllm >/dev/null 2>&1 || true
  ssh "$WORKER_IP" "docker rm -f dspark_vllm" >/dev/null 2>&1 || true
  set -a
  # shellcheck disable=SC1090
  source "$ROOT_DIR/profiles/$prof"
  set +a
  export RUNTIME_AUDIT_MANIFEST DSPARK_RUNTIME_AUDIT_MANIFEST
  # force recipe manifest absolute
  export RUNTIME_AUDIT_MANIFEST="$(readlink -f "$RUNTIME_AUDIT_MANIFEST" 2>/dev/null || echo "$RUNTIME_AUDIT_MANIFEST")"
  export DSPARK_RUNTIME_AUDIT_MANIFEST="$RUNTIME_AUDIT_MANIFEST"
  unset DSPARK_COMPILATION_CONFIG_JSON || true
  export VLLM_ENGINE_ITERATION_TIMEOUT_S="${VLLM_ENGINE_ITERATION_TIMEOUT_S:-3600}"
  export VLLM_RPC_TIMEOUT="${VLLM_RPC_TIMEOUT:-3600}"
  "$ROOT_DIR/scripts/run-dspark-dual-gb10.sh" 2>&1 | tee "$OUT/logs/launch-${prof}.log"
  wait_api 100
}

if [[ "$SKIP_NIAH_WAIT" != "1" ]]; then
  log "If an external long-1m NIAH is running, wait until its python exits..."
  # best-effort: wait up to ~12h polling
  for i in $(seq 1 720); do
    if ! pgrep -f 'run_niah_1m.py|run-niah-max-context.py' >/dev/null 2>&1; then
      break
    fi
    sleep 60
  done
fi

if [[ "$RUN_NIAH" == "1" ]]; then
  [[ -n "$TOK" ]] || { echo "--tokenizer required with --run-niah" >&2; exit 2; }
  launch_profile dspark-r0b0tlab-1m.env
  log "running max-context NIAH..."
  python3 "$ROOT_DIR/scripts/run-niah-max-context.py" \
    --base-url "$BASE" --model "$MODEL" --tokenizer "$TOK" \
    --timeout-s 43200 --out "$OUT/niah" 2>&1 | tee "$OUT/logs/niah.log" || true
fi

# Production systems
launch_profile dspark-r0b0tlab-production.env

log "repro suite..."
"$ROOT_DIR/scripts/run-repro-suite.sh" \
  --base-url "$BASE" --model "$MODEL" --worker-host "$WORKER_IP" \
  --out "$OUT/repro" 2>&1 | tee "$OUT/logs/repro.log" || true

if [[ -n "$R0B0BENCH_ROOT" && -x "$R0B0BENCH_ROOT/venv/bin/r0b0bench" ]]; then
  log "r0b0bench systems rc2..."
  export R0B0BENCH_AQUILA_SCRIPTS="${BFCL_SCRIPTS:-}"
  export R0B0BENCH_BFCL_PYTHON="${R0B0BENCH_BFCL_PYTHON:-$R0B0BENCH_ROOT/venv/bin/python}"
  export BFCL_NUM_THREADS="${BFCL_NUM_THREADS:-4}"
  export BFCL_HTTP_TIMEOUT="${BFCL_HTTP_TIMEOUT:-3600}"
  export BFCL_MAX_TOKENS="${BFCL_MAX_TOKENS:-8192}"
  (
    cd "$R0B0BENCH_ROOT"
    ./venv/bin/r0b0bench doctor --base-url "$BASE/v1" --model "$MODEL" | tee "$OUT/r0b0bench/doctor.log"
    ./venv/bin/r0b0bench run \
      --profile systems \
      --base-url "$BASE/v1" \
      --model "$MODEL" \
      --tokenizer "${TOK:-}" \
      --output "$OUT/r0b0bench/out" \
      --only canary,bfcl_mt,bfcl_ast,latency,concurrency,throughput \
      --timeout 3600
  ) 2>&1 | tee "$OUT/r0b0bench/run.log" || true
else
  log "r0b0bench skipped (set --r0b0bench-root)"
fi

log "assemble pack..."
python3 - <<PY
import json
from pathlib import Path
from datetime import datetime, timezone
root = Path("$OUT")
pack = {
  "schema_version": 1,
  "suite": "option2-systems-repro-niah",
  "generated_utc": datetime.now(timezone.utc).isoformat(),
  "root": str(root),
  "identity": {
    "image": "dspark-r0b0tlab:production-v026-b12x-native-v11",
    "image_id": "sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b",
    "package": "0.26.0+dspark.sm121.3",
  },
  "paths": {
    "repro": str(root / "repro"),
    "r0b0bench": str(root / "r0b0bench"),
    "niah": str(root / "niah"),
  },
}
(root / "publish" / "OPTION2_PACK.json").write_text(json.dumps(pack, indent=2) + "\n")
md = [
  "# Option-2 pack",
  "",
  f"Root: \`{root}\`",
  f"Generated: {pack['generated_utc']}",
  "",
  "## Identity",
  f"- {pack['identity']['image_id']}",
  "",
  "## Artifacts",
  f"- repro: \`{root/'repro'}\`",
  f"- r0b0bench: \`{root/'r0b0bench'}\`",
  f"- niah: \`{root/'niah'}\`",
  "",
  "See AGENTS.md for interpretation rules.",
]
(root / "publish" / "OPTION2_PACK.md").write_text("\n".join(md) + "\n")
print("wrote", root / "publish" / "OPTION2_PACK.md")
PY

log "OPTION2_COMPLETE out=$OUT"
echo "OPTION2_COMPLETE out=$OUT"
