#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_SOURCE_TREE="${VLLM_SOURCE_TREE:-${ROOT}/../vllm-v026-native-cudagraph}"
UPSTREAM_COMMIT=568afb3a13806beb53bb2e6bd518269357b237c0
PARENT_COMMIT=851227a38976da600e1206663bf79d3e7e6e12f3
cd "${ROOT}"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

section() {
  printf '\n== %s ==\n' "$*"
}

section "shell syntax"
for path in scripts/*.sh; do
  bash -n "${path}"
done

section "python compile"
PYTHONDONTWRITEBYTECODE=1 python3 -m py_compile scripts/*.py tests/*.py benchmarks/*.py

section "ruff"
uvx ruff check --select E,F,I --ignore E501 \
  scripts/materialize_knownfix.py \
  scripts/preflight_capabilities.py \
  scripts/runtime_gate.py \
  scripts/update_vllm_local_version.py \
  scripts/verify_model_checkpoint.py \
  tests/test_native_cudagraph_contract.py

section "native CUDA-graph contracts"
PYTHONDONTWRITEBYTECODE=1 python3 tests/test_native_cudagraph_contract.py

section "required release surfaces"
required_files=(
  README.md
  docs/CONTAINER_REPRODUCIBILITY.md
  docs/DSPARK_R0B0TLAB_1M.md
  scripts/build-knownfix-image.sh
  scripts/dspark-native-entrypoint.sh
  scripts/materialize_knownfix.py
  scripts/preflight_capabilities.py
  scripts/run-dspark-dual-gb10.sh
  scripts/runtime_gate.py
  scripts/update_vllm_local_version.py
  scripts/verify_model_checkpoint.py
  recipe/Dockerfile.production-knownfix
  recipe/audit/vllm-v0.26.0.lock.json
  recipe/knownfix-manifest.json
  recipe/runtime-manifest.vllm-sm121.3.json
  recipe/patches/vllm-v0.26.0-dspark-sm121.patch
  profiles/dspark-r0b0tlab-production.env
  profiles/dspark-r0b0tlab-breakable-ab.env
  profiles/dspark-r0b0tlab-c1-300k-knownfix.env
  profiles/dspark-r0b0tlab-eager-diagnostic.env
  profiles/dspark-r0b0tlab-1m.env
  profiles/dspark-r0b0tlab-throughput-candidate.env
  profiles/dspark-r0b0tlab-interactivity-candidate.env
  profiles/dspark-r0b0tlab-o3-candidate.env
)
for path in "${required_files[@]}"; do
  [[ -f "${path}" ]] || fail "missing required release file: ${path}"
done
[[ "$(sha256sum recipe/runtime-manifest.vllm-sm121.3.json | cut -d' ' -f1)" == \
  "c555d3f0fd12ab5afd0335fb8f57cee9eabf90a901e83ac2592dbbd575546fa4" ]]

section "profile invariants"
python3 - <<'PY'
from pathlib import Path

def read(path: str) -> dict[str, str]:
    result = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            result[key] = value
    return result

production = read("profiles/dspark-r0b0tlab-production.env")
breakable = read("profiles/dspark-r0b0tlab-breakable-ab.env")
required = {
    "DSPARK_RUNTIME_LANE": "native-v026",
    "DSPARK_QUALIFICATION_MODE": "production",
    "EXPECTED_MODEL_REVISION": "9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
    "EXPECTED_VLLM_VERSION": "0.26.0+dspark.sm121.3",
    "EXPECTED_IMAGE_SOURCE_REVISION": "cdebd26d7de8227b5d19a8775ca1c5fca21ed733",
    "EXPECTED_RUNTIME_AUDIT_MANIFEST_SHA256": "c555d3f0fd12ab5afd0335fb8f57cee9eabf90a901e83ac2592dbbd575546fa4",
    "KV_CACHE_DTYPE": "nvfp4_ds_mla",
    "MAX_MODEL_LEN": "327680",
    "MAX_NUM_SEQS": "16",
    "MAX_NUM_BATCHED_TOKENS": "16384",
    "GPU_MEMORY_UTILIZATION": "0.835",
    "KV_CACHE_MEMORY_BYTES": "15998753178",
    "MTP_NUM_TOKENS": "6",
    "MOE_BACKEND": "flashinfer_b12x",
    "OPTIMIZATION_LEVEL": "2",
    "PERFORMANCE_MODE": "balanced",
    "ENABLE_FLASHINFER_AUTOTUNE": "1",
    "ENFORCE_EAGER": "0",
    "CUDAGRAPH_IMPLEMENTATION": "regular",
    "CUDAGRAPH_STRICT": "1",
    "VLLM_DSV4_ENABLE_MULTI_STREAM": "0",
}
for key, value in required.items():
    if production.get(key) != value:
        raise SystemExit(f"production {key}: expected {value!r}, got {production.get(key)!r}")
regular_without = dict(production)
breakable_without = dict(breakable)
regular_without.pop("CUDAGRAPH_IMPLEMENTATION")
breakable_without.pop("CUDAGRAPH_IMPLEMENTATION")
if breakable.get("CUDAGRAPH_IMPLEMENTATION") != "breakable" or regular_without != breakable_without:
    raise SystemExit("breakable A/B profile differs from production by more than selector")
for path in Path("profiles").glob("*.env"):
    text = path.read_text()
    if "VLLM_USE_BREAKABLE_CUDAGRAPH" in text:
        raise SystemExit(f"legacy selector present in normal profile: {path}")
    if read(path).get("VLLM_DSV4_ENABLE_MULTI_STREAM") != "0":
        raise SystemExit(f"compile-safe DSV4 stream policy missing: {path}")
print("PROFILE_INVARIANTS_PASS")
PY

section "manifest and overlay identity"
python3 - <<'PY'
import hashlib
import json
from pathlib import Path
manifest = json.loads(Path("recipe/knownfix-manifest.json").read_text())
expected = {
    "schema_version": 2,
    "materializer_version": "2",
    "overlay_version": "native-cudagraph-v1",
    "upstream_commit": "568afb3a13806beb53bb2e6bd518269357b237c0",
    "existing_parent_commit": "851227a38976da600e1206663bf79d3e7e6e12f3",
}
for key, value in expected.items():
    if manifest.get(key) != value:
        raise SystemExit(f"manifest {key} mismatch")
for entry in manifest["overlay_files"]:
    path = Path("recipe/knownfix-overlay") / entry["path"]
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"unsafe/missing overlay file: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry["sha256"] or path.stat().st_size != entry["bytes"]:
        raise SystemExit(f"overlay identity mismatch: {path}")
patch = Path(manifest["cumulative_patch"]["path"])
if hashlib.sha256(patch.read_bytes()).hexdigest() != manifest["cumulative_patch"]["sha256"]:
    raise SystemExit("cumulative patch hash mismatch")
print("MANIFEST_OVERLAY_IDENTITY_PASS")
PY

section "deterministic rematerialization"
[[ -d "${VLLM_SOURCE_TREE}/.git" || -f "${VLLM_SOURCE_TREE}/.git" ]] || fail "vLLM source tree missing: ${VLLM_SOURCE_TREE}"
[[ -z "$(git -C "${VLLM_SOURCE_TREE}" status --porcelain)" ]] || fail "vLLM source tree is dirty"
temporary="$(mktemp -d)"
trap 'rm -rf "${temporary}"' EXIT
python3 scripts/materialize_knownfix.py \
  --source "${VLLM_SOURCE_TREE}" \
  --upstream "${UPSTREAM_COMMIT}" \
  --parent "${PARENT_COMMIT}" \
  --overlay "${temporary}/knownfix-overlay" \
  --manifest "${temporary}/knownfix-manifest.json" \
  --patch "${temporary}/vllm-v0.26.0-dspark-sm121.patch" \
  >/dev/null
diff -ru recipe/knownfix-overlay "${temporary}/knownfix-overlay"
cmp -s recipe/knownfix-manifest.json "${temporary}/knownfix-manifest.json" || fail "manifest is not deterministic"
cmp -s recipe/patches/vllm-v0.26.0-dspark-sm121.patch "${temporary}/vllm-v0.26.0-dspark-sm121.patch" || fail "patch is not deterministic"

temporary_worktree="${temporary}/upstream-worktree"
git -C "${VLLM_SOURCE_TREE}" worktree add --detach "${temporary_worktree}" "${UPSTREAM_COMMIT}" >/dev/null
trap 'git -C "${VLLM_SOURCE_TREE}" worktree remove --force "${temporary_worktree}" >/dev/null 2>&1 || true; rm -rf "${temporary}"' EXIT
git -C "${temporary_worktree}" apply --check "${ROOT}/recipe/patches/vllm-v0.26.0-dspark-sm121.patch"
git -C "${VLLM_SOURCE_TREE}" worktree remove --force "${temporary_worktree}" >/dev/null
trap 'rm -rf "${temporary}"' EXIT
printf 'DETERMINISTIC_REMATERIALIZATION_PASS\n'

section "wrapper whitespace and generated patch structure"
git diff --check -- . ':(exclude)recipe/patches/*.patch'

section "public safety"
python3 scripts/public_safety_scan.py .

section "canonical green"
echo "NATIVE_CUDAGRAPH_WRAPPER_CI_PASS"
