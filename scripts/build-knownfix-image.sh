#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_IMAGE="${DSPARK_BASE_IMAGE:-dspark-r0b0tlab:production-v026-b12x-standard-6cbe169}"
EXPECTED_PARENT_ID="${DSPARK_EXPECTED_PARENT_ID:-sha256:f965f823be2f3ca64aa83e8ff4ce70d8f7118b8a249592ec57fb20f12482d876}"
OUTPUT_IMAGE="${1:-${DSPARK_OUTPUT_IMAGE:-dspark-r0b0tlab:production-v026-b12x-native-v10b}}"
DOCKERFILE="${ROOT}/recipe/Dockerfile.production-knownfix"
MANIFEST="${ROOT}/recipe/knownfix-manifest.json"
PATCH_FILE="${ROOT}/recipe/patches/vllm-v0.26.0-dspark-sm121.patch"
ARTIFACT_ROOT="${DSPARK_ARTIFACT_ROOT:-${HOME}/artifacts/dspark-v026}"

[[ -f "${DOCKERFILE}" && -f "${MANIFEST}" && -f "${PATCH_FILE}" ]] || {
  echo "required build input is missing" >&2
  exit 66
}
[[ -z "$(git -C "${ROOT}" status --porcelain)" ]] || {
  echo "wrapper repository must be clean before the immutable build" >&2
  git -C "${ROOT}" status --short >&2
  exit 70
}
if docker image inspect "${OUTPUT_IMAGE}" >/dev/null 2>&1; then
  echo "refusing to overwrite existing immutable image tag ${OUTPUT_IMAGE}" >&2
  exit 73
fi

SOURCE_REVISION="$(git -C "${ROOT}" rev-parse HEAD)"
SOURCE_EPOCH="$(git -C "${ROOT}" show -s --format=%ct HEAD)"
BUILD_UTC="$(date -u -d "@${SOURCE_EPOCH}" +%Y-%m-%dT%H:%M:%SZ)"
PARENT_ID="$(docker image inspect "${BASE_IMAGE}" --format '{{.Id}}')"
[[ "${PARENT_ID}" == "${EXPECTED_PARENT_ID}" ]] || {
  echo "base image ID mismatch: ${PARENT_ID}" >&2
  exit 65
}
[[ "$(docker image inspect "${BASE_IMAGE}" --format '{{.Architecture}}')" == "arm64" ]] || {
  echo "base image is not arm64" >&2
  exit 65
}

readarray -t MANIFEST_VALUES < <(python3 - "${ROOT}" "${MANIFEST}" "${PATCH_FILE}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve(strict=True)
manifest_path = Path(sys.argv[2]).resolve(strict=True)
patch_path = Path(sys.argv[3]).resolve(strict=True)
payload = json.loads(manifest_path.read_text())
expected = {
    "schema_version": 2,
    "materializer_version": "2",
    "overlay_version": "native-cudagraph-v1",
    "upstream_commit": "568afb3a13806beb53bb2e6bd518269357b237c0",
    "existing_parent_commit": "851227a38976da600e1206663bf79d3e7e6e12f3",
}
for key, value in expected.items():
    if payload.get(key) != value:
        raise SystemExit(f"manifest {key} mismatch: {payload.get(key)!r}")

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

for entry in payload.get("overlay_files", []):
    relative = entry["path"]
    path = root / "recipe" / "knownfix-overlay" / relative
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"unsafe/missing overlay file: {relative}")
    if digest(path) != entry["sha256"] or path.stat().st_size != entry["bytes"]:
        raise SystemExit(f"overlay identity mismatch: {relative}")
patch = payload.get("cumulative_patch", {})
if patch.get("path") != "recipe/patches/vllm-v0.26.0-dspark-sm121.patch":
    raise SystemExit("manifest patch path mismatch")
if digest(patch_path) != patch.get("sha256") or patch_path.stat().st_size != patch.get("bytes"):
    raise SystemExit("manifest patch identity mismatch")
print(payload["integrated_source_commit"])
print(payload["cumulative_patch"]["sha256"])
print(digest(manifest_path))
print(payload["overlay_version"])
print(payload["materializer_version"])
PY
)
INTEGRATED_VLLM_COMMIT="${MANIFEST_VALUES[0]}"
PATCH_SHA256="${MANIFEST_VALUES[1]}"
MANIFEST_SHA256="${MANIFEST_VALUES[2]}"
OVERLAY_VERSION="${MANIFEST_VALUES[3]}"
MATERIALIZER_VERSION="${MANIFEST_VALUES[4]}"

export DOCKER_BUILDKIT=1
SOURCE_DATE_EPOCH="${SOURCE_EPOCH}" docker build \
  --pull=false \
  --no-cache \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  --build-arg "SOURCE_REVISION=${SOURCE_REVISION}" \
  --build-arg "BUILD_UTC=${BUILD_UTC}" \
  --build-arg "PARENT_IMAGE_ID=${PARENT_ID}" \
  --build-arg "INTEGRATED_VLLM_COMMIT=${INTEGRATED_VLLM_COMMIT}" \
  --build-arg "PATCH_SHA256=${PATCH_SHA256}" \
  --build-arg "MANIFEST_SHA256=${MANIFEST_SHA256}" \
  --build-arg "OVERLAY_VERSION=${OVERLAY_VERSION}" \
  --build-arg "MATERIALIZER_VERSION=${MATERIALIZER_VERSION}" \
  -f "${DOCKERFILE}" \
  -t "${OUTPUT_IMAGE}" \
  "${ROOT}"

IMAGE_ID="$(docker image inspect "${OUTPUT_IMAGE}" --format '{{.Id}}')"
python3 - "${BASE_IMAGE}" "${OUTPUT_IMAGE}" "${SOURCE_REVISION}" \
  "${PARENT_ID}" "${INTEGRATED_VLLM_COMMIT}" "${PATCH_SHA256}" \
  "${MANIFEST_SHA256}" <<'PY'
import json
import subprocess
import sys

base, child, source, parent_id, integrated, patch_sha, manifest_sha = sys.argv[1:]
def inspect(image: str) -> dict:
    return json.loads(subprocess.check_output(["docker", "image", "inspect", image]))[0]
parent = inspect(base)
image = inspect(child)
if image["Architecture"] != "arm64":
    raise SystemExit("child image is not arm64")
parent_layers = parent["RootFS"]["Layers"]
child_layers = image["RootFS"]["Layers"]
if child_layers[: len(parent_layers)] != parent_layers:
    raise SystemExit("child RootFS does not preserve the exact parent prefix")
if len(child_layers) <= len(parent_layers):
    raise SystemExit("child image added no release layers")
labels = image["Config"].get("Labels") or {}
expected = {
    "org.opencontainers.image.revision": source,
    "org.opencontainers.image.base.digest": parent_id,
    "io.r0b0tlab.vllm.integrated.commit": integrated,
    "io.r0b0tlab.vllm.upstream.commit": "568afb3a13806beb53bb2e6bd518269357b237c0",
    "io.r0b0tlab.vllm.package.version": "0.26.0+dspark.sm121.3",
    "io.r0b0tlab.overlay.version": "native-cudagraph-v1",
    "io.r0b0tlab.overlay.materializer.version": "2",
    "io.r0b0tlab.overlay.patch.sha256": patch_sha,
    "io.r0b0tlab.overlay.manifest.sha256": manifest_sha,
    "io.r0b0tlab.cudagraph.selector": "native-v1",
    "io.r0b0tlab.cudagraph.production": "regular",
    "io.r0b0tlab.model.revision": "9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
    "io.r0b0tlab.kv-cache.dtype": "nvfp4_ds_mla",
    "io.r0b0tlab.moe.backend": "flashinfer-b12x",
    "io.r0b0tlab.speculative.method": "dspark",
    "io.r0b0tlab.speculative.tokens": "6",
    "io.r0b0tlab.parallel.tensor": "2",
}
mismatch = {k: (v, labels.get(k)) for k, v in expected.items() if labels.get(k) != v}
if mismatch:
    raise SystemExit(f"child image label mismatch: {mismatch}")
print(f"ROOTFS_PREFIX_PASS parent_layers={len(parent_layers)} child_layers={len(child_layers)}")
print("OCI_LABELS_PASS")
PY

docker run --rm --gpus all --entrypoint /usr/bin/python3 "${IMAGE_ID}" \
  /usr/local/share/dspark/preflight_capabilities.py \
  --expected-vllm-version 0.26.0+dspark.sm121.3 \
  --expected-selector regular \
  --expected-strict 1

RUNTIME_AUDIT_MANIFEST="${ROOT}/recipe/runtime-manifest.vllm-sm121.3.json"
[[ "$(sha256sum "${RUNTIME_AUDIT_MANIFEST}" | cut -d' ' -f1)" == \
  "d175528e7d776331b017b1d0e8d9af9ce877e1181194e73fd71d2122fe63191e" ]]
docker run --rm --gpus all \
  -v "${RUNTIME_AUDIT_MANIFEST}:/opt/r0b0tlab/runtime-manifest.json:ro" \
  "${IMAGE_ID}" audit

mkdir -p "${ARTIFACT_ROOT}"
RECEIPT="${ARTIFACT_ROOT}/native-v10-build-${SOURCE_REVISION}.json"
python3 - "${RECEIPT}" "${OUTPUT_IMAGE}" "${IMAGE_ID}" "${PARENT_ID}" \
  "${SOURCE_REVISION}" "${INTEGRATED_VLLM_COMMIT}" "${PATCH_SHA256}" \
  "${MANIFEST_SHA256}" "${BUILD_UTC}" <<'PY'
import json
import os
from pathlib import Path
import tempfile
import sys
path = Path(sys.argv[1])
payload = {
    "schema_version": 1,
    "image_tag": sys.argv[2],
    "image_id": sys.argv[3],
    "parent_image_id": sys.argv[4],
    "source_revision": sys.argv[5],
    "integrated_vllm_commit": sys.argv[6],
    "patch_sha256": sys.argv[7],
    "manifest_sha256": sys.argv[8],
    "build_utc": sys.argv[9],
    "status": "POST_BUILD_AUDIT_PASS",
}
path.parent.mkdir(parents=True, exist_ok=True)
fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
with os.fdopen(fd, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())
os.replace(temporary, path)
print(json.dumps(payload, indent=2, sort_keys=True))
PY

printf 'BUILD_ONCE_PASS image=%s id=%s receipt=%s\n' "${OUTPUT_IMAGE}" "${IMAGE_ID}" "${RECEIPT}"
