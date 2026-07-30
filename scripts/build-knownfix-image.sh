#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_IMAGE="${BASE_IMAGE:-dspark-r0b0tlab:production-v026-b12x-c1-eager-6a73a93}"
EXPECTED_PARENT="sha256:a58edeb8f09153b37b8660c6a441a89260d921eb64668a24f429023217659af1"
IMAGE="${IMAGE:-dspark-r0b0tlab:production-v026-b12x-knownfix}"
ATTEMPT_ID="${ATTEMPT_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${BUILD_EVIDENCE_DIR:-${HOME}/artifacts/dspark-v026/knownfix-build-${ATTEMPT_ID}}"
MANIFEST="${ROOT}/recipe/knownfix-manifest.json"
PATCH="${ROOT}/recipe/patches/vllm-v0.26.0-dspark-sm121.patch"
DOCKERFILE="${ROOT}/recipe/Dockerfile.production-knownfix"
STATUS_WRITTEN=0

finish() {
  local rc="$1"
  set +e
  date -u -Is >"${OUT}/ended-at.txt"
  printf '%s\n' "$rc" >"${OUT}/build.rc"
  if [[ "$rc" -eq 0 ]]; then
    date -u -Is >"${OUT}/PASS"
  else
    date -u -Is >"${OUT}/FAIL"
  fi
  STATUS_WRITTEN=1
  exit "$rc"
}
trap 'rc=$?; if [[ $STATUS_WRITTEN -eq 0 ]]; then finish "$rc"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$OUT"
date -u -Is >"${OUT}/started-at.txt"
printf '%s\n' "$ATTEMPT_ID" >"${OUT}/attempt-id.txt"

[[ "$(uname -m)" == "aarch64" ]] || { echo "native ARM64 host required" >&2; exit 1; }
[[ -f "$MANIFEST" && -f "$PATCH" && -f "$DOCKERFILE" ]] || {
  echo "known-fix inputs are incomplete" >&2
  exit 1
}
actual_parent="$(docker image inspect "$BASE_IMAGE" --format '{{.Id}}')"
[[ "$actual_parent" == "$EXPECTED_PARENT" ]] || {
  echo "parent mismatch: $actual_parent" >&2
  exit 1
}
[[ -z "$(git -C "$ROOT" status --porcelain)" ]] || {
  echo "refusing dirty known-fix build" >&2
  git -C "$ROOT" status --short >&2
  exit 1
}

revision="$(git -C "$ROOT" rev-parse HEAD)"
manifest_sha="$(sha256sum "$MANIFEST" | awk '{print $1}')"
patch_sha="$(sha256sum "$PATCH" | awk '{print $1}')"
integrated_commit="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["integrated_source_commit"])' "$MANIFEST")"
cat >"${OUT}/inputs.txt" <<EOF
attempt_id=${ATTEMPT_ID}
repository_revision=${revision}
base_image=${BASE_IMAGE}
base_image_id=${actual_parent}
integrated_vllm_commit=${integrated_commit}
manifest_sha256=${manifest_sha}
patch_sha256=${patch_sha}
image=${IMAGE}
EOF
sha256sum "$DOCKERFILE" "$MANIFEST" "$PATCH" >"${OUT}/input-sha256.txt"

set +e
docker buildx build \
  --progress=plain \
  --platform=linux/arm64 \
  --load \
  --tag "$IMAGE" \
  --file "$DOCKERFILE" \
  --build-arg "BASE_IMAGE=$BASE_IMAGE" \
  --build-arg "IMAGE_REVISION=$revision" \
  --build-arg "INTEGRATED_VLLM_COMMIT=$integrated_commit" \
  --build-arg "KNOWNFIX_MANIFEST_SHA256=$manifest_sha" \
  --build-arg "CUMULATIVE_PATCH_SHA256=$patch_sha" \
  --build-arg "EXPECTED_PARENT_IMAGE_ID=$EXPECTED_PARENT" \
  "$ROOT" 2>&1 | tee "${OUT}/build.log"
rc=${PIPESTATUS[0]}
set -e
[[ "$rc" -eq 0 ]] || finish "$rc"

docker image inspect "$IMAGE" >"${OUT}/image-inspect.json"
docker run --rm --entrypoint python3 "$IMAGE" -c '
import hashlib, importlib.metadata as m, json, pathlib, vllm
manifest=pathlib.Path("/opt/r0b0tlab/knownfix-manifest.json")
site=pathlib.Path("/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib")
libs=sorted(site.glob("libnccl.so.2*"))
assert m.version("vllm") == "0.26.0+dspark.sm121.2"
assert m.version("nvidia-nccl-cu13") == "2.30.4"
assert libs
actual=hashlib.sha256(libs[0].read_bytes()).hexdigest()
assert actual == "0bf24802ae809c796f216ec2a789c74e3dde8d31ac3c27aa068c8ef67e2436dc", actual
print(json.dumps({"vllm":vllm.__file__,"nccl":str(libs[0]),"nccl_sha256":actual,"manifest":json.loads(manifest.read_text())},sort_keys=True))
' >"${OUT}/runtime-source-audit.json"

docker run --rm --entrypoint sh "$IMAGE" -c \
  'readelf -n /usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2 | sed -n "/Build ID/p"' \
  >"${OUT}/nccl-build-id.txt"
grep -F '45ccc157' "${OUT}/nccl-build-id.txt" >/dev/null

finish 0
