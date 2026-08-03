#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE="${DSPARK_VLLM_IMAGE:-dspark-r0b0tlab:production-v026-b12x-native-v7}"
NAME="${NAME:-dspark_vllm}"
MODEL_DIR="${DSPARK_MODEL_DIR:-${HOME}/models/llm/dspark/deepseek-ai/DeepSeek-V4-Flash-0731/hf}"
HEAD_MODEL_DIR="${DSPARK_HEAD_MODEL_DIR:-${MODEL_DIR}}"
WORKER_MODEL_DIR="${DSPARK_WORKER_MODEL_DIR:-${MODEL_DIR}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4-flash-dspark}"
HEAD_IP="${MASTER_ADDR:-192.168.0.1}"
WORKER_IP="${WORKER_HOST:-192.168.0.2}"
MASTER_PORT="${MASTER_PORT:-25000}"
PORT="${PORT:-8888}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-327680}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.835}"
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-15998753178}"
SPEC_TOKENS="${MTP_NUM_TOKENS:-6}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-nvfp4_ds_mla}"
MOE_BACKEND="${MOE_BACKEND:-flashinfer_b12x}"
RUNTIME_LANE="${DSPARK_RUNTIME_LANE:-native-v026}"
QUALIFICATION_MODE="${DSPARK_QUALIFICATION_MODE:-production}"
OPTIMIZATION_LEVEL="${OPTIMIZATION_LEVEL:-2}"
PERFORMANCE_MODE="${PERFORMANCE_MODE:-balanced}"
VLLM_USE_AOT_COMPILE="${VLLM_USE_AOT_COMPILE:-0}"
VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
VLLM_DSV4_ENABLE_MULTI_STREAM="${VLLM_DSV4_ENABLE_MULTI_STREAM:-0}"
ENABLE_FLASHINFER_AUTOTUNE="${ENABLE_FLASHINFER_AUTOTUNE:-1}"
JIT_MONITOR_MODE="${JIT_MONITOR_MODE:-error}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
CUDAGRAPH_IMPLEMENTATION="${CUDAGRAPH_IMPLEMENTATION:-regular}"
CUDAGRAPH_STRICT="${CUDAGRAPH_STRICT:-1}"
ALLOW_EXPERIMENTAL_PROFILE="${ALLOW_EXPERIMENTAL_PROFILE:-0}"
FLASHINFER_CACHE_DEFAULT="${FLASHINFER_CACHE:-${HOME}/.cache/dspark-v026-flashinfer-topk256}"
HEAD_FLASHINFER_CACHE="${DSPARK_HEAD_FLASHINFER_CACHE:-${FLASHINFER_CACHE_DEFAULT}}"
WORKER_FLASHINFER_CACHE="${DSPARK_WORKER_FLASHINFER_CACHE:-${FLASHINFER_CACHE_DEFAULT}}"
EXPECTED_MODEL_REVISION="${EXPECTED_MODEL_REVISION:-9e165c30e2704aec5d9d593cce3eebd58bbef1cb}"
EXPECTED_INTEGRATED_VLLM_COMMIT="${EXPECTED_INTEGRATED_VLLM_COMMIT:-b899967182939e55303b3158e1cc88f51990a2b4}"
EXPECTED_VLLM_VERSION="${EXPECTED_VLLM_VERSION:-0.26.0+dspark.sm121.3}"
EXPECTED_IMAGE_SOURCE_REVISION="${EXPECTED_IMAGE_SOURCE_REVISION:-e80639acccdecd2a2350ea05e685171ca38089b2}"
RUNTIME_AUDIT_MANIFEST="${DSPARK_RUNTIME_AUDIT_MANIFEST:-${RUNTIME_AUDIT_MANIFEST:-${REPO_ROOT}/recipe/runtime-manifest.vllm-sm121.3.json}}"
# profiles may pass a repo-relative path
if [[ "${RUNTIME_AUDIT_MANIFEST}" != /* ]]; then
  RUNTIME_AUDIT_MANIFEST="$(cd "${REPO_ROOT}" && readlink -f "${RUNTIME_AUDIT_MANIFEST}")"
fi
WORKER_RUNTIME_AUDIT_MANIFEST="${DSPARK_WORKER_RUNTIME_AUDIT_MANIFEST:-${HOME}/.cache/dspark-v026/runtime-manifest.vllm-sm121.3.json}"
EXPECTED_RUNTIME_AUDIT_MANIFEST_SHA256="${EXPECTED_RUNTIME_AUDIT_MANIFEST_SHA256:-f6777b31e8c8977361d629ca99c37a199d3b52b9abc134f1de624eb202f083a9}"
MEMAVAILABLE_FLOOR_KIB="${MEMAVAILABLE_FLOOR_KIB:-8388608}"
HEAD_ETH_IF="${HEAD_ETH_IF:-enp1s0f0np0}"
WORKER_ETH_IF="${WORKER_ETH_IF:-enp1s0f1np1}"
HEAD_IB_HCA="${HEAD_IB_HCA:-rocep1s0f0}"
WORKER_IB_HCA="${WORKER_IB_HCA:-rocep1s0f1}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
V026_SERVER_ARGS=""
EAGER_SERVER_ARG=""
COMPILATION_CONFIG_JSON=""

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

[[ "${RUNTIME_LANE}" == "native-v026" ]] || fail "only DSPARK_RUNTIME_LANE=native-v026 is supported"
[[ "${KV_CACHE_DTYPE}" == "nvfp4_ds_mla" ]] || fail "KV_CACHE_DTYPE must remain nvfp4_ds_mla"
[[ "${MOE_BACKEND}" == "flashinfer_b12x" ]] || fail "MOE_BACKEND must remain flashinfer_b12x"
[[ "${SPEC_TOKENS}" == "6" ]] || fail "MTP_NUM_TOKENS must remain K=6"
[[ "${OPTIMIZATION_LEVEL}" =~ ^(2|3)$ ]] || fail "OPTIMIZATION_LEVEL must be 2 or 3"
[[ "${PERFORMANCE_MODE}" =~ ^(balanced|throughput|interactivity)$ ]] \
  || fail "PERFORMANCE_MODE must be balanced, throughput, or interactivity"
[[ "${VLLM_USE_AOT_COMPILE}" == "0" ]] \
  || fail "VLLM_USE_AOT_COMPILE must remain 0 for DeepSeek-V4 auxiliary CUDA streams"
[[ "${VLLM_DISABLE_COMPILE_CACHE}" == "1" ]] \
  || fail "VLLM_DISABLE_COMPILE_CACHE must remain 1 because CUDA Event objects are not serializable"
[[ "${VLLM_DSV4_ENABLE_MULTI_STREAM}" == "0" ]] \
  || fail "VLLM_DSV4_ENABLE_MULTI_STREAM must remain 0 until overlap has a native custom-op boundary"
[[ "${ENABLE_FLASHINFER_AUTOTUNE}" == "1" ]] || fail "FlashInfer autotuning must remain enabled"
[[ "${JIT_MONITOR_MODE}" =~ ^(warn|error)$ ]] || fail "JIT_MONITOR_MODE must be warn or error"
[[ "${ENFORCE_EAGER}" =~ ^[01]$ ]] || fail "ENFORCE_EAGER must be 0 or 1"
[[ "${CUDAGRAPH_IMPLEMENTATION}" =~ ^(regular|breakable)$ ]] || fail "CUDAGRAPH_IMPLEMENTATION must be regular or breakable"
[[ "${CUDAGRAPH_STRICT}" =~ ^[01]$ ]] || fail "CUDAGRAPH_STRICT must be 0 or 1"
[[ "${ALLOW_EXPERIMENTAL_PROFILE}" =~ ^[01]$ ]] || fail "ALLOW_EXPERIMENTAL_PROFILE must be 0 or 1"
# Production concurrency profile pins memory; long-1m may raise util and auto-size KV for max context.
if [[ "${QUALIFICATION_MODE}" == "long-1m" ]]; then
  [[ "${GPU_MEMORY_UTILIZATION}" =~ ^0\.(8[5-9]|9[0-5])$ ]] \
    || fail "long-1m GPU_MEMORY_UTILIZATION must be 0.85-0.95 (got ${GPU_MEMORY_UTILIZATION})"
  if [[ "${KV_CACHE_MEMORY_BYTES}" != "auto" && "${KV_CACHE_MEMORY_BYTES}" != "0" ]]; then
    [[ "${KV_CACHE_MEMORY_BYTES}" =~ ^[0-9]+$ ]] || fail "long-1m KV_CACHE_MEMORY_BYTES must be auto|0|integer bytes"
  fi
else
  [[ "${GPU_MEMORY_UTILIZATION}" == "0.835" ]] || fail "GPU_MEMORY_UTILIZATION must remain 0.835"
  [[ "${KV_CACHE_MEMORY_BYTES}" == "15998753178" ]] || fail "KV_CACHE_MEMORY_BYTES must remain 15998753178"
fi

for cache_path in "${HEAD_FLASHINFER_CACHE}" "${WORKER_FLASHINFER_CACHE}"; do
  [[ "${cache_path}" == /* ]] || fail "FlashInfer cache paths must be absolute: ${cache_path}"
done
[[ "${RUNTIME_AUDIT_MANIFEST}" == /* ]] || fail "runtime audit manifest path must be absolute"
[[ "${WORKER_RUNTIME_AUDIT_MANIFEST}" == /* ]] || fail "worker runtime audit manifest path must be absolute"
[[ -f "${RUNTIME_AUDIT_MANIFEST}" ]] || fail "runtime audit manifest not found: ${RUNTIME_AUDIT_MANIFEST}"
[[ "$(sha256sum "${RUNTIME_AUDIT_MANIFEST}" | cut -d' ' -f1)" == "${EXPECTED_RUNTIME_AUDIT_MANIFEST_SHA256}" ]] \
  || fail "runtime audit manifest checksum mismatch"

case "${QUALIFICATION_MODE}" in
  production)
    required_max_model_len=327680
    required_max_num_seqs=16
    required_max_num_batched_tokens=16384
    required_enforce_eager=0
    required_strict=1
    ;;
  breakable-ab)
    required_max_model_len=327680
    required_max_num_seqs=16
    required_max_num_batched_tokens=16384
    required_enforce_eager=0
    required_strict=1
    [[ "${CUDAGRAPH_IMPLEMENTATION}" == "breakable" ]] || fail "breakable-ab requires breakable selector"
    ;;
  c1-300k-knownfix)
    required_max_model_len=327680
    required_max_num_seqs=1
    required_max_num_batched_tokens=8192
    required_enforce_eager=0
    required_strict=1
    [[ "${CUDAGRAPH_IMPLEMENTATION}" == "regular" ]] || fail "C1 300K qualification requires regular graphs"
    ;;
  long-1m)
    required_max_model_len=1048576
    required_max_num_seqs=1
    required_max_num_batched_tokens=8192
    required_enforce_eager=0
    required_strict=1
    [[ "${CUDAGRAPH_IMPLEMENTATION}" == "regular" ]] || fail "1M qualification requires regular graphs"
    ;;
  eager-diagnostic)
    required_max_model_len=327680
    required_max_num_seqs=1
    required_max_num_batched_tokens=8192
    required_enforce_eager=1
    required_strict=0
    [[ "${ALLOW_EXPERIMENTAL_PROFILE}" == "1" ]] || fail "eager diagnostics require ALLOW_EXPERIMENTAL_PROFILE=1"
    [[ "${CUDAGRAPH_IMPLEMENTATION}" == "regular" ]] || fail "eager diagnostic must retain the regular selector"
    ;;
  *) fail "unsupported DSPARK_QUALIFICATION_MODE: ${QUALIFICATION_MODE}" ;;
esac

[[ "${MAX_MODEL_LEN}" == "${required_max_model_len}" \
   && "${MAX_NUM_SEQS}" == "${required_max_num_seqs}" \
   && "${MAX_NUM_BATCHED_TOKENS}" == "${required_max_num_batched_tokens}" \
   && "${ENFORCE_EAGER}" == "${required_enforce_eager}" \
   && "${CUDAGRAPH_STRICT}" == "${required_strict}" ]] || {
  fail "profile ${QUALIFICATION_MODE} requires maxlen=${required_max_model_len} seqs=${required_max_num_seqs} batched=${required_max_num_batched_tokens} eager=${required_enforce_eager} strict=${required_strict}"
}

case "${CUDAGRAPH_IMPLEMENTATION}:${CUDAGRAPH_STRICT}" in
  # Regular: decode-only full graphs + CompilationMode.NONE (lossless DSV4 path).
  regular:1) COMPILATION_CONFIG_JSON='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_implementation":"regular","cudagraph_strict":true}' ;;
  regular:0) COMPILATION_CONFIG_JSON='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_implementation":"regular","cudagraph_strict":false}' ;;
  # Breakable requires piecewise capture (BreakableCUDAGraphWrapper).
  breakable:1) COMPILATION_CONFIG_JSON='{"mode":0,"cudagraph_mode":"PIECEWISE","cudagraph_implementation":"breakable","cudagraph_strict":true}' ;;
  breakable:0) COMPILATION_CONFIG_JSON='{"mode":0,"cudagraph_mode":"PIECEWISE","cudagraph_implementation":"breakable","cudagraph_strict":false}' ;;
  *) fail "unsupported CUDA graph selector/strictness pair" ;;
esac
# Optional exact override for recovery experiments (must remain valid JSON).
if [[ -n "${DSPARK_COMPILATION_CONFIG_JSON:-}" ]]; then
  COMPILATION_CONFIG_JSON="${DSPARK_COMPILATION_CONFIG_JSON}"
fi

V026_SERVER_ARGS="--optimization-level ${OPTIMIZATION_LEVEL} --performance-mode ${PERFORMANCE_MODE} --enable-flashinfer-autotune --jit-monitor-mode ${JIT_MONITOR_MODE}"
if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  EAGER_SERVER_ARG="--enforce-eager"
fi
if [[ "${KV_CACHE_MEMORY_BYTES}" == "auto" || "${KV_CACHE_MEMORY_BYTES}" == "0" || -z "${KV_CACHE_MEMORY_BYTES}" ]]; then
  KV_CACHE_MEMORY_ARG=""
  echo "KV cache: auto-profile (no --kv-cache-memory-bytes pin)"
else
  KV_CACHE_MEMORY_ARG="--kv-cache-memory-bytes ${KV_CACHE_MEMORY_BYTES}"
  echo "KV cache: pinned bytes=${KV_CACHE_MEMORY_BYTES}"
fi

common_args=(
  --gpus all --ipc=host --network host
  --shm-size=64g
  --ulimit memlock=-1:-1
  --ulimit stack=67108864:-1
  --cap-add=IPC_LOCK
  --device=/dev/infiniband
  -v "${HF_CACHE:-${HOME}/.cache/huggingface}:/cache/huggingface"
  -e HF_HOME=/cache/huggingface
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  -e TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
  -e HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
  -e VLLM_CACHE_ROOT=/cache/huggingface/vllm-cache
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer-workspace
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-256}"
  -e VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-1}"
  -e VLLM_USE_AOT_COMPILE="${VLLM_USE_AOT_COMPILE}"
  -e VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE}"
  -e VLLM_DSV4_ENABLE_MULTI_STREAM="${VLLM_DSV4_ENABLE_MULTI_STREAM}"
  -e VLLM_ENGINE_ITERATION_TIMEOUT_S="${VLLM_ENGINE_ITERATION_TIMEOUT_S:-1800}"
  -e VLLM_RPC_TIMEOUT="${VLLM_RPC_TIMEOUT:-1800}"
  -e TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.1a}"
  -e FLASHINFER_CUDA_ARCH_LIST="${FLASHINFER_CUDA_ARCH_LIST:-12.1a}"
  -e TILELANG_CLEANUP_TEMP_FILES="${TILELANG_CLEANUP_TEMP_FILES:-1}"
  -e DG_JIT_USE_NVRTC="${DG_JIT_USE_NVRTC:-0}"
  -e DG_JIT_NVCC_COMPILER="${DG_JIT_NVCC_COMPILER:-/usr/local/cuda/bin/nvcc}"
  -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  -e NCCL_NET="${NCCL_NET:-IB}"
  -e NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
  -e NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX}"
  -e NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
  -e NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
  -e NCCL_IGNORE_CPU_AFFINITY="${NCCL_IGNORE_CPU_AFFINITY:-1}"
  -e NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
  -e NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
  -e NCCL_RAS_ENABLE="${NCCL_RAS_ENABLE:-1}"
  -e GLM52_DRAFTER_GATE="${GLM52_DRAFTER_GATE:-enforce}"
  -e GLM52_FINGERPRINT_MODE="${GLM52_FINGERPRINT_MODE:-off}"
  -e VLLM_TRITON_MLA_SPARSE="${VLLM_TRITON_MLA_SPARSE:-1}"
  -e MASTER_ADDR="${HEAD_IP}"
  -e MASTER_PORT="${MASTER_PORT}"
  -e MTP_NUM_TOKENS="${SPEC_TOKENS}"
)

make_cmd() {
  local rank="$1" headless="$2"
  cat <<EOF
set -euo pipefail
if [[ -v VLLM_USE_BREAKABLE_CUDAGRAPH && -z "\${VLLM_USE_BREAKABLE_CUDAGRAPH}" ]]; then
  unset VLLM_USE_BREAKABLE_CUDAGRAPH
fi
if [[ -x /usr/local/bin/vllm ]]; then
  VLLM_BIN=/usr/local/bin/vllm
  export CUDA_HOME="\${CUDA_HOME:-/usr/local/cuda}"
else
  VLLM_BIN=/opt/env/bin/vllm
  export PATH="/opt/env/bin:/opt/env/nvvm/bin:/opt/env/targets/sbsa-linux/nvvm/bin:\${PATH:-}"
  export CUDA_HOME="\${CUDA_HOME:-/opt/env/targets/sbsa-linux}"
fi
export CUDA_PATH="\${CUDA_PATH:-\${CUDA_HOME}}"
export CUDAToolkit_ROOT="\${CUDAToolkit_ROOT:-\${CUDA_HOME}}"
export LD_LIBRARY_PATH="\${CUDA_HOME}/lib64:/opt/env/lib:/opt/env/targets/sbsa-linux/lib:\${LD_LIBRARY_PATH:-}"
exec "\${VLLM_BIN}" serve /model \\
  --served-model-name "${SERVED_MODEL_NAME}" \\
  --host 0.0.0.0 --port "${PORT}" \\
  --trust-remote-code \\
  --tensor-parallel-size 2 \\
  --pipeline-parallel-size 1 \\
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \\
  --block-size 256 \\
  --max-model-len "${MAX_MODEL_LEN}" \\
  --max-num-seqs "${MAX_NUM_SEQS}" \\
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \\
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \\
  ${KV_CACHE_MEMORY_ARG} \\
  --enable-prefix-caching \\
  --speculative-config '{"method":"dspark","num_speculative_tokens":${SPEC_TOKENS}}' \\
  --tokenizer-mode deepseek_v4 \\
  --distributed-executor-backend mp \\
  --tool-call-parser deepseek_v4 \\
  --enable-auto-tool-choice \\
  --reasoning-parser deepseek_v4 \\
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"<think>","reasoning_end_str":"</think>"}' \\
  --default-chat-template-kwargs '{"thinking":true}' \\
  --compilation-config '${COMPILATION_CONFIG_JSON}' \\
  ${V026_SERVER_ARGS} \\
  --moe-backend "${MOE_BACKEND}" \\
  ${EAGER_SERVER_ARG} \\
  --nnodes 2 --node-rank "${rank}" --master-addr "${HEAD_IP}" --master-port "${MASTER_PORT}" ${headless}
EOF
}

[[ -d "${HEAD_MODEL_DIR}" ]] || fail "head model directory not found: ${HEAD_MODEL_DIR}"
ssh "${WORKER_IP}" "test -d '$WORKER_MODEL_DIR'" || fail "worker model directory not found: ${WORKER_MODEL_DIR}"

python3 "${SCRIPT_DIR}/verify_model_checkpoint.py" "${HEAD_MODEL_DIR}" \
  --expected-revision "${EXPECTED_MODEL_REVISION}"
ssh "${WORKER_IP}" "python3 - '$WORKER_MODEL_DIR' --expected-revision '${EXPECTED_MODEL_REVISION}'" \
  < "${SCRIPT_DIR}/verify_model_checkpoint.py"

LOCAL_IMAGE_ID="$(docker image inspect "${IMAGE}" --format '{{.Id}}')"
REMOTE_IMAGE_ID="$(ssh "${WORKER_IP}" "docker image inspect '$IMAGE' --format '{{.Id}}'")"
[[ "${LOCAL_IMAGE_ID}" == "${REMOTE_IMAGE_ID}" ]] || fail "head/worker image IDs differ: ${LOCAL_IMAGE_ID} != ${REMOTE_IMAGE_ID}"
RUNTIME_IMAGE_REF="${LOCAL_IMAGE_ID}"
[[ -z "$(git -C "${REPO_ROOT}" status --porcelain)" ]] || fail "runtime launch requires a clean exact repository commit"
git -C "${REPO_ROOT}" cat-file -e "${EXPECTED_IMAGE_SOURCE_REVISION}^{commit}" \
  || fail "expected image source revision is missing from repository history"
git -C "${REPO_ROOT}" merge-base --is-ancestor "${EXPECTED_IMAGE_SOURCE_REVISION}" HEAD \
  || fail "expected image source revision is not an ancestor of launcher HEAD"

image_label() {
  docker image inspect "${RUNTIME_IMAGE_REF}" --format "{{index .Config.Labels \"$1\"}}"
}
[[ "$(image_label org.opencontainers.image.revision)" == "${EXPECTED_IMAGE_SOURCE_REVISION}" ]] || fail "image revision label mismatch"
[[ "$(image_label io.r0b0tlab.model.revision)" == "${EXPECTED_MODEL_REVISION}" ]] || fail "model revision label mismatch"
[[ "$(image_label io.r0b0tlab.kv-cache.dtype)" == "nvfp4_ds_mla" ]] || fail "KV-cache label mismatch"
[[ "$(image_label io.r0b0tlab.speculative.method)" == "dspark" ]] || fail "speculative method label mismatch"
[[ "$(image_label io.r0b0tlab.speculative.tokens)" == "6" ]] || fail "speculative depth label mismatch"
[[ "$(image_label io.r0b0tlab.cudagraph.selector)" == "native-v1" ]] || fail "native selector label mismatch"
[[ "$(image_label io.r0b0tlab.vllm.integrated.commit)" == "${EXPECTED_INTEGRATED_VLLM_COMMIT}" ]] || fail "integrated vLLM commit label mismatch"
[[ "$(image_label io.r0b0tlab.vllm.package.version)" == "${EXPECTED_VLLM_VERSION}" ]] || fail "vLLM package version label mismatch"

CAPABILITY_ARGS=(
  --expected-vllm-version "${EXPECTED_VLLM_VERSION}"
  --expected-selector "${CUDAGRAPH_IMPLEMENTATION}"
  --expected-strict "${CUDAGRAPH_STRICT}"
)
docker run --rm --gpus all -i --entrypoint /usr/bin/python3 "${RUNTIME_IMAGE_REF}" - \
  "${CAPABILITY_ARGS[@]}" < "${SCRIPT_DIR}/preflight_capabilities.py"
ssh "${WORKER_IP}" docker run --rm --gpus all -i --entrypoint /usr/bin/python3 "${RUNTIME_IMAGE_REF}" - \
  "${CAPABILITY_ARGS[@]}" < "${SCRIPT_DIR}/preflight_capabilities.py"

ssh "${WORKER_IP}" mkdir -p "$(dirname "${WORKER_RUNTIME_AUDIT_MANIFEST}")"
scp -q "${RUNTIME_AUDIT_MANIFEST}" "${WORKER_IP}:${WORKER_RUNTIME_AUDIT_MANIFEST}"
remote_audit_sha="$(ssh "${WORKER_IP}" "sha256sum '${WORKER_RUNTIME_AUDIT_MANIFEST}' | cut -d' ' -f1")"
[[ "${remote_audit_sha}" == "${EXPECTED_RUNTIME_AUDIT_MANIFEST_SHA256}" ]] \
  || fail "worker runtime audit manifest checksum mismatch"

local_mem_kib="$(python3 -c 'from pathlib import Path; print(next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")))')"
remote_mem_kib="$(ssh "${WORKER_IP}" "python3 -c 'from pathlib import Path; print(next(int(line.split()[1]) for line in Path(\"/proc/meminfo\").read_text().splitlines() if line.startswith(\"MemAvailable:\")))'")"
(( local_mem_kib >= MEMAVAILABLE_FLOOR_KIB )) || fail "head MemAvailable below ${MEMAVAILABLE_FLOOR_KIB} KiB"
(( remote_mem_kib >= MEMAVAILABLE_FLOOR_KIB )) || fail "worker MemAvailable below ${MEMAVAILABLE_FLOOR_KIB} KiB"

echo "NATIVE_CUDAGRAPH_SELECTOR_PRESENT implementation=${CUDAGRAPH_IMPLEMENTATION} strict=${CUDAGRAPH_STRICT}"
echo "CompilationConfig(cudagraph_implementation=\"${CUDAGRAPH_IMPLEMENTATION}\", cudagraph_strict=${CUDAGRAPH_STRICT})"
echo "Model mounts: head=${HEAD_MODEL_DIR}; worker=${WORKER_MODEL_DIR}; container=/model"
echo "Image identity: ${RUNTIME_IMAGE_REF} on both ranks"
echo "Runtime audit manifest: sha256:${EXPECTED_RUNTIME_AUDIT_MANIFEST_SHA256} on both ranks"
echo "Resolved compilation config: ${COMPILATION_CONFIG_JSON}"
if [[ "${DSPARK_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  echo "DSPARK_DUAL_NODE_PREFLIGHT_PASS"
  exit 0
fi

mkdir -p "${HEAD_FLASHINFER_CACHE}"
ssh "${WORKER_IP}" mkdir -p "${WORKER_FLASHINFER_CACHE}"

echo "== stopping previous ${NAME} containers =="
docker rm -f "${NAME}" 2>/dev/null || true
ssh "${WORKER_IP}" "docker rm -f '${NAME}' 2>/dev/null || true"

echo "== starting worker rank 1 (${WORKER_IP}) =="
WORKER_CMD="$(make_cmd 1 --headless)"
ssh "${WORKER_IP}" docker run -d --name "${NAME}" \
  "${common_args[@]}" \
  -v "${WORKER_FLASHINFER_CACHE}:/cache/flashinfer-workspace" \
  -v "${WORKER_RUNTIME_AUDIT_MANIFEST}:/opt/r0b0tlab/runtime-manifest.json:ro" \
  -v "${WORKER_MODEL_DIR}:/model:ro" \
  -e NODE_RANK=1 -e HEADLESS=1 \
  -e NCCL_IB_HCA="${WORKER_IB_HCA}" \
  -e NCCL_SOCKET_IFNAME="${WORKER_ETH_IF}" \
  "${RUNTIME_IMAGE_REF}" bash -lc "$(printf '%q' "${WORKER_CMD}")"

echo "== starting head rank 0 (${HEAD_IP}) =="
HEAD_CMD="$(make_cmd 0 '')"
docker run -d --name "${NAME}" \
  "${common_args[@]}" \
  -v "${HEAD_FLASHINFER_CACHE}:/cache/flashinfer-workspace" \
  -v "${RUNTIME_AUDIT_MANIFEST}:/opt/r0b0tlab/runtime-manifest.json:ro" \
  -v "${HEAD_MODEL_DIR}:/model:ro" \
  -e NODE_RANK=0 -e HEADLESS= \
  -e NCCL_IB_HCA="${HEAD_IB_HCA}" \
  -e NCCL_SOCKET_IFNAME="${HEAD_ETH_IF}" \
  "${RUNTIME_IMAGE_REF}" bash -lc "${HEAD_CMD}"

echo "API: http://${HEAD_IP}:${PORT}/v1/models"
echo "Logs: docker logs -f ${NAME}; ssh ${WORKER_IP} docker logs -f ${NAME}"
