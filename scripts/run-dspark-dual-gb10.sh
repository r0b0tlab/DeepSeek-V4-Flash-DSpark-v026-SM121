#!/usr/bin/env bash
set -euo pipefail

IMAGE="${DSPARK_VLLM_IMAGE:-dspark-r0b0tlab:production-candidate-v026}"
NAME="${NAME:-dspark_vllm}"
MODEL_DIR="${DSPARK_MODEL_DIR:-${HOME}/models/llm/dspark/deepseek-ai/DeepSeek-V4-Flash-DSpark/hf}"
HEAD_MODEL_DIR="${DSPARK_HEAD_MODEL_DIR:-${MODEL_DIR}}"
WORKER_MODEL_DIR="${DSPARK_WORKER_MODEL_DIR:-${MODEL_DIR}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4-flash-dspark}"
HEAD_IP="${MASTER_ADDR:-head-roce-ip}"
WORKER_IP="${WORKER_HOST:-worker-host-or-roce-ip}"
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
OPTIMIZATION_LEVEL="${OPTIMIZATION_LEVEL:-2}"
PERFORMANCE_MODE="${PERFORMANCE_MODE:-balanced}"
ENABLE_FLASHINFER_AUTOTUNE="${ENABLE_FLASHINFER_AUTOTUNE:-1}"
JIT_MONITOR_MODE="${JIT_MONITOR_MODE:-error}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
BREAKABLE_CUDAGRAPH="${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}"
QUALIFICATION_MODE="${DSPARK_QUALIFICATION_MODE:-production}"
FLASHINFER_CACHE_DEFAULT="${FLASHINFER_CACHE:-${HOME}/.cache/dspark-v026-flashinfer-topk256}"
HEAD_FLASHINFER_CACHE="${DSPARK_HEAD_FLASHINFER_CACHE:-${FLASHINFER_CACHE_DEFAULT}}"
WORKER_FLASHINFER_CACHE="${DSPARK_WORKER_FLASHINFER_CACHE:-${FLASHINFER_CACHE_DEFAULT}}"
V026_SERVER_ARGS=""
EAGER_SERVER_ARG=""
EXPECTED_MODEL_REVISION="913f0657a874f76844e2e91cbe706dbcaceeb6d7"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

HEAD_ETH_IF="${HEAD_ETH_IF:-enp1s0f0np0}"
WORKER_ETH_IF="${WORKER_ETH_IF:-enp1s0f1np1}"
HEAD_IB_HCA="${HEAD_IB_HCA:-rocep1s0f0}"
WORKER_IB_HCA="${WORKER_IB_HCA:-rocep1s0f1}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"

[[ "${KV_CACHE_DTYPE}" == "nvfp4_ds_mla" ]] || {
  echo "All DSpark lanes require KV_CACHE_DTYPE=nvfp4_ds_mla" >&2
  exit 1
}
for cache_path in "${HEAD_FLASHINFER_CACHE}" "${WORKER_FLASHINFER_CACHE}"; do
  [[ "${cache_path}" == /* ]] || {
    echo "FlashInfer cache paths must be absolute: ${cache_path}" >&2
    exit 1
  }
done

if [[ "${RUNTIME_LANE}" == "native-v026" ]]; then
  [[ "${IMAGE}" != "vllm-dspark-runtime:dspark-nvfp4-stage-c" ]] || {
    echo "native-v026 cannot use the legacy Stage-C image" >&2
    exit 1
  }
  [[ "${OPTIMIZATION_LEVEL}" =~ ^[0-3]$ ]] || {
    echo "OPTIMIZATION_LEVEL must be 0, 1, 2, or 3" >&2
    exit 1
  }
  [[ "${PERFORMANCE_MODE}" =~ ^(balanced|interactivity|throughput)$ ]] || {
    echo "PERFORMANCE_MODE must be balanced, interactivity, or throughput" >&2
    exit 1
  }
  [[ "${ENABLE_FLASHINFER_AUTOTUNE}" =~ ^[01]$ ]] || {
    echo "ENABLE_FLASHINFER_AUTOTUNE must be 0 or 1" >&2
    exit 1
  }
  [[ "${JIT_MONITOR_MODE}" =~ ^(warn|error)$ ]] || {
    echo "JIT_MONITOR_MODE must be warn or error" >&2
    exit 1
  }
  if [[ "${ENABLE_FLASHINFER_AUTOTUNE}" == "1" ]]; then
    V026_SERVER_ARGS="--optimization-level ${OPTIMIZATION_LEVEL} --performance-mode ${PERFORMANCE_MODE} --enable-flashinfer-autotune --jit-monitor-mode ${JIT_MONITOR_MODE}"
  else
    V026_SERVER_ARGS="--optimization-level ${OPTIMIZATION_LEVEL} --performance-mode ${PERFORMANCE_MODE} --no-enable-flashinfer-autotune --jit-monitor-mode ${JIT_MONITOR_MODE}"
  fi
  if [[ "${ENFORCE_EAGER}" == "1" ]]; then
    EAGER_SERVER_ARG="--enforce-eager"
  fi
  if [[ "${ALLOW_EXPERIMENTAL_PROFILE:-0}" != "1" ]]; then
    case "${QUALIFICATION_MODE}" in
      c1-300k-knownfix)
        required_max_num_seqs=1
        required_enforce_eager=0
        required_breakable_cudagraph=1
        # Portable SM121 sparse-prefill cannot finish a 16K-token first step
        # inside the default 300s sample_tokens RPC budget (Class A hang).
        # Long-context 384k/1m profiles already admit 8192; use that ceiling.
        required_max_num_batched_tokens=8192
        ;;
      c1-300k)
        required_max_num_seqs=1
        required_enforce_eager=1
        required_breakable_cudagraph=0
        required_max_num_batched_tokens=16384
        ;;
      production)
        required_max_num_seqs=16
        required_enforce_eager=0
        required_breakable_cudagraph=1
        required_max_num_batched_tokens=16384
        ;;
      *) echo "Unsupported DSPARK_QUALIFICATION_MODE: ${QUALIFICATION_MODE}" >&2; exit 1 ;;
    esac
    [[ "${MAX_MODEL_LEN}" == "327680" \
       && "${MAX_NUM_SEQS}" == "${required_max_num_seqs}" \
       && "${MAX_NUM_BATCHED_TOKENS}" == "${required_max_num_batched_tokens}" \
       && "${GPU_MEMORY_UTILIZATION}" == "0.835" \
       && "${KV_CACHE_MEMORY_BYTES}" == "15998753178" \
       && "${ENFORCE_EAGER}" == "${required_enforce_eager}" \
       && "${BREAKABLE_CUDAGRAPH}" == "${required_breakable_cudagraph}" \
       && "${SPEC_TOKENS}" == "6" \
       && "${MOE_BACKEND}" == "flashinfer_b12x" \
       && "${OPTIMIZATION_LEVEL}" == "2" \
       && "${PERFORMANCE_MODE}" == "balanced" \
       && "${ENABLE_FLASHINFER_AUTOTUNE}" == "1" ]] || {
      echo "native-v026 profile requires mode=${QUALIFICATION_MODE} 327680/${required_max_num_seqs}/${required_max_num_batched_tokens}/0.835/15998753178-byte-KV/K6/flashinfer_b12x/O2/balanced/autotune/eager=${required_enforce_eager}/breakable-cudagraph=${required_breakable_cudagraph}" >&2
      exit 1
    }
  fi
elif [[ "${RUNTIME_LANE}" == "legacy-stage-c" ]]; then
  [[ "${IMAGE}" == "vllm-dspark-runtime:dspark-nvfp4-stage-c" ]] || {
    echo "legacy-stage-c requires DSPARK_VLLM_IMAGE=vllm-dspark-runtime:dspark-nvfp4-stage-c" >&2
    exit 1
  }
  case "${MAX_MODEL_LEN}" in
    384000)
      [[ "${MAX_NUM_SEQS}" == "4" && "${MAX_NUM_BATCHED_TOKENS}" == "8192" \
         && "${GPU_MEMORY_UTILIZATION}" == "0.88" && "${SPEC_TOKENS}" == "5" ]] || {
        echo "384K Stage-C launch differs from the admitted 384K/4/8192/0.88/K5 profile" >&2
        exit 1
      }
      ;;
    1048576)
      [[ "${MAX_NUM_SEQS}" == "2" && "${MAX_NUM_BATCHED_TOKENS}" == "8192" \
         && "${GPU_MEMORY_UTILIZATION}" == "0.88" && "${SPEC_TOKENS}" == "5" ]] || {
        echo "1M Stage-C launch differs from the admitted 1M/2/8192/0.88/K5 profile" >&2
        exit 1
      }
      ;;
    *)
      echo "legacy-stage-c is admitted only for the separate 384K or 1M profiles" >&2
      exit 1
      ;;
  esac
else
  echo "Unsupported DSPARK_RUNTIME_LANE: ${RUNTIME_LANE}" >&2
  exit 1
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
  -e VLLM_USE_BREAKABLE_CUDAGRAPH="${BREAKABLE_CUDAGRAPH}"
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

if [[ "${RUNTIME_LANE}" == "legacy-stage-c" ]]; then
  common_args+=(
    -e VLLM_DSPARK_CONFIDENCE_SCHEDULER="${VLLM_DSPARK_CONFIDENCE_SCHEDULER:-off}"
    -e VLLM_DSPARK_CONFIDENCE_THRESHOLD="${VLLM_DSPARK_CONFIDENCE_THRESHOLD:-0.0}"
    -e VLLM_DSPARK_FUSED_MARKOV_ARGMAX="${VLLM_DSPARK_FUSED_MARKOV_ARGMAX:-0}"
    -e VLLM_DSPARK_LOCAL_ARGMAX="${VLLM_DSPARK_LOCAL_ARGMAX:-1}"
    -e VLLM_DSPARK_GPU_REJECTED_CONTEXT_MASK="${VLLM_DSPARK_GPU_REJECTED_CONTEXT_MASK:-1}"
    -e VLLM_DSPARK_REPLICATE_MARKOV_W1="${VLLM_DSPARK_REPLICATE_MARKOV_W1:-1}"
    -e VLLM_DSPARK_REFERENCE_KV_QUANT_DEQUANT="${VLLM_DSPARK_REFERENCE_KV_QUANT_DEQUANT:-0}"
    -e VLLM_USE_B12X_WO_PROJECTION="${VLLM_USE_B12X_WO_PROJECTION:-1}"
  )
fi

make_cmd() {
  local rank="$1" headless="$2"
  cat <<EOF
set -euo pipefail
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
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES}" \\
  --enable-prefix-caching \\
  --speculative-config '{"method":"dspark","num_speculative_tokens":${SPEC_TOKENS}}' \\
  --tokenizer-mode deepseek_v4 \\
  --distributed-executor-backend mp \\
  --tool-call-parser deepseek_v4 \\
  --enable-auto-tool-choice \\
  --reasoning-parser deepseek_v4 \\
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"<think>","reasoning_end_str":"</think>"}' \\
  --default-chat-template-kwargs '{"thinking":true}' \\
  ${V026_SERVER_ARGS} \\
  --moe-backend "${MOE_BACKEND}" \\
  ${EAGER_SERVER_ARG} \\
  --nnodes 2 --node-rank "${rank}" --master-addr "${HEAD_IP}" --master-port "${MASTER_PORT}" ${headless}
EOF
}

[[ -d "${HEAD_MODEL_DIR}" ]] || {
  echo "Head model directory not found: ${HEAD_MODEL_DIR}" >&2
  exit 1
}
ssh "${WORKER_IP}" "test -d '$WORKER_MODEL_DIR'" || {
  echo "Worker model directory not found: ${WORKER_MODEL_DIR}" >&2
  exit 1
}
python3 "${ROOT}/scripts/verify_model_checkpoint.py" "${HEAD_MODEL_DIR}" \
  --expected-revision "${EXPECTED_MODEL_REVISION}"
ssh "${WORKER_IP}" "python3 - '$WORKER_MODEL_DIR' --expected-revision '${EXPECTED_MODEL_REVISION}'" \
  < "${ROOT}/scripts/verify_model_checkpoint.py"

LOCAL_IMAGE_ID="$(docker image inspect "${IMAGE}" --format '{{.Id}}')"
REMOTE_IMAGE_ID="$(ssh "${WORKER_IP}" "docker image inspect '$IMAGE' --format '{{.Id}}'")"
[[ "${LOCAL_IMAGE_ID}" == "${REMOTE_IMAGE_ID}" ]] || {
  echo "Head/worker image IDs differ: ${LOCAL_IMAGE_ID} != ${REMOTE_IMAGE_ID}" >&2
  exit 1
}
if [[ "${RUNTIME_LANE}" == "native-v026" ]]; then
  EXPECTED_SOURCE_REVISION="$(git -C "${ROOT}" rev-parse HEAD)"
  [[ "$(docker image inspect "${IMAGE}" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" == "${EXPECTED_SOURCE_REVISION}" ]] || {
    echo "Production image revision label does not match source HEAD ${EXPECTED_SOURCE_REVISION}" >&2
    exit 1
  }
  [[ "$(docker image inspect "${IMAGE}" --format '{{index .Config.Labels "io.r0b0tlab.model.revision"}}')" == "${EXPECTED_MODEL_REVISION}" \
     && "$(docker image inspect "${IMAGE}" --format '{{index .Config.Labels "io.r0b0tlab.kv-cache.dtype"}}')" == "nvfp4_ds_mla" \
     && "$(docker image inspect "${IMAGE}" --format '{{index .Config.Labels "io.r0b0tlab.speculative.method"}}')" == "dspark" ]] || {
    echo "Production image identity/backend labels do not match the release contract" >&2
    exit 1
  }
fi
echo "Model mounts: head=${HEAD_MODEL_DIR}; worker=${WORKER_MODEL_DIR}; container=/model"
echo "Image identity: ${LOCAL_IMAGE_ID} on both ranks"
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
  -v "${WORKER_MODEL_DIR}:/model:ro" \
  -e NODE_RANK=1 -e HEADLESS=1 \
  -e NCCL_IB_HCA="${WORKER_IB_HCA}" \
  -e NCCL_SOCKET_IFNAME="${WORKER_ETH_IF}" \
  "${IMAGE}" bash -lc "$(printf '%q' "${WORKER_CMD}")"

sleep 10

echo "== starting head rank 0 (${HEAD_IP}) =="
HEAD_CMD="$(make_cmd 0 '')"
docker run -d --name "${NAME}" \
  "${common_args[@]}" \
  -v "${HEAD_FLASHINFER_CACHE}:/cache/flashinfer-workspace" \
  -v "${HEAD_MODEL_DIR}:/model:ro" \
  -e NODE_RANK=0 -e HEADLESS= \
  -e NCCL_IB_HCA="${HEAD_IB_HCA}" \
  -e NCCL_SOCKET_IFNAME="${HEAD_ETH_IF}" \
  "${IMAGE}" bash -lc "${HEAD_CMD}"

echo "API: http://${HEAD_IP}:${PORT}/v1/models"
echo "Logs: docker logs -f ${NAME}; ssh ${WORKER_IP} docker logs -f ${NAME}"
