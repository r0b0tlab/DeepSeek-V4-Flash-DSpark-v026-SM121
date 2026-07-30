# Reproducibility suite — v0.26 optimized knownfix

## Immutable identity
```
image_id=sha256:f904b9445aa407420b26f70ee5c2075c7d04ef0fdd38a728b20985ee331303a6
project=2a233e97ae6f0b0708b288326f3b6665918704e6
vllm_integrated=851227a38976da600e1206663bf79d3e7e6e12f3
upstream_vllm=568afb3a13806beb53bb2e6bd518269357b237c0
parent_impl=511903311f3dfa2f399472ac08a9d509e55e37c7
model_revision=913f0657a874f76844e2e91cbe706dbcaceeb6d7
nccl_so_sha256=0bf24802ae809c796f216ec2a789c74e3dde8d31ac3c27aa068c8ef67e2436dc
```

## Build (ARM64 dual-node)
```bash
cd /path/to/DeepSeek-v4-Flash-DSpark-v026
# materialize overlay from integrated worktree
./scripts/materialize_knownfix.py \
  --source /path/to/vllm-v026-knownfix-base \
  --parent 511903311f3dfa2f399472ac08a9d509e55e37c7 \
  --upstream 568afb3a13806beb53bb2e6bd518269357b237c0 \
  --overlay recipe/knownfix-overlay \
  --manifest recipe/knownfix-manifest.json \
  --patch recipe/patches/vllm-v0.26.0-dspark-sm121.patch
uv run --no-project --python 3.12 pytest -q tests/test_knownfix_overlay.py
./scripts/ci-verify.sh
ATTEMPT_ID=$(date -u +%Y%m%dT%H%MZ) ./scripts/build-knownfix-image.sh
# identical load on worker
docker save dspark-r0b0tlab:production-v026-b12x-knownfix | ssh worker docker load
docker tag dspark-r0b0tlab:production-v026-b12x-knownfix dspark-r0b0tlab:production-v026-b12x-optimized
```

## Launch profiles
### A) Production concurrency / decode
```bash
env DSPARK_VLLM_IMAGE=dspark-r0b0tlab:production-v026-b12x-knownfix \
    DSPARK_QUALIFICATION_MODE=production \
    MAX_NUM_SEQS=16 MAX_NUM_BATCHED_TOKENS=16384 MTP_NUM_TOKENS=6 \
    MASTER_ADDR=<head> WORKER_HOST=<worker> \
    ./run-dspark-dual-gb10.sh
```

### B) C1 long-context / 300K
```bash
env DSPARK_VLLM_IMAGE=dspark-r0b0tlab:production-v026-b12x-knownfix \
    DSPARK_QUALIFICATION_MODE=c1-300k-knownfix \
    MAX_NUM_SEQS=1 MAX_NUM_BATCHED_TOKENS=8192 MTP_NUM_TOKENS=6 \
    MASTER_ADDR=<head> WORKER_HOST=<worker> \
    ./run-dspark-dual-gb10.sh
```

## Verification commands
```bash
# short gen
python3 -c "..."  # DS4_OK canary

# dedicated c1
python3 scripts/benchmark_dspark.py --base-url http://127.0.0.1:8888 \
  --model deepseek-v4-flash-dspark --container-name dspark_vllm \
  --concurrency 1 --repeats 5 --warmup 1 --max-tokens 2048 \
  --output decode-c1.json

# short suite (production profile)
python3 benchmarks/correctness_test.py http://127.0.0.1:8888
python3 benchmarks/staggered_bench.py http://127.0.0.1:8888 16 0.25
python3 benchmarks/bench_concurrent.py http://127.0.0.1:8888 1,2,4,8,16
GSM8K_DATA=/path/to/gsm8k/test.jsonl python3 benchmarks/gsm8k_eval.py http://127.0.0.1:8888 50 1 gsm8k.json

# exact 300k (c1 long profile)
python3 path/to/run_long_request.py  # prompt SHA 61d3262e...
```

## Audit checks
- Both-rank NCCL map SHA matches pin
- Logs contain: DSpark, `nvfp4_ds_mla`, B12X, `NET/IB`
- Logs must not claim active Marlin / emulation
- FlashInfer AutoTuner "falling back to runner=..." is tuning-bucket noise, not backend fallback
- Fail-closed JIT monitor remains `error`

## Knownfix overlay highlights (this image)
1. MHC TileLang warmup calls real NVIDIA kernels
2. B12X W4A16 fused-MoE remainder-M prewarm
3. Prefill chunk metadata + SWA prefill metadata de-specialized
4. DFlash prepare BLOCK_SIZE fixed
5. Portable sparse MLA accumulate / combine_topk runtime bounds
6. C1 long profile admits batched tokens 8192
