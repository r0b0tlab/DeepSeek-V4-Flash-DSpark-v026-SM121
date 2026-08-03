# Reproducibility suite — native-cudagraph-v11

## Immutable identity

```text
image_tag           dspark-r0b0tlab:production-v026-b12x-native-v11
image_id            sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b
package             0.26.0+dspark.sm121.3
integrated_vllm     fbad93432ebf60c8345397b3032fe03bf5d239cc
oci_source_rev      cc6b2be9baa75d227f4f54d45bbbc98fb5b64094
model_revision      9e165c30e2704aec5d9d593cce3eebd58bbef1cb
runtime_manifest    recipe/runtime-manifest.vllm-sm121.3.json
manifest_sha256     f6777b31e8c8977361d629ca99c37a199d3b52b9abc134f1de624eb202f083a9
```

Production CompilationConfig:

```json
{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_implementation":"regular","cudagraph_strict":true}
```

## Optimal engine configs

### Production (serving / BFCL / concurrency)

See `profiles/dspark-r0b0tlab-production.env`:

- max_model_len=327680, max_num_seqs=16, max_num_batched_tokens=16384
- gpu_memory_utilization=0.835, kv_cache_memory_bytes=15998753178
- regular strict, NONE compile, FULL_DECODE_ONLY, K=6, nvfp4_ds_mla, b12x

### Long-1M (max-context NIAH)

See `profiles/dspark-r0b0tlab-1m.env`:

- max_model_len=1048576, max_num_seqs=1
- **max_num_batched_tokens=8192** (required for ≥1M KV tokens on dual-GB10)
- gpu_memory_utilization=0.88, kv_cache_memory_bytes=**auto**
- Measured auto-KV ≈ 1.25M tokens with this setting

Batched token anti-patterns on dual-GB10 long-1m:

| batched | Result |
|--------:|--------|
| 8192 | ~1.25M KV tokens — OK for full 1M |
| 16384 | ~642k KV tokens — 90% of 1M fails capacity |
| 32768 | engine fails start (KV need ~31 GiB, free ~16 GiB) |

## Launch

```bash
cd /path/to/repo
set -a && source profiles/dspark-r0b0tlab-production.env && set +a
export RUNTIME_AUDIT_MANIFEST=$PWD/recipe/runtime-manifest.vllm-sm121.3.json
export DSPARK_RUNTIME_AUDIT_MANIFEST=$RUNTIME_AUDIT_MANIFEST
MASTER_ADDR=<head> WORKER_HOST=<worker> scripts/run-dspark-dual-gb10.sh
```

Launcher fail-closes on dirty tree, image/model mismatch, SM121 capability, and audit manifest SHA.

## Full reproducibility suite (in-repo)

```bash
scripts/run-repro-suite.sh \
  --base-url http://<head>:8888 \
  --model deepseek-v4-flash-dspark \
  --worker-host <worker> \
  --out /tmp/dspark-repro
```

Includes:

1. identity snapshot  
2. `runtime_gate.py` (both ranks, regular FDO strict)  
3. math / JSON / stop canaries  
4. `benchmarks/correctness_test.py` (if present)  
5. `benchmarks/staggered_bench.py` c16 (if present)  
6. C1 decode ×5 via `scripts/benchmark_dspark.py`  

## Systems package (r0b0bench ≥ 1.0.0rc2)

```bash
r0b0bench run --profile systems \
  --base-url http://<head>:8888/v1 \
  --model deepseek-v4-flash-dspark \
  --tokenizer /path/to/hf \
  --output /tmp/r0b0bench-out \
  --only canary,bfcl_mt,bfcl_ast,latency,concurrency,throughput
```

Lanes: canary, BFCL-MT, BFCL-AST, **latency** (TTFT/ITL), **concurrency** (C1/2/4/6), **throughput** (decode+prefill), niah.

**NIAH policy:** depths = 25/50/90% of `(max_model_len − 64)` from `/v1/models` (max-context).  
Prefer production systems **without** niah + long-1m NIAH via:

```bash
python3 scripts/run-niah-max-context.py \
  --base-url http://<head>:8888 \
  --tokenizer /path/to/tokenizer.json \
  --timeout-s 43200 \
  --out /tmp/niah-1m
```

90% of 1M needs multi-hour prefill at batched=8192; client timeout must be ≫ 2h (12h default in script).

## Option-2 one-shot

```bash
scripts/run-option2-pubsuite.sh \
  --out /tmp/option2 \
  --head <head> --worker <worker> \
  --tokenizer /path/to/hf \
  --r0b0bench-root /path/to/r0b0bench \
  --bfcl-scripts /path/to/dsv4-bfcl-scripts \
  --run-niah
```

Emits `publish/OPTION2_PACK.md` under `--out`.

## Audit checks

- Both ranks: identical image ID, model revision, compilation config  
- Logs: `CUDA_GRAPH_RUNTIME requested=regular resolved=regular`, capture complete, DSpark, `nvfp4_ds_mla`, B12X, NET/IB  
- No breakable/eager/Marlin/emulation markers on production  
- JIT monitor `error`  
- FlashInfer AutoTuner “falling back to runner=…” is bucket noise, not backend fallback  

## Quality honesty

r0b0bench RC quality pillars (QA/IFEval/HumanEval/full GSM8K) may be `NOT_IMPLEMENTED`. Do not claim full core quality completion from systems-only packs.

## Historical baselines

Older breakable/regular numbers (e.g. C1 95.9) are **not** automatic v11 floors. Re-measure on the frozen image before publish.
