# DeepSeek-V4-Flash-DSpark · vLLM 0.26 · SM121

Reproducible dual-GB10 package for `deepseek-ai/DeepSeek-V4-Flash-0731` using **native regular CUDA graphs** in vLLM.

Maintained by [r0b0tlab](https://github.com/r0b0tlab). Not an official DeepSeek or vLLM release. Model weights are not redistributed.

**Agents:** read [`AGENTS.md`](AGENTS.md) first — it is the ready-to-run contract (optimal configs, gates, NIAH rules, fail-closed policy).

## Latest measured results (core-subset, 2026-08-03)

Full write-up: [`docs/RESULTS_CORE_SUBSET_20260803.md`](docs/RESULTS_CORE_SUBSET_20260803.md)  
Machine metrics: [`evidence/results/dsv4-flash-native-v11-core-subset-20260803.json`](evidence/results/dsv4-flash-native-v11-core-subset-20260803.json)  
HTML card: [`docs/report.html`](docs/report.html)  
Claims: [`docs/CLAIMS_NATIVE_V11_20260803.md`](docs/CLAIMS_NATIVE_V11_20260803.md)

| Pillar | Score |
|--------|------:|
| BFCL multi_turn_base | **0.755** (151/200) |
| BFCL AST micro | **0.3617** (217/600) |
| GSM8K 0-shot @200 | **0.950** |
| HumanEval pass@1 | **0.909** |
| QA ARC-Easy @400 | **0.960** |
| IFEval lightweight @200 | **0.795** |
| NIAH 1M 25/50/90 | **PASS / PASS / PASS** |
| C1 decode ~2048 (repro) | **~79 tok/s** |
| TTFT / ITL (C1 stream) | **~222 ms / ~69 ms** |

infra_errors=0. Disclosures in the results doc (IFEval lightweight; QA=ARC-Easy; subset sizes).

Also registered in the r0b0bench results ledger for cross-model compare.

## Container (GHCR)

Exact native-v11 image used for the scores above (no rebuild — retagged by image ID):

```bash
docker pull ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121:v0.26.0-sm121-native-v11
# image ID must be:
# sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b
```

| | |
|--|--|
| Public package | [`ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121`](https://github.com/orgs/r0b0tlab/packages/container/package/deepseek-v4-flash-dspark-v026-sm121) |
| Immutable tag | `v0.26.0-sm121-native-v11` |
| Registry digest | `sha256:ef852781efd6278cb3d908a4298874fb8b34fe84f0e1a03181ed415ec233a9d4` |
| Repo-linked alias | [`…/deepseek-v4-flash-dspark-v026-sm121-runtime`](https://github.com/orgs/r0b0tlab/packages/container/package/deepseek-v4-flash-dspark-v026-sm121-runtime) (same digest) |

Details: [`CONTAINER.md`](CONTAINER.md) · publish record: [`evidence/container-publish-native-v11.json`](evidence/container-publish-native-v11.json)

## Optimal runtime (frozen v11)

| | Production (default) | Max-context 1M |
|--|--|--|
| Profile | `profiles/dspark-r0b0tlab-production.env` | `profiles/dspark-r0b0tlab-1m.env` |
| Image | `dspark-r0b0tlab:production-v026-b12x-native-v11` | same |
| Image ID | `sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b` | same |
| Selector | regular + strict | regular + strict |
| Compile | NONE | NONE |
| Graph mode | FULL_DECODE_ONLY | FULL_DECODE_ONLY |
| max_model_len | 327680 | **1048576** |
| max_num_seqs | 16 | **1** |
| max_num_batched_tokens | 16384 | **8192** (do not raise) |
| GPU util | 0.835 | 0.88 |
| KV bytes | pinned 15998753178 | **auto** |
| K / KV / MoE | 6 / nvfp4_ds_mla / flashinfer_b12x | same |

```json
{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_implementation":"regular","cudagraph_strict":true}
```

**Why batched=8192 on 1M:** 16384 shrinks auto-KV to ~642k tokens; 32768 fails engine start (activation vs KV). Measured long-1m KV with 8192 ≈ **1.25M tokens** (holds full 1M).

`torch.compile` stays off unless `VLLM_DSV4_ENABLE_TORCH_COMPILE=1` (not production-qualified — garbled output on dual-GB10).

## Quick start

```bash
cd /path/to/this/repo
# optional: export DSPARK_REPO_ROOT=$PWD
set -a && source profiles/dspark-r0b0tlab-production.env && set +a
export RUNTIME_AUDIT_MANIFEST=$PWD/recipe/runtime-manifest.vllm-sm121.3.json
export DSPARK_RUNTIME_AUDIT_MANIFEST=$RUNTIME_AUDIT_MANIFEST
MASTER_ADDR=<head-ip> WORKER_HOST=<worker-ip> \
  scripts/run-dspark-dual-gb10.sh
```

Cold start is often 12–20 minutes. Then:

```bash
# both-rank gate
python3 scripts/runtime_gate.py \
  --container dspark_vllm --worker-host <worker-ip> \
  --expected-implementation regular --expected-strict \
  --expected-cudagraph-mode FULL_DECODE_ONLY \
  --expected-compilation-config '{"cudagraph_implementation":"regular","cudagraph_strict":true}' \
  --base-url http://<head-ip>:8888 \
  --model deepseek-v4-flash-dspark \
  --out /tmp/runtime-gate.json

# full in-repo repro suite
scripts/run-repro-suite.sh \
  --base-url http://<head-ip>:8888 \
  --model deepseek-v4-flash-dspark \
  --worker-host <worker-ip> \
  --out /tmp/dspark-repro
```

### Systems benchmarks (r0b0bench ≥ 1.0.0rc2)

Separate client. Standard systems package:

`canary → bfcl_mt → bfcl_ast → latency → concurrency → throughput → niah`

```bash
r0b0bench run --profile systems \
  --base-url http://<head>:8888/v1 \
  --model deepseek-v4-flash-dspark \
  --tokenizer /path/to/DeepSeek-V4-Flash-0731/hf \
  --output /tmp/r0b0bench-out \
  --only canary,bfcl_mt,bfcl_ast,latency,concurrency,throughput
```

Run **max-context NIAH on long-1m**, not production (production pinned KV ≈ 156k tokens):

```bash
set -a && source profiles/dspark-r0b0tlab-1m.env && set +a
export RUNTIME_AUDIT_MANIFEST=$PWD/recipe/runtime-manifest.vllm-sm121.3.json
MASTER_ADDR=<head> WORKER_HOST=<worker> scripts/run-dspark-dual-gb10.sh
# after READY — client timeout for 90% should be hours (default 12h)
python3 scripts/run-niah-max-context.py \
  --base-url http://<head>:8888 \
  --model deepseek-v4-flash-dspark \
  --tokenizer /path/to/hf/tokenizer.json \
  --timeout-s 43200 \
  --out /tmp/niah-1m
```

### One-shot option-2 pack

```bash
scripts/run-option2-pubsuite.sh \
  --out /tmp/option2-pubsuite \
  --head <head-ip> --worker <worker-ip> \
  --tokenizer /path/to/hf \
  --r0b0bench-root /path/to/r0b0bench \
  --bfcl-scripts /path/to/dsv4-bfcl-scripts \
  --run-niah
```

## Identity pins

```text
package              0.26.0+dspark.sm121.3
integrated_vllm      fbad93432ebf60c8345397b3032fe03bf5d239cc
oci_source_revision  cc6b2be9baa75d227f4f54d45bbbc98fb5b64094
model_revision       9e165c30e2704aec5d9d593cce3eebd58bbef1cb
runtime_manifest     recipe/runtime-manifest.vllm-sm121.3.json
manifest_sha256      f6777b31e8c8977361d629ca99c37a199d3b52b9abc134f1de624eb202f083a9
```

## Build

See [docs/CONTAINER_REPRODUCIBILITY.md](docs/CONTAINER_REPRODUCIBILITY.md) and [docs/NATIVE_V11_FREEZE.md](docs/NATIVE_V11_FREEZE.md).

```bash
VLLM_SOURCE_TREE=/absolute/path/to/vllm \
  scripts/ci-verify.sh
scripts/build-knownfix-image.sh
```

## Profiles

| Profile | Use |
|---------|-----|
| `production` | default serving, BFCL, concurrency, latency/throughput |
| `1m` | max-context NIAH / 1M capacity |
| `breakable-ab` | A/B rollback only |
| `c1-300k-knownfix` | C1 long fixed-batch diagnostics |
| `eager-diagnostic` | experimental (`ALLOW_EXPERIMENTAL_PROFILE=1`) |

## Performance note

Historical breakable-vs-regular tables on older images are **baselines only**. On frozen v11 lossless NONE+FDO, measured dual-rank regular C1 ≈ **79–80 tok/s** with ~30% advantage over breakable A/B on the same image — **not** the historical 95.9 C1 floor. Publish only with matched identity + zero infra failures.

## Rollback

```bash
set -a && source profiles/dspark-r0b0tlab-breakable-ab.env && set +a
MASTER_ADDR=<head> WORKER_HOST=<worker> scripts/run-dspark-dual-gb10.sh
```

Same immutable image ID. Do not rebuild to roll back.

## Docs

- [AGENTS.md](AGENTS.md) — agent/operator ready-to-run
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — suite details
- [docs/CONTAINER_REPRODUCIBILITY.md](docs/CONTAINER_REPRODUCIBILITY.md) — image build
- [docs/DSPARK_R0B0TLAB_1M.md](docs/DSPARK_R0B0TLAB_1M.md) — 1M notes

## License

MIT for packaging/docs. Embedded vLLM changes Apache-2.0. Model weights under upstream terms. See `NOTICE` and `THIRD_PARTY_NOTICES.md`.
