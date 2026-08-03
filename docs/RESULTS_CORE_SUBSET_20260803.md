# Results — DeepSeek-V4-Flash native-v11 core-subset (2026-08-03)

Machine-readable: [`evidence/results/dsv4-flash-native-v11-core-subset-20260803.json`](../evidence/results/dsv4-flash-native-v11-core-subset-20260803.json)

Also registered in the r0b0bench results ledger (`r0b0bench/results/entries/`).

## Identity

| Field | Value |
|-------|-------|
| Image | `dspark-r0b0tlab:production-v026-b12x-native-v11` |
| Image ID | `sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b` |
| Package | `0.26.0+dspark.sm121.3` |
| Integrated vLLM | `fbad93432ebf60c8345397b3032fe03bf5d239cc` |
| Model revision | `9e165c30e2704aec5d9d593cce3eebd58bbef1cb` |
| Hardware | 2× GB10 SM121, TP=2, IB |
| Graphs | regular strict, FULL_DECODE_ONLY, compile NONE |
| Spec | DSpark K=6 |
| KV / MoE | nvfp4_ds_mla / flashinfer_b12x |
| Harness | r0b0bench 1.0.0rc2+quality · profile **core-subset** |

## Scores (infra_errors = 0)

### Systems

| Lane | Result |
|------|--------|
| canary | PASS (5/5) |
| BFCL multi_turn_base | **0.755** (151/200) |
| BFCL AST micro | **0.3617** (217/600) — multiple 0.38 / parallel 0.515 / parallel_multiple 0.19 |
| latency (C1 stream) | TTFT **~222 ms**, ITL **~69 ms** |
| concurrency | C1 **~87** / C2 **~146** / C4 **~239** / C6 **~338** agg tok/s (out=512) |
| throughput | decode median ~40 tok/s; C1-2048 repro median **~79 tok/s**; prefill proxy ~29k prompt tok/s |

### Quality (core-subset sizes)

| Lane | n | Score |
|------|--:|------|
| QA (ARC-Easy MC) | 400 | **0.960** (384/400) |
| IFEval (lightweight) | 200 | **0.795** (159/200) |
| HumanEval | 164 | **pass@1 0.909** |
| GSM8K 0-shot flexible-extract | 200 | **0.950** (190/200) |

### Max-context NIAH (long-1m profile)

| Depth | Fraction of 1M | Status | Wall |
|------:|---------------:|--------|-----:|
| 262128 | 25% | PASS | ~52 min |
| 524256 | 50% | PASS | ~83 min |
| 943660 | 90% | PASS | ~3.5 h |

KV capacity at long-1m (batched=8192, util=0.88, KV auto): **~1.25M tokens**.

## Profiles used

- **Production** (`max_model_len=327680`, seqs=16, batched=16384, pinned KV): systems + quality  
- **Long-1m** (`max_model_len=1048576`, seqs=1, batched=8192, KV auto): NIAH only  

## Disclosures

1. IFEval = lightweight constraint scorer, **not** the full official IFEval package.  
2. QA pillar = ARC-Easy MC n=400, **not** full open-domain QA@7715.  
3. Quality sizes are **core-subset**, not full `core` 8,620-class.  
4. Do not mix these rows with breakable A/B or compile-on experiments.  
5. Historical C1≈95.9 on older images is **not** this freeze’s floor; measured lossless C1≈79 tok/s.

## Reproduce

See [AGENTS.md](../AGENTS.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

```bash
# production systems + quality (r0b0bench)
r0b0bench run --profile core-subset ...

# max-context NIAH
source profiles/dspark-r0b0tlab-1m.env
scripts/run-niah-max-context.py --timeout-s 43200 --out /tmp/niah-1m
```
