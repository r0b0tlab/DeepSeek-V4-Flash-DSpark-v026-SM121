# CLAIMS — native-v11 core-subset (2026-08-03)

Brand: r0b0tlab  
Freeze: production-v026-b12x-native-v11  
Closed: 2026-08-03

This supersedes older package-line claims for **this image identity**. Older CLAIMS.md rows for different image SHAs remain historical.

## Runtime identity

| Field | Value |
|-------|-------|
| Image tag | `dspark-r0b0tlab:production-v026-b12x-native-v11` |
| Image ID | `sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b` |
| Package | `0.26.0+dspark.sm121.3` |
| Integrated vLLM | `fbad93432ebf60c8345397b3032fe03bf5d239cc` |
| Model revision | `9e165c30e2704aec5d9d593cce3eebd58bbef1cb` |
| Graphs | regular + strict + FULL_DECODE_ONLY + compile NONE |
| Hardware | 2× GB10 SM121 TP=2 IB |
| Spec / KV / MoE | DSpark K=6 / nvfp4_ds_mla / flashinfer_b12x |

## What is claimed (package-backed)

### Systems (production profile)

- canary PASS  
- BFCL multi_turn_base **0.755** (151/200)  
- BFCL AST micro **0.3617** (217/600)  
- latency C1 stream TTFT ~222 ms, ITL ~69 ms  
- concurrency ladder C1–C6 measured (agg tok/s ~87 / 146 / 239 / 338 at out=512)  
- C1 decode 2048-out repro median **~79 tok/s**  

### Quality (core-subset on production)

- GSM8K 0-shot flexible-extract @200 **0.950**  
- HumanEval pass@1 @164 **0.909**  
- QA ARC-Easy MC @400 **0.960**  
- IFEval lightweight @200 **0.795**  

### Max-context NIAH (long-1m profile)

- depths 25% / 50% / 90% of 1M window: **PASS / PASS / PASS**  
- long-1m requires batched=8192 + KV auto (~1.25M tokens)

## What is NOT claimed

- Full open-domain QA@7715 or full official IFEval package scores  
- Full `core` 8,620-class suite  
- Baseline-A C1≈95.9 on this image (unreproduced; this freeze’s lossless C1≈79)  
- NVFP4 KV cache path beyond `nvfp4_ds_mla` production default  
- torch.compile-on serving quality  

## Evidence pointers

- `docs/RESULTS_CORE_SUBSET_20260803.md`  
- `evidence/results/dsv4-flash-native-v11-core-subset-20260803.json`  
- Private campaign roots under `artifacts/dspark-v026/core-subset-full-20260803T000000Z` and `option2-pubsuite-20260803T000000Z`  
- r0b0bench ledger entry `dsv4-flash-native-v11-core-subset-20260803`
