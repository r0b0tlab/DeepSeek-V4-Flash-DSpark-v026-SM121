# CLAIMS — DeepSeek-V4-Flash-DSpark vLLM 0.26.0 SM121 optimized

Brand: r0b0tlab  
Campaign: complete-300k-1ae4826  
Closed: 2026-07-30

## What is claimed

### Runtime identity
- Package: `vllm==0.26.0+dspark.sm121.2`
- Image (immutable): `sha256:f904b9445aa407420b26f70ee5c2075c7d04ef0fdd38a728b20985ee331303a6`
- Tags: `dspark-r0b0tlab:production-v026-b12x-knownfix`, `dspark-r0b0tlab:production-v026-b12x-optimized`
- Project commit: `2a233e97ae6f0b0708b288326f3b6665918704e6`
- Integrated vLLM: `851227a38976da600e1206663bf79d3e7e6e12f3`
- Model revision: `913f0657a874f76844e2e91cbe706dbcaceeb6d7`
- Native path: `nvfp4_ds_mla` KV, FlashInfer B12X MoE, DSpark K=6 MTP, TP=2 dual GB10 / SM121
- NCCL: `nvidia-nccl-cu13==2.30.4`, `.so` SHA-256 `0bf24802ae809c796f216ec2a789c74e3dde8d31ac3c27aa068c8ef67e2436dc` (both ranks)

### Exact 300K qualification
- Prompt file SHA-256: `61d3262eb0faa115483a8be65592add93eefb34b8e464dad0b70081e4be2cdf9`
- Observed `prompt_tokens=300013` (accepted band 300000–300500)
- HTTP 200, non-empty completion, `qualified_response=true`
- Prefill ladder 8k→16k→32k→64k→128k→192k→256k→300k: all PASS

### C1 decode maximized (primary user gate)
- Method: `scripts/benchmark_dspark.py`, concurrency=1, max_tokens=2048, 5 measured repeats after warmup
- Client decode median: **80.58 tok/s** (range 78.41–83.74)
- Scoped server decode median: **81.30 tok/s** (range 79.09–84.52)
- Prior floors beaten:
  - v0.25 K=5 confirm c1 median 72.33 → **+8.25 tok/s**
  - v0.25 K=6 priority c1 median 77.76 → **+2.82 tok/s**

### Production concurrency ladder (best of 2)
| Conc | Aggregate tok/s | v0.25 floor | Delta |
|-----:|----------------:|------------:|------:|
| 1 | 69.9 | 72.33 (K5 confirm harness) | different short-gen harness |
| 2 | 103.1 | 105.99 | −2.9 |
| 4 | 167.0 | 165.42 | +1.6 |
| 8 | 262.2 | 239.57 | +22.6 |
| 16 | **402.0** | 342.70 | **+59.3** |

Note: dedicated c1 2048-token harness is the claim-bearing c1 figure. `bench_concurrent.py` c1 uses shorter generation and is not mixed into the dedicated c1 claim.

### Short benchmark suite
- Correctness: **OUTPUT IDENTICAL: True** under churn (acceptance 0.33 labeled **acceptance-watch**, same pattern as v0.25 RESULTS.md)
- Staggered c16 @ 250 ms: **16/16 PASS**
- Concurrent ladder 1–16: **100% request success**
- GSM8K smoke N=50: **50/50 (1.000)** — smoke only, not full certification

### Profiles (do not mix rows)
1. **production decode**: `max_num_seqs=16`, `max_num_batched_tokens=16384`, K=6 — concurrency claims
2. **c1 long-context**: `max_num_seqs=1`, `max_num_batched_tokens=8192`, K=6 — 300K qualification / long prefill

## What is not claimed
- Full r0b0bench `core` quality suite (8,620) not run in this closeout
- Full r0b0bench `core-subset` BFCL-MT/AST/NIAH package not completed in this closeout window
- GSM8K N=50 is smoke, not Wilson-certified full test set
- Correctness acceptance-under-churn is watch-only; identical output is the hard quality gate
- Production profile still requires `MAX_NUM_BATCHED_TOKENS=16384` by launcher contract; long first-chunk Class A remains when that setting is used for multi-10k+ single-shot prefill — use the c1 long-context profile for actual-depth long work
- No public registry push in this closeout (local optimized image tags only)

## Beyond v0.25
| Metric | v0.25 floor | v0.26 optimized | Result |
|--------|------------:|----------------:|--------|
| Dedicated c1 decode median (2048) | 77.76 (K6) | 80.58 | **WIN** |
| Static c16 aggregate best | 342.70 | 402.0 | **WIN** |
| Exact 300K long QUALIFIED | prior known-working path | QUALIFIED on knownfix stack | functional parity+ |
| GSM8K smoke | n/a this table | 50/50 | smoke |

## Reproducibility
See `REPRODUCIBILITY.md` in this directory and the sealed package checksum.
