# Native v11 freeze — lossless regular CUDA graph path

Frozen: 2026-08-02  
Status: **production-profile freeze / A/B candidate** (not full release)

## Immutable identity

| Item | Value |
|---|---|
| Image tag | `dspark-r0b0tlab:production-v026-b12x-native-v11` |
| Image ID | `sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b` |
| Wrapper OCI revision | `cc6b2be9baa75d227f4f54d45bbbc98fb5b64094` |
| Integrated vLLM | `fbad93432ebf60c8345397b3032fe03bf5d239cc` |
| Runtime manifest SHA-256 | `f6777b31e8c8977361d629ca99c37a199d3b52b9abc134f1de624eb202f083a9` |
| Model revision | `9e165c30e2704aec5d9d593cce3eebd58bbef1cb` |
| Package | `0.26.0+dspark.sm121.3` |

## Locked serving contract

```json
{
  "mode": 0,
  "cudagraph_mode": "FULL_DECODE_ONLY",
  "cudagraph_implementation": "regular",
  "cudagraph_strict": true
}
```

- K=6 DSpark, TP=2, `nvfp4_ds_mla`, FlashInfer B12X
- Sparse-MLA portable warmup covers head layouts `[32, 64]`
- JIT monitor `error`
- DeepSeek-V4 torch.compile forced OFF unless `VLLM_DSV4_ENABLE_TORCH_COMPILE=1`

## Profiles pinned to this freeze

- `profiles/dspark-r0b0tlab-production.env`
- `profiles/dspark-r0b0tlab-breakable-ab.env` (selector only differs)
- `profiles/dspark-r0b0tlab-1m.env`

## Launch

```bash
set -a
source profiles/dspark-r0b0tlab-production.env
set +a
MASTER_ADDR=192.168.0.1 WORKER_HOST=192.168.0.2 \
  scripts/run-dspark-dual-gb10.sh
```

Rollback / A/B:

```bash
set -a
source profiles/dspark-r0b0tlab-breakable-ab.env
set +a
MASTER_ADDR=192.168.0.1 WORKER_HOST=192.168.0.2 \
  scripts/run-dspark-dual-gb10.sh
```

## Evidence already on disk

- Dual-rank identity + canaries + C1 under forced-NONE:  
  `.../native-cudagraph-finish/v11-lossless-k6/`
- C1 median ≈ 78.94 tok/s (official harness)
- Phase A status:  
  `.../baseline-a-recovery/PHASE_A_STATUS.md`
- Matched A/B attempt:  
  `.../native-cudagraph-finish/v11-ab/AB_VERDICT.json`

### A/B result (same v11 image)

| Path | Result |
|---|---|
| regular NONE+FDO strict | PASS — canaries OK, C1 median **78.94 tok/s** |
| breakable strict | **FAIL CLOSED** at init: `Strict breakable CUDA graph selection did not select the breakable capture runner` |

Conclusion: on this V2 runner stack, **regular is the only usable strict graph path**. Breakable is not a live rollback under `cudagraph_strict=1` until that capture-runner selection is fixed. Keep production on regular.

## Not claimed by this freeze

- torch.compile accelerated path
- baseline-A 95.9 tok/s
- full quality suite / 1M soak completion
- public registry publication
