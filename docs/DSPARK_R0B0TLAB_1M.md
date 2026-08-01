# One-million-token capacity qualification

The production profile is pinned to `MAX_MODEL_LEN=327680`. A 1M request is not a production claim and must never silently raise production limits or allocations.

`profiles/dspark-r0b0tlab-1m.env` is a separately named, explicit capacity profile with:

- `MAX_MODEL_LEN=1048576`;
- `MAX_NUM_SEQS=1`;
- `MAX_NUM_BATCHED_TOKENS=8192`;
- `KV_CACHE_MEMORY_BYTES=15998753178` per rank;
- `GPU_MEMORY_UTILIZATION=0.835`;
- TP2, DSpark K6, `nvfp4_ds_mla`, FlashInfer B12X;
- strict native `regular` CUDA graphs;
- no eager fallback.

The fixed KV allocation may be physically insufficient for 1M. That is an expected admissibility question, not permission to change allocation. Startup or request admission must fail closed if capacity is unsupported.

## Qualification sequence

Run the same immutable image and advance only after each prior rung passes:

1. 64K;
2. 256K;
3. 327680 production boundary;
4. approximately-300K semantic NIAH using the fixed C1 profile;
5. 1M capacity profile.

Each rung requires:

- both-rank image/source/model/config agreement;
- strict regular resolution;
- regular capture complete and replay observed;
- non-eager execution;
- HTTP success and natural finish reason;
- exact prompt-token count and requested output budget;
- semantic answer correctness;
- no OOM, truncation, timeout, parser error, or backend fallback;
- per-rank memory and runtime logs retained.

A process exit, server readiness, or syntactically valid response is not a PASS. A 1M refusal caused by the fixed physical allocation is a qualified fail-closed capacity result, not a production regression.

## Prohibited changes

Do not change model revision, tokenizer/parser behavior, TP2, K6, speculative method, KV dtype, KV bytes, memory utilization, B12X backend, network, or production max context to obtain a 1M result. No host-memory emulation, offload shortcut, eager fallback, or metadata-only acceptance is eligible.
