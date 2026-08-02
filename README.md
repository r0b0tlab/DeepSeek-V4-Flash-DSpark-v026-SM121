# DeepSeek-V4-Flash-DSpark · vLLM 0.26 · SM121

Reproducible dual-GB10 package for `deepseek-ai/DeepSeek-V4-Flash-0731` using native regular CUDA graphs in vLLM.

Maintained by [r0b0tlab](https://github.com/r0b0tlab). This is not an official DeepSeek or vLLM release. Model weights are not redistributed.

## Release state

`native-cudagraph-v11` is the frozen **lossless regular CUDA-graph candidate** for dual-GB10/SM121.
It is not a full release until quality/soak/long-context gates complete. Compilation progress,
API startup, or source-overlay tests alone are not release evidence.

Current native runtime contract:

```text
vLLM upstream       568afb3a13806beb53bb2e6bd518269357b237c0
integrated source   fbad93432ebf60c8345397b3032fe03bf5d239cc
wrapper freeze pin  cc6b2be9baa75d227f4f54d45bbbc98fb5b64094  (image OCI revision)
package version     0.26.0+dspark.sm121.3
immutable image     sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b
image tag           dspark-r0b0tlab:production-v026-b12x-native-v11
model revision      9e165c30e2704aec5d9d593cce3eebd58bbef1cb
TP                   2
speculative method  dspark
speculative K       6
KV cache             nvfp4_ds_mla
MoE backend          flashinfer_b12x
production context   327680
compile mode         NONE (DeepSeek-V4 torch.compile disabled by default)
cudagraph mode       FULL_DECODE_ONLY
production selector  regular (strict)
```

The public native selector is:

```json
{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_implementation":"regular","cudagraph_strict":true}
```

DeepSeek-V4 `torch.compile` remains opt-in only via `VLLM_DSV4_ENABLE_TORCH_COMPILE=1` and is
**not** production-qualified on this stack (compile-on paths produced garbled output under dual-GB10).

Supported cudagraph selector values are `auto`, `regular`, and `breakable`. `standard` is not an alias.
`VLLM_USE_BREAKABLE_CUDAGRAPH` is compatibility-only and is absent from normal profiles.

## Profiles

- `profiles/dspark-r0b0tlab-production.env`: strict regular, C16, 327680.
- `profiles/dspark-r0b0tlab-breakable-ab.env`: matched A/B and rollback; differs from production only by selector.
- `profiles/dspark-r0b0tlab-c1-300k-knownfix.env`: strict regular, C1, fixed 8192 batched-token setting.
- `profiles/dspark-r0b0tlab-eager-diagnostic.env`: explicit diagnostic only.
- `profiles/dspark-r0b0tlab-1m.env`: strict regular capacity qualification only; it must fail closed if the fixed allocation is physically insufficient.

Load one profile and launch:

```bash
set -a
source profiles/dspark-r0b0tlab-production.env
set +a
MASTER_ADDR=192.168.0.1 WORKER_HOST=192.168.0.2 \
  scripts/run-dspark-dual-gb10.sh
```

The launcher validates the exact model revision on both nodes, identical image IDs, OCI labels, ARM64/GB10/SM121 capability, vLLM selector capability, memory admission, and a clean wrapper revision before mutating containers. It launches by immutable image ID rather than mutable tag.

## Build and reproduce

See [docs/CONTAINER_REPRODUCIBILITY.md](docs/CONTAINER_REPRODUCIBILITY.md). The short form is:

```bash
VLLM_SOURCE_TREE=/absolute/path/to/vllm-v026-native-cudagraph \
  scripts/ci-verify.sh
scripts/build-knownfix-image.sh
```

The build script is single-shot: it refuses a dirty tree or existing output tag, verifies deterministic materialization, builds one thin image from exact parent `sha256:f965f823…`, validates labels and RootFS ancestry, then runs GPU capability and runtime audits.

The exact parent audit manifest expects package `.2`. The child package is explicitly `.3`, so normal launch binds `recipe/runtime-manifest.vllm-sm121.3.json` read-only over the inherited audit path. Its SHA-256 is `f6777b31…`; it also pins the integrated vLLM commit, cumulative patch, and compile-safe multi-stream policy. Both-rank runtime identity checks the mount mode and in-container bytes.

## Runtime qualification

After API readiness and at least one request has replayed a graph:

```bash
python3 scripts/runtime_gate.py \
  --worker-host <worker-ip> \
  --expected-image-id sha256:<exact-id> \
  --expected-source-revision <wrapper-sha> \
  --expected-integrated-vllm-commit fbad93432ebf60c8345397b3032fe03bf5d239cc \
  --expected-profile production \
  --expected-cudagraph-implementation regular \
  --expected-compilation-config '{"cudagraph_implementation":"regular","cudagraph_strict":true}' \
  --expected-runtime-audit-manifest-sha256 9690a7cb1b1ace2fe74652ab0b9c3cc59dd3c00987e4e2df4f17f9e247969140 \
  --output /absolute/path/runtime-gate.json
```

Schema 2 requires both ranks to agree on image/source/model/config identity and prove:

- native selector requested and resolved to `regular`;
- graph mode is non-eager;
- regular capture completed;
- regular replay was observed;
- DSpark, NVFP4 KV, FlashInfer B12X, and RDMA markers are present;
- the exact `.3` audit expectation is present as one read-only mount on each rank;
- no breakable, eager, Marlin, emulation, or fallback marker appears;
- semantic, tool-call, and retrieval canaries pass naturally.

## Performance claims

Historical values from older images are comparison baselines only and do not qualify `native-cudagraph-v1`:

- warm C1: breakable `74.55` vs regular `95.9 tok/s`;
- C2 aggregate: `134.2` vs `151.8 tok/s`;
- regular C4: `263.7 tok/s`;
- regular C6: `340.5 tok/s`;
- historical K7: C1 `82.98`, C16 `324.2 tok/s`.

A new optimization claim requires matched image/model/config/prompt/timing identity, zero infrastructure failures, correctness gates, speculative acceptance `>=0.45`, and a material gain over the frozen baseline. Allowed semantic wording is: “the qualified test suite found no measured regression.”

## Rollback

Stop both containers, load `profiles/dspark-r0b0tlab-breakable-ab.env`, and relaunch the same immutable image ID. Do not rebuild, change K, alter KV allocation, or silently enable eager mode. See [docs/CONTAINER_REPRODUCIBILITY.md](docs/CONTAINER_REPRODUCIBILITY.md).

## License and credits

Repository documentation and packaging are MIT. Embedded vLLM changes remain Apache-2.0. DeepSeek model weights remain under their original terms. See `NOTICE` and `THIRD_PARTY_NOTICES.md`.
