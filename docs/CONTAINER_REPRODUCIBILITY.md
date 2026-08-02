# Container reproducibility: native-cudagraph-v1

## Immutable inputs

- Exact parent tag: `dspark-r0b0tlab:production-v026-b12x-standard-6cbe169`
- Exact parent ID: `sha256:f965f823be2f3ca64aa83e8ff4ce70d8f7118b8a249592ec57fb20f12482d876`
- Parent package: `vLLM 0.26.0+dspark.sm121.2`
- Parent NCCL: `2.30.4`
- Parent `libnccl.so.2` SHA-256: `0bf24802ae809c796f216ec2a789c74e3dde8d31ac3c27aa068c8ef67e2436dc`
- Upstream vLLM boundary: `568afb3a13806beb53bb2e6bd518269357b237c0`
- Existing DSpark parent: `851227a38976da600e1206663bf79d3e7e6e12f3`
- Integrated vLLM: `b899967182939e55303b3158e1cc88f51990a2b4`
- Model: `deepseek-ai/DeepSeek-V4-Flash-0731`
- Model revision: `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`
- Package version after overlay: `0.26.0+dspark.sm121.3`

`recipe/knownfix-manifest.json` is schema 2 and binds every runtime overlay byte, explicit test-only source, the cumulative patch, materializer version `2`, and overlay version `native-cudagraph-v1`.

`recipe/runtime-manifest.vllm-sm121.3.json` has SHA-256 `9690a7cb1b1ace2fe74652ab0b9c3cc59dd3c00987e4e2df4f17f9e247969140`. It extends the inherited native-runtime audit expectation with the `.3` package version, exact integrated vLLM commit and cumulative patch, and the compile-safe `VLLM_DSV4_ENABLE_MULTI_STREAM=0` policy. The launcher distributes those exact bytes once and mounts them read-only at `/opt/r0b0tlab/runtime-manifest.json` on both ranks. Runtime gate schema 2 hashes the bytes visible inside each running container and verifies that the destination has exactly one read-only mount.

## Deterministic materialization

```bash
python3 scripts/materialize_knownfix.py \
  --source /absolute/path/to/vllm-v026-native-cudagraph \
  --upstream 568afb3a13806beb53bb2e6bd518269357b237c0 \
  --parent 851227a38976da600e1206663bf79d3e7e6e12f3 \
  --overlay recipe/knownfix-overlay \
  --manifest recipe/knownfix-manifest.json \
  --patch recipe/patches/vllm-v0.26.0-dspark-sm121.patch
```

The materializer rejects dirty source, wrong ancestry, deletions, symlinks, path escapes, and source changes outside `vllm/` or `tests/`. Test-only files are recorded rather than silently omitted. It atomically publishes and re-verifies all output.

Canonical CI rematerializes into a temporary directory and byte-compares overlay, manifest, and patch. It also checks that the cumulative patch applies to the pinned upstream commit.

## Single immutable build

Commit the wrapper first and verify both repositories are clean. Ensure the output tag does not exist, then run exactly once:

```bash
VLLM_SOURCE_TREE=/absolute/path/to/vllm-v026-native-cudagraph \
  scripts/ci-verify.sh
scripts/build-knownfix-image.sh \
  dspark-r0b0tlab:production-v026-b12x-native-v11
```

The recipe does not rebuild native extensions or reinstall NCCL. It overlays only audited Python source, updates installed vLLM metadata from `.2` to `.3`, installs the native entrypoint and evidence files, and labels the exact source/model/runtime contract.

Post-build gates verify:

1. ARM64 architecture and exact parent RootFS prefix.
2. OCI source, parent, model, K6, KV, B12X, selector, package, manifest, and patch labels.
3. one local GB10 with CUDA capability `(12, 1)`.
4. public `CUDAGraphImplementation` and `CompilationConfig` support.
5. installed version `0.26.0+dspark.sm121.3`.
6. inherited native libraries through the parent runtime audit using the hashed `.3` package expectation.

A JSON receipt is atomically written under `${HOME}/artifacts/dspark-v026/`.

## Transfer once, never rebuild on the worker

```bash
docker image save dspark-r0b0tlab:production-v026-b12x-native-v11 | \
  ssh 192.168.0.2 docker image load
```

Record and compare on both nodes:

```bash
docker image inspect dspark-r0b0tlab:production-v026-b12x-native-v11 --format '{{.Id}}'
ssh 192.168.0.2 docker image inspect \
  dspark-r0b0tlab:production-v026-b12x-native-v11 --format '{{.Id}}'
```

The IDs must be byte-identical. Launchers then use the immutable ID, not the tag.

## Native selector precedence

1. explicit native selector;
2. compatibility environment only when native is `auto`;
3. architecture default if neither selects an implementation;
4. regular default.

Strict native/environment conflicts fail startup. Non-strict conflicts preserve the explicit native value and warn. Normal profiles contain no legacy variable. The child entrypoint removes only the exact inherited empty parent value; explicit `0/1` values remain available for compatibility testing.

## Rollback

Rollback is a configuration-only A/B on the identical immutable image:

```bash
set -a
source profiles/dspark-r0b0tlab-breakable-ab.env
set +a
MASTER_ADDR=192.168.0.1 WORKER_HOST=192.168.0.2 \
  scripts/run-dspark-dual-gb10.sh
```

The rollback profile differs from production only by `CUDAGRAPH_IMPLEMENTATION=breakable`. Do not alter model/tokenizer/parsers, K6, TP2, KV format/allocation, B12X, memory utilization, or network. Eager is diagnostic-only and never an automatic fallback.

## Evidence policy

Only the exact post-build image may produce release evidence. Runtime schema 2 must pass on both ranks, including first observed replay. Temporary source-overlay images, successful compilation, and API readiness are diagnostic evidence only.
