# Container

## Published image (native-v11 freeze — this repository)

Exact image used for the 2026-08-03 core-subset package benchmarks.

| Field | Value |
|-------|-------|
| Registry | `ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121` |
| Immutable tag | `v0.26.0-sm121-native-v11` |
| Production tag | `production-v026-b12x-native-v11` |
| Convenience tags | `native-v11`, `sha-2dfe24a30374` |
| Local / config image ID | `sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b` |
| Registry manifest digest | `sha256:ef852781efd6278cb3d908a4298874fb8b34fe84f0e1a03181ed415ec233a9d4` |
| Package visibility | **public** (anonymous pull verified) |
| vLLM package | `0.26.0+dspark.sm121.3` |
| OCI source label | `https://github.com/r0b0tlab/DeepSeek-V4-Flash-DSpark-v026-SM121` |

Repo-linked package alias (same digest; created for repository attachment):

| Field | Value |
|-------|-------|
| Registry | `ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121-runtime` |
| Tags | `v0.26.0-sm121-native-v11`, `production-v026-b12x-native-v11`, `native-v11`, `latest` |
| Linked repository | `r0b0tlab/DeepSeek-V4-Flash-DSpark-v026-SM121` |
| Visibility | may start **private** on first push — flip to public in GHCR package settings if needed |

## Pull (public)

```bash
docker pull ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121:v0.26.0-sm121-native-v11

# or by registry digest
docker pull ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121@sha256:ef852781efd6278cb3d908a4298874fb8b34fe84f0e1a03181ed415ec233a9d4

# verify config / image ID
docker image inspect \
  ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121:v0.26.0-sm121-native-v11 \
  --format '{{.Id}}'
# expect: sha256:2dfe24a303743722046c55bf2cf3ef9c9e6a40a008f73be16f9aa5c2ca38cf9b
```

Optional repo-runtime alias (same bytes):

```bash
docker pull ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121-runtime:v0.26.0-sm121-native-v11
```

## Historical tag (prior optimized freeze — do not mix metrics)

| Field | Value |
|-------|-------|
| Tag | `v0.26.0-sm121-optimized` / `latest` (as of older closeout) |
| Image ID | `sha256:f904b9445aa407420b26f70ee5c2075c7d04ef0fdd38a728b20985ee331303a6` |
| Registry digest | `sha256:269a1c6ac581f4fb2fe13110d2468159c3ca65c07ffb09b4080549673f625841` |
| Package | `0.26.0+dspark.sm121.2` |

`latest` on the shared package may still point at the older optimized freeze. Prefer the **native-v11** tags for this repository’s production claims.

## What the image contains

- ARM64 Linux runtime for dual-GB10 / SM121  
- vLLM `0.26.0+dspark.sm121.3` with native regular CUDA-graph path  
- Pinned NCCL 2.30.4, NVFP4 DS-MLA KV, FlashInfer B12X MoE, DSpark K=6  
- **Does not** include model weights (mount at `/model`)

## Launch with this repo

```bash
# load/tag locally if needed
docker pull ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121:v0.26.0-sm121-native-v11
docker tag ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121:v0.26.0-sm121-native-v11 \
  dspark-r0b0tlab:production-v026-b12x-native-v11

set -a && source profiles/dspark-r0b0tlab-production.env && set +a
export RUNTIME_AUDIT_MANIFEST=$PWD/recipe/runtime-manifest.vllm-sm121.3.json
export DSPARK_RUNTIME_AUDIT_MANIFEST=$RUNTIME_AUDIT_MANIFEST
MASTER_ADDR=<head-ip> WORKER_HOST=<worker-ip> scripts/run-dspark-dual-gb10.sh
```

## Build from this repo (thin overlay)

Requires the audited parent base image already present locally.

```bash
./scripts/build-knownfix-image.sh \
  dspark-r0b0tlab:production-v026-b12x-native-v11
```

See `docs/CONTAINER_REPRODUCIBILITY.md` and `evidence/container-publish-native-v11.json`.
