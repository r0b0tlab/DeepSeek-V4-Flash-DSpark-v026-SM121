# Container

## Published image

| Field | Value |
|-------|-------|
| Registry | `ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121` |
| Immutable tag | `v0.26.0-sm121-optimized` |
| Convenience tag | `latest` |
| Local image ID (build) | `sha256:f904b9445aa407420b26f70ee5c2075c7d04ef0fdd38a728b20985ee331303a6` |
| OCI revision label | `2a233e97ae6f0b0708b288326f3b6665918704e6` |
| vLLM package | `0.26.0+dspark.sm121.2` |

Registry digest: `sha256:269a1c6ac581f4fb2fe13110d2468159c3ca65c07ffb09b4080549673f625841` (also in `evidence/container-publish.json`).

## Pull

```bash
docker pull ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121:v0.26.0-sm121-optimized
# or by digest once published:
# docker pull ghcr.io/r0b0tlab/deepseek-v4-flash-dspark-v026-sm121@sha256:<registry_digest>
```

## What the image contains

- ARM64 Linux runtime for dual-GB10 / SM121
- vLLM 0.26 knownfix overlay (portable sparse MLA, MHC/B12X/DFlash JIT stabilizations)
- Pinned NCCL 2.30.4
- **Does not** include model weights (mount weights at `/model`)

## Build from this repo (thin overlay)

Requires the audited parent base image already present locally (see project lock).

```bash
# from a checkout of this repository
./scripts/build-knownfix-image.sh
```

See `docs/REPRODUCIBILITY.md` and `recipe/Dockerfile.production-knownfix`.
