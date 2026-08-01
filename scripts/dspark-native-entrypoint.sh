#!/usr/bin/env bash
set -euo pipefail

# The exact immutable parent carries an empty compatibility ENV value. Treat
# only that empty inherited value as absent. Explicit legacy 0/1 values remain
# visible to vLLM's compatibility resolver.
if [[ -v VLLM_USE_BREAKABLE_CUDAGRAPH && -z "${VLLM_USE_BREAKABLE_CUDAGRAPH}" ]]; then
  unset VLLM_USE_BREAKABLE_CUDAGRAPH
fi

exec /usr/local/bin/dspark-entrypoint.sh "$@"
