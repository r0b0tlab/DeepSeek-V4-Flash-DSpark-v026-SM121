#!/usr/bin/env python3
"""Verify the pinned integrated 48-shard DeepSeek-V4-Flash checkpoint."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

EXPECTED_REVISION = "9e165c30e2704aec5d9d593cce3eebd58bbef1cb"
EXPECTED_TOTAL_SIZE = 166878536440
EXPECTED_SHARDS = {
    f"model-{index:05d}-of-00048.safetensors" for index in range(1, 49)
}


def fail(message: str) -> None:
    raise ValueError(message)


def strict_json(path: Path) -> object:
    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                fail(f"duplicate JSON key {key!r} in {path.name}")
            result[key] = value
        return result

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicates,
        parse_constant=lambda value: fail(f"non-finite JSON value {value!r}"),
    )


def verify(root: Path, expected_revision: str) -> dict[str, object]:
    if not root.is_dir():
        fail(f"model directory not found: {root}")
    revision_path = root / ".r0b0tlab-model-revision"
    if not revision_path.is_file():
        fail(f"missing model revision marker: {revision_path}")
    revision = revision_path.read_text(encoding="utf-8").strip()
    if revision != expected_revision:
        fail(f"model revision marker is {revision!r}, expected {expected_revision!r}")

    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        fail("checkpoint config or safetensors index is missing")
    config = strict_json(config_path)
    index = strict_json(index_path)
    if not isinstance(config, dict) or not isinstance(index, dict):
        fail("checkpoint config and index must be JSON objects")

    required_config = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "expert_dtype": "fp4",
        "max_position_embeddings": 1048576,
        "n_routed_experts": 256,
        "num_experts_per_tok": 6,
        "num_hidden_layers": 43,
        "num_nextn_predict_layers": 1,
    }
    for key, expected in required_config.items():
        if config.get(key) != expected:
            fail(f"config.{key} is {config.get(key)!r}, expected {expected!r}")

    if index.get("metadata", {}).get("total_size") != EXPECTED_TOTAL_SIZE:
        fail("integrated checkpoint total_size does not match the pinned snapshot")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        fail("weight_map is missing or empty")
    shards = set(weight_map.values())
    if shards != EXPECTED_SHARDS:
        fail(
            "48-shard inventory mismatch: "
            f"missing={sorted(EXPECTED_SHARDS - shards)}, "
            f"extra={sorted(shards - EXPECTED_SHARDS)}"
        )
    malformed = sorted(
        name
        for name in shards
        if not isinstance(name, str)
        or not re.fullmatch(r"model-\d{5}-of-00048\.safetensors", name)
    )
    if malformed:
        fail(f"malformed shard names: {malformed}")
    absent = sorted(
        name
        for name in shards
        if not (root / name).is_file() or (root / name).stat().st_size == 0
    )
    if absent:
        fail(f"missing or empty model shards: {absent}")

    return {
        "status": "PASS",
        "revision": revision,
        "model_type": config["model_type"],
        "architecture": config["architectures"][0],
        "index_total_size": EXPECTED_TOTAL_SIZE,
        "shards": len(shards),
        "weight_entries": len(weight_map),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--expected-revision", default=EXPECTED_REVISION)
    args = parser.parse_args()
    try:
        result = verify(args.model_dir, args.expected_revision)
    except Exception as exc:
        print(f"MODEL_CHECKPOINT_VERIFY_FAIL: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    print("DSPARK_MODEL_CHECKPOINT_VERIFY_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
