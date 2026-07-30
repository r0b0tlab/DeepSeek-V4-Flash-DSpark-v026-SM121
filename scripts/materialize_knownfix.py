#!/usr/bin/env python3
"""Materialize a deterministic vLLM known-fix overlay and cumulative patch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any


def run(repo: Path, *args: str, binary: bool = False) -> str | bytes:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=not binary,
    )
    return result.stdout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    head = str(run(source, "rev-parse", "HEAD")).strip()
    parent = str(run(source, "rev-parse", args.parent)).strip()
    upstream = str(run(source, "rev-parse", args.upstream)).strip()
    status = str(run(source, "status", "--porcelain"))
    if status:
        raise SystemExit(f"source worktree is dirty:\n{status}")

    name_status = str(
        run(source, "diff", "--name-status", "--find-renames", f"{parent}..{head}")
    )
    changed: list[tuple[str, str]] = []
    for raw in name_status.splitlines():
        fields = raw.split("\t")
        state = fields[0]
        path = fields[-1]
        if not path.startswith("vllm/"):
            continue
        if state.startswith("D"):
            raise SystemExit(f"thin overlay cannot represent deletion: {path}")
        changed.append((state, path))
    if not changed:
        raise SystemExit("no vLLM files changed after parent")

    if args.overlay.exists():
        shutil.rmtree(args.overlay)
    args.overlay.mkdir(parents=True)

    files: list[dict[str, Any]] = []
    for state, relative in sorted(changed, key=lambda item: item[1]):
        source_path = source / relative
        target = args.overlay / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target)
        files.append(
            {
                "path": relative,
                "status": state,
                "sha256": sha256(target),
                "bytes": target.stat().st_size,
            }
        )

    patch_bytes = run(
        source,
        "diff",
        "--binary",
        "--full-index",
        f"{upstream}..{head}",
        binary=True,
    )
    assert isinstance(patch_bytes, bytes)
    if not patch_bytes.endswith(b"\n"):
        patch_bytes += b"\n"
    args.patch.parent.mkdir(parents=True, exist_ok=True)
    args.patch.write_bytes(patch_bytes)

    payload = {
        "schema_version": 1,
        "upstream_commit": upstream,
        "existing_parent_commit": parent,
        "integrated_source_commit": head,
        "overlay_files": files,
        "cumulative_patch": {
            "path": str(args.patch),
            "sha256": sha256(args.patch),
            "bytes": args.patch.stat().st_size,
        },
        "known_issue_sources": [
            "vllm#41725",
            "vllm#46253",
            "vllm#47783",
            "vllm#48720",
            "vllm#49026",
            "vllm#49027",
            "vllm#49896",
            "vllm#49897",
            "vllm#49927",
            "vllm#49930",
        ],
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
