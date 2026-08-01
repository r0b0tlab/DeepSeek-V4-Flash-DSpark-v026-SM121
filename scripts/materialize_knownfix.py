#!/usr/bin/env python3
"""Materialize a deterministic vLLM known-fix overlay and cumulative patch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

MATERIALIZER_VERSION = "2"
OVERLAY_VERSION = "native-cudagraph-v1"
UPSTREAM_COMMIT = "568afb3a13806beb53bb2e6bd518269357b237c0"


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


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    return parser.parse_args()


def file_record(source: Path, relative: str, status: str) -> dict[str, Any]:
    path = source / relative
    if path.is_symlink():
        raise SystemExit(f"source diff contains a symlink: {relative}")
    resolved = path.resolve(strict=True)
    resolved.relative_to(source)
    if not resolved.is_file():
        raise SystemExit(f"source diff is not a regular file: {relative}")
    return {
        "path": relative,
        "status": status,
        "sha256": sha256(resolved),
        "bytes": resolved.stat().st_size,
    }


def verify_manifest(
    source: Path,
    overlay: Path,
    manifest: Path,
    patch: Path,
) -> None:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 2:
        raise SystemExit("materialized manifest schema mismatch")
    if payload.get("materializer_version") != MATERIALIZER_VERSION:
        raise SystemExit("materializer version mismatch")
    if payload.get("overlay_version") != OVERLAY_VERSION:
        raise SystemExit("overlay version mismatch")
    if payload.get("cumulative_patch", {}).get("sha256") != sha256(patch):
        raise SystemExit("materialized cumulative patch hash mismatch")
    for entry in payload.get("overlay_files", []):
        relative = entry["path"]
        target = overlay / relative
        if not target.is_file() or target.is_symlink():
            raise SystemExit(f"materialized overlay file missing or unsafe: {relative}")
        if sha256(target) != entry["sha256"] or target.stat().st_size != entry["bytes"]:
            raise SystemExit(f"materialized overlay file identity mismatch: {relative}")
    for entry in payload.get("source_only_files", []):
        relative = entry["path"]
        target = source / relative
        if sha256(target) != entry["sha256"] or target.stat().st_size != entry["bytes"]:
            raise SystemExit(f"source-only file identity mismatch: {relative}")


def main() -> int:
    args = parse_args()
    source = args.source.resolve(strict=True)
    overlay = args.overlay.resolve()
    manifest = args.manifest.resolve()
    patch = args.patch.resolve()
    head = str(run(source, "rev-parse", "HEAD")).strip()
    parent = str(run(source, "rev-parse", args.parent)).strip()
    upstream = str(run(source, "rev-parse", args.upstream)).strip()
    if upstream != UPSTREAM_COMMIT:
        raise SystemExit(f"upstream must be {UPSTREAM_COMMIT}, got {upstream}")
    subprocess.run(
        ["git", "-C", str(source), "merge-base", "--is-ancestor", upstream, parent],
        check=True,
    )
    status = str(run(source, "status", "--porcelain"))
    if status:
        raise SystemExit(f"source worktree is dirty:\n{status}")

    name_status = str(
        run(source, "diff", "--name-status", "--find-renames", f"{parent}..{head}")
    )
    overlay_changes: list[tuple[str, str]] = []
    source_only: list[dict[str, Any]] = []
    for raw in name_status.splitlines():
        fields = raw.split("\t")
        state = fields[0]
        relative = fields[-1]
        if state.startswith("D"):
            raise SystemExit(f"materializer cannot represent deletion: {relative}")
        if relative.startswith("vllm/"):
            overlay_changes.append((state, relative))
        elif relative.startswith("tests/"):
            source_only.append(file_record(source, relative, state))
        else:
            raise SystemExit(f"unadmitted non-vLLM/non-test source change: {relative}")
    if not overlay_changes:
        raise SystemExit("no vLLM files changed after parent")

    if overlay.exists():
        shutil.rmtree(overlay)
    overlay.mkdir(parents=True)

    files: list[dict[str, Any]] = []
    for state, relative in sorted(overlay_changes, key=lambda item: item[1]):
        source_path = source / relative
        record = file_record(source, relative, state)
        target = overlay / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target, follow_symlinks=False)
        files.append(record)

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
    atomic_write(patch, patch_bytes)

    payload = {
        "schema_version": 2,
        "materializer_version": MATERIALIZER_VERSION,
        "overlay_version": OVERLAY_VERSION,
        "upstream_commit": upstream,
        "existing_parent_commit": parent,
        "integrated_source_commit": head,
        "overlay_files": files,
        "source_only_files": sorted(source_only, key=lambda entry: entry["path"]),
        "cumulative_patch": {
            "path": f"recipe/patches/{patch.name}",
            "sha256": sha256(patch),
            "bytes": patch.stat().st_size,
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
    manifest_bytes = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    atomic_write(manifest, manifest_bytes)
    verify_manifest(source, overlay, manifest, patch)
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
