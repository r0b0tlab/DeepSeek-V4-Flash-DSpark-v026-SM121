#!/usr/bin/env python3
"""Deterministically update an installed vLLM PEP 440 local version."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import shutil
import sys
from pathlib import Path

from packaging.version import Version


def record_hash(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).decode().rstrip("=")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-version", required=True)
    parser.add_argument("--to-version", required=True)
    args = parser.parse_args()

    distribution = importlib.metadata.distribution("vllm")
    if distribution.version != args.from_version:
        raise SystemExit(
            f"installed vLLM is {distribution.version!r}, expected {args.from_version!r}"
        )
    old_root = Path(str(distribution._path)).resolve(strict=True)  # noqa: SLF001
    if old_root.is_symlink() or not old_root.name.endswith(".dist-info"):
        raise SystemExit(f"unsafe vLLM dist-info path: {old_root}")
    if args.from_version not in old_root.name:
        raise SystemExit("dist-info directory does not contain the old version")
    new_root = old_root.with_name(old_root.name.replace(args.from_version, args.to_version))
    if new_root.exists():
        raise SystemExit(f"target dist-info already exists: {new_root}")

    # OverlayFS cannot rename a lower-layer dist-info directory into the
    # writable layer (EXDEV). Copy it into the upper layer, then remove the
    # old path so the image records a whiteout instead of a cross-device move.
    shutil.copytree(old_root, new_root)
    shutil.rmtree(old_root)

    metadata_path = new_root / "METADATA"
    metadata = metadata_path.read_text(encoding="utf-8")
    old_line = f"Version: {args.from_version}\n"
    new_line = f"Version: {args.to_version}\n"
    if metadata.count(old_line) != 1:
        raise SystemExit("METADATA does not contain exactly one old Version field")
    metadata_path.write_text(metadata.replace(old_line, new_line), encoding="utf-8")

    version_path = new_root.parent / "vllm" / "_version.py"
    if version_path.is_symlink() or not version_path.is_file():
        raise SystemExit(f"unsafe/missing vLLM generated version file: {version_path}")
    version_source = version_path.read_text(encoding="utf-8")
    old_assignment = f"__version__ = version = {args.from_version!r}"
    new_assignment = f"__version__ = version = {args.to_version!r}"
    if version_source.count(old_assignment) != 1:
        raise SystemExit("vllm/_version.py does not contain exactly one old version")
    old = Version(args.from_version)
    new = Version(args.to_version)
    old_tuple = old.release + ((old.local,) if old.local else ())
    new_tuple = new.release + ((new.local,) if new.local else ())
    old_tuple_assignment = f"__version_tuple__ = version_tuple = {old_tuple!r}"
    new_tuple_assignment = f"__version_tuple__ = version_tuple = {new_tuple!r}"
    if version_source.count(old_tuple_assignment) != 1:
        raise SystemExit("vllm/_version.py does not contain exactly one old version tuple")
    version_path.write_text(
        version_source.replace(old_assignment, new_assignment).replace(
            old_tuple_assignment, new_tuple_assignment
        ),
        encoding="utf-8",
    )

    record_path = new_root / "RECORD"
    rows: list[list[str]] = []
    if record_path.is_file():
        with record_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        old_name = old_root.name
        new_name = new_root.name
        for row in rows:
            if not row:
                continue
            if row[0].startswith(f"{old_name}/"):
                row[0] = f"{new_name}/{row[0][len(old_name) + 1:]}"
            target = new_root.parent / row[0]
            if row[0] == f"{new_name}/RECORD":
                row[1:] = ["", ""]
            elif target.is_file() and row[0] in {
                f"{new_name}/METADATA",
                "vllm/_version.py",
            }:
                row[1:] = [record_hash(target), str(target.stat().st_size)]
        with record_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle, lineterminator="\n").writerows(rows)

    print(f"VLLM_LOCAL_VERSION_UPDATED {args.from_version} -> {args.to_version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
