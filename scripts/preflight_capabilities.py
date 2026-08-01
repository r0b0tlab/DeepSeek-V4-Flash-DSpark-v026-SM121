#!/usr/bin/env python3
"""Fail-closed in-image native CUDA-graph and SM121 capability preflight."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys


def fail(message: str) -> None:
    raise RuntimeError(message)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-vllm-version", required=True)
    parser.add_argument("--expected-selector", choices=("regular", "breakable"), required=True)
    parser.add_argument("--expected-strict", choices=("0", "1"), required=True)
    args = parser.parse_args()

    try:
        import torch
        from vllm.config import CompilationConfig, CUDAGraphImplementation

        machine = platform.machine()
        if machine != "aarch64":
            fail(f"machine is {machine!r}, expected 'aarch64'")
        version = importlib.metadata.version("vllm")
        if version != args.expected_vllm_version:
            fail(f"vLLM version is {version!r}, expected {args.expected_vllm_version!r}")
        if not torch.cuda.is_available():
            fail("CUDA is unavailable")
        if torch.cuda.device_count() != 1:
            fail(f"expected exactly one local GB10, found {torch.cuda.device_count()}")
        capability = torch.cuda.get_device_capability(0)
        if capability != (12, 1):
            fail(f"device capability is {capability}, expected (12, 1)")
        device_name = torch.cuda.get_device_name(0)
        if "GB10" not in device_name:
            fail(f"device is {device_name!r}, expected GB10")

        selector = CUDAGraphImplementation(args.expected_selector)
        strict = args.expected_strict == "1"
        config = CompilationConfig(
            cudagraph_implementation=selector,
            cudagraph_strict=strict,
        )
        if config.cudagraph_implementation is not selector:
            fail("CompilationConfig did not retain the native selector")
        if config.cudagraph_strict is not strict:
            fail("CompilationConfig did not retain strictness")

        legacy = os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH")
        if legacy not in (None, ""):
            fail("normal native preflight received a nonempty legacy selector")

        result = {
            "status": "PASS",
            "machine": machine,
            "device_name": device_name,
            "device_capability": list(capability),
            "device_count": torch.cuda.device_count(),
            "vllm_version": version,
            "cudagraph_implementation": selector.value,
            "cudagraph_strict": strict,
            "legacy_selector_state": "absent" if legacy is None else "inherited-empty",
        }
    except Exception as exc:
        print(f"NATIVE_CUDAGRAPH_CAPABILITY_FAIL: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, sort_keys=True))
    print("NATIVE_CUDAGRAPH_SELECTOR_PRESENT")
    print("NATIVE_CUDAGRAPH_CAPABILITY_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
