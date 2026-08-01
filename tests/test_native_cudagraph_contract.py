#!/usr/bin/env python3
"""Static contracts for the native, fail-closed CUDA graph selector."""

from __future__ import annotations

import hashlib
import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_env(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("export "):
            continue
        key, value = line.split("=", 1)
        result[key] = value
    return result


class NativeCUDAGraphContract(unittest.TestCase):
    def setUp(self) -> None:
        self.launcher = (ROOT / "scripts/run-dspark-dual-gb10.sh").read_text()
        self.preflight = (ROOT / "scripts/preflight_capabilities.py").read_text()
        self.gate = (ROOT / "scripts/runtime_gate.py").read_text()
        self.production = parse_env(
            ROOT / "profiles/dspark-r0b0tlab-production.env"
        )

    def test_production_profile_is_regular_strict_and_k6(self) -> None:
        self.assertEqual(self.production["ENFORCE_EAGER"], "0")
        self.assertEqual(self.production["CUDAGRAPH_IMPLEMENTATION"], "regular")
        self.assertEqual(self.production["CUDAGRAPH_STRICT"], "1")
        self.assertEqual(self.production["MTP_NUM_TOKENS"], "6")
        self.assertEqual(self.production["VLLM_USE_AOT_COMPILE"], "0")
        self.assertEqual(self.production["VLLM_DISABLE_COMPILE_CACHE"], "1")
        self.assertNotIn("VLLM_USE_BREAKABLE_CUDAGRAPH", self.production)

    def test_breakable_ab_differs_only_by_selector(self) -> None:
        breakable = parse_env(
            ROOT / "profiles/dspark-r0b0tlab-breakable-ab.env"
        )
        self.assertEqual(breakable["CUDAGRAPH_IMPLEMENTATION"], "breakable")
        self.assertEqual(breakable["CUDAGRAPH_STRICT"], "1")
        regular_without_selector = dict(self.production)
        breakable_without_selector = dict(breakable)
        regular_without_selector.pop("CUDAGRAPH_IMPLEMENTATION")
        breakable_without_selector.pop("CUDAGRAPH_IMPLEMENTATION")
        self.assertEqual(regular_without_selector, breakable_without_selector)

    def test_optimization_candidates_each_change_one_variable(self) -> None:
        cases = {
            "dspark-r0b0tlab-throughput-candidate.env": (
                "PERFORMANCE_MODE",
                "throughput",
            ),
            "dspark-r0b0tlab-interactivity-candidate.env": (
                "PERFORMANCE_MODE",
                "interactivity",
            ),
            "dspark-r0b0tlab-o3-candidate.env": ("OPTIMIZATION_LEVEL", "3"),
        }
        for name, (changed_key, expected_value) in cases.items():
            candidate = parse_env(ROOT / "profiles" / name)
            changes = {
                key: value
                for key, value in candidate.items()
                if self.production.get(key) != value
            }
            self.assertEqual(changes, {changed_key: expected_value})

    def test_eager_profile_requires_explicit_opt_in(self) -> None:
        eager = parse_env(
            ROOT / "profiles/dspark-r0b0tlab-eager-diagnostic.env"
        )
        self.assertEqual(eager["ALLOW_EXPERIMENTAL_PROFILE"], "1")
        self.assertEqual(eager["ENFORCE_EAGER"], "1")
        self.assertEqual(eager["CUDAGRAPH_STRICT"], "0")

    def test_one_million_profile_retains_native_contract(self) -> None:
        long_context = parse_env(ROOT / "profiles/dspark-r0b0tlab-1m.env")
        self.assertEqual(long_context["MAX_MODEL_LEN"], "1048576")
        self.assertEqual(long_context["MTP_NUM_TOKENS"], "6")
        self.assertEqual(long_context["CUDAGRAPH_IMPLEMENTATION"], "regular")
        self.assertEqual(long_context["CUDAGRAPH_STRICT"], "1")
        self.assertEqual(long_context["ENFORCE_EAGER"], "0")
        self.assertNotIn("VLLM_USE_BREAKABLE_CUDAGRAPH", long_context)

    def test_launcher_uses_native_json_not_legacy_env(self) -> None:
        self.assertIn('CUDAGRAPH_IMPLEMENTATION="${CUDAGRAPH_IMPLEMENTATION:-regular}"', self.launcher)
        self.assertIn('CUDAGRAPH_STRICT="${CUDAGRAPH_STRICT:-1}"', self.launcher)
        self.assertIn("COMPILATION_CONFIG_JSON", self.launcher)
        self.assertIn("cudagraph_implementation", self.launcher)
        self.assertIn("cudagraph_strict", self.launcher)
        self.assertIn("--compilation-config '${COMPILATION_CONFIG_JSON}'", self.launcher)
        self.assertIn('-e VLLM_USE_AOT_COMPILE="${VLLM_USE_AOT_COMPILE}"', self.launcher)
        self.assertIn('-e VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE}"', self.launcher)
        self.assertNotRegex(
            self.launcher,
            r"-e\s+VLLM_USE_BREAKABLE_CUDAGRAPH|BREAKABLE_CUDAGRAPH=",
        )

    def test_launcher_has_native_capability_preflight(self) -> None:
        self.assertIn("NATIVE_CUDAGRAPH_SELECTOR_PRESENT", self.launcher)
        self.assertIn("preflight_capabilities.py", self.launcher)
        self.assertIn("CompilationConfig", self.preflight)
        self.assertIn("selector = CUDAGraphImplementation(args.expected_selector)", self.preflight)
        self.assertIn("cudagraph_implementation=selector", self.preflight)
        self.assertIn('strict = args.expected_strict == "1"', self.preflight)
        self.assertIn("cudagraph_strict=strict", self.preflight)

    def test_launcher_production_fail_closed_contract(self) -> None:
        self.assertIn("CUDAGRAPH_IMPLEMENTATION", self.launcher)
        self.assertIn("CUDAGRAPH_STRICT", self.launcher)
        self.assertRegex(
            self.launcher,
            r"CUDAGRAPH_IMPLEMENTATION.*regular",
        )
        self.assertRegex(self.launcher, r"CUDAGRAPH_STRICT.*1")
        self.assertRegex(self.launcher, r"ENFORCE_EAGER.*0")

    def test_runtime_gate_schema_and_required_markers(self) -> None:
        self.assertRegex(self.gate, r'"schema_version"\s*:\s*2')
        for marker in (
            "CUDA_GRAPH_RUNTIME",
            "requested=regular",
            "resolved=regular",
            "breakable=false",
            "enforce_eager=false",
            "CUDA_GRAPH_CAPTURE implementation=regular status=complete",
            "CUDA_GRAPH_REPLAY implementation=regular status=observed",
            "CUDA_GRAPH_AUXILIARY implementation=breakable component=dflash",
            "DSpark",
            "nvfp4_ds_mla",
            "B12X",
            "NET/IB",
        ):
            self.assertIn(marker, self.gate)

    def test_runtime_gate_forbids_fallbacks(self) -> None:
        for marker in (
            "Breakable CUDA graph enabled",
            "implementation=breakable",
            "resolved=breakable",
            "enforce_eager=true",
            "Cudagraph is disabled under eager mode",
            "decode_mode=NONE",
            "fallback to eager",
            "fallback to breakable",
            "Marlin",
            "emulation",
        ):
            self.assertIn(marker, self.gate)

    def test_runtime_gate_records_runtime_identity(self) -> None:
        for field in (
            "image_id",
            "source_revision",
            "model_revision",
            "vllm_version",
            "serialized_compilation_config",
            "cudagraph_implementation",
            "cudagraph_mode",
            "enforce_eager",
            "runtime_audit_manifest_sha256",
            "runtime_audit_manifest_read_only",
            "--expected-runtime-audit-manifest-sha256",
            "optimization_level_present",
            "performance_mode_present",
            "dsv4_multi_stream_pid1_entries",
            "--expected-optimization-level",
            "--expected-performance-mode",
            "--expected-cudagraph-mode",
        ):
            self.assertIn(field, self.gate)

    def test_runtime_gate_records_and_requires_expected_cudagraph_mode(self) -> None:
        self.assertIn("authoritative_cuda_graph_runtime", self.gate)
        self.assertIn('"cudagraph_mode_expected": args.expected_cudagraph_mode', self.gate)
        self.assertIn('resolved_runtime["mode"] != args.expected_cudagraph_mode', self.gate)
        self.assertIn('"FULL_DECODE_ONLY"', self.gate)

    def test_runtime_gate_uses_worker_mode_not_later_parent_marker(self) -> None:
        gate = runpy.run_path(str(ROOT / "scripts/runtime_gate.py"))
        parse_runtime = gate["authoritative_cuda_graph_runtime"]
        logs = "\n".join(
            (
                "(APIServer pid=1) CUDA_GRAPH_RUNTIME requested=regular "
                "resolved=regular mode=FULL decode_mode=FULL breakable=false "
                "enforce_eager=false strict=true",
                "(Worker_TP0 pid=2) CUDA_GRAPH_RUNTIME requested=regular "
                "resolved=regular mode=FULL_DECODE_ONLY decode_mode=FULL "
                "breakable=false enforce_eager=false strict=true",
                "(EngineCore pid=3) CUDA_GRAPH_RUNTIME requested=regular "
                "resolved=regular mode=FULL decode_mode=FULL breakable=false "
                "enforce_eager=false strict=true",
            )
        )
        self.assertEqual(parse_runtime(logs)["mode"], "FULL_DECODE_ONLY")

    def test_runtime_gate_quotes_remote_commands(self) -> None:
        self.assertIn("import shlex", self.gate)
        self.assertIn('["ssh", host, "--", shlex.join(command)]', self.gate)

    def test_runtime_gate_compares_compilation_json_semantically(self) -> None:
        gate = runpy.run_path(str(ROOT / "scripts/runtime_gate.py"))
        command_has_json_option = gate["command_has_json_option"]
        expected = {
            "cudagraph_implementation": "regular",
            "cudagraph_strict": True,
            "cudagraph_copy_inputs": True,
        }
        reordered = (
            "serve --compilation-config "
            "'{\"cudagraph_strict\":true,"
            "\"cudagraph_copy_inputs\":true,"
            "\"cudagraph_implementation\":\"regular\"}'"
        )
        self.assertTrue(
            command_has_json_option(
                reordered, "--compilation-config", expected
            )
        )
        self.assertFalse(
            command_has_json_option("serve", "--compilation-config", expected)
        )
        self.assertFalse(
            command_has_json_option(
                "serve --compilation-config '{bad json}'",
                "--compilation-config",
                expected,
            )
        )
        self.assertFalse(
            command_has_json_option(
                f"{reordered} --compilation-config '{{\"x\":1}}'",
                "--compilation-config",
                expected,
            )
        )

    def test_runtime_audit_expectation_is_pinned_and_mounted_read_only(self) -> None:
        expected = "9690a7cb1b1ace2fe74652ab0b9c3cc59dd3c00987e4e2df4f17f9e247969140"
        manifest = ROOT / "recipe/runtime-manifest.vllm-sm121.3.json"
        self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), expected)
        self.assertIn(expected, self.launcher)
        self.assertIn(":/opt/r0b0tlab/runtime-manifest.json:ro", self.launcher)

    def test_dsv4_multi_stream_policy_is_pinned_and_forwarded(self) -> None:
        for profile in ("production", "breakable-ab"):
            text = (ROOT / f"profiles/dspark-r0b0tlab-{profile}.env").read_text()
            self.assertIn("VLLM_DSV4_ENABLE_MULTI_STREAM=0", text)
        self.assertIn(
            '-e VLLM_DSV4_ENABLE_MULTI_STREAM="${VLLM_DSV4_ENABLE_MULTI_STREAM}"',
            self.launcher,
        )
        self.assertIn("VLLM_DSV4_ENABLE_MULTI_STREAM=0", self.gate)

    def test_image_contract_bumps_local_version_and_selector_label(self) -> None:
        dockerfile = (ROOT / "recipe/Dockerfile.production-knownfix").read_text()
        self.assertIn("0.26.0+dspark.sm121.3", dockerfile)
        self.assertIn("io.r0b0tlab.cudagraph.selector", dockerfile)
        self.assertIn("native-v1", dockerfile)
        self.assertNotRegex(
            dockerfile,
            r"ENV[\s\S]{0,200}VLLM_USE_BREAKABLE_CUDAGRAPH",
        )

    def test_manifest_is_bound_to_native_integrated_source(self) -> None:
        manifest = json.loads((ROOT / "recipe/knownfix-manifest.json").read_text())
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(manifest["materializer_version"], "2")
        self.assertEqual(manifest["overlay_version"], "native-cudagraph-v1")
        self.assertRegex(manifest["integrated_source_commit"], r"^[0-9a-f]{40}$")
        paths = {entry["path"] for entry in manifest["overlay_files"]}
        for required in (
            "vllm/config/compilation.py",
            "vllm/config/vllm.py",
            "vllm/compilation/breakable_cudagraph.py",
            "vllm/v1/cudagraph_dispatcher.py",
        ):
            self.assertIn(required, paths)

    def test_breakable_dflash_source_exception_is_release_forbidden(self) -> None:
        cudagraph_utils = (
            ROOT
            / "recipe/knownfix-overlay/vllm/v1/worker/gpu/cudagraph_utils.py"
        ).read_text()
        dflash_speculator = (
            ROOT
            / "recipe/knownfix-overlay/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py"
        ).read_text()
        for fragment in (
            "breakable_eager_auxiliary_component: str | None = None",
            "explicit breakable selector and CUDAGraphMode.NONE",
            "CUDA_GRAPH_AUXILIARY implementation=breakable component=%s ",
            "mode=eager reason=piecewise_unsupported",
        ):
            self.assertIn(fragment, cudagraph_utils)
        self.assertIn('"dflash" if breakable_selected else None', dflash_speculator)

        gate = runpy.run_path(str(ROOT / "scripts/runtime_gate.py"))
        eager_marker = (
            "CUDA_GRAPH_AUXILIARY implementation=breakable "
            "component=dflash mode=eager"
        )
        self.assertIn(eager_marker, gate["BREAKABLE_FORBIDDEN_MARKERS"])
        self.assertNotIn(eager_marker, gate["BREAKABLE_RUNTIME_MARKERS"])
        self.assertIn(
            "Capturing model for DSpark speculator...",
            gate["BREAKABLE_RUNTIME_MARKERS"],
        )

    def test_profiles_never_contain_legacy_selector(self) -> None:
        offenders = []
        for path in (ROOT / "profiles").glob("*.env"):
            if "VLLM_USE_BREAKABLE_CUDAGRAPH" in path.read_text():
                offenders.append(path.name)
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
