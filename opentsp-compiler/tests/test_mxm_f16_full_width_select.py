"""Regression tests for full-width F16 MXM tail-mask elision
(compiler/lib/IR/DeviceContract.cpp).

Verifies against the exact emitted and executed compiled bundle (zero separate
recompilation, zero mock, zero global monkeypatch) without forcing any specific
instruction issue order:
1. Original c72d754f full-width F16, partial-K F16 (including m=2, ref
   2x321x161), and F32 apx/strict m=2 cases with exact original RNG streams,
   plus additive multi-K full-width, m=3 NaN, and neighbor +inf poison cases.
2. Passive thread-scoped sys.setprofile observation on the real
   coordinator._assemble_all code object (chained to any prior profiler and
   always restored in finally).
3. Unambiguous closed 1-to-1 ordered join of the winning bundle across
   (assembly SHA-256s, object_digests, decoded ELF bytes, image_bytes, and
   aggregated manifest stats['abc'] == emitted MXM.ABC count).
4. Exact dtype, shape, and raw IEEE-754 .tobytes() checks (NaN-mask + raw
   non-NaN bits via same_bits when NaN is present).
"""
import base64
import contextlib
import hashlib
import json
import re
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import tspc.coordinator as coordinator
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

from test_matrix_unit_contraction import (
    F32,
    GEOMETRY,
    element,
    same_bits,
    special_rows,
    special_weight,
    vector_f32,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def aggregate_manifest_stats(manifest: dict) -> dict:
    """Aggregate manifest `stats` across single-image and paged images/launches."""
    totals: dict[str, int] = {}

    def _add(stats_obj):
        if isinstance(stats_obj, dict):
            for k, v in stats_obj.items():
                if isinstance(v, int) and not isinstance(v, bool):
                    totals[k] = totals.get(k, 0) + v

    _add(manifest.get("stats"))
    for img in manifest.get("images") or ():
        if isinstance(img, dict):
            _add(img.get("stats"))
    for launch in manifest.get("launches") or ():
        if not isinstance(launch, dict):
            continue
        _add(launch.get("stats"))
        if launch.get("format") == "opentsp.image-sequence.v1":
            for img in launch.get("images") or ():
                if isinstance(img, dict):
                    _add(img.get("stats"))
    return totals


def count_ots_ops(texts: list[str]) -> dict:
    """Count semantic instructions across all emitted .ots texts (order-independent)."""
    select_f16 = select_f32 = abc_ops = acc_ops = lw_ops = 0
    for text in texts:
        select_f16 += len(re.findall(r"\bselect\.f16\b", text))
        select_f32 += len(re.findall(r"\bselect\.f32\b", text))
        abc_ops += len(re.findall(r"\bMXM\[\d+\]\.ABC\b", text))
        acc_ops += len(re.findall(r"\bMXM\[\d+\]\.ACC\b", text))
        lw_ops += len(re.findall(r"\bMXM\[\d+\]\.LW\b", text))
    return {
        "select_f16": select_f16,
        "select_f32": select_f32,
        "abc_ops": abc_ops,
        "acc_ops": acc_ops,
        "lw_ops": lw_ops,
    }


def verify_bundle_object_digests(bdoc: dict) -> tuple[list[str], list[str], list[bytes], int]:
    """Validate internal consistency of a bundle's assembly/object digest lists and ELF bytes."""
    expected_asm = bdoc.get("assembly")
    expected_obj_digests = bdoc.get("object_digests")
    expected_objs_b64 = bdoc.get("objects")
    expected_image_bytes = bdoc.get("image_bytes")

    if not isinstance(expected_asm, list) or not expected_asm:
        raise AssertionError("bundle missing non-empty ordered `assembly` digest list")
    if not isinstance(expected_obj_digests, list) or len(expected_obj_digests) != len(expected_asm):
        raise AssertionError("bundle `object_digests` length mismatch against `assembly`")
    if not isinstance(expected_objs_b64, list) or len(expected_objs_b64) != len(expected_asm):
        raise AssertionError("bundle `objects` length mismatch against `assembly`")

    decoded_objs = [base64.b64decode(item) for item in expected_objs_b64]
    if [_sha256_bytes(obj) for obj in decoded_objs] != expected_obj_digests:
        raise AssertionError("decoded bundle `objects` SHA-256 mismatch against `object_digests`")
    if sum(len(obj) for obj in decoded_objs) != expected_image_bytes:
        raise AssertionError("decoded bundle `objects` byte sum mismatch against `image_bytes`")
    return expected_asm, expected_obj_digests, decoded_objs, expected_image_bytes


def verify_bundle_artifact_join(
    bdoc: dict,
    captured_texts: list[str],
    captured_objects: list[bytes],
) -> dict:
    """Enforce closed 1-to-1 ordered digest & byte joins (always requires real .ots texts)."""
    expected_asm, expected_obj_digests, decoded_objs, expected_image_bytes = (
        verify_bundle_object_digests(bdoc)
    )
    if len(captured_texts) != len(expected_asm) or len(captured_objects) != len(expected_obj_digests):
        raise AssertionError(
            f"captured count mismatch: texts={len(captured_texts)} objs={len(captured_objects)} "
            f"expected={len(expected_asm)}"
        )
    actual_asm = [_sha256_bytes(t.encode("utf-8")) for t in captured_texts]
    actual_obj_digests = [_sha256_bytes(obj) for obj in captured_objects]
    if actual_asm != expected_asm:
        raise AssertionError(f"captured .ots digest mismatch: got={actual_asm} expected={expected_asm}")
    if actual_obj_digests != expected_obj_digests:
        raise AssertionError(
            f"captured ELF digest mismatch: got={actual_obj_digests} expected={expected_obj_digests}"
        )
    if captured_objects != decoded_objs:
        raise AssertionError("captured ELF bytes differ from bundle `objects`")

    stats = aggregate_manifest_stats(bdoc.get("native_manifest") or {})
    op_counts = count_ots_ops(captured_texts)
    if "abc" in stats and op_counts["abc_ops"] != stats["abc"]:
        raise AssertionError(
            f"emitted MXM.ABC count ({op_counts['abc_ops']}) != manifest stats['abc'] ({stats['abc']})"
        )
    return {
        "stats": stats,
        "op_counts": op_counts,
        "image_bytes": expected_image_bytes,
        "assembly_count": len(expected_asm),
    }


def select_winning_capture(
    bdoc: dict,
    captured_attempts: list[tuple[list[str], list[bytes]]],
) -> tuple[list[str], list[bytes]]:
    """Select the unique capture matching the full winning bundle tuple; reject ambiguity."""
    expected_asm, expected_obj_digests, decoded_objs, expected_image_bytes = (
        verify_bundle_object_digests(bdoc)
    )
    matches = []
    for texts, objects in captured_attempts:
        if (
            len(texts) == len(expected_asm)
            and len(objects) == len(expected_obj_digests)
            and [_sha256_bytes(t.encode("utf-8")) for t in texts] == expected_asm
            and [_sha256_bytes(o) for o in objects] == expected_obj_digests
            and objects == decoded_objs
            and sum(len(o) for o in objects) == expected_image_bytes
        ):
            matches.append((texts, objects))
    if not matches:
        raise AssertionError(
            "could not join any captured _assemble_all attempt to full winning bundle tuple "
            "(assembly, object_digests, objects, image_bytes)"
        )
    ref_texts, ref_objs = matches[0]
    for texts, objects in matches[1:]:
        if texts != ref_texts or objects != ref_objs:
            raise AssertionError("ambiguous winning capture: multiple distinct matches for bundle tuple")
    return ref_texts, ref_objs


def _assert_ieee_outputs(test: unittest.TestCase, got: np.ndarray, want: np.ndarray, label: str):
    """Assert dtype, shape, exact .tobytes() when NaN-free, and exact non-NaN raw bits otherwise."""
    test.assertEqual(got.dtype, want.dtype, f"{label}: dtype mismatch")
    test.assertEqual(got.shape, want.shape, f"{label}: shape mismatch")
    if not np.isnan(want).any():
        test.assertEqual(got.tobytes(), want.tobytes(), f"{label}: raw IEEE bytes mismatch")
    else:
        same_bits(test, got, want, label)


@contextlib.contextmanager
def _observe_assembled_artifacts():
    """Passively observe coordinator._assemble_all via a chained thread-local sys.setprofile."""
    captured: list[tuple[list[str], list[bytes]]] = []
    target_code = coordinator._assemble_all.__code__
    pending: list[tuple[object, list[str]]] = []
    prev_profile = sys.getprofile()

    def _observer(frame, event, arg):
        if frame.f_code is target_code:
            if event == "call":
                raw_texts = frame.f_locals.get("texts")
                pending.append((frame, list(raw_texts) if raw_texts is not None else []))
            elif event == "return" and pending and pending[-1][0] is frame:
                _, saved_texts = pending.pop()
                if isinstance(arg, list):
                    captured.append((saved_texts, [bytes(o) for o in arg]))
        if prev_profile is not None:
            prev_profile(frame, event, arg)

    sys.setprofile(_observer)
    try:
        yield captured
    finally:
        sys.setprofile(prev_profile)


def _compile_and_inspect(graph, inputs, profile, *, approximate_f32_matmul=False):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    with tempfile.TemporaryDirectory() as work:
        with _observe_assembled_artifacts() as captured_attempts:
            bundle = compile_onnx(
                model,
                work_dir=work,
                config=DeploymentConfig(profile=profile, approximate_f32_matmul=approximate_f32_matmul),
            )
        with open(bundle.path, "r", encoding="utf-8") as handle:
            bdoc = json.load(handle)

        win_texts, win_objects = select_winning_capture(bdoc, captured_attempts)
        joined = verify_bundle_artifact_join(bdoc, win_texts, win_objects)
        stats = joined["stats"]
        op_counts = joined["op_counts"]
        matvec_const = stats.get("matvec_const", 0)

        with load(bundle) as program:
            result = program.invoke(inputs)
            outputs = result.outputs
            cycles = result.cycles

        return outputs, {
            "select_f16": op_counts["select_f16"],
            "select_f32": op_counts["select_f32"],
            "abc_ops": op_counts["abc_ops"],
            "acc_ops": op_counts["acc_ops"],
            "lw_ops": op_counts["lw_ops"],
            "mxm": matvec_const,
            "vxm": stats.get("vxm", 0),
            "cycles": cycles,
            "image_bytes": joined["image_bytes"],
            "assembly_count": joined["assembly_count"],
            "raw_stats": stats,
        }


def _make_matmul(x, w, dtype=TensorProto.FLOAT16):
    m, k = x.shape
    _, n = w.shape
    return helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "s03_mm",
        [helper.make_tensor_value_info("x", dtype, [m, k])],
        [helper.make_tensor_value_info("y", dtype, [m, n])],
        [numpy_helper.from_array(w, "w")],
    )


class TestMxmF16FullWidthSelect(unittest.TestCase):
    def test_full_width_f16_elides_needless_select_and_preserves_mxm(self):
        # Original c72d754f single-K-block cases and RNG draw order preserved verbatim.
        rng = np.random.default_rng(24)
        for profile, (lanes, rows) in GEOMETRY.items():
            m, k, n = (4, lanes, rows * 2) if profile == "mini" else (32, lanes, rows * 2)
            with self.subTest(profile=profile, shape=(m, k, n)):
                x = rng.normal(size=(m, k)).astype(np.float16)
                w = (rng.normal(size=(k, n)) / np.sqrt(k)).astype(np.float16)
                x[0, 0], x[0, -1] = np.float16(-0.0), np.float16(65504.0)
                x[1, k - 1], w[k - 1, 0] = np.float16(np.inf), np.float16(1.0)
                x[2, k - 1], w[k - 1, 1] = np.float16(0.0), np.float16(np.inf)
                x[3, k - 1], w[k - 1, 2] = np.float16(-np.inf), np.float16(-1.0)
                x[0, 1], w[1, 3] = np.float16(-0.0), np.float16(0.0)
                w[:, 4] = np.float16(-0.0)
                out, info = _compile_and_inspect(_make_matmul(x, w, TensorProto.FLOAT16), {"x": x}, profile)
                self.assertGreater(info["mxm"], 0, f"{profile}: F16 MXM eligibility lost")
                self.assertGreater(info["abc_ops"], 0, f"{profile}: missing emitted MXM.ABC")
                self.assertGreater(info["acc_ops"], 0, f"{profile}: missing emitted MXM.ACC")
                self.assertEqual(info["select_f16"], 0, f"{profile}: needless select.f16 emitted on full-width F16")
                want = np.array(
                    [[element(x[i], w[:, j], lanes, half=True) for j in range(n)] for i in range(m)], F32
                ).astype(np.float16)
                _assert_ieee_outputs(self, out["y"], want, f"{profile} full_width {(m, k, n)}")

        # Additive multi-K-block full-width aligned cases with explicit NaN (distinct RNG stream).
        rng_multi = np.random.default_rng(27)
        for profile, (lanes, rows) in GEOMETRY.items():
            m, k, n = 4, lanes * 2, rows
            with self.subTest(profile=profile, shape=(m, k, n), case="multi_k_nan"):
                x = rng_multi.normal(size=(m, k)).astype(np.float16)
                w = (rng_multi.normal(size=(k, n)) / np.sqrt(k)).astype(np.float16)
                x[0, 0], x[1, -1], x[2, 0] = np.float16(-0.0), np.float16(np.inf), np.float16(np.nan)
                w[:, 0] = np.float16(-0.0)
                out, info = _compile_and_inspect(_make_matmul(x, w, TensorProto.FLOAT16), {"x": x}, profile)
                self.assertGreater(info["mxm"], 0, f"{profile} multi_k: F16 MXM eligibility lost")
                self.assertGreater(info["abc_ops"], 0, f"{profile} multi_k: missing emitted MXM.ABC")
                self.assertGreater(info["acc_ops"], 0, f"{profile} multi_k: missing emitted MXM.ACC")
                self.assertEqual(info["select_f16"], 0, f"{profile} multi_k: needless select.f16 emitted")
                want = np.array(
                    [[element(x[i], w[:, j], lanes, half=True) for j in range(n)] for i in range(m)], F32
                ).astype(np.float16)
                _assert_ieee_outputs(self, out["y"], want, f"{profile} multi_k {(m, k, n)}")

    def test_partial_k_boundary_f16_keeps_select_and_zero_sign_semantics(self):
        # Original c72d754f m=2 cases (including ref 2x321x161, 2x319x161, 2x2x2) and RNG stream.
        rng = np.random.default_rng(25)
        for profile, (lanes, rows) in GEOMETRY.items():
            for k in (2, lanes - 1, lanes + 1):
                m, n = 2, 2 if k == 2 else rows + 1
                with self.subTest(profile=profile, shape=(m, k, n)):
                    x = rng.normal(size=(m, k)).astype(np.float16)
                    w = (rng.normal(size=(k, n)) / np.sqrt(k)).astype(np.float16)
                    x[0, :] = np.float16(-0.0)
                    w[:, 0] = np.float16(1.0)
                    x[1, 0], x[1, -1] = np.float16(np.inf), np.float16(-np.inf)
                    w[0, 1], w[-1, 1] = np.float16(1.0), np.float16(1.0)
                    out, info = _compile_and_inspect(_make_matmul(x, w, TensorProto.FLOAT16), {"x": x}, profile)
                    self.assertGreater(info["mxm"], 0, f"{profile} k={k}: F16 MXM eligibility lost")
                    self.assertGreater(info["abc_ops"], 0, f"{profile} k={k}: missing emitted MXM.ABC")
                    self.assertGreater(info["acc_ops"], 0, f"{profile} k={k}: missing emitted MXM.ACC")
                    self.assertGreater(info["select_f16"], 0, f"{profile} k={k}: partial-K tail select.f16 missing")
                    want = np.array(
                        [[element(x[i], w[:, j], lanes, half=True) for j in range(n)] for i in range(m)], F32
                    ).astype(np.float16)
                    _assert_ieee_outputs(self, out["y"], want, f"{profile} partial_k k={k}")

        # Additive m=3 NaN cases (distinct RNG stream, preserves original m=2 cases above).
        rng_nan = np.random.default_rng(28)
        for profile, (lanes, rows) in GEOMETRY.items():
            for k in (2, lanes - 1, lanes + 1):
                m, n = 3, 2 if k == 2 else rows + 1
                with self.subTest(profile=profile, shape=(m, k, n), case="m3_nan"):
                    x = rng_nan.normal(size=(m, k)).astype(np.float16)
                    w = (rng_nan.normal(size=(k, n)) / np.sqrt(k)).astype(np.float16)
                    x[0, :] = np.float16(-0.0)
                    w[:, 0] = np.float16(1.0)
                    x[1, 0], x[1, -1] = np.float16(np.inf), np.float16(-np.inf)
                    w[0, 1], w[-1, 1] = np.float16(1.0), np.float16(1.0)
                    x[2, 0] = np.float16(np.nan)
                    out, info = _compile_and_inspect(_make_matmul(x, w, TensorProto.FLOAT16), {"x": x}, profile)
                    self.assertGreater(info["mxm"], 0, f"{profile} m3 k={k}: F16 MXM eligibility lost")
                    self.assertGreater(info["select_f16"], 0, f"{profile} m3 k={k}: tail select.f16 missing")
                    want = np.array(
                        [[element(x[i], w[:, j], lanes, half=True) for j in range(n)] for i in range(m)], F32
                    ).astype(np.float16)
                    _assert_ieee_outputs(self, out["y"], want, f"{profile} partial_k_m3 k={k}")

        # Additive neighbor-lane +inf poison test via Slice (distinct RNG stream).
        rng_poison = np.random.default_rng(29)
        for profile, (lanes, rows) in GEOMETRY.items():
            with self.subTest(profile=profile, case="neighbor_nonfinite_poison"):
                m, k_full, k_live, n = 2, lanes, lanes - 1, 2
                x_full = rng_poison.normal(size=(m, k_full)).astype(np.float16)
                x_full[:, -1] = np.float16(np.inf)
                w = (rng_poison.normal(size=(k_live, n)) / np.sqrt(k_live)).astype(np.float16)
                w[:, 0] = np.float16(1.0)
                graph = helper.make_graph(
                    [
                        helper.make_node("Slice", ["x_full", "starts", "ends", "axes"], ["x_slice"]),
                        helper.make_node("MatMul", ["x_slice", "w"], ["y"]),
                    ],
                    "s03_poison_mm",
                    [helper.make_tensor_value_info("x_full", TensorProto.FLOAT16, [m, k_full])],
                    [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [m, n])],
                    [
                        numpy_helper.from_array(np.array([0], np.int64), "starts"),
                        numpy_helper.from_array(np.array([k_live], np.int64), "ends"),
                        numpy_helper.from_array(np.array([1], np.int64), "axes"),
                        numpy_helper.from_array(w, "w"),
                    ],
                )
                out, info = _compile_and_inspect(graph, {"x_full": x_full}, profile)
                self.assertGreater(info["mxm"], 0, f"{profile} poison: F16 MXM eligibility lost")
                self.assertGreater(info["select_f16"], 0, f"{profile} poison: tail select.f16 missing")
                want = np.array(
                    [[element(x_full[i, :k_live], w[:, j], lanes, half=True) for j in range(n)] for i in range(m)],
                    F32,
                ).astype(np.float16)
                _assert_ieee_outputs(self, out["y"], want, f"{profile} neighbor_nonfinite_poison")

    def test_f32_fast_approx_and_strict_controls(self):
        # Original c72d754f m=2 cases and RNG stream preserved verbatim.
        rng = np.random.default_rng(26)
        for profile, (lanes, rows) in GEOMETRY.items():
            m, k, n = 2, lanes, 2
            x = special_rows(rng, m, k)
            w = special_weight(rng, k, 6)[:, :n].copy()
            w[:, 0], w[:, 1] = F32(0.5), F32(-0.25)
            with self.subTest(profile=profile, mode="apx_f32", m=m):
                out, info = _compile_and_inspect(
                    _make_matmul(x, w, TensorProto.FLOAT), {"x": x}, profile, approximate_f32_matmul=True
                )
                self.assertGreater(info["mxm"], 0, f"{profile}: apx F32 MXM eligibility lost")
                self.assertGreater(info["abc_ops"], 0, f"{profile}: apx F32 missing emitted MXM.ABC")
                want = np.array(
                    [[element(x[i], w[:, j], lanes, half=False) for j in range(n)] for i in range(m)], F32
                )
                _assert_ieee_outputs(self, out["y"], want, f"{profile} apx_f32 m=2")
            with self.subTest(profile=profile, mode="strict_f32", m=m):
                out, info = _compile_and_inspect(
                    _make_matmul(x, w, TensorProto.FLOAT), {"x": x}, profile, approximate_f32_matmul=False
                )
                self.assertEqual(info["mxm"], 0, f"{profile}: strict F32 unexpectedly used MXM")
                self.assertEqual(info["abc_ops"], 0, f"{profile}: strict F32 unexpectedly emitted MXM.ABC")
                want_vec = np.array([[vector_f32(x[i], w[:, j]) for j in range(n)] for i in range(m)], F32)
                _assert_ieee_outputs(self, out["y"], want_vec, f"{profile} strict_f32 m=2")

        # Additive m=3 cases exercising special_rows's m>2 NaN row (distinct RNG stream).
        rng_nan = np.random.default_rng(30)
        for profile, (lanes, rows) in GEOMETRY.items():
            m, k, n = 3, lanes, 2
            x = special_rows(rng_nan, m, k)
            w = special_weight(rng_nan, k, 6)[:, :n].copy()
            w[:, 0], w[:, 1] = F32(0.5), F32(-0.25)
            with self.subTest(profile=profile, mode="apx_f32", m=m):
                out, info = _compile_and_inspect(
                    _make_matmul(x, w, TensorProto.FLOAT), {"x": x}, profile, approximate_f32_matmul=True
                )
                self.assertGreater(info["mxm"], 0, f"{profile} m=3: apx F32 MXM eligibility lost")
                self.assertGreater(info["abc_ops"], 0, f"{profile} m=3: apx F32 missing emitted MXM.ABC")
                want = np.array(
                    [[element(x[i], w[:, j], lanes, half=False) for j in range(n)] for i in range(m)], F32
                )
                _assert_ieee_outputs(self, out["y"], want, f"{profile} apx_f32 m=3")
            with self.subTest(profile=profile, mode="strict_f32", m=m):
                out, info = _compile_and_inspect(
                    _make_matmul(x, w, TensorProto.FLOAT), {"x": x}, profile, approximate_f32_matmul=False
                )
                self.assertEqual(info["mxm"], 0, f"{profile} m=3: strict F32 unexpectedly used MXM")
                self.assertEqual(info["abc_ops"], 0, f"{profile} m=3: strict F32 unexpectedly emitted MXM.ABC")
                want_vec = np.array([[vector_f32(x[i], w[:, j]) for j in range(n)] for i in range(m)], F32)
                _assert_ieee_outputs(self, out["y"], want_vec, f"{profile} strict_f32 m=3")


if __name__ == "__main__":
    unittest.main()
