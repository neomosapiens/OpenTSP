"""Offline CPU regression tests for ONNX Loop omitted-condition vs termination-guard semantics.

Per installed ONNX 1.23.2 schema `onnx.defs.get_schema("Loop", 18).doc`:
  - `(trip_count, "")` is analogous to a `for` loop (`for (int i=0; i < trip_count; ++i)`):
    `cond_out` MUST be ignored for loop termination.
  - `(trip_count, cond)` runs `for (int i=0; i < trip_count && cond; ++i)`:
    both initial `cond` and each iteration's `cond_out` gate execution.

Spec ambiguity note (recorded explicitly):
  - When `cond` input is omitted (`""`), the ONNX 1.23.2 doc states `cond` is
    "also a loop-carried dependency for the body graph" while its mode table shows
    `cond = ...; // ignored`. It does not specify `cond_in` for `i == 0` (initialized
    to `True` here) or whether `i >= 1` carries the prior `cond_out` (Option A,
    implemented by `tspc.regions.expand`) vs stays `True` (Option B).
  - Upstream `onnx.reference 1.23.2` (`op_loop.py`) treats omitted `cond` as falsy
    and executes 0 iterations, so absent-`cond` assertions compare against an
    independent spec oracle rather than `ReferenceEvaluator(original)`.
"""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx import reference

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import regions  # noqa: E402
from tspc.semantic import import_program  # noqa: E402


def _make_loop_model(trips, supply_cond, body, carry_infos, *, value_int=False):
    in_names = ["M", "cond" if supply_cond else ""] + [v.name for v in carry_infos]
    out_names = [f"out_{v.name}" for v in carry_infos]
    graph_inputs = ([h.make_tensor_value_info("cond", T.BOOL, [])] if supply_cond else []) + list(carry_infos)
    graph_outputs = [
        h.make_tensor_value_info(
            name,
            v.type.tensor_type.elem_type,
            [d.dim_value for d in v.type.tensor_type.shape.dim],
        )
        for name, v in zip(out_names, carry_infos, strict=True)
    ]
    trip_node = (
        h.make_node("Constant", [], ["M"], value_int=trips)
        if value_int
        else h.make_node("Constant", [], ["M"], value=nh.from_array(np.array(trips, np.int64)))
    )
    model = h.make_model(
        h.make_graph(
            [trip_node, h.make_node("Loop", in_names, out_names, body=body)],
            "g",
            graph_inputs,
            graph_outputs,
        ),
        opset_imports=[h.make_opsetid("", 18)],
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def _expand_and_eval(model, feeds):
    expanded = copy.deepcopy(model)
    regions.expand(expanded)
    onnx.checker.check_model(expanded, full_check=True)
    return reference.ReferenceEvaluator(expanded).run(None, feeds)


def _eval_expanded_via_import(model, feeds):
    prog, _ = import_program(model)
    if len(prog.nodes) <= 1:
        raise AssertionError("expected Loop to be expanded")
    return _expand_and_eval(model, feeds)


class RegionsLoopCondTests(unittest.TestCase):
    def test_absent_cond_ignores_false_cond_out_and_preserves_dtypes_and_signed_zero(self):
        # Multi-carry body:
        #   - cond_out is ALWAYS False (must NOT terminate (M, "") loop)
        #   - acc_i64 += i * 10 + 1
        #   - acc_i32 += 3
        #   - neg_zero_f32 passes through Identity (preserves IEEE -0.0 sign bit)
        #   - signed_f32 starts at [-0.0, -0.0], adds [-0.0, +0.0] each iter (IEEE: [-0.0, +0.0])
        body = h.make_graph(
            [
                h.make_node("Constant", [], ["f"], value=nh.from_array(np.bool_(False))),
                h.make_node("Constant", [], ["ten"], value=nh.from_array(np.array(10, np.int64))),
                h.make_node("Constant", [], ["one"], value=nh.from_array(np.array(1, np.int64))),
                h.make_node("Constant", [], ["three"], value=nh.from_array(np.array(3, np.int32))),
                h.make_node("Constant", [], ["nz"], value=nh.from_array(np.array([-0.0, 0.0], np.float32))),
                h.make_node("Mul", ["i", "ten"], ["it"]),
                h.make_node("Add", ["it", "one"], ["step"]),
                h.make_node("Add", ["acc64", "step"], ["acc64_out"]),
                h.make_node("Add", ["acc32", "three"], ["acc32_out"]),
                h.make_node("Identity", ["zf"], ["zf_out"]),
                h.make_node("Add", ["sf", "nz"], ["sf_out"]),
            ],
            "body_false",
            [
                h.make_tensor_value_info("i", T.INT64, []),
                h.make_tensor_value_info("c", T.BOOL, []),
                h.make_tensor_value_info("acc64", T.INT64, [2]),
                h.make_tensor_value_info("acc32", T.INT32, []),
                h.make_tensor_value_info("zf", T.FLOAT, [2]),
                h.make_tensor_value_info("sf", T.FLOAT, [2]),
            ],
            [
                h.make_tensor_value_info("f", T.BOOL, []),
                h.make_tensor_value_info("acc64_out", T.INT64, [2]),
                h.make_tensor_value_info("acc32_out", T.INT32, []),
                h.make_tensor_value_info("zf_out", T.FLOAT, [2]),
                h.make_tensor_value_info("sf_out", T.FLOAT, [2]),
            ],
        )
        carries = [
            h.make_tensor_value_info("acc64_0", T.INT64, [2]),
            h.make_tensor_value_info("acc32_0", T.INT32, []),
            h.make_tensor_value_info("zf_0", T.FLOAT, [2]),
            h.make_tensor_value_info("sf_0", T.FLOAT, [2]),
        ]
        feeds = {
            "acc64_0": np.array([5, -3], np.int64),
            "acc32_0": np.array(-2, np.int32),
            "zf_0": np.array([-0.0, 0.0], np.float32),
            "sf_0": np.array([-0.0, -0.0], np.float32),
        }

        # M=3, cond="": all 3 iterations execute: +1 +11 +21 = +33; i32 += 9; -0.0 bits preserved.
        for use_vi in (False, True):
            m_abs = _make_loop_model(3, False, body, carries, value_int=use_vi)
            got = _eval_expanded_via_import(m_abs, feeds)
            self.assertEqual(got[0].dtype, np.int64)
            self.assertEqual(got[0].tobytes(), np.array([38, 30], np.int64).tobytes())
            self.assertEqual(got[1].dtype, np.int32)
            self.assertEqual(got[1].tobytes(), np.array(7, np.int32).tobytes())
            self.assertEqual(got[2].dtype, np.float32)
            self.assertEqual(got[2].tobytes(), np.array([-0.0, 0.0], np.float32).tobytes())
            self.assertEqual(got[3].dtype, np.float32)
            self.assertEqual(got[3].tobytes(), np.array([-0.0, 0.0], np.float32).tobytes())

        # Control: M=3, explicit cond=True -> stops after iter 0 (+1, +3).
        m_sup = _make_loop_model(3, True, body, carries)
        feeds_t = {"cond": np.bool_(True), **feeds}
        ref_t = reference.ReferenceEvaluator(m_sup).run(None, feeds_t)
        got_t = _expand_and_eval(m_sup, feeds_t)
        expected_t = [
            np.array([6, -2], np.int64),
            np.array(1, np.int32),
            np.array([-0.0, 0.0], np.float32),
            np.array([-0.0, 0.0], np.float32),
        ]
        for r, g, e in zip(ref_t, got_t, expected_t, strict=True):
            self.assertEqual(r.tobytes(), e.tobytes())
            self.assertEqual(g.tobytes(), e.tobytes())

        # Control: M=3, explicit cond=False -> 0 iterations, initial carries preserved bit-for-bit.
        feeds_f = {"cond": np.bool_(False), **feeds}
        ref_f = reference.ReferenceEvaluator(m_sup).run(None, feeds_f)
        got_f = _expand_and_eval(m_sup, feeds_f)
        for r, g, key in zip(ref_f, got_f, ("acc64_0", "acc32_0", "zf_0", "sf_0"), strict=True):
            self.assertEqual(r.tobytes(), feeds[key].tobytes())
            self.assertEqual(g.tobytes(), feeds[key].tobytes())

        # Zero-trip M=0: absent, True, and False all return initial carries bit-for-bit.
        for supply_cond, extra in ((False, {}), (True, {"cond": np.bool_(True)}), (True, {"cond": np.bool_(False)})):
            m_zero = _make_loop_model(0, supply_cond, body, carries)
            got_z = _expand_and_eval(m_zero, {**extra, **feeds})
            for g, key in zip(got_z, ("acc64_0", "acc32_0", "zf_0", "sf_0"), strict=True):
                self.assertEqual(g.tobytes(), feeds[key].tobytes())
            if supply_cond:
                ref_z = reference.ReferenceEvaluator(m_zero).run(None, {**extra, **feeds})
                for r, key in zip(ref_z, ("acc64_0", "acc32_0", "zf_0", "sf_0"), strict=True):
                    self.assertEqual(r.tobytes(), feeds[key].tobytes())

    def test_absent_cond_body_reading_cond_in_carries_without_terminating(self):
        # Body reads cond_in via Where(c, 1, 10) and yields cond_out = (i == 1).
        # Under Option A (cond_out carried as cond_in, ignored for termination) with M=3:
        #   i=0: cond_in=True  -> +1,  cond_out=False
        #   i=1: cond_in=False -> +10, cond_out=True
        #   i=2: cond_in=True  -> +1,  cond_out=False
        #   total = 12 (Option B with fixed cond_in=True would give 3; buggy stop-on-False gave 1).
        # With explicit cond=True: terminates permanently after i=0 even though i=1 would yield True -> total = 1.
        body = h.make_graph(
            [
                h.make_node("Constant", [], ["one"], value=nh.from_array(np.array(1, np.int64))),
                h.make_node("Constant", [], ["ten"], value=nh.from_array(np.array(10, np.int64))),
                h.make_node("Where", ["c", "one", "ten"], ["delta"]),
                h.make_node("Add", ["acc", "delta"], ["acc_out"]),
                h.make_node("Equal", ["i", "one"], ["c_out"]),
            ],
            "body_read_cond",
            [
                h.make_tensor_value_info("i", T.INT64, []),
                h.make_tensor_value_info("c", T.BOOL, []),
                h.make_tensor_value_info("acc", T.INT64, []),
            ],
            [
                h.make_tensor_value_info("c_out", T.BOOL, []),
                h.make_tensor_value_info("acc_out", T.INT64, []),
            ],
        )
        carries = [h.make_tensor_value_info("acc0", T.INT64, [])]
        init = {"acc0": np.array(0, np.int64)}

        m_abs = _make_loop_model(3, False, body, carries)
        got_abs = _expand_and_eval(m_abs, init)[0]
        self.assertEqual(got_abs.tobytes(), np.array(12, np.int64).tobytes())

        m_sup = _make_loop_model(3, True, body, carries)
        feeds_t = {"cond": np.bool_(True), **init}
        ref_t = reference.ReferenceEvaluator(m_sup).run(None, feeds_t)[0]
        got_t = _expand_and_eval(m_sup, feeds_t)[0]
        self.assertEqual(ref_t.tobytes(), np.array(1, np.int64).tobytes())
        self.assertEqual(got_t.tobytes(), np.array(1, np.int64).tobytes())

        feeds_f = {"cond": np.bool_(False), **init}
        ref_f = reference.ReferenceEvaluator(m_sup).run(None, feeds_f)[0]
        got_f = _expand_and_eval(m_sup, feeds_f)[0]
        self.assertEqual(ref_f.tobytes(), np.array(0, np.int64).tobytes())
        self.assertEqual(got_f.tobytes(), np.array(0, np.int64).tobytes())

    def test_absent_cond_bool_carry_and_dynamic_false_resurrection_control(self):
        # Verify bool carry + explicit cond=True early stop cannot be resumed on later iteration.
        body = h.make_graph(
            [
                h.make_node("Constant", [], ["one"], value=nh.from_array(np.array(1, np.int64))),
                h.make_node("Constant", [], ["two"], value=nh.from_array(np.array(2, np.int64))),
                h.make_node("Add", ["acc", "one"], ["acc_out"]),
                h.make_node("Equal", ["c", "flag"], ["flag_out"]),
                h.make_node("Equal", ["i", "two"], ["c_out"]),
            ],
            "body_bool",
            [
                h.make_tensor_value_info("i", T.INT64, []),
                h.make_tensor_value_info("c", T.BOOL, []),
                h.make_tensor_value_info("acc", T.INT64, []),
                h.make_tensor_value_info("flag", T.BOOL, []),
            ],
            [
                h.make_tensor_value_info("c_out", T.BOOL, []),
                h.make_tensor_value_info("acc_out", T.INT64, []),
                h.make_tensor_value_info("flag_out", T.BOOL, []),
            ],
        )
        carries = [
            h.make_tensor_value_info("acc0", T.INT64, []),
            h.make_tensor_value_info("flag0", T.BOOL, []),
        ]
        feeds = {"acc0": np.array(0, np.int64), "flag0": np.bool_(True)}

        # M=3, cond="":
        #   i=0: c=True,  flag=True  -> acc=1, flag=True,  c_out=False
        #   i=1: c=False, flag=True  -> acc=2, flag=False, c_out=False
        #   i=2: c=False, flag=False -> acc=3, flag=True,  c_out=True
        m_abs = _make_loop_model(3, False, body, carries)
        got_abs = _expand_and_eval(m_abs, feeds)
        self.assertEqual(got_abs[0].tobytes(), np.array(3, np.int64).tobytes())
        self.assertEqual(got_abs[1].tobytes(), np.bool_(True).tobytes())

        # M=3, cond=True: stops after i=0 -> acc=1, flag=True.
        m_sup = _make_loop_model(3, True, body, carries)
        feeds_t = {"cond": np.bool_(True), **feeds}
        ref_t = reference.ReferenceEvaluator(m_sup).run(None, feeds_t)
        got_t = _expand_and_eval(m_sup, feeds_t)
        self.assertEqual(ref_t[0].tobytes(), np.array(1, np.int64).tobytes())
        self.assertEqual(got_t[0].tobytes(), np.array(1, np.int64).tobytes())
        self.assertEqual(ref_t[1].tobytes(), np.bool_(True).tobytes())
        self.assertEqual(got_t[1].tobytes(), np.bool_(True).tobytes())

        # Verify negative trip count M=-1 returns initial carries unchanged.
        m_neg = _make_loop_model(-1, False, body, carries)
        got_neg = _expand_and_eval(m_neg, feeds)
        self.assertEqual(got_neg[0].tobytes(), np.array(0, np.int64).tobytes())
        self.assertEqual(got_neg[1].tobytes(), np.bool_(True).tobytes())


if __name__ == "__main__":
    unittest.main()
