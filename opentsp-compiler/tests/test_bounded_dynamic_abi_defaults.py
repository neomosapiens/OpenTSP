"""Public end-to-end tests for bounded dynamic ABI, defaults, bf16, output order, and retries."""

import os
import sqlite3
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from tspc.contracts import DeploymentConfig, canonical, decode, digest
from tspc.faults import AdmissionError
from tspc.pipeline import compile_onnx
from tspc.session import Cursor, Session

N = h.make_node


def _port(name, shape=(1,), dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def _compare(got, want):
    if list(got) != list(want):
        raise AssertionError(("output order", list(got), list(want)))
    for k, v in want.items():
        a = got[k]
        if (a.dtype, a.shape, a.tobytes()) != (v.dtype, v.shape, v.tobytes()):
            raise AssertionError((k, (a.dtype, a.shape, a.tobytes().hex()), (v.dtype, v.shape, v.tobytes().hex())))


def _build_state_case(case, profile, optimize, *, policy="device-resident"):
    options, cfg = {}, dict(profile=profile, optimize=optimize, policy=policy, state=(("s", "s2"),))
    x = np.array([3], np.float32)
    inputs = [_port("x"), _port("s")]
    outputs = [_port("y"), _port("s2")]
    inits = []
    initial = {"s": np.array([5], np.float32)}
    feed = {"x": x}
    nodes = [N("Add", ["s", "s"], ["s2"]), N("Add", ["x", "s"], ["y"])]
    if case == "state_dyn":
        inputs[0] = _port("x", ["n"])
        outputs[0] = _port("y", ["n"])
        options["input_shapes"] = {"x": [(1, 2)]}
    elif case == "state_defaults":
        inits = [nh.from_array(np.array([7], np.float32), "s")]
    elif case == "state_omit":
        inits = [nh.from_array(x, "x")]
        feed = {}
    elif case == "state_order":
        nodes.append(N("Sub", ["x", "s"], ["a"]))
        outputs.append(_port("a"))
    elif case == "state_bf16":
        nodes[-1] = N("Cast", ["x"], ["y"], to=T.BFLOAT16)
        outputs[0] = _port("y", [1], T.BFLOAT16)
    elif case != "state_plain":
        raise ValueError(case)

    model = h.make_model(
        h.make_graph(nodes, case, inputs, outputs, inits),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    ref_feed = {**({} if case != "state_omit" else {"x": x}), **feed, **initial}
    want = dict(zip((v.name for v in outputs), ReferenceEvaluator(model).run(None, ref_feed), strict=True))
    if policy == "device-resident":
        del want["s2"]
    return model, DeploymentConfig(**cfg), options, feed, initial, want


class BoundedDynamicAbiDefaultsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook

        def capture(args):
            self._unraisables.append(repr(args.exc_value))

        sys.unraisablehook = capture

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_state_matrix_all_cases(self):
        cases = ("state_plain", "state_dyn", "state_defaults", "state_omit", "state_bf16", "state_order")
        for case in cases:
            for profile in ("mini", "ref"):
                for optimize in (False, True):
                    with self.subTest(case=case, profile=profile, optimize=optimize):
                        model, cfg, options, feed, initial, want = _build_state_case(case, profile, optimize)
                        with tempfile.TemporaryDirectory() as td:
                            job = compile_onnx(model, work_dir=td, config=cfg, **options)
                            with Session(job, os.path.join(td, "journal"), initial=initial) as s:
                                c0 = s.cursor
                                c1, got = s.step(c0, feed)
                                _compare(got, want)
                                c1_retry, retry = s.step(c0, feed)
                                self.assertEqual(c1_retry, c1)
                                _compare(retry, want)
                                if case == "state_defaults":
                                    # Explicit initial s=5 must beat initializer default s=7.
                                    np.testing.assert_array_equal(got["y"], np.array([8], np.float32))
                                    np.testing.assert_array_equal(retry["y"], np.array([8], np.float32))

    def test_defaults_canonical_retry_and_prepare_cancel(self):
        model, cfg, options, _, initial, want = _build_state_case("state_omit", "mini", False)
        with tempfile.TemporaryDirectory() as td:
            job = compile_onnx(model, work_dir=td, config=cfg, **options)
            with Session(job, os.path.join(td, "journal"), initial=initial) as s:
                c0 = s.cursor
                prep = s.prepare_step(c0, {})
                s.cancel(prep)
                with self.assertRaises(AdmissionError):
                    s.step(prep)
                prep2 = s.prepare_step(c0, {})
                c1, got = s.step(prep2)
                _compare(got, want)
                # Both omitted and explicit-default retries share the canonical digest.
                _, retry_omit = s.step(c0, {})
                _, retry_expl = s.step(c0, {"x": np.array([3], np.float32)})
                _compare(retry_omit, want)
                _compare(retry_expl, want)
                with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                    s.step(c0, {"x": np.array([4], np.float32)})
                # Explicit override on a new step works.
                _, got2 = s.step(c1, {"x": np.array([10], np.float32)})
                np.testing.assert_array_equal(got2["y"], np.array([20], np.float32))

    def test_dynamic_bounds_step_retry_and_conflict(self):
        model, cfg, options, _, initial, _ = _build_state_case("state_dyn", "mini", False)
        with tempfile.TemporaryDirectory() as td:
            job = compile_onnx(model, work_dir=td, config=cfg, **options)
            with Session(job, os.path.join(td, "journal"), initial=initial) as s:
                c0 = s.cursor
                x1 = np.array([3], np.float32)
                x2 = np.array([3, 4], np.float32)
                c1, out1 = s.step(c0, {"x": x1})
                np.testing.assert_array_equal(out1["y"], np.array([8], np.float32))
                _, retry1 = s.step(c0, {"x": x1})
                _compare(retry1, out1)
                with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                    s.step(c0, {"x": x2})
                c2, out2 = s.step(c1, {"x": x2})
                np.testing.assert_array_equal(out2["y"], np.array([13, 14], np.float32))
                with self.assertRaises(ValueError):
                    s.step(c2, {"x": np.array([1, 2, 3], np.float32)})

    def test_signed_zero_and_nan_payloads_distinct_retry_keys(self):
        model, cfg, options, _, initial, _ = _build_state_case(
            "state_plain", "mini", False, policy="host-checkpoint"
        )
        pz = np.array([0.0], np.float32)
        nz = np.array([-0.0], np.float32)
        nan1 = np.frombuffer(bytes.fromhex("0100c07f"), np.float32).copy()
        nan2 = np.frombuffer(bytes.fromhex("0200c07f"), np.float32).copy()
        self.assertNotEqual(pz.tobytes(), nz.tobytes())
        self.assertNotEqual(nan1.tobytes(), nan2.tobytes())
        with tempfile.TemporaryDirectory() as td:
            job = compile_onnx(model, work_dir=td, config=cfg, **options)
            with Session(job, os.path.join(td, "journal"), initial=initial) as s:
                c0 = s.cursor
                c1, o1 = s.step(c0, {"x": pz})
                with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                    s.step(c0, {"x": nz})
                _, o1_r = s.step(c0, {"x": pz})
                _compare(o1_r, o1)
                c2, o2 = s.step(c1, {"x": nan1})
                with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                    s.step(c1, {"x": nan2})
                _, o2_r = s.step(c1, {"x": nan1})
                _compare(o2_r, o2)
                self.assertGreater(c2.ordinal, c1.ordinal)

    def test_reopen_reclaim_cancel_reset_and_legacy_journal_compat(self):
        # 1. Output order preserved across retry, reopen, and legacy journal lacking output_order.
        m_ord, c_ord, o_ord, f_ord, init_ord, w_ord = _build_state_case(
            "state_order", "mini", False, policy="host-checkpoint"
        )
        with tempfile.TemporaryDirectory() as td:
            jpath = os.path.join(td, "j_order")
            job = compile_onnx(m_ord, work_dir=td, config=c_ord, **o_ord)
            with Session(job, jpath, initial=init_ord) as s:
                c0 = s.cursor
                c1, out = s.step(c0, f_ord)
                _compare(out, w_ord)
                _, out_r = s.step(c0, f_ord)
                _compare(out_r, w_ord)
                s.reclaim_results(keep=1)
                s.cancel_inflight()
                self.assertTrue(s.uncertain)
                c_reset = s.reset(s.cursor, init_ord)
                self.assertFalse(s.uncertain)
                _, out_after = s.step(c_reset, f_ord)
                _compare(out_after, w_ord)
            # Simulate an earlier journal missing output_order (and confirm <f4 retry digest still matches).
            with sqlite3.connect(jpath) as db:
                row = db.execute("SELECT payload FROM result WHERE ordinal=0").fetchone()
                entry = decode(row[0])
                entry.pop("output_order", None)
                db.execute(
                    "UPDATE result SET payload=?, checksum=? WHERE ordinal=0",
                    (canonical(entry), digest(entry)),
                )
            with Session(job, jpath) as s:
                now = s.cursor
                _, out_reopen = s.step(Cursor(now.stream, now.term, now.incarnation, 0), f_ord)
                _compare(out_reopen, w_ord)
                # Ensure reclaim removes ordinal 0.
                s.reclaim_results(keep=0)
                with self.assertRaisesRegex(AdmissionError, "evicted"):
                    s.step(Cursor(now.stream, now.term, now.incarnation, 0), f_ord)

        # 2. bfloat16 output order and dtype preserved on retry, reopen, and legacy "|V2" journal row.
        m_bf, c_bf, o_bf, f_bf, init_bf, w_bf = _build_state_case(
            "state_bf16", "mini", False, policy="host-checkpoint"
        )
        with tempfile.TemporaryDirectory() as td:
            jpath = os.path.join(td, "j_bf16")
            job = compile_onnx(m_bf, work_dir=td, config=c_bf, **o_bf)
            with Session(job, jpath, initial=init_bf) as s:
                c0 = s.cursor
                _, out = s.step(c0, f_bf)
                _compare(out, w_bf)
                _, out_r = s.step(c0, f_bf)
                _compare(out_r, w_bf)
            with sqlite3.connect(jpath) as db:
                row = db.execute("SELECT payload FROM result WHERE ordinal=0").fetchone()
                entry = decode(row[0])
                entry.pop("output_order", None)
                entry["outputs"]["y"]["dtype"] = "|V2"
                db.execute(
                    "UPDATE result SET payload=?, checksum=? WHERE ordinal=0",
                    (canonical(entry), digest(entry)),
                )
            with Session(job, jpath) as s:
                now = s.cursor
                _, out_legacy = s.step(Cursor(now.stream, now.term, now.incarnation, 0), f_bf)
                _compare(out_legacy, w_bf)


if __name__ == "__main__":
    unittest.main()
