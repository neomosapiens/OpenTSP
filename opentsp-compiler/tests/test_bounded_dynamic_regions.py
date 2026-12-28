"""Public end-to-end tests for bounded dynamic Scan and Loop on real ISS."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.faults import DeviceFault
from tspc.pipeline import compile_onnx

N = h.make_node


def _port(name: str, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def _make_model(nodes, name, inputs, outputs, inits=(), opset=18):
    model = h.make_model(
        h.make_graph(list(nodes), name, list(inputs), list(outputs), list(inits)),
        opset_imports=[h.make_opsetid("", opset)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def _ref_run(model, feeds):
    out_names = [o.name for o in model.graph.output]
    return dict(zip(out_names, ReferenceEvaluator(model).run(None, feeds), strict=True))


def _assert_exact_bytes(test: unittest.TestCase, got: dict, want: dict, label: str = ""):
    test.assertEqual(list(got), list(want), f"{label}: output order mismatch")
    for k, w in want.items():
        a = got[k]
        test.assertEqual(a.dtype, w.dtype, f"{label}/{k}: dtype mismatch")
        test.assertEqual(a.shape, w.shape, f"{label}/{k}: shape mismatch")
        test.assertEqual(a.tobytes(), w.tobytes(), f"{label}/{k}: byte mismatch got={a!r} want={w!r}")


def _spec_scan_oracle(
    init_carry: np.ndarray,
    scan_inputs: list[np.ndarray],
    axes: list[int],
    in_dirs: list[int],
    out_axis: int,
    out_dir: int,
    step_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent ONNX Scan opset>=9 spec oracle for features unimplemented in
    onnx.reference 1.23.2 op_scan.py (zero-length scan outputs line 177,
    non-zero axes line 48, reverse directions line 34).
    """
    n = scan_inputs[0].shape[axes[0]]
    carry = init_carry.copy()
    samples = []
    for i in range(n):
        step_ins = []
        for x, ax, d in zip(scan_inputs, axes, in_dirs, strict=True):
            idx = (n - 1 - i) if d else i
            step_ins.append(np.take(x, idx, axis=ax))
        carry, sample = step_fn(carry, *step_ins)
        samples.append(sample)
    if n == 0:
        out_shape = list(init_carry.shape)
        out_shape.insert(out_axis, 0)
        return carry, np.empty(out_shape, dtype=init_carry.dtype)
    if out_dir:
        samples = list(reversed(samples))
    return carry, np.stack(samples, axis=out_axis)


class BoundedRegionsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables: list[str] = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(str(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [], f"unraisables detected: {self._unraisables}")

    def _compile_and_check(
        self, model, profile, optimize, input_shapes, feed_list, oracle_fn=None, expect_opt_clean=True
    ):
        with tempfile.TemporaryDirectory() as td:
            cfg = DeploymentConfig(profile=profile, optimize=optimize)
            job = compile_onnx(model, work_dir=td, config=cfg, input_shapes=input_shapes)
            if optimize and expect_opt_clean:
                # Decode actual bundle JSON at job.path (job.plan is only a string digest!).
                bundle = json.loads(Path(job.path).read_text())
                self.assertIn("attempts", bundle, f"missing attempts in {job.path}")
                atts = bundle["attempts"]
                self.assertGreaterEqual(len(atts), 1, f"empty attempts in {job.path}")
                # Reject ANY failed optimizer attempt (no silent fallback allowed).
                for att in atts:
                    if isinstance(att, dict) and (att.get("verdict") or att.get("reason") or att.get("error")):
                        self.fail(f"optimizer fallback/failure ({profile}, opt={optimize}): {att}")
                # Verify both mandatory and optimized variants were attempted when optimize=True.
                self.assertGreaterEqual(len(atts), 2, f"expected mandatory+optimized attempts ({profile}): {atts}")
                # Verify winning plan matches job.plan digest.
                self.assertIn(job.plan, {a.get("plan") for a in atts if isinstance(a, dict)},
                              f"winner digest {job.plan} missing from attempts {atts}")
            with load(job) as handle:
                for idx, feeds in enumerate(feed_list):
                    want = oracle_fn(feeds) if oracle_fn is not None else _ref_run(model, feeds)
                    got = handle.invoke(feeds).outputs
                    _assert_exact_bytes(self, got, want, f"{model.graph.name}/{profile}/opt={optimize}/#{idx}")

    def test_scan_dynamic_0_to_max_leading(self):
        body = h.make_graph(
            [N("Add", ["carry", "item"], ["new"]), N("Identity", ["new"], ["sample"])],
            "body",
            [_port("carry", (1,)), _port("item", (1,))],
            [_port("new", (1,)), _port("sample", (1,))],
        )
        model = _make_model(
            [N("Scan", ["s", "x"], ["s2", "y"], num_scan_inputs=1, body=body)],
            "scan_dyn_lead",
            [_port("s", (1,)), _port("x", ("n", 1))],
            [_port("s2", (1,)), _port("y", ("n", 1))],
        )
        feeds = [
            {"s": np.array([3.0], np.float32), "x": np.empty((0, 1), np.float32)},
            {"s": np.array([3.0], np.float32), "x": np.array([[4.0]], np.float32)},
            {"s": np.array([3.0], np.float32), "x": np.array([[4.0], [5.0]], np.float32)},
            {"s": np.array([3.0], np.float32), "x": np.array([[1.0], [2.0], [6.0]], np.float32)},
        ]

        def oracle(fd):
            if fd["x"].shape[0] > 0:
                return _ref_run(model, fd)
            s2, y = _spec_scan_oracle(fd["s"], [fd["x"]], [0], [0], 0, 0, lambda c, x: (c + x, c + x))
            return {"s2": s2, "y": y}

        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._compile_and_check(model, profile, opt, {"x": [(0, 3), 1]}, feeds, oracle_fn=oracle)

    def test_scan_dynamic_reverse_in_and_out(self):
        # y[k] depends strictly on live runtime length n, NOT max capacity 3.
        body = h.make_graph(
            [N("Add", ["carry", "item"], ["new"]), N("Mul", ["new", "two"], ["sample"])],
            "body",
            [_port("carry", (1,)), _port("item", (1,))],
            [_port("new", (1,)), _port("sample", (1,))],
            [nh.from_array(np.array([2.0], np.float32), "two")],
        )
        model = _make_model(
            [
                N(
                    "Scan",
                    ["s", "x"],
                    ["s2", "y"],
                    num_scan_inputs=1,
                    scan_input_directions=[1],
                    scan_output_directions=[1],
                    body=body,
                )
            ],
            "scan_dyn_rev",
            [_port("s", (1,)), _port("x", ("n", 1))],
            [_port("s2", (1,)), _port("y", ("n", 1))],
        )
        feeds = [
            {"s": np.array([10.0], np.float32), "x": np.empty((0, 1), np.float32)},
            {"s": np.array([10.0], np.float32), "x": np.array([[7.0]], np.float32)},
            {"s": np.array([10.0], np.float32), "x": np.array([[2.0], [5.0]], np.float32)},
            {"s": np.array([10.0], np.float32), "x": np.array([[1.0], [4.0], [9.0]], np.float32)},
        ]

        def oracle(fd):
            s2, y = _spec_scan_oracle(
                fd["s"],
                [fd["x"]],
                [0],
                [1],
                0,
                1,
                lambda c, x: (c + x, (c + x) * np.float32(2.0)),
            )
            return {"s2": s2, "y": y}

        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._compile_and_check(model, profile, opt, {"x": [(0, 3), 1]}, feeds, oracle_fn=oracle)

    def test_scan_dynamic_non_leading_axis(self):
        # Non-leading dynamic scan axis: x[2, n, 2] -> y[2, n, 2], dense runtime packing.
        body = h.make_graph(
            [N("Add", ["carry", "item"], ["new"]), N("Identity", ["new"], ["sample"])],
            "body",
            [_port("carry", (2, 2)), _port("item", (2, 2))],
            [_port("new", (2, 2)), _port("sample", (2, 2))],
        )
        model = _make_model(
            [
                N(
                    "Scan",
                    ["s", "x"],
                    ["s2", "y"],
                    num_scan_inputs=1,
                    scan_input_axes=[1],
                    scan_output_axes=[1],
                    body=body,
                )
            ],
            "scan_dyn_axis1",
            [_port("s", (2, 2)), _port("x", (2, "n", 2))],
            [_port("s2", (2, 2)), _port("y", (2, "n", 2))],
        )
        s0 = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
        feeds = [
            {"s": s0, "x": np.empty((2, 0, 2), np.float32)},
            {"s": s0, "x": np.arange(4, dtype=np.float32).reshape(2, 1, 2)},
            {"s": s0, "x": np.arange(8, dtype=np.float32).reshape(2, 2, 2)},
        ]

        def oracle(fd):
            s2, y = _spec_scan_oracle(fd["s"], [fd["x"]], [1], [0], 1, 0, lambda c, x: (c + x, c + x))
            return {"s2": s2, "y": y}

        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._compile_and_check(model, profile, opt, {"x": [2, (0, 2), 2]}, feeds, oracle_fn=oracle)

    def test_scan_dynamic_multi_input_and_mismatch_guard(self):
        body = h.make_graph(
            [
                N("Add", ["a", "b"], ["ab"]),
                N("Add", ["carry", "ab"], ["new"]),
                N("Identity", ["new"], ["sample"]),
            ],
            "body",
            [_port("carry", (1,)), _port("a", (1,)), _port("b", (1,))],
            [_port("new", (1,)), _port("sample", (1,))],
        )
        model = _make_model(
            [N("Scan", ["s", "x0", "x1"], ["s2", "y"], num_scan_inputs=2, body=body)],
            "scan_dyn_multi",
            [_port("s", (1,)), _port("x0", ("n", 1)), _port("x1", ("m", 1))],
            [_port("s2", (1,)), _port("y", ("n", 1))],
        )
        with tempfile.TemporaryDirectory() as td:
            job = compile_onnx(
                model,
                work_dir=td,
                config=DeploymentConfig(profile="mini", optimize=False),
                input_shapes={"x0": [(0, 3), 1], "x1": [(0, 3), 1]},
            )
            with load(job) as handle:
                for n in (0, 1, 2, 3):
                    feeds = {
                        "s": np.array([1.0], np.float32),
                        "x0": np.arange(n, dtype=np.float32).reshape(n, 1),
                        "x1": np.arange(10, 10 + n, dtype=np.float32).reshape(n, 1),
                    }
                    if n > 0:
                        want = _ref_run(model, feeds)
                    else:
                        s2, y = _spec_scan_oracle(
                            feeds["s"], [feeds["x0"], feeds["x1"]], [0, 0], [0, 0], 0, 0,
                            lambda c, a, b: (c + (a + b), c + (a + b)),
                        )
                        want = {"s2": s2, "y": y}
                    _assert_exact_bytes(self, handle.invoke(feeds).outputs, want, f"match/{n}")
                # Same capacity (3), mismatched runtime lengths (1 vs 2) MUST fault!
                bad = {
                    "s": np.array([1.0], np.float32),
                    "x0": np.array([[1.0]], np.float32),
                    "x1": np.array([[10.0], [11.0]], np.float32),
                }
                with self.assertRaises(DeviceFault):
                    handle.invoke(bad)

    def test_scan_inactive_iteration_fault_masking(self):
        # Integer division by zero on inactive zero-padded tail MUST NOT fault when live=0.
        body = h.make_graph(
            [N("Div", ["num", "den"], ["q"]), N("Add", ["carry", "q"], ["new"]), N("Identity", ["q"], ["sample"])],
            "body",
            [_port("carry", (1,), T.INT32), _port("den", (1,), T.INT32)],
            [_port("new", (1,), T.INT32), _port("sample", (1,), T.INT32)],
            [nh.from_array(np.array([12], np.int32), "num")],
        )
        model = _make_model(
            [N("Scan", ["s", "d"], ["s2", "y"], num_scan_inputs=1, body=body)],
            "scan_dyn_div_mask",
            [_port("s", (1,), T.INT32), _port("d", ("n", 1), T.INT32)],
            [_port("s2", (1,), T.INT32), _port("y", ("n", 1), T.INT32)],
        )
        feeds = [
            {"s": np.array([5], np.int32), "d": np.empty((0, 1), np.int32)},
            {"s": np.array([5], np.int32), "d": np.array([[2]], np.int32)},
            {"s": np.array([5], np.int32), "d": np.array([[2], [3]], np.int32)},
            {"s": np.array([5], np.int32), "d": np.array([[2], [3], [4]], np.int32)},
        ]

        def oracle(fd):
            if fd["d"].shape[0] > 0:
                return _ref_run(model, fd)
            s2, y = _spec_scan_oracle(
                fd["s"], [fd["d"]], [0], [0], 0, 0,
                lambda c, d: (c + (np.int32(12) // d), np.int32(12) // d),
            )
            return {"s2": s2, "y": y}

        for profile in ("mini", "ref"):
            self._compile_and_check(model, profile, False, {"d": [(0, 3), 1]}, feeds, oracle_fn=oracle)

    def test_loop_dynamic_element_and_trip_counts(self):
        body = h.make_graph(
            [
                N("Identity", ["c"], ["again"]),
                N("Add", ["carry", "carry"], ["new"]),
                N("Add", ["x", "x"], ["sample"]),
            ],
            "body",
            [_port("idx", (), T.INT64), _port("c", (), T.BOOL), _port("carry", (1,))],
            [_port("again", (), T.BOOL), _port("new", (1,)), _port("sample", ("n",))],
        )
        model = _make_model(
            [N("Loop", ["M", "flag", "s"], ["s2", "y"], body=body)],
            "loop_dyn_elem",
            [_port("s", (1,)), _port("x", ("n",))],
            [_port("s2", (1,)), _port("y", (2, "n"))],
            [nh.from_array(np.array(2, np.int64), "M"), nh.from_array(np.array(True), "flag")],
        )
        feeds = [
            {"s": np.array([3.0], np.float32), "x": np.array([4.0], np.float32)},
            {"s": np.array([3.0], np.float32), "x": np.array([4.0, 5.0], np.float32)},
            {"s": np.array([3.0], np.float32), "x": np.array([1.5, -2.5, 3.0], np.float32)},
        ]
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._compile_and_check(model, profile, opt, {"x": [(1, 3)]}, feeds)

    def test_loop_missing_sequence_capacity_rejected_clearly(self):
        body = h.make_graph(
            [
                N("Identity", ["c"], ["again"]),
                N("Add", ["carry", "one"], ["new"]),
            ],
            "body",
            [_port("idx", (), T.INT64), _port("c", (), T.BOOL), _port("carry", (1,))],
            [_port("again", (), T.BOOL), _port("new", (1,))],
            [nh.from_array(np.array([1.0], np.float32), "one")],
        )
        model = _make_model(
            [N("Loop", ["M", "flag", "s"], ["s2"], body=body)],
            "loop_unbounded",
            [_port("M", (), T.INT64), _port("flag", (), T.BOOL), _port("s", (1,))],
            [_port("s2", (1,))],
        )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CompilationError) as ctx:
                compile_onnx(model, work_dir=td, config=DeploymentConfig(profile="mini", optimize=False))
            self.assertIn("sequence_capacity", str(ctx.exception))

    def test_scan_fixed_zero_length_preserves_dynamic_element_dim(self):
        # Zero-length scan: n=0 fixed, m=0..3 dynamic -> output [0, m] (and [m, 0]), Shape(y) MUST carry m!
        for out_axis, out_shape in ((0, (0, "m")), (1, ("m", 0))):
            body = h.make_graph(
                [N("Identity", ["item"], ["sample"])],
                "body_id",
                [_port("item", ("m",))],
                [_port("sample", ("m",))],
            )
            model = _make_model(
                [
                    N("Scan", ["x"], ["y"], num_scan_inputs=1, scan_output_axes=[out_axis], body=body),
                    N("Shape", ["y"], ["sy"]),
                ],
                f"scan_z0_ax{out_axis}",
                [_port("x", (0, "m"))],
                [_port("y", out_shape), _port("sy", (2,), T.INT64)],
            )
            feeds = [{"x": np.empty((0, m), np.float32)} for m in (0, 1, 2, 3)]

            def oracle(fd, oa=out_axis):
                m = fd["x"].shape[1]
                sh = (0, m) if oa == 0 else (m, 0)
                return {"y": np.empty(sh, np.float32), "sy": np.array(sh, np.int64)}

            with self.subTest(out_axis=out_axis):
                self._compile_and_check(model, "mini", False, {"x": [0, (0, 3)]}, feeds, oracle_fn=oracle)

    def test_scan_dynamic_zero_length_with_dynamic_element_dim(self):
        body = h.make_graph(
            [N("Identity", ["item"], ["sample"])],
            "body_id2",
            [_port("item", ("m",))],
            [_port("sample", ("m",))],
        )
        model = _make_model(
            [N("Scan", ["x"], ["y"], num_scan_inputs=1, body=body), N("Shape", ["y"], ["sy"])],
            "scan_dyn_nm",
            [_port("x", ("n", "m"))],
            [_port("y", ("n", "m")), _port("sy", (2,), T.INT64)],
        )
        feeds = [
            {"x": np.empty((0, 2), np.float32)},
            {"x": np.empty((0, 0), np.float32)},
            {"x": np.empty((3, 0), np.float32)},
            {"x": np.arange(6, dtype=np.float32).reshape(2, 3)},
        ]

        def oracle(fd):
            sh = fd["x"].shape
            return {"y": fd["x"].copy(), "sy": np.array(sh, np.int64)}

        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._compile_and_check(model, profile, opt, {"x": [(0, 3), (0, 3)]}, feeds, oracle_fn=oracle)

    def test_scan_static_dest_dynamic_non_iter_input_reverse_slice(self):
        # Independent graph for prof9 bug (DeviceRegions.cpp:561-563 OOB result.dimensions[j]):
        # Mul/Sub + Slice yielding constant [2, 1], static output [2, 1, 4], reverse output axis=2,
        # dynamic non-iterated input dim D=2..4!
        body = h.make_graph(
            [
                N("Slice", ["item", "st", "en", "ax"], ["sl"]),
                N("Mul", ["sl", "two"], ["mul"]),
                N("Sub", ["mul", "carry"], ["nc"]),
                N("Identity", ["nc"], ["sample"]),
            ],
            "body_rev_sl",
            [_port("carry", (2, 1)), _port("item", (2, "D"))],
            [_port("nc", (2, 1)), _port("sample", (2, 1))],
            [
                nh.from_array(np.array([0], np.int64), "st"),
                nh.from_array(np.array([1], np.int64), "en"),
                nh.from_array(np.array([1], np.int64), "ax"),
                nh.from_array(np.array([[2.0]], np.float32), "two"),
            ],
        )
        model = _make_model(
            [
                N(
                    "Scan",
                    ["s", "x"],
                    ["s2", "y"],
                    num_scan_inputs=1,
                    scan_input_axes=[0],
                    scan_output_axes=[2],
                    scan_output_directions=[1],
                    body=body,
                )
            ],
            "scan_static_out_dyn_in",
            [_port("s", (2, 1)), _port("x", (4, 2, "D"))],
            [_port("s2", (2, 1)), _port("y", (2, 1, 4))],
        )
        s0 = np.array([[1.0], [2.0]], np.float32)
        feeds = [
            {"s": s0, "x": np.arange(16, dtype=np.float32).reshape(4, 2, 2)},
            {"s": s0, "x": np.arange(24, dtype=np.float32).reshape(4, 2, 3)},
            {"s": s0, "x": np.arange(32, dtype=np.float32).reshape(4, 2, 4)},
        ]

        def oracle(fd):
            c = fd["s"].copy()
            ys = []
            for t in range(4):
                sl = fd["x"][t, :, :1]
                c = sl * np.float32(2.0) - c
                ys.append(c.copy())
            return {"s2": c, "y": np.stack(list(reversed(ys)), axis=2)}

        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._compile_and_check(model, profile, opt, {"x": [4, 2, (2, 4)]}, feeds, oracle_fn=oracle)

    def test_loop_zero_trip_and_dynamic_carry_history(self):
        # M=0/flag=False preserves carry verbatim and returns y of shape [0, m] carrying dynamic m.
        lb = h.make_graph(
            [
                N("Identity", ["c"], ["again"]),
                N("Add", ["carry", "x"], ["new"]),
                N("Identity", ["x"], ["sample"]),
            ],
            "lb_z",
            [_port("idx", (), T.INT64), _port("c", (), T.BOOL), _port("carry", ("m",))],
            [_port("again", (), T.BOOL), _port("new", ("m",)), _port("sample", ("m",))],
        )
        model = _make_model(
            [N("Loop", ["M", "flag", "x"], ["s2", "y"], body=lb), N("Shape", ["y"], ["sy"])],
            "loop_zero_dyn_carry",
            [_port("M", (), T.INT64), _port("flag", (), T.BOOL), _port("x", ("m",))],
            [_port("s2", ("m",)), _port("y", ("t", "m")), _port("sy", (2,), T.INT64)],
        )
        feeds = [
            {"M": np.array(0, np.int64), "flag": np.array(True), "x": np.array([4.0, 5.0], np.float32)},
            {"M": np.array(2, np.int64), "flag": np.array(False), "x": np.array([4.0, 5.0, 6.0], np.float32)},
            {"M": np.array(2, np.int64), "flag": np.array(True), "x": np.array([1.0, 2.0], np.float32)},
        ]

        def oracle(fd):
            t = int(fd["M"]) if bool(fd["flag"]) else 0
            x = fd["x"]
            m = x.shape[0]
            c = x.copy()
            ys = []
            for _ in range(t):
                c = c + x
                ys.append(x.copy())
            y = np.stack(ys, axis=0) if ys else np.empty((0, m), np.float32)
            return {"s2": c, "y": y, "sy": np.array((t, m), np.int64)}

        for profile in ("mini", "ref"):
            with self.subTest(profile=profile):
                with tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(
                        model,
                        work_dir=td,
                        config=DeploymentConfig(profile=profile, optimize=False),
                        input_shapes={"x": [(0, 3)]},
                        sequence_capacity=2,
                    )
                    with load(job) as handle:
                        for fd in feeds:
                            _assert_exact_bytes(self, handle.invoke(fd).outputs, oracle(fd), f"loop_z/{profile}")

    def test_scan_dynamic_carry_and_zero_trip(self):
        # Dynamic carry s[m] (m=0..3) + dynamic length x[n, m] (n=0..2): n=0 preserves carry and [0, m].
        body = h.make_graph(
            [N("Add", ["carry", "item"], ["nc"]), N("Identity", ["nc"], ["sample"])],
            "body_dc",
            [_port("carry", ("m",)), _port("item", ("m",))],
            [_port("nc", ("m",)), _port("sample", ("m",))],
        )
        model = _make_model(
            [N("Scan", ["s", "x"], ["s2", "y"], num_scan_inputs=1, body=body), N("Shape", ["y"], ["sy"])],
            "scan_dyn_carry",
            [_port("s", ("m",)), _port("x", ("n", "m"))],
            [_port("s2", ("m",)), _port("y", ("n", "m")), _port("sy", (2,), T.INT64)],
        )
        feeds = [
            {"s": np.array([10.0, 20.0], np.float32), "x": np.empty((0, 2), np.float32)},
            {"s": np.empty((0,), np.float32), "x": np.empty((2, 0), np.float32)},
            {"s": np.array([1.0, 2.0, 3.0], np.float32), "x": np.array([[4.0, 5.0, 6.0]], np.float32)},
            {"s": np.array([1.0, 2.0], np.float32), "x": np.array([[3.0, 4.0], [5.0, 6.0]], np.float32)},
        ]

        def oracle(fd):
            c = fd["s"].copy()
            x = fd["x"]
            n, m = x.shape
            ys = []
            for i in range(n):
                c = c + x[i]
                ys.append(c.copy())
            y = np.stack(ys, axis=0) if ys else np.empty((0, m), np.float32)
            return {"s2": c, "y": y, "sy": np.array((n, m), np.int64)}

        for profile in ("mini", "ref"):
            with self.subTest(profile=profile):
                self._compile_and_check(model, profile, False, {"s": [(0, 3)], "x": [(0, 2), (0, 3)]}, feeds,
                                        oracle_fn=oracle)


if __name__ == "__main__":
    unittest.main()
