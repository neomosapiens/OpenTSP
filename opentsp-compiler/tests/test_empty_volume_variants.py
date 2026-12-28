"""Regression suite for empty-volume variant collapse without raising kMaxVariants."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.faults import DeviceFault
from tspc.pipeline import compile_onnx


def _make_model(nodes, name, inputs, outputs, initializers=None, opset=21):
    graph = h.make_graph(nodes, name, inputs, outputs, initializers or [])
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=10)
    onnx.checker.check_model(m, full_check=True)
    return m


def _check_attempts(test, job, profile):
    bundle = json.loads(Path(job.path).read_text())
    atts = bundle.get("attempts", [])
    test.assertGreaterEqual(len(atts), 2, f"expected >=2 attempts ({profile}): {atts}")
    for att in atts:
        if isinstance(att, dict) and (att.get("verdict") or att.get("reason") or att.get("error")):
            test.fail(f"optimizer failure/fallback ({profile}): {att}")
    plans = [a.get("plan") for a in atts if isinstance(a, dict)]
    test.assertGreaterEqual(len(set(plans)), 2, f"expected distinct plan digests ({profile}): {plans}")
    winners = [a for a in atts if isinstance(a, dict) and a.get("plan") == job.plan]
    test.assertEqual(len(winners), 1, f"expected unique winner {job.plan} in {atts}")
    test.assertEqual(winners[0].get("binding"), bundle.get("binding"))
    test.assertEqual(winners[0].get("cycles"), bundle.get("cycles"))


def _assert_bytes(test, got, want, label):
    test.assertEqual(set(got.keys()), set(want.keys()), f"{label}: keys")
    for k in want:
        a, w = got[k], want[k]
        test.assertEqual(a.shape, w.shape, f"{label}/{k}: shape {a.shape} != {w.shape}")
        test.assertEqual((a.dtype, a.tobytes()), (w.dtype, w.tobytes()), f"{label}/{k}: bytes")


class EmptyVolumeVariantsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(str(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [], f"unraisables: {self._unraisables}")

    def test_rank13_reduce_sum_keepdims0_dtypes_and_all_zero_positions(self):
        dims = [f"d{i}" for i in range(13)]
        for tp, dt, live_val in ((T.INT32, np.int32, 7), (T.FLOAT, np.float32, -3.5), (T.INT64, np.int64, 42)):
            model = _make_model(
                [h.make_node("ReduceSum", ["x"], ["y"], keepdims=0)],
                f"ev_r13_sum_{tp}",
                [h.make_tensor_value_info("x", tp, dims)],
                [h.make_tensor_value_info("y", tp, [])],
            )
            feeds = [
                # Non-empty live data (must NOT be folded to 0!)
                {"x": np.full((1,) * 13, live_val, dtype=dt)},
                # All zeros shape
                {"x": np.empty((0,) * 13, dtype=dt)},
            ]
            # One zero axis at EVERY position 0..12
            for z in range(13):
                sh = [1] * 13
                sh[z] = 0
                feeds.append({"x": np.empty(sh, dtype=dt)})
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(dtype=str(dt), profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                        job = compile_onnx(
                            model, work_dir=td,
                            config=DeploymentConfig(profile=profile, optimize=opt),
                            input_shapes={"x": [(0, 1)] * 13},
                        )
                        if opt:
                            _check_attempts(self, job, profile)
                        with load(job) as handle:
                            for idx, fd in enumerate(feeds):
                                want = {"y": np.array(live_val if fd["x"].size else 0, dtype=dt)}
                                _assert_bytes(self, handle.invoke(fd).outputs, want, f"{dt}/{profile}/{opt}/#{idx}")

    def test_rank13_keepdims1_prod_and_shape_size_consumers(self):
        dims = [f"d{i}" for i in range(13)]
        model = _make_model(
            [
                h.make_node("ReduceProd", ["x"], ["y"], keepdims=1),
                h.make_node("Shape", ["x"], ["sx"]),
                h.make_node("Size", ["x"], ["nx"]),
            ],
            "ev_r13_prod_meta",
            [h.make_tensor_value_info("x", T.INT32, dims)],
            [
                h.make_tensor_value_info("y", T.INT32, [1] * 13),
                h.make_tensor_value_info("sx", T.INT64, [13]),
                h.make_tensor_value_info("nx", T.INT64, []),
            ],
        )
        feeds = [
            {"x": np.full((1,) * 13, 9, dtype=np.int32)},
            {"x": np.empty((1, 0) + (1,) * 11, dtype=np.int32)},
            {"x": np.empty((1,) * 12 + (0,), dtype=np.int32)},
            {"x": np.empty((0,) * 13, dtype=np.int32)},
        ]
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(
                    model, work_dir=td,
                    config=DeploymentConfig(profile=profile, optimize=False),
                    input_shapes={"x": [(0, 1)] * 13},
                )
                with load(job) as handle:
                    for fd in feeds:
                        x = fd["x"]
                        want = {
                            "y": np.full((1,) * 13, 9 if x.size else 1, dtype=np.int32),
                            "sx": np.array(x.shape, dtype=np.int64),
                            "nx": np.array(x.size, dtype=np.int64),
                        }
                        _assert_bytes(self, handle.invoke(fd).outputs, want, f"prod_meta/{profile}")

    def test_rank13_partial_reduce_preserves_unreduced_extent(self):
        dims = [f"d{i}" for i in range(13)]
        model = _make_model(
            [
                h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "ev_r13_partial",
            [h.make_tensor_value_info("x", T.INT32, dims)],
            [
                h.make_tensor_value_info("y", T.INT32, ["d0"]),
                h.make_tensor_value_info("sy", T.INT64, [1]),
            ],
            [nh.from_array(np.arange(1, 13, dtype=np.int64), "axes")],
        )
        feeds = [
            {"x": np.full((1,) * 13, 5, dtype=np.int32)},
            {"x": np.empty((1, 0) + (1,) * 11, dtype=np.int32)},
            {"x": np.empty((0,) + (1,) * 12, dtype=np.int32)},
        ]
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(
                        model, work_dir=td,
                        config=DeploymentConfig(profile=profile, optimize=opt),
                        input_shapes={"x": [(0, 1)] * 13},
                    )
                    if opt:
                        _check_attempts(self, job, profile)
                    with load(job) as handle:
                        for fd in feeds:
                            x = fd["x"]
                            y = x.sum(axis=tuple(range(1, 13)), dtype=np.int32)
                            want = {"y": y, "sy": np.array(y.shape, dtype=np.int64)}
                            _assert_bytes(self, handle.invoke(fd).outputs, want, f"partial/{profile}/{opt}")

    def test_over_cap_int_reducesum_succeeds(self):
        # Whole-input INT32 ReduceSum with shape 13*(0..2) is
        # LEGAL and must compile/execute via direct runtime vectorized integer reduction (no cap raise).
        dims = [f"d{i}" for i in range(13)]
        model = _make_model(
            [h.make_node("ReduceSum", ["x"], ["y"], keepdims=0), h.make_node("Shape", ["x"], ["sx"])],
            "ev_r13_0_2_pos",
            [h.make_tensor_value_info("x", T.INT32, dims)],
            [h.make_tensor_value_info("y", T.INT32, []), h.make_tensor_value_info("sx", T.INT64, [13])],
        )
        full = np.arange(1, 8193, dtype=np.int32).reshape((2,) * 13)
        full[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] = np.int32(0x7FFFFFFF)
        full[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] = np.int32(1)  # exact int32 wrap
        feeds = [
            {"x": np.empty((0,) * 13, dtype=np.int32)},
            {"x": np.empty((2,) * 6 + (0,) + (2,) * 6, dtype=np.int32)},
            {"x": np.array([[[[[[[[[[[[[-1]]]]]]]]]]]]], dtype=np.int32)},
            {"x": full},
        ]
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(
                        model, work_dir=td,
                        config=DeploymentConfig(profile=profile, optimize=opt),
                        input_shapes={"x": [(0, 2)] * 13},
                    )
                    if opt:
                        _check_attempts(self, job, profile)
                    with load(job) as handle:
                        for fd in feeds:
                            x = fd["x"]
                            total = np.uint32(int(x.sum(dtype=np.int64)) & 0xFFFFFFFF if x.size else 0).view(np.int32)
                            want = {"y": np.array(total, dtype=np.int32), "sx": np.array(x.shape, dtype=np.int64)}
                            _assert_bytes(self, handle.invoke(fd).outputs, want, f"r13_0_2/{profile}/{opt}")

    def test_argmax_empty_status2(self):
        model = _make_model(
            [h.make_node("ArgMax", ["x"], ["y"], axis=0, keepdims=0)],
            "ev_argmax_empty",
            [h.make_tensor_value_info("x", T.FLOAT, ["n", 2])],
            [h.make_tensor_value_info("y", T.INT64, [2])],
        )
        with tempfile.TemporaryDirectory() as td:
            job = compile_onnx(
                model, work_dir=td,
                config=DeploymentConfig(profile="mini", optimize=False),
                input_shapes={"x": [(0, 2), 2]},
            )
            with load(job) as handle:
                out = handle.invoke({"x": np.array([[1.0, 5.0], [3.0, 2.0]], np.float32)}).outputs
                _assert_bytes(self, out, {"y": np.array([1, 0], np.int64)}, "argmax_live")
                with self.assertRaises(DeviceFault) as ctx:
                    handle.invoke({"x": np.empty((0, 2), np.float32)})
                self.assertIn("status 2", str(ctx.exception))
                self.assertIn("invalid_shape", str(ctx.exception))

    def test_rank13_minmax_identities_and_threshold_controls(self):
        # 1. ReduceMin / ReduceMax on rank-13 (0, 1) int32/float32 empty identities
        dims = [f"d{i}" for i in range(13)]
        for op_name, tp, dt, live_val, id_val in (
            ("ReduceMax", T.INT32, np.int32, 7, np.iinfo(np.int32).min),
            ("ReduceMin", T.INT32, np.int32, -7, np.iinfo(np.int32).max),
            ("ReduceMax", T.FLOAT, np.float32, -3.5, -np.inf),
            ("ReduceMin", T.FLOAT, np.float32, 3.5, np.inf),
        ):
            model = _make_model(
                [h.make_node(op_name, ["x"], ["y"], keepdims=0)],
                f"ev_r13_{op_name}_{tp}",
                [h.make_tensor_value_info("x", tp, dims)],
                [h.make_tensor_value_info("y", tp, [])],
            )
            with self.subTest(op=op_name, dtype=str(dt)), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(
                    model, work_dir=td,
                    config=DeploymentConfig(profile="mini", optimize=False),
                    input_shapes={"x": [(0, 1)] * 13},
                )
                with load(job) as handle:
                    _assert_bytes(self, handle.invoke({"x": np.full((1,) * 13, live_val, dtype=dt)}).outputs,
                                  {"y": np.array(live_val, dtype=dt)}, f"{op_name}/live")
                    _assert_bytes(self, handle.invoke({"x": np.empty((1,) * 6 + (0,) + (1,) * 6, dtype=dt)}).outputs,
                                  {"y": np.array(id_val, dtype=dt)}, f"{op_name}/empty")

        # 2. 1-axis (0, 4097) INT32 whole-input ReduceSum is LEGAL and MUST succeed via direct runtime fold
        # including n=0, partial final lane, n=4096, n=4097, and wrap.
        m_1d = _make_model(
            [h.make_node("ReduceSum", ["x"], ["y"], keepdims=0)],
            "ev_1d_4097",
            [h.make_tensor_value_info("x", T.INT32, ["n"])],
            [h.make_tensor_value_info("y", T.INT32, [])],
        )
        arr4097 = np.ones(4097, dtype=np.int32)
        arr4097[0] = np.int32(-2147483648)
        arr4097[1] = np.int32(-1)
        arr4097[-1] = np.int32(5)
        with tempfile.TemporaryDirectory() as td:
            job = compile_onnx(
                m_1d, work_dir=td,
                config=DeploymentConfig(profile="mini", optimize=False),
                input_shapes={"x": [(0, 4097)]},
            )
            with load(job) as handle:
                for arr in (
                    np.empty((0,), dtype=np.int32),
                    np.array([-1, 2, -3], dtype=np.int32),
                    np.ones(4096, dtype=np.int32),
                    arr4097,
                ):
                    want = np.uint32(int(arr.sum(dtype=np.int64)) & 0xFFFFFFFF if arr.size else 0).view(np.int32)
                    _assert_bytes(self, handle.invoke({"x": arr}).outputs,
                                  {"y": np.array(want, dtype=np.int32)}, f"1d_4097/n={arr.size}")

        # 3. 12 axes (0, 1) -> raw count = 4096 == kMaxVariants compiles fast via direct fold / empty collapse!
        dims12 = [f"d{i}" for i in range(12)]
        m_12d = _make_model(
            [h.make_node("ReduceSum", ["x"], ["y"], keepdims=0)],
            "ev_12d_4096",
            [h.make_tensor_value_info("x", T.INT32, dims12)],
            [h.make_tensor_value_info("y", T.INT32, [])],
        )
        with tempfile.TemporaryDirectory() as td:
            job = compile_onnx(
                m_12d, work_dir=td,
                config=DeploymentConfig(profile="mini", optimize=False),
                input_shapes={"x": [(0, 1)] * 12},
            )
            with load(job) as handle:
                _assert_bytes(self, handle.invoke({"x": np.full((1,) * 12, 11, dtype=np.int32)}).outputs,
                              {"y": np.array(11, dtype=np.int32)}, "12d/live")
                _assert_bytes(self, handle.invoke({"x": np.empty((0,) + (1,) * 11, dtype=np.int32)}).outputs,
                              {"y": np.array(0, dtype=np.int32)}, "12d/empty")

    def test_static_axis_alias_nonregression(self):
        model = _make_model(
            [h.make_node("MatMul", ["x", "w"], ["y"]), h.make_node("Shape", ["y"], ["sy"])],
            "ev_m1_alias",
            [h.make_tensor_value_info("x", T.FLOAT, ["N", 1]), h.make_tensor_value_info("w", T.FLOAT, [1, 3])],
            [h.make_tensor_value_info("y", T.FLOAT, ["N", 3]), h.make_tensor_value_info("sy", T.INT64, [2])],
        )
        w = np.array([[2.0, -1.0, 0.5]], np.float32)
        with tempfile.TemporaryDirectory() as td:
            job = compile_onnx(
                model, work_dir=td,
                config=DeploymentConfig(profile="mini", optimize=False),
                input_shapes={"x": [(1, 3), 1]},
            )
            with load(job) as handle:
                for n in (1, 2, 3):
                    x = np.arange(1, n + 1, dtype=np.float32).reshape(n, 1)
                    y = x @ w
                    _assert_bytes(self, handle.invoke({"x": x, "w": w}).outputs,
                                  {"y": y, "sy": np.array([n, 3], np.int64)}, f"m1/n={n}")

    def test_singleton_preserving_over_cap_int_reducesum_and_shape(self):
        # [1, N] axes=[1] and [N, 1] axes=[0] with N=0..4097 (4098 > 4096), keepdims 0/1 + Shape/Size.
        cases = [
            ("1n_ax1_kd0", [1, "n"], [1], 0, [(1, 1), (0, 4097)], [1], lambda n: (1, n)),
            ("1n_ax1_kd1", [1, "n"], [1], 1, [(1, 1), (0, 4097)], [1, 1], lambda n: (1, n)),
            ("n1_ax0_kd0", ["n", 1], [0], 0, [(0, 4097), (1, 1)], [1], lambda n: (n, 1)),
            ("n1_ax0_kd1", ["n", 1], [0], 1, [(0, 4097), (1, 1)], [1, 1], lambda n: (n, 1)),
        ]
        for label, in_sh, axes, kd, bounds, out_sh, mk_sh in cases:
            model = _make_model(
                [
                    h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=kd),
                    h.make_node("Shape", ["y"], ["sy"]),
                    h.make_node("Size", ["y"], ["ny"]),
                ],
                f"ev_sg_{label}",
                [h.make_tensor_value_info("x", T.INT32, in_sh)],
                [
                    h.make_tensor_value_info("y", T.INT32, out_sh),
                    h.make_tensor_value_info("sy", T.INT64, [len(out_sh)]),
                    h.make_tensor_value_info("ny", T.INT64, []),
                ],
                [h.make_tensor("axes", T.INT64, [len(axes)], axes)],
            )
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(case=label, profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                        job = compile_onnx(
                            model, work_dir=td,
                            config=DeploymentConfig(profile=profile, optimize=opt),
                            input_shapes={"x": bounds},
                        )
                        if opt:
                            _check_attempts(self, job, profile)
                        with load(job) as handle:
                            for n in (0, 1, 321, 4097):
                                arr = np.ones(mk_sh(n), dtype=np.int32)
                                if n == 4097:
                                    arr.ravel()[0] = np.int32(-2147483648)
                                    arr.ravel()[1] = np.int32(-1)
                                    arr.ravel()[-1] = np.int32(5)
                                want_v = np.uint32(int(arr.sum(dtype=np.int64)) & 0xFFFFFFFF if n else 0).view(np.int32)
                                want = {
                                    "y": np.full(out_sh, want_v, dtype=np.int32),
                                    "sy": np.array(out_sh, dtype=np.int64),
                                    "ny": np.array(1, dtype=np.int64),
                                }
                                _assert_bytes(self, handle.invoke({"x": arr}).outputs, want, f"{label}/{profile}/{opt}/n={n}")

    def test_singleton_u64_i64_high_bit_carry_and_zero_static_axis(self):
        # 1. uint64 & int64 high-word carry/wrap on [1, N] N=0..4097 axes=[1] keepdims=0.
        for tp, dt, samples in (
            (
                T.UINT64, np.uint64,
                [
                    np.zeros((1, 0), dtype=np.uint64),
                    np.array([[np.uint64(0xFFFFFFFF), np.uint64(1)]], dtype=np.uint64),
                    np.array([[np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(1)]], dtype=np.uint64),
                    np.array([[np.uint64(0x8000000000000000), np.uint64(0x8000000000000000), np.uint64(7)]], dtype=np.uint64),
                ],
            ),
            (
                T.INT64, np.int64,
                [
                    np.zeros((1, 0), dtype=np.int64),
                    np.array([[np.int64(0xFFFFFFFF), np.int64(1)]], dtype=np.int64),
                    np.array([[np.int64(0x7FFFFFFFFFFFFFFF), np.int64(1)]], dtype=np.int64),
                    np.array([[np.int64(-0x8000000000000000), np.int64(-1)]], dtype=np.int64),
                ],
            ),
        ):
            model = _make_model(
                [h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0)],
                f"ev_sg_carry_{tp}",
                [h.make_tensor_value_info("x", tp, [1, "n"])],
                [h.make_tensor_value_info("y", tp, [1])],
                [h.make_tensor("axes", T.INT64, [1], [1])],
            )
            for profile in ("mini", "ref"):
                with self.subTest(dtype=str(dt), profile=profile), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(
                        model, work_dir=td,
                        config=DeploymentConfig(profile=profile, optimize=True),
                        input_shapes={"x": [(1, 1), (0, 4097)]},
                    )
                    with load(job) as handle:
                        for arr in samples:
                            raw = sum(int(v) for v in arr.ravel()) & ((1 << 64) - 1)
                            want = np.array([np.uint64(raw)], dtype=np.uint64).view(dt)
                            _assert_bytes(self, handle.invoke({"x": arr}).outputs, {"y": want}, f"{dt}/{profile}/{arr.shape}")

        # 2. Zero static reduced axis [0, N] axes=[0] keepdims=0 -> exact 0 vector + preserved [N] Shape/Size!
        m_z0 = _make_model(
            [
                h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0),
                h.make_node("Shape", ["y"], ["sy"]),
                h.make_node("Size", ["y"], ["ny"]),
            ],
            "ev_zero_static_ax0",
            [h.make_tensor_value_info("x", T.INT32, [0, "n"])],
            [
                h.make_tensor_value_info("y", T.INT32, ["n"]),
                h.make_tensor_value_info("sy", T.INT64, [1]),
                h.make_tensor_value_info("ny", T.INT64, []),
            ],
            [h.make_tensor("axes", T.INT64, [1], [0])],
        )
        with tempfile.TemporaryDirectory() as td:
            job = compile_onnx(
                m_z0, work_dir=td,
                config=DeploymentConfig(profile="mini", optimize=True),
                input_shapes={"x": [(0, 0), (0, 4097)]},
            )
            with load(job) as handle:
                for n in (0, 1, 5, 4097):
                    arr = np.zeros((0, n), dtype=np.int32)
                    want = {
                        "y": np.zeros((n,), dtype=np.int32),
                        "sy": np.array([n], dtype=np.int64),
                        "ny": np.array(n, dtype=np.int64),
                    }
                    _assert_bytes(self, handle.invoke({"x": arr}).outputs, want, f"zero_static/n={n}")

    def test_multirow_mn_over_cap_reducesum_and_shape(self):
        # Dynamic [M, N] axes=[1], M=0..3, N=0..4097 (16,392 > 4096) via direct suffix-segmented ReduceSum.
        model = _make_model(
            [
                h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0),
                h.make_node("Shape", ["y"], ["sy"]),
                h.make_node("Size", ["y"], ["ny"]),
            ],
            "ev_mn_ax1",
            [h.make_tensor_value_info("x", T.INT32, ["m", "n"])],
            [
                h.make_tensor_value_info("y", T.INT32, ["m"]),
                h.make_tensor_value_info("sy", T.INT64, [1]),
                h.make_tensor_value_info("ny", T.INT64, []),
            ],
            [h.make_tensor("axes", T.INT64, [1], [1])],
        )
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(
                    model, work_dir=td,
                    config=DeploymentConfig(profile=profile, optimize=True),
                    input_shapes={"x": [(0, 3), (0, 4097)]},
                )
                with load(job) as handle:
                    for m_val, n_val in ((0, 0), (0, 5), (2, 0), (1, 1), (2, 321), (3, 4097)):
                        arr = np.arange(m_val * n_val, dtype=np.int32).reshape(m_val, n_val)
                        if m_val and n_val:
                            want_y = np.array([np.uint32(int(arr[r].sum(dtype=np.int64)) & 0xFFFFFFFF).view(np.int32)
                                               for r in range(m_val)], dtype=np.int32)
                        else:
                            want_y = np.zeros((m_val,), dtype=np.int32)
                        want = {
                            "y": want_y,
                            "sy": np.array([m_val], dtype=np.int64),
                            "ny": np.array(m_val, dtype=np.int64),
                        }
                        _assert_bytes(self, handle.invoke({"x": arr}).outputs, want, f"mn/{profile}/{m_val}x{n_val}")

    def test_suffix_prefix_m64_and_m65_n64_reducesum_and_shape(self):
        # Removes outerMax<=64 and outerMax*capacity<=1M caps via SIMD inclusive prefix sum + row-end differences.
        model = _make_model(
            [
                h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0),
                h.make_node("Shape", ["y"], ["sy"]),
                h.make_node("Size", ["y"], ["ny"]),
            ],
            "ev_mn_prefix_65",
            [h.make_tensor_value_info("x", T.INT32, ["m", "n"])],
            [
                h.make_tensor_value_info("y", T.INT32, ["m"]),
                h.make_tensor_value_info("sy", T.INT64, [1]),
                h.make_tensor_value_info("ny", T.INT64, []),
            ],
            [h.make_tensor("axes", T.INT64, [1], [1])],
        )
        for m_cap, n_cap, samples in (
            (64, 64, ((0, 0), (0, 64), (1, 0), (1, 64), (17, 33), (64, 64))),
            (65, 64, ((0, 0), (2, 0), (1, 1), (19, 37), (65, 64))),
        ):
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(m_cap=m_cap, n_cap=n_cap, profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                        job = compile_onnx(
                            model, work_dir=td,
                            config=DeploymentConfig(profile=profile, optimize=opt),
                            input_shapes={"x": [(0, m_cap), (0, n_cap)]},
                        )
                        with load(job) as handle:
                            for m_val, n_val in samples:
                                arr = (np.arange(m_val * n_val, dtype=np.int32).reshape(m_val, n_val) * np.int32(3)) - np.int32(7)
                                if m_val and n_val and m_val == m_cap and n_val == n_cap:
                                    arr[0, 0] = np.int32(-2147483648)
                                    arr[-1, -1] = np.int32(2147483647)
                                if m_val and n_val:
                                    want_y = np.array([np.uint32(int(arr[r].sum(dtype=np.int64)) & 0xFFFFFFFF).view(np.int32)
                                                       for r in range(m_val)], dtype=np.int32)
                                else:
                                    want_y = np.zeros((m_val,), dtype=np.int32)
                                want = {
                                    "y": want_y,
                                    "sy": np.array([m_val], dtype=np.int64),
                                    "ny": np.array(m_val, dtype=np.int64),
                                }
                                _assert_bytes(self, handle.invoke({"x": arr}).outputs, want, f"pfx/{m_cap}x{n_cap}/{profile}/{opt}/{m_val}x{n_val}")

    def test_suffix_prefix_i64_u64_high_bit_carry_and_wrap(self):
        # Modular 64-bit prefix difference exact across 2^32 carries, INT64_MIN/MAX, and UINT64_MAX.
        for label, ot, ndt, mask in (
            ("i64", T.INT64, np.int64, (1 << 64) - 1),
            ("u64", T.UINT64, np.uint64, (1 << 64) - 1),
        ):
            model = _make_model(
                [
                    h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0),
                    h.make_node("Shape", ["y"], ["sy"]),
                ],
                f"ev_pfx_{label}",
                [h.make_tensor_value_info("x", ot, ["m", "n"])],
                [
                    h.make_tensor_value_info("y", ot, ["m"]),
                    h.make_tensor_value_info("sy", T.INT64, [1]),
                ],
                [h.make_tensor("axes", T.INT64, [1], [1])],
            )
            for profile in ("mini", "ref"):
                with self.subTest(dtype=label, profile=profile), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(
                        model, work_dir=td,
                        config=DeploymentConfig(profile=profile, optimize=True),
                        input_shapes={"x": [(0, 19), (0, 17)]},
                    )
                    with load(job) as handle:
                        for m_val, n_val in ((0, 5), (3, 0), (1, 1), (19, 17)):
                            if m_val and n_val:
                                vals = []
                                for r in range(m_val):
                                    row = []
                                    for c in range(n_val):
                                        if label == "u64":
                                            row.append(((1 << 64) - 5) if (r == 0 and c == 0) else ((1 << 32) + r * 31 + c))
                                        else:
                                            row.append((-(1 << 63)) if (r == 0 and c == 0) else (((1 << 63) - 1) if (r == m_val - 1 and c == n_val - 1) else ((1 << 31) + r * 17 - c)))
                                    vals.append(row)
                                arr = np.array(vals, dtype=ndt)
                                want_y = np.array([sum(int(v) for v in vals[r]) & mask for r in range(m_val)], dtype=np.uint64).view(ndt)
                            else:
                                arr = np.zeros((m_val, n_val), dtype=ndt)
                                want_y = np.zeros((m_val,), dtype=ndt)
                            _assert_bytes(
                                self,
                                handle.invoke({"x": arr}).outputs,
                                {"y": want_y, "sy": np.array([m_val], dtype=np.int64)},
                                f"pfx64/{label}/{profile}/{m_val}x{n_val}",
                            )


if __name__ == "__main__":
    unittest.main()
