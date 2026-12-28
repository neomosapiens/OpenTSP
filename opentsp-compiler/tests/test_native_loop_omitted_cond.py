"""End-to-end native ONNX Loop omitted-condition tests (IR-0, IR-1, Device ISS).

Spec contract (ONNX Loop-16 / opset 18 and Loop-21):
  - `(trip_count, "")` ignores body `cond_out` for termination (`for i in range(max(0, M))`).
  - `(trip_count, cond)` stops permanently when initial `cond` or any body `cond_out` is False.
  - Option A (documented ambiguity in loop36, aligned with `tspc/regions.py`): when `cond` is
    omitted, `cond_in` starts True at `i=0` and carries prior `cond_out` for `i>=1` without
    affecting termination.
"""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.faults import DeviceFault
from tspc.pipeline import compile_onnx


def _tensor_json(arr):
    a = np.asarray(arr)
    if a.ndim > 0:
        a = np.ascontiguousarray(a)
    return {"dtype": a.dtype.name, "shape": [int(d) for d in a.shape], "bytes": a.tobytes(order="C").hex()}


def _model(nodes, inputs, outputs, opset):
    m = h.make_model(
        h.make_graph(nodes, f"loop_op{opset}", inputs, outputs),
        opset_imports=[h.make_opsetid("", opset)],
    )
    onnx.checker.check_model(m, full_check=True)
    return m


def _assert_raw_bytes(tc, got, want, label):
    tc.assertEqual(got.dtype, want.dtype, f"{label}: dtype {got.dtype} != {want.dtype}")
    tc.assertEqual(got.shape, want.shape, f"{label}: shape {got.shape} != {want.shape}")
    tc.assertEqual(got.tobytes(), want.tobytes(), f"{label}: raw bytes differ")


def _ircheck_eval(tc, model, feeds, expected, profile="mini", seq_cap=None, expect_status=0):
    imp = os.environ["TSPC_IMPORT"]
    opt = os.environ["TSPC_OPT"]
    irc = os.environ["TSPC_IR_CHECK"]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        p_imp = subprocess.run(
            [imp, "--format=onnx"],
            input=model.SerializeToString(),
            capture_output=True,
            timeout=15,
        )
        tc.assertEqual(p_imp.returncode, 0, f"tspc-import failed: {p_imp.stderr.decode(errors='replace')}")
        p_sem = subprocess.run(
            [opt, f"--tspc-machine={profile}", "--tsp-semantics", "--emit-bytecode"],
            input=p_imp.stdout,
            capture_output=True,
            timeout=15,
        )
        tc.assertEqual(p_sem.returncode, 0, f"tspc-opt semantics failed: {p_sem.stderr.decode(errors='replace')}")
        ir0_bc = p_sem.stdout

        in_order = [vi.name for vi in model.graph.input]
        out_order = [vi.name for vi in model.graph.output]
        fpath = td / "feeds.json"
        fpath.write_text(json.dumps([_tensor_json(feeds[name]) for name in in_order]))

        # Check IR-0 (mandatory) and IR-1 (mandatory=unoptimized, selected=optimized).
        checks = (
            ("ir0_mandatory", 0, "mandatory", None),
            ("ir1_mandatory", 1, "mandatory", False),
            ("ir1_selected", 1, "selected", True),
        )
        for label, level, check_mode, optimize in checks:
            if level == 0:
                ir_bc = ir0_bc
            else:
                cmd = [opt, f"--tspc-machine={profile}", "--tsp-structure"]
                if optimize:
                    cmd.append("--tsp-optimize=passes=all")
                cmd.append("--emit-bytecode")
                po = subprocess.run(cmd, input=ir0_bc, capture_output=True, timeout=15)
                tc.assertEqual(po.returncode, 0, f"tspc-opt ({label}) failed: {po.stderr.decode(errors='replace')}")
                ir_bc = po.stdout
            env = {**os.environ, "TSPC_CHECK_MODE": check_mode}
            pi = subprocess.run(
                [irc, str(fpath), str(td)],
                input=ir_bc,
                capture_output=True,
                env=env,
                timeout=15,
            )
            if expect_status != 0:
                tc.assertNotEqual(pi.returncode, 0, f"{label}: expected nonzero rc, got 0")
                continue
            tc.assertEqual(pi.returncode, 0, f"{label} eval failed: {pi.stderr.decode(errors='replace')}")
            out_doc = json.loads(pi.stdout.decode("utf-8"))
            if level == 1:
                tc.assertEqual(out_doc.get("level"), 1, f"{label}: unexpected IR level {out_doc.get('level')}")
                tc.assertEqual(out_doc.get("mode"), check_mode, f"{label}: unexpected check mode {out_doc.get('mode')}")
            out_list = out_doc["outputs"]
            tc.assertEqual(len(out_list), len(out_order), f"{label}: output arity mismatch")
            for name, item in zip(out_order, out_list, strict=True):
                want = np.asarray(expected[name])
                if want.ndim > 0:
                    want = np.ascontiguousarray(want)
                raw = bytes.fromhex(item["bytes"])
                tc.assertEqual(item["dtype"], want.dtype.name, f"{label}[{name}] dtype")
                tc.assertEqual(item["shape"], list(want.shape), f"{label}[{name}] shape")
                tc.assertEqual(raw, want.tobytes(order="C"), f"{label}[{name}] raw bytes")


def _body_multi_scan():
    return h.make_graph(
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
            h.make_node("Identity", ["acc64_out"], ["scan_out"]),
        ],
        "body_multi",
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
            h.make_tensor_value_info("scan_out", T.INT64, [2]),
        ],
    )


def _body_read_cond():
    return h.make_graph(
        [
            h.make_node("Constant", [], ["one"], value=nh.from_array(np.array(1, np.int64))),
            h.make_node("Constant", [], ["ten"], value=nh.from_array(np.array(10, np.int64))),
            h.make_node("Where", ["c", "one", "ten"], ["delta"]),
            h.make_node("Add", ["acc", "delta"], ["acc_out"]),
            h.make_node("Equal", ["i", "one"], ["c_out"]),
        ],
        "body_read_c",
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


def _body_guard_oob():
    return h.make_graph(
        [
            h.make_node("Constant", [], ["f"], value=nh.from_array(np.bool_(False))),
            h.make_node("Constant", [], ["one"], value=nh.from_array(np.array(1, np.int64))),
            h.make_node("Constant", [], ["zero"], value=nh.from_array(np.array(0, np.int64))),
            h.make_node("Constant", [], ["oob"], value=nh.from_array(np.array(9, np.int64))),
            h.make_node("Constant", [], ["tbl"], value=nh.from_array(np.array([10, 20], np.int64))),
            h.make_node("Equal", ["i", "one"], ["is_one"]),
            h.make_node("Where", ["is_one", "oob", "zero"], ["idx"]),
            h.make_node("Gather", ["tbl", "idx"], ["picked"], axis=0),
            h.make_node("Add", ["acc", "picked"], ["acc_out"]),
        ],
        "body_guard",
        [
            h.make_tensor_value_info("i", T.INT64, []),
            h.make_tensor_value_info("c", T.BOOL, []),
            h.make_tensor_value_info("acc", T.INT64, []),
        ],
        [
            h.make_tensor_value_info("f", T.BOOL, []),
            h.make_tensor_value_info("acc_out", T.INT64, []),
        ],
    )


def _spec_multi_scan(m_val, feeds):
    # Independent spec oracle for (M, "") with always-False cond_out.
    acc64 = feeds["acc64_0"].copy()
    acc32 = feeds["acc32_0"].copy()
    zf = feeds["zf_0"].copy()
    sf = feeds["sf_0"].copy()
    nz = np.array([-0.0, 0.0], np.float32)
    hist = []
    for i in range(max(0, int(m_val))):
        acc64 = acc64 + np.int64(i * 10 + 1)
        acc32 = np.int32(acc32 + np.int32(3))
        sf = sf + nz
        hist.append(acc64.copy())
    scan = np.stack(hist, axis=0) if hist else np.empty((0, 2), np.int64)
    return {"acc64_y": acc64, "acc32_y": acc32, "zf_y": zf, "sf_y": sf, "scan_y": scan}


class NativeLoopOmittedCondTests(unittest.TestCase):
    def _run_iss(self, label, model, feeds, expected, profile="mini", optimize=False, seq_cap=None, expect_err=False, expect_substr=None):
        cfg = DeploymentConfig(profile=profile, optimize=optimize, ranks=1, binding=(0,), owners=())
        ckw = {"work_dir": None, "config": cfg}
        if seq_cap is not None:
            ckw["sequence_capacity"] = seq_cap
        with tempfile.TemporaryDirectory() as td:
            ckw["work_dir"] = Path(td) / "dep"
            dep = compile_onnx(model, **ckw)
            with load(dep) as handle:
                if expect_err:
                    with self.assertRaises(DeviceFault) as ctx:
                        handle.invoke(feeds)
                    if expect_substr is not None:
                        self.assertIn(expect_substr, str(ctx.exception), f"{label}: unexpected fault {ctx.exception}")
                    return ctx.exception
                res = handle.invoke(feeds)
                for name, want in expected.items():
                    _assert_raw_bytes(self, res.outputs[name], want, f"{label}[{name}]")
                return res

    def test_omitted_cond_static_and_dynamic_trips_multi_dtype_scan(self):
        feeds = {
            "acc64_0": np.array([5, -3], np.int64),
            "acc32_0": np.array(-2, np.int32),
            "zf_0": np.array([-0.0, 0.0], np.float32),
            "sf_0": np.array([-0.0, -0.0], np.float32),
        }
        carries = [
            h.make_tensor_value_info("acc64_0", T.INT64, [2]),
            h.make_tensor_value_info("acc32_0", T.INT32, []),
            h.make_tensor_value_info("zf_0", T.FLOAT, [2]),
            h.make_tensor_value_info("sf_0", T.FLOAT, [2]),
        ]
        outs = [
            h.make_tensor_value_info("acc64_y", T.INT64, [2]),
            h.make_tensor_value_info("acc32_y", T.INT32, []),
            h.make_tensor_value_info("zf_y", T.FLOAT, [2]),
            h.make_tensor_value_info("sf_y", T.FLOAT, [2]),
            h.make_tensor_value_info("scan_y", T.INT64, [None, 2]),
        ]
        for opset in (18, 21):
            for m_val in (0, 1, 3, -1, -(1 << 62)):
                m = _model(
                    [
                        h.make_node("Constant", [], ["M"], value=nh.from_array(np.array(m_val, np.int64))),
                        h.make_node(
                            "Loop",
                            ["M", "", "acc64_0", "acc32_0", "zf_0", "sf_0"],
                            ["acc64_y", "acc32_y", "zf_y", "sf_y", "scan_y"],
                            body=_body_multi_scan(),
                        ),
                    ],
                    carries, outs, opset,
                )
                exp = _spec_multi_scan(m_val, feeds)
                if opset == 18 and m_val in (0, 1, 3, -1):
                    for profile in ("mini", "ref"):
                        for opt in (False, True):
                            with self.subTest(case="static", op=opset, m=m_val, profile=profile, opt=opt):
                                self._run_iss(f"static_m{m_val}_{profile}_o{int(opt)}", m, feeds, exp, profile=profile, optimize=opt, seq_cap=3)
                else:
                    with self.subTest(case="static_mini", op=opset, m=m_val):
                        self._run_iss(f"static_op{opset}_m{m_val}", m, feeds, exp, profile="mini", optimize=False, seq_cap=3)
                if m_val in (0, 1, 3, -1):
                    with self.subTest(case="ircheck", op=opset, m=m_val):
                        _ircheck_eval(self, m, feeds, exp, seq_cap=3)

            # Dynamic M (0, 1, 3, -1) and high safe i64 bound (2**40 -> status 3, no hanging).
            m_dyn = _model(
                [
                    h.make_node(
                        "Loop",
                        ["M", "", "acc64_0", "acc32_0", "zf_0", "sf_0"],
                        ["acc64_y", "acc32_y", "zf_y", "sf_y", "scan_y"],
                        body=_body_multi_scan(),
                    ),
                ],
                [h.make_tensor_value_info("M", T.INT64, [])] + carries, outs, opset,
            )
            cfg = DeploymentConfig(profile="mini", optimize=False, ranks=1, binding=(0,), owners=())
            with tempfile.TemporaryDirectory() as td:
                dep = compile_onnx(m_dyn, work_dir=Path(td) / "dyn", config=cfg, sequence_capacity=3)
                with load(dep) as handle:
                    for m_val in (0, 1, 3, -1):
                        fd = dict(feeds, M=np.array(m_val, np.int64))
                        exp = _spec_multi_scan(m_val, feeds)
                        with self.subTest(case="dyn", op=opset, m=m_val):
                            res = handle.invoke(fd)
                            for k, w in exp.items():
                                _assert_raw_bytes(self, res.outputs[k], w, f"dyn_op{opset}_m{m_val}[{k}]")
                    # High safe finite i64 bound must NOT exit early on cond_out=False and must NOT hang.
                    with self.subTest(case="dyn_high_i64_cap_exceeded", op=opset):
                        with self.assertRaises(DeviceFault) as ctx:
                            handle.invoke(dict(feeds, M=np.array(1 << 40, np.int64)))
                        self.assertIn("status 3", str(ctx.exception),
                                      f"expected capacity_exceeded status 3 for M=2**40 > seq_cap=3, got {ctx.exception}")

    def test_cond_in_carry_option_a_and_explicit_cond_no_resurrection(self):
        for opset in (18, 21):
            m_abs = _model(
                [
                    h.make_node("Constant", [], ["M"], value=nh.from_array(np.array(3, np.int64))),
                    h.make_node("Loop", ["M", "", "acc0"], ["acc_y"], body=_body_read_cond()),
                ],
                [h.make_tensor_value_info("acc0", T.INT64, [])],
                [h.make_tensor_value_info("acc_y", T.INT64, [])],
                opset,
            )
            fd0 = {"acc0": np.array(0, np.int64)}
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(case="omitted_cond_in", op=opset, profile=profile, opt=opt):
                        self._run_iss(f"condin_op{opset}_{profile}_o{int(opt)}", m_abs, fd0,
                                      {"acc_y": np.array(12, np.int64)}, profile=profile, optimize=opt)
            _ircheck_eval(self, m_abs, fd0, {"acc_y": np.array(12, np.int64)})

            m_exp = _model(
                [
                    h.make_node("Constant", [], ["M"], value=nh.from_array(np.array(3, np.int64))),
                    h.make_node("Loop", ["M", "cond", "acc0"], ["acc_y"], body=_body_read_cond()),
                ],
                [h.make_tensor_value_info("cond", T.BOOL, []), h.make_tensor_value_info("acc0", T.INT64, [])],
                [h.make_tensor_value_info("acc_y", T.INT64, [])],
                opset,
            )
            for flag, want in ((True, 1), (False, 0)):
                fd = {"cond": np.array(flag, np.bool_), "acc0": np.array(0, np.int64)}
                with self.subTest(case="explicit_no_resurrect", op=opset, flag=flag):
                    self._run_iss(f"exp_{flag}_op{opset}", m_exp, fd, {"acc_y": np.array(want, np.int64)})
                    _ircheck_eval(self, m_exp, fd, {"acc_y": np.array(want, np.int64)})

    def test_guarded_oob_and_nested_if_control(self):
        # Omitted cond with cond_out=False on i=0 MUST still execute i=1 and fault on Gather OOB.
        m_g_abs = _model(
            [
                h.make_node("Constant", [], ["M"], value=nh.from_array(np.array(3, np.int64))),
                h.make_node("Loop", ["M", "", "acc0"], ["acc_y"], body=_body_guard_oob()),
            ],
            [h.make_tensor_value_info("acc0", T.INT64, [])],
            [h.make_tensor_value_info("acc_y", T.INT64, [])],
            18,
        )
        self._run_iss("oob_omitted", m_g_abs, {"acc0": np.array(0, np.int64)}, {}, expect_err=True)

        # Explicit cond=True stops after i=0 -> NO fault, returns 10. Explicit cond=False -> returns 0.
        m_g_exp = _model(
            [
                h.make_node("Constant", [], ["M"], value=nh.from_array(np.array(3, np.int64))),
                h.make_node("Loop", ["M", "cond", "acc0"], ["acc_y"], body=_body_guard_oob()),
            ],
            [h.make_tensor_value_info("cond", T.BOOL, []), h.make_tensor_value_info("acc0", T.INT64, [])],
            [h.make_tensor_value_info("acc_y", T.INT64, [])],
            18,
        )
        self._run_iss("oob_exp_true", m_g_exp, {"cond": np.array(True, np.bool_), "acc0": np.array(0, np.int64)},
                      {"acc_y": np.array(10, np.int64)})
        self._run_iss("oob_exp_false", m_g_exp, {"cond": np.array(False, np.bool_), "acc0": np.array(0, np.int64)},
                      {"acc_y": np.array(0, np.int64)})

        # Nested control flow: omitted-cond Loop inside If(branch).
        then_g = h.make_graph(
            [
                h.make_node("Constant", [], ["M"], value=nh.from_array(np.array(3, np.int64))),
                h.make_node("Loop", ["M", "", "acc0"], ["y"], body=_body_read_cond()),
            ],
            "then_g", [], [h.make_tensor_value_info("y", T.INT64, [])],
        )
        else_g = h.make_graph(
            [h.make_node("Identity", ["acc0"], ["y"])],
            "else_g", [], [h.make_tensor_value_info("y", T.INT64, [])],
        )
        m_nest = _model(
            [h.make_node("If", ["br"], ["y"], then_branch=then_g, else_branch=else_g)],
            [h.make_tensor_value_info("br", T.BOOL, []), h.make_tensor_value_info("acc0", T.INT64, [])],
            [h.make_tensor_value_info("y", T.INT64, [])],
            18,
        )
        self._run_iss("nested_if_true", m_nest, {"br": np.array(True, np.bool_), "acc0": np.array(0, np.int64)},
                      {"y": np.array(12, np.int64)})
        self._run_iss("nested_if_false", m_nest, {"br": np.array(False, np.bool_), "acc0": np.array(7, np.int64)},
                      {"y": np.array(7, np.int64)})


if __name__ == "__main__":
    unittest.main()
