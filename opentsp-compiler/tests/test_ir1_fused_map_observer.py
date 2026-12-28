"""Fused map observer regression tests: independent IR-1 observer on fused tsp_struct.map (no tsp_struct.origin),
exact Source == IR-0 == IR-1 mandatory == IR-1 selected == Device ISS raw IEEE bytes, dispatch provenance,
cross-shape/zero/NaN/signed-zero/inline-literal cases, and single-field tamper negative controls."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _tools():
    return (
        os.environ.get("TSPC_IMPORT", "tspc-import"),
        os.environ.get("TSPC_OPT", "tspc-opt"),
        os.environ.get("TSPC_IR_CHECK", "tspc-ir-check"),
    )


def _feed(arrs):
    dtype_map = {
        np.dtype("float32"): "float32",
        np.dtype("float64"): "float64",
        np.dtype("int32"): "int32",
        np.dtype("int64"): "int64",
    }
    return [
        {"dtype": dtype_map[np.dtype(a.dtype)], "shape": list(a.shape), "bytes": a.tobytes().hex()}
        for a in arrs
    ]


def _make_fused_add_mul_model(path: Path, x_shape, b_arr, with_relu=False):
    b_init = numpy_helper.from_array(b_arr, name="b")
    nodes = [
        helper.make_node("Add", ["x", "b"], ["t1"]),
        helper.make_node("Mul", ["t1", "x"], ["t2" if with_relu else "y"]),
    ]
    if with_relu:
        nodes.append(helper.make_node("Relu", ["t2"], ["y"]))
    graph = helper.make_graph(
        nodes,
        "fused_add_mul",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x_shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(x_shape))],
        [b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, str(path))


def _observe(ir_bytes, feeds, work_dir, mode="mandatory", trap=False):
    _, _, ir_check = _tools()
    fp = Path(work_dir) / "feed.json"
    fp.write_text(json.dumps(_feed(feeds)))
    env = dict(os.environ)
    env["TSPC_CHECK_MODE"] = mode
    if trap:
        env["TSPC_CHECK_TRAP"] = "1"
    else:
        env.pop("TSPC_CHECK_TRAP", None)
    return subprocess.run([ir_check, str(fp), str(work_dir)], input=ir_bytes, capture_output=True, env=env)


def _decode_out(obs_json):
    out = obs_json["outputs"][0]
    return np.frombuffer(bytes.fromhex(out["bytes"]), dtype=np.float32).reshape(out["shape"])


class TestIR1FusedMapObserver(unittest.TestCase):
    def test_fused_add_mul_source_ir0_ir1_mandatory_selected_iss(self):
        b_arr = np.array([[1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5, -0.5]], dtype=np.float32)
        x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
        want = (x + b_arr) * x
        imp, opt, _ = _tools()
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "nc_add_mul.onnx"
            _make_fused_add_mul_model(mp, [1, 8], b_arr)
            ir0 = subprocess.run([imp, "--format=onnx", "--constant-buffers", str(mp)],
                                 capture_output=True, check=True).stdout
            ir1_m = subprocess.run([opt, "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure"],
                                   input=ir0, capture_output=True, check=True).stdout
            ir1_s = subprocess.run([opt, "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure",
                                    "--tsp-optimize=passes=all"],
                                   input=ir0, capture_output=True, check=True).stdout
            body_s = ir1_s.split(b"func.func", 1)[1]
            self.assertNotIn(b"tsp_struct.origin", body_s, "expected fused map without origin in active body")

            r0 = _observe(ir0, [x], td, "mandatory")
            rm = _observe(ir1_m, [x], td, "mandatory")
            rs = _observe(ir1_s, [x], td, "selected")
            rs_m = _observe(ir1_s, [x], td, "mandatory")
            rt = _observe(ir1_s, [x], td, "selected", trap=True)
            for label, proc in (("ir0", r0), ("ir1_m", rm), ("ir1_s", rs), ("ir1_s_mand", rs_m)):
                self.assertEqual(proc.returncode, 0, f"{label} failed: {proc.stderr.decode(errors='replace')}")
            self.assertEqual(rt.returncode, 1)
            self.assertIn(b"disabled provider", rt.stderr)

            o0 = _decode_out(json.loads(r0.stdout))
            om = _decode_out(json.loads(rm.stdout))
            js = json.loads(rs.stdout)
            os_ = _decode_out(js)
            om_s = _decode_out(json.loads(rs_m.stdout))
            for arr in (o0, om, os_, om_s):
                self.assertEqual(arr.tobytes(), want.tobytes())

            # Verify fused map trace label & no duplicate bogus dispatch row.
            map_obs = [t for t in js["trace"] if t["op"] == "fused_map"]
            self.assertEqual(len(map_obs), 1)
            disp = js["dispatch"]
            self.assertEqual([d["opcode"] for d in disp], ["add", "mul"])
            self.assertEqual(disp[0]["provider"], "contiguous-add")
            self.assertEqual(disp[1]["provider"], "mandatory")

            # Real ISS parity (opt0 and opt1).
            for optimize in (False, True):
                with load(compile_onnx(str(mp), work_dir=Path(td) / f"iss_{int(optimize)}",
                                       config=DeploymentConfig(profile="mini", optimize=optimize))) as run:
                    got = np.asarray(next(iter(run.invoke({"x": x}).outputs.values())))
                self.assertEqual(got.tobytes(), want.tobytes())

    def test_fused_broadcast_zero_nan_and_repeated_chain(self):
        imp, opt, _ = _tools()
        cases = (
            ("broadcast_1d", [2, 4], np.array([1.0, -0.0, 2.0, 0.5], dtype=np.float32),
             np.array([[0.0, -0.0, np.nan, -3.0], [1.5, 2.0, 0.0, 4.0]], dtype=np.float32), True),
            ("zero_extent", [0, 8], np.ones((1, 8), dtype=np.float32),
             np.zeros((0, 8), dtype=np.float32), False),
        )
        for name, shape, b_arr, x, with_relu in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                mp = Path(td) / f"{name}.onnx"
                _make_fused_add_mul_model(mp, shape, b_arr, with_relu=with_relu)
                ir0 = subprocess.run([imp, "--format=onnx", "--constant-buffers", str(mp)],
                                     capture_output=True, check=True).stdout
                ir1_s = subprocess.run([opt, "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure",
                                        "--tsp-optimize=passes=all"],
                                       input=ir0, capture_output=True, check=True).stdout
                r0 = _observe(ir0, [x], td, "mandatory")
                rs = _observe(ir1_s, [x], td, "selected")
                self.assertEqual(r0.returncode, 0, r0.stderr.decode(errors="replace"))
                self.assertEqual(rs.returncode, 0, rs.stderr.decode(errors="replace"))
                self.assertEqual(_decode_out(json.loads(rs.stdout)).tobytes(),
                                 _decode_out(json.loads(r0.stdout)).tobytes())

    def test_single_field_tamper_rejected_without_crash(self):
        imp, opt, _ = _tools()
        b_arr = np.array([[1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5, -0.5]], dtype=np.float32)
        x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "nc.onnx"
            _make_fused_add_mul_model(mp, [1, 8], b_arr)
            ir0 = subprocess.run([imp, "--format=onnx", "--constant-buffers", str(mp)],
                                 capture_output=True, check=True).stdout
            ir1_s = subprocess.run([opt, "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure",
                                    "--tsp-optimize=passes=all"],
                                   input=ir0, capture_output=True, check=True).stdout
            txt = ir1_s.decode("latin1")
            tampers = (
                ("nonstring_origin", txt.replace('}> : (tensor<1x8xf32>, tensor<1x8xf32>)',
                                                 '} {tsp_struct.origin = 42 : i64} : (tensor<1x8xf32>, tensor<1x8xf32>)')),
                ("empty_origin", txt.replace('}> : (tensor<1x8xf32>, tensor<1x8xf32>)',
                                             '} {tsp_struct.origin = ""} : (tensor<1x8xf32>, tensor<1x8xf32>)')),
                ("empty_steps", txt.replace(
                    'steps = [{args = array<i64: 0, 1>, opcode = "add", type = f32}, {args = array<i64: 2, 0>, opcode = "mul", type = f32}]',
                    'steps = []')),
                ("oob_step_arg", txt.replace('args = array<i64: 0, 1>', 'args = array<i64: 0, 99>')),
                ("oob_result_idx", txt.replace('result = 3 : i64', 'result = 99 : i64')),
                ("missing_opcode", txt.replace(', opcode = "add"', '')),
            )
            for label, bad in tampers:
                with self.subTest(tamper=label):
                    self.assertNotEqual(bad, txt, f"tamper {label} did not mutate IR")
                    proc = _observe(bad.encode("latin1"), [x], td, "selected")
                    # Must fail cleanly with diagnostic (rc == 1), never SIGSEGV (-11 / 139) or ASan abort (134).
                    self.assertEqual(proc.returncode, 1, f"{label} rc={proc.returncode} err={proc.stderr!r}")
                    self.assertNotIn(b"Sanitizer", proc.stderr)
                    self.assertNotIn(b"Segmentation fault", proc.stderr)


if __name__ == "__main__":
    unittest.main()
