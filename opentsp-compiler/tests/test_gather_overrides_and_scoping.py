"""Regression tests for external Gather overridable inputs,
stale OOB default with valid override, 512 MiB lazy immutable Gather control,
and scoped IR-0 attribute parsing for adversarial input names."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _ext_tensor(name, arr, location, offset=0):
    t = T()
    t.name = name
    t.data_type = h.np_dtype_to_tensor_dtype(arr.dtype)
    for d in arr.shape:
        t.dims.append(int(d))
    t.data_location = T.EXTERNAL
    raw = np.ascontiguousarray(arr).tobytes()
    for k, v in (("location", location), ("offset", str(offset)), ("length", str(len(raw)))):
        e = t.external_data.add()
        e.key = k
        e.value = v
    return t


def _ext_meta(name, dtype, shape, location, offset, byte_len):
    t = T()
    t.name = name
    t.data_type = dtype
    for d in shape:
        t.dims.append(int(d))
    t.data_location = T.EXTERNAL
    for k, v in (("location", location), ("offset", str(offset)), ("length", str(byte_len))):
        e = t.external_data.add()
        e.key = k
        e.value = v
    return t


class GatherOverridesAndScopingTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_overridable_indices_and_table_and_stale_oob(self):
        d = np.array([10.0, 20.0], np.float32)
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                cfg = DeploymentConfig(profile=profile, optimize=optimize)
                # 1. External table D (immutable), overridable inline index I (graph input)
                with self.subTest(case="override_idx", profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    p = Path(td)
                    (p / "d.bin").write_bytes(d.tobytes())
                    g = h.make_graph(
                        [h.make_node("Gather", ["D", "I"], ["Y"], axis=0)],
                        "g_idx",
                        [h.make_tensor_value_info("I", T.INT64, [1])],
                        [h.make_tensor_value_info("Y", T.FLOAT, [1])],
                        [_ext_tensor("D", d, "d.bin"), nh.from_array(np.array([0], np.int64), "I")],
                    )
                    mp = p / "m.onnx"
                    onnx.save_model(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mp)
                    job = compile_onnx(mp, work_dir=td, config=cfg)
                    with load(job) as hnd:
                        np.testing.assert_array_equal(hnd.invoke({}).outputs["Y"], np.array([10.0], np.float32))
                        np.testing.assert_array_equal(
                            hnd.invoke({"I": np.array([1], np.int64)}).outputs["Y"], np.array([20.0], np.float32)
                        )

                # 2. Overridable external table D (graph input), constant index I=[0], plus Identity(D)
                with self.subTest(case="override_table", profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    p = Path(td)
                    (p / "d.bin").write_bytes(d.tobytes())
                    g = h.make_graph(
                        [h.make_node("Gather", ["D", "I"], ["Y"], axis=0), h.make_node("Identity", ["D"], ["Dout"])],
                        "g_tbl",
                        [h.make_tensor_value_info("D", T.FLOAT, [2])],
                        [h.make_tensor_value_info("Y", T.FLOAT, [1]), h.make_tensor_value_info("Dout", T.FLOAT, [2])],
                        [_ext_tensor("D", d, "d.bin"), nh.from_array(np.array([0], np.int64), "I")],
                    )
                    mp = p / "m.onnx"
                    onnx.save_model(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mp)
                    job = compile_onnx(mp, work_dir=td, config=cfg)
                    with load(job) as hnd:
                        o0 = hnd.invoke({}).outputs
                        np.testing.assert_array_equal(o0["Y"], np.array([10.0], np.float32))
                        np.testing.assert_array_equal(o0["Dout"], d)
                        d2 = np.array([99.0, 88.0], np.float32)
                        o1 = hnd.invoke({"D": d2}).outputs
                        np.testing.assert_array_equal(o1["Y"], np.array([99.0], np.float32))
                        np.testing.assert_array_equal(o1["Dout"], d2)

                # 3. Stale OOB default I=[99] (graph input) with valid runtime override I=[1]
                with self.subTest(case="stale_oob_override", profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    p = Path(td)
                    (p / "d.bin").write_bytes(d.tobytes())
                    g = h.make_graph(
                        [h.make_node("Gather", ["D", "I"], ["Y"], axis=0)],
                        "g_oob",
                        [h.make_tensor_value_info("I", T.INT64, [1])],
                        [h.make_tensor_value_info("Y", T.FLOAT, [1])],
                        [_ext_tensor("D", d, "d.bin"), nh.from_array(np.array([99], np.int64), "I")],
                    )
                    mp = p / "m.onnx"
                    onnx.save_model(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mp)
                    job = compile_onnx(mp, work_dir=td, config=cfg)
                    with load(job) as hnd:
                        np.testing.assert_array_equal(
                            hnd.invoke({"I": np.array([1], np.int64)}).outputs["Y"], np.array([20.0], np.float32)
                        )

                # 4. Conditional capture of overridable external D inside If branch
                with self.subTest(case="cond_capture", profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    p = Path(td)
                    (p / "d.bin").write_bytes(d.tobytes())
                    yes_g = h.make_graph([h.make_node("Identity", ["D"], ["out"])], "yes", [], [h.make_tensor_value_info("out", T.FLOAT, [2])])
                    no_g = h.make_graph([h.make_node("Add", ["D", "D"], ["out"])], "no", [], [h.make_tensor_value_info("out", T.FLOAT, [2])])
                    g = h.make_graph(
                        [h.make_node("If", ["flag"], ["Y"], then_branch=yes_g, else_branch=no_g)],
                        "g_cond",
                        [h.make_tensor_value_info("flag", T.BOOL, []), h.make_tensor_value_info("D", T.FLOAT, [2])],
                        [h.make_tensor_value_info("Y", T.FLOAT, [2])],
                        [_ext_tensor("D", d, "d.bin")],
                    )
                    mp = p / "m.onnx"
                    onnx.save_model(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mp)
                    job = compile_onnx(mp, work_dir=td, config=cfg)
                    with load(job) as hnd:
                        np.testing.assert_array_equal(hnd.invoke({"flag": np.array(True)}).outputs["Y"], d)
                        d2 = np.array([3.0, 4.0], np.float32)
                        np.testing.assert_array_equal(hnd.invoke({"flag": np.array(False), "D": d2}).outputs["Y"], d2 * 2)

    def test_512mib_immutable_external_gather_lazy_slice(self):
        """Non-input 512 MiB external table with constant index still folds lazily without materializing."""
        rows, cols = 65536, 2048  # 65536 * 2048 * 4 = 512 MiB
        total_bytes = rows * cols * 4
        target_row = 12345
        row_vals = np.arange(cols, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            bin_path = p / "huge.bin"
            with bin_path.open("wb") as fh:
                fh.truncate(total_bytes)
                fh.seek(target_row * cols * 4)
                fh.write(row_vals.tobytes())
            g = h.make_graph(
                [h.make_node("Gather", ["T", "I"], ["Y"], axis=0)],
                "g_huge",
                [],
                [h.make_tensor_value_info("Y", T.FLOAT, [1, cols])],
                [
                    _ext_meta("T", T.FLOAT, [rows, cols], "huge.bin", 0, total_bytes),
                    nh.from_array(np.array([target_row], np.int64), "I"),
                ],
            )
            mp = p / "m.onnx"
            onnx.save_model(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mp)
            job = compile_onnx(mp, work_dir=td, config=DeploymentConfig(profile="mini"))
            with load(job) as hnd:
                got = hnd.invoke({}).outputs["Y"]
            np.testing.assert_array_equal(got, row_vals.reshape(1, cols))

    def test_input_named_attr_literal(self):
        """Graph input literally named 'tsp_source.initializers = []' preserves default and override."""
        nm = "tsp_source.initializers = []"
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    g = h.make_graph(
                        [h.make_node("Identity", [nm], ["Y"])],
                        "g_attr",
                        [h.make_tensor_value_info(nm, T.FLOAT, [1])],
                        [h.make_tensor_value_info("Y", T.FLOAT, [1])],
                        [nh.from_array(np.array([3.0], np.float32), nm)],
                    )
                    job = compile_onnx(
                        h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10),
                        work_dir=td,
                        config=DeploymentConfig(profile=profile, optimize=optimize),
                    )
                    with load(job) as hnd:
                        np.testing.assert_array_equal(hnd.invoke({}).outputs["Y"], np.array([3.0], np.float32))
                        np.testing.assert_array_equal(
                            hnd.invoke({nm: np.array([7.0], np.float32)}).outputs["Y"], np.array([7.0], np.float32)
                        )


if __name__ == "__main__":
    unittest.main()
