"""Portable CPU regressions for ONNX default composition via strict StableHLO eval."""

import hashlib
import tempfile
import unittest
from collections import UserDict
from pathlib import Path

import numpy as np
import onnx
from mlir import ir
from mlir.dialects import stablehlo
from onnx import TensorProto as T
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from tspc import compatibility, graph, semantic
from tspc.onnx import import_onnx


def _make_dense(arr, ranked_type):
    arr_c = np.array(arr, copy=True, order="C")
    elem = str(ranked_type.element_type)
    if elem == "i1":
        if arr_c.size == 0:
            return ir.DenseElementsAttr.get(b"", type=ranked_type)
        if np.all(arr_c == arr_c.flat[0]):
            return ir.DenseElementsAttr.get_splat(ranked_type, ir.BoolAttr.get(bool(arr_c.flat[0])))
        return ir.DenseElementsAttr.get(arr_c.astype(np.uint8).tobytes(), type=ranked_type)
    return ir.DenseElementsAttr.get(arr_c.tobytes(), type=ranked_type)


def _read_dense(attr):
    rt = ir.RankedTensorType(attr.type)
    shape = tuple(int(d) for d in rt.shape)
    elem = str(rt.element_type)
    count = int(np.prod(shape)) if shape else 1
    dt_map = {
        "f16": np.float16,
        "f32": np.float32,
        "i8": np.int8,
        "i32": np.int32,
        "i64": np.int64,
        "i1": np.bool_,
    }
    dt = np.dtype(dt_map[elem])
    if count == 0:
        return np.zeros(shape, dtype=dt)
    if elem == "i1":
        if attr.is_splat:
            return np.full(shape, bool(attr.get_splat_value().value), dtype=np.bool_)
        raw = bytes(memoryview(attr))
        if len(raw) == count:
            return (np.frombuffer(raw, dtype=np.uint8) != 0).reshape(shape).copy()
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:count]
        return bits.astype(np.bool_).reshape(shape).copy()
    raw = bytes(memoryview(attr))
    if len(raw) == dt.itemsize and count > 1:
        return np.repeat(np.frombuffer(raw, dtype=dt), count).reshape(shape).copy()
    if len(raw) != count * dt.itemsize:
        raise AssertionError(f"unexpected DenseElementsAttr byte length {len(raw)} for {shape} {elem}")
    return np.frombuffer(raw, dtype=dt).reshape(shape).copy()


def _strict_eval(mlir_text, args_np):
    with ir.Context() as ctx, ir.Location.unknown():
        stablehlo.register_dialect(ctx)
        ctx.allow_unregistered_dialects = False
        module = ir.Module.parse(mlir_text)
        module.operation.verify()
        main = [
            op
            for op in module.body.operations
            if op.operation.name == "func.func"
            and ir.StringAttr(op.attributes["sym_name"]).value == "main"
        ]
        if len(main) != 1:
            raise AssertionError("expected exactly one @main function")
        arg_types = [ir.RankedTensorType(t) for t in main[0].type.inputs]
        dense_args = [_make_dense(a, rt) for a, rt in zip(args_np, arg_types, strict=True)]
        out_attrs = stablehlo.eval_module(module, dense_args)
        return [_read_dense(oa) for oa in out_attrs]


def _model_digest(model):
    return hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest()


class OnnxDefaultCompositionTests(unittest.TestCase):
    def _assert_omit_override_omit(self, model, sequence, oracle_fn, *, check_ref=True):
        onnx.checker.check_model(model, full_check=True)
        prog = import_onnx(model)
        ref = ReferenceEvaluator(model) if check_ref else None
        for tag, overrides in sequence:
            merged = {**prog.defaults, **overrides}
            mlir_args = [merged[n] for n in prog.input_names] + [
                prog.weights[w] for w in prog.weights
            ]
            got = _strict_eval(prog.source, mlir_args)
            exp = oracle_fn(merged)
            self.assertEqual(len(got), len(exp), tag)
            for g, e in zip(got, exp, strict=True):
                self.assertEqual(g.shape, e.shape, tag)
                self.assertEqual(g.dtype, e.dtype, tag)
                self.assertEqual(g.tobytes(), e.tobytes(), f"{tag}: {g.tobytes().hex()} != {e.tobytes().hex()}")
            if ref is not None:
                ref_out = ref.run(None, overrides)
                for g, r in zip(got, ref_out, strict=True):
                    self.assertEqual(g.shape, r.shape, f"{tag} ref")
                    self.assertEqual(g.dtype, r.dtype, f"{tag} ref")
                    self.assertEqual(g.tobytes(), r.tobytes(), f"{tag} ref")
            # Mutate returned output to ensure isolation from stored defaults.
            if got[0].size and got[0].flags.writeable:
                if got[0].dtype.kind in ("i", "u", "b"):
                    got[0].flat[0] ^= 1
                else:
                    got[0].flat[0] = got[0].dtype.type(77.0)
        return prog

    def test_scalar_add_and_where_raw_signed_zero_nan_omit_override_omit(self):
        for dt_name, np_dt, onnx_dt in (
            ("f32", np.float32, T.FLOAT),
            ("f16", np.float16, T.FLOAT16),
        ):
            with self.subTest(scalar_add=dt_name):
                m = helper.make_model(
                    helper.make_graph(
                        [helper.make_node("Add", ["x", "b"], ["y"])],
                        f"scalar_add_{dt_name}",
                        [
                            helper.make_tensor_value_info("x", onnx_dt, []),
                            helper.make_tensor_value_info("b", onnx_dt, []),
                        ],
                        [helper.make_tensor_value_info("y", onnx_dt, [])],
                        initializer=[numpy_helper.from_array(np_dt(-0.0), "b")],
                    ),
                    opset_imports=[helper.make_opsetid("", 18)],
                    ir_version=6,
                )
                prog = self._assert_omit_override_omit(
                    m,
                    [
                        ("omit1", {"x": np_dt(-0.0)}),
                        ("override", {"x": np_dt(-0.0), "b": np_dt(2.5)}),
                        ("omit2", {"x": np_dt(-0.0)}),
                    ],
                    lambda f, dt=np_dt: [np.array(f["x"] + f["b"], dtype=dt)],
                )
                self.assertEqual(prog.defaults["b"].shape, ())
                self.assertEqual(graph._parse_graph_arguments(prog.source)[1]["shape"], [])

        nan_f32 = np.frombuffer((0x7FC12345).to_bytes(4, "little"), dtype=np.float32)[0]
        x_w = np.array([-0.0, 0.0, nan_f32, -1.5], dtype=np.float32)
        z_w = np.array([0.0, -0.0, 2.0, 3.0], dtype=np.float32)
        m_where = helper.make_model(
            helper.make_graph(
                [helper.make_node("Where", ["mask", "x", "z"], ["y"])],
                "where_bool_default",
                [
                    helper.make_tensor_value_info("mask", T.BOOL, [4]),
                    helper.make_tensor_value_info("x", T.FLOAT, [4]),
                    helper.make_tensor_value_info("z", T.FLOAT, [4]),
                ],
                [helper.make_tensor_value_info("y", T.FLOAT, [4])],
                initializer=[numpy_helper.from_array(np.array([True, False, True, False], np.bool_), "mask")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        prog_w = self._assert_omit_override_omit(
            m_where,
            [
                ("omit1", {"x": x_w, "z": z_w}),
                ("override", {"mask": np.array([False, True, False, True], np.bool_), "x": x_w, "z": z_w}),
                ("omit2", {"x": x_w, "z": z_w}),
            ],
            lambda f: [np.where(f["mask"], f["x"], f["z"])],
        )
        self.assertEqual(graph._parse_graph_arguments(prog_w.source)[0]["dtype"], "i1")

    def test_two_defaults_weight_name_collision_int8_transpose_and_external_isolation(self):
        w_real = np.array([10.0, 20.0], dtype=np.float32)
        d_i0 = np.array([1.0, 2.0], dtype=np.float32)
        d_b = np.array([100.0, 200.0], dtype=np.float32)
        m_two = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Mul", ["x", "w"], ["t1"]),
                    helper.make_node("Add", ["t1", "initializer_0"], ["t2"]),
                    helper.make_node("Add", ["t2", "b"], ["y"]),
                ],
                "two_defaults_collision",
                [
                    helper.make_tensor_value_info("x", T.FLOAT, [2]),
                    helper.make_tensor_value_info("initializer_0", T.FLOAT, [2]),
                    helper.make_tensor_value_info("b", T.FLOAT, [2]),
                ],
                [helper.make_tensor_value_info("y", T.FLOAT, [2])],
                initializer=[
                    numpy_helper.from_array(w_real, "w"),
                    numpy_helper.from_array(d_i0, "initializer_0"),
                    numpy_helper.from_array(d_b, "b"),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        x_two = np.array([2.0, 3.0], dtype=np.float32)
        ovr_i0 = np.array([5.0, 6.0], dtype=np.float32)
        prog_two = self._assert_omit_override_omit(
            m_two,
            [
                ("omit1", {"x": x_two}),
                ("override_i0", {"x": x_two, "initializer_0": ovr_i0}),
                ("omit2", {"x": x_two}),
            ],
            lambda f: [f["x"] * w_real + f["initializer_0"] + f["b"]],
        )
        self.assertEqual(prog_two.input_names, ("x", "initializer_0", "b"))
        self.assertEqual(list(prog_two.weights), ["initializer_0_"])
        # Mutate caller ModelProto and override array after import/eval; stored defaults stay intact.
        m_two.graph.initializer[1].raw_data = np.array([99.0, 99.0], np.float32).tobytes()
        ovr_i0[:] = -1.0
        self.assertEqual(prog_two.defaults["initializer_0"].tobytes(), d_i0.tobytes())
        self.assertEqual(prog_two.defaults["b"].tobytes(), d_b.tobytes())
        self.assertIsNone(prog_two.defaults["initializer_0"].base)
        self.assertFalse(prog_two.defaults["initializer_0"].flags.writeable)

        # Non-degenerate int8 Transpose [2,3] -> [3,2].
        i8_def = np.array([[-128, -1, 0], [1, 42, 127]], dtype=np.int8)
        i8_ovr = np.array([[5, 6, 7], [-8, -9, -10]], dtype=np.int8)
        m_tr = helper.make_model(
            helper.make_graph(
                [helper.make_node("Transpose", ["x"], ["y"], perm=[1, 0])],
                "i8_transpose",
                [helper.make_tensor_value_info("x", T.INT8, [2, 3])],
                [helper.make_tensor_value_info("y", T.INT8, [3, 2])],
                initializer=[numpy_helper.from_array(i8_def, "x")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        prog_tr = self._assert_omit_override_omit(
            m_tr,
            [("omit1", {}), ("override", {"x": i8_ovr}), ("omit2", {})],
            lambda f: [np.array(f["x"].T, copy=True, order="C")],
        )
        self.assertEqual(graph._parse_graph_arguments(prog_tr.source)[0]["dtype"], "i8")

        # EXTERNAL overridable default remains owned and unchanged after on-disk clobber.
        ext_arr = np.array([1.25, -0.0, -4.5], dtype=np.float32)
        m_ext = helper.make_model(
            helper.make_graph(
                [helper.make_node("Add", ["x", "b"], ["y"])],
                "ext_add",
                [
                    helper.make_tensor_value_info("x", T.FLOAT, [3]),
                    helper.make_tensor_value_info("b", T.FLOAT, [3]),
                ],
                [helper.make_tensor_value_info("y", T.FLOAT, [3])],
                initializer=[numpy_helper.from_array(ext_arr, "b")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            m_path = td_path / "m.onnx"
            onnx.save(
                m_ext,
                str(m_path),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="b.bin",
                size_threshold=0,
            )
            prog_ext = import_onnx(m_path)
            (td_path / "b.bin").write_bytes(b"\x00" * ext_arr.nbytes)
        self.assertIsNone(prog_ext.defaults["b"].base)
        self.assertEqual(prog_ext.defaults["b"].tobytes(), ext_arr.tobytes())
        x_e = np.array([0.5, -0.0, 4.5], dtype=np.float32)
        out_e = _strict_eval(prog_ext.source, [x_e, prog_ext.defaults["b"]])
        self.assertEqual(out_e[0].tobytes(), (x_e + ext_arr).tobytes())

    def test_boundaries_i64_zero_userdict_and_semantic_conflicts(self):
        # High-bit i64 Add evaluates accurately in StableHLO but is rejected by graph transport.
        i64_def = np.array([-(1 << 63), (1 << 62) + 7], dtype=np.int64)
        x_i64 = np.array([1, 2], dtype=np.int64)
        m_i64 = helper.make_model(
            helper.make_graph(
                [helper.make_node("Add", ["x", "b"], ["y"])],
                "i64_high_add",
                [
                    helper.make_tensor_value_info("x", T.INT64, [2]),
                    helper.make_tensor_value_info("b", T.INT64, [2]),
                ],
                [helper.make_tensor_value_info("y", T.INT64, [2])],
                initializer=[numpy_helper.from_array(i64_def, "b")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        prog_i64 = self._assert_omit_override_omit(
            m_i64,
            [("omit1", {"x": x_i64})],
            lambda f: [f["x"] + f["b"]],
        )
        with self.assertRaisesRegex(ValueError, "not implemented for i64"):
            graph._parse_graph_arguments(prog_i64.source)

        # ArgMax emits bounded i32 with index_outputs=('idx',) for graph i64 widening.
        m_am = helper.make_model(
            helper.make_graph(
                [helper.make_node("ArgMax", ["x"], ["idx"], axis=1, keepdims=0)],
                "am_i64_out",
                [helper.make_tensor_value_info("x", T.FLOAT, [2, 3])],
                [helper.make_tensor_value_info("idx", T.INT64, [2])],
                initializer=[
                    numpy_helper.from_array(
                        np.array([[1.0, 3.0, 2.0], [5.0, 4.0, 0.0]], np.float32), "x"
                    )
                ],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        prog_am = self._assert_omit_override_omit(
            m_am,
            [("omit1", {})],
            lambda f: [np.argmax(f["x"], axis=1).astype(np.int32)],
            check_ref=False,
        )
        self.assertEqual(prog_am.index_outputs, ("idx",))

        # Zero-size [0] is rejected by graph._parse_graph_arguments; UserDict rejected by _seal_input_defaults.
        m_zero = helper.make_model(
            helper.make_graph(
                [helper.make_node("Add", ["x", "b"], ["y"])],
                "zero_add",
                [
                    helper.make_tensor_value_info("x", T.FLOAT, [0]),
                    helper.make_tensor_value_info("b", T.FLOAT, [0]),
                ],
                [helper.make_tensor_value_info("y", T.FLOAT, [0])],
                initializer=[numpy_helper.from_array(np.zeros((0,), np.float32), "b")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        prog_zero = import_onnx(m_zero)
        with self.assertRaisesRegex(ValueError, "positive static tensor dimensions"):
            graph._parse_graph_arguments(prog_zero.source)
        with self.assertRaisesRegex(ValueError, "must be a mapping"):
            compatibility._seal_input_defaults(
                UserDict({"b": np.float32(1.0)}), [{"name": "b", "shape": [], "dtype": "float32"}]
            )

        # semantic.import_program rejects conflicting defaults and keeps caller unchanged.
        for label, in_sh, in_dt, arr, ish, err_re in (
            ("scalar_match", [], T.FLOAT, np.float32(1.0), None, None),
            (
                "scalar_vs_1",
                [],
                T.FLOAT,
                np.array([1.0], np.float32),
                None,
                r"Inferred shape and existing shape differ in rank for 'x': \(1\) vs \(0\)",
            ),
            (
                "zero_vs_1",
                [0],
                T.FLOAT,
                np.array([1.0], np.float32),
                None,
                r"Inferred shape and existing shape differ in dimension 0 for 'x': \(1\) vs \(0\)",
            ),
            (
                "dtype_conflict",
                [2],
                T.FLOAT,
                np.array([1, 2], np.int32),
                None,
                r"Inferred elem type differs from existing elem type for 'x': \(6\) vs \(1\)",
            ),
            (
                "sym_N2_vs_3",
                ["N"],
                T.FLOAT,
                np.array([1.0, 2.0, 3.0], np.float32),
                {"x": [2]},
                r"Inferred shape and existing shape differ in dimension 0 for 'x': \(3\) vs \(2\)",
            ),
            ("sym_N2_match", ["N"], T.FLOAT, np.array([1.0, 2.0], np.float32), {"x": [2]}, None),
        ):
            m_s = helper.make_model(
                helper.make_graph(
                    [helper.make_node("Identity", ["x"], ["y"])],
                    label,
                    [helper.make_tensor_value_info("x", in_dt, in_sh)],
                    [helper.make_tensor_value_info("y", in_dt, in_sh)],
                    initializer=[numpy_helper.from_array(arr, "x")],
                ),
                opset_imports=[helper.make_opsetid("", 18)],
                ir_version=6,
            )
            before = _model_digest(m_s)
            if err_re is None:
                p_s, _ = semantic.import_program(m_s, input_shapes=ish)
                self.assertEqual(p_s.inputs[0].name, "x")
            else:
                with self.assertRaisesRegex(onnx.shape_inference.InferenceError, err_re):
                    semantic.import_program(m_s, input_shapes=ish)
            self.assertEqual(_model_digest(m_s), before, label)


if __name__ == "__main__":
    unittest.main()
