"""Focused offline CPU tests preventing overridable initializer shape specialization."""

import hashlib
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper, numpy_helper

from tspc import pipeline, semantic
from tspc.contracts import CompilationError


def _dims(vi):
    tt = vi.type.tensor_type
    if not tt.HasField("shape"):
        return None
    return [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in tt.shape.dim]


def _is_unspecialized(sh):
    return sh is None or any(not isinstance(d, int) or d == "?" for d in sh)


def _digest(model):
    return hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest()


def _reducesum_ov(ir_version=6, out_shape=(None,), *, axes_in_input=True, sym=False, direct=False):
    x_shape = ["M", "N"] if sym else [2, 3]
    x = helper.make_tensor_value_info("x", T.FLOAT, x_shape)
    axes_vi = helper.make_tensor_value_info("axes", T.INT64, [1])
    axes_init = numpy_helper.from_array(np.array([0], np.int64), "axes")
    y = helper.make_tensor_value_info("y", T.FLOAT, list(out_shape))
    if direct:
        nodes = [helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0)]
    else:
        nodes = [
            helper.make_node("ReduceSum", ["x", "axes"], ["r"], keepdims=0),
            helper.make_node("Identity", ["r"], ["y"]),
        ]
    inputs = [x, axes_vi] if axes_in_input else [x]
    graph = helper.make_graph(nodes, "rs_ov", inputs, [y], initializer=[axes_init])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=ir_version)


class OverridableInitializerInferenceTests(unittest.TestCase):
    def test_direct_infer_does_not_specialize_overridable_axes_or_non_axes(self):
        # IR 6 and IR 10 ReduceSum with overridable axes=[0] default and [None] output.
        for ir_ver in (6, 10):
            model = _reducesum_ov(ir_version=ir_ver, out_shape=[None], axes_in_input=True)
            onnx.checker.check_model(model, full_check=True)
            before = _digest(model)
            inferred = semantic._infer_shapes_with_collectives(
                model, {"": 18}, strict_mode=True, data_prop=True
            )
            self.assertEqual(_digest(model), before)
            self.assertEqual([i.name for i in inferred.graph.initializer], ["axes"])
            np.testing.assert_array_equal(
                numpy_helper.to_array(inferred.graph.initializer[0]), np.array([0], np.int64)
            )
            vis = {v.name: _dims(v) for v in (*inferred.graph.value_info, *inferred.graph.output)}
            self.assertTrue(_is_unspecialized(vis["r"]), vis)
            self.assertTrue(_is_unspecialized(vis["y"]), vis)

        # Hidden intermediate r fed into Add + full ReduceSum to scalar y[].
        x = helper.make_tensor_value_info("x", T.FLOAT, [2, 3])
        axes_vi = helper.make_tensor_value_info("axes", T.INT64, [1])
        axes_init = numpy_helper.from_array(np.array([0], np.int64), "axes")
        g_hid = helper.make_graph(
            [
                helper.make_node("ReduceSum", ["x", "axes"], ["r"], keepdims=0),
                helper.make_node("Add", ["r", "r"], ["a"]),
                helper.make_node("ReduceSum", ["a"], ["y"], keepdims=0),
            ],
            "hid",
            [x, axes_vi],
            [helper.make_tensor_value_info("y", T.FLOAT, [])],
            initializer=[axes_init],
        )
        m_hid = helper.make_model(g_hid, opset_imports=[helper.make_opsetid("", 18)], ir_version=6)
        inf_hid = semantic._infer_shapes_with_collectives(m_hid, {"": 18}, strict_mode=True, data_prop=True)
        vis_hid = {v.name: _dims(v) for v in (*inf_hid.graph.value_info, *inf_hid.graph.output)}
        self.assertTrue(_is_unspecialized(vis_hid["r"]), vis_hid)
        self.assertTrue(_is_unspecialized(vis_hid["a"]), vis_hid)
        self.assertEqual(vis_hid["y"], [])

        # Symbolic input dimensions with overridable axes must not collapse to ['N'].
        m_sym = _reducesum_ov(ir_version=6, out_shape=[None], axes_in_input=True, sym=True)
        inf_sym = semantic._infer_shapes_with_collectives(m_sym, {"": 18}, strict_mode=True, data_prop=True)
        vis_sym = {v.name: _dims(v) for v in (*inf_sym.graph.value_info, *inf_sym.graph.output)}
        self.assertNotEqual(vis_sym["r"], ["N"])
        self.assertNotEqual(vis_sym["y"], ["N"])

        # Non-axes overridable defaults: Reshape, Slice, Expand, Pad.
        specs = [
            (
                "Reshape",
                [helper.make_tensor_value_info("x", T.FLOAT, [4]), helper.make_tensor_value_info("s", T.INT64, [2])],
                [numpy_helper.from_array(np.array([2, 2], np.int64), "s")],
                [helper.make_node("Reshape", ["x", "s"], ["r"])],
                [None, None],
                [2, 2],
            ),
            (
                "Slice",
                [
                    helper.make_tensor_value_info("x", T.FLOAT, [4]),
                    helper.make_tensor_value_info("st", T.INT64, [1]),
                    helper.make_tensor_value_info("en", T.INT64, [1]),
                ],
                [
                    numpy_helper.from_array(np.array([0], np.int64), "st"),
                    numpy_helper.from_array(np.array([2], np.int64), "en"),
                ],
                [helper.make_node("Slice", ["x", "st", "en"], ["r"])],
                [None],
                [2],
            ),
            (
                "Expand",
                [helper.make_tensor_value_info("x", T.FLOAT, [1, 1]), helper.make_tensor_value_info("s", T.INT64, [2])],
                [numpy_helper.from_array(np.array([2, 3], np.int64), "s")],
                [helper.make_node("Expand", ["x", "s"], ["r"])],
                [None, None],
                [2, 3],
            ),
            (
                "Pad",
                [helper.make_tensor_value_info("x", T.FLOAT, [2]), helper.make_tensor_value_info("pd", T.INT64, [2])],
                [numpy_helper.from_array(np.array([1, 1], np.int64), "pd")],
                [helper.make_node("Pad", ["x", "pd"], ["r"])],
                [None],
                [4],
            ),
        ]
        for kind, inps, inits, nodes, out_sh, forbidden in specs:
            nodes = [*nodes, helper.make_node("Identity", ["r"], ["y"])]
            g = helper.make_graph(nodes, kind, inps, [helper.make_tensor_value_info("y", T.FLOAT, out_sh)], initializer=inits)
            m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=6)
            onnx.checker.check_model(m, full_check=True)
            inf = semantic._infer_shapes_with_collectives(m, {"": 18}, strict_mode=True, data_prop=True)
            vis = {v.name: _dims(v) for v in (*inf.graph.value_info, *inf.graph.output)}
            self.assertNotEqual(vis["r"], forbidden, (kind, vis))
            self.assertNotEqual(vis["y"], forbidden, (kind, vis))
            self.assertEqual([i.name for i in inf.graph.initializer], [i.name for i in inits])

    def test_post_collective_and_mixed_constant_dataprop(self):
        # Post-collective re-inference must not propagate false static [3] from overridable axes.
        x = helper.make_tensor_value_info("x", T.FLOAT, [2, 3])
        x2 = helper.make_tensor_value_info("x2", T.FLOAT, [2, 3])
        axes_vi = helper.make_tensor_value_info("axes", T.INT64, [1])
        axes_init = numpy_helper.from_array(np.array([0], np.int64), "axes")
        g_ar = helper.make_graph(
            [
                helper.make_node("ReduceSum", ["x", "axes"], ["r"], keepdims=0),
                helper.make_node("ReduceSum", ["x2", "axes"], ["r2"], keepdims=0),
                helper.make_node("AllReduce", ["r", "r2"], ["c", "c2"], domain="org.opentsp", ranks=[0, 1]),
                helper.make_node("Add", ["c", "c2"], ["y"]),
            ],
            "ov_ar",
            [x, x2, axes_vi],
            [helper.make_tensor_value_info("y", T.FLOAT, [None])],
            initializer=[axes_init],
        )
        m_ar = helper.make_model(
            g_ar, opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("org.opentsp", 1)], ir_version=6
        )
        onnx.checker.check_model(m_ar, full_check=True)
        before = _digest(m_ar)
        inf_ar = semantic._infer_shapes_with_collectives(
            m_ar, {"": 18, "org.opentsp": 1}, strict_mode=True, data_prop=True
        )
        self.assertEqual(_digest(m_ar), before)
        vis_ar = {v.name: _dims(v) for v in (*inf_ar.graph.value_info, *inf_ar.graph.output)}
        for k in ("r", "r2", "y"):
            self.assertNotEqual(vis_ar[k], [3], vis_ar)
        self.assertNotIn("c", vis_ar)
        self.assertNotIn("c2", vis_ar)

        # Real Constant data_prop still specializes flat=[6] while overridable axes stays unknown.
        g_mix = helper.make_graph(
            [
                helper.make_node("Constant", [], ["cst"], value=numpy_helper.from_array(np.array([6], np.int64))),
                helper.make_node("ReduceSum", ["x", "axes"], ["r"], keepdims=0),
                helper.make_node("Reshape", ["x", "cst"], ["flat"]),
                helper.make_node("Identity", ["r"], ["y"]),
            ],
            "mix",
            [x, axes_vi],
            [
                helper.make_tensor_value_info("y", T.FLOAT, [None]),
                helper.make_tensor_value_info("flat", T.FLOAT, [None]),
            ],
            initializer=[axes_init],
        )
        m_mix = helper.make_model(g_mix, opset_imports=[helper.make_opsetid("", 18)], ir_version=6)
        inf_mix = semantic._infer_shapes_with_collectives(m_mix, {"": 18}, strict_mode=True, data_prop=True)
        vis_mix = {v.name: _dims(v) for v in (*inf_mix.graph.value_info, *inf_mix.graph.output)}
        self.assertTrue(_is_unspecialized(vis_mix["r"]), vis_mix)
        self.assertTrue(_is_unspecialized(vis_mix["y"]), vis_mix)
        self.assertEqual(vis_mix["flat"], [6], vis_mix)

        # External-data overridable initializer stays EXTERNAL and is restored verbatim.
        ext_init = T()
        ext_init.name = "axes"
        ext_init.data_type = T.INT64
        ext_init.dims.append(1)
        ext_init.data_location = T.EXTERNAL
        ext_kv = ext_init.external_data.add()
        ext_kv.key = "location"
        ext_kv.value = "axes.bin"
        g_ext = helper.make_graph(
            [helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0)],
            "ext_ov",
            [x, axes_vi],
            [helper.make_tensor_value_info("y", T.FLOAT, [None])],
            initializer=[ext_init],
        )
        m_ext = helper.make_model(g_ext, opset_imports=[helper.make_opsetid("", 18)], ir_version=6)
        inf_ext = semantic._infer_shapes_with_collectives(m_ext, {"": 18}, strict_mode=True, data_prop=True)
        self.assertEqual(len(inf_ext.graph.initializer), 1)
        self.assertEqual(inf_ext.graph.initializer[0].data_location, T.EXTERNAL)
        self.assertEqual(inf_ext.graph.initializer[0].external_data[0].value, "axes.bin")
        out_ext = _dims(inf_ext.graph.output[0])
        self.assertTrue(_is_unspecialized(out_ext), out_ext)

    def test_nested_subgraph_initializer_restore_and_public_boundaries(self):
        # Nested If subgraph overridable initializer is stripped during inference and restored.
        cond = helper.make_tensor_value_info("cond", T.BOOL, [])
        sub_x = helper.make_tensor_value_info("sx", T.FLOAT, [2, 3])
        sub_ax = helper.make_tensor_value_info("sax", T.INT64, [1])
        sub_init = numpy_helper.from_array(np.array([0], np.int64), "sax")
        tb = helper.make_graph(
            [helper.make_node("ReduceSum", ["sx", "sax"], ["ty"], keepdims=0)],
            "tb",
            [sub_x, sub_ax],
            [helper.make_tensor_value_info("ty", T.FLOAT, [None])],
            initializer=[sub_init],
        )
        helper.make_graph(
            [helper.make_node("ReduceSum", ["sx", "sax"], ["ey"], keepdims=0)],
            "eb",
            [sub_x, sub_ax],
            [helper.make_tensor_value_info("ey", T.FLOAT, [None])],
        )
        # Note: use direct non-capturing subgraphs to verify nested restore without mutating caller.
        # Keep valid onnx structure via empty-input branches capturing graph inputs.
        x = helper.make_tensor_value_info("x", T.FLOAT, [2, 3])
        ax_vi = helper.make_tensor_value_info("ax", T.INT64, [1])
        tb2 = helper.make_graph(
            [helper.make_node("ReduceSum", ["x", "ax"], ["ty"], keepdims=0)],
            "tb2",
            [],
            [helper.make_tensor_value_info("ty", T.FLOAT, [None])],
        )
        eb2 = helper.make_graph(
            [helper.make_node("ReduceSum", ["x", "ax"], ["ey"], keepdims=0)],
            "eb2",
            [],
            [helper.make_tensor_value_info("ey", T.FLOAT, [None])],
        )
        m_if = helper.make_model(
            helper.make_graph(
                [helper.make_node("If", ["cond"], ["y"], then_branch=tb2, else_branch=eb2)],
                "if_ov",
                [cond, x, ax_vi],
                [helper.make_tensor_value_info("y", T.FLOAT, [None])],
                initializer=[numpy_helper.from_array(np.array([0], np.int64), "ax")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        before_if = _digest(m_if)
        inf_if = semantic._infer_shapes_with_collectives(m_if, {"": 18}, strict_mode=True, data_prop=True)
        self.assertEqual(_digest(m_if), before_if)
        self.assertEqual([i.name for i in inf_if.graph.initializer], ["ax"])
        self.assertTrue(_is_unspecialized(_dims(inf_if.graph.output[0])))

        # Directly verify _strip_overridable_initializers + _restore_overridable_initializers on tb.
        saved = semantic._strip_overridable_initializers(tb)
        self.assertIsNotNone(saved)
        self.assertEqual(len(tb.initializer), 0)
        semantic._restore_overridable_initializers(tb, saved)
        self.assertEqual([i.name for i in tb.initializer], ["sax"])

        # import_program and _try_extract_static_program boundaries.
        m_dyn = _reducesum_ov(ir_version=6, out_shape=[None], axes_in_input=True, direct=True)
        with self.assertRaises(CompilationError):
            semantic.import_program(m_dyn)
        self.assertIsNone(pipeline._try_extract_static_program(m_dyn))

        # Declared [3] output is binding; axes stays a runtime input port in import_program.
        m_decl3 = _reducesum_ov(ir_version=6, out_shape=[3], axes_in_input=True, direct=True)
        prog_d3, _ = semantic.import_program(m_decl3)
        self.assertEqual([t.name for t in prog_d3.inputs], ["x", "axes"])
        self.assertEqual([t.shape for t in prog_d3.outputs], [(3,)])
        self.assertIsNone(pipeline._try_extract_static_program(m_decl3))

        # Ordinary non-overridable initializer still specializes cleanly in both routes.
        m_static = _reducesum_ov(ir_version=6, out_shape=[None], axes_in_input=False, direct=True)
        prog_st, _ = semantic.import_program(m_static)
        self.assertEqual([t.name for t in prog_st.inputs], ["x"])
        self.assertEqual([t.shape for t in prog_st.outputs], [(3,)])
        ext_st = pipeline._try_extract_static_program(m_static)
        self.assertIsNotNone(ext_st)
        self.assertEqual([t.shape for t in ext_st.outputs], [(3,)])

        # Symbolic input specialization: overridable stays unbound, non-overridable resolves to (3,).
        x_sym = helper.make_tensor_value_info("x", T.FLOAT, ["N", 3])
        ax_vi2 = helper.make_tensor_value_info("axes", T.INT64, [1])
        m_sym_ov = helper.make_model(
            helper.make_graph(
                [helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0)],
                "sym_ov",
                [x_sym, ax_vi2],
                [helper.make_tensor_value_info("y", T.FLOAT, [None])],
                initializer=[numpy_helper.from_array(np.array([0], np.int64), "axes")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        with self.assertRaises(CompilationError):
            semantic.import_program(m_sym_ov, input_shapes={"x": [2, 3]})
        self.assertIsNone(pipeline._try_extract_static_program(m_sym_ov, input_shapes={"x": [2, 3]}))

        # Non-overridable symbolic + legal 2-rank AllReduce still succeeds.
        x2 = helper.make_tensor_value_info("x2", T.FLOAT, [2, 3])
        m_ar_ok = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("ReduceSum", ["x", "axes"], ["r"], keepdims=0),
                    helper.make_node("ReduceSum", ["x2", "axes"], ["r2"], keepdims=0),
                    helper.make_node("AllReduce", ["r", "r2"], ["c", "c2"], domain="org.opentsp", ranks=[0, 1]),
                    helper.make_node("Add", ["c", "c2"], ["y"]),
                ],
                "ar_ok",
                [x_sym, x2],
                [helper.make_tensor_value_info("y", T.FLOAT, [None])],
                initializer=[numpy_helper.from_array(np.array([0], np.int64), "axes")],
            ),
            opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        prog_ar, _ = semantic.import_program(m_ar_ok, input_shapes={"x": [2, 3]})
        self.assertEqual([t.shape for t in prog_ar.outputs], [(3,)])


if __name__ == "__main__":
    unittest.main()
