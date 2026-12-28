"""Offline CPU regression tests for ONNX import, shape specialization, and schema expansion."""
from pathlib import Path
import sys
import tempfile
import unittest

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx import reference

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc._onnx_functions import expand_schema_functions  # noqa: E402
from tspc._shapes import bind_dimensions  # noqa: E402
from tspc.semantic import TensorStore, import_program  # noqa: E402


class OnnxSemanticEdgeTests(unittest.TestCase):
    def test_expand_schema_functions_handles_default_and_ai_onnx_aliases(self):
        # Standard default domain expands Celu into primitive ops.
        m_std = h.make_model(
            h.make_graph(
                [h.make_node("Celu", ["x"], ["y"])],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [2, 4])],
                [h.make_tensor_value_info("y", T.FLOAT, [2, 4])],
            ),
            opset_imports=[h.make_opsetid("", 21)],
        )
        expanded, fns = expand_schema_functions(m_std, set())
        self.assertEqual(fns, [{"op_type": "Celu", "opset": 21}])
        self.assertGreater(len(expanded.graph.node), 1)

        # node.domain="" with opset_import="ai.onnx" no longer crashes with KeyError: ''.
        m_alias = h.make_model(
            h.make_graph(
                [h.make_node("Celu", ["x"], ["y"])],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [2, 4])],
                [h.make_tensor_value_info("y", T.FLOAT, [2, 4])],
            ),
            opset_imports=[h.make_opsetid("ai.onnx", 21)],
        )
        _, fns_alias = expand_schema_functions(m_alias, set())
        self.assertEqual(fns_alias, [{"op_type": "Celu", "opset": 21}])

        # node.domain="ai.onnx" with opset_import="" now reaches ONNX checker cleanly instead of KeyError: 'ai.onnx'.
        m_bad_node = h.make_model(
            h.make_graph(
                [h.make_node("Celu", ["x"], ["y"], domain="ai.onnx")],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [2, 4])],
                [h.make_tensor_value_info("y", T.FLOAT, [2, 4])],
            ),
            opset_imports=[h.make_opsetid("", 21)],
        )
        with self.assertRaises(onnx.checker.ValidationError):
            expand_schema_functions(m_bad_node, set())

        m_custom = h.make_model(
            h.make_graph(
                [
                    h.make_node("LayerNormalization", ["x", "s", "b"], ["t"], axis=-1),
                    h.make_node("AllReduce", ["t"], ["y"], domain="org.opentsp"),
                ],
                "g",
                [
                    h.make_tensor_value_info("x", T.FLOAT, [2, 4]),
                    h.make_tensor_value_info("s", T.FLOAT, [4]),
                    h.make_tensor_value_info("b", T.FLOAT, [4]),
                ],
                [h.make_tensor_value_info("y", T.FLOAT, [2, 4])],
            ),
            opset_imports=[h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)],
        )
        _, fns = expand_schema_functions(m_custom, set())
        self.assertEqual(fns, [{"op_type": "LayerNormalization", "opset": 21}])

    def test_bind_dimensions_recurses_into_nested_subgraphs(self):
        inner_then = h.make_graph(
            [h.make_node("Add", ["x", "x"], ["yt"])],
            "then_g",
            [],
            [h.make_tensor_value_info("yt", T.FLOAT, ["N"])],
        )
        inner_else = h.make_graph(
            [h.make_node("Mul", ["x", "x"], ["ye"])],
            "else_g",
            [],
            [h.make_tensor_value_info("ye", T.FLOAT, ["N"])],
        )
        loop_body = h.make_graph(
            [
                h.make_node("If", ["cond"], ["acc_out"], then_branch=inner_then, else_branch=inner_else),
                h.make_node("Identity", ["cond"], ["cond_out"]),
            ],
            "loop_body",
            [
                h.make_tensor_value_info("i", T.INT64, []),
                h.make_tensor_value_info("cond", T.BOOL, []),
                h.make_tensor_value_info("acc", T.FLOAT, ["N"]),
            ],
            [
                h.make_tensor_value_info("cond_out", T.BOOL, []),
                h.make_tensor_value_info("acc_out", T.FLOAT, ["N"]),
            ],
        )
        m = h.make_model(
            h.make_graph(
                [h.make_node("Loop", ["trip", "c", "x"], ["y"], body=loop_body)],
                "g",
                [
                    h.make_tensor_value_info("trip", T.INT64, []),
                    h.make_tensor_value_info("c", T.BOOL, []),
                    h.make_tensor_value_info("x", T.FLOAT, ["N"]),
                ],
                [h.make_tensor_value_info("y", T.FLOAT, ["N"])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        bind_dimensions(m, {"x": [4]})
        self.assertEqual(m.graph.output[0].type.tensor_type.shape.dim[0].dim_value, 4)
        body = m.graph.node[0].attribute[0].g
        self.assertEqual(body.input[2].type.tensor_type.shape.dim[0].dim_value, 4)
        self.assertEqual(body.output[1].type.tensor_type.shape.dim[0].dim_value, 4)
        if_node = body.node[0]
        for attr in if_node.attribute:
            self.assertEqual(attr.g.output[0].type.tensor_type.shape.dim[0].dim_value, 4)

    def test_opset_aliases_and_duplicate_opset_rejection(self):
        m_alias = h.make_model(
            h.make_graph(
                [h.make_node("Add", ["x", "x"], ["y"])],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [2])],
                [h.make_tensor_value_info("y", T.FLOAT, [2])],
            ),
            opset_imports=[h.make_opsetid("ai.onnx", 18)],
        )
        prog, _ = import_program(m_alias)
        self.assertEqual(prog.opset, 18)

        for d1, d2 in (("", ""), ("", "ai.onnx")):
            with self.subTest(d1=d1, d2=d2):
                m_dup = h.make_model(
                    h.make_graph(
                        [h.make_node("Add", ["x", "x"], ["y"])],
                        "g",
                        [h.make_tensor_value_info("x", T.FLOAT, [2])],
                        [h.make_tensor_value_info("y", T.FLOAT, [2])],
                    ),
                    opset_imports=[h.make_opsetid(d1, 17), h.make_opsetid(d2, 21)],
                )
                with self.assertRaises(ValueError):
                    import_program(m_dup)

    def test_int4_external_vs_embedded_and_zero_shape(self):
        vals = np.array([-8, -1, 0, 7, 3, -4, 1], dtype=ml_dtypes.int4)
        emb = nh.from_array(vals, "w")
        st_emb = TensorStore(None)
        st_emb.add(emb)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "w4.bin"
            p.write_bytes(emb.raw_data)
            ext = onnx.TensorProto()
            ext.CopyFrom(emb)
            ext.ClearField("raw_data")
            ext.data_location = T.EXTERNAL
            ext.external_data.append(onnx.StringStringEntryProto(key="location", value="w4.bin"))
            st_ext = TensorStore(Path(td))
            st_ext.add(ext)
            np.testing.assert_array_equal(np.asarray(st_emb["w"], dtype=np.int8), np.asarray(st_ext["w"], dtype=np.int8))

            (Path(td) / "empty.bin").write_bytes(b"")
            z = h.make_tensor("wz", T.INT4, [0], b"", raw=True)
            z.data_location = T.EXTERNAL
            z.external_data.append(onnx.StringStringEntryProto(key="location", value="empty.bin"))
            st_ext.add(z)
            self.assertEqual(st_ext["wz"].shape, (0,))

    def test_composition_edge_cases_match_checker_and_reference(self):
        # Local function with external initializer on disk.
        fn_proto = h.make_function(
            "local.fn", "AddScale", ["a", "b"], ["out"],
            [h.make_node("Add", ["a", "b"], ["out"])],
            opset_imports=[h.make_opsetid("", 18)],
        )
        w = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.onnx"
            m_fn = h.make_model(
                h.make_graph(
                    [h.make_node("AddScale", ["x", "w"], ["y"], domain="local.fn")], "g",
                    [h.make_tensor_value_info("x", T.FLOAT, [4])],
                    [h.make_tensor_value_info("y", T.FLOAT, [4])],
                    [nh.from_array(w, "w")],
                ),
                opset_imports=[h.make_opsetid("", 18), h.make_opsetid("local.fn", 1)],
                functions=[fn_proto],
            )
            onnx.save_model(m_fn, str(p), save_as_external_data=True, all_tensors_to_one_file=True,
                            location="weights.bin", size_threshold=0)
            prog, st = import_program(p)
            self.assertTrue(st.external)
            self.assertEqual(len(prog.nodes), 1)
            self.assertEqual(prog.nodes[0].kind, "Add")

        # Returned initializer directly, returned input directly, scalar + known-zero, anonymous dim, aliases.
        m_init = h.make_model(
            h.make_graph([], "g", [h.make_tensor_value_info("x", T.FLOAT, [2])],
                         [h.make_tensor_value_info("w", T.FLOAT, [2])],
                         [nh.from_array(np.array([1.0, 2.0], np.float32), "w")]),
            opset_imports=[h.make_opsetid("", 21)],
        )
        prog_init, _ = import_program(m_init)
        self.assertEqual((len(prog_init.nodes), [o.name for o in prog_init.outputs]), (0, ["w"]))

        m_in = h.make_model(
            h.make_graph([], "g", [h.make_tensor_value_info("x", T.FLOAT, [2])],
                         [h.make_tensor_value_info("x", T.FLOAT, [2])]),
            opset_imports=[h.make_opsetid("", 21)],
        )
        prog_in, _ = import_program(m_in)
        self.assertEqual((len(prog_in.nodes), [o.name for o in prog_in.outputs]), (0, ["x"]))

        m_sz = h.make_model(
            h.make_graph(
                [h.make_node("Add", ["s", "s"], ["y"]), h.make_node("Add", ["z", "z"], ["zy"])], "g",
                [h.make_tensor_value_info("s", T.FLOAT, []), h.make_tensor_value_info("z", T.FLOAT, [0, 3])],
                [h.make_tensor_value_info("y", T.FLOAT, []), h.make_tensor_value_info("zy", T.FLOAT, [0, 3])],
            ),
            opset_imports=[h.make_opsetid("", 21)],
        )
        onnx.checker.check_model(m_sz)
        prog_sz, _ = import_program(m_sz)
        self.assertEqual([(o.name, o.shape) for o in prog_sz.outputs], [("y", ()), ("zy", (0, 3))])
        ref_out = reference.ReferenceEvaluator(m_sz).run(None, {"s": np.float32(3.0), "z": np.zeros((0, 3), np.float32)})
        self.assertEqual(ref_out[0].item(), 6.0)
        self.assertEqual(ref_out[1].shape, (0, 3))

        # Constant(value_int) accepted; Constant empty output name rejected.
        m_c = h.make_model(
            h.make_graph(
                [h.make_node("Constant", [], ["c1"], value_int=5), h.make_node("Add", ["x", "c1"], ["y"])], "g",
                [h.make_tensor_value_info("x", T.INT64, [2])],
                [h.make_tensor_value_info("y", T.INT64, [2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        prog_c, st_c = import_program(m_c)
        self.assertEqual(int(st_c["c1"]), 5)
        self.assertEqual(len(prog_c.nodes), 1)

        m_bad_c = h.make_model(
            h.make_graph([h.make_node("Constant", [], [""], value_int=5)], "g",
                         [h.make_tensor_value_info("x", T.INT64, [2])],
                         [h.make_tensor_value_info("x", T.INT64, [2])]),
            opset_imports=[h.make_opsetid("", 18)],
        )
        with self.assertRaises(onnx.checker.ValidationError):
            import_program(m_bad_c)


if __name__ == "__main__":
    unittest.main()
