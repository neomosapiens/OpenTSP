"""Offline CPU regression tests for ONNX dynamic shape admission and composite symbol binding."""
from pathlib import Path
import sys
import unittest

from onnx import TensorProto as T
from onnx import helper as h

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc._shapes import bind_dimensions  # noqa: E402
from tspc.contracts import CompilationError, DeploymentConfig  # noqa: E402
from tspc.pipeline import _onnx_bind_spec, _split_input_shapes, _state_options  # noqa: E402


class DynamicShapeAdmissionTests(unittest.TestCase):
    def test_bind_dimensions_propagates_through_sequence_optional_and_nested_subgraphs(self):
        seq_tp = h.make_sequence_type_proto(h.make_tensor_type_proto(T.FLOAT, ["M", "N"]))
        opt_tp = h.make_optional_type_proto(h.make_tensor_type_proto(T.FLOAT, ["N"]))
        nested_tp = h.make_sequence_type_proto(h.make_optional_type_proto(h.make_tensor_type_proto(T.FLOAT, ["N"])))
        then_g = h.make_graph(
            [h.make_node("Identity", ["seq_x"], ["seq_t"])],
            "then_g",
            [],
            [h.make_value_info("seq_t", seq_tp)],
        )
        else_g = h.make_graph(
            [h.make_node("Identity", ["seq_x"], ["seq_e"])],
            "else_g",
            [],
            [h.make_value_info("seq_e", seq_tp)],
        )
        m = h.make_model(
            h.make_graph(
                [h.make_node("If", ["c"], ["seq_y"], then_branch=then_g, else_branch=else_g)],
                "g",
                [
                    h.make_tensor_value_info("c", T.BOOL, []),
                    h.make_tensor_value_info("x", T.FLOAT, ["M", "N"]),
                    h.make_value_info("seq_x", seq_tp),
                    h.make_value_info("opt_x", opt_tp),
                    h.make_value_info("nested_x", nested_tp),
                ],
                [
                    h.make_value_info("seq_y", seq_tp),
                    h.make_tensor_value_info("x", T.FLOAT, ["M", "N"]),
                ],
            ),
            opset_imports=[h.make_opsetid("", 21)],
        )
        bind_dimensions(m, {"x": [2, 5]})

        seq_in_dims = [d.dim_value for d in m.graph.input[2].type.sequence_type.elem_type.tensor_type.shape.dim]
        opt_in_dims = [d.dim_value for d in m.graph.input[3].type.optional_type.elem_type.tensor_type.shape.dim]
        nested_in_dims = [
            d.dim_value
            for d in m.graph.input[4].type.sequence_type.elem_type.optional_type.elem_type.tensor_type.shape.dim
        ]
        seq_out_dims = [d.dim_value for d in m.graph.output[0].type.sequence_type.elem_type.tensor_type.shape.dim]
        self.assertEqual(seq_in_dims, [2, 5])
        self.assertEqual(opt_in_dims, [5])
        self.assertEqual(nested_in_dims, [5])
        self.assertEqual(seq_out_dims, [2, 5])
        for attr in m.graph.node[0].attribute:
            sub_dims = [d.dim_value for d in attr.g.output[0].type.sequence_type.elem_type.tensor_type.shape.dim]
            self.assertEqual(sub_dims, [2, 5])

    def test_onnx_bind_spec_rejects_rank_fixed_symbol_bool_and_str_conflicts(self):
        g_rank = h.make_graph([], "g", [h.make_tensor_value_info("x", T.FLOAT, ["N"])], [])
        for bad_shapes in (
            {"x": [2, 3]},
            {"x": [True]},
            {"x": "12"},
            {"unknown": [2]},
        ):
            with self.subTest(bad_shapes=bad_shapes):
                with self.assertRaises(CompilationError) as caught:
                    _onnx_bind_spec(g_rank, bad_shapes)
                self.assertEqual(caught.exception.verdict, "ConflictingConstraints")

        g_fixed = h.make_graph([], "g", [h.make_tensor_value_info("x", T.FLOAT, [4])], [])
        with self.assertRaises(CompilationError):
            _onnx_bind_spec(g_fixed, {"x": [5]})

        g_sym = h.make_graph(
            [], "g",
            [h.make_tensor_value_info("x", T.FLOAT, ["N"]), h.make_tensor_value_info("y", T.FLOAT, ["N"])],
            [],
        )
        with self.assertRaises(CompilationError):
            _onnx_bind_spec(g_sym, {"x": [2], "y": [3]})
        self.assertEqual(_onnx_bind_spec(g_sym, {"x": [4], "y": [4]}), "0:4;1:4")
        self.assertEqual(_onnx_bind_spec(g_sym, {"x": [4]}), "0:4")

        g_sz = h.make_graph(
            [], "g",
            [h.make_tensor_value_info("s", T.FLOAT, []), h.make_tensor_value_info("z", T.FLOAT, [0, "N"])],
            [],
        )
        self.assertEqual(_onnx_bind_spec(g_sz, {"s": [], "z": [0, 3]}), "0:;1:0x3")

    def test_split_input_shapes_and_state_options_edge_cases(self):
        # 3-hop reverse-order symbolic conflict rejected.
        g_3hop = h.make_graph(
            [], "g",
            [
                h.make_tensor_value_info("a", T.FLOAT, ["M", "N"]),
                h.make_tensor_value_info("b", T.FLOAT, ["N", "K"]),
                h.make_tensor_value_info("c", T.FLOAT, ["K"]),
            ],
            [],
        )
        with self.assertRaises(CompilationError):
            _split_input_shapes(g_3hop, {"a": [2, 3], "b": [3, 4], "c": [(4, 5)]})

        # Anonymous label collision disambiguated against declared symbol name.
        g_anon = h.make_graph(
            [], "g",
            [
                h.make_tensor_value_info("x", T.FLOAT, [None]),
                h.make_tensor_value_info("y", T.FLOAT, ["input 0 axis 0"]),
            ],
            [],
        )
        fixed, opts = _split_input_shapes(g_anon, {"x": [(1, 2)], "y": [(3, 4)]})
        self.assertEqual(fixed, {})
        self.assertEqual(opts, ["--extent=1:2:0.0:input 0 axis 0 #1", "--extent=3:4:1.0:input 0 axis 0"])

        # Partial bounded binding propagates symbol to unnamed sibling; degenerate pair matches fixed.
        g_sym = h.make_graph(
            [], "g",
            [h.make_tensor_value_info("x", T.FLOAT, ["N"]), h.make_tensor_value_info("y", T.FLOAT, ["N"])],
            [],
        )
        self.assertEqual(_split_input_shapes(g_sym, {"x": [(2, 3)]}), ({}, ["--extent=2:3:0.0,1.0:N"]))
        self.assertEqual(_split_input_shapes(g_sym, {"y": [(2, 2)], "x": [2]}), ({}, ["--extent=2:2:1.0,0.0:N"]))

        # Scalar and zero-extent with bounded symbolic axis.
        g_sz = h.make_graph(
            [], "g",
            [h.make_tensor_value_info("s", T.FLOAT, []), h.make_tensor_value_info("z", T.FLOAT, [0, "N"])],
            [],
        )
        self.assertEqual(_split_input_shapes(g_sz, {"s": [], "z": [0, (0, 3)]}), ({"s": []}, ["--extent=0:3:1.1:N"]))

        # _state_options rejects duplicate source/destination checkpoint ports and missing ports.
        with self.assertRaises(ValueError):
            DeploymentConfig(state=(("s0", "n0"), ("s0", "n1")))
        with self.assertRaises(CompilationError):
            _state_options(DeploymentConfig(state=(("s0", "missing"),)), ["s0"], ["n0"])


if __name__ == "__main__":
    unittest.main()
