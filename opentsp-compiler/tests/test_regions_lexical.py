"""Offline CPU regression tests for `tspc.regions` lexical regions, captures, and control flow."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx import reference

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import regions  # noqa: E402
from tspc._shapes import bind_dimensions  # noqa: E402
from tspc.contracts import CompilationError  # noqa: E402
from tspc.semantic import import_program  # noqa: E402


class RegionsLexicalTests(unittest.TestCase):
    def test_if_symbolic_dim_and_ai_onnx_opset_handling(self):
        then_g = h.make_graph(
            [h.make_node("Add", ["x", "x"], ["t"])], "t", [], [h.make_tensor_value_info("t", T.FLOAT, ["N"])]
        )
        else_g = h.make_graph(
            [h.make_node("Mul", ["x", "x"], ["t"])], "e", [], [h.make_tensor_value_info("t", T.FLOAT, ["N"])]
        )
        m = h.make_model(
            h.make_graph(
                [h.make_node("If", ["c"], ["y"], then_branch=then_g, else_branch=else_g)],
                "g",
                [h.make_tensor_value_info("c", T.BOOL, []), h.make_tensor_value_info("x", T.FLOAT, ["N"])],
                [h.make_tensor_value_info("y", T.FLOAT, ["N"])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        x = np.array([2.0, 3.0], np.float32)
        for flag in (True, False):
            feeds = {"c": np.bool_(flag), "x": x}
            ref_orig = reference.ReferenceEvaluator(m).run(None, feeds)[0]
            prog, _ = import_program(m, input_shapes={"x": [2]})
            self.assertEqual(len(prog.nodes), 3)
            m2 = copy.deepcopy(m)
            bind_dimensions(m2, {"x": [2]})
            regions.expand(m2)
            onnx.checker.check_model(m2, full_check=True)
            ref_exp = reference.ReferenceEvaluator(m2).run(None, feeds)[0]
            np.testing.assert_array_equal(ref_orig, ref_exp)

        # ai.onnx-only opset_import no longer crashes with StopIteration inside regions.expand.
        m_ai = copy.deepcopy(m)
        del m_ai.opset_import[:]
        m_ai.opset_import.append(h.make_opsetid("ai.onnx", 18))
        bind_dimensions(m_ai, {"x": [2]})
        regions.expand(m_ai)
        self.assertEqual(len(m_ai.graph.node), 3)

        # Missing opset_import raises clean CompilationError instead of StopIteration.
        m_none = copy.deepcopy(m)
        del m_none.opset_import[:]
        with self.assertRaises(CompilationError):
            regions.expand(m_none)

    def test_fresh_name_avoids_value_info_collision(self):
        then_g = h.make_graph(
            [h.make_node("Add", ["x", "x"], ["t"])], "t", [], [h.make_tensor_value_info("t", T.FLOAT, [2])]
        )
        else_g = h.make_graph(
            [h.make_node("Identity", ["x"], ["e"])], "e", [], [h.make_tensor_value_info("e", T.FLOAT, [2])]
        )
        m = h.make_model(
            h.make_graph(
                [h.make_node("If", ["c"], ["y"], then_branch=then_g, else_branch=else_g)],
                "g",
                [h.make_tensor_value_info("c", T.BOOL, []), h.make_tensor_value_info("x", T.FLOAT, [2])],
                [h.make_tensor_value_info("y", T.FLOAT, [2])],
                value_info=[h.make_tensor_value_info("@region/0", T.FLOAT, [2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        regions.expand(m)
        self.assertFalse(any("@region/0" in n.output for n in m.graph.node))
        onnx.checker.check_model(m, full_check=True)

    def test_loop_value_int_zero_trip_early_stop_and_empty_cond_hole(self):
        loop_body = h.make_graph(
            [h.make_node("Add", ["acc", "x"], ["acc_out"]), h.make_node("Identity", ["cond"], ["cond_out"])],
            "body",
            [
                h.make_tensor_value_info("i", T.INT64, []),
                h.make_tensor_value_info("cond", T.BOOL, []),
                h.make_tensor_value_info("acc", T.FLOAT, [2]),
            ],
            [
                h.make_tensor_value_info("cond_out", T.BOOL, []),
                h.make_tensor_value_info("acc_out", T.FLOAT, [2]),
            ],
        )
        init = np.array([1.0, 2.0], np.float32)
        x = np.array([3.0, 4.0], np.float32)

        # Constant(value_int=2) trip bound with empty cond_in (""): independent ONNX spec oracle is init + 2*x = [7, 10].
        # (Note: upstream onnx.reference 1.23.2 mis-handles omitted cond_in="" by treating it as False.)
        m_vi = h.make_model(
            h.make_graph(
                [
                    h.make_node("Constant", [], ["trip"], value_int=2),
                    h.make_node("Loop", ["trip", "", "init"], ["y"], body=loop_body),
                ],
                "g",
                [h.make_tensor_value_info("init", T.FLOAT, [2]), h.make_tensor_value_info("x", T.FLOAT, [2])],
                [h.make_tensor_value_info("y", T.FLOAT, [2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        prog_vi, _ = import_program(m_vi)
        self.assertGreater(len(prog_vi.nodes), 1)
        m_vi2 = copy.deepcopy(m_vi)
        regions.expand(m_vi2)
        onnx.checker.check_model(m_vi2, full_check=True)
        got_vi = reference.ReferenceEvaluator(m_vi2).run(None, {"init": init, "x": x})[0]
        np.testing.assert_array_equal(got_vi, np.array([7.0, 10.0], np.float32))

        # Zero-trip Loop returns init unchanged.
        m_zero = h.make_model(
            h.make_graph(
                [
                    h.make_node("Constant", [], ["trip"], value=nh.from_array(np.array(0, np.int64))),
                    h.make_node("Loop", ["trip", "c", "init"], ["y"], body=loop_body),
                ],
                "g",
                [
                    h.make_tensor_value_info("c", T.BOOL, []),
                    h.make_tensor_value_info("init", T.FLOAT, [2]),
                    h.make_tensor_value_info("x", T.FLOAT, [2]),
                ],
                [h.make_tensor_value_info("y", T.FLOAT, [2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        m_zero2 = copy.deepcopy(m_zero)
        regions.expand(m_zero2)
        feeds_z = {"c": np.bool_(True), "init": init, "x": x}
        np.testing.assert_array_equal(
            reference.ReferenceEvaluator(m_zero).run(None, feeds_z)[0],
            reference.ReferenceEvaluator(m_zero2).run(None, feeds_z)[0],
        )

        # Early-stopping Loop (stops after iter 1 -> 2 additions).
        stop_body = h.make_graph(
            [
                h.make_node("Add", ["acc", "x"], ["acc_out"]),
                h.make_node("Constant", [], ["one"], value=nh.from_array(np.array(1, np.int64))),
                h.make_node("Less", ["i", "one"], ["cond_out"]),
            ],
            "body_stop",
            [
                h.make_tensor_value_info("i", T.INT64, []),
                h.make_tensor_value_info("cond", T.BOOL, []),
                h.make_tensor_value_info("acc", T.FLOAT, [2]),
            ],
            [
                h.make_tensor_value_info("cond_out", T.BOOL, []),
                h.make_tensor_value_info("acc_out", T.FLOAT, [2]),
            ],
        )
        m_stop = h.make_model(
            h.make_graph(
                [
                    h.make_node("Constant", [], ["trip"], value=nh.from_array(np.array(4, np.int64))),
                    h.make_node("Loop", ["trip", "c", "init"], ["y"], body=stop_body),
                ],
                "g",
                [
                    h.make_tensor_value_info("c", T.BOOL, []),
                    h.make_tensor_value_info("init", T.FLOAT, [2]),
                    h.make_tensor_value_info("x", T.FLOAT, [2]),
                ],
                [h.make_tensor_value_info("y", T.FLOAT, [2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        m_stop2 = copy.deepcopy(m_stop)
        regions.expand(m_stop2)
        np.testing.assert_array_equal(
            reference.ReferenceEvaluator(m_stop).run(None, feeds_z)[0],
            reference.ReferenceEvaluator(m_stop2).run(None, feeds_z)[0],
        )

    def test_scan_with_and_without_carry_and_non_speculative_refusals(self):
        # Scan with carry.
        scan_body = h.make_graph(
            [h.make_node("Add", ["s", "x"], ["s_out"]), h.make_node("Identity", ["s_out"], ["y_out"])],
            "scan_body",
            [h.make_tensor_value_info("s", T.FLOAT, [2]), h.make_tensor_value_info("x", T.FLOAT, [2])],
            [h.make_tensor_value_info("s_out", T.FLOAT, [2]), h.make_tensor_value_info("y_out", T.FLOAT, [2])],
        )
        m_scan = h.make_model(
            h.make_graph(
                [h.make_node("Scan", ["s0", "seq"], ["s_final", "ys"], num_scan_inputs=1, body=scan_body)],
                "g",
                [h.make_tensor_value_info("s0", T.FLOAT, [2]), h.make_tensor_value_info("seq", T.FLOAT, [3, 2])],
                [h.make_tensor_value_info("s_final", T.FLOAT, [2]), h.make_tensor_value_info("ys", T.FLOAT, [3, 2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        seq = np.arange(6, dtype=np.float32).reshape(3, 2)
        feeds = {"s0": np.array([0.0, 1.0], np.float32), "seq": seq}
        m_scan2 = copy.deepcopy(m_scan)
        regions.expand(m_scan2)
        for a, b in zip(
            reference.ReferenceEvaluator(m_scan).run(None, feeds),
            reference.ReferenceEvaluator(m_scan2).run(None, feeds),
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)

        # Scan without carry.
        scan_noc = h.make_graph(
            [h.make_node("Add", ["x", "x"], ["y_out"])],
            "scan_noc",
            [h.make_tensor_value_info("x", T.FLOAT, [2])],
            [h.make_tensor_value_info("y_out", T.FLOAT, [2])],
        )
        m_sn = h.make_model(
            h.make_graph(
                [h.make_node("Scan", ["seq"], ["ys"], num_scan_inputs=1, body=scan_noc)],
                "g",
                [h.make_tensor_value_info("seq", T.FLOAT, [3, 2])],
                [h.make_tensor_value_info("ys", T.FLOAT, [3, 2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        m_sn2 = copy.deepcopy(m_sn)
        regions.expand(m_sn2)
        np.testing.assert_array_equal(
            reference.ReferenceEvaluator(m_sn).run(None, {"seq": seq})[0],
            reference.ReferenceEvaluator(m_sn2).run(None, {"seq": seq})[0],
        )

        # Non-total op (Div) inside If must be refused (no speculation of traps).
        then_div = h.make_graph(
            [h.make_node("Div", ["x", "x"], ["t"])], "t", [], [h.make_tensor_value_info("t", T.FLOAT, [2])]
        )
        else_id = h.make_graph(
            [h.make_node("Identity", ["x"], ["t"])], "e", [], [h.make_tensor_value_info("t", T.FLOAT, [2])]
        )
        m_div = h.make_model(
            h.make_graph(
                [h.make_node("If", ["c"], ["y"], then_branch=then_div, else_branch=else_id)],
                "g",
                [h.make_tensor_value_info("c", T.BOOL, []), h.make_tensor_value_info("x", T.FLOAT, [2])],
                [h.make_tensor_value_info("y", T.FLOAT, [2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        with self.assertRaises(CompilationError):
            regions.expand(m_div)

        # Non-tensor (Optional) output signature cleanly rejected as unproven region extent.
        opt_tp = h.make_optional_type_proto(h.make_tensor_type_proto(T.FLOAT, [2]))
        then_opt = h.make_graph(
            [h.make_node("Optional", ["x"], ["t"])], "t", [], [h.make_value_info("t", opt_tp)]
        )
        else_opt = h.make_graph(
            [h.make_node("Optional", ["x"], ["t"])], "e", [], [h.make_value_info("t", opt_tp)]
        )
        m_opt = h.make_model(
            h.make_graph(
                [h.make_node("If", ["c"], ["y"], then_branch=then_opt, else_branch=else_opt)],
                "g",
                [h.make_tensor_value_info("c", T.BOOL, []), h.make_tensor_value_info("x", T.FLOAT, [2])],
                [h.make_value_info("y", opt_tp)],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        with self.assertRaises(CompilationError):
            regions.expand(m_opt)


if __name__ == "__main__":
    unittest.main()
