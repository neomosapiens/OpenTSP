"""Portable CPU tests for linked-stage `tsp_part.mesh` admission in `TilePlan.annotate`."""

import unittest

from mlir import ir

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.native_pipeline import TilePlan

# Generated generic MLIR matching PartOps.td, Plan.cpp:494-517, ExtractStage.cpp, staged.py:514-524
# (not captured from a live native tspc-opt run).
_LINKED_WITH_MESH = """"builtin.module"() ({
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: 0>, sym_name = "m_tmpl"}> : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>):
    %0 = "stablehlo.add"(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.negate"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
"""

# Generated linked stage with private decomposition func + stablehlo.composite metadata.
_LINKED_WITH_COMPOSITE = """"builtin.module"() ({
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 2 : i64}], chips = array<i64: 0, 1>, sym_name = "m_tmpl"}> : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "decomp_0", sym_visibility = "private"}> ({
  ^bb0(%x: tensor<4xf32>):
    %r = "stablehlo.negate"(%x) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%r) : (tensor<4xf32>) -> ()
  }) : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    %0 = "stablehlo.composite"(%arg0) <{composite_attributes = {opentsp.tag = "x"}, decomposition = @decomp_0, name = "opentsp.custom", version = 1 : i32}> : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.add"(%0, %arg0) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
"""


class NativePipelineMeshTests(unittest.TestCase):
    def test_annotate_accepts_valid_linked_mesh_and_composite(self):
        cfg = DeploymentConfig(profile="mini", ranks=2, stages=2, policy="host-transfer")
        tp = TilePlan(cfg)
        out = tp.annotate(_LINKED_WITH_MESH)
        self.assertIn('"tsp_part.mesh"()', out)
        self.assertIn('sym_name = "m_tmpl"', out)
        self.assertEqual(
            [r["op"] for r in tp.plan["operations"]],
            ["stablehlo.add", "stablehlo.negate"],
        )
        self.assertEqual([r["parents"] for r in tp.plan["operations"]], [[-1, -1], [0]])
        self.assertEqual(tp.plan["returns"], [1])

        tp_comp = TilePlan(cfg)
        out_comp = tp_comp.annotate(_LINKED_WITH_COMPOSITE)
        self.assertIn('"stablehlo.composite"', out_comp)
        self.assertEqual(
            [r["op"] for r in tp_comp.plan["operations"]],
            ["stablehlo.composite", "stablehlo.add"],
        )

    def test_annotate_rejects_unregistered_ops_even_with_valid_mesh(self):
        cfg = DeploymentConfig(profile="mini", ranks=2, stages=2, policy="host-transfer")
        # Unknown op at module scope, inside @main, and inside private decomposition func.
        cases = [
            (
                "module_scope",
                """"builtin.module"() ({
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: 0>, sym_name = "m_tmpl"}> : () -> ()
  "foo.bar"() : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%a: tensor<4xf32>):
    %0 = "stablehlo.negate"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.negate"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
""",
            ),
            (
                "inside_main",
                """"builtin.module"() ({
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: 0>, sym_name = "m_tmpl"}> : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%a: tensor<4xf32>):
    %0 = "foo.bar"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "foo.baz"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
""",
            ),
            (
                "inside_private_decomp",
                """"builtin.module"() ({
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: 0>, sym_name = "m_tmpl"}> : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "d", sym_visibility = "private"}> ({
  ^bb0(%a: tensor<4xf32>):
    %0 = "foo.bar"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%0) : (tensor<4xf32>) -> ()
  }) : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%a: tensor<4xf32>):
    %0 = "stablehlo.negate"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.negate"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
""",
            ),
            (
                "nested_mesh_in_main",
                """"builtin.module"() ({
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: 0>, sym_name = "m_tmpl"}> : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%a: tensor<4xf32>):
    "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], sym_name = "inner"}> : () -> ()
    %0 = "stablehlo.negate"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.negate"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
""",
            ),
        ]
        for label, src in cases:
            with self.subTest(case=label):
                with self.assertRaises(CompilationError):
                    TilePlan(cfg).annotate(src)

        # Invalid mesh properties rejected against PartOps.td / MeshOp::verify().
        bad_meshes = [
            ("empty_axes", '<{axes = [], sym_name = "m"}>'),
            ("bad_axis_name", '<{axes = [{name = "zz", size = 1 : i64}], sym_name = "m"}>'),
            ("zero_axis_size", '<{axes = [{name = "tp", size = 0 : i64}], sym_name = "m"}>'),
            ("dup_axis", '<{axes = [{name = "tp", size = 1 : i64}, {name = "tp", size = 1 : i64}], sym_name = "m"}>'),
            ("chips_len_mismatch", '<{axes = [{name = "tp", size = 2 : i64}], chips = array<i64: 0>, sym_name = "m"}>'),
            ("dup_chip", '<{axes = [{name = "tp", size = 2 : i64}], chips = array<i64: 0, 0>, sym_name = "m"}>'),
            ("neg_chip", '<{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: -1>, sym_name = "m"}>'),
            ("extra_key", '<{axes = [{name = "tp", size = 1 : i64}], extra = 1 : i64, sym_name = "m"}>'),
            ("missing_sym_name", '<{axes = [{name = "tp", size = 1 : i64}]}>'),
        ]
        for label, props in bad_meshes:
            with self.subTest(bad_mesh=label):
                src = f""""builtin.module"() ({{
  "tsp_part.mesh"() {props} : () -> ()
  "func.func"() <{{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}}> ({{
  ^bb0(%a: tensor<4xf32>):
    %0 = "stablehlo.negate"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.negate"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }}) : () -> ()
}}) : () -> ()
"""
                with self.assertRaises(CompilationError):
                    TilePlan(cfg).annotate(src)

        # Invalid registered stablehlo op alongside valid mesh still fails verify().
        bad_reg = """"builtin.module"() ({
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: 0>, sym_name = "m_tmpl"}> : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>, tensor<8xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%a: tensor<4xf32>, %b: tensor<8xf32>):
    %0 = "stablehlo.add"(%a, %b) : (tensor<4xf32>, tensor<8xf32>) -> tensor<4xf32>
    %1 = "stablehlo.negate"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
"""
        with self.assertRaises(ir.MLIRError):
            TilePlan(cfg).annotate(bad_reg)

        # Pure unregistered foo.bar without a mesh still raises native MLIRError.
        no_mesh_unreg = """module {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "foo.bar"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "foo.baz"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
"""
        with self.assertRaises(ir.MLIRError):
            TilePlan(cfg).annotate(no_mesh_unreg)


if __name__ == "__main__":
    unittest.main()
