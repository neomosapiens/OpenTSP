"""Portable CPU tests for TilePlan.annotate and TilePlan.bind on strict MLIR."""

import unittest

from mlir import ir
from mlir.dialects import stablehlo

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.native_pipeline import TilePlan

_SRC_CHAIN = """module {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
    %c = stablehlo.constant dense<2.0> : tensor<4xf32>
    %0 = stablehlo.add %a, %b : tensor<4xf32>
    %1 = stablehlo.multiply %0, %c : tensor<4xf32>
    %2 = stablehlo.reshape %1 : (tensor<4xf32>) -> tensor<4xf32>
    %3 = stablehlo.subtract %2, %a : tensor<4xf32>
    return %a, %3, %3, %c : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
  }
}
"""


def _strict_verify(text):
    with ir.Context() as ctx, ir.Location.unknown():
        stablehlo.register_dialect(ctx)
        ctx.allow_unregistered_dialects = False
        module = ir.Module.parse(text)
        module.operation.verify()


class NativePipelineTilePlanTests(unittest.TestCase):
    def test_annotate_rejects_unregistered_and_invalid_frontend_ir(self):
        cfg = DeploymentConfig(profile="mini", ranks=2, stages=2, policy="host-transfer")

        # Pure unregistered dialect op must be rejected on frontend annotate().
        src_unreg = """module {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "foo.bar"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "foo.baz"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
"""
        with self.assertRaises(ir.MLIRError):
            TilePlan(cfg).annotate(src_unreg)

        # Misspelled op inside registered stablehlo dialect is rejected.
        src_misspelled = """module {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.not_a_real_op"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    %1 = stablehlo.negate %0 : tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
"""
        with self.assertRaises(ir.MLIRError):
            TilePlan(cfg).annotate(src_misspelled)

        # Invalid stablehlo shape mismatch is rejected.
        src_bad_shape = """module {
  func.func @main(%a: tensor<4xf32>, %b: tensor<8xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.add"(%a, %b) : (tensor<4xf32>, tensor<8xf32>) -> tensor<4xf32>
    %1 = stablehlo.negate %0 : tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
"""
        with self.assertRaises(ir.MLIRError):
            TilePlan(cfg).annotate(src_bad_shape)

        # Explicit tsp_part.chip pin still raises ConflictingConstraints under strict parsing.
        src_pin = """module {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.negate %a {tsp_part.chip = 0 : i64} : tensor<4xf32>
    %1 = stablehlo.negate %0 : tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
"""
        with self.assertRaises(CompilationError):
            TilePlan(cfg).annotate(src_pin)

    def test_annotate_and_bind_profiles_ranks_merges_constants_and_aliases(self):
        # annotate across mini/ref and ranks 1..4 produces strictly valid IR and exact DAG/aliases.
        for profile in ("mini", "ref"):
            for ranks in (1, 2, 3, 4):
                with self.subTest(profile=profile, ranks=ranks):
                    cfg = DeploymentConfig(
                        profile=profile, ranks=ranks, stages=ranks, policy="host-transfer"
                    )
                    tp = TilePlan(cfg)
                    annotated = tp.annotate(_SRC_CHAIN)
                    _strict_verify(annotated)
                    self.assertEqual(
                        [r["parents"] for r in tp.plan["operations"]],
                        [[], [-1, -1], [1, 0], [2], [3, -1]],
                    )
                    self.assertEqual(tp.plan["returns"], [-1, 4, 4, 0])

        # Duplicate annotate and fewer ops than stages remain refused.
        cfg2 = DeploymentConfig(profile="mini", ranks=2, stages=2, policy="host-transfer")
        tp_dup = TilePlan(cfg2)
        tp_dup.annotate(_SRC_CHAIN)
        with self.assertRaises(CompilationError):
            tp_dup.annotate(_SRC_CHAIN)

        src_one = """module {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.negate %a : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""
        with self.assertRaises(CompilationError):
            TilePlan(cfg2).annotate(src_one)

        # bind() merges two ops onto stage 1, drops erased view (stage 3), excludes constant (stage 0).
        tp2 = TilePlan(cfg2)
        tp2.annotate(_SRC_CHAIN)
        tile_merged = """"builtin.module"() ({
  "func.func"() <{function_type = (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>, sym_name = "tile"}> ({
  ^bb0(%a: tensor<4xf32>, %b: tensor<4xf32>):
    %c = "stablehlo.constant"() <{value = dense<2.0> : tensor<4xf32>}> {tsp_part.stage = 0 : i64} : () -> tensor<4xf32>
    %0 = "stablehlo.add"(%a, %b) {tsp_part.stage = 1 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.multiply"(%0, %c) {tsp_part.stage = 1 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %2 = "stablehlo.subtract"(%1, %a) {tsp_part.stage = 4 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%2) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
"""
        _strict_verify(tile_merged)
        bound = tp2.bind(tile_merged)
        _strict_verify(bound)
        self.assertEqual(tp2.plan["owners"], [0, 0, 0, 0, 1])
        self.assertEqual(tp2.plan["lowered"], [1, 2, 0, 0, 1])
        self.assertIn("tsp_part.stage = 0 : i64", bound)
        self.assertIn("tsp_part.chip = 1 : i64", bound)

        # 3-rank partitioning assigns active ordinals [1, 2, 4] to chips 0, 1, 2.
        cfg3 = DeploymentConfig(profile="ref", ranks=3, stages=3, policy="host-transfer")
        tp3 = TilePlan(cfg3)
        tp3.annotate(_SRC_CHAIN)
        tile3 = """"builtin.module"() ({
  "func.func"() <{function_type = (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>, sym_name = "tile"}> ({
  ^bb0(%a: tensor<4xf32>, %b: tensor<4xf32>):
    %c = "stablehlo.constant"() <{value = dense<2.0> : tensor<4xf32>}> {tsp_part.stage = 0 : i64} : () -> tensor<4xf32>
    %0 = "stablehlo.add"(%a, %b) {tsp_part.stage = 1 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.multiply"(%0, %c) {tsp_part.stage = 2 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %2 = "stablehlo.subtract"(%1, %a) {tsp_part.stage = 4 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%2) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
"""
        bound3 = tp3.bind(tile3)
        _strict_verify(bound3)
        self.assertEqual(tp3.plan["owners"], [0, 0, 1, 1, 2])
        self.assertEqual(tp3.plan["lowered"], [1, 1, 1, 0, 1])

        # bind() negative controls.
        tile_ins = """"builtin.module"() ({
  "func.func"() <{function_type = (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>, sym_name = "tile"}> ({
  ^bb0(%a: tensor<4xf32>, %b: tensor<4xf32>):
    %c = "stablehlo.constant"() <{value = dense<2.0> : tensor<4xf32>}> {tsp_part.stage = 0 : i64} : () -> tensor<4xf32>
    %0 = "stablehlo.add"(%a, %b) {tsp_part.stage = 1 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%0) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
"""
        tp_ins = TilePlan(cfg2)
        tp_ins.annotate(_SRC_CHAIN)
        with self.assertRaises(CompilationError):
            tp_ins.bind(tile_ins)

        for attr, exc in (
            ("", CompilationError),
            ("{tsp_part.stage = 99 : i64}", CompilationError),
            ("{tsp_part.stage = -1 : i64}", CompilationError),
            ('{tsp_part.stage = "0"}', ValueError),
        ):
            bad_tile = f""""builtin.module"() ({{
  "func.func"() <{{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "tile"}}> ({{
  ^bb0(%a: tensor<4xf32>):
    %0 = "stablehlo.negate"(%a) {attr} : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%0) : (tensor<4xf32>) -> ()
  }}) : () -> ()
}}) : () -> ()
"""
            tp_bad = TilePlan(cfg2)
            tp_bad.annotate(_SRC_CHAIN)
            with self.assertRaises(exc):
                tp_bad.bind(bad_tile)


if __name__ == "__main__":
    unittest.main()
