"""Portable CPU tests for typed MLIR mesh symbol canonicalization in `staged.py`."""

import unittest

from mlir import ir
from mlir.dialects import stablehlo

from tspc import staged
from tspc.contracts import DeploymentConfig
from tspc.native_pipeline import TilePlan


def _parse_generic(text):
    with ir.Context() as ctx, ir.Location.unknown():
        stablehlo.register_dialect(ctx)
        ctx.allow_unregistered_dialects = True
        mod = ir.Module.parse(text)
        return mod.operation.get_asm(print_generic_op_form=True)


class StagedMeshSymbolsTests(unittest.TestCase):
    def test_preserves_quoted_strings_substrings_and_composite_metadata(self):
        # Mesh symbol @m shares name with opentsp.name = "@m", composite note "@m", and substring "foo@mbar".
        src = """module attributes {tsp_part.stages = [{id = 0 : i64, mesh = @m}]} {
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: 0>, sym_name = "m"}> : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "decomp", sym_visibility = "private"}> ({
  ^bb0(%a: tensor<4xf32>):
    %r = "stablehlo.negate"(%a) {tsp_part.sharding = {dims = [{}], mesh = @m}} : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%r) : (tensor<4xf32>) -> ()
  }) : () -> ()
  "func.func"() <{arg_attrs = [{opentsp.name = "@m", opentsp.role = "runtime", tsp_part.sharding = {dims = [{}], mesh = @m}}], function_type = (tensor<4xf32>) -> tensor<4xf32>, res_attrs = [{tsp_part.sharding = {dims = [{}], mesh = @m}}], sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    %0 = "stablehlo.composite"(%arg0) <{composite_attributes = {note = "@m", nested = {ref = @m, text = "foo@mbar"}, raw = "a@m"}, decomposition = @decomp, name = "opentsp.custom", version = 1 : i32}> {tsp_part.sharding = {dims = [{}], mesh = @m}} : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.negate"(%0) {tsp_part.sharding = {dims = [{}], mesh = @m}} : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }) : () -> ()
}
"""
        canon, _ = staged.canonical_stage_signature(src, [("@m", [4], "f32", "runtime")])
        generic = _parse_generic(canon)
        self.assertIn('sym_name = "m_tmpl"', generic)
        self.assertIn('opentsp.name = "@m"', generic)
        self.assertIn('note = "@m"', generic)
        self.assertIn('text = "foo@mbar"', generic)
        self.assertIn('raw = "a@m"', generic)
        self.assertIn("mesh = @m_tmpl", generic)
        self.assertIn("ref = @m_tmpl", generic)
        self.assertNotIn("mesh = @m,", generic)
        self.assertNotIn("mesh = @m}", generic)
        self.assertNotIn('opentsp.name = "@m_tmpl"', generic)
        self.assertNotIn('note = "@m_tmpl"', generic)
        # Verify canonical output passes genuine TilePlan.annotate with strict mesh validation.
        cfg = DeploymentConfig(profile="mini", ranks=2, stages=2, policy="host-transfer")
        tp = TilePlan(cfg)
        annotated = tp.annotate(generic)
        self.assertEqual(
            [r["op"] for r in tp.plan["operations"]],
            ["stablehlo.composite", "stablehlo.negate"],
        )
        self.assertIn('sym_name = "m_tmpl"', annotated)

    def test_avoids_m_tmpl_and_numbered_collisions_deterministically(self):
        # Private funcs @m_tmpl and @m_tmpl_0 force fresh target symbol m_tmpl_1.
        src = """module attributes {tsp_part.stages = [{id = 0 : i64, mesh = @m}]} {
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: 0>, sym_name = "m"}> : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "m_tmpl", sym_visibility = "private"}> ({
  ^bb0(%a: tensor<4xf32>):
    %r = "stablehlo.negate"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%r) : (tensor<4xf32>) -> ()
  }) : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "m_tmpl_0", sym_visibility = "private"}> ({
  ^bb0(%a: tensor<4xf32>):
    %r = "stablehlo.negate"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%r) : (tensor<4xf32>) -> ()
  }) : () -> ()
  "func.func"() <{arg_attrs = [{opentsp.name = "x", opentsp.role = "runtime", tsp_part.sharding = {dims = [{}], mesh = @m}}], function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    %0 = "stablehlo.composite"(%arg0) <{decomposition = @m_tmpl, name = "opentsp.a", version = 1 : i32}> {tsp_part.sharding = {dims = [{}], mesh = @m}} : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.composite"(%0) <{decomposition = @m_tmpl_0, name = "opentsp.b", version = 1 : i32}> {tsp_part.sharding = {dims = [{}], mesh = @m}} : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%1) : (tensor<4xf32>) -> ()
  }) : () -> ()
}
"""
        canon, _ = staged.canonical_stage_signature(src, [("x", [4], "f32", "runtime")])
        generic = _parse_generic(canon)
        # Exactly one mesh renamed to m_tmpl_1; private funcs @m_tmpl and @m_tmpl_0 preserved.
        self.assertEqual(generic.count('sym_name = "m_tmpl"'), 1)
        self.assertEqual(generic.count('sym_name = "m_tmpl_0"'), 1)
        self.assertEqual(generic.count('sym_name = "m_tmpl_1"'), 1)
        self.assertIn("decomposition = @m_tmpl,", generic)
        self.assertIn("decomposition = @m_tmpl_0,", generic)
        self.assertIn("mesh = @m_tmpl_1", generic)
        # Idempotent when run a second time on already-canonicalized text.
        canon2, _ = staged.canonical_stage_signature(generic, [("x", [4], "f32", "runtime")])
        self.assertEqual(_parse_generic(canon2), generic)
        # Accepted by TilePlan.annotate without collision.
        cfg = DeploymentConfig(profile="mini", ranks=2, stages=2, policy="host-transfer")
        tp = TilePlan(cfg)
        tp.annotate(generic)
        self.assertEqual(len(tp.plan["operations"]), 2)

    def test_handles_special_hash_symbol_multiple_meshes_and_preserves_bytes(self):
        # Special `#` symbol in quoted mesh name + nested SymbolRefAttr @m#0::@sub.
        src = """module attributes {tsp_part.stages = [{id = 0 : i64, mesh = @"m#0"}]} {
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], chips = array<i64: 0>, sym_name = "m#0"}> : () -> ()
  "func.func"() <{arg_attrs = [{opentsp.name = "@m#0", opentsp.role = "runtime", tsp_part.sharding = {dims = [{}], mesh = @"m#0"}}], function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    %0 = "stablehlo.negate"(%arg0) {nested_sym = @"m#0"::@sub, tsp_part.sharding = {dims = [{}], mesh = @"m#0"}} : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%0) : (tensor<4xf32>) -> ()
  }) : () -> ()
}
"""
        canon, _ = staged.canonical_stage_signature(src, [("@m#0", [4], "f32", "runtime")])
        generic = _parse_generic(canon)
        self.assertIn('sym_name = "m_tmpl"', generic)
        self.assertIn('opentsp.name = "@m#0"', generic)
        self.assertIn("mesh = @m_tmpl", generic)
        self.assertIn("nested_sym = @m_tmpl::@sub", generic)

        # Multiple meshes left unchanged rather than ambiguously renamed.
        multi = """module {
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], sym_name = "m0"}> : () -> ()
  "tsp_part.mesh"() <{axes = [{name = "tp", size = 1 : i64}], sym_name = "m1"}> : () -> ()
  "func.func"() <{arg_attrs = [{opentsp.name = "x", opentsp.role = "runtime"}], function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    "func.return"(%arg0) : (tensor<4xf32>) -> ()
  }) : () -> ()
}
"""
        canon_multi, _ = staged.canonical_stage_signature(multi, [("x", [4], "f32", "runtime")])
        self.assertIn('sym_name = "m0"', canon_multi)
        self.assertIn('sym_name = "m1"', canon_multi)
        self.assertNotIn('sym_name = "m_tmpl"', canon_multi)


if __name__ == "__main__":
    unittest.main()
