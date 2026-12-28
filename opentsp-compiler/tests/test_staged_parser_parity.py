"""AST-vs-fallback parity tests for tspc.staged.

Verifies parse_stage_io, _parse_func_specs, _parse_func_specs_regex, _strip_stage_io_attr,
_discover_stage_ids, and canonical_stage_signature against live MLIR bindings
(supplemental upstream StableHLO/MLIR 1.27.5+ca89859; tsp_part.* metadata parsing uses
allow_unregistered_dialects=True inside production staged.py and does NOT validate native
TSP dialect semantics).
"""
from __future__ import annotations

import unittest

from tspc import staged


PARITY_CASES = {
    "basic_stage": """module {
      func.func @main(%x: tensor<1x4xf32> {opentsp.name = "x", opentsp.role = "runtime"},
                      %w: tensor<4x4xf32> {opentsp.name = "l10_w", opentsp.role = "weight", opentsp.dtype = "e4m3"})
          -> (tensor<1x4xf32>, tensor<0xf32>)
          attributes {tsp_part.stage_io = {stage = 1 : i64, in_keys = ["h0", "l10_w"], out_keys = ["h1", "empty"], out_returns = array<i64: 0, 1>}} {
        %e = stablehlo.constant dense<> : tensor<0xf32>
        return %x, %e : tensor<1x4xf32>, tensor<0xf32>
      }
    }""",
    "escaped_quotes_and_brackets": """module {
      func.func @main(%x: tensor<2x3xi32> {opentsp.name = "a\\"b,c", opentsp.role = "runtime"})
          -> tensor<2x3xi32>
          attributes {tsp_part.stage_io = {stage = 2 : i64, in_keys = ["layer[0].w", "a\\"b"], out_keys = ["out[1]"], out_returns = array<i64: 0>}} {
        return %x : tensor<2x3xi32>
      }
    }""",
    "rank0_and_empty": """module {
      func.func @main(%s: tensor<f32> {opentsp.name = "s", opentsp.role = "runtime"},
                      %e: tensor<0x4xi1> {opentsp.name = "e", opentsp.role = "runtime"})
          -> (tensor<f32>, tensor<0x4xi1>) {
        return %s, %e : tensor<f32>, tensor<0x4xi1>
      }
    }""",
    "dynamic_shapes": """module {
      func.func @main(%x: tensor<?x4xf32> {opentsp.name = "x", opentsp.role = "runtime"})
          -> tensor<?x4xf32> {
        return %x : tensor<?x4xf32>
      }
    }""",
    "void_func_with_body_arrow": """module {
      func.func @main(%x: tensor<2xf32> {opentsp.name = "x", opentsp.role = "runtime"}) {
        %y = stablehlo.transpose %x, dims = [0] : (tensor<2xf32>) -> tensor<2xf32>
        return
      }
    }""",
    "generic_stage_form": """"builtin.module"() ({
      "func.func"() <{arg_attrs = [{opentsp.name = "x", opentsp.role = "runtime"}, {opentsp.name = "l5_w", opentsp.role = "weight", opentsp.dtype = "e4m3"}], function_type = (tensor<1x4xf32>, tensor<4x4xf32>) -> tensor<1x4xf32>, sym_name = "main"}> ({
      ^bb0(%arg0: tensor<1x4xf32>, %arg1: tensor<4x4xf32>):
        "func.return"(%arg0) : (tensor<1x4xf32>) -> ()
      }) {tsp_part.stage_io = {in_keys = ["x", "l5_w"], out_keys = ["y"], out_returns = array<i64: 0>, stage = 3 : i64}} : () -> ()
    }) : () -> ()""",
    "porbeagle_legacy_prefix": """module {
      func.func @main(%x: tensor<2x2xf16> {porbeagle.name = "p_in", porbeagle.role = "runtime"})
          -> tensor<2x2xf16> {
        return %x : tensor<2x2xf16>
      }
    }""",
    "no_args_zero_ret": """module {
      func.func @main() -> () {
        return
      }
    }""",
    "alias_and_multi_out_order": """module {
      func.func @main(%a: tensor<2xf32> {opentsp.name = "a", opentsp.role = "runtime"},
                      %b: tensor<2xf32> {opentsp.name = "b", opentsp.role = "runtime"})
          -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>)
          attributes {tsp_part.stage_io = {stage = 0 : i64, in_keys = ["a", "b"], out_keys = ["b_out", "a_out", "a_alias"], out_returns = array<i64: 1, 0, 0>}} {
        return %b, %a, %a : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
      }
    }""",
}


class StagedParityTests(unittest.TestCase):
    def test_ast_and_regex_fallback_parity(self):
        for name, src in PARITY_CASES.items():
            with self.subTest(case=name):
                ast_res = staged._parse_func_specs(src, "main")
                reg_res = staged._parse_func_specs_regex(src, "main")
                self.assertEqual(reg_res, ast_res)

    def test_parse_stage_io_order_aliasing_and_missing_error(self):
        sio = staged.parse_stage_io(PARITY_CASES["alias_and_multi_out_order"])
        self.assertEqual(sio["stage"], 0)
        self.assertEqual(sio["in_keys"], ["a", "b"])
        self.assertEqual(sio["out_keys"], ["b_out", "a_out", "a_alias"])
        self.assertEqual(sio["out_returns"], [1, 0, 0])
        self.assertEqual(len(sio["out_specs"]), 3)
        with self.assertRaisesRegex(ValueError, "lacks tsp_part.stage_io"):
            staged.parse_stage_io(PARITY_CASES["rank0_and_empty"])

    def test_generic_stage_parse_stage_io(self):
        sio = staged.parse_stage_io(PARITY_CASES["generic_stage_form"])
        self.assertEqual(sio["stage"], 3)
        self.assertEqual(sio["in_keys"], ["x", "l5_w"])
        self.assertEqual(sio["out_keys"], ["y"])
        self.assertEqual(sio["out_returns"], [0])
        self.assertEqual(sio["arg_specs"][1], ("l5_w", [4, 4], "f8E4M3FN", "weight"))

    def test_strip_stage_io_attr_with_and_without_space(self):
        for sep in (" ", ""):
            src = (
                "module {\n"
                '  func.func @main(%x: tensor<2xf32> {opentsp.name = "x", opentsp.role = "runtime"})'
                f' -> tensor<2xf32> attributes{sep}{{tsp_part.stage_io = {{stage = 0 : i64, in_keys = ["x"], out_keys = ["y"], out_returns = array<i64: 0>}}}} {{\n'
                "    return %x : tensor<2xf32>\n"
                "  }\n"
                "}"
            )
            stripped = staged._strip_stage_io_attr(src)
            self.assertNotIn("tsp_part.stage_io", stripped)
            self.assertNotIn("attributes{}", stripped)
            self.assertNotIn("attributes {}", stripped)
            args, outs, sio = staged._parse_func_specs(stripped, "main")
            self.assertEqual(args, [("x", [2], "f32", "runtime")])
            self.assertEqual(outs, [([2], "f32")])
            self.assertIsNone(sio)

    def test_canonical_stage_signature_roundtrips_and_remaps(self):
        src = """module @stage_mod {
          "tsp_part.mesh"() <{sym_name = "m3"}> : () -> ()
          func.func @main(%x: tensor<1x4xf32> {opentsp.name = "x", opentsp.role = "runtime"},
                          %l10_w: tensor<4x4xf32> {opentsp.name = "l10_w", opentsp.role = "weight"},
                          %l10_w2: tensor<4x2xf32> {opentsp.name = "l10_w2", opentsp.role = "weight"})
              -> tensor<1x4xf32>
              attributes {tsp_part.stage_io = {stage = 3 : i64, in_keys = ["x", "l10_w", "l10_w2"], out_keys = ["y"], out_returns = array<i64: 0>}} {
            return %x : tensor<1x4xf32>
          }
        }"""
        sio = staged.parse_stage_io(src)
        canon, remap = staged.canonical_stage_signature(src, sio["arg_specs"])
        self.assertEqual(remap, {"stage_in_0": "x", "l0_w": "l10_w", "l0_w2": "l10_w2"})
        self.assertNotIn("tsp_part.stage_io", canon)
        self.assertIn('sym_name = "m_tmpl"', canon)
        args, outs, sio2 = staged._parse_func_specs(canon, "main")
        self.assertEqual(args, [("stage_in_0", [1, 4], "f32", "runtime"),
                                ("l0_w", [4, 4], "f32", "weight"),
                                ("l0_w2", [4, 2], "f32", "weight")])
        self.assertEqual(outs, [([1, 4], "f32")])
        self.assertIsNone(sio2)

    def test_discover_stage_ids_from_module_attr_and_ops(self):
        src = """module attributes {tsp_part.stages = [{id = 0 : i64}, {id = 2 : i64}]} {
          func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
            %y = stablehlo.negate %x {tsp_part.stage = 5 : i64} : tensor<2xf32>
            return %y : tensor<2xf32>
          }
        }"""
        self.assertEqual(staged._discover_stage_ids(src), [0, 2, 5])


if __name__ == "__main__":
    unittest.main()
