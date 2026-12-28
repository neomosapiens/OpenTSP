"""Offline CPU contract tests for `tspc.hlo_adapter` against real MLIR parser (no Torch/native tools)."""
import sys
import unittest

import numpy as np

from tspc import _graph_contract, contracts, faults, hlo_adapter


class HloAdapterContractsTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_dual_prefix_conflicts_and_agreement_across_public_api(self):
        m_dual_name = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "a", porbeagle.name = "b", opentsp.role = "runtime"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        m_dual_role = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x", opentsp.role = "runtime", porbeagle.role = "weight"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        m_dual_dtype = """module {
  func.func @main(%w: tensor<2xf32> {opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = "f32", porbeagle.dtype = "e4m3"}) -> tensor<2xf32> {
    return %w : tensor<2xf32>
  }
}"""
        for label, text, weights, key in (
            ("name", m_dual_name, None, "name"),
            ("role", m_dual_role, None, "role"),
            ("dtype", m_dual_dtype, {"w": np.zeros(2, np.float32)}, "dtype"),
        ):
            with self.subTest(conflict=label):
                src = hlo_adapter.adapt(text, weights, None, None)
                with self.assertRaisesRegex(ValueError, f"conflicting {key}"):
                    hlo_adapter.import_module(src)
                with self.assertRaisesRegex(ValueError, f"conflicting {key}"):
                    hlo_adapter.validate_native_inputs(src)

        m_agree = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x", porbeagle.name = "x", opentsp.role = "runtime", porbeagle.role = "runtime"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        src_agree = hlo_adapter.adapt(m_agree, None, None, None)
        prog, _ = hlo_adapter.import_module(src_agree)
        self.assertEqual([t.name for t in prog.inputs], ["x"])
        hlo_adapter.validate_native_inputs(src_agree)

        # `porbeagle.*`-only name/role remains accepted by `import_module` and refused by `validate_native_inputs`.
        m_porb = """module {
  func.func @main(%x: tensor<2xf32> {porbeagle.name = "x", porbeagle.role = "runtime"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        src_porb = hlo_adapter.adapt(m_porb, None, None, None)
        prog_p, _ = hlo_adapter.import_module(src_porb)
        self.assertEqual([t.name for t in prog_p.inputs], ["x"])
        with self.assertRaises(contracts.CompilationError):
            hlo_adapter.validate_native_inputs(src_porb)

        # `porbeagle.dtype = "e4m3"` must be honored (not silently ignored) in `validate_native_inputs`.
        m_porb_dt = """module {
  func.func @main(%w: tensor<2xi8> {opentsp.name = "w", opentsp.role = "weight", porbeagle.dtype = "e4m3"}) -> tensor<2xi8> {
    return %w : tensor<2xi8>
  }
}"""
        hlo_adapter.validate_native_inputs(
            hlo_adapter.adapt(m_porb_dt, {"w": np.zeros(2, np.uint8)}, None, None)
        )
        with self.assertRaisesRegex(ValueError, "weight signature mismatch"):
            hlo_adapter.validate_native_inputs(
                hlo_adapter.adapt(m_porb_dt, {"w": np.zeros(2, np.int8)}, None, None)
            )

        # Non-string metadata attribute rejected cleanly.
        m_bad_attr = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = 1 : i32, opentsp.role = "runtime"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        src_bad_attr = hlo_adapter.adapt(m_bad_attr, None, None, None)
        with self.assertRaisesRegex(ValueError, "invalid opentsp.name"):
            hlo_adapter.import_module(src_bad_attr)
        with self.assertRaisesRegex(ValueError, "invalid opentsp.name"):
            hlo_adapter.validate_native_inputs(src_bad_attr)

    def test_missing_empty_duplicate_roles_and_missing_weights(self):
        # Positional fallback preserved in `import_module`, rejected in `validate_native_inputs`.
        m_no_attrs = """module {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        src_na = hlo_adapter.adapt(m_no_attrs, None, None, None)
        prog_na, _ = hlo_adapter.import_module(src_na)
        self.assertEqual([t.name for t in prog_na.inputs], ["input_0"])
        with self.assertRaises(contracts.CompilationError):
            hlo_adapter.validate_native_inputs(src_na)

        # Empty name rejected in both `import_module` and `validate_native_inputs`.
        m_empty = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "", opentsp.role = "runtime"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        src_emp = hlo_adapter.adapt(m_empty, None, None, None)
        with self.assertRaisesRegex(ValueError, "duplicate or empty argument name"):
            hlo_adapter.import_module(src_emp)
        with self.assertRaisesRegex(ValueError, "duplicate or empty argument name"):
            hlo_adapter.validate_native_inputs(src_emp)

        # Duplicate argument names rejected in both.
        m_dup = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "a", opentsp.role = "runtime"}, %y: tensor<2xf32> {opentsp.name = "a", opentsp.role = "runtime"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        src_dup = hlo_adapter.adapt(m_dup, None, None, None)
        with self.assertRaises(ValueError):
            hlo_adapter.import_module(src_dup)
        with self.assertRaisesRegex(ValueError, "duplicate or empty argument name"):
            hlo_adapter.validate_native_inputs(src_dup)

        # State role rejected in both.
        m_state = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "s", opentsp.role = "state"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        src_st = hlo_adapter.adapt(m_state, None, None, None)
        with self.assertRaises(contracts.CompilationError):
            hlo_adapter.import_module(src_st)
        with self.assertRaises(contracts.CompilationError):
            hlo_adapter.validate_native_inputs(src_st)

        # Missing weight raises ValueError (not raw KeyError) in `import_module`.
        m_w = """module {
  func.func @main(%w: tensor<2xf32> {opentsp.name = "w", opentsp.role = "weight"}) -> tensor<2xf32> {
    return %w : tensor<2xf32>
  }
}"""
        with self.assertRaisesRegex(ValueError, "weight signature"):
            hlo_adapter.import_module(hlo_adapter.adapt(m_w, {}, None, None))
        with self.assertRaisesRegex(ValueError, "weight signature mismatch"):
            hlo_adapter.validate_native_inputs(hlo_adapter.adapt(m_w, {}, None, None))
        # Extra weight rejected in both.
        extra = {"w": np.zeros(2, np.float32), "extra": np.zeros(1, np.float32)}
        with self.assertRaises(ValueError):
            hlo_adapter.import_module(hlo_adapter.adapt(m_w, extra, None, None))
        with self.assertRaises(ValueError):
            hlo_adapter.validate_native_inputs(hlo_adapter.adapt(m_w, extra, None, None))

        # Dynamic shape rejected in `import_module`.
        m_dyn = """module {
  func.func @main(%x: tensor<?xf32> {opentsp.name = "x", opentsp.role = "runtime"}) -> tensor<?xf32> {
    return %x : tensor<?xf32>
  }
}"""
        with self.assertRaises(contracts.CompilationError):
            hlo_adapter.import_module(hlo_adapter.adapt(m_dyn, None, None, None))

    def test_passthrough_scalar_empty_multi_results_and_output_collisions(self):
        m_pass_dup = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x", opentsp.role = "runtime"}) -> (tensor<2xf32>, tensor<2xf32>) {
    return %x, %x : tensor<2xf32>, tensor<2xf32>
  }
}"""
        p_def, _ = hlo_adapter.import_module(hlo_adapter.adapt(m_pass_dup, None, None, None))
        self.assertEqual([o.name for o in p_def.outputs], ["output_0", "output_1"])
        p_xy, _ = hlo_adapter.import_module(hlo_adapter.adapt(m_pass_dup, None, ["x", "y"], None))
        self.assertEqual([o.name for o in p_xy.outputs], ["x", "y"])

        # 0-output return.
        m_zero_out = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x", opentsp.role = "runtime"}) -> () {
    return
  }
}"""
        p0, _ = hlo_adapter.import_module(hlo_adapter.adapt(m_zero_out, None, None, None))
        self.assertEqual(p0.outputs, ())

        # Zero-size weight accepted in both helpers.
        m_zw = """module {
  func.func @main(%w: tensor<0x4xf32> {opentsp.name = "w", opentsp.role = "weight"}) -> tensor<0x4xf32> {
    return %w : tensor<0x4xf32>
  }
}"""
        zw_src = hlo_adapter.adapt(m_zw, {"w": np.empty((0, 4), np.float32)}, None, None)
        p_zw, _ = hlo_adapter.import_module(zw_src)
        self.assertEqual(p_zw.outputs[0].shape, (0, 4))
        hlo_adapter.validate_native_inputs(zw_src)

        # Output name colliding with existing non-passthrough input raises ValueError.
        m_col = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x", opentsp.role = "runtime"}) -> tensor<2xf32> {
    %v = stablehlo.negate %x : tensor<2xf32>
    return %v : tensor<2xf32>
  }
}"""
        with self.assertRaisesRegex(ValueError, "collides"):
            hlo_adapter.import_module(hlo_adapter.adapt(m_col, None, ["x"], None))
        # Malformed outputs refused by `adapt`.
        for bad_out in ("xy", ["a", "a"], [""], [1]):
            with self.subTest(bad_outputs=bad_out):
                with self.assertRaisesRegex(ValueError, "invalid output names"):
                    hlo_adapter.adapt(m_col, None, bad_out, None)

        # Supported multi-op chain (`transpose` + `concatenate`).
        m_ops = """module {
  func.func @main(%a: tensor<2x3xf32> {opentsp.name = "a", opentsp.role = "runtime"}, %b: tensor<3x2xf32> {opentsp.name = "b", opentsp.role = "runtime"}) -> tensor<3x4xf32> {
    %t = stablehlo.transpose %a, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
    %c = stablehlo.concatenate %t, %b, dim = 1 : (tensor<3x2xf32>, tensor<3x2xf32>) -> tensor<3x4xf32>
    return %c : tensor<3x4xf32>
  }
}"""
        p_ops, _ = hlo_adapter.import_module(hlo_adapter.adapt(m_ops, None, ["out"], None))
        self.assertEqual([op.kind for op in p_ops.nodes], ["Transpose", "Concat", "Identity"])
        self.assertEqual([(o.name, o.shape, o.dtype) for o in p_ops.outputs], [("out", (3, 4), "float32")])

    def test_constants_raw_bytes_and_compacted_feed_ownership(self):
        cases = [
            ("splat_neg0", "stablehlo.constant dense<-0.0> : tensor<2x2xf32>", "tensor<2x2xf32>", "00000080" * 4),
            ("r0_neg0", "stablehlo.constant dense<-0.0> : tensor<f32>", "tensor<f32>", "00000080"),
            ("i1", "stablehlo.constant dense<[true, false]> : tensor<2xi1>", "tensor<2xi1>", "0100"),
            ("f16", "stablehlo.constant dense<[1.5, -0.0]> : tensor<2xf16>", "tensor<2xf16>", "003e0080"),
            ("i8", "stablehlo.constant dense<[-128, 127]> : tensor<2xi8>", "tensor<2xi8>", "807f"),
            ("i64", "stablehlo.constant dense<[-1, 9223372036854775807]> : tensor<2xi64>", "tensor<2xi64>", "ffffffffffffffffffffffffffffff7f"),
            ("empty", "stablehlo.constant dense<> : tensor<0x2xf32>", "tensor<0x2xf32>", ""),
        ]
        for label, decl, ret_ty, exp_hex in cases:
            with self.subTest(const=label):
                m = f"module {{ func.func @main() -> {ret_ty} {{ %c = {decl}\n return %c : {ret_ty} }} }}"
                _, st = hlo_adapter.import_module(hlo_adapter.adapt(m, None, None, None))
                self.assertEqual(st._values["@internal/0"].tobytes().hex(), exp_hex)

        # Raw byte ownership for compacted `e4m3` / `f8E4M3FN` feeds.
        for storage in ("e4m3", "f8E4M3FN"):
            with self.subTest(storage=storage):
                m_fp8 = f"""module {{
  func.func @main(%w: tensor<4xi8> {{opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = "{storage}"}}) -> tensor<4xi8> {{
    return %w : tensor<4xi8>
  }}
}}"""
                caller = np.array([0, 127, 128, 255], dtype=np.uint8)
                src = hlo_adapter.adapt(m_fp8, {"w": caller}, None, None)
                caller[0] = 42
                hlo_adapter.validate_native_inputs(src)
                self.assertEqual(src.weights["w"].tobytes().hex(), "007f80ff")
                self.assertEqual(src.weights["w"].dtype, np.uint8)

    def test_graph_contract_dual_prefix_parity(self):
        m_conflict = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "a", porbeagle.name = "b", opentsp.role = "runtime"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        graph = {"arguments": [{"name": "a", "role": "runtime"}], "nodes": [], "outputs": ["arg:0"]}
        with self.assertRaises(faults.AdmissionError):
            _graph_contract.verify_wiring(m_conflict, graph)
        with self.assertRaisesRegex(ValueError, "conflicting name"):
            hlo_adapter.import_module(hlo_adapter.adapt(m_conflict, None, None, None))

        m_agree = """module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "a", porbeagle.name = "a", opentsp.role = "runtime", porbeagle.role = "runtime"}) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}"""
        _graph_contract.verify_wiring(m_agree, graph)
        prog, _ = hlo_adapter.import_module(hlo_adapter.adapt(m_agree, None, None, None))
        self.assertEqual([t.name for t in prog.inputs], ["a"])
        hlo_adapter.validate_native_inputs(hlo_adapter.adapt(m_agree, None, None, None))
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
