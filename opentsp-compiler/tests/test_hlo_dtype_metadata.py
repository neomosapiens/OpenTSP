"""Offline CPU contract tests for `opentsp.dtype` / `porbeagle.dtype` metadata in `tspc.hlo_adapter`."""
import sys
import unittest

import numpy as np

from tspc import contracts, hlo_adapter, staged


class HloDtypeMetadataTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_porbeagle_dtype_normalization_closes_0x38_consumer_split(self):
        m_porb = """module {
  func.func @main(%x: tensor<1xf32> {opentsp.name = "x", opentsp.role = "runtime"},
                  %w: tensor<1xf32> {opentsp.name = "w", opentsp.role = "weight", porbeagle.dtype = "e4m3"}) -> tensor<1xf32> {
    %r = stablehlo.add %x, %w : tensor<1xf32>
    return %r : tensor<1xf32>
  }
}"""
        m_canon = m_porb.replace("porbeagle.dtype", "opentsp.dtype")
        m_none = m_porb.replace(', porbeagle.dtype = "e4m3"', "")

        # Through `adapt`, valid weight `porbeagle.dtype` is rewritten to canonical `opentsp.dtype`
        # in the actual MLIR text before reaching downstream consumers (`staged`, C++ ABI).
        for raw in (b"\x38", b"\x80"):
            with self.subTest(byte=raw.hex()):
                w_u8 = np.frombuffer(raw, dtype=np.uint8)
                src = hlo_adapter.adapt(m_porb, {"w": w_u8}, None, None)
                self.assertNotIn("porbeagle.dtype", src.text)
                self.assertIn('opentsp.dtype = "e4m3"', src.text)
                hlo_adapter.validate_native_inputs(src)
                arg_specs, _ = staged._parse_func_specs(src.text, "main")[:2]
                self.assertEqual(arg_specs[1], ("w", [1], "f8E4M3FN", "weight"))
                with self.assertRaises(contracts.CompilationError):
                    hlo_adapter.import_module(src)

        # Float32 array rejected after normalization (no silent f32 reinterpretation).
        src_f32 = hlo_adapter.adapt(m_porb, {"w": np.array([1.0], np.float32)}, None, None)
        with self.assertRaisesRegex(ValueError, "weight signature mismatch for w"):
            hlo_adapter.validate_native_inputs(src_f32)
        with self.assertRaises(contracts.CompilationError):
            hlo_adapter.import_module(src_f32)

        # Canonical control matches normalized result identically.
        src_canon = hlo_adapter.adapt(m_canon, {"w": np.array([0x38], np.uint8)}, None, None)
        hlo_adapter.validate_native_inputs(src_canon)
        self.assertEqual(staged._parse_func_specs(src_canon.text, "main")[0][1][2], "f8E4M3FN")
        with self.assertRaises(contracts.CompilationError):
            hlo_adapter.import_module(src_canon)

        # Absent override control keeps logical f32 element type.
        src_none = hlo_adapter.adapt(m_none, {"w": np.array([1.0], np.float32)}, None, None)
        hlo_adapter.validate_native_inputs(src_none)
        p_none, _ = hlo_adapter.import_module(src_none)
        self.assertEqual([(t.name, t.dtype, t.shape) for t in p_none.inputs], [("x", "float32", (1,))])
        with self.assertRaisesRegex(ValueError, "weight signature mismatch for w"):
            hlo_adapter.validate_native_inputs(
                hlo_adapter.adapt(m_none, {"w": np.array([0x38], np.uint8)}, None, None)
            )

        # Direct `Source` bypassing `adapt` with unnormalized `porbeagle.dtype` fails closed.
        raw_src = hlo_adapter.Source(m_porb, {"w": np.array([0x38], np.uint8)}, None, None)
        with self.assertRaisesRegex(ValueError, "unsupported porbeagle.dtype metadata"):
            hlo_adapter.validate_native_inputs(raw_src)
        with self.assertRaisesRegex(ValueError, "unsupported porbeagle.dtype metadata"):
            hlo_adapter.import_module(raw_src)

    def test_empty_conflict_runtime_and_override_vocabulary(self):
        cases = [
            (
                "weight_opentsp_empty",
                'module { func.func @main(%w: tensor<1xf32> {opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = ""}) -> tensor<1xf32> { return %w : tensor<1xf32> } }',
                {"w": np.array([1.0], np.float32)},
                "empty string",
            ),
            (
                "weight_porb_empty",
                'module { func.func @main(%w: tensor<1xf32> {opentsp.name = "w", opentsp.role = "weight", porbeagle.dtype = ""}) -> tensor<1xf32> { return %w : tensor<1xf32> } }',
                {"w": np.array([1.0], np.float32)},
                "empty string",
            ),
            (
                "runtime_conflict",
                'module { func.func @main(%x: tensor<1xf32> {opentsp.name = "x", opentsp.role = "runtime", opentsp.dtype = "f32", porbeagle.dtype = "i8"}) -> tensor<1xf32> { return %x : tensor<1xf32> } }',
                None,
                "conflicting dtype",
            ),
            (
                "runtime_empty",
                'module { func.func @main(%x: tensor<1xf32> {opentsp.name = "x", opentsp.role = "runtime", opentsp.dtype = ""}) -> tensor<1xf32> { return %x : tensor<1xf32> } }',
                None,
                "empty string",
            ),
            (
                "runtime_non_string",
                'module { func.func @main(%x: tensor<1xf32> {opentsp.name = "x", opentsp.role = "runtime", opentsp.dtype = 1 : i32}) -> tensor<1xf32> { return %x : tensor<1xf32> } }',
                None,
                "invalid opentsp.dtype",
            ),
            (
                "runtime_porbeagle_dtype",
                'module { func.func @main(%x: tensor<1xf32> {opentsp.name = "x", opentsp.role = "runtime", porbeagle.dtype = "e4m3"}) -> tensor<1xf32> { return %x : tensor<1xf32> } }',
                None,
                "unsupported porbeagle.dtype",
            ),
            (
                "runtime_canonical_e4m3",
                'module { func.func @main(%x: tensor<1xf32> {opentsp.name = "x", opentsp.role = "runtime", opentsp.dtype = "e4m3"}) -> tensor<1xf32> { return %x : tensor<1xf32> } }',
                None,
                "requires weight role",
            ),
            (
                "runtime_canonical_matching_f32",
                'module { func.func @main(%x: tensor<1xf32> {opentsp.name = "x", opentsp.role = "runtime", opentsp.dtype = "f32"}) -> tensor<1xf32> { return %x : tensor<1xf32> } }',
                None,
                "requires weight role",
            ),
            (
                "weight_unsupported_i32_override",
                'module { func.func @main(%w: tensor<1xi32> {opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = "i32"}) -> tensor<1xi32> { return %w : tensor<1xi32> } }',
                {"w": np.array([1], np.int32)},
                "unsupported opentsp.dtype metadata: i32",
            ),
            (
                "weight_unsupported_bogus_override",
                'module { func.func @main(%w: tensor<1xf32> {opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = "bogus"}) -> tensor<1xf32> { return %w : tensor<1xf32> } }',
                {"w": np.array([1.0], np.float32)},
                "unsupported opentsp.dtype metadata: bogus",
            ),
            (
                "mixed_conflicting_dual_override",
                'module { func.func @main(%w: tensor<1xf32> {opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = "e4m3", porbeagle.dtype = "f32"}) -> tensor<1xf32> { return %w : tensor<1xf32> } }',
                {"w": np.array([0x38], np.uint8)},
                "conflicting dtype",
            ),
        ]
        for label, text, weights, pattern in cases:
            with self.subTest(case=label):
                src = hlo_adapter.adapt(text, weights, None, None)
                with self.assertRaisesRegex(ValueError, pattern):
                    hlo_adapter.validate_native_inputs(src)
                with self.assertRaisesRegex(ValueError, pattern):
                    hlo_adapter.import_module(src)

        # Agreeing canonical + legacy dtype is collapsed to canonical `opentsp.dtype`.
        m_agree = 'module { func.func @main(%w: tensor<1xf32> {opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = "e4m3", porbeagle.dtype = "e4m3"}) -> tensor<1xf32> { return %w : tensor<1xf32> } }'
        src_agree = hlo_adapter.adapt(m_agree, {"w": np.array([0x38], np.uint8)}, None, None)
        self.assertNotIn("porbeagle.dtype", src_agree.text)
        self.assertIn('opentsp.dtype = "e4m3"', src_agree.text)
        hlo_adapter.validate_native_inputs(src_agree)
        with self.assertRaises(contracts.CompilationError):
            hlo_adapter.import_module(src_agree)

    def test_valid_overrides_roundtrip_constants_and_rank_edge_shapes(self):
        # Matching canonical overrides pass both validator and legacy importer.
        for elem, np_dt in (("f32", np.float32), ("f16", np.float16), ("i8", np.int8)):
            with self.subTest(matching_override=elem):
                m = f'module {{ func.func @main(%w: tensor<1x{elem}> {{opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = "{elem}"}}) -> tensor<1x{elem}> {{ return %w : tensor<1x{elem}> }} }}'
                src = hlo_adapter.adapt(m, {"w": np.zeros(1, np_dt)}, None, None)
                hlo_adapter.validate_native_inputs(src)
                prog, _ = hlo_adapter.import_module(src)
                self.assertEqual(prog.outputs[0].shape, (1,))

        # Normalization preserves exact negative-zero constant bytes, scalar rank-0, and zero-extent tensors.
        m_const = """module {
  func.func @main(%w: tensor<0xf32> {opentsp.name = "w", opentsp.role = "weight", porbeagle.dtype = "e4m3"}) -> (tensor<f32>, tensor<0xf32>) {
    %c = stablehlo.constant dense<-0.0> : tensor<f32>
    return %c, %w : tensor<f32>, tensor<0xf32>
  }
}"""
        src_c = hlo_adapter.adapt(m_const, {"w": np.empty((0,), np.uint8)}, None, None)
        self.assertNotIn("porbeagle.dtype", src_c.text)
        self.assertIn('opentsp.dtype = "e4m3"', src_c.text)
        hlo_adapter.validate_native_inputs(src_c)
        self.assertIn("-0.000000e+00", src_c.text)

        # Inferred (no explicit override) rank-0 scalar and zero-extent weights match exact dtype/shape.
        m_scalar = 'module { func.func @main(%w: tensor<f32> {opentsp.name = "w", opentsp.role = "weight"}) -> tensor<f32> { return %w : tensor<f32> } }'
        src_s = hlo_adapter.adapt(m_scalar, {"w": np.array(-0.0, np.float32)}, None, None)
        hlo_adapter.validate_native_inputs(src_s)
        _, st = hlo_adapter.import_module(src_s)
        self.assertEqual(st._values["w"].tobytes().hex(), "00000080")
        with self.assertRaisesRegex(ValueError, "weight signature mismatch for w"):
            hlo_adapter.validate_native_inputs(
                hlo_adapter.adapt(m_scalar, {"w": np.array([-0.0], np.float32)}, None, None)
            )

        # Conflicting role alongside `porbeagle.dtype` is left unnormalized so role conflict surfaces.
        m_role_conflict = 'module { func.func @main(%w: tensor<1xf32> {opentsp.name = "w", opentsp.role = "runtime", porbeagle.role = "weight", porbeagle.dtype = "e4m3"}) -> tensor<1xf32> { return %w : tensor<1xf32> } }'
        src_rc = hlo_adapter.adapt(m_role_conflict, {"w": np.array([0x38], np.uint8)}, None, None)
        self.assertIn("porbeagle.dtype", src_rc.text)
        with self.assertRaisesRegex(ValueError, "conflicting role"):
            hlo_adapter.validate_native_inputs(src_rc)
        with self.assertRaisesRegex(ValueError, "conflicting role"):
            hlo_adapter.import_module(src_rc)


if __name__ == "__main__":
    unittest.main()
