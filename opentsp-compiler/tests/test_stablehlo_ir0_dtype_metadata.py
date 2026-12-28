"""Offline CPU tests for `opentsp.dtype` / `porbeagle.dtype` in `pipeline._validate_stablehlo_ir0`."""
import sys
import unittest

import numpy as np

from tspc import _native_abi, contracts, pipeline


def _fmt_port(port):
    parts = [
        f'ordinal = {port["ordinal"]} : i64',
        f'type = {port["type"]}',
        f'role = "{port["role"]}"',
    ]
    if "name" in port:
        parts.append(f'name = "{port["name"]}"')
    return "{" + ", ".join(parts) + "}"


def _make_ir0(arg_decl, elem, role, *, name="w", shape="1x"):
    ty = f"tensor<{shape}{elem}>"
    in_p = _fmt_port({"ordinal": 0, "type": ty, "role": role, "name": name})
    out_p = _fmt_port({"ordinal": 0, "type": ty, "role": "data"})
    return (
        "module attributes {tsp.program = {entry = @main}} {\n"
        f"  func.func @main(%a0: {ty} {{{arg_decl}}}) -> ({ty}) "
        f"attributes {{tsp.signature = {{inputs = [{in_p}], outputs = [{out_p}]}}}} {{\n"
        f"    return %a0 : {ty}\n"
        "  }\n"
        "}\n"
    )


class StableHloIr0DtypeMetadataTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_rejects_conflicts_legacy_alias_empty_nonstring_runtime_and_bad_override(self):
        bf16_dt = _native_abi.abi_dtype_to_np("bf16")
        cases = [
            ("dual_conflict_f32_e4m3_f32", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype="f32", porbeagle.dtype="e4m3"', {"w": np.array([1.0], np.float32)}, "conflicting dtype"),
            ("dual_conflict_e4m3_f32_u8", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype="e4m3", porbeagle.dtype="f32"', {"w": np.array([0x38], np.uint8)}, "conflicting dtype"),
            ("dual_agree_e4m3_u8", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype="e4m3", porbeagle.dtype="e4m3"', {"w": np.array([0x38], np.uint8)}, "unsupported porbeagle.dtype"),
            ("porb_only_e4m3_u8_0x38", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", porbeagle.dtype="e4m3"', {"w": np.array([0x38], np.uint8)}, "unsupported porbeagle.dtype"),
            ("porb_only_e4m3_f32_1.0", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", porbeagle.dtype="e4m3"', {"w": np.array([1.0], np.float32)}, "unsupported porbeagle.dtype"),
            ("canon_empty", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype=""', {"w": np.array([1.0], np.float32)}, "empty string"),
            ("porb_empty", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", porbeagle.dtype=""', {"w": np.array([1.0], np.float32)}, "empty string"),
            ("canon_empty_porb_e4m3", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype="", porbeagle.dtype="e4m3"', {"w": np.array([0x38], np.uint8)}, "conflicting dtype"),
            ("canon_nonstr", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype=1 : i32', {"w": np.array([1.0], np.float32)}, "invalid opentsp.dtype"),
            ("porb_nonstr", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", porbeagle.dtype=1 : i32', {"w": np.array([1.0], np.float32)}, "invalid porbeagle.dtype"),
            ("runtime_conflict", "f32", "data", 'opentsp.name="w", opentsp.role="runtime", opentsp.dtype="f32", porbeagle.dtype="i8"', {}, "conflicting dtype"),
            ("runtime_empty", "f32", "data", 'opentsp.name="w", opentsp.role="runtime", opentsp.dtype=""', {}, "empty string"),
            ("runtime_nonstr", "f32", "data", 'opentsp.name="w", opentsp.role="runtime", opentsp.dtype=1 : i32', {}, "invalid opentsp.dtype"),
            ("runtime_porb_e4m3", "f32", "data", 'opentsp.name="w", opentsp.role="runtime", porbeagle.dtype="e4m3"', {}, "unsupported porbeagle.dtype"),
            ("runtime_canon_e4m3", "f32", "data", 'opentsp.name="w", opentsp.role="runtime", opentsp.dtype="e4m3"', {}, "requires weight role"),
            ("runtime_canon_same_f32", "f32", "data", 'opentsp.name="w", opentsp.role="runtime", opentsp.dtype="f32"', {}, "requires weight role"),
            ("state_conflict", "f32", "state", 'opentsp.name="w", opentsp.role="state", opentsp.dtype="f32", porbeagle.dtype="i8"', {}, "conflicting dtype"),
            ("state_canon_e4m3", "f32", "state", 'opentsp.name="w", opentsp.role="state", opentsp.dtype="e4m3"', {}, "requires weight role"),
            ("override_f8E4M3FN", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype="f8E4M3FN"', {"w": np.array([0x38], np.uint8)}, "unsupported opentsp.dtype metadata: f8E4M3FN"),
            ("override_i32", "i32", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype="i32"', {"w": np.array([1], np.int32)}, "unsupported opentsp.dtype metadata: i32"),
            ("override_bf16", "bf16", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype="bf16"', {"w": np.array([1.0], bf16_dt)}, "unsupported opentsp.dtype metadata: bf16"),
            ("override_ui64", "ui64", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype="ui64"', {"w": np.array([1], np.uint64)}, "unsupported opentsp.dtype metadata: ui64"),
            ("override_bogus", "f32", "weight", 'opentsp.name="w", opentsp.role="weight", opentsp.dtype="bogus"', {"w": np.array([1.0], np.float32)}, "unsupported opentsp.dtype metadata: bogus"),
        ]
        for label, elem, role, attr, weights, pattern in cases:
            with self.subTest(case=label):
                ir0 = _make_ir0(attr, elem, role)
                with self.assertRaisesRegex(ValueError, pattern):
                    pipeline._validate_stablehlo_ir0(ir0, weights, None)

        # Plain state argument without dtype metadata keeps its existing CompilationError.
        ir0_state = _make_ir0('opentsp.name="w", opentsp.role="state"', "f32", "state")
        with self.assertRaises(contracts.CompilationError):
            pipeline._validate_stablehlo_ir0(ir0_state, {}, None)

    def test_preserves_canonical_overrides_and_all_inferred_native_types(self):
        bf16_dt = _native_abi.abi_dtype_to_np("bf16")
        # Canonical ServingABI overrides on weights (including distinct logical vs storage and 0-extent / scalar).
        for elem, override, arr, shape in (
            ("f32", "e4m3", np.array([0x38], np.uint8), "1x"),
            ("f32", "e4m3", np.array(0x80, np.uint8), ""),
            ("f32", "e4m3", np.empty((0,), np.uint8), "0x"),
            ("f32", "f16", np.array([1.0], np.float16), "1x"),
            ("f32", "i8", np.array([-1], np.int8), "1x"),
            ("f32", "f32", np.array([1.0], np.float32), "1x"),
        ):
            with self.subTest(override=override, shape=shape):
                ir0 = _make_ir0(
                    f'opentsp.name="w", opentsp.role="weight", opentsp.dtype="{override}"',
                    elem,
                    "weight",
                    shape=shape,
                )
                self.assertEqual(pipeline._validate_stablehlo_ir0(ir0, {"w": arr}, None), (["w"], ["output_0"]))

        # Float32 feed is rejected for canonical e4m3 override.
        ir0_e4m3 = _make_ir0('opentsp.name="w", opentsp.role="weight", opentsp.dtype="e4m3"', "f32", "weight")
        with self.assertRaisesRegex(ValueError, "weight signature mismatch for w"):
            pipeline._validate_stablehlo_ir0(ir0_e4m3, {"w": np.array([1.0], np.float32)}, None)

        # Inferred native weight types (no explicit override) remain fully accepted.
        for elem, arr in (
            ("bf16", np.array([1.0], bf16_dt)),
            ("ui64", np.array([1], np.uint64)),
            ("f64", np.array([1.0], np.float64)),
            ("i64", np.array([1], np.int64)),
            ("i1", np.array([True], np.bool_)),
            ("i8", np.array([-1], np.int8)),
            ("i16", np.array([-1], np.int16)),
            ("ui16", np.array([1], np.uint16)),
            ("ui32", np.array([1], np.uint32)),
            ("f8E4M3FN", np.array([0x38], np.uint8)),
        ):
            with self.subTest(inferred_weight=elem):
                ir0 = _make_ir0('opentsp.name="w", opentsp.role="weight"', elem, "weight")
                self.assertEqual(pipeline._validate_stablehlo_ir0(ir0, {"w": arr}, None), (["w"], ["output_0"]))

        # Inferred native runtime types without dtype attrs remain accepted.
        for elem in ("bf16", "ui64", "f64", "i1", "f32"):
            with self.subTest(inferred_runtime=elem):
                ir0 = _make_ir0('opentsp.name="w", opentsp.role="runtime"', elem, "data")
                self.assertEqual(pipeline._validate_stablehlo_ir0(ir0, {}, None), (["w"], ["output_0"]))


if __name__ == "__main__":
    unittest.main()
