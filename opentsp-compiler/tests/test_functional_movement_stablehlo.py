"""Focused upstream StableHLO/MLIR tests for tspc._functional_movement.

Exercises the four MLIR rewrite functions against strict MLIR verification
(allow_unregistered_dialects=False) and stablehlo.eval_module with raw IEEE bytes:
  - tile_concatenations (non-leading axes, 3-op uneven, zero extents, dynamic skip, tails, i1/i8/f32)
  - tile_permutations (f32 > 8*lanes, f16 edge bits, 3D i1, zero extent, dynamic even-rank skip)
  - tile_integer_divisions (signed i32 tails, scalar rank-0, zero-extent rank-2, dynamic skip)
  - collapse_reshape_chains (multi-consumer intermediate, nested stablehlo.if, zero chain)
  - Full composition (reshape -> transpose -> concat -> signed divide)

Supplemental upstream StableHLO interpreter checks only (not pinned TSPC toolchain or ISS).
"""
from __future__ import annotations

import unittest

import numpy as np
from mlir import ir
from mlir.dialects import stablehlo

from tspc._functional_movement import (
    collapse_reshape_chains,
    tile_concatenations,
    tile_integer_divisions,
    tile_permutations,
)


def _eval_before_after(test: unittest.TestCase, src: str, transform, args=None, *, expect_eval: bool = True):
    with ir.Context() as ctx, ir.Location.unknown(ctx):
        test.assertFalse(ctx.allow_unregistered_dialects)
        stablehlo.register_dialect(ctx)
        module = ir.Module.parse(src, context=ctx)
        test.assertTrue(module.operation.verify())
        before = None
        if expect_eval and args is not None:
            attrs = [ir.DenseElementsAttr.get(a, context=ctx) for a in args]
            before = [np.array(r) for r in stablehlo.eval_module(module, attrs)]
        block = list(module.body.operations)[0].regions[0].blocks[0]
        transform(block)
        test.assertTrue(module.operation.verify())
        if before is not None:
            attrs = [ir.DenseElementsAttr.get(a, context=ctx) for a in args]
            after = [np.array(r) for r in stablehlo.eval_module(module, attrs)]
            test.assertEqual(len(before), len(after))
            for i, (b, a) in enumerate(zip(before, after)):
                test.assertEqual(b.dtype, a.dtype, f"output {i} dtype")
                test.assertEqual(b.shape, a.shape, f"output {i} shape")
                test.assertEqual(b.tobytes(), a.tobytes(), f"output {i} raw bytes")
        return str(module)


class FunctionalMovementStableHLOTests(unittest.TestCase):
    def test_concat_nonleading_edge_bits_and_uneven_operands(self):
        f32_a = np.frombuffer(
            np.array(
                [0x80000000, 0x00000000, 0x7FC00013, 0xFFC00017,
                 0x7F800000, 0xFF800000, 0x00000001, 0x80000001,
                 0x3F800000, 0xBF800000, 0x40000000, 0xC0000000],
                dtype=np.uint32,
            ).tobytes(),
            dtype=np.float32,
        ).reshape(2, 2, 3).copy()
        f32_b = np.arange(6, dtype=np.float32).reshape(2, 1, 3)
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<2x2x3xf32>, %b: tensor<2x1x3xf32>) -> tensor<2x3x3xf32> {
              %y = stablehlo.concatenate %a, %b, dim = 1 : (tensor<2x2x3xf32>, tensor<2x1x3xf32>) -> tensor<2x3x3xf32>
              return %y : tensor<2x3x3xf32> } }""",
            lambda b: tile_concatenations(b, 4),
            [f32_a, f32_b],
        )
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<2x2xi1>, %b: tensor<2x3xi1>) -> tensor<2x5xi1> {
              %y = stablehlo.concatenate %a, %b, dim = 1 : (tensor<2x2xi1>, tensor<2x3xi1>) -> tensor<2x5xi1>
              return %y : tensor<2x5xi1> } }""",
            lambda b: tile_concatenations(b, 4),
            [np.array([[True, False], [False, True]]), np.array([[True, True, False], [False, False, True]])],
        )
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<2x1x3xi8>, %b: tensor<2x4x3xi8>, %c: tensor<2x2x3xi8>) -> tensor<2x7x3xi8> {
              %y = stablehlo.concatenate %a, %b, %c, dim = 1 : (tensor<2x1x3xi8>, tensor<2x4x3xi8>, tensor<2x2x3xi8>) -> tensor<2x7x3xi8>
              return %y : tensor<2x7x3xi8> } }""",
            lambda b: tile_concatenations(b, 4),
            [np.arange(-3, 3, dtype=np.int8).reshape(2, 1, 3),
             np.arange(24, dtype=np.int8).reshape(2, 4, 3),
             np.arange(-12, 0, dtype=np.int8).reshape(2, 2, 3)],
        )
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<2x3xi32>) -> tensor<2x3xi32> {
              %y = stablehlo.concatenate %a, dim = 1 : (tensor<2x3xi32>) -> tensor<2x3xi32>
              return %y : tensor<2x3xi32> } }""",
            lambda b: tile_concatenations(b, 4),
            [np.arange(6, dtype=np.int32).reshape(2, 3)],
        )
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<2xf32>, %b: tensor<3xf32>, %c: tensor<1xf32>) -> tensor<6xf32> {
              %y = stablehlo.concatenate %a, %b, %c, dim = 0 : (tensor<2xf32>, tensor<3xf32>, tensor<1xf32>) -> tensor<6xf32>
              return %y : tensor<6xf32> } }""",
            lambda b: tile_concatenations(b, 4),
            [np.array([1, 2], dtype=np.float32), np.array([3, 4, 5], dtype=np.float32), np.array([6], dtype=np.float32)],
        )

    def test_concat_zero_extents_and_dynamic_shapes(self):
        # Zero leading dimension on dim=1 concat (previously IndexError in _flat_join([])).
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<0x2xf32>, %b: tensor<0x3xf32>) -> tensor<0x5xf32> {
              %y = stablehlo.concatenate %a, %b, dim = 1 : (tensor<0x2xf32>, tensor<0x3xf32>) -> tensor<0x5xf32>
              return %y : tensor<0x5xf32> } }""",
            lambda b: tile_concatenations(b, 4),
            [np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)],
        )
        # Zero concat-axis operand alongside non-empty operand (previously ValueError in concatenation_indices).
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<2x0xf32>, %b: tensor<2x3xf32>) -> tensor<2x3xf32> {
              %y = stablehlo.concatenate %a, %b, dim = 1 : (tensor<2x0xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
              return %y : tensor<2x3xf32> } }""",
            lambda b: tile_concatenations(b, 4),
            [np.zeros((2, 0), dtype=np.float32), np.arange(6, dtype=np.float32).reshape(2, 3)],
        )
        # Zero operand sandwiched between two non-empty operands on non-leading axis.
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<2x2xi32>, %b: tensor<2x0xi32>, %c: tensor<2x3xi32>) -> tensor<2x5xi32> {
              %y = stablehlo.concatenate %a, %b, %c, dim = 1 : (tensor<2x2xi32>, tensor<2x0xi32>, tensor<2x3xi32>) -> tensor<2x5xi32>
              return %y : tensor<2x5xi32> } }""",
            lambda b: tile_concatenations(b, 4),
            [np.arange(4, dtype=np.int32).reshape(2, 2),
             np.zeros((2, 0), dtype=np.int32),
             np.arange(10, 16, dtype=np.int32).reshape(2, 3)],
        )
        # Dynamic concat stays untouched and valid (previously TypeError on negative prod).
        ir_out = _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<?x2xf32>, %b: tensor<?x3xf32>) -> tensor<?x5xf32> {
              %y = stablehlo.concatenate %a, %b, dim = 1 : (tensor<?x2xf32>, tensor<?x3xf32>) -> tensor<?x5xf32>
              return %y : tensor<?x5xf32> } }""",
            lambda b: tile_concatenations(b, 4),
            expect_eval=False,
        )
        self.assertIn("stablehlo.concatenate", ir_out)
        self.assertNotIn("stablehlo.gather", ir_out)

    def test_permutations_edge_bits_zero_and_dynamic(self):
        f32_in = np.frombuffer(
            (np.arange(35, dtype=np.uint32) + np.uint32(0x3F800000)).tobytes(), dtype=np.float32
        ).reshape(5, 7).copy()
        f32_in.flat[0] = np.float32(-0.0)
        f32_in.flat[1] = np.frombuffer(np.array([0x7FC00042], dtype=np.uint32).tobytes(), dtype=np.float32)[0]
        _eval_before_after(
            self,
            """module { func.func @main(%x: tensor<5x7xf32>) -> tensor<7x5xf32> {
              %y = stablehlo.transpose %x, dims = [1, 0] : (tensor<5x7xf32>) -> tensor<7x5xf32>
              return %y : tensor<7x5xf32> } }""",
            lambda b: tile_permutations(b, 4),
            [f32_in],
        )
        f16_in = np.frombuffer(
            np.array(
                [0x8000, 0x7E13, 0x0001, 0xFE17, 0x7C00, 0xFC00, 0x3C00, 0xBC00,
                 0x0000, 0x8001, 0x4000, 0xC000, 0x1234, 0x5678, 0x2222],
                dtype=np.uint16,
            ).tobytes(),
            dtype=np.float16,
        ).reshape(3, 5).copy()
        _eval_before_after(
            self,
            """module { func.func @main(%x: tensor<3x5xf16>) -> tensor<5x3xf16> {
              %y = stablehlo.transpose %x, dims = [1, 0] : (tensor<3x5xf16>) -> tensor<5x3xf16>
              return %y : tensor<5x3xf16> } }""",
            lambda b: tile_permutations(b, 4),
            [f16_in],
        )
        _eval_before_after(
            self,
            """module { func.func @main(%x: tensor<2x3x5xi1>) -> tensor<5x2x3xi1> {
              %y = stablehlo.transpose %x, dims = [2, 0, 1] : (tensor<2x3x5xi1>) -> tensor<5x2x3xi1>
              return %y : tensor<5x2x3xi1> } }""",
            lambda b: tile_permutations(b, 4),
            [((np.arange(30) * 7) % 11 < 5).reshape(2, 3, 5)],
        )
        _eval_before_after(
            self,
            """module { func.func @main(%x: tensor<0x5xf32>) -> tensor<5x0xf32> {
              %y = stablehlo.transpose %x, dims = [1, 0] : (tensor<0x5xf32>) -> tensor<5x0xf32>
              return %y : tensor<5x0xf32> } }""",
            lambda b: tile_permutations(b, 4),
            [np.zeros((0, 5), dtype=np.float32)],
        )
        # Dynamic even-rank transpose previously computed prod([-2^63, -2^63]) = +2^126 and crashed.
        ir_out = _eval_before_after(
            self,
            """module { func.func @main(%x: tensor<?x?xf32>) -> tensor<?x?xf32> {
              %y = stablehlo.transpose %x, dims = [1, 0] : (tensor<?x?xf32>) -> tensor<?x?xf32>
              return %y : tensor<?x?xf32> } }""",
            lambda b: tile_permutations(b, 4),
            expect_eval=False,
        )
        self.assertIn("stablehlo.transpose", ir_out)
        self.assertNotIn("stablehlo.gather", ir_out)

    def test_signed_integer_divisions_zero_scalar_and_dynamic(self):
        a = np.array(
            [[-7, 7, -7, 7, 0], [-2147483648, 2147483647, -2147483648, 1, -1], [100, -100, 17, -17, 5]],
            dtype=np.int32,
        )
        b = np.array(
            [[2, -2, -2, 2, -3], [1, 2, 2, -1, 1], [7, 7, -5, -5, 5]],
            dtype=np.int32,
        )
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<3x5xi32>, %b: tensor<3x5xi32>) -> tensor<3x5xi32> {
              %y = stablehlo.divide %a, %b : tensor<3x5xi32>
              return %y : tensor<3x5xi32> } }""",
            lambda blk: tile_integer_divisions(blk, 4),
            [a, b],
        )
        _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<i32>, %b: tensor<i32>) -> tensor<i32> {
              %y = stablehlo.divide %a, %b : tensor<i32>
              return %y : tensor<i32> } }""",
            lambda blk: tile_integer_divisions(blk, 4),
            [np.array(-7, dtype=np.int32), np.array(2, dtype=np.int32)],
        )
        # Zero-extent rank-2 divisions (previously IndexError in _flat_join([])).
        for sh, arr in (((0, 4), np.zeros((0, 4), dtype=np.int32)), ((2, 0), np.zeros((2, 0), dtype=np.int32))):
            ty = f"tensor<{sh[0]}x{sh[1]}xi32>"
            _eval_before_after(
                self,
                f"""module {{ func.func @main(%a: {ty}, %b: {ty}) -> {ty} {{
                  %y = stablehlo.divide %a, %b : {ty}
                  return %y : {ty} }} }}""",
                lambda blk: tile_integer_divisions(blk, 4),
                [arr, arr],
            )
        # Dynamic rank-2 division stays untouched and valid.
        ir_out = _eval_before_after(
            self,
            """module { func.func @main(%a: tensor<?x4xi32>, %b: tensor<?x4xi32>) -> tensor<?x4xi32> {
              %y = stablehlo.divide %a, %b : tensor<?x4xi32>
              return %y : tensor<?x4xi32> } }""",
            lambda blk: tile_integer_divisions(blk, 4),
            expect_eval=False,
        )
        self.assertIn("stablehlo.divide", ir_out)
        self.assertNotIn("stablehlo.slice", ir_out)

    def test_reshape_chains_multiconsumer_nested_and_zero(self):
        _eval_before_after(
            self,
            """module { func.func @main(%x: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<6xf32>) {
              %a = stablehlo.reshape %x : (tensor<2x3xf32>) -> tensor<6xf32>
              %b = stablehlo.reshape %a : (tensor<6xf32>) -> tensor<2x3xf32>
              %c = stablehlo.add %a, %a : tensor<6xf32>
              return %b, %c : tensor<2x3xf32>, tensor<6xf32> } }""",
            collapse_reshape_chains,
            [np.arange(6, dtype=np.float32).reshape(2, 3)],
        )
        for cond in (True, False):
            _eval_before_after(
                self,
                """module { func.func @main(%p: tensor<i1>, %x: tensor<1x6xf16>) -> tensor<1x6xf16> {
                  %y = "stablehlo.if"(%p) ({
                    %a = stablehlo.reshape %x : (tensor<1x6xf16>) -> tensor<6xf16>
                    %b = stablehlo.reshape %a : (tensor<6xf16>) -> tensor<2x3xf16>
                    %c = stablehlo.reshape %b : (tensor<2x3xf16>) -> tensor<1x6xf16>
                    stablehlo.return %c : tensor<1x6xf16>
                  }, {
                    stablehlo.return %x : tensor<1x6xf16>
                  }) : (tensor<i1>) -> tensor<1x6xf16>
                  return %y : tensor<1x6xf16> } }""",
                collapse_reshape_chains,
                [np.array(cond), np.arange(6, dtype=np.float16).reshape(1, 6)],
            )
        _eval_before_after(
            self,
            """module { func.func @main(%x: tensor<0x6xf32>) -> tensor<6x0xf32> {
              %a = stablehlo.reshape %x : (tensor<0x6xf32>) -> tensor<0x2x3xf32>
              %b = stablehlo.reshape %a : (tensor<0x2x3xf32>) -> tensor<6x0xf32>
              return %b : tensor<6x0xf32> } }""",
            collapse_reshape_chains,
            [np.zeros((0, 6), dtype=np.float32)],
        )

    def test_full_composition_reshape_transpose_concat_signed_div(self):
        _eval_before_after(
            self,
            """module { func.func @main(%x: tensor<2x3xi32>, %y: tensor<2x3xi32>, %d: tensor<2x6xi32>) -> tensor<2x6xi32> {
              %r1 = stablehlo.reshape %x : (tensor<2x3xi32>) -> tensor<6xi32>
              %r2 = stablehlo.reshape %r1 : (tensor<6xi32>) -> tensor<3x2xi32>
              %t = stablehlo.transpose %r2, dims = [1, 0] : (tensor<3x2xi32>) -> tensor<2x3xi32>
              %r3 = stablehlo.reshape %t : (tensor<2x3xi32>) -> tensor<6xi32>
              %r4 = stablehlo.reshape %r3 : (tensor<6xi32>) -> tensor<2x3xi32>
              %c = stablehlo.concatenate %r4, %y, dim = 1 : (tensor<2x3xi32>, tensor<2x3xi32>) -> tensor<2x6xi32>
              %q = stablehlo.divide %c, %d : tensor<2x6xi32>
              return %q : tensor<2x6xi32> } }""",
            lambda blk: (
                tile_concatenations(blk, 4),
                tile_permutations(blk, 4),
                tile_integer_divisions(blk, 4),
                collapse_reshape_chains(blk),
            ),
            [np.arange(-3, 3, dtype=np.int32).reshape(2, 3),
             np.array([[10, -11, 12], [-13, 14, -15]], dtype=np.int32),
             np.array([[2, -2, 3, -3, 4, -4], [5, -5, 2, -2, 1, -1]], dtype=np.int32)],
        )


if __name__ == "__main__":
    unittest.main()
