"""CPU-only frontend tests for tspc._fx_windows geometry and edge semantics."""
import unittest
import warnings

import torch
import torch.nn.functional as F

from tspc import fx
from tspc import pipeline


class _Wrap(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


def _emit(fn, inputs):
    specs = [(f"x{i}", list(t.shape), "f32", "data") for i, t in enumerate(inputs)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fx.module(_Wrap(fn), specs, list(inputs))


class FxWindowsGeometryTest(unittest.TestCase):
    def test_unbatched_2d_and_3d_pooling(self):
        x2 = torch.arange(1, 33, dtype=torch.float32).reshape(2, 4, 4)
        ir_avg2 = _emit(lambda a: (F.avg_pool2d(a, kernel_size=2),), [x2])
        self.assertIn("window_dimensions = array<i64: 1, 2, 2>", ir_avg2)
        self.assertIn("window_strides = array<i64: 1, 2, 2>", ir_avg2)
        self.assertIn("padding = dense<[[0, 0], [0, 0], [0, 0]]> : tensor<3x2xi64>", ir_avg2)
        self.assertIn("-> tensor<2x2x2xf32>", ir_avg2)
        self.assertIn("dense<4.000000000e+00> : tensor<2x2x2xf32>", ir_avg2)

        ir_excl2 = _emit(
            lambda a: (F.avg_pool2d(a, kernel_size=2, stride=2, padding=1, count_include_pad=False),),
            [x2],
        )
        self.assertIn("padding = dense<[[0, 0], [1, 1], [1, 1]]> : tensor<3x2xi64>", ir_excl2)
        self.assertIn("dense<[1.0, 2.0, 1.0]> : tensor<3xf32>", ir_excl2)
        self.assertIn("dims = [1] : (tensor<3xf32>) -> tensor<2x3x3xf32>", ir_excl2)
        self.assertIn("dims = [2] : (tensor<3xf32>) -> tensor<2x3x3xf32>", ir_excl2)

        ir_max2 = _emit(lambda a: (F.max_pool2d(a, kernel_size=2),), [x2])
        self.assertIn("dense<0xFF800000> : tensor<f32>", ir_max2)
        self.assertIn("window_dimensions = array<i64: 1, 2, 2>", ir_max2)
        self.assertIn("window_strides = array<i64: 1, 2, 2>", ir_max2)
        self.assertIn("-> tensor<2x2x2xf32>", ir_max2)

        x3 = torch.arange(1, 65, dtype=torch.float32).reshape(1, 4, 4, 4)
        ir_avg3 = _emit(
            lambda a: (F.avg_pool3d(a, kernel_size=2, stride=2, padding=1, count_include_pad=False),),
            [x3],
        )
        self.assertIn("window_dimensions = array<i64: 1, 2, 2, 2>", ir_avg3)
        self.assertIn("padding = dense<[[0, 0], [1, 1], [1, 1], [1, 1]]> : tensor<4x2xi64>", ir_avg3)
        self.assertIn("dims = [1] : (tensor<3xf32>) -> tensor<1x3x3x3xf32>", ir_avg3)
        self.assertIn("dims = [2] : (tensor<3xf32>) -> tensor<1x3x3x3xf32>", ir_avg3)
        self.assertIn("dims = [3] : (tensor<3xf32>) -> tensor<1x3x3x3xf32>", ir_avg3)

        ir_max3 = _emit(lambda a: (F.max_pool3d(a, kernel_size=2),), [x3])
        self.assertIn("window_dimensions = array<i64: 1, 2, 2, 2>", ir_max3)
        self.assertIn("window_strides = array<i64: 1, 2, 2, 2>", ir_max3)
        self.assertIn("-> tensor<1x2x2x2xf32>", ir_max3)

    def test_empty_stride_defaults_to_kernel_and_1d_pooling(self):
        x2 = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
        for label, fn in [
            ("avg", lambda a: (F.avg_pool2d(a, kernel_size=(2, 3), stride=()),)),
            ("max", lambda a: (F.max_pool2d(a, kernel_size=(2, 3), stride=()),)),
        ]:
            with self.subTest(label):
                ir = _emit(fn, [x2])
                self.assertIn("window_dimensions = array<i64: 1, 1, 2, 3>", ir)
                self.assertIn("window_strides = array<i64: 1, 1, 2, 3>", ir)

        x1 = torch.arange(1, 11, dtype=torch.float32).reshape(1, 2, 5)
        ir_max1 = _emit(lambda a: (F.max_pool1d(a, kernel_size=2),), [x1])
        self.assertIn("tensor<1x2x5xf32>) -> tensor<1x2x1x5xf32>", ir_max1)
        self.assertIn("window_dimensions = array<i64: 1, 1, 1, 2>", ir_max1)

        ir_avg1 = _emit(lambda a: (F.avg_pool1d(a, kernel_size=2),), [x1])
        self.assertIn("dense<2.000000000e+00> : tensor<1x2x1x2xf32>", ir_avg1)

    def test_conv_geometry_same_pad_grouped_depthwise_and_channels_last(self):
        x = torch.arange(1, 26, dtype=torch.float32).reshape(1, 1, 5, 5)
        w = torch.tensor([[[[1.0, -2.0], [3.0, -4.0]]]], dtype=torch.float32)
        ir_same = _emit(lambda a, b: (F.conv2d(a, b, None, padding="same"),), [x, w])
        self.assertIn("low = [0, 0, 0, 0], high = [0, 0, 1, 1]", ir_same)
        self.assertIn("pad = [[0, 0], [0, 0]]", ir_same)
        eager_same = F.conv2d(x, w, None, padding="same")
        manual_same = F.conv2d(F.pad(x, (0, 1, 0, 1), value=0.0), w, None, padding=0)
        self.assertEqual(eager_same.detach().numpy().tobytes(), manual_same.detach().numpy().tobytes())

        xg = torch.randn(2, 4, 5, 6)
        wg = torch.randn(6, 2, 3, 2)
        bg = torch.randn(6)
        ir_grp = _emit(
            lambda a, wt, bi: (F.conv2d(a, wt, bi, stride=(1, 2), padding=(2, 1), dilation=(2, 1), groups=2),),
            [xg, wg, bg],
        )
        self.assertIn("dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1]", ir_grp)
        self.assertIn("stride = [1, 2], pad = [[2, 2], [1, 1]], rhs_dilate = [2, 1]", ir_grp)
        self.assertIn("feature_group_count = 2 : i64, batch_group_count = 1 : i64", ir_grp)
        self.assertIn("stablehlo.broadcast_in_dim %x2, dims = [1]", ir_grp)

        xd = torch.randn(1, 4, 4, 4)
        wd = torch.randn(4, 1, 3, 3)
        ir_dw = _emit(lambda a, wt: (F.conv2d(a, wt, None, padding=1, groups=4),), [xd, wd])
        self.assertIn("feature_group_count = 4 : i64, batch_group_count = 1 : i64", ir_dw)

        xu = torch.randn(2, 4, 4)
        wu = torch.randn(3, 2, 3, 3)
        ir_uconv = _emit(lambda a, wt: (F.conv2d(a, wt, None, padding=1),), [xu, wu])
        self.assertIn("tensor<1x2x4x4xf32>", ir_uconv)
        self.assertIn("-> tensor<3x4x4xf32>", ir_uconv)

        xcl = torch.randn(1, 2, 4, 4).to(memory_format=torch.channels_last)
        wcl = torch.randn(3, 2, 3, 3).to(memory_format=torch.channels_last)
        ir_cl = _emit(lambda a, b: (F.conv2d(a, b, None, padding=1),), [xcl, wcl])
        self.assertIn("-> tensor<1x3x4x4xf32>", ir_cl)

    def test_avg_pool_valid_counts_and_divisor_override(self):
        xa = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
        ir_excl = _emit(
            lambda a: (F.avg_pool2d(a, kernel_size=(3, 2), stride=(1, 2), padding=(1, 0), count_include_pad=False),),
            [xa],
        )
        self.assertIn("dense<[2.0, 3.0, 3.0, 2.0]> : tensor<4xf32>", ir_excl)
        self.assertIn("dense<[2.0, 2.0]> : tensor<2xf32>", ir_excl)
        self.assertIn("dims = [2] : (tensor<4xf32>) -> tensor<1x1x4x2xf32>", ir_excl)
        self.assertIn("dims = [3] : (tensor<2xf32>) -> tensor<1x1x4x2xf32>", ir_excl)

        ir_div = _emit(lambda a: (F.avg_pool2d(a, kernel_size=2, stride=2, divisor_override=-3),), [xa])
        self.assertIn("dense<-3.000000000e+00> : tensor<1x1x2x2xf32>", ir_div)

        ir_incl = _emit(
            lambda a: (F.avg_pool2d(a, kernel_size=(2, 3), stride=(1, 1), padding=(1, 1), count_include_pad=True),),
            [xa],
        )
        self.assertIn("dense<6.000000000e+00> : tensor<1x1x5x4xf32>", ir_incl)

    def test_max_pool_dilated_neg_init_and_indices_guard(self):
        xm2 = torch.arange(-25, 0, dtype=torch.float32).reshape(1, 1, 5, 5)
        ir2 = _emit(
            lambda a: (F.max_pool2d(a, kernel_size=(2, 3), stride=(1, 2), padding=(1, 0), dilation=(2, 1)),),
            [xm2],
        )
        self.assertIn("dense<0xFF800000> : tensor<f32>", ir2)
        self.assertIn("window_dilations = array<i64: 1, 1, 2, 1>", ir2)
        self.assertIn("padding = dense<[[0, 0], [0, 0], [1, 1], [0, 0]]> : tensor<4x2xi64>", ir2)

        xm3 = torch.arange(-64, 0, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
        ir3 = _emit(
            lambda a: (F.max_pool3d(a, kernel_size=(2, 2, 2), stride=(1, 1, 2), padding=(0, 1, 0), dilation=(2, 1, 2)),),
            [xm3],
        )
        self.assertIn("window_dilations = array<i64: 1, 1, 2, 1, 2>", ir3)
        self.assertIn("-> tensor<1x1x2x5x1xf32>", ir3)

        xi = torch.randn(1, 2, 4, 4)
        ir_val = _emit(lambda a: (F.max_pool2d(a, kernel_size=2, return_indices=True)[0],), [xi])
        self.assertIn("-> tensor<1x2x2x2xf32>", ir_val)
        with self.assertRaisesRegex(NotImplementedError, "typed index-result ABI"):
            _emit(lambda a: F.max_pool2d(a, kernel_size=2, return_indices=True), [xi])
        with self.assertRaisesRegex(NotImplementedError, "typed index-result ABI"):
            _emit(lambda a: (F.max_pool2d(a, kernel_size=2, return_indices=True)[1],), [xi])

    def test_pad_special_values_flip_and_native_route(self):
        xp = torch.ones(1, 1, 2, 2, dtype=torch.float32)
        for label, val, expected in [
            ("neg_zero", -0.0, "dense<-0.00000000000000000e+00> : tensor<f32>"),
            ("pos_inf", float("inf"), "dense<0x7F800000> : tensor<f32>"),
            ("neg_inf", float("-inf"), "dense<0xFF800000> : tensor<f32>"),
            ("nan", float("nan"), "dense<0x7FC00000> : tensor<f32>"),
        ]:
            with self.subTest(label):
                ir = _emit(lambda a, v=val: (F.pad(a, (1, 0), value=v),), [xp])
                self.assertIn(expected, ir)

        ir_crop = _emit(lambda a: (F.pad(a, (0, 0, -1, 0), value=0.0),), [torch.ones(1, 1, 3, 3)])
        self.assertIn("low = [0, 0, -1, 0], high = [0, 0, 0, 0]", ir_crop)

        ir_flip = _emit(lambda a: (torch.flip(a, [-1, 0, -2]),), [torch.randn(2, 3, 4)])
        self.assertIn("stablehlo.reverse %x0, dims = [2, 0, 1] : tensor<2x3x4xf32>", ir_flip)

        ir_empty_flip = _emit(lambda a: (torch.flip(a, []),), [torch.randn(2, 3)])
        self.assertIn("stablehlo.reverse %x0, dims = [] : tensor<2x3xf32>", ir_empty_flip)

        x = torch.randn(1, 2, 4, 4)
        w = torch.randn(3, 2, 3, 3)
        specs = [("x", [1, 2, 4, 4], "f32", "data"), ("w", [3, 2, 3, 3], "f32", "data")]
        ep, input_alias_map, state_alias_map, mutated_weight_targets = pipeline._exported_step(
            _Wrap(lambda a, b: (F.conv2d(a, b, None, padding=1),)), specs, [x, w]
        )
        self.assertIsNotNone(ep)
        self.assertIsNone(input_alias_map)
        self.assertIsNone(state_alias_map)
        self.assertIsNone(mutated_weight_targets)
        ops = [str(n.target) for n in ep.graph_module.graph.nodes if n.op == "call_function"]
        self.assertIn("aten.conv2d.default", ops)


if __name__ == "__main__":
    unittest.main()
