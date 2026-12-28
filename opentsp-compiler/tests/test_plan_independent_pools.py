"""Focused CPU-only regressions for independent slice-group budgets and exact integer tiling in tspc.plan.

Pure CPU test requiring no torch, native tools, or ISS simulation.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import sys
import unittest

from tspc.plan import Geometry, Tiled, place


@dataclass(frozen=True)
class _TinySpec:
    layers: int = 1
    hidden: int = 128
    q_dim: int = 128
    kv_dim: int = 128
    head_dim: int = 64
    ffn: int = 256
    vocab: int = 1536
    mlp: str = "swiglu"
    norm: str = "rmsnorm"
    qkv_bias: bool = False
    out_bias: bool = False
    mlp_bias: bool = False
    qk_norm: bool = False


class PlanIndependentPoolsTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook

        def capture(args):
            self._unraisables.append(repr(args.exc_value))

        sys.unraisablehook = capture

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_head_matrix_and_vec_pools_are_independent_at_exact_boundary(self):
        # Independent pool repro: cap=96, layer east=82, west=80, v=32/12, vec=0.5.
        # Head: 12 units of 128 rows = 96 on west and east independently, and vec=0.5 independently.
        spec = _TinySpec(layers=1, vocab=1536)
        geo = Geometry(words_per_slice=128, reserve=0.25)
        lay = Tiled(lanes=128, groups=1)
        self.assertEqual(geo.usable, 96)

        p = place(spec, geo=geo, lay=lay, pool_slots=16, max_chips=2)
        self.assertEqual(p.n_chips, 2)
        layer_chips = [c for c in p.chips if c.role == "layers"]
        head_chips = [c for c in p.chips if c.role == "head"]
        self.assertEqual([c.layers for c in layer_chips], [(0,)])
        self.assertEqual([c.vocab_rows for c in head_chips], [(0, 1536)])
        self.assertEqual(
            head_chips[0].load,
            {"west": 96.0, "east": 96.0, "vec": 0.5},
        )
        self.assertTrue(all(max(c.load.values()) <= p.usable_words_per_slice for c in p.chips))

        # One word tighter (cap=95): 12 units need 96 > 95, so head must split into 11 + 1 units (1408 + 128).
        geo95 = Geometry(words_per_slice=95, reserve=0)
        p95 = place(spec, geo=geo95, lay=lay, pool_slots=16, max_chips=3)
        heads95 = [c for c in p95.chips if c.role == "head"]
        self.assertEqual([c.vocab_rows for c in heads95], [(0, 1408), (1408, 1536)])
        self.assertEqual(heads95[0].load["west"], 88.0)
        self.assertEqual(heads95[1].load["west"], 8.0)
        with self.assertRaises(ValueError):
            place(spec, geo=geo95, lay=lay, pool_slots=16, max_chips=2)

    def test_head_layernorm_independent_vec_and_matrix_budget(self):
        # layernorm doubles head vec to 1.0 words/slice while west=east=12*8=96.0 independently.
        spec = _TinySpec(layers=1, hidden=128, q_dim=128, kv_dim=128, ffn=256, vocab=1536, norm="layernorm")
        lay = Tiled(lanes=128, groups=1)
        p = place(spec, geo=Geometry(words_per_slice=96, reserve=0), lay=lay, pool_slots=16, max_chips=2)
        heads = [c for c in p.chips if c.role == "head"]
        self.assertEqual([c.vocab_rows for c in heads], [(0, 1536)])
        self.assertEqual(heads[0].load, {"west": 96.0, "east": 96.0, "vec": 1.0})
        # With cap=0 (reserve=1), both layer and head vec=1.0 overflow and must be rejected.
        with self.assertRaises(ValueError):
            place(spec, geo=Geometry(words_per_slice=96, reserve=1), lay=lay, pool_slots=16)

    def test_tiled_tiles_exact_integer_ceil_for_large_dimensions(self):
        lay = Tiled(lanes=128, groups=1)
        big = (1 << 54) + 1
        self.assertEqual(lay.tiles(big), (1 << 47) + 1)
        self.assertEqual(lay.tiles(1 << 54), 1 << 47)
        for n in (0, 1, 127, 128, 129, 255, 256, 257, 1536, -1, -128, -129):
            with self.subTest(n=n):
                self.assertEqual(lay.tiles(n), (n + 127) // 128)

    def test_exhaustive_small_independent_pool_head_packing(self):
        # Independent exact oracle over group counts (1, 2), norms, and realistic widths.
        for groups in (1, 2):
            lay = Tiled(lanes=128, groups=groups)
            for norm in ("rmsnorm", "layernorm"):
                for hidden in (128, 256, 512):
                    spec = _TinySpec(
                        layers=1, hidden=hidden, q_dim=hidden, kv_dim=hidden,
                        ffn=hidden * 2, vocab=512, norm=norm,
                    )
                    layer_peak = max(lay._layer_load_exact(spec, 0).values())
                    mat_unit = Fraction(lay.mat(hidden, lay.lanes), 32 * groups)
                    vec_load = Fraction((4 if norm == "layernorm" else 2) * lay.vec(hidden), 16)
                    for units_cap in (1, 2, 4):
                        cap = int(math.ceil(max(layer_peak, vec_load, units_cap * mat_unit)))
                        want_units = min(math.floor(cap / mat_unit), 4)
                        p = place(spec, geo=Geometry(words_per_slice=cap, reserve=0), lay=lay, pool_slots=0)
                        heads = [c for c in p.chips if c.role == "head"]
                        self.assertEqual(heads[0].vocab_rows, (0, want_units * lay.lanes))
                        self.assertEqual(sum(b - a for a, b in (c.vocab_rows for c in heads)), 512)
                        self.assertTrue(all(max(c.load.values()) <= cap for c in heads))


if __name__ == "__main__":
    unittest.main()
