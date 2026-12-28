"""Focused CPU-only regressions for tspc.plan Geometry, Tiled, and place().

Pure CPU test requiring no torch, native tools, or ISS simulation.
"""
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import math
import sys
import unittest

from tspc.plan import PAGE, Geometry, Tiled, place


@dataclass(frozen=True)
class _TinySpec:
    layers: int = 2
    hidden: int = 128
    q_dim: int = 128
    kv_dim: int = 128
    head_dim: int = 64
    ffn: int = 256
    vocab: int = 128
    mlp: str = "swiglu"
    norm: str = "rmsnorm"
    qkv_bias: bool = False
    out_bias: bool = False
    mlp_bias: bool = False
    qk_norm: bool = False


class PlanGeometryTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook

        def capture(args):
            self._unraisables.append(repr(args.exc_value))

        sys.unraisablehook = capture

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_geometry_usable_matches_exact_rational_arithmetic(self):
        for w in (100, 256, 1000, 4096, 8192):
            for pct in range(0, 101):
                with self.subTest(words=w, pct=pct):
                    got = Geometry(words_per_slice=w, reserve=pct / 100).usable
                    want = (w * (100 - pct)) // 100
                    self.assertEqual(got, want)

        # Explicitly check decimal float traps and Fraction/Decimal reserves.
        self.assertEqual(Geometry(words_per_slice=100, reserve=0.34).usable, 66)
        self.assertEqual(Geometry(words_per_slice=100, reserve=0.55).usable, 45)
        self.assertEqual(Geometry(words_per_slice=100, reserve=Decimal("0.34")).usable, 66)
        self.assertEqual(Geometry(words_per_slice=100, reserve=Fraction(1, 3)).usable, 66)
        self.assertEqual(Geometry(words_per_slice=100, reserve=0).usable, 100)
        self.assertEqual(Geometry(words_per_slice=100, reserve=1).usable, 0)

    def test_place_exact_v_pool_boundary_no_float_underpack(self):
        # kv_dim=128, lanes=128, groups=2 -> v_pool = 2*slots; slots=194 -> v_pool=388 -> 388/12 per layer.
        # Exact load of 15 layers is 5820/12 == 485 (east=339.375 < 485). Float64 gives 485.00000000000006.
        spec = _TinySpec(layers=15, hidden=16, q_dim=16, kv_dim=128, head_dim=16, ffn=16, vocab=16)
        lay = Tiled(lanes=128, groups=2)
        exact_per_v = Fraction(lay.v_pool(spec, 194), 12)
        self.assertEqual(15 * exact_per_v, 485)
        p = place(spec, geo=Geometry(words_per_slice=485, reserve=0.0), lay=lay, pool_slots=194)
        layer_chips = [c for c in p.chips if c.role == "layers"]
        self.assertEqual(len(layer_chips), 1)
        self.assertEqual(layer_chips[0].layers, tuple(range(15)))
        self.assertEqual(p.kv_pages, 194 // PAGE)

        # One word tighter (cap=484) must split into 2 layer chips (14 + 1).
        p2 = place(spec, geo=Geometry(words_per_slice=484, reserve=0.0), lay=lay, pool_slots=194)
        lc2 = [c for c in p2.chips if c.role == "layers"]
        self.assertEqual([len(c.layers) for c in lc2], [14, 1])

    def test_place_valid_boundaries_and_existing_group_convention(self):
        spec = _TinySpec(layers=4)
        # Zero KV slots is legal (0 pages).
        p0 = place(spec, pool_slots=0)
        self.assertEqual(p0.pool_slots, 0)
        self.assertEqual(p0.kv_pages, 0)
        self.assertEqual([l for c in p0.chips if c.role == "layers" for l in c.layers], [0, 1, 2, 3])

        # Default Geometry(groups_per_hemisphere=1, slices=88) with Tiled(groups=2) must remain allowed
        # (32 * 2 = 64 <= 88), matching existing test_plan.py behavior.
        pg2 = place(spec, geo=Geometry(slices=88, groups_per_hemisphere=1), lay=Tiled(lanes=128, groups=2), pool_slots=64)
        self.assertTrue(all(max(c.load.values()) <= pg2.usable_words_per_slice for c in pg2.chips))

        # Geometry.from_profile with valid superlanes.
        g = Geometry.from_profile({"sram": {"slices": 64, "words_per_slice": 4096}, "geometry": {"superlanes": 4}})
        self.assertEqual((g.slices, g.words_per_slice, g.vlanes), (64, 4096, 64))

        # Exact-fit enumeration over tiny capacities matches exact Fraction formula.
        lay = Tiled(128, 1)
        for slots in (0, 16, 33, 50):
            half = lay.layer_matrices(spec) // 2
            per_exact = {
                "west": Fraction(half, 16),
                "east": Fraction(half + lay.k_pool(spec, slots), 16),
                "v": Fraction(lay.v_pool(spec, slots), 12),
                "vec": Fraction(lay.layer_vectors(spec), 16),
            }
            max_one = math.ceil(max(per_exact.values()))
            for mult in (1, 2, 3):
                cap = max_one * mult
                want_n = min(math.floor(cap / v) for v in per_exact.values() if v > 0)
                p = place(spec, geo=Geometry(words_per_slice=cap, reserve=0), lay=lay, pool_slots=slots)
                first = [c for c in p.chips if c.role == "layers"][0]
                self.assertEqual(len(first.layers), min(want_n, spec.layers))

    def test_geometry_tiled_and_place_reject_malformed_inputs(self):
        bad_geo = (
            dict(slices=0),
            dict(slices=-8),
            dict(slices=True),
            dict(slices=88.0),
            dict(words_per_slice=0),
            dict(words_per_slice=-100),
            dict(words_per_slice=True),
            dict(vlanes=0),
            dict(vlanes=-16),
            dict(vlanes=True),
            dict(groups_per_hemisphere=0),
            dict(groups_per_hemisphere=-1),
            dict(groups_per_hemisphere=True),
            dict(reserve=-0.1),
            dict(reserve=1.1),
            dict(reserve=float("nan")),
            dict(reserve=float("inf")),
            dict(reserve=True),
            dict(reserve=False),
            dict(reserve="0.15"),
        )
        for kw in bad_geo:
            with self.subTest(geo=kw):
                with self.assertRaises(ValueError):
                    Geometry(**kw)

        for kw in (dict(lanes=0), dict(lanes=-128), dict(lanes=True), dict(groups=0), dict(groups=-1), dict(groups=True)):
            with self.subTest(tiled=kw):
                with self.assertRaises(ValueError):
                    Tiled(**kw)

        for sl in (0, -1, True, 1.5):
            with self.subTest(superlanes=sl):
                with self.assertRaises(ValueError):
                    Geometry.from_profile({"sram": {"slices": 88, "words_per_slice": 8192}, "geometry": {"superlanes": sl}})

        spec = _TinySpec()
        bad_place = (
            dict(pool_slots=-1),
            dict(pool_slots=-32),
            dict(pool_slots=True),
            dict(pool_slots=False),
            dict(pool_slots=16.5),
            dict(max_layers_per_chip=0),
            dict(max_layers_per_chip=-2),
            dict(max_layers_per_chip=True),
            dict(max_layers_per_chip=1.5),
            dict(max_chips=0),
            dict(max_chips=-5),
            dict(max_chips=True),
            dict(max_chips=2.5),
            dict(geo=Geometry(slices=16), lay=Tiled(128, 1)),
            dict(geo=Geometry(slices=88), lay=Tiled(128, 3)),
        )
        for kw in bad_place:
            with self.subTest(place=kw):
                with self.assertRaises(ValueError):
                    place(spec, **kw)


if __name__ == "__main__":
    unittest.main()
