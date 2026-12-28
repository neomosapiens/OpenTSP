"""Portable CPU regression tests for two-regime rack DP and nonmonotone singleton receive guard."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc.search import HeadCost, LayerCost, solve_dp, stage_fits  # noqa: E402


class _RackWitness:
    model_dir = "rack_w"
    layers = 5
    layer_types = ["a", "b", "c", "d", "e"]
    unique_types = ["a", "b", "c", "d", "e"]
    is_moe_model = False
    experts = 1
    handoff_width = 128
    head_handoff_width = 128
    arch_sig = "rack_w"

    def valid_layer_configs(self, lt, **kw):
        if lt in ("a", "d"):
            return [(1, 8, 1, 1, ""), (32, 8, 1, 1, "")]
        if lt in ("b", "c"):
            return [(32, 8, 1, 1, "")]
        return [(1, 1, 1, 1, "")]

    def valid_head_chips(self, *a, **kw):
        return [2]


class _RackCache:
    hits = 0
    misses = 0

    def __init__(self, d8_cycles=110):
        self.d8_cycles = d8_cycles

    def price_layer(self, m, lt, tp, wb, *a, **kw):
        ep = kw.get("ep", 1)
        cyc = self.d8_cycles if (lt == "d" and ep == 1 and tp == 8) else 100
        return LayerCost(
            lt, tp, wb, True, chips_per_layer=ep * tp, single_cycles=cyc, startup_cycles=0,
            body_cycles=cyc, weight_words_per_layer=1000, state_b0_per_layer=0, state_b1_per_layer=0,
            other_b0_per_layer=0, transient_b1_words=1, text_blocks_per_layer=1,
            bank0_cap_words=4096, bank0_spill_lim=3840, bank1_cap_words=3072, bank1_max_words=1,
            text_cap_blocks=45056, ep=ep,
        )

    def price_head(self, m, hc, wb, *a, **kw):
        return HeadCost(
            hc, hc, wb, True, cycles=100, weight_words=1, other_b0_words=0,
            transient_b1_words=1, text_blocks=1, bank0_cap_words=4096, bank0_spill_lim=3840,
            bank1_cap_words=3072, text_cap_blocks=45056,
        )


class _MiniNonMono:
    model_dir = "mini_nm"
    layers = 3
    layer_types = ["a", "a", "a"]
    unique_types = ["a"]
    is_moe_model = False
    experts = 1
    handoff_width = 16
    head_handoff_width = 16
    arch_sig = "mini_nm"

    def valid_layer_configs(self, lt, **kw):
        return [(1, 1, 1, 1, "")]

    def valid_head_chips(self, *a, **kw):
        return [1]


class _CacheNonMono:
    hits = 0
    misses = 0

    def price_layer(self, m, lt, tp, wb, *a, **kw):
        return LayerCost(
            lt, tp, wb, True, chips_per_layer=1, single_cycles=100, startup_cycles=0,
            body_cycles=100, weight_words_per_layer=45, state_b0_per_layer=0, state_b1_per_layer=0,
            other_b0_per_layer=0, transient_b1_words=80, text_blocks_per_layer=1,
            bank0_cap_words=128, bank0_spill_lim=96, bank1_cap_words=96, bank1_max_words=80,
            text_cap_blocks=4096,
        )

    def price_head(self, m, hc, wb, *a, **kw):
        return HeadCost(
            hc, hc, wb, True, cycles=10, weight_words=1, other_b0_words=0,
            transient_b1_words=1, text_blocks=1, bank0_cap_words=128, bank0_spill_lim=96,
            bank1_cap_words=96, text_cap_blocks=4096,
        )


class SearchRackPruningTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_rack_dp_preserves_sole_267_chip_fit_and_optimal_515(self):
        # B=267: sole mapped fit is [abc:256, d:8, e:1, head:2] -> 267 chips, 2066 cycles.
        _, a267 = solve_dp(_RackWitness(), _RackCache(110), profile="ref", max_chips=267, slots=16, rows=1, weight_banks=1)
        self.assertEqual(a267["chips"], 267)
        self.assertEqual(a267["predicted_cycles"], 2066)
        self.assertEqual([s["phys_chips"][0] for s in a267["stages"]], [0, 256, 264, 265])

        # B=515: must still pick 267-chip 2066-cycle solution over 515-chip 2324-cycle one.
        _, a515 = solve_dp(_RackWitness(), _RackCache(110), profile="ref", max_chips=515, slots=16, rows=1, weight_banks=1)
        self.assertEqual(a515["chips"], 267)
        self.assertEqual(a515["predicted_cycles"], 2066)

        # Equal mapped latency (d8=368 -> 2324 cycles): must break tie toward fewer chips (267 < 515).
        _, atie = solve_dp(_RackWitness(), _RackCache(368), profile="ref", max_chips=515, slots=16, rows=1, weight_banks=1)
        self.assertEqual(atie["predicted_cycles"], 2324)
        self.assertEqual(atie["chips"], 267)

    def test_singleton_receive_b1_failure_does_not_suppress_2layer_stage(self):
        m = _MiniNonMono()
        c = _CacheNonMono()
        lc = c.price_layer(m, "a", 1, 1)
        self.assertFalse(stage_fits({"a": 1}, 1, 1, {("a", 1, 1, 1, 1, "", 1): lc}, receive_b1_words=1)[0])
        self.assertTrue(stage_fits({"a": 2}, 1, 1, {("a", 1, 1, 1, 1, "", 1): lc}, receive_b1_words=1)[0])
        _, a = solve_dp(m, c, profile="mini", max_chips=4, slots=16, rows=1, weight_banks=1)
        self.assertEqual([(s["first_layer"], s["end_layer"], s["shared_head"]) for s in a["stages"]],
                         [(0, 1, False), (1, 3, True)])


if __name__ == "__main__":
    unittest.main()
