"""Focused CPU-only regressions for tspc._chain_dp, tspc.plan, and tspc.search DP exactness.

Uses pure CPU independent full enumeration over tiny generated decoder/MoE cost tables.
Requires no torch, native tools, or ISS simulation.
"""
import dataclasses
from fractions import Fraction
import random
import sys
import unittest

from tspc import machine
from tspc._chain_dp import ChainPrefix, insert_prefix, throughput_frontier
from tspc.plan import Geometry, Tiled, place
from tspc.search import (
    HeadCost,
    LayerCost,
    StagePlanEntry,
    map_physical_chips,
    solve_dp,
    stage_cycles,
    stage_fits,
)


@dataclasses.dataclass(frozen=True)
class _TinyModelSpec:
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


class _TableProvider:
    def __init__(self, layer_types, cfgs_by_lt, head_cands, experts=1, hw=128, hhw=128):
        self.model_dir = "tiny_decoder"
        self.arch_sig = "tiny_decoder_v1"
        self.layers = len(layer_types)
        self.layer_types = tuple(layer_types)
        self.unique_types = tuple(dict.fromkeys(layer_types))
        self.is_moe_model = experts > 1
        self.experts = experts
        self.handoff_width = hw
        self.head_handoff_width = hhw
        self._cfgs = cfgs_by_lt
        self._hc = head_cands

    def valid_layer_configs(self, lt, **kw):
        return list(self._cfgs[lt])

    def valid_head_chips(self, *a, **kw):
        return list(self._hc)


class _TableCache:
    """In-memory LayerCost/HeadCost table implementing CostCache's lookup interface."""

    def __init__(self, lmap, hmap):
        self.lmap = lmap
        self.hmap = hmap
        self.hits = 0
        self.misses = 0

    def price_layer(self, m, lt, tp, wb, *a, ep=1, cp=1, dp=1, template="", **kw):
        self.hits += 1
        return self.lmap.get(
            (lt, ep, tp, cp, dp, template, wb),
            LayerCost(lt, tp, wb, False, ep=ep, cp=cp, dp=dp, template=template),
        )

    def price_head(self, m, hc, wb, *a, **kw):
        self.hits += 1
        return self.hmap.get((hc, wb), HeadCost(hc, 0, wb, False))


def _lc(lt, ep, tp, cyc, w_per=3000, wb=1):
    return LayerCost(
        lt,
        tp,
        wb,
        True,
        chips_per_layer=ep * tp,
        single_cycles=cyc,
        startup_cycles=0,
        body_cycles=cyc,
        weight_words_per_layer=w_per,
        weight_words_base=0,
        state_b0_per_layer=0,
        state_b1_per_layer=0,
        other_b0_per_layer=0,
        other_b0_base=0,
        transient_b1_words=0,
        text_blocks_per_layer=10,
        text_blocks_base=0,
        bank0_cap_words=4096,
        bank0_spill_lim=4096,
        bank1_cap_words=3072,
        text_cap_blocks=45056,
        ep=ep,
    )


def _naive_throughput_frontier(candidates):
    out = []
    for i, a in enumerate(candidates):
        dominated = False
        for j, b in enumerate(candidates):
            if i == j:
                continue
            if (
                b["chips"] <= a["chips"]
                and b["_throughput"] >= a["_throughput"]
                and b["latency"] <= a["latency"]
            ):
                if (b["chips"], -b["_throughput"], b["latency"]) != (
                    a["chips"],
                    -a["_throughput"],
                    a["latency"],
                ) or j < i:
                    dominated = True
                    break
        if not dominated:
            out.append(a)
    return sorted(out, key=lambda c: (c["chips"], -c["_throughput"], c["latency"]))


def _brute_force_solve(prov, lmap, hmap, mcfg, objective, max_chips, rows=1, dp_replicate=False, wb_list=(1,)):
    L = prov.layers
    recv_quads = max(1, (mcfg.slices_per_hemisphere // 4) - 2)
    handoff_chunks = ((prov.handoff_width + mcfg.vlanes - 1) // mcfg.vlanes) * rows
    recv_b1 = (handoff_chunks + recv_quads - 1) // recv_quads
    all_cands = []
    for wb in wb_list:
        for plan_kind in ("explicit", "cutter"):
            fheads = [
                hmap[(hc, wb)]
                for hc in prov._hc
                if (hc, wb) in hmap
                and hmap[(hc, wb)].feasible
                and (hc == 0 if plan_kind == "cutter" else hc > 0)
            ]
            if not fheads:
                continue

            def dfs(a, seq):
                if a == L:
                    for hc in fheads:
                        s_copy = [dataclasses.replace(x) for x in seq] + [
                            StagePlanEntry(
                                L,
                                L,
                                max(1, hc.chips),
                                hc.actual_chips,
                                "cutter" if hc.chips == 0 else "explicit",
                                wb,
                                hc.cycles,
                                {"chips": hc.actual_chips},
                                is_head=True,
                            )
                        ]
                        tot_c = map_physical_chips(
                            s_copy, prov.handoff_width, mcfg, head_hidden=prov.head_handoff_width
                        )
                        if tot_c <= max_chips:
                            lat = sum(s.cycles + s.handoff_from_prev for s in s_copy)
                            bot = max(s.cycles for s in s_copy)
                            dp_mult = (max_chips // tot_c) if (dp_replicate and objective == "throughput") else 1
                            all_cands.append(
                                {
                                    "chips": tot_c,
                                    "latency": lat,
                                    "bottleneck": bot,
                                    "_throughput": Fraction(dp_mult * rows, max(1, bot)),
                                    "stages": s_copy,
                                }
                            )
                    if seq and seq[-1].mode == "explicit" and seq[-1].ep == 1 and seq[-1].cp == 1 and seq[-1].dp == 1:
                        last = seq[-1]
                        shc = hmap.get((last.tp, wb))
                        if shc and shc.feasible:
                            cnts = {}
                            for i in range(last.first_layer, last.end_layer):
                                lt = prov.layer_types[i]
                                cnts[lt] = cnts.get(lt, 0) + 1
                            ok, _ = stage_fits(cnts, last.tp, wb, lmap, head_cost=shc, ep=last.ep)
                            if ok:
                                s_copy = [dataclasses.replace(x) for x in seq]
                                s_copy[-1].cycles = stage_cycles(cnts, last.tp, wb, lmap, head_cost=shc, ep=last.ep)
                                s_copy[-1].shared_head = True
                                tot_c = map_physical_chips(
                                    s_copy, prov.handoff_width, mcfg, head_hidden=prov.head_handoff_width
                                )
                                if tot_c <= max_chips:
                                    lat = sum(s.cycles + s.handoff_from_prev for s in s_copy)
                                    bot = max(s.cycles for s in s_copy)
                                    dp_mult = (
                                        (max_chips // tot_c) if (dp_replicate and objective == "throughput") else 1
                                    )
                                    all_cands.append(
                                        {
                                            "chips": tot_c,
                                            "latency": lat,
                                            "bottleneck": bot,
                                            "_throughput": Fraction(dp_mult * rows, max(1, bot)),
                                            "stages": s_copy,
                                        }
                                    )
                    return

                for b in range(a + 1, L + 1):
                    cnts = {}
                    for i in range(a, b):
                        lt = prov.layer_types[i]
                        cnts[lt] = cnts.get(lt, 0) + 1
                    cfgs = sorted({cfg for lt in cnts for cfg in prov._cfgs[lt]})
                    for ep, tp, cp, dp_v, tpl in cfgs:
                        if not all(
                            (lt, ep, tp, cp, dp_v, tpl, wb) in lmap and lmap[(lt, ep, tp, cp, dp_v, tpl, wb)].feasible
                            for lt in cnts
                        ):
                            continue
                        ok, st = stage_fits(
                            cnts,
                            tp,
                            wb,
                            lmap,
                            ep=ep,
                            receive_b1_words=0 if a == 0 else recv_b1,
                            cp=cp,
                            dp=dp_v,
                            template=tpl,
                        )
                        if not ok:
                            continue
                        if plan_kind == "explicit" and st["mode"] != "explicit":
                            continue
                        if plan_kind == "cutter" and (ep != 1 or tp != 1 or cp != 1 or dp_v != 1):
                            continue
                        cyc = stage_cycles(cnts, tp, wb, lmap, ep=ep, cp=cp, dp=dp_v, template=tpl)
                        seg = StagePlanEntry(
                            a,
                            b,
                            tp,
                            st["chips"],
                            "explicit" if plan_kind == "explicit" else "cutter",
                            wb,
                            cyc,
                            st,
                            ep=ep,
                            cp=cp,
                            dp=dp_v,
                            template=tpl,
                        )
                        dfs(b, seq + [seg])

            dfs(0, [])
    if not all_cands:
        return None
    if objective == "latency":
        sc = sorted(all_cands, key=lambda x: (x["chips"], x["latency"], x["bottleneck"]))
        pareto, bl = [], 10**18
        for c in sc:
            if c["latency"] < bl:
                pareto.append(c)
                bl = c["latency"]
        best = min(pareto, key=lambda x: (x["latency"], x["chips"]))
    else:
        pareto = _naive_throughput_frontier(all_cands)
        best = max(pareto, key=lambda x: (x["_throughput"], -x["latency"], -x["chips"]))
    return best, pareto


class SearchDpExactnessTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook

        def capture(args):
            self._unraisables.append(repr(args.exc_value))

        sys.unraisablehook = capture

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_chain_dp_exact_fraction_frontier_and_insert_prefix(self):
        self.assertEqual(throughput_frontier([]), [])
        f1 = Fraction(1, 10**18)
        f2 = Fraction(1, 10**18 + 1)
        self.assertEqual(float(f1), float(f2))
        self.assertGreater(f1, f2)
        cands = [
            {"id": "a", "chips": 2, "_throughput": f2, "latency": 10},
            {"id": "b", "chips": 2, "_throughput": f1, "latency": 10},
            {"id": "c", "chips": 2, "_throughput": f1, "latency": 9},
            {"id": "d", "chips": 3, "_throughput": f1, "latency": 8},
            {"id": "e", "chips": 1, "_throughput": f2, "latency": 100},
            {"id": "f", "chips": 4, "_throughput": f1, "latency": 8},
            {"id": "g", "chips": 2, "_throughput": Fraction(0, 1), "latency": 1},
        ]
        got = throughput_frontier(cands)
        want = _naive_throughput_frontier(cands)
        self.assertEqual([c["id"] for c in got], [c["id"] for c in want])

        front = {}
        for lat, bot in ((10, 5), (12, 4), (10, 5), (9, 6), (8, 5)):
            insert_prefix(front, "k", ChainPrefix(2, lat, bot))
        self.assertEqual([(p.latency, p.bottleneck) for p in front["k"]], [(12, 4), (8, 5)])

        front_lo = {}
        for lat, bot in ((10, 5), (10, 4), (10, 6), (9, 99)):
            insert_prefix(front_lo, "k", ChainPrefix(2, lat, bot), latency_only=True)
        self.assertEqual([(p.latency, p.bottleneck) for p in front_lo["k"]], [(9, 99)])

    def test_plan_geometry_and_capacity_bounds(self):
        mcfg = machine.load("ref")
        cfg_ref = {
            "sram": {"slices": 88, "words_per_slice": 8192},
            "geometry": {"superlanes": mcfg.vlanes // 16},
        }
        geo = Geometry.from_profile(cfg_ref)
        self.assertEqual(geo.vlanes, mcfg.vlanes)
        self.assertGreater(geo.usable, 0)
        p = place(_TinyModelSpec(layers=4), geo=geo, lay=Tiled(128, 1), pool_slots=64)
        self.assertEqual([l for c in p.chips if c.role == "layers" for l in c.layers], [0, 1, 2, 3])
        self.assertTrue(all(max(c.load.values()) <= p.usable_words_per_slice for c in p.chips))
        with self.assertRaises(ValueError):
            place(_TinyModelSpec(), max_layers_per_chip=0)
        with self.assertRaises(ValueError):
            place(_TinyModelSpec(layers=4), max_chips=1)

    def test_dp_multinode_tail_does_not_prune_single_node_tail_stage(self):
        mcfg = machine.load("ref")
        ho_cross_2 = map_physical_chips(
            [
                StagePlanEntry(0, 1, 8, 8, "explicit", 1, 10, {"chips": 8}),
                StagePlanEntry(1, 2, 2, 2, "explicit", 1, 10, {"chips": 2}),
            ],
            128,
            mcfg,
        )
        self.assertEqual(ho_cross_2, 10)
        s_tmp = [
            StagePlanEntry(0, 1, 8, 8, "explicit", 1, 10, {"chips": 8}),
            StagePlanEntry(1, 2, 2, 2, "explicit", 1, 10, {"chips": 2}),
        ]
        map_physical_chips(s_tmp, 128, mcfg)
        ho_l0_l1 = s_tmp[1].handoff_from_prev
        pB_lat = 10 + ho_l0_l1 + 100
        pA_lat = pB_lat - 5
        prov = _TableProvider(
            ("a", "b", "c"),
            {"a": [(5, 2, 1, 1, ""), (1, 8, 1, 1, "")], "b": [(5, 2, 1, 1, ""), (1, 2, 1, 1, "")], "c": [(1, 4, 1, 1, "")]},
            [1],
            experts=5,
        )
        lmap = {
            ("a", 5, 2, 1, 1, "", 1): _lc("a", 5, 2, pA_lat // 2, w_per=1800),
            ("b", 5, 2, 1, 1, "", 1): _lc("b", 5, 2, pA_lat - pA_lat // 2, w_per=1800),
            ("a", 1, 8, 1, 1, "", 1): _lc("a", 1, 8, 10, w_per=3000),
            ("b", 1, 2, 1, 1, "", 1): _lc("b", 1, 2, 100, w_per=3000),
            ("c", 1, 4, 1, 1, "", 1): _lc("c", 1, 4, 50, w_per=3000),
        }
        hmap = {(1, 1): HeadCost(1, 1, 1, True, cycles=20, weight_words=100, text_blocks=10)}
        bf_best, _ = _brute_force_solve(prov, lmap, hmap, mcfg, "latency", 32)
        _, ana = solve_dp(
            prov, _TableCache(lmap, hmap), profile="ref", objective="latency", max_chips=32, slots=16, rows=1, weight_banks=1
        )
        self.assertEqual((ana["predicted_cycles"], ana["chips"]), (bf_best["latency"], bf_best["chips"]))

    def test_dp_multinode_tail_does_not_prune_single_node_tail_head(self):
        mcfg = machine.load("ref")
        s_tmp = [
            StagePlanEntry(0, 1, 8, 8, "explicit", 1, 10, {"chips": 8}),
            StagePlanEntry(1, 2, 2, 2, "explicit", 1, 10, {"chips": 2}),
        ]
        map_physical_chips(s_tmp, 128, mcfg)
        ho_l0_l1 = s_tmp[1].handoff_from_prev
        pB_lat = 10 + ho_l0_l1 + 100
        pA_lat = pB_lat - 5
        prov = _TableProvider(
            ("a", "b"),
            {"a": [(5, 2, 1, 1, ""), (1, 8, 1, 1, "")], "b": [(5, 2, 1, 1, ""), (1, 2, 1, 1, "")]},
            [4],
            experts=5,
        )
        lmap = {
            ("a", 5, 2, 1, 1, "", 1): _lc("a", 5, 2, pA_lat // 2, w_per=1800),
            ("b", 5, 2, 1, 1, "", 1): _lc("b", 5, 2, pA_lat - pA_lat // 2, w_per=1800),
            ("a", 1, 8, 1, 1, "", 1): _lc("a", 1, 8, 10, w_per=3000),
            ("b", 1, 2, 1, 1, "", 1): _lc("b", 1, 2, 100, w_per=3000),
        }
        hmap = {(4, 1): HeadCost(4, 4, 1, True, cycles=20, weight_words=100, text_blocks=10)}
        bf_best, _ = _brute_force_solve(prov, lmap, hmap, mcfg, "latency", 32)
        _, ana = solve_dp(
            prov, _TableCache(lmap, hmap), profile="ref", objective="latency", max_chips=32, slots=16, rows=1, weight_banks=1
        )
        self.assertEqual((ana["predicted_cycles"], ana["chips"]), (bf_best["latency"], bf_best["chips"]))

    def test_solve_dp_matches_brute_force_enumeration(self):
        mcfg = machine.load("ref")
        rng = random.Random(2026)
        pool = [(1, 1, 1, 1, ""), (1, 2, 1, 1, ""), (1, 4, 1, 1, ""), (1, 8, 1, 1, ""), (5, 2, 1, 1, "")]
        for trial in range(25):
            L = rng.choice((2, 3, 4))
            lts = [rng.choice(("a", "b")) for _ in range(L)]
            uniq = sorted(set(lts))
            cfgs_by_lt = {lt: rng.sample(pool, rng.randint(2, len(pool))) for lt in uniq}
            lmap, hmap = {}, {}
            for wb in (1, 2):
                for lt in uniq:
                    for ep, tp, cp, dp_v, tpl in cfgs_by_lt[lt]:
                        body = rng.randint(10, 300)
                        start = rng.randint(0, 50)
                        lmap[(lt, ep, tp, cp, dp_v, tpl, wb)] = LayerCost(
                            lt, tp, wb, True, chips_per_layer=ep * tp,
                            single_cycles=body + start, startup_cycles=start, body_cycles=body,
                            weight_words_per_layer=rng.randint(800, 3000),
                            state_b0_per_layer=rng.randint(0, 300), state_b1_per_layer=rng.randint(0, 300),
                            other_b0_per_layer=rng.randint(0, 200), transient_b1_words=rng.randint(0, 200),
                            text_blocks_per_layer=rng.randint(10, 500),
                            bank0_cap_words=4096, bank0_spill_lim=3840, bank1_cap_words=3072,
                            text_cap_blocks=45056, ep=ep,
                        )
                for hc in (1, 2, 4):
                    hmap[(hc, wb)] = HeadCost(
                        hc, hc, wb, True, cycles=rng.randint(10, 100),
                        weight_words=rng.randint(100, 1500), text_blocks=100,
                    )
            prov = _TableProvider(lts, cfgs_by_lt, [1, 2, 4], experts=5)
            max_chips = rng.choice((16, 24, 32))
            wb_mode = rng.choice(("1", "2", "auto"))
            wb_list = (1, 2) if wb_mode == "auto" else (int(wb_mode),)
            for obj, dpr in (("latency", False), ("throughput", False), ("throughput", True)):
                with self.subTest(trial=trial, obj=obj, dpr=dpr, wb=wb_mode, max_chips=max_chips):
                    bf = _brute_force_solve(prov, lmap, hmap, mcfg, obj, max_chips, dp_replicate=dpr, wb_list=wb_list)
                    if bf is None:
                        continue
                    bf_best, bf_par = bf
                    _, ana = solve_dp(
                        prov, _TableCache(lmap, hmap), profile="ref", objective=obj,
                        max_chips=max_chips, slots=16, rows=1, parallel="auto",
                        weight_banks=wb_mode, dp_replicate=dpr,
                    )
                    if obj == "latency":
                        self.assertEqual((ana["predicted_cycles"], ana["chips"]), (bf_best["latency"], bf_best["chips"]))
                    else:
                        dp_mult = (max_chips // ana["chips"]) if dpr else 1
                        self.assertEqual(
                            (Fraction(dp_mult, max(1, ana["bottleneck_cycles"])), -ana["predicted_cycles"], -ana["chips"]),
                            (bf_best["_throughput"], -bf_best["latency"], -bf_best["chips"]),
                        )
                    self.assertEqual(
                        [(p["chips"], p["latency_cycles"], p["bottleneck_cycles"]) for p in ana["pareto"]],
                        [(p["chips"], p["latency"], p["bottleneck"]) for p in bf_par],
                    )


if __name__ == "__main__":
    unittest.main()
