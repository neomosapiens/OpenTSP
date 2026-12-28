"""Realization failures feed back into search; small graphs use an exhaustive oracle."""
import itertools
import random
from types import ModuleType
import sys
import unittest
from unittest.mock import patch


class Provider:
    model_dir, layers, experts = 'independent_chain', 2, 1
    is_moe_model = False
    unique_types, layer_types = ['a', 'b'], ['a', 'b']
    handoff_width = head_handoff_width = 32
    def valid_layer_configs(self, *_args, **_kw):
        return [(1, tp, 1, 1, '') for tp in (1, 2)]
    def valid_head_chips(self, *_args, **_kw):
        return [1, 2]


class Costs:
    hits = misses = 0
    def price_layer(self, _model, layer, tp, banks, *_args, **_kwargs):
        from tspc.search import LayerCost
        cycles = {('a', 1): 10, ('a', 2): 1, ('b', 1): 20, ('b', 2): 1}[layer, tp]
        return LayerCost(layer, tp, banks, True, chips_per_layer=tp,
                         body_cycles=cycles, single_cycles=cycles, weight_words_per_layer=3000)
    def price_head(self, _model, chips, banks, *_args, **_kwargs):
        from tspc.search import HeadCost
        return HeadCost(chips, chips, banks, True, cycles=1 if chips == 1 else 100)


class SearchOracle(unittest.TestCase):
    def test_throughput_selection_does_not_round_away_real_improvements(self):
        from tspc import search
        class OneLayer(Provider):
            layers, unique_types, layer_types = 1, ['a'], ['a']
        class LargeCycleCosts(Costs):
            def price_layer(self, _model, lt, tp, wb, *_a, **_kw):
                return search.LayerCost(lt, tp, wb, True, chips_per_layer=tp,
                    body_cycles=1_000_001 if tp == 1 else 1_000_000, weight_words_per_layer=3000)
            def price_head(self, _model, tp, wb, *_a, **_kw):
                return search.HeadCost(tp, tp, wb, True, cycles=1)
        _, analysis = search.solve_dp(OneLayer(), LargeCycleCosts(), objective='throughput',
            max_chips=8, slots=32, tp_max=2, weight_banks='1', parallel='tp+pp')
        self.assertEqual(analysis['bottleneck_cycles'], 1_000_000)

    def test_seeded_small_graphs_match_exhaustive_latency_and_throughput_frontiers(self):
        from tspc import machine, search
        class ThreeLayers(Provider):
            layers = 3
            unique_types = layer_types = ['a', 'b', 'c']
        rng = random.Random(845)
        handoff = search.handoff_cycles(32, machine.load('ref'), True, 1)
        for trial in range(100):
            table = {(lt, tp): rng.randrange(1, 45)
                     for lt, tp in itertools.product(ThreeLayers.layer_types, (1, 2))}
            heads = {tp: rng.randrange(1, 75) for tp in (1, 2)}
            class TrialCosts(Costs):
                def price_layer(self, _model, lt, tp, wb, *_args, **_kw):
                    return search.LayerCost(lt, tp, wb, True, chips_per_layer=tp,
                        body_cycles=table[lt, tp], single_cycles=table[lt, tp], weight_words_per_layer=3000)
                def price_head(self, _model, tp, wb, *_args, **_kw):
                    return search.HeadCost(tp, tp, wb, True, cycles=heads[tp])
            candidates = []
            for tps in itertools.product((1, 2), repeat=3):
                costs = [table[lt, tp] for lt, tp in zip(ThreeLayers.layer_types, tps)]
                for head in (1, 2):
                    candidates.append((sum(costs)+heads[head]+3*handoff,
                                       max(costs+[heads[head]]), sum(tps)+head))
                    if head == tps[-1]:
                        candidates.append((sum(costs)+heads[head]+2*handoff,
                                           max(costs[:-1]+[costs[-1]+heads[head]]), sum(tps)))
            for objective in ('latency', 'throughput'):
                with self.subTest(trial=trial, objective=objective):
                    _, analysis = search.solve_dp(ThreeLayers(), TrialCosts(), objective=objective,
                        max_chips=8, slots=32, tp_max=2, weight_banks='1', parallel='tp+pp')
                    key = ((lambda c: (c[0], c[2])) if objective == 'latency'
                           else (lambda c: (c[1], c[0], c[2])))
                    self.assertEqual(key((analysis['predicted_cycles'], analysis['bottleneck_cycles'],
                                          analysis['chips'])), key(min(candidates, key=key)))

    def test_head_only_provider_has_no_terminal_layer_mesh(self):
        from tspc import search
        class HeadOnly(Provider):
            layers, unique_types, layer_types = 0, [], []
        plan, analysis = search.solve_dp(HeadOnly(), Costs(), max_chips=8, slots=32,
                                         tp_max=2, weight_banks='1', parallel='tp+pp')
        self.assertEqual(analysis['predicted_cycles'], 1)
        self.assertEqual(plan['stages'][0]['template'], 'head')

    def test_head_fusion_keeps_a_more_expensive_prefix_with_a_better_last_mesh(self):
        from tspc import machine, search
        handoff = search.handoff_cycles(32, machine.load('ref'), True, 1)
        brute = []
        for atp, btp in itertools.product((1, 2), repeat=2):
            a = 10 if atp == 1 else 1
            b = 20 if btp == 1 else 1
            for head in (1, 2):
                h = 1 if head == 1 else 100
                brute.append((a+b+h+2*handoff, atp+btp+head))
                if head == btp:
                    brute.append((a+b+h+handoff, atp+btp))
        expected = min(brute)
        _, analysis = search.solve_dp(Provider(), Costs(), max_chips=8, slots=32,
                                      tp_max=2, weight_banks='1', parallel='tp+pp')
        self.assertEqual((analysis['predicted_cycles'], analysis['chips']), expected)
        self.assertEqual([s['tp'] for s in analysis['stages']], [2, 1])


class RealizationFeedback(unittest.TestCase):
    def test_failed_stage_is_excluded_and_a_second_candidate_is_realized(self):
        from tspc.compilation import StageCompilationError, stage_key
        from tspc.realize import solve_realized_plan
        search = ModuleType('tspc.search')
        rejected = stage_key(first_layer=0, end_layer=2, tp=1)
        calls = []
        def solve(*_args, excluded_stages=(), **_kw):
            calls.append(set(excluded_stages))
            return {'version': 1, 'candidate': len(calls)}, {
                'predicted_cycles': 120, 'evidence': 'estimated',
                'stages': [{'stage_cycles': 30}, {'stage_cycles': 30}]}
        search.solve_dp = solve
        def realize(_provider, plan, *_args, **_kw):
            if plan['candidate'] == 1:
                raise StageCompilationError(0, rejected, RuntimeError('SRAM exhausted'))
            return {'schedule_end': 63, 'evidence': 'native_stage_schedules'}
        with patch.dict(sys.modules, {'tspc.search': search}), patch(
                'tspc.realize.verify_selected_plan_cost_only', realize):
            plan, analysis = solve_realized_plan(object(), object(), 'opt', 'sched')
        self.assertEqual(calls, [set(), {rejected}])
        self.assertEqual(plan['candidate'], 2)
        self.assertEqual(analysis['selected_realization']['schedule_end'], 63)
        self.assertEqual(len(analysis['realization_rejections']), 1)
        self.assertEqual(analysis['evidence'], 'native_stage_schedules')
        self.assertEqual(analysis['predicted_cycles'], 120)
        self.assertAlmostEqual(analysis['selected_realization']['stage_estimate_relative_error'], 3/63)

    def test_feedback_prunes_the_actual_dynamic_program_then_finds_an_alternative(self):
        from tspc.compilation import StageCompilationError, plan_stage_key
        from tspc.realize import solve_realized_plan
        calls = []
        def realize(_provider, plan, *_args, **_kw):
            calls.append(plan)
            if len(calls) == 1:
                raise StageCompilationError(0, plan_stage_key(plan, plan['stages'][0], 2),
                                            RuntimeError('native stage exceeds SRAM'))
            return {'schedule_end': 350, 'evidence': 'native_stage_schedules'}
        with patch('tspc.realize.verify_selected_plan_cost_only', realize):
            _, analysis = solve_realized_plan(Provider(), Costs(), 'opt', 'sched', solve_options={
                'max_chips': 8, 'slots': 32, 'tp_max': 2, 'weight_banks': '1', 'parallel': 'tp+pp'})
        self.assertEqual(analysis['realization_attempts'], 2)
        self.assertEqual(calls[0]['meshes'][0]['axes'], [{'name': 'tp', 'size': 2}])
        self.assertEqual(calls[1]['meshes'][0]['axes'], [{'name': 'tp', 'size': 1}])

    def test_repeated_candidate_and_unrelated_failures_do_not_loop_or_publish(self):
        from tspc.compilation import StageCompilationError, stage_key
        from tspc.realize import solve_realized_plan
        search = ModuleType('tspc.search')
        search.solve_dp = lambda *_args, **_kw: ({'version': 1}, {})
        failure = StageCompilationError(0, stage_key(first_layer=0, end_layer=2), RuntimeError('native failed'))
        with patch.dict(sys.modules, {'tspc.search': search}), patch(
                'tspc.realize.verify_selected_plan_cost_only', side_effect=failure) as compile_stage:
            with self.assertRaisesRegex(RuntimeError, 'repeated|progress'):
                solve_realized_plan(object(), object(), 'opt', 'sched')
            self.assertEqual(compile_stage.call_count, 1)
        with patch.dict(sys.modules, {'tspc.search': search}), patch(
                'tspc.realize.verify_selected_plan_cost_only', side_effect=FileNotFoundError('tool missing')):
            with self.assertRaises(FileNotFoundError):
                solve_realized_plan(object(), object(), 'opt', 'sched')


if __name__ == '__main__':
    unittest.main()
