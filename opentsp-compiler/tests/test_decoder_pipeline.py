"""Fault controls for automatic decoder placement and physical step receipts."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.decoder import DecoderSpec, native_plan, replay
from tspc.runtime import Runtime


class DecoderPipeline(unittest.TestCase):
    def test_unsupported_placement_constraints_are_not_ignored(self):
        for bad in (
            {"stages": 1},
            {"owners": (0, 1)},
            {"policy": "host-transfer"},
            {"route": "reference"},
            {"objective": "cycles"},
        ):
            config = DeploymentConfig(**({"stages": 2, "ranks": 2} | bad))
            with self.subTest(bad=bad), self.assertRaises(CompilationError):
                native_plan(config, None, None)
        for slots in (0, 16, 32, 48, 65):
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                DecoderSpec(2, 12, slots, 2, 32)

    def test_placement_and_transport_replay(self):
        with TemporaryDirectory() as temp:
            assembly = Path(temp, "chip.ots")
            assembly.write_text("")
            system = {
                "chips": 2,
                "stage_chips": [1, 0],
                "cuts": [[2, 1], [4, 0]],
                "state_layout": {
                    "tensors": [
                        {"origin": "history", "logical_shape": [2, 10], "placements": [{"chip": 1}]}
                    ]
                },
                "chip": [{"ots": str(assembly)}] * 2,
                "link_dispatch": [[1, 20, "send 0x0, 0x0, E:0"], [0, 40, "receive 0x1, 0x0, W:0"]],
                "topology": [[[1, 0], [0, 0]]],
                "plane_hops": 1,
            }
            args = [("history", [2, 10], "f32", "state")]
            body = [
                "  ^bb0:",
                '    %0 = "tsp_tile.state_load"() <{table = @history}>',
                '    "tsp_tile.state_store"(%0) <{table = @history}>',
                '    %1 = "arith.addf"(%0, %0)',
                '    "func.return"(%1)',
                '  "tsp_tile.resident"() <{arg = 0 : i64, sym_name = "history"}>',
            ]
            limits = dict(link_latency_min=10, link_latency_max=15, rx_depth=2, cycles_per_vector=1)
            trace, receives = replay(system, args, body, limits)
            self.assertEqual(receives, [(0, 40, 0)])
            self.assertEqual(trace["ranks"][0]["writes"], ["history"])
            for patch in (
                {"plane_hops": 2},
                {"stage_chips": [1, 1]},
                {"link_dispatch": []},
                {"cuts": [[1, 1], [4, 0]]},
                {"cuts": [[3, 1], [4, 0]]},
                {"cuts": [[2, 1], [3, 0]]},
            ):
                with self.subTest(patch=patch), self.assertRaises(CompilationError):
                    replay(system | patch, args, body, limits)
            wrong = deepcopy(system)
            wrong["state_layout"]["tensors"][0]["placements"][0]["chip"] = 0
            with self.assertRaises(CompilationError):
                replay(wrong, args, body, limits)

    def test_receive_capture_must_be_rearmed_after_restart_and_match_exactly(self):
        calls = []
        device = NS(
            restart=lambda: calls.append("restart"),
            observe_link_receives=lambda: calls.append("arm"),
            drain_link_receives=lambda c: [(22, 1)] if c else [],
            run=lambda **kw: {"reason": "done"},
            cycles=lambda c: 23,
        )
        rt = Runtime.__new__(Runtime)
        from tspc import machine
        rt.machine = machine.load("mini")
        rt.m = {"expected_receives": [(1, 22, 1)]}
        rt.K, rt.sys, rt.views, rt.results, rt.started = 2, device, [], [], False
        rt.step([], [])
        self.assertEqual(rt.link_receipt["receive_count"], 1)
        for sequence in ([], [(22, 1), (22, 1)], [(21, 1)], [(22, 0)]):
            device.drain_link_receives = lambda c: sequence if c else []
            with self.subTest(sequence=sequence), self.assertRaises(RuntimeError):
                rt.step([], [])
            self.assertIsNone(rt.link_receipt)
            self.assertEqual(calls[-2:], ["restart", "arm"])
