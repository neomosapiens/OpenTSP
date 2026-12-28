"""Small native collective/profile cases against independent rank/value oracles.

This adds qualification for existing static IR collectives, not a runtime API.
Rank order is permuted, counts include a zero owner, and group size is odd.
"""
import os
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from collective_plan_check import compile_and_iss
from tspc import collectives, machine, topology


class CollectiveSemantics(unittest.TestCase):
    def test_imported_wiring_uses_generic_collective_schedule(self):
        tools = [os.environ[name] for name in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM")]
        self.addCleanup(machine.use, "ref")
        vl = machine.load("mini").vlanes
        # Physical wiring equals the ISS's generated16-chip topology. Reading it
        # from JSON must still exercise the compiler's custom/uniform policy,
        # rather than infer two eight-chip hierarchy nodes from these rank IDs.
        chips = [0, 7, 8, 15]
        vectors = [np.full(vl, np.float32((index - 3) / 8)) for index in range(8)]
        expected = [np.stack(vectors[v::2]).astype(np.float64).sum(axis=0).astype(np.float32)
                    for v in range(2)] * 4
        with tempfile.TemporaryDirectory() as root:
            graph = Path(root) / "topology.json"
            graph.write_text(json.dumps(topology.dragonfly_topology(16)))
            text = collectives.all_reduce(chips, 2, lanes=vl, tree="balanced", algorithm="tree")
            result = compile_and_iss(text, {}, vectors, *tools, str(Path(root) / "collective"),
                                     profile="mini", topology_path=str(graph))
            self.assertEqual(len(result["got"]), len(expected))
            for actual, want in zip(result["got"], expected):
                np.testing.assert_array_equal(actual.view(np.uint32), want.view(np.uint32))

    def test_independent_static_collective_oracles(self):
        tools = [os.environ[name] for name in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM")]
        self.addCleanup(machine.use, "ref")
        with tempfile.TemporaryDirectory() as root:
            for profile in ("mini", "ref"):
                vl = machine.load(profile).vlanes
                # Small exact binary fractions keep this oracle independent of
                # reduction rounding policy while testing signs and rank order.
                for dtype in ("f16", "f32"):
                    dt = np.float16 if dtype == "f16" else np.float32
                    vectors = [(np.arange(vl) % 7 - 3 + rank * 2).astype(dt) / dt(8)
                               for rank in range(9)]
                    chips, counts = [2, 0, 1], [0, 2, 1]
                    sums = [np.stack(vectors[v::3]).astype(np.float64).sum(axis=0).astype(dt)
                            for v in range(3)]
                    maxima = [np.stack(vectors[v::3]).max(axis=0) for v in range(3)]
                    cases = (
                        ("all_reduce", collectives.all_reduce(chips, 3, lanes=vl, dtype=dtype, kind="add", tree="linear", algorithm="tree"),
                         vectors, sums * 3),
                        ("reduce_scatter", collectives.reduce_scatter(chips, 3, lanes=vl, dtype=dtype, kind="max", tree="balanced", counts=counts, algorithm="tree"),
                         vectors, maxima),
                        ("all_gather", collectives.all_gather(chips, 3, lanes=vl, dtype=dtype, counts=counts, algorithm="direct"),
                         vectors[:3], vectors[:3] * 3),
                        ("all_to_all", collectives.all_to_all(chips, 1, lanes=vl, dtype=dtype, algorithm="direct"),
                         vectors, [vectors[src * 3 + dst] for dst in range(3) for src in range(3)]),
                    )
                    for name, text, inputs, expected in cases:
                        with self.subTest(profile=profile, dtype=dtype, collective=name):
                            result = compile_and_iss(text, {}, inputs, *tools,
                                str(Path(root) / profile / dtype / name), profile=profile)
                            self.assertEqual(len(result["got"]), len(expected))
                            for actual, want in zip(result["got"], expected):
                                np.testing.assert_array_equal(actual.view(np.uint8), want.view(np.uint8))


if __name__ == "__main__":
    unittest.main()
