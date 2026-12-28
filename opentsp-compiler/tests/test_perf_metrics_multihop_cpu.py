"""Offline pure-CPU tests for perf_metrics multi-hop/zero-field accounting and _pages integer strictness."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tspc import _pages, machine, perf_metrics as qm


def _write_manifest(td: Path, man: dict, ots_texts: list[str]) -> Path:
    entries = []
    for idx, txt in enumerate(ots_texts):
        p = td / f"chip{idx}.ots"
        p.write_text(txt)
        entry = dict(man["chip"][idx])
        entry["ots"] = p.name
        entries.append(entry)
    doc = dict(man, chip=entries)
    mp = td / "sys.json"
    mp.write_text(json.dumps(doc))
    return mp


def _ots_wrap(*bundles: tuple[int, list[str]]) -> str:
    lines = [".arch opentsp-tsa", ".section text"]
    for cyc, insns in bundles:
        lines.append(f"bundle @cycle={cyc} {{")
        for insn in insns:
            lines.append(f"  {insn}")
        lines.append("}")
    return "\n".join(lines) + "\n"


def _send(port: int, dst_chip: int, word: int = 0) -> str:
    return f"C2C.E.TX[{port}]: send 0x{dst_chip:x}, 0x{port:x}, 0x{word:x}"


def _recv(port: int, src_chip: int, word: int = 0) -> str:
    return f"C2C.E.RX[{port}]: receive 0x{src_chip:x}, 0x{port:x}, 0x{word:x}"


class PerfMetricsMultihopAndPagesTests(unittest.TestCase):
    def test_one_two_three_hop_and_byte_hop_accounting(self):
        mach = machine.load("mini")
        vl = int(mach.vlanes)
        step = int(mach.c2c["link_latency_max"]) + 2
        cases = [
            # (chips, topo, ots, routes, expected_planes, expected_hops, schedule_end, lasts)
            (
                2,
                [[[0, 0], [1, 0]]],
                [
                    _ots_wrap((0, [_send(0, 1)])),
                    _ots_wrap((step, [_recv(0, 0)])),
                ],
                [{"planes": 1, "hops": 1, "path": [0, 1]}],
                1, 1, step + 1, [0, step],
            ),
            (
                3,
                [[[0, 0], [1, 0]], [[1, 1], [2, 1]]],
                [
                    _ots_wrap((0, [_send(0, 1)])),
                    _ots_wrap((step, [_recv(0, 0)]), (step + 1, [_send(1, 2)])),
                    _ots_wrap((2 * step + 1, [_recv(1, 1)])),
                ],
                [{"planes": 1, "hops": 2, "path": [0, 1, 2]}],
                1, 2, 2 * step + 2, [0, step + 1, 2 * step + 1],
            ),
            (
                4,
                [[[0, 0], [1, 0]], [[1, 1], [2, 1]], [[2, 2], [3, 2]]],
                [
                    _ots_wrap((0, [_send(0, 1)])),
                    _ots_wrap((step, [_recv(0, 0)]), (step + 1, [_send(1, 2)])),
                    _ots_wrap((2 * step + 1, [_recv(1, 1)]), (2 * step + 2, [_send(2, 3)])),
                    _ots_wrap((3 * step + 2, [_recv(2, 2)])),
                ],
                [{"planes": 1, "hops": 3, "path": [0, 1, 2, 3]}],
                1, 3, 3 * step + 3, [0, step + 1, 2 * step + 2, 3 * step + 2],
            ),
        ]
        for chips, topo, ots, routes, exp_planes, exp_hops, sched_end, lasts in cases:
            with self.subTest(hops=exp_hops), tempfile.TemporaryDirectory() as td:
                mp = _write_manifest(
                    Path(td),
                    {
                        "machine": {"profile": "mini", "sha256": mach.sha256},
                        "chips": chips,
                        "topology": topo,
                        "timing_table": {"schedule_end": sched_end},
                        "transferred_planes": exp_planes,
                        "plane_hops": exp_hops,
                        "transfer_routes": routes,
                        "chip": [{"last": l} for l in lasts],
                    },
                    ots,
                )
                res = qm.analyze_emitted_deployment(mp)
                self.assertTrue(res["reconciled"])
                self.assertEqual(res["transferred_planes"], exp_planes)
                self.assertEqual(res["plane_hops"], exp_hops)
                self.assertEqual(res["decoded_c2c_sends"], exp_hops)
                self.assertEqual(res["decoded_c2c_receives"], exp_hops)
                self.assertEqual(res["physical_byte_hops"], exp_hops * vl)

    def test_bidirectional_multicast_and_idle_rank(self):
        mach = machine.load("mini")
        vl = int(mach.vlanes)
        step = int(mach.c2c["link_latency_max"]) + 2
        # Bidirectional 0 <-> 1 plus multicast 0 -> 2, plus idle chip 3 (instructions=0, last=0).
        topo = [[[0, 0], [1, 0]], [[0, 1], [2, 1]]]
        ots = [
            _ots_wrap((0, [_send(0, 1), _send(1, 2)]), (step, [_recv(0, 1)])),
            _ots_wrap((0, [_send(0, 0)]), (step, [_recv(0, 0)])),
            _ots_wrap((step, [_recv(1, 0)])),
            ".arch opentsp-tsa\n.section text\n",
        ]
        routes = [
            {"planes": 1, "hops": 1, "path": [0, 1]},
            {"planes": 1, "hops": 1, "path": [0, 2]},
            {"planes": 1, "hops": 1, "path": [1, 0]},
        ]
        with tempfile.TemporaryDirectory() as td:
            mp = _write_manifest(
                Path(td),
                {
                    "machine": {"profile": "mini", "sha256": mach.sha256},
                    "chips": 4,
                    "topology": topo,
                    "timing_table": {"schedule_end": step + 1},
                    "transferred_planes": 3,
                    "plane_hops": 3,
                    "transfer_routes": routes,
                    "chip": [{"last": step}, {"last": step}, {"last": step}, {"last": 0, "instructions": 0}],
                },
                ots,
            )
            res = qm.analyze_emitted_deployment(mp)
            self.assertEqual(res["transferred_planes"], 3)
            self.assertEqual(res["plane_hops"], 3)
            self.assertEqual(res["decoded_c2c_sends"], 3)
            self.assertEqual(res["decoded_c2c_receives"], 3)
            self.assertEqual(res["physical_byte_hops"], 3 * vl)

    def test_forged_traffic_duplicated_routes_explicit_zeros_and_machine_sha(self):
        mach = machine.load("mini")
        step = int(mach.c2c["link_latency_max"]) + 2
        topo_3 = [[[0, 0], [1, 0]], [[1, 1], [2, 1]]]
        ots_3 = [
            _ots_wrap((0, [_send(0, 1)])),
            _ots_wrap((step, [_recv(0, 0)]), (step + 1, [_send(1, 2)])),
            _ots_wrap((2 * step + 1, [_recv(1, 1)])),
        ]
        good = {
            "machine": {"profile": "mini", "sha256": mach.sha256},
            "chips": 3,
            "topology": topo_3,
            "timing_table": {"schedule_end": 2 * step + 2},
            "transferred_planes": 1,
            "plane_hops": 2,
            "transfer_routes": [{"planes": 1, "hops": 2, "path": [0, 1, 2]}],
            "chip": [{"last": 0}, {"last": step + 1}, {"last": 2 * step + 1}],
        }
        mutations = [
            ("explicit_sched_end_zero", {"timing_table": {"schedule_end": 0}}),
            ("explicit_plane_hops_zero", {"plane_hops": 0}),
            ("explicit_transferred_planes_zero", {"transferred_planes": 0}),
            ("transferred_exceeds_hops", {"transferred_planes": 3}),
            ("duplicated_route_metadata", {"transfer_routes": [{"planes": 1, "hops": 2, "path": [0, 1, 2]}] * 2}),
            ("route_hops_mismatch_path", {"transfer_routes": [{"planes": 1, "hops": 1, "path": [0, 1, 2]}]}),
            ("route_self_loop", {"transfer_routes": [{"planes": 1, "hops": 1, "path": [0, 0]}]}),
            ("route_oob_chip", {"transfer_routes": [{"planes": 1, "hops": 1, "path": [0, 9]}]}),
            ("bool_planes", {"transfer_routes": [{"planes": True, "hops": 2, "path": [0, 1, 2]}]}),
            ("neg_hops", {"transfer_routes": [{"planes": 1, "hops": -1}]}),
            ("wrong_machine_sha", {"machine": {"profile": "mini", "sha256": "0" * 64}}),
        ]
        for label, mut in mutations:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                mp = _write_manifest(Path(td), {**good, **mut}, ots_3)
                with self.assertRaises(ValueError):
                    qm.analyze_emitted_deployment(mp)

        # Empty chip list rejected.
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "empty.json"
            mp.write_text(json.dumps({"machine": {"profile": "mini"}, "chips": 0, "chip": []}))
            with self.assertRaises(ValueError):
                qm.analyze_emitted_deployment(mp)

        # Mismatched C2C receives vs sends rejected.
        with tempfile.TemporaryDirectory() as td:
            ots_bad_rx = [
                _ots_wrap((0, [_send(0, 1)])),
                _ots_wrap((step, ["VXM.ADD[0]: nop"]), (step + 1, [_send(1, 2)])),
                _ots_wrap((2 * step + 1, [_recv(1, 1)])),
            ]
            mp = _write_manifest(Path(td), good, ots_bad_rx)
            with self.assertRaises(ValueError):
                qm.analyze_emitted_deployment(mp)

    def test_pages_parse_int_field_strict(self):
        self.assertEqual(_pages._parse_int_field({"addr": 0}, "addr"), 0)
        self.assertEqual(_pages._parse_int_field({"addr": 7}, "addr"), 7)
        for bad in (True, False, 2.9, "2", -1, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _pages._parse_int_field({"addr": bad}, "addr")

    def test_existing_perf_metrics_negative_controls(self):
        killed = qm.verify_q7_controls()
        self.assertGreaterEqual(len(killed), 10)
        self.assertIn("forged_c2c_planes_rejected", killed)


if __name__ == "__main__":
    unittest.main()
