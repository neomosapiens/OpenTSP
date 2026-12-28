"""Focused pure-CPU contract tests for collectives, topology, and _links (no torch/ISS)."""
import json
from pathlib import Path
import tempfile
import unittest

from tspc import _links, collectives, collective_runtime, machine, topology
from tspc.contracts import CompilationError
if __package__:
    from .tspc_layout import native_source_root
else:
    from tspc_layout import native_source_root


def _diamond_relay_manifest():
    topo_rel = [([0, 0], [1, 0]), ([1, 2], [2, 0]), ([1, 1], [3, 0]), ([2, 1], [3, 1]), ([3, 2], [0, 2])]
    dispatch_rel = []
    for plane in range(4):
        c_off = plane * 100
        dispatch_rel += [
            (0, 0 + c_off, "send 0x1, 0x0, E:0"), (1, 10 + c_off, "receive 0x0, 0x0, E:0"),
            (1, 12 + c_off, "send 0x2, 0x2, E:0"), (2, 22 + c_off, "receive 0x1, 0x0, E:0"),
            (1, 30 + c_off, "send 0x3, 0x1, E:0"), (3, 40 + c_off, "receive 0x1, 0x0, E:0"),
            (2, 30 + c_off, "send 0x3, 0x1, E:0"), (3, 40 + c_off, "receive 0x2, 0x1, E:0"),
            (3, 50 + c_off, "send 0x0, 0x2, E:0"), (0, 60 + c_off, "receive 0x3, 0x2, E:0"),
        ]
    mk_chip = lambda args, ops: {
        "args": [{"index": i} for i in args],
        "assembly": "\n".join(f"VXM[0]: {o}.f32" for o in ops),
    }
    return {
        "chips": 4,
        "results": [{"chip": 0}],
        "topology": topo_rel,
        "link_dispatch": dispatch_rel,
        "transfers": 5,
        "transferred_planes": 20,
        "chip": [
            mk_chip([0, 1], ["add", "add"]),
            mk_chip([0], ["mul"]),
            mk_chip([1], ["sub"]),
            mk_chip([], ["sub"]),
        ],
    }


class TopologyCollectiveContractsTest(unittest.TestCase):
    def test_diamond_binding_respects_receive_skew(self):
        # machine.c2c exposes "receive_skew"; relay arrives at 10 + 5 = 15 > tx 12 -> must reject.
        man = _diamond_relay_manifest()
        lim = {"send_skew": 0, "receive_skew": 5, "cycles_per_vector": 1,
               "link_latency_min": 1, "link_latency_max": 1, "rx_depth": 4}
        with self.assertRaises(CompilationError):
            _links.audit_diamond_binding(man, owners=(0, 1, 2, 3, 0), limits=lim)
        # Valid skew=0 passes.
        lim_ok = dict(lim, receive_skew=0)
        res = _links.audit_diamond_binding(man, owners=(0, 1, 2, 3, 0), limits=lim_ok)
        self.assertEqual(res["fan"], [(0, 1), (1, 2)])

    def test_verify_links_credit_depth_and_receive_skew(self):
        topo = [([0, 0], [1, 0])]
        # Two sends back-to-back arriving before first read retires -> peak 2 > rx_depth 1.
        dispatch = [
            (0, 0, "send 0x1, 0x0, E:0"),
            (0, 2, "send 0x1, 0x0, E:0"),
            (1, 10, "receive 0x0, 0x0, E:0"),
            (1, 12, "receive 0x0, 0x0, E:0"),
        ]
        base_lim = {"send_skew": 0, "receive_skew": 0, "cycles_per_vector": 2,
                    "link_latency_min": 5, "link_latency_max": 5, "rx_depth": 2}
        receives, peak = _links.verify_links(["", ""], topo, base_lim, dispatch)
        self.assertEqual(len(receives), 2)
        self.assertEqual(peak, 2)
        with self.assertRaises(CompilationError):
            _links.verify_links(["", ""], topo, dict(base_lim, rx_depth=1), dispatch)
        # receive_skew=-6 pulls first receive to cycle 4 < sent 0 + lmax 5 -> premature receive.
        with self.assertRaises(CompilationError):
            _links.verify_links(["", ""], topo, dict(base_lim, receive_skew=-6), dispatch)

    def test_collectives_describe_rejects_invalid_op_and_mismatched_attrs(self):
        with self.assertRaises(ValueError):
            collectives.describe("unknown_op", (0, 1), 2, 16, "f32")
        for op in ("all_reduce", "all_to_all"):
            with self.subTest(op=op, check="counts"):
                with self.assertRaises(ValueError):
                    collectives.describe(op, (0, 1), 2, 16, "f32", counts=(1, 1))
        for op in ("all_gather", "all_to_all"):
            for kw in ({"kind": "add"}, {"kind": "bogus"}, {"tree": "linear"}, {"tree": "bogus"}):
                with self.subTest(op=op, kw=kw):
                    with self.assertRaises(ValueError):
                        collectives.describe(op, (0, 1), 2, 16, "f32", **kw)
        # Legal zero-shard uneven counts & permuted chips stay accepted.
        attrs, n_in, n_out = collectives.describe("reduce_scatter", (3, 1, 0), 2, 16, "f32",
                                                  kind="max", tree="linear", counts=(0, 2, 0), algorithm="tree")
        self.assertIn("chips [3, 1, 0]", attrs)
        self.assertIn("counts [0, 2, 0]", attrs)
        self.assertEqual((n_in, n_out), (6, 2))

    def test_load_topology_rejects_invalid_chip_and_link_ids(self):
        for label, bad in (
            ("zero_chips", {"chips": 0, "links": []}),
            ("neg_chips", {"chips": -2, "links": []}),
            ("bool_chips", {"chips": True, "links": []}),
            ("neg_link", {"chips": 2, "links": [{"a": [0, -1], "b": [1, 0]}]}),
            ("bool_chip_ep", {"chips": 2, "links": [{"a": [False, 0], "b": [True, 0]}]}),
            ("bool_link_ep", {"chips": 2, "links": [{"a": [0, False], "b": [1, True]}]}),
        ):
            with self.subTest(label=label), tempfile.NamedTemporaryFile("w", suffix=".json") as f:
                json.dump(bad, f)
                f.flush()
                with self.assertRaises(ValueError):
                    topology.load_topology(f.name)
        # Valid generated topologies round-trip cleanly.
        for K in (1, 16, 265):
            t = topology.dragonfly_topology(K, links=16)
            with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
                json.dump(t, f)
                f.flush()
                loaded = topology.load_topology(f.name)
                self.assertEqual(loaded["chips"], K)

    def test_all_profiles_collective_spec_and_multihop_cross_rack(self):
        mdir = native_source_root(Path(__file__).resolve().parent) / "compiler" / "machines"
        ok_profiles = rej_profiles = 0
        for mp in sorted(mdir.glob("*.json")):
            pname = mp.stem
            mc = machine.load(pname)
            if mc.planes_per_hemisphere < 2 or not machine.supports_placement(mc.slices_per_hemisphere):
                with self.assertRaises(ValueError):
                    collective_runtime.CollectiveSpec("all_reduce", (3, 1), 2, "f32", profile=pname)
                rej_profiles += 1
            else:
                spec = collective_runtime.CollectiveSpec("reduce_scatter", (3, 1), 2, "f16", profile=pname,
                                                         counts=(0, 2), kind="max", tree="linear", algorithm="tree")
                ir = spec.to_ir()
                self.assertIn(f"vector<{mc.vlanes}xf16>", ir)
                self.assertIn("chips [3, 1]", ir)
                self.assertIn("counts [0, 2]", ir)
                ok_profiles += 1
        self.assertEqual((ok_profiles, rej_profiles), (24, 6))

        # Multi-hop cross-rack verification on dragonfly_topology(272): route 0 -> 15 -> 271.
        t272 = topology.dragonfly_topology(272, links=16)
        adj = topology._topology_adj(t272)
        path = topology.topology_route_hops(t272, 0, 271, adj=adj, cost_domain="dragonfly_hierarchy")
        self.assertEqual(path, [0, 15, 271])
        # Find exact link IDs for each hop.
        edge_map = {}
        for e in t272["links"]:
            ca, la = e["a"]
            cb, lb = e["b"]
            edge_map[(ca, cb)] = (la, lb)
            edge_map[(cb, ca)] = (lb, la)
        el = []
        dispatch = []
        for idx, (u, v) in enumerate(zip(path, path[1:])):
            lu, lv = edge_map[(u, v)]
            el.append([u, lu, v, lv])
            dispatch.append((u, idx * 10, f"send {hex(v)}, {hex(lu)}, E:0"))
            dispatch.append((v, idx * 10 + 5, f"receive {hex(u)}, {hex(lv)}, E:0"))
        man = {
            "chips": 272,
            "chip": [{"assembly": ""} for _ in range(272)],
            "link_dispatch": dispatch,
            "transfer_routes": [{"path": path, "edge_links": el}],
            "rack_crossings": 1,
            "inter_rack_links": [{
                "from_chip": el[1][0], "from_link": el[1][1],
                "to_chip": el[1][2], "to_link": el[1][3],
                "from_rack": el[1][0] // 256, "to_rack": el[1][2] // 256,
            }],
            "active_compute_chips": [0, 271],
            "relay_chips": [15],
            "racks_used": [0, 1],
        }
        res = _links.verify_cross_rack_manifest(man, t272)
        self.assertEqual(res, {"racks_used": [0, 1], "rack_crossings": 1})
        # Tamper rack_crossings -> rejected.
        bad = dict(man, rack_crossings=0)
        with self.assertRaises(CompilationError):
            _links.verify_cross_rack_manifest(bad, t272)


if __name__ == "__main__":
    unittest.main()
