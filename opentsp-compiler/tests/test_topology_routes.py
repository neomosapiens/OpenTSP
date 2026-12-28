"""Custom topology routing cannot infer network hierarchy from chip or port IDs."""
from copy import deepcopy
import unittest

from tspc.topology import _topology_adj, dragonfly_topology, topology_route_hops


def custom_graph():
    return {"chips": 17, "links": [
        {"a": [0, 11], "b": [16, 11]},
        {"a": [0, 0], "b": [1, 0]},
        {"a": [1, 1], "b": [16, 0]},
    ]}


def rename(topo, mapping):
    result = deepcopy(topo)
    for edge in result["links"]:
        for key in ("a", "b"):
            edge[key][0] = mapping.get(edge[key][0], edge[key][0])
    return result


class TopologyRoutes(unittest.TestCase):
    def test_custom_graph_uses_uniform_hop_cost(self):
        graph = custom_graph()
        self.assertEqual(topology_route_hops(graph, 0, 16), [0, 16])
        self.assertEqual(topology_route_hops(graph, 16, 0), [16, 0])
        self.assertEqual(topology_route_hops(graph, 0, 16, adj=_topology_adj(graph)), [0, 16])

    def test_custom_graph_shortest_route_survives_chip_id_permutation(self):
        graph = custom_graph()
        for mapping in ({0: 0, 1: 16, 16: 1}, {0: 8, 1: 0, 16: 7}, {0: 16, 1: 8, 16: 0}):
            with self.subTest(mapping=mapping):
                route = topology_route_hops(graph, 0, 16)
                expected = [mapping[chip] for chip in route]
                found = topology_route_hops(rename(graph, mapping), mapping[0], mapping[16])
                self.assertEqual(found, expected)

    def test_physical_latency_is_not_an_implicit_routing_cost(self):
        graph = custom_graph()
        graph["latency"] = 216
        graph["links"][0]["latency"] = 228
        graph["links"][1]["latency"] = 209
        self.assertEqual(topology_route_hops(graph, 0, 16), [0, 16])

    def test_explicit_dragonfly_policy_preserves_hierarchy_routes(self):
        cases = ((16, 0, 15, [0, 8, 15]), (32, 3, 29, [3, 0, 24, 29]),
                 (272, 0, 256, [0, 256]), (272, 0, 271, [0, 15, 271]),
                 (512, 1, 511, [1, 7, 248, 255, 511]))
        for chips, source, target, expected in cases:
            with self.subTest(chips=chips, source=source, target=target):
                graph = dragonfly_topology(chips)
                self.assertEqual(topology_route_hops(graph, source, target, cost_domain="dragonfly_hierarchy"), expected)

    def test_generated_physical_json_keeps_standard_schema(self):
        for count in (1, 16, 272):
            graph = dragonfly_topology(count)
            self.assertEqual(set(graph), {"chips", "links"})
            self.assertTrue(all(set(edge) == {"a", "b"} for edge in graph["links"]))

    def test_invalid_cost_domain_and_out_of_range_self_routes_reject(self):
        graph = custom_graph()
        with self.assertRaises(ValueError):
            topology_route_hops(graph, 0, 16, cost_domain="device_cycles")
        for index in (-1, 17):
            self.assertEqual(topology_route_hops(graph, index, index), [])
        self.assertEqual(topology_route_hops(graph, 0, 8), [])


if __name__ == "__main__":
    unittest.main()
