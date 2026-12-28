#!/usr/bin/env python3
"""Regression tests for repeat-build canonical artifact digest & verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import compiler_perf_comparison_check as q  # noqa: E402
from tspc.artifact_cache import artifact_key  # noqa: E402


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _seal(data: dict) -> str:
    raw = json.dumps(
        {k: v for k, v in data.items() if k != "contract_sha256"},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return _sha(raw)


def _write_candidate_tree(
    root: Path,
    *,
    rand_dir: str = "artifacts-aaaa1111",
    ots_bytes: bytes = b"OTS-PAYLOAD-V1",
    l0_bytes: bytes = b"module { func.func @main() { return } }\n",
    ots_ref: str = "stage.chip0.ots",
    timing_override: dict | None = None,
    stage_last: int = 316,
    model_id: str = "tensor_program",
    reverse_write: bool = False,
) -> Path:
    tdir = root / rand_dir / "tmpl_0"
    tdir.mkdir(parents=True, exist_ok=True)
    timing = {
        "dense_queues": 0,
        "fetch_gap": 0,
        "page_cut_s": 0.011,
        "page_plan_s": 0.002,
        "parse_s": 0.001,
        "peak_rss_kb": 12345,
        "rounds": 1,
        "schedule_s": 0.003,
        "spreads": 0,
        "total_s": 0.017,
    }
    if timing_override:
        timing.update(timing_override)

    stage = {
        "version": 1,
        "chip": [{"ots": ots_ref, "last": stage_last, "instructions": 12}],
        "timing": timing,
        "state_layout": {"tensors": []},
    }
    entries = [
        (tdir / "stage.chip0.ots", ots_bytes),
        (tdir / "stage.chip1.ots", ots_bytes + b"-1"),
        (tdir / "stage.l0.mlir", l0_bytes),
        (tdir / "stage.l1.mlir", b"l1"),
        (tdir / "stage_plan.json", json.dumps({"rows": 1, "version": 1}).encode()),
        (tdir / "stage.json", json.dumps(stage).encode()),
        (root / rand_dir / "topology.json", json.dumps({"chips": 1, "links": []}).encode()),
        (root / rand_dir / "plan.json", json.dumps({"profile": "mini"}).encode()),
    ]
    if reverse_write:
        entries = list(reversed(entries))
    for path, data in entries:
        path.write_bytes(data)

    art_rels = [
        f"{rand_dir}/tmpl_0/stage.chip0.ots",
        f"{rand_dir}/tmpl_0/stage.json",
        f"{rand_dir}/tmpl_0/stage.l1.mlir",
        f"{rand_dir}/tmpl_0/stage_plan.json",
        f"{rand_dir}/topology.json",
    ]
    dep = {
        "version": 1,
        "model_id": model_id,
        "profile": "mini",
        "execution_kind": "tensor",
        "topology": f"{rand_dir}/topology.json",
        "artifacts": {rel: _sha((root / rel).read_bytes()) for rel in art_rels},
        "templates": {
            "t0": {
                "tmpl_id": 0,
                "sha256": _sha(l0_bytes),
                "system_manifest": f"{rand_dir}/tmpl_0/stage.json",
                "l1_mlir": f"{rand_dir}/tmpl_0/stage.l1.mlir",
                "stage_plan": f"{rand_dir}/tmpl_0/stage_plan.json",
            }
        },
        "stages": [{"stage_id": 0, "tmpl_key": "t0"}],
    }
    (root / "deployment.json").write_text(json.dumps(dep, indent=2))
    return root


def _write_incumbent_graph_tree(
    root: Path,
    *,
    graph_dir: str = "graph-gggg1111",
    art_dir: str = "artifacts-nnnn1111",
    node_name: str = "node-0",
    ots_bytes: bytes = b"NODE-OTS-V1",
    source_bytes: bytes = b"module @src {}\n",
    normalized_bytes: bytes = b"module @norm {}\n",
    timing_s: float = 0.01,
    output_names: list[str] | None = None,
) -> Path:
    gdir = root / graph_dir
    ndir = gdir / node_name
    _write_candidate_tree(
        ndir,
        rand_dir=art_dir,
        ots_bytes=ots_bytes,
        timing_override={"parse_s": timing_s, "total_s": timing_s + 0.01},
    )
    node_src = ndir / "source.mlir"
    node_src.write_bytes(b"module @k0 {}\n")
    (gdir / "topology.json").write_text(json.dumps({"chips": 1, "links": []}))
    (gdir / "source.mlir").write_bytes(source_bytes)
    (gdir / "normalized.mlir").write_bytes(normalized_bytes)

    node_dep_rel = f"{graph_dir}/{node_name}/deployment.json"
    node_src_rel = f"{graph_dir}/{node_name}/source.mlir"
    topo_rel = f"{graph_dir}/topology.json"
    src_rel = f"{graph_dir}/source.mlir"
    norm_rel = f"{graph_dir}/normalized.mlir"
    exec_rel = f"{graph_dir}/execution.json"

    artifacts = {
        node_dep_rel: _sha((root / node_dep_rel).read_bytes()),
        node_src_rel: _sha((root / node_src_rel).read_bytes()),
        topo_rel: _sha((root / topo_rel).read_bytes()),
        src_rel: _sha((root / src_rel).read_bytes()),
        norm_rel: _sha((root / norm_rel).read_bytes()),
    }
    dep = {
        "version": 1,
        "execution_kind": "tensor_graph",
        "profile": "mini",
        "source_sha256": _sha(source_bytes),
        "normalized_sha256": _sha(normalized_bytes),
        "arguments": [{"id": "arg:0", "name": "x", "role": "runtime"}],
        "output_names": output_names if output_names is not None else ["y"],
        "output_specs": [{"shape": [3], "dtype": "f32"}],
        "outputs": ["node:0:0"],
        "index_outputs": [],
        "nodes": [
            {
                "id": 0,
                "op": "stablehlo.transpose",
                "inputs": ["arg:0"],
                "outputs": ["node:0:0"],
                "deployment": node_dep_rel,
                "source": node_src_rel,
            }
        ],
        "source": src_rel,
        "normalized": norm_rel,
        "topology": topo_rel,
        "execution_record": exec_rel,
        "artifacts": artifacts,
    }
    abi = artifact_key({
        k: dep[k] for k in (
            "source_sha256", "normalized_sha256", "arguments",
            "output_names", "output_specs", "outputs", "nodes", "index_outputs",
        )
    })
    ex = {"abi": abi, "kernels": [[artifacts[node_src_rel], artifacts[node_dep_rel]]]}
    (root / exec_rel).write_text(json.dumps(ex, sort_keys=True))
    dep["artifacts"][exec_rel] = _sha((root / exec_rel).read_bytes())
    dep["contract_sha256"] = _seal(dep)
    (root / "deployment.json").write_text(json.dumps(dep, indent=2))
    return root


class TestPerfRepeatDigest(unittest.TestCase):
    def test_pure_renaming_and_timing_jitter_and_reorder_match(self):
        with tempfile.TemporaryDirectory() as d0, tempfile.TemporaryDirectory() as d1:
            _write_candidate_tree(
                Path(d0), rand_dir="artifacts-aaaa1111", timing_override={"total_s": 0.01, "peak_rss_kb": 100}
            )
            _write_candidate_tree(
                Path(d1), rand_dir="artifacts-zzzz9999", timing_override={"total_s": 9.99, "peak_rss_kb": 999},
                reverse_write=True,
            )
            self.assertEqual(q._artifact_sha256(Path(d0)), q._artifact_sha256(Path(d1)))

        with tempfile.TemporaryDirectory() as g0, tempfile.TemporaryDirectory() as g1:
            _write_incumbent_graph_tree(Path(g0), graph_dir="graph-aaaa1111", art_dir="artifacts-bbbb2222", timing_s=0.01)
            _write_incumbent_graph_tree(Path(g1), graph_dir="graph-xxxx9999", art_dir="artifacts-yyyy8888", timing_s=1.23)
            self.assertEqual(q._artifact_sha256(Path(g0)), q._artifact_sha256(Path(g1)))

    def test_single_arithmetic_state_and_metadata_changes_differ(self):
        with tempfile.TemporaryDirectory() as base:
            _write_candidate_tree(Path(base))
            base_h = q._artifact_sha256(Path(base))

        cases = [
            ("ots_bytes", {"ots_bytes": b"OTS-PAYLOAD-V2"}),
            ("l0_mlir_bytes", {"l0_bytes": b"module { func.func @main() { /* diff */ return } }\n"}),
            ("ots_ref_field", {"ots_ref": "stage.chip1.ots"}),
            ("stage_last", {"stage_last": 317}),
            ("timing_rounds", {"timing_override": {"rounds": 2}}),
            ("model_id", {"model_id": "other_program"}),
        ]
        for label, kwargs in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                _write_candidate_tree(Path(td), **kwargs)
                self.assertNotEqual(base_h, q._artifact_sha256(Path(td)), label)

    def test_meaningful_node_name_preserved(self):
        with tempfile.TemporaryDirectory() as g0, tempfile.TemporaryDirectory() as g1:
            _write_incumbent_graph_tree(Path(g0), node_name="node-0")
            _write_incumbent_graph_tree(Path(g1), node_name="node-1")
            self.assertNotEqual(q._artifact_sha256(Path(g0)), q._artifact_sha256(Path(g1)))

    def test_graph_metadata_change_with_valid_seal_differs(self):
        with tempfile.TemporaryDirectory() as g0, tempfile.TemporaryDirectory() as g1:
            _write_incumbent_graph_tree(Path(g0), output_names=["y"])
            _write_incumbent_graph_tree(Path(g1), output_names=["z"])
            self.assertNotEqual(q._artifact_sha256(Path(g0)), q._artifact_sha256(Path(g1)))

    def test_extra_file_and_missing_file_detected(self):
        with tempfile.TemporaryDirectory() as base:
            _write_candidate_tree(Path(base))
            base_h = q._artifact_sha256(Path(base))

        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td))
            (Path(td) / "extra.mlir").write_text("extra")
            self.assertNotEqual(base_h, q._artifact_sha256(Path(td)))

        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td))
            (Path(td) / "artifacts-aaaa1111" / "tmpl_0" / "stage.chip0.ots").unlink()
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

    def test_inconsistent_derived_digests_rejected(self):
        # 1. Tampered artifact bytes without updating deployment.json["artifacts"]
        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td))
            (Path(td) / "artifacts-aaaa1111" / "tmpl_0" / "stage.chip0.ots").write_bytes(b"TAMPERED")
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # 2. Tampered template sha256 vs stage.l0.mlir
        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td))
            dp = Path(td) / "deployment.json"
            dep = json.loads(dp.read_text())
            dep["templates"]["t0"]["sha256"] = "0" * 64
            dp.write_text(json.dumps(dep))
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # 3. Tampered contract_sha256
        with tempfile.TemporaryDirectory() as td:
            _write_incumbent_graph_tree(Path(td))
            dp = Path(td) / "deployment.json"
            dep = json.loads(dp.read_text())
            dep["contract_sha256"] = "1" * 64
            dp.write_text(json.dumps(dep))
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # 4. Tampered execution.json abi (even with refreshed artifacts & contract_sha256)
        with tempfile.TemporaryDirectory() as td:
            _write_incumbent_graph_tree(Path(td))
            ex_p = Path(td) / "graph-gggg1111" / "execution.json"
            ex = json.loads(ex_p.read_text())
            ex["abi"] = "2" * 64
            ex_p.write_text(json.dumps(ex))
            dp = Path(td) / "deployment.json"
            dep = json.loads(dp.read_text())
            dep["artifacts"]["graph-gggg1111/execution.json"] = _sha(ex_p.read_bytes())
            dep["contract_sha256"] = _seal(dep)
            dp.write_text(json.dumps(dep))
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # 5. Tampered execution.json kernels (even with refreshed artifacts & contract_sha256)
        with tempfile.TemporaryDirectory() as td:
            _write_incumbent_graph_tree(Path(td))
            ex_p = Path(td) / "graph-gggg1111" / "execution.json"
            ex = json.loads(ex_p.read_text())
            ex["kernels"][0][0] = "3" * 64
            ex_p.write_text(json.dumps(ex))
            dp = Path(td) / "deployment.json"
            dep = json.loads(dp.read_text())
            dep["artifacts"]["graph-gggg1111/execution.json"] = _sha(ex_p.read_bytes())
            dep["contract_sha256"] = _seal(dep)
            dp.write_text(json.dumps(dep))
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

    def test_random_dir_collision_unreferenced_traversal_and_symlink_rejected(self):
        # Collision: two artifacts-* dirs under same parent
        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td), rand_dir="artifacts-aaaa1111")
            (Path(td) / "artifacts-bbbb2222").mkdir()
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # Unowned random dir without deployment.json
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "artifacts-cccc3333").mkdir()
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # Path traversal in deployment.json["artifacts"]
        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td))
            dp = Path(td) / "deployment.json"
            dep = json.loads(dp.read_text())
            dep["artifacts"]["../escape"] = "0" * 64
            dp.write_text(json.dumps(dep))
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # Symlink inside artifact tree
        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td))
            (Path(td) / "sym.ots").symlink_to(Path(td) / "artifacts-aaaa1111" / "tmpl_0" / "stage.chip0.ots")
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

    def test_unreferenced_dangling_and_source_sha_and_plain_dir(self):
        # Unreferenced random dir with different prefix alongside valid deployment.json
        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td), rand_dir="artifacts-aaaa1111")
            (Path(td) / "graph-dddd4444").mkdir()
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # Dangling reference to nonexistent random dir
        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td), rand_dir="artifacts-aaaa1111")
            dp = Path(td) / "deployment.json"
            dep = json.loads(dp.read_text())
            dep["topology"] = "artifacts-zzzz9999/topology.json"
            dp.write_text(json.dumps(dep))
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # source_sha256 mismatch even if artifacts and contract_sha256 are refreshed
        with tempfile.TemporaryDirectory() as td:
            _write_incumbent_graph_tree(Path(td))
            dp = Path(td) / "deployment.json"
            dep = json.loads(dp.read_text())
            dep["source_sha256"] = "4" * 64
            ex_p = Path(td) / "graph-gggg1111" / "execution.json"
            ex = json.loads(ex_p.read_text())
            ex["abi"] = artifact_key({
                k: dep[k] for k in (
                    "source_sha256", "normalized_sha256", "arguments",
                    "output_names", "output_specs", "outputs", "nodes", "index_outputs",
                )
            })
            ex_p.write_text(json.dumps(ex, sort_keys=True))
            dep["artifacts"]["graph-gggg1111/execution.json"] = _sha(ex_p.read_bytes())
            dep["contract_sha256"] = _seal(dep)
            dp.write_text(json.dumps(dep))
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

        # Non-deployment.json directory: tracks all files and catches metadata/timing-rounds changes,
        # and canonicalizes exact root prefix ONLY on verified `ots` file references.
        with tempfile.TemporaryDirectory() as d0, tempfile.TemporaryDirectory() as d1:
            for d, tot, rnd in ((Path(d0), 0.1, 1), (Path(d1), 9.9, 1)):
                p0 = d.resolve() / "prog.ots.chip0.ots"
                p1 = d.resolve() / "prog.ots.chip1.ots"
                p0.write_bytes(b"PROG0")
                p1.write_bytes(b"PROG1")
                (d / "man.json").write_text(json.dumps({
                    "chip": [{"ots": str(p0)}],
                    "timing": {"total_s": tot, "rounds": rnd},
                    "chips": 1,
                }))
            self.assertEqual(q._artifact_sha256(Path(d0)), q._artifact_sha256(Path(d1)))
            # Swapping chip0 ots pointer to existing chip1 file changes digest.
            (Path(d1) / "man.json").write_text(json.dumps({
                "chip": [{"ots": str(Path(d1).resolve() / "prog.ots.chip1.ots")}],
                "timing": {"total_s": 9.9, "rounds": 1},
                "chips": 1,
            }))
            self.assertNotEqual(q._artifact_sha256(Path(d0)), q._artifact_sha256(Path(d1)))
            # Dangling ots pointer fails closed.
            (Path(d1) / "man.json").write_text(json.dumps({
                "chip": [{"ots": str(Path(d1).resolve() / "missing.ots")}],
                "timing": {"total_s": 9.9, "rounds": 1},
                "chips": 1,
            }))
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(d1))
            # Changing timing.rounds changes digest.
            (Path(d1) / "man.json").write_text(json.dumps({
                "chip": [{"ots": str(Path(d1).resolve() / "prog.ots.chip0.ots")}],
                "timing": {"total_s": 9.9, "rounds": 2},
                "chips": 1,
            }))
            self.assertNotEqual(q._artifact_sha256(Path(d0)), q._artifact_sha256(Path(d1)))

        # Unmapped absolute root path in leaf JSON fails closed
        with tempfile.TemporaryDirectory() as td:
            _write_candidate_tree(Path(td))
            plan_p = Path(td) / "artifacts-aaaa1111" / "plan.json"
            plan_p.write_text(json.dumps({"profile": "mini", "leak": str(Path(td).resolve()) + "/x"}))
            with self.assertRaises(ValueError):
                q._artifact_sha256(Path(td))

    def test_duplicate_json_key_collision_not_possible_via_two_nodes(self):
        # Verify two distinct nodes under one graph keep distinct canonical paths.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_incumbent_graph_tree(root, graph_dir="graph-gggg1111", art_dir="artifacts-aaaa1111")
            # Adding a second unreferenced random dir inside node-0 must fail.
            (root / "graph-gggg1111" / "node-0" / "artifacts-bbbb2222").mkdir()
            with self.assertRaises(ValueError):
                q._artifact_sha256(root)

    def test_strict_json_missing_l0_relative_ots_substr_and_multi_node(self):
        # Duplicate JSON keys in deployment.json rejected.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_candidate_tree(root)
            dp = root / "deployment.json"
            dep = json.loads(dp.read_text())
            fk, rv = next(iter(dep["artifacts"].items()))
            raw = dp.read_text()
            dp.write_text(raw.replace(f'"{fk}": "{rv}"', f'"{fk}": "{"0"*64}", "{fk}": "{rv}"', 1))
            with self.assertRaises(ValueError):
                q._artifact_sha256(root)

        # Missing stage.l0.mlir when template declares sha256 rejected.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_candidate_tree(root)
            (root / "artifacts-aaaa1111" / "tmpl_0" / "stage.l0.mlir").unlink()
            with self.assertRaises(ValueError):
                q._artifact_sha256(root)

        # Missing relative ots target in stage.json rejected.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_candidate_tree(root, ots_ref="missing.chip0.ots")
            with self.assertRaises(ValueError):
                q._artifact_sha256(root)

        # Substring absolute root leak in leaf JSON rejected.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_candidate_tree(root)
            (root / "artifacts-aaaa1111" / "plan.json").write_text(
                json.dumps({"profile": "mini", "note": f"prefix {root.resolve()}/foo"})
            )
            with self.assertRaises(ValueError):
                q._artifact_sha256(root)

        # Nested dict key inside timing is NOT silently stripped.
        with tempfile.TemporaryDirectory() as d0, tempfile.TemporaryDirectory() as d1:
            _write_candidate_tree(Path(d0), timing_override={"extra": {"peak_rss_kb": 111}})
            _write_candidate_tree(Path(d1), timing_override={"extra": {"peak_rss_kb": 999}})
            self.assertNotEqual(q._artifact_sha256(Path(d0)), q._artifact_sha256(Path(d1)))

        # Missing node artifact entry raises ValueError (not KeyError).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_incumbent_graph_tree(root)
            dp = root / "deployment.json"
            dep = json.loads(dp.read_text())
            del dep["artifacts"][dep["nodes"][0]["source"]]
            dep["contract_sha256"] = _seal(dep)
            dp.write_text(json.dumps(dep))
            with self.assertRaises(ValueError):
                q._artifact_sha256(root)

        # Nested multi-node graph with distinct random dirs matches across rename.
        with tempfile.TemporaryDirectory() as d0, tempfile.TemporaryDirectory() as d1:
            def _mk_multi(root: Path, gdir_name: str, a0: str, a1: str) -> None:
                gdir = root / gdir_name
                for nid, aname, ob in ((0, a0, b"OTS0"), (1, a1, b"OTS1")):
                    nd = gdir / f"node-{nid}"
                    _write_candidate_tree(nd, rand_dir=aname, ots_bytes=ob)
                    (nd / "source.mlir").write_bytes(f"module @k{nid} {{}}\n".encode())
                (gdir / "topology.json").write_text(json.dumps({"chips": 1, "links": []}))
                sb, nb = b"module @s {}\n", b"module @n {}\n"
                (gdir / "source.mlir").write_bytes(sb)
                (gdir / "normalized.mlir").write_bytes(nb)
                arts = {
                    f"{gdir_name}/topology.json": _sha((gdir / "topology.json").read_bytes()),
                    f"{gdir_name}/source.mlir": _sha(sb),
                    f"{gdir_name}/normalized.mlir": _sha(nb),
                }
                nodes = []
                for nid in (0, 1):
                    dr, sr = f"{gdir_name}/node-{nid}/deployment.json", f"{gdir_name}/node-{nid}/source.mlir"
                    arts[dr], arts[sr] = _sha((root / dr).read_bytes()), _sha((root / sr).read_bytes())
                    nodes.append({"id": nid, "op": "stablehlo.transpose", "inputs": ["arg:0"], "outputs": [f"node:{nid}:0"], "deployment": dr, "source": sr})
                dep = {
                    "version": 1, "execution_kind": "tensor_graph", "profile": "mini",
                    "source_sha256": _sha(sb), "normalized_sha256": _sha(nb),
                    "arguments": [{"id": "arg:0", "name": "x", "role": "runtime"}],
                    "output_names": ["y0", "y1"], "output_specs": [{"shape": [3], "dtype": "f32"}, {"shape": [3], "dtype": "f32"}],
                    "outputs": ["node:0:0", "node:1:0"], "index_outputs": [], "nodes": nodes,
                    "source": f"{gdir_name}/source.mlir", "normalized": f"{gdir_name}/normalized.mlir",
                    "topology": f"{gdir_name}/topology.json", "execution_record": f"{gdir_name}/execution.json",
                    "artifacts": arts,
                }
                abi = artifact_key({k: dep[k] for k in ("source_sha256", "normalized_sha256", "arguments", "output_names", "output_specs", "outputs", "nodes", "index_outputs")})
                ex = {"abi": abi, "kernels": [[arts[n["source"]], arts[n["deployment"]]] for n in nodes]}
                (root / dep["execution_record"]).write_text(json.dumps(ex, sort_keys=True))
                dep["artifacts"][dep["execution_record"]] = _sha((root / dep["execution_record"]).read_bytes())
                dep["contract_sha256"] = _seal(dep)
                (root / "deployment.json").write_text(json.dumps(dep, indent=2))
            _mk_multi(Path(d0), "graph-aaaa1111", "artifacts-1111aaaa", "artifacts-2222bbbb")
            _mk_multi(Path(d1), "graph-zzzz9999", "artifacts-8888xxxx", "artifacts-9999yyyy")
            self.assertEqual(q._artifact_sha256(Path(d0)), q._artifact_sha256(Path(d1)))


if __name__ == "__main__":
    unittest.main()
