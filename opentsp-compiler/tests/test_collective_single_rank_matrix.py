"""Regression tests for singleton (G=1) explicit-counts AllToAll and preserved multi-rank invariants."""

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from tspc import machine
from tspc._collective_proof import verify_collective_participation
from tspc.contracts import CompilationError, DeploymentConfig, build_seal, decode, digest
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _v(name, shape, dtype):
    return h.make_tensor_value_info(name, dtype, list(shape))


def _model(nodes, inputs, outputs):
    return h.make_model(
        h.make_graph(nodes, "g1_a2a", inputs, outputs),
        opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
        ir_version=8,
    )


def _refresh_seal(doc):
    cd = digest(doc["system"]["collective_participation"])
    doc["system"]["collective_digest"] = cd
    if isinstance(doc.get("native_manifest"), dict):
        doc["native_manifest"]["collective_digest"] = cd
    if isinstance(doc.get("plan"), dict):
        doc["plan"]["collective_digest"] = cd
    doc["build_seal"] = build_seal(doc)


class SingleRankAllToAllMatrixTests(unittest.TestCase):
    def test_explicit_counts_matches_uniform_and_chains_across_profiles(self):
        f32 = np.array([1.5, -2.25, 0.0, 4.75], dtype=np.float32)
        f16 = np.array([1.0, -3.5, 2.0, 0.5], dtype=np.float16)
        i32 = np.array([2147483647, -1, 0, -2147483648], dtype=np.int32)
        i8 = np.array([-128, -1, 0, 127], dtype=np.int8)
        u8 = np.array([0, 128, 255], dtype=np.uint8)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for profile in ("mini", "ref"):
                target = machine.load(profile)
                skew = int(target.c2c.get("send_skew", 0))
                for opt in (False, True):
                    tag = f"{profile}_o{int(opt)}"
                    cfg = DeploymentConfig(profile=profile, optimize=opt, ranks=1, binding=(0,))

                    # 1. Explicit counts=[1] vs uniform omitted counts (f32, plus auto).
                    m_unif = _model(
                        [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0])],
                        [_v("x0", [4], T.FLOAT)],
                        [_v("y0", [4], T.FLOAT)],
                    )
                    m_cnt1 = _model(
                        [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1])],
                        [_v("x0", [4], T.FLOAT)],
                        [_v("y0", [4], T.FLOAT)],
                    )
                    m_auto = _model(
                        [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1], algorithm="auto")],
                        [_v("x0", [4], T.FLOAT)],
                        [_v("y0", [4], T.FLOAT)],
                    )
                    m_direct = _model(
                        [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1], algorithm="direct")],
                        [_v("x0", [4], T.FLOAT)],
                        [_v("y0", [4], T.FLOAT)],
                    )
                    m_unif_direct = _model(
                        [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], algorithm="direct")],
                        [_v("x0", [4], T.FLOAT)],
                        [_v("y0", [4], T.FLOAT)],
                    )
                    for label, mdl in (
                        ("unif", m_unif),
                        ("unif_direct", m_unif_direct),
                        ("cnt1", m_cnt1),
                        ("auto", m_auto),
                        ("direct", m_direct),
                    ):
                        with self.subTest(case=label, profile=profile, optimize=opt):
                            dep = compile_onnx(mdl, work_dir=root / f"{label}_{tag}", config=cfg)
                            doc = decode(dep.path.read_bytes())
                            cp = doc["system"]["collective_participation"]
                            self.assertEqual(len(cp), 1)
                            entry = cp[0]
                            self.assertEqual(entry["op"], "all_to_all")
                            self.assertEqual(entry["algorithm"], "local")
                            self.assertEqual(entry["ranks"], [0])
                            self.assertEqual(entry["counts"], [1])
                            self.assertEqual(entry["transfers"], [])
                            self.assertNotIn("reduction", entry)
                            self.assertNotIn("tree", entry)
                            self.assertEqual(entry["participants"], [{"rank": 0, "send_vectors": 0, "recv_vectors": 0, "peers": []}])
                            self.assertEqual(doc["receives"], [])
                            self.assertEqual(
                                verify_collective_participation(doc["system"], 1, doc["receives"], doc=doc, vlanes=target.vlanes, send_skew=skew),
                                set(),
                            )
                            with load(dep) as handle:
                                res = handle.invoke({"x0": f32})
                                self.assertEqual(res.outputs["y0"].dtype, f32.dtype)
                                self.assertEqual(res.outputs["y0"].tobytes(), f32.tobytes())
                                self.assertEqual(len(res.receives), 0)

                    # 2. Typed i32/i8/ui8 singleton counts=[1] + Identity carrier.
                    for dt_lbl, dt, arr in (("i32", T.INT32, i32), ("i8", T.INT8, i8), ("u8", T.UINT8, u8)):
                        with self.subTest(case=f"cnt1_{dt_lbl}", profile=profile, optimize=opt):
                            m = _model(
                                [
                                    h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1]),
                                    h.make_node("Identity", ["y0"], ["z0"]),
                                ],
                                [_v("x0", list(arr.shape), dt)],
                                [_v("z0", list(arr.shape), dt)],
                            )
                            dep = compile_onnx(m, work_dir=root / f"c1_{dt_lbl}_{tag}", config=cfg)
                            doc = decode(dep.path.read_bytes())
                            self.assertEqual(doc["system"]["collective_participation"][0]["transfers"], [])
                            with load(dep) as handle:
                                res = handle.invoke({"x0": arr})
                                self.assertEqual(res.outputs["z0"].dtype, arr.dtype)
                                self.assertEqual(res.outputs["z0"].tobytes(), arr.tobytes())

                    # 3. G=1 counts=[2] mixed f32+f16 and chained local collectives.
                    with self.subTest(case="cnt2_mixed", profile=profile, optimize=opt):
                        m2 = _model(
                            [h.make_node("AllToAll", ["x0", "x1"], ["y0", "y1"], domain="org.opentsp", ranks=[0], counts=[2])],
                            [_v("x0", [4], T.FLOAT), _v("x1", [4], T.FLOAT16)],
                            [_v("y0", [4], T.FLOAT), _v("y1", [4], T.FLOAT16)],
                        )
                        dep2 = compile_onnx(m2, work_dir=root / f"c2_{tag}", config=cfg)
                        doc2 = decode(dep2.path.read_bytes())
                        self.assertEqual(doc2["system"]["collective_participation"][0]["counts"], [2])
                        self.assertEqual(doc2["system"]["collective_participation"][0]["transfers"], [])
                        with load(dep2) as handle:
                            res = handle.invoke({"x0": f32, "x1": f16})
                            self.assertEqual(res.outputs["y0"].tobytes(), f32.tobytes())
                            self.assertEqual(res.outputs["y1"].tobytes(), f16.tobytes())

                    # 4. v1 matrix precedence: positive vectors=1,2,99 legal on G*G explicit counts.
                    for vec_v in (1, 2, 99):
                        with self.subTest(case=f"g1_vec_{vec_v}", profile=profile, optimize=opt):
                            mv = _model(
                                [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1], vectors=vec_v)],
                                [_v("x0", [4], T.FLOAT)],
                                [_v("y0", [4], T.FLOAT)],
                            )
                            depv = compile_onnx(mv, work_dir=root / f"v{vec_v}_{tag}", config=cfg)
                            docv = decode(depv.path.read_bytes())
                            self.assertEqual(docv["system"]["collective_participation"][0]["counts"], [1])
                            with load(depv) as handle:
                                res = handle.invoke({"x0": f32})
                                self.assertEqual(res.outputs["y0"].tobytes(), f32.tobytes())

                    with self.subTest(case="chained_local", profile=profile, optimize=opt):
                        mc = _model(
                            [
                                h.make_node("AllToAll", ["x0"], ["t0"], domain="org.opentsp", ranks=[0], counts=[1]),
                                h.make_node("AllToAll", ["t0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1]),
                                h.make_node("Identity", ["y0"], ["z0"]),
                            ],
                            [_v("x0", [4], T.FLOAT)],
                            [_v("z0", [4], T.FLOAT)],
                        )
                        depc = compile_onnx(mc, work_dir=root / f"chain_{tag}", config=cfg)
                        docc = decode(depc.path.read_bytes())
                        cp = docc["system"]["collective_participation"]
                        self.assertEqual(len(cp), 2)
                        self.assertEqual([e["algorithm"] for e in cp], ["local", "local"])
                        self.assertEqual(
                            verify_collective_participation(docc["system"], 1, docc["receives"], doc=docc, vlanes=target.vlanes, send_skew=skew),
                            set(),
                        )
                        with load(depc) as handle:
                            res = handle.invoke({"x0": f32})
                            self.assertEqual(res.outputs["z0"].tobytes(), f32.tobytes())

    def test_negative_controls_and_multirank_invariants_preserved(self):
        target = machine.load("mini")
        skew = int(target.c2c.get("send_skew", 0))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg1 = DeploymentConfig(profile="mini", optimize=False, ranks=1, binding=(0,))
            # Invalid singleton counts/arity/algorithm
            bad_cases = (
                ("zero_count", [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[0])], [_v("x0", [4], T.FLOAT)], [_v("y0", [4], T.FLOAT)], cfg1, "incorrect collective arity for explicit all_to_all counts"),
                ("bad_len", [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1, 0])], [_v("x0", [4], T.FLOAT)], [_v("y0", [4], T.FLOAT)], cfg1, "invalid all_to_all collective counts"),
                ("bad_arity", [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[2])], [_v("x0", [4], T.FLOAT)], [_v("y0", [4], T.FLOAT)], cfg1, "incorrect collective arity"),
                ("bad_algo", [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1], algorithm="tree")], [_v("x0", [4], T.FLOAT)], [_v("y0", [4], T.FLOAT)], cfg1, "invalid collective algorithm"),
                ("local_req_rejected", [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1], algorithm="local")], [_v("x0", [4], T.FLOAT)], [_v("y0", [4], T.FLOAT)], cfg1, "invalid collective algorithm"),
                # Multi-rank invariants MUST stay strict (zero fake peer credit!).
                ("multirank_singleton_subgroup", [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1])], [_v("x0", [4], T.FLOAT)], [_v("y0", [4], T.FLOAT)], DeploymentConfig(profile="mini", optimize=False, ranks=2, binding=(0, 1)), "one owner per operation, all ranks active"),
                ("g2_diag_1001", [h.make_node("AllToAll", ["x0", "x1"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1], counts=[1, 0, 0, 1])], [_v("x0", [4], T.FLOAT), _v("x1", [4], T.FLOAT)], [_v("y0", [4], T.FLOAT), _v("y1", [4], T.FLOAT)], DeploymentConfig(profile="mini", optimize=False, ranks=2, binding=(0, 1)), "one owner per operation, all ranks active"),
                ("g3_self_only_r2", [h.make_node("AllToAll", ["x0", "x1", "x2"], ["y0", "y1", "y2"], domain="org.opentsp", ranks=[0, 1, 2], counts=[0, 1, 0, 1, 0, 0, 0, 0, 1])], [_v("x0", [4], T.FLOAT), _v("x1", [4], T.FLOAT), _v("x2", [4], T.FLOAT)], [_v("y0", [4], T.FLOAT), _v("y1", [4], T.FLOAT), _v("y2", [4], T.FLOAT)], DeploymentConfig(profile="mini", optimize=False, ranks=3, binding=(0, 1, 2)), "one owner per operation, all ranks active"),
            )
            for label, nodes, ins, outs, cfg, needle in bad_cases:
                with self.subTest(case=label):
                    with self.assertRaises(CompilationError) as cm:
                        compile_onnx(_model(nodes, ins, outs), work_dir=root / label, config=cfg)
                    self.assertIn(needle, str(cm.exception))

            # Pristine G=1 counts=[1] metadata tamper controls (counts mismatch & spurious transfer)
            m_ok = _model(
                [h.make_node("AllToAll", ["x0"], ["y0"], domain="org.opentsp", ranks=[0], counts=[1])],
                [_v("x0", [4], T.FLOAT)],
                [_v("y0", [4], T.FLOAT)],
            )
            dep = compile_onnx(m_ok, work_dir=root / "pristine", config=cfg1)
            doc = decode(dep.path.read_bytes())
            self.assertEqual(
                verify_collective_participation(doc["system"], 1, doc["receives"], doc=doc, vlanes=target.vlanes, send_skew=skew),
                set(),
            )
            bad_cnt = copy.deepcopy(doc)
            bad_cnt["system"]["collective_participation"][0]["counts"] = [2]
            _refresh_seal(bad_cnt)
            with self.assertRaises(CompilationError) as cm_c:
                verify_collective_participation(bad_cnt["system"], 1, bad_cnt["receives"], doc=bad_cnt, vlanes=target.vlanes, send_skew=skew)
            self.assertEqual(cm_c.exception.verdict, "InvariantViolation")
            self.assertEqual(cm_c.exception.phase, "collective")
            self.assertIn("counts", cm_c.exception.reason)

            bad_tr = copy.deepcopy(doc)
            bad_tr["system"]["collective_participation"][0]["transfers"] = [
                {"from": 0, "to": 0, "planes": 4, "path": [0, 0], "hops": []}
            ]
            _refresh_seal(bad_tr)
            with self.assertRaises(CompilationError) as cm_t:
                verify_collective_participation(bad_tr["system"], 1, bad_tr["receives"], doc=bad_tr, vlanes=target.vlanes, send_skew=skew)
            self.assertEqual(cm_t.exception.verdict, "InvariantViolation")
            self.assertEqual(cm_t.exception.phase, "collective")

            # Single-rank non-local spoof & multi-rank local spoof both fail closed.
            bad_g1_algo = copy.deepcopy(doc)
            bad_g1_algo["system"]["collective_participation"][0]["algorithm"] = "direct"
            _refresh_seal(bad_g1_algo)
            with self.assertRaises(CompilationError) as cm_g1a:
                verify_collective_participation(bad_g1_algo["system"], 1, bad_g1_algo["receives"], doc=bad_g1_algo, vlanes=target.vlanes, send_skew=skew)
            self.assertEqual(cm_g1a.exception.verdict, "InvariantViolation")
            self.assertEqual(cm_g1a.exception.phase, "collective")
            self.assertIn("must record algorithm 'local'", cm_g1a.exception.reason)

            # G=1 valid explicit algorithm on AR/AG/RS also compiles, loads & invokes as local.
            for lbl, op, attrs in (
                ("g1_ar_os", "AllReduce", {"ranks": [0], "algorithm": "one_shot"}),
                ("g1_ag_tr", "AllGather", {"ranks": [0], "counts": [1], "algorithm": "tree"}),
                ("g1_rs_dr", "ReduceScatter", {"ranks": [0], "counts": [1], "algorithm": "direct"}),
            ):
                with self.subTest(case=lbl):
                    md = _model([h.make_node(op, ["x0"], ["y0"], domain="org.opentsp", **attrs)], [_v("x0", [4], T.FLOAT)], [_v("y0", [4], T.FLOAT)])
                    dp = compile_onnx(md, work_dir=root / lbl, config=cfg1)
                    dc = decode(dp.path.read_bytes())
                    self.assertEqual(dc["system"]["collective_participation"][0]["algorithm"], "local")
                    with load(dp) as hd:
                        self.assertEqual(hd.invoke({"x0": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)}).outputs["y0"].shape, (4,))

            m_mr = _model(
                [h.make_node("AllReduce", ["x0", "x1"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1])],
                [_v("x0", [4], T.FLOAT), _v("x1", [4], T.FLOAT)],
                [_v("y0", [4], T.FLOAT), _v("y1", [4], T.FLOAT)],
            )
            dep_mr = compile_onnx(m_mr, work_dir=root / "mr_local_neg", config=DeploymentConfig(profile="mini", optimize=False, ranks=2, binding=(0, 1)))
            doc_mr = decode(dep_mr.path.read_bytes())
            bad_mr = copy.deepcopy(doc_mr)
            bad_mr["system"]["collective_participation"][0]["algorithm"] = "local"
            _refresh_seal(bad_mr)
            with self.assertRaises(CompilationError) as cm_mr:
                verify_collective_participation(bad_mr["system"], 2, bad_mr["receives"], doc=bad_mr, vlanes=target.vlanes, send_skew=skew)
            self.assertEqual(cm_mr.exception.verdict, "InvariantViolation")
            self.assertEqual(cm_mr.exception.phase, "collective")
            self.assertIn("cannot use algorithm 'local'", cm_mr.exception.reason)


if __name__ == "__main__":
    unittest.main()
