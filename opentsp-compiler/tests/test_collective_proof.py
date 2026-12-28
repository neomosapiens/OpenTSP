"""Dedicated closed-schema, program-bound, FIFO-paired collective participation regressions.

Tests both direct _replay and real public load(Deployment(path, refreshed_identity)) with
build_seal recomputed, plus raw IEEE .tobytes() assertions on deterministic outputs.
"""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc import machine
from tspc._collective_proof import verify_collective_participation
from tspc._deployment_contract import _replay
from tspc.contracts import CompilationError, DeploymentConfig, build_seal, canonical, decode, digest
from tspc.deployment import load
from tspc.faults import AdmissionError
from tspc.pipeline import compile_onnx

N = h.make_node


def _port(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def _assert_bytes(got, want):
    if (got.shape, got.dtype, got.tobytes()) != (want.shape, want.dtype, want.tobytes()):
        raise AssertionError(
            f"bytes mismatch: got ({got.shape}, {got.dtype}, {got.tobytes()[:32].hex()}) "
            f"!= want ({want.shape}, {want.dtype}, {want.tobytes()[:32].hex()})"
        )


def _compile_and_run(model, feed, *, profile="mini", ranks=2, optimize=False):
    onnx.checker.check_model(model, full_check=True)
    with tempfile.TemporaryDirectory() as td:
        dep = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, ranks=ranks, optimize=optimize))
        raw = dep.path.read_bytes()
        rec = decode(raw)
        with load(dep) as prog:
            res = prog.invoke(feed)
    return rec, res


def _load_resealed(dep_like, rec, td):
    """Refresh native_manifest collective binding, build_seal, and outer identity, then invoke REAL public load()."""
    bad = deepcopy(rec)
    nm = bad.get("native_manifest")
    if isinstance(nm, dict) and "collective_digest" in nm:
        sys_man = bad.get("system") or {}
        if "collective_participation" in sys_man and sys_man["collective_participation"] is not None:
            nm["collective_digest"] = digest(sys_man["collective_participation"])
        if "collective_ops" in sys_man:
            nm["collective_ops"] = sys_man["collective_ops"]
    bad["provenance"]["build"] = build_seal(bad)
    payload = canonical(bad)
    out = Path(td) / "resealed.json"
    out.write_bytes(payload)
    new_dep = replace(dep_like, path=out, identity=sha256(payload).hexdigest())
    return load(new_dep)


class CollectiveProofTest(unittest.TestCase):
    def test_a2a_3rank_tampers_and_public_load_resealed(self):
        L = machine.load("mini").vlanes
        inputs = [_port(f"x{i}", [L]) for i in range(3)]
        outputs = [_port(f"y{i}", [L]) for i in range(3)]
        model = h.make_model(
            h.make_graph(
                [N("AllToAll", [v.name for v in inputs], [v.name for v in outputs], domain="org.opentsp", ranks=[0, 1, 2], counts=[0, 1, 0, 0, 0, 1, 1, 0, 0])],
                "a2a_3r_cycle", inputs, outputs,
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        feed = {f"x{i}": np.full(L, float(i + 1), np.float32) for i in range(3)}
        target = machine.load("mini")
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile="mini", ranks=3))
            rec = decode(dep.path.read_bytes())
            with load(dep) as prog:
                res = prog.invoke(feed)
            _assert_bytes(res.outputs["y0"], feed["x2"])
            _assert_bytes(res.outputs["y1"], feed["x0"])
            _assert_bytes(res.outputs["y2"], feed["x1"])

            self.assertEqual(verify_collective_participation(rec["system"], 3, rec["receives"], doc=rec, vlanes=target.vlanes), {0, 1, 2})
            _replay(rec, rec["system"], target)

            def assert_rejected(label, mutate):
                with self.subTest(tamper=label):
                    bad = deepcopy(rec)
                    mutate(bad)
                    # Layer 1: untouched native_manifest binding catches tamper immediately.
                    with self.assertRaises(ValueError):
                        _replay(bad, bad["system"], target)
                    # Layer 2: even if native_manifest is refreshed, structural verifier rejects.
                    if label in ("delete_cp", "null_cp"):
                        with self.assertRaises(CompilationError):
                            verify_collective_participation(
                                bad["system"], len(bad["binding"]), bad["receives"], doc=bad, vlanes=target.vlanes
                            )
                    else:
                        bad_ref = deepcopy(bad)
                        sm = bad_ref["system"]
                        new_dig = digest(sm["collective_participation"])
                        nm = bad_ref.get("native_manifest")
                        if isinstance(nm, dict) and "collective_digest" in nm:
                            nm["collective_digest"] = new_dig
                            if "collective_ops" in sm:
                                nm["collective_ops"] = sm["collective_ops"]
                        pl = bad_ref.get("plan")
                        if isinstance(pl, dict) and "collective_digest" in pl:
                            pl["collective_digest"] = new_dig
                            if "collective_ops" in sm:
                                pl["collective_ops"] = sm["collective_ops"]
                        with self.assertRaises(CompilationError):
                            _replay(bad_ref, bad_ref["system"], target)
                    with self.assertRaises(AdmissionError):
                        with _load_resealed(dep, bad, td):
                            pass

            assert_rejected("transpose_counts", lambda d: d["system"]["collective_participation"][0].__setitem__("counts", [0, 0, 1, 1, 0, 0, 0, 1, 0]))
            assert_rejected("diag_change", lambda d: d["system"]["collective_participation"][0]["counts"].__setitem__(0, 1))
            assert_rejected("drop_counts", lambda d: d["system"]["collective_participation"][0].pop("counts"))
            assert_rejected("reorder_ranks", lambda d: d["system"]["collective_participation"][0]["ranks"].reverse())
            assert_rejected("delete_cp", lambda d: d["system"].pop("collective_participation"))
            assert_rejected("null_cp", lambda d: d["system"].__setitem__("collective_participation", None))
            assert_rejected("wrong_id", lambda d: d["system"]["collective_participation"][0].__setitem__("id", 7))
            assert_rejected("unknown_entry_field", lambda d: d["system"]["collective_participation"][0].__setitem__("extra", 1))
            assert_rejected("unknown_participant_field", lambda d: d["system"]["collective_participation"][0]["participants"][0].__setitem__("extra", 1))
            assert_rejected("unknown_transfer_field", lambda d: d["system"]["collective_participation"][0]["transfers"][0].__setitem__("extra", 1))
            assert_rejected("unknown_hop_field", lambda d: d["system"]["collective_participation"][0]["transfers"][0]["hops"][0].__setitem__("extra", 1))
            assert_rejected("duplicate_f32_entry", lambda d: d["system"]["collective_participation"].append(deepcopy(d["system"]["collective_participation"][0])))
            assert_rejected("duplicate_id_only", lambda d: d["system"]["collective_participation"].append(dict(deepcopy(d["system"]["collective_participation"][0]), transfers=[])))
            assert_rejected("drop_transfer", lambda d: d["system"]["collective_participation"][0]["transfers"].pop())
            assert_rejected("tamper_send_cycle", lambda d: d["system"]["collective_participation"][0]["transfers"][0]["hops"][0]["send_cycles"].__setitem__(0, 999999))
            assert_rejected("tamper_recv_cycle", lambda d: d["system"]["collective_participation"][0]["transfers"][0]["hops"][0]["recv_cycles"].__setitem__(0, 999999))
            assert_rejected("tamper_algo", lambda d: d["system"]["collective_participation"][0].__setitem__("algorithm", "tree"))

            def swap_send_pair(d):
                sc = d["system"]["collective_participation"][0]["transfers"][0]["hops"][0]["send_cycles"]
                sc[0], sc[1] = sc[1], sc[0]

            assert_rejected("swap_send_cycles_pair", swap_send_pair)

            def trunc_planes(d):
                tr = d["system"]["collective_participation"][0]["transfers"][0]
                tr["planes"] = 2
                tr["hops"][0]["send_cycles"] = tr["hops"][0]["send_cycles"][:2]
                tr["hops"][0]["recv_cycles"] = tr["hops"][0]["recv_cycles"][:2]

            assert_rejected("trunc_planes_4_to_2", trunc_planes)

    def test_compound_program_binding_and_diag_shuffle_public_load(self):
        L = machine.load("mini").vlanes
        target = machine.load("mini")
        model_cmp = h.make_model(
            h.make_graph(
                [
                    N("Add", ["x0", "x1"], ["s0"]),
                    N("AllToAll", ["x0", "x1"], ["a0", "a1"], domain="org.opentsp", ranks=[0, 1], counts=[0, 1, 1, 0]),
                    N("Mul", ["a0", "s0"], ["m0"]),
                    N("AllReduce", ["m0", "a1"], ["r0", "r1"], domain="org.opentsp", ranks=[0, 1], kind="add", tree="balanced", algorithm="one_shot"),
                ],
                "compound_2coll_p2p",
                [_port("x0", [L]), _port("x1", [L])],
                [_port("r0", [L]), _port("r1", [L])],
                value_info=[_port("s0", [L]), _port("a0", [L]), _port("a1", [L]), _port("m0", [L])],
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        feed_cmp = {"x0": np.full(L, 2.0, np.float32), "x1": np.full(L, 5.0, np.float32)}
        want_r = feed_cmp["x1"] * (feed_cmp["x0"] + feed_cmp["x1"]) + feed_cmp["x0"]
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(model_cmp, work_dir=td, config=DeploymentConfig(profile="mini", ranks=2))
            rec = decode(dep.path.read_bytes())
            with load(dep) as prog:
                res = prog.invoke(feed_cmp)
            _assert_bytes(res.outputs["r0"], want_r)
            _assert_bytes(res.outputs["r1"], want_r)
            cp = rec["system"]["collective_participation"]
            self.assertEqual([e["id"] for e in cp], [0, 1])
            self.assertEqual([e["op"] for e in cp], ["all_to_all", "all_reduce"])

            def assert_pub_rejected(label, mutate):
                with self.subTest(compound_tamper=label):
                    bad = deepcopy(rec)
                    mutate(bad)
                    with self.assertRaises(ValueError):
                        _replay(bad, bad["system"], target)
                    if label in ("delete_cp", "null_cp"):
                        with self.assertRaises(CompilationError):
                            verify_collective_participation(
                                bad["system"], len(bad["binding"]), bad["receives"], doc=bad, vlanes=target.vlanes
                            )
                    else:
                        bad_ref = deepcopy(bad)
                        sm = bad_ref["system"]
                        new_dig = digest(sm["collective_participation"])
                        nm = bad_ref.get("native_manifest")
                        if isinstance(nm, dict) and "collective_digest" in nm:
                            nm["collective_digest"] = new_dig
                            if "collective_ops" in sm:
                                nm["collective_ops"] = sm["collective_ops"]
                        pl = bad_ref.get("plan")
                        if isinstance(pl, dict) and "collective_digest" in pl:
                            pl["collective_digest"] = new_dig
                            if "collective_ops" in sm:
                                pl["collective_ops"] = sm["collective_ops"]
                        with self.assertRaises(CompilationError):
                            _replay(bad_ref, bad_ref["system"], target)
                    with self.assertRaises(AdmissionError):
                        with _load_resealed(dep, bad, td):
                            pass

            assert_pub_rejected("drop_second_entry", lambda d: d["system"]["collective_participation"].pop(1))
            assert_pub_rejected("delete_cp", lambda d: d["system"].pop("collective_participation"))
            assert_pub_rejected("null_cp", lambda d: d["system"].__setitem__("collective_participation", None))
            assert_pub_rejected("wrong_id_0_to_7", lambda d: d["system"]["collective_participation"][0].__setitem__("id", 7))
            assert_pub_rejected("flip_add_to_max", lambda d: d["system"]["collective_participation"][1].__setitem__("reduction", "max"))
            assert_pub_rejected("flip_balanced_to_linear", lambda d: d["system"]["collective_participation"][1].__setitem__("tree", "linear"))
            assert_pub_rejected("swap_sym_ranks_a2a", lambda d: d["system"]["collective_participation"][0].__setitem__("ranks", [1, 0]))
            assert_pub_rejected("swap_sym_ranks_ar", lambda d: d["system"]["collective_participation"][1].__setitem__("ranks", [1, 0]))

        # Diagonal ownership shuffle [1,1,1,2] -> [2,1,1,1] rejected by public load().
        m_diag = h.make_model(
            h.make_graph(
                [N("AllToAll", [f"x{i}" for i in range(5)], [f"y{i}" for i in range(5)], domain="org.opentsp", ranks=[0, 1], counts=[1, 1, 1, 2])],
                "diag_shuf",
                [_port(f"x{i}", [L]) for i in range(5)],
                [_port(f"y{i}", [L]) for i in range(5)],
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        with tempfile.TemporaryDirectory() as td:
            dep_d = compile_onnx(m_diag, work_dir=td, config=DeploymentConfig(profile="mini", ranks=2))
            rec_d = decode(dep_d.path.read_bytes())
            bad_d = deepcopy(rec_d)
            bad_d["system"]["collective_participation"][0]["counts"] = [2, 1, 1, 1]
            with self.assertRaises(ValueError):
                _replay(bad_d, bad_d["system"], target)
            bad_d_ref = deepcopy(bad_d)
            new_d_dig = digest(bad_d_ref["system"]["collective_participation"])
            bad_d_ref["native_manifest"]["collective_digest"] = new_d_dig
            if "collective_digest" in bad_d_ref["plan"]:
                bad_d_ref["plan"]["collective_digest"] = new_d_dig
            with self.assertRaises(CompilationError):
                _replay(bad_d_ref, bad_d_ref["system"], target)
            with self.assertRaises(AdmissionError):
                with _load_resealed(dep_d, bad_d, td):
                    pass

    def test_diagonal_only_with_genuine_compute_allowed_zero_credit(self):
        L = machine.load("mini").vlanes
        model = h.make_model(
            h.make_graph(
                [
                    N("AllToAll", ["x0", "x1"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1], counts=[1, 0, 0, 1]),
                    N("Add", ["y0", "x0"], ["c0"]),
                    N("Mul", ["y1", "x1"], ["c1"]),
                ],
                "a2a_diag_compute",
                [_port("x0", [L]), _port("x1", [L])],
                [_port("y0", [L]), _port("y1", [L]), _port("c0", [L]), _port("c1", [L])],
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        feed = {"x0": np.full(L, 3.0, np.float32), "x1": np.full(L, 4.0, np.float32)}
        rec, res = _compile_and_run(model, feed, ranks=2)
        _assert_bytes(res.outputs["y0"], feed["x0"])
        _assert_bytes(res.outputs["y1"], feed["x1"])
        _assert_bytes(res.outputs["c0"], feed["x0"] + feed["x0"])
        _assert_bytes(res.outputs["c1"], feed["x1"] * feed["x1"])
        self.assertEqual(verify_collective_participation(rec["system"], 2, rec["receives"], doc=rec, vlanes=L), set())
        self.assertEqual(rec["system"]["collective_participation"][0]["transfers"], [])

    def test_tree_all_reduce_3rank_and_4rank_and_two_phase_v2_perm(self):
        L = machine.load("mini").vlanes
        target = machine.load("mini")
        for npdt, odt in ((np.float32, T.FLOAT), (np.float16, T.FLOAT16)):
            with self.subTest(ranks=3, dtype=str(npdt)):
                inputs = [_port(f"x{i}", [L], odt) for i in range(3)]
                outputs = [_port(f"y{i}", [L], odt) for i in range(3)]
                model = h.make_model(
                    h.make_graph(
                        [N("AllReduce", [v.name for v in inputs], [v.name for v in outputs], domain="org.opentsp", ranks=[0, 1, 2], kind="add", tree="balanced", algorithm="tree")],
                        "ar_3r_tree", inputs, outputs,
                    ),
                    opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
                    ir_version=10,
                )
                feed = {f"x{i}": np.full(L, i + 1, npdt) for i in range(3)}
                rec, res = _compile_and_run(model, feed, ranks=3)
                want = np.full(L, 6, npdt)
                for i in range(3):
                    _assert_bytes(res.outputs[f"y{i}"], want)
                cp = rec["system"]["collective_participation"][0]
                self.assertEqual(cp["algorithm"], "tree")
                by_rank = {p["rank"]: p for p in cp["participants"]}
                self.assertEqual((by_rank[0]["send_vectors"], by_rank[0]["recv_vectors"], by_rank[0]["peers"]), (2, 2, [1, 2]))
                self.assertEqual((by_rank[1]["send_vectors"], by_rank[1]["recv_vectors"], by_rank[1]["peers"]), (1, 1, [0]))
                self.assertEqual((by_rank[2]["send_vectors"], by_rank[2]["recv_vectors"], by_rank[2]["peers"]), (1, 1, [0]))

        inputs = [_port(f"x{i}", [L], T.FLOAT16) for i in range(4)]
        outputs = [_port(f"y{i}", [L], T.FLOAT16) for i in range(4)]
        model4 = h.make_model(
            h.make_graph(
                [N("AllReduce", [v.name for v in inputs], [v.name for v in outputs], domain="org.opentsp", ranks=[0, 1, 2, 3], kind="add", tree="balanced", algorithm="tree")],
                "ar_4r_tree_f16", inputs, outputs,
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        feed4 = {f"x{i}": np.full(L, i + 1, np.float16) for i in range(4)}
        rec4, res4 = _compile_and_run(model4, feed4, ranks=4)
        want4 = np.full(L, 10, np.float16)
        for i in range(4):
            _assert_bytes(res4.outputs[f"y{i}"], want4)
        self.assertEqual(rec4["system"]["collective_participation"][0]["algorithm"], "tree")
        _replay(rec4, rec4["system"], target)

        inputs_tp = [_port(f"x{i}", [L]) for i in range(6)]
        outputs_tp = [_port(f"y{i}", [L]) for i in range(6)]
        model_tp = h.make_model(
            h.make_graph(
                [N("AllReduce", [v.name for v in inputs_tp], [v.name for v in outputs_tp], domain="org.opentsp", ranks=[2, 0, 1], vectors=2, kind="add", tree="balanced", algorithm="two_phase")],
                "ar_3r_twophase_v2_perm", inputs_tp, outputs_tp,
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        feed_tp = {f"x{i}": np.full(L, float(i + 1), np.float32) for i in range(6)}
        rec_tp, res_tp = _compile_and_run(model_tp, feed_tp, ranks=3)
        self.assertEqual(rec_tp["system"]["collective_participation"][0]["algorithm"], "two_phase")
        self.assertEqual(rec_tp["system"]["collective_participation"][0]["ranks"], [2, 0, 1])
        for g in range(3):
            for v in range(2):
                want_tp = feed_tp[f"x{v}"] + feed_tp[f"x{2 + v}"] + feed_tp[f"x{4 + v}"]
                _assert_bytes(res_tp.outputs[f"y{g * 2 + v}"], want_tp)
        _replay(rec_tp, rec_tp["system"], target)

        # Single-device non-collective manifest must not carry collective_participation.
        m1 = h.make_model(
            h.make_graph([N("Add", ["x", "x"], ["y"])], "single", [_port("x", [L])], [_port("y", [L])]),
            opset_imports=[h.make_opsetid("", 18)], ir_version=10,
        )
        rec1, _ = _compile_and_run(m1, {"x": np.full(L, 1.0, np.float32)}, ranks=1)
        self.assertIsNone(rec1.get("system"))


if __name__ == "__main__":
    unittest.main()
