"""Regression tests for physical 8-bit (i8/ui8) collective transport widths and UINT8 propagation."""

from collections import Counter
import copy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from tspc import machine
from tspc._collective_proof import verify_collective_participation
from tspc.contracts import CompilationError, DeploymentConfig, build_seal, canonical, decode, digest
from tspc.deployment import AdmissionError, load
from tspc.pipeline import compile_onnx


def _v(name, shape, dtype):
    return h.make_tensor_value_info(name, dtype, list(shape))


def _refresh_collective_digest(doc):
    """Recompute collective digest & build seal mirrors so semantic checks run past seal checks."""
    cp = doc["system"]["collective_participation"]
    cd = digest(cp)
    doc["system"]["collective_digest"] = cd
    if isinstance(doc.get("native_manifest"), dict):
        doc["native_manifest"]["collective_digest"] = cd
    if isinstance(doc.get("plan"), dict):
        doc["plan"]["collective_digest"] = cd
    doc["build_seal"] = build_seal(doc)


def _rewrite_artifact(src_dep, doc, dst_path):
    dst_path.write_bytes(canonical(doc))
    return replace(src_dep, path=dst_path)


def _make_model(op, in_specs, out_specs, attrs, *, consumer_identity=False, value_infos=None):
    inputs = [_v(n, s, dt) for n, s, dt in in_specs]
    coll_in = [n for n, _, _ in in_specs]
    coll_out = [n for n, _, _ in out_specs]
    nodes = [h.make_node(op, coll_in, coll_out, domain="org.opentsp", **attrs)]
    if consumer_identity:
        for i, (n, _, _) in enumerate(out_specs):
            nodes.append(h.make_node("Identity", [n], [f"id_{i}"]))
        outputs = [_v(f"id_{i}", s, dt) for i, (_, s, dt) in enumerate(out_specs)]
    else:
        outputs = [_v(n, s, dt) for n, s, dt in out_specs]
    g = h.make_graph(nodes, "byte_tx", inputs, outputs, value_info=value_infos or [])
    return h.make_model(
        g, opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)], ir_version=8
    )


def _relink_dispatch_and_receives(doc, transfers, send_skew):
    doc["system"]["transfer_routes"] = [
        {"from": t["from"], "to": t["to"], "planes": t["planes"], "path": t["path"]}
        for t in transfers
    ]
    disp = []
    rx = []
    for t in transfers:
        for hp in t["hops"]:
            fc, fl, tc, tl = hp["from_chip"], hp["from_link"], hp["to_chip"], hp["to_link"]
            for sc, rc in zip(hp["send_cycles"], hp["recv_cycles"], strict=True):
                disp.append([fc, sc - send_skew, f"send 0x{tc:x}, 0x{fl:x},"])
                disp.append([tc, rc, f"receive 0x{fc:x}, 0x{tl:x},"])
                rx.append([tc, rc, tl])
    doc["system"]["link_dispatch"] = disp
    doc["receives"] = rx


class CollectiveByteTransportTests(unittest.TestCase):
    def test_i8_and_ui8_transports_execute_exact_bytes_and_bind_program(self):
        i8_a = np.array([-128, -1, 0, 127], dtype=np.int8)
        i8_b = np.array([10, 20, 30, 40], dtype=np.int8)
        u8_a = np.array([0, 128, 255], dtype=np.uint8)
        u8_b = np.array([1, 2, 3], dtype=np.uint8)
        cases = (
            ("a2a_i8", "AllToAll", [("x0", [4], T.INT8), ("x1", [4], T.INT8)], [("y0", [4], T.INT8), ("y1", [4], T.INT8)], {"ranks": [0, 1], "counts": [0, 1, 1, 0]}, False, {"x0": i8_a, "x1": i8_b}, {"y0": i8_b, "y1": i8_a}, [4, 4]),
            ("ag_i8", "AllGather", [("x0", [4], T.INT8)], [("y0", [4], T.INT8), ("y1", [4], T.INT8)], {"ranks": [0, 1], "counts": [1, 0]}, False, {"x0": i8_a}, {"y0": i8_a, "y1": i8_a}, [4]),
            ("ag_u8_id_novi", "AllGather", [("x0", [3], T.UINT8)], [("y0", [3], T.UINT8), ("y1", [3], T.UINT8)], {"ranks": [0, 1], "counts": [1, 0]}, True, {"x0": u8_a}, {"id_0": u8_a, "id_1": u8_a}, [4]),
            ("a2a_u8_id_novi", "AllToAll", [("x0", [3], T.UINT8), ("x1", [3], T.UINT8)], [("y0", [3], T.UINT8), ("y1", [3], T.UINT8)], {"ranks": [0, 1], "counts": [0, 1, 1, 0]}, True, {"x0": u8_a, "x1": u8_b}, {"id_0": u8_b, "id_1": u8_a}, [4, 4]),
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for profile in ("mini", "ref"):
                target = machine.load(profile)
                skew = int(target.c2c.get("send_skew", 0))
                for opt in (False, True):
                    for cid, op, ins, outs, attrs, cons_id, feeds, exp, exp_planes in cases:
                        with self.subTest(case=cid, profile=profile, optimize=opt):
                            m = _make_model(op, ins, outs, attrs, consumer_identity=cons_id)
                            cfg = DeploymentConfig(profile=profile, optimize=opt, ranks=2, binding=(0, 1))
                            dep = compile_onnx(m, work_dir=root / f"{cid}_{profile}_o{int(opt)}", config=cfg)
                            doc = decode(dep.path.read_bytes())
                            self.assertIsInstance(doc.get("program"), dict)
                            self.assertIsInstance(doc["receives"], list)
                            transfers = doc["system"]["collective_participation"][0]["transfers"]
                            self.assertEqual([t["planes"] for t in transfers], exp_planes)
                            with load(dep) as handle:
                                res = handle.invoke(feeds)
                                for name, ref in exp.items():
                                    got = res.outputs[name]
                                    self.assertEqual(got.dtype, ref.dtype)
                                    self.assertEqual(got.shape, ref.shape)
                                    self.assertEqual(got.tobytes(), ref.tobytes())
                                self.assertEqual(
                                    Counter(tuple(r) for r in doc["receives"]),
                                    Counter(tuple(r) for r in res.receives),
                                )
                            prod_ranks = verify_collective_participation(
                                doc["system"], 2, doc["receives"], doc=doc, vlanes=target.vlanes, send_skew=skew
                            )
                            self.assertEqual(prod_ranks, {0, 1})

    def test_plane_spoof_same_total_swap_counts_and_dtype_tamper_rejected(self):
        target = machine.load("mini")
        skew = int(target.c2c.get("send_skew", 0))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. i8 AllToAll: 4->1 width spoof rejected with exact reason + original-seal load reject.
            m_i8 = _make_model(
                "AllToAll",
                [("x0", [4], T.INT8), ("x1", [4], T.INT8)],
                [("y0", [4], T.INT8), ("y1", [4], T.INT8)],
                {"ranks": [0, 1], "counts": [0, 1, 1, 0]},
            )
            dep_i8 = compile_onnx(m_i8, work_dir=root / "i8", config=DeploymentConfig(profile="mini", optimize=False, ranks=2, binding=(0, 1)))
            doc_i8 = decode(dep_i8.path.read_bytes())
            # Pristine must pass cleanly (never tuple false negative).
            self.assertEqual(
                verify_collective_participation(doc_i8["system"], 2, doc_i8["receives"], doc=doc_i8, vlanes=target.vlanes, send_skew=skew),
                {0, 1},
            )
            bad_w = copy.deepcopy(doc_i8)
            for tr in bad_w["system"]["collective_participation"][0]["transfers"]:
                tr["planes"] = 1
                for hp in tr["hops"]:
                    hp["send_cycles"] = hp["send_cycles"][:1]
                    hp["recv_cycles"] = hp["recv_cycles"][:1]
            _relink_dispatch_and_receives(bad_w, bad_w["system"]["collective_participation"][0]["transfers"], skew)
            _refresh_collective_digest(bad_w)
            with self.assertRaises(CompilationError) as cm:
                verify_collective_participation(bad_w["system"], 2, bad_w["receives"], doc=bad_w, vlanes=target.vlanes, send_skew=skew)
            self.assertEqual(cm.exception.verdict, "InvariantViolation")
            self.assertEqual(cm.exception.phase, "collective")
            self.assertEqual(cm.exception.reason, "collective 0 transfer planes {1: 2} != expected {4: 2}")

            # Original-seal tamper via public load() rejects on identity.
            tampered_raw = copy.deepcopy(doc_i8)
            tampered_raw["system"]["collective_participation"][0]["transfers"][0]["planes"] = 1
            bad_dep = _rewrite_artifact(dep_i8, tampered_raw, root / "bad_seal.tspc")
            with self.assertRaises(AdmissionError) as cm_id:
                load(bad_dep)
            self.assertIn("identity", str(cm_id.exception))

            # Wrong operand dtype in program (int8 -> float16 expects {2: 2} instead of {4: 2}).
            bad_dt = copy.deepcopy(doc_i8)
            for t in bad_dt["inputs"]:
                t["dtype"] = "float16"
            for t in bad_dt["program"]["values"]:
                if t.get("name") in ("x0", "x1"):
                    t["dtype"] = "float16"
            with self.assertRaises(CompilationError) as cm_dt:
                verify_collective_participation(bad_dt["system"], 2, bad_dt["receives"], doc=bad_dt, vlanes=target.vlanes, send_skew=skew)
            self.assertEqual(cm_dt.exception.verdict, "InvariantViolation")
            self.assertEqual(cm_dt.exception.phase, "collective")
            self.assertEqual(cm_dt.exception.reason, "collective 0 transfer planes {4: 2} != expected {2: 2}")

            # Spoofed counts in collective participation.
            bad_cnt = copy.deepcopy(doc_i8)
            bad_cnt["system"]["collective_participation"][0]["counts"] = [1, 0, 0, 1]
            with self.assertRaises(CompilationError) as cm_cnt:
                verify_collective_participation(bad_cnt["system"], 2, bad_cnt["receives"], doc=bad_cnt, vlanes=target.vlanes, send_skew=skew)
            self.assertEqual(cm_cnt.exception.verdict, "InvariantViolation")
            self.assertEqual(cm_cnt.exception.phase, "collective")
            self.assertEqual(cm_cnt.exception.reason, "collective 0 counts [1, 0, 0, 1] != program [0, 1, 1, 0]")

            # 2. Mixed f16 (2-plane) + f32 (4-plane) AllToAll: same-total directed plane swap MUST reject.
            m_mix = _make_model(
                "AllToAll",
                [("x0", [4], T.FLOAT16), ("x1", [4], T.FLOAT)],
                [("y0", [4], T.FLOAT), ("y1", [4], T.FLOAT16)],
                {"ranks": [0, 1], "counts": [0, 1, 1, 0]},
            )
            dep_mix = compile_onnx(m_mix, work_dir=root / "mix", config=DeploymentConfig(profile="mini", optimize=False, ranks=2, binding=(0, 1)))
            doc_mix = decode(dep_mix.path.read_bytes())
            self.assertEqual(
                verify_collective_participation(doc_mix["system"], 2, doc_mix["receives"], doc=doc_mix, vlanes=target.vlanes, send_skew=skew),
                {0, 1},
            )
            bad_swap = copy.deepcopy(doc_mix)
            bt0, bt1 = bad_swap["system"]["collective_participation"][0]["transfers"]
            bt0["from"], bt1["from"] = bt1["from"], bt0["from"]
            bt0["to"], bt1["to"] = bt1["to"], bt0["to"]
            bt0["path"], bt1["path"] = bt1["path"], bt0["path"]
            for bt in (bt0, bt1):
                for hp in bt["hops"]:
                    hp["from_chip"], hp["to_chip"] = bt["from"], bt["to"]
                    hp["from_link"], hp["to_link"] = hp["to_link"], hp["from_link"]
            _relink_dispatch_and_receives(bad_swap, [bt0, bt1], skew)
            _refresh_collective_digest(bad_swap)
            with self.assertRaises(CompilationError) as cm_sw:
                verify_collective_participation(bad_swap["system"], 2, bad_swap["receives"], doc=bad_swap, vlanes=target.vlanes, send_skew=skew)
            self.assertEqual(cm_sw.exception.verdict, "InvariantViolation")
            self.assertEqual(cm_sw.exception.phase, "collective")
            self.assertIn("directed transfer planes", cm_sw.exception.reason)

            # 3. Narrow dtype reductions remain strictly rejected (no accidental widening).
            for op, dt in (("AllReduce", T.INT8), ("AllReduce", T.UINT8), ("ReduceScatter", T.INT8)):
                outs = [("y0", [4], dt)] if op == "ReduceScatter" else [("y0", [4], dt), ("y1", [4], dt)]
                attrs = {"ranks": [0, 1], "counts": [1, 0]} if op == "ReduceScatter" else {"ranks": [0, 1]}
                m_bad = _make_model(op, [("x0", [4], dt), ("x1", [4], dt)], outs, attrs)
                with self.assertRaises(CompilationError) as cm_red:
                    compile_onnx(m_bad, work_dir=root / f"neg_{op}_{dt}", config=DeploymentConfig(profile="mini", optimize=False, ranks=2, binding=(0, 1)))
                self.assertIn("invalid collective input type", str(cm_red.exception))


if __name__ == "__main__":
    unittest.main()
