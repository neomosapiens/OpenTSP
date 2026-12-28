"""Regressions for collective observer, tiling, and deep-chain invariants:
- Dual deletion (collective_ops + collective_participation) rejected via native_manifest binding on Ld-like inline defaults
- Coordinated edits to both collective_ops and collective_participation rejected via collective_digest
- Reference/Collective.cpp exact raw bytes: L4 counts=[0,2,2,0], 3-rank permuted nonuniform, i32 signed add/max, i8 transport
- tile_interp.py exact raw bytes: L4 counts=[0,2,2,0], 3-rank permuted nonuniform, malformed counts ValueError
- send_skew=3 paired-hop reconcile (rejects skew=0, accepts skew=3, rejects +1 tamper, rejects negative skew)
- Source/Collective.cpp collectiveSchemas() consistency (i32 on all 4, i8 on all_gather/all_to_all, counts on all_to_all)
"""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc import tile_interp
from tspc._collective_proof import verify_collective_participation
from tspc.contracts import CompilationError, DeploymentConfig, build_seal, canonical, decode, digest
from tspc.deployment import load
from tspc.faults import AdmissionError
from tspc.pipeline import compile_onnx

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compiler_ir_evaluation as cie

N = h.make_node


def _port(nm, s, dt=T.FLOAT):
    return h.make_tensor_value_info(nm, dt, s)


def _ir_args():
    class _A:
        driver = os.environ["TSPC_IMPORT"]
        opt = os.environ["TSPC_OPT"]
        evaluator = os.environ["TSPC_IR_CHECK"]

    return _A()


class CollectiveTilingRegressionTest(unittest.TestCase):
    def test_ld_dual_deletion_and_coordinated_edit_rejected_at_public_load(self):
        x0_init = np.array([100.0 + 3.0 * j for j in range(19)], np.float32)
        model = h.make_model(
            h.make_graph(
                [
                    N("Add", ["x0", "x1"], ["s"]),
                    N("AllToAll", ["x0", "x1"], ["a", "b"], domain="org.opentsp", ranks=[0, 1], counts=[0, 1, 1, 0]),
                    N("Mul", ["a", "s"], ["m"]),
                    N("AllReduce", ["m", "b"], ["r0", "r1"], domain="org.opentsp", ranks=[0, 1], kind="add", tree="balanced", algorithm="one_shot"),
                ],
                "ld_indep",
                [_port("x0", [19]), _port("x1", [19])],
                [_port("r0", [19]), _port("r1", [19])],
                [nh.from_array(x0_init, "x0")],
                value_info=[_port("s", [19]), _port("a", [19]), _port("b", [19]), _port("m", [19])],
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile="mini", ranks=2))
            rec = decode(dep.path.read_bytes())
            self.assertNotIn("program", rec)
            self.assertEqual(rec["system"]["collective_ops"], 2)
            self.assertEqual(rec["native_manifest"]["collective_ops"], 2)
            self.assertEqual(len(rec["native_manifest"]["collective_digest"]), 64)

            def assert_resealed_rejected(label, mutate):
                with self.subTest(tamper=label):
                    bad = deepcopy(rec)
                    mutate(bad)
                    bad["provenance"]["build"] = build_seal(bad)
                    payload = canonical(bad)
                    out = Path(td) / f"bad_{label}.json"
                    out.write_bytes(payload)
                    bad_dep = replace(dep, path=out, identity=sha256(payload).hexdigest())
                    with self.assertRaises(AdmissionError):
                        with load(bad_dep):
                            pass

            # 1. Dual deletion of BOTH system.collective_ops and system.collective_participation.
            assert_resealed_rejected(
                "dual_delete",
                lambda d: (d["system"].pop("collective_ops"), d["system"].pop("collective_participation")),
            )
            # 2. Single deletion of collective_participation.
            assert_resealed_rejected("del_cp", lambda d: d["system"].pop("collective_participation"))
            # 3. Coordinated edit dropping 2nd entry AND decrementing collective_ops to 1.
            assert_resealed_rejected(
                "coord_drop",
                lambda d: (d["system"].__setitem__("collective_ops", 1), d["system"]["collective_participation"].pop(1)),
            )
            # 4. Deleting native_manifest collective_digest while keeping collective_ops.
            assert_resealed_rejected("del_nm_digest", lambda d: d["native_manifest"].pop("collective_digest"))
            # 5. g5anchor13: remove BOTH fields from system AND BOTH from native_manifest, keep trusted dep.plan!
            assert_resealed_rejected(
                "dual_strip_system_and_nm",
                lambda d: (
                    d["system"].pop("collective_ops", None),
                    d["system"].pop("collective_participation", None),
                    d["native_manifest"].pop("collective_ops", None),
                    d["native_manifest"].pop("collective_digest", None),
                ),
            )
            # 6. g5anchor13: flip reduction kind / algorithm / order AND recompute native_manifest mirror, keep dep.plan!
            def _recalc_flip_kind(d):
                d["system"]["collective_participation"][1]["reduction"] = "max"
                d["native_manifest"]["collective_digest"] = digest(d["system"]["collective_participation"])

            def _recalc_flip_algo(d):
                d["system"]["collective_participation"][1]["algorithm"] = "tree"
                d["native_manifest"]["collective_digest"] = digest(d["system"]["collective_participation"])

            def _recalc_reorder_ranks(d):
                d["system"]["collective_participation"][0]["ranks"].reverse()
                d["native_manifest"]["collective_digest"] = digest(d["system"]["collective_participation"])

            assert_resealed_rejected("recalc_mirror_flip_kind", _recalc_flip_kind)
            assert_resealed_rejected("recalc_mirror_flip_algo", _recalc_flip_algo)
            assert_resealed_rejected("recalc_mirror_reorder_ranks", _recalc_reorder_ranks)
            # Verify dep.plan matches winning attempt["plan"] and commits collective_ops + collective_digest.
            self.assertEqual(rec["plan"]["collective_ops"], 2)
            self.assertEqual(len(rec["plan"]["collective_digest"]), 64)
            self.assertIn(dep.plan, [a["plan"] for a in rec["attempts"]])

            # 5. Positive replay on untouched deployment with exact raw bytes.
            x1 = np.array([2.0 + j for j in range(19)], np.float32)
            with load(dep) as prog:
                res = prog.invoke({"x1": x1})
            want = x1 * (x0_init + x1) + x0_init
            self.assertEqual(res.outputs["r0"].tobytes(), want.tobytes())
            self.assertEqual(res.outputs["r1"].tobytes(), want.tobytes())

            # 6. send_skew=3 paired-hop reconciliation + negative send_skew rejection.
            skew = 3
            skewed = deepcopy(rec["system"])
            skewed["link_dispatch"] = [
                [c, t - skew, ln] if isinstance(ln, str) and ln.startswith("send ") else [c, t, ln]
                for c, t, ln in skewed["link_dispatch"]
            ]
            with self.assertRaises(CompilationError):
                verify_collective_participation(skewed, 2, rec["receives"], send_skew=0)
            with self.assertRaises(CompilationError):
                verify_collective_participation(skewed, 2, rec["receives"], send_skew=-1)
            self.assertEqual(verify_collective_participation(skewed, 2, rec["receives"], send_skew=skew), {0, 1})
            bad_skew = deepcopy(skewed)
            bad_skew["collective_participation"][0]["transfers"][0]["hops"][0]["send_cycles"][0] += 1
            with self.assertRaises(CompilationError):
                verify_collective_participation(bad_skew, 2, rec["receives"], send_skew=skew)

    def test_reference_collective_counts_i32_signed_and_i8_transport(self):
        args = _ir_args()

        def check_ir(name, model, feeds, expected):
            with self.subTest(case=name):
                _, bc = cie.binary(args, model.SerializeToString(deterministic=True))
                p = cie.invoke(args, bc, feeds)
                self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
                outs = json.loads(p.stdout)["outputs"]
                self.assertEqual(len(outs), len(expected))
                for got_r, want_arr in zip(outs, expected, strict=True):
                    self.assertEqual(got_r["shape"], list(want_arr.shape))
                    self.assertEqual(bytes.fromhex(got_r["bytes"]), want_arr.tobytes())

        f_l4 = [np.array([10 * (i + 1) + j for j in range(17)], np.float32) for i in range(4)]
        m_l4 = h.make_model(
            h.make_graph(
                [N("AllToAll", ["x0", "x1", "x2", "x3"], ["a", "b", "c", "d"], domain="org.opentsp", ranks=[0, 1], counts=[0, 2, 2, 0])],
                "l4", [_port(f"x{i}", [17]) for i in range(4)], [_port(nm, [17]) for nm in ("a", "b", "c", "d")],
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)], ir_version=10,
        )
        check_ir("L4_0220", m_l4, f_l4, [f_l4[2], f_l4[3], f_l4[0], f_l4[1]])

        f_r3 = [np.array([100 * (i + 1) + j for j in range(4)], np.float32) for i in range(4)]
        m_r3 = h.make_model(
            h.make_graph(
                [N("AllToAll", [f"x{i}" for i in range(4)], [f"y{i}" for i in range(4)], domain="org.opentsp", ranks=[2, 0, 1], counts=[0, 1, 0, 0, 0, 2, 1, 0, 0])],
                "r3", [_port(f"x{i}", [4]) for i in range(4)], [_port(f"y{i}", [4]) for i in range(4)],
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)], ir_version=10,
        )
        check_ir("R3_perm", m_r3, f_r3, [f_r3[3], f_r3[0], f_r3[1], f_r3[2]])

        x0 = np.array([-5, 3, 2147483647, -1], np.int32)
        x1 = np.array([-10, -2, 1, 100], np.int32)
        w_add = np.array([-15, 1, -2147483648, 99], np.int32)
        w_max = np.array([-5, 3, 2147483647, 100], np.int32)
        for kind, want in (("add", w_add), ("max", w_max)):
            m_ar = h.make_model(
                h.make_graph(
                    [N("AllReduce", ["x0", "x1"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1], kind=kind, tree="balanced")],
                    f"ar_i32_{kind}", [_port("x0", [4], T.INT32), _port("x1", [4], T.INT32)], [_port("y0", [4], T.INT32), _port("y1", [4], T.INT32)],
                ),
                opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)], ir_version=10,
            )
            check_ir(f"AR_i32_{kind}", m_ar, [x0, x1], [want, want])
            m_rs = h.make_model(
                h.make_graph(
                    [N("ReduceScatter", ["x0", "x1"], ["y0"], domain="org.opentsp", ranks=[0, 1], kind=kind, tree="balanced", counts=[1, 0])],
                    f"rs_i32_{kind}", [_port("x0", [4], T.INT32), _port("x1", [4], T.INT32)], [_port("y0", [4], T.INT32)],
                ),
                opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)], ir_version=10,
            )
            check_ir(f"RS_i32_{kind}", m_rs, [x0, x1], [want])

        f_i8 = [np.array([-128, -1, 0, 127], np.int8), np.array([10, 20, 30, 40], np.int8)]
        m_i8 = h.make_model(
            h.make_graph(
                [N("AllToAll", ["x0", "x1"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1], counts=[0, 1, 1, 0])],
                "a2a_i8", [_port("x0", [4], T.INT8), _port("x1", [4], T.INT8)], [_port("y0", [4], T.INT8), _port("y1", [4], T.INT8)],
            ),
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)], ir_version=10,
        )
        check_ir("A2A_i8", m_i8, f_i8, [f_i8[1], f_i8[0]])

    def test_tile_interp_counts_and_collective_schema(self):
        l4_mlir = """module {
  func.func @tile(%arg0: vector<16xf32>, %arg1: vector<16xf32>, %arg2: vector<16xf32>, %arg3: vector<16xf32>) -> (vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>) {
    %0:4 = "tsp_part.all_to_all"(%arg0, %arg1, %arg2, %arg3) <{chips = array<i64: 0, 1>, counts = array<i64: 0, 2, 2, 0>}> : (vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>) -> (vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>)
    return %0#0, %0#1, %0#2, %0#3 : vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>
  }
}"""
        f4 = [np.full(16, float(10 * (i + 1)), np.float32) for i in range(4)]
        got4 = tile_interp.run(l4_mlir, {}, f4)
        for g, w in zip(got4, [f4[2], f4[3], f4[0], f4[1]], strict=True):
            self.assertEqual(g.tobytes(), w.tobytes())

        r3_mlir = l4_mlir.replace("chips = array<i64: 0, 1>, counts = array<i64: 0, 2, 2, 0>", "chips = array<i64: 2, 0, 1>, counts = array<i64: 0, 1, 0, 0, 0, 2, 1, 0, 0>")
        got3 = tile_interp.run(r3_mlir, {}, f4)
        for g, w in zip(got3, [f4[3], f4[0], f4[1], f4[2]], strict=True):
            self.assertEqual(g.tobytes(), w.tobytes())

        with self.assertRaises(ValueError):
            tile_interp.run(l4_mlir.replace("0, 2, 2, 0", "0, 2, 1, 0"), {}, f4)

        # Verify Source/Collective.cpp schema matches resolve (i32 on all 4, i8 on ag/aa, counts on aa/ag/rs).
        out = subprocess.check_output([os.environ["TSPC_IMPORT"], "--source-inventory"], text=True)
        colls = json.loads(out)["collectives"]
        for nm in ("all_reduce", "reduce_scatter"):
            self.assertEqual(colls[nm]["types"], ["f16", "f32", "i32"])
        for nm in ("all_gather", "all_to_all"):
            self.assertEqual(colls[nm]["types"], ["f16", "f32", "i32", "i8", "ui8"])
        for nm in ("reduce_scatter", "all_gather", "all_to_all"):
            self.assertTrue(colls[nm]["counts"])
        self.assertFalse(colls["all_reduce"]["counts"])


if __name__ == "__main__":
    unittest.main()
