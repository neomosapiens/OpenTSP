"""Regression tests for distributed compilation invariants."""
import argparse
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parents[1]
for path_entry in (HERE, BASE):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

import compiler_device_distributed as dist_base
import compiler_device_execution as d
from compiler_onnx_import_check import model, tensor
from tspc import iss

torch.set_num_threads(1)

VXM_MXM_SXM_RE = re.compile(r"VXM\[|MXM\[|SXM\[")


def _tool(env_name, name):
    if env_name in os.environ:
        return Path(os.environ[env_name])
    for root in (REPO / "build" / "bin", BASE / "build" / "bin"):
        cand = root / name
        if cand.exists():
            return cand
    return REPO / "build" / "bin" / name


def _parse_args():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--driver", type=Path, default=_tool("TSPC_IMPORT", "tspc-import"))
    p.add_argument("--opt", type=Path, default=_tool("TSPC_OPT", "tspc-opt"))
    p.add_argument("--sched", type=Path, default=_tool("TSPC_SCHED", "tspc-sched"))
    p.add_argument("--dist-check", type=Path, default=_tool("TSPC_DIST_CHECK", "tspc-dist-check"))
    p.add_argument("--evaluator", type=Path, default=_tool("TSPC_IR_CHECK", "tspc-ir-check"))
    known, rest = p.parse_known_args()
    return known, [sys.argv[0], *rest]


ARGS, UNITTEST_ARGV = _parse_args()


def _extract_attr_block(text, key):
    marker = key + " = "
    idx = text.find(marker)
    if idx < 0:
        return None
    pos = idx + len(marker)
    depth = 0
    in_str = False
    esc = False
    out = []
    for ch in text[pos:]:
        out.append(ch)
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[(<":
            depth += 1
        elif ch in "}])>":
            depth -= 1
            if depth == 0:
                return "".join(out)
    return None


def _compile_to_manifest(profile, mode, raw, *, dist_opts, schedule_opts=None, format_name="onnx"):
    ir0 = subprocess.run([str(ARGS.driver), f"--format={format_name}"], input=raw, capture_output=True)
    if ir0.returncode != 0:
        return ir0.returncode, ir0.stderr.decode(errors="replace"), None, None, None
    target = "--tspc-machine=" + profile
    flags = [target, "--tsp-semantics", "--tsp-structure"]
    if mode == "selected":
        flags.append("--tsp-merge")
    flags.append("--tsp-distribute" + ("=" + dist_opts if dist_opts else ""))
    ir2 = subprocess.run([str(ARGS.opt), *flags], input=ir0.stdout, capture_output=True)
    if ir2.returncode != 0:
        return ir2.returncode, ir2.stderr.decode(errors="replace"), None, None, None
    sched_parts = []
    if mode == "mandatory":
        sched_parts.append("mandatory-only=true")
    if schedule_opts:
        sched_parts.extend(schedule_opts.split())
    sched_flag = "--tsp-schedule" + ("=" + " ".join(sched_parts) if sched_parts else "")
    ir4 = subprocess.run([str(ARGS.opt), target, "--tsp-tile", sched_flag, "--emit-bytecode"],
                         input=ir2.stdout, capture_output=True)
    if ir4.returncode != 0:
        return ir4.returncode, ir4.stderr.decode(errors="replace"), ir2.stdout.decode(errors="replace"), None, None
    phys = subprocess.run([str(ARGS.opt), target, "--verify-roundtrip"], input=ir4.stdout, capture_output=True)
    if phys.returncode != 0:
        return phys.returncode, phys.stderr.decode(errors="replace"), ir2.stdout.decode(errors="replace"), None, None
    asm = os.environ["OTS_ASM"]
    with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as work:
        wpath = Path(work)
        prefix = wpath / "prog"
        man_path = wpath / "prog.json"
        p_sc = subprocess.run(
            [str(ARGS.sched), "-", f"--machine={profile}", "-o", str(prefix), "--ots-asm", asm, "--manifest", str(man_path)],
            input=ir4.stdout, capture_output=True,
        )
        if p_sc.returncode != 0:
            return p_sc.returncode, p_sc.stderr.decode(errors="replace"), ir2.stdout.decode(errors="replace"), phys.stdout.decode(errors="replace"), None
        manifest = json.loads(man_path.read_text())
        if manifest.get("format") == "opentsp.independent-groups.v1":
            for grp in manifest["groups"]:
                for ch in grp.get("chip", []):
                    if "ots" in ch and "assembly" not in ch:
                        ch["assembly"] = Path(ch["ots"]).read_text()
        elif "chip" in manifest:
            for ch in manifest["chip"]:
                if "ots" in ch and "assembly" not in ch:
                    ch["assembly"] = Path(ch["ots"]).read_text()
    return 0, "", ir2.stdout.decode(errors="replace"), phys.stdout.decode(errors="replace"), manifest


def _encode_vectors(manifest, feeds_list, lanes):
    vecs = {}
    for a in [arg for ch in manifest["chip"] for arg in ch["args"]]:
        slot = a.get("slot", a["index"])
        start = a.get("start", 0)
        valid = a.get("valid")
        arr = np.ascontiguousarray(feeds_list[slot]).reshape(-1)
        if valid is None:
            valid = min(lanes, arr.size - start)
        dt = d.DTYPES[a["home"]["dtype"]]
        buf = np.full(lanes, -999 if dt.kind == "f" else -999, dtype=dt)
        part = arr[start:start + valid]
        buf[:part.size] = part
        if part.size < valid:
            buf[part.size:valid] = 0
        vecs[a["index"]] = (buf, slot, start, valid, dt)
    return vecs


def _run_iss_manifest(profile, manifest, feeds_list, expected_list, *, rtol=1e-5, atol=1e-5, check_all_compute=False):
    lanes = d.PROFILES[profile]
    K = manifest["chips"]
    obs_compute = [c for c, ch in enumerate(manifest["chip"]) if VXM_MXM_SXM_RE.search(ch["assembly"])]
    if check_all_compute:
        assert obs_compute == list(range(K)), (obs_compute, K)
    asm = os.environ["OTS_ASM"]
    elfs = [iss.assemble(ch["assembly"], asm) for ch in manifest["chip"]]
    opts_list = [{}] if K == 1 else [{"link_latency": 209}, {"link_latency": 228}, {"link_jitter_seed": 7}]
    abi = manifest["vector_abi"]
    abi_vecs = {
        a["index"]: (lambda slot, start, valid: _pack_window(feeds_list[slot], start, valid, lanes))(
            *abi["inputs"][a["index"]][:3]
        )
        for ch in manifest["chip"]
        for a in ch["args"]
    } if "inputs" in abi and abi["inputs"] else {}
    for opts in opts_list:
        dev = iss.load_binding().System(profile, K, **opts)
        dev.observe_link_receives()
        for c, elf in enumerate(elfs):
            dev.load_object(c, elf)
        for c, chip in enumerate(manifest["chip"]):
            for w in chip["text_words"]:
                dev.write_words(c, w["slice"], w["addr"], bytes.fromhex(w["hex"]))
            for p in chip["preload"]:
                h_info = p["home"]
                if p["kind"] == "const":
                    vec = np.frombuffer(bytes.fromhex(p["hex"]), d.DTYPES[h_info["dtype"]])
                    for sl, pl in zip(h_info["slices"], iss.planes(vec), strict=True):
                        dev.write_words(c, sl, h_info["addr"], pl)
                elif p["kind"] == "bytes":
                    for sl, hx in zip(h_info["slices"], p["planes"], strict=True):
                        dev.write_words(c, sl, h_info["addr"], bytes.fromhex(hx))
        for c, chip in enumerate(manifest["chip"]):
            for a in chip["args"]:
                vec = abi_vecs[a["index"]]
                h_info = a["home"]
                for sl, pl in zip(h_info["slices"], iss.planes(vec), strict=True):
                    dev.write_words(c, sl, h_info["addr"], pl)
        out = dev.run()
        assert out["reason"] == "done", out
        if K > 1 and manifest.get("plane_hops", 0) > 0:
            rx = sum(len(dev.drain_link_receives(c)) for c in range(K))
            assert rx == manifest["plane_hops"] and rx > 0, (rx, manifest["plane_hops"])
        slot_bufs = [np.empty(exp.size, dtype=exp.dtype) for exp in expected_list]
        for out_idx, b in enumerate(abi["outputs"]):
            slot, start, valid = b[:3]
            r_entry = manifest["results"][out_idx]
            rc, rh = r_entry["chip"], r_entry["home"]
            vec = iss.from_planes([dev.read_words(rc, sl, rh["addr"], 1) for sl in rh["slices"]], expected_list[slot].dtype)
            slot_bufs[slot][start:start + valid] = vec[:valid]
        for slot, exp in enumerate(expected_list):
            got = slot_bufs[slot].reshape(exp.shape)
            if exp.dtype.kind == "f":
                np.testing.assert_allclose(got, exp, rtol=rtol, atol=atol, strict=True)
            else:
                np.testing.assert_array_equal(got, exp, strict=True)


def _pack_window(arr, start, valid, lanes):
    flat = np.ascontiguousarray(arr).reshape(-1)
    dt = flat.dtype
    buf = np.full(lanes, -999 if dt.kind == "f" else -99, dtype=dt)
    part = flat[start:start + valid]
    buf[:part.size] = part
    if part.size < valid:
        buf[part.size:valid] = 0
    return buf


def _make_axis_graph_spec(label, axes, binding=None):
    total = 1
    names = [ax["name"] for ax in axes]
    for ax in axes:
        total *= ax["size"]
    inputs = [{"id": 0, "bytes": 64, "owner": 0, "replica": True}]
    ops = []
    next_val = 1
    has_tp = "tp" in names
    has_ep = "ep" in names
    has_cp = "cp" in names
    ranks = list(range(total))
    op_id = 0

    for rk in ranks:
        ops.append({"id": op_id, "kind": "linear", "operands": [0],
                    "results": [{"id": next_val, "bytes": 64}], "pinned_rank": rk})
        op_id += 1
        next_val += 1

    stage_vals = list(range(1, 1 + total))
    if has_tp:
        part_vals = []
        for rk in ranks:
            ops.append({"id": op_id, "kind": "matmul_shard_k", "operands": [stage_vals[rk]],
                        "results": [{"id": next_val, "bytes": 64,
                                     "sharding": {"kind": "partial", "combine": "add", "tree": "balanced", "remaining_axes": ["tp"]}}],
                        "pinned_rank": rk})
            part_vals.append(next_val)
            op_id += 1
            next_val += 1
        red_out = next_val
        ops.append({"id": op_id, "kind": "all_reduce", "operands": part_vals,
                    "results": [{"id": red_out + i, "bytes": 64, "sharding": {"kind": "replica", "equal": True}}
                                for i in range(total)],
                    "pinned_rank": ranks[0],
                    "collective": {"op": "all_reduce", "communicator": 0, "sequence": 0,
                                   "ranks": ranks, "kind": "add", "tree": "balanced", "algo": "auto"}})
        op_id += 1
        next_val += total
        out_val = red_out
    elif has_ep:
        a2a_in = []
        for _src in ranks:
            for _dst in ranks:
                a2a_in.append(stage_vals[_src])
        a2a_out = next_val
        ops.append({"id": op_id, "kind": "all_to_all", "operands": a2a_in,
                    "results": [{"id": a2a_out + i, "bytes": 64} for i in range(total * total)],
                    "pinned_rank": ranks[0],
                    "collective": {"op": "all_to_all", "communicator": 0, "sequence": 0,
                                   "ranks": ranks, "algo": "auto"}})
        op_id += 1
        next_val += total * total
        out_val = a2a_out
    elif has_cp:
        ops.append({"id": op_id, "kind": "softmax_sharded", "operands": [stage_vals[-1]],
                    "results": [{"id": next_val, "bytes": 64,
                                 "sharding": {"kind": "complete", "ranks": ranks, "counts": [1] * total, "total": total}}],
                    "pinned_rank": ranks[-1], "softmax_axis": 0, "global_softmax_reduced": True})
        op_id += 1
        out_val = next_val
        next_val += 1
    else:
        ops.append({"id": op_id, "kind": "add", "operands": [stage_vals[0], stage_vals[-1]],
                    "results": [{"id": next_val, "bytes": 64}], "pinned_rank": ranks[-1]})
        op_id += 1
        out_val = next_val
        next_val += 1

    payload = {
        "mode": "plan_and_verify",
        "mesh": {"axes": axes},
        "inputs": inputs,
        "ops": ops,
        "outputs": [{"val_id": out_val, "rank": ranks[-1]}],
        "hard_pins": [[op["id"], op["pinned_rank"]] for op in ops],
        "stages": next((ax["size"] for ax in axes if ax["name"] == "pp"), 1),
    }
    if binding is not None:
        payload["mesh"]["binding"] = binding
    return payload


class DistributedCompileRegressionTests(unittest.TestCase):
    def _dist_check(self, payload):
        proc = subprocess.run([str(ARGS.dist_check)], input=json.dumps(payload).encode(), capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace")[:400])
        return json.loads(proc.stdout.decode())

    def test_01_real_pp_tp_dp_sharding_and_all_reduce_synthesis(self):
        # 1. PP2xTP2 real sharding & AllReduce synthesis on H = ReLU(X @ W), Y = H @ U + X.
        g_pp_tp = dist_base.pp_tp_mesh_onnx()
        raw_pp_tp = g_pp_tp.SerializeToString(deterministic=True)
        rng = np.random.default_rng(701)
        x_val = rng.integers(-2, 3, size=(2, 4)).astype(np.float32)
        y_ref = ReferenceEvaluator(g_pp_tp).run(None, {"x": x_val})[0]

        verified_ir2 = None
        for profile in ("mini", "ref"):
            for mode in ("mandatory", "selected"):
                rc, err, ir2, phys, man = _compile_to_manifest(
                    profile, mode, raw_pp_tp, dist_opts="mode=constrained mesh=pp:2,tp:2"
                )
                self.assertEqual(rc, 0, f"{profile}/{mode} failed: {err[:300]}")
                if profile == "mini" and verified_ir2 is None:
                    verified_ir2 = ir2
                dist_blk = _extract_attr_block(ir2, "tsp.distribution")
                self.assertIsNotNone(dist_blk, f"missing tsp.distribution on {profile}/{mode}")
                self.assertIn("sharding = [", dist_blk, f"missing sharding descriptors on {profile}/{mode}")
                self.assertIn('axis = "tp"', dist_blk, f"missing axis = \"tp\" in sharding on {profile}/{mode}")
                self.assertIn('kind = "complete"', dist_blk, f"missing column-sharded complete descriptor on {profile}/{mode}")
                self.assertIn('kind = "partial"', dist_blk, f"missing row-sharded partial descriptor on {profile}/{mode}")
                self.assertTrue(
                    any(sz in dist_blk for sz in ("bytes = 32 : i64", "bytes = 48 : i64", "bytes = 96 : i64")),
                    f"expected real tensor byte sizes rather than hardcoded 4B in {dist_blk[:300]}",
                )
                self.assertIn("collectives = [", dist_blk, f"missing synthesized collectives in {profile}/{mode}")
                self.assertIn('op = "all_reduce"', dist_blk)
                self.assertIn("ranks = array<i64: 2, 3>", dist_blk)
                self.assertRegex(phys, r"tsp_part\.all_reduce.*chips \[2, 3\]")

                # Axis-differentiation negative control: mesh=pp:4 must NOT synthesize tsp_part.all_reduce.
                rc_pp, err_pp, _, phys_pp, _ = _compile_to_manifest(
                    profile, mode, raw_pp_tp, dist_opts="mode=constrained mesh=pp:4"
                )
                self.assertEqual(rc_pp, 0, f"mesh=pp:4 failed on {profile}/{mode}: {err_pp[:300]}")
                self.assertNotIn("tsp_part.all_reduce", phys_pp)

                _run_iss_manifest(profile, man, [x_val], [y_ref], rtol=1e-5, atol=1e-5, check_all_compute=True)

        # 2. DP2 real batch sharding on batched MatMul(X, W) ([2, 4] @ [4, 4]).
        w_dp = rng.integers(-2, 3, size=(4, 4)).astype(np.float32)
        g_dp = model(
            [h.make_node("MatMul", ["x", "w"], ["y"])],
            [tensor("x", [2, 4], T.FLOAT)],
            [tensor("y", [2, 4], T.FLOAT)],
            [nh.from_array(w_dp, "w")],
        )
        raw_dp = g_dp.SerializeToString(deterministic=True)
        y_dp_ref = ReferenceEvaluator(g_dp).run(None, {"x": x_val})[0]
        rc_dp, err_dp, ir2_dp, _, man_dp = _compile_to_manifest(
            "mini", "selected", raw_dp, dist_opts="mode=constrained mesh=dp:2"
        )
        self.assertEqual(rc_dp, 0, f"mesh=dp:2 failed: {err_dp[:300]}")
        dist_dp = _extract_attr_block(ir2_dp, "tsp.distribution")
        self.assertIsNotNone(dist_dp)
        self.assertIn('axis = "dp"', dist_dp)
        self.assertTrue("counts = array<i64: 1, 1>" in dist_dp or "total = 2 : i64" in dist_dp, dist_dp)
        _run_iss_manifest("mini", man_dp, [x_val], [y_dp_ref], rtol=1e-5, atol=1e-5, check_all_compute=True)

        # 3. Structural duplicated_partial rejection without manual attribute.
        self.assertIsNotNone(verified_ir2)
        mutated_ir2, n_sub = re.subn(r",\s*collectives = \[[^\]]*\{[^}]*\}[^\]]*\]", "", verified_ir2, count=1)
        if n_sub == 0:
            mutated_ir2, n_sub = re.subn(r"collectives = \[.*?\]\s*,\s*", "", verified_ir2, count=1, flags=re.S)
        self.assertEqual(n_sub, 1, "failed to strip synthesized collectives array from IR-2")
        bad_dup = subprocess.run([str(ARGS.opt), "--tspc-machine=mini", "--verify-roundtrip"],
                                 input=mutated_ir2.encode(), capture_output=True)
        self.assertNotEqual(bad_dup.returncode, 0, "accepted unreduced partial consumer without manual duplicated_partial_ops")
        self.assertIn("partial", bad_dup.stderr.decode(errors="replace").lower())

    def test_02_all_10_axis_pairs_and_dist_feasibility_bugs(self):
        configs = [
            ("pp:4", [{"name": "pp", "size": 4}], [2, 0, 3, 1], 4),
            ("tp:4", [{"name": "tp", "size": 4}], [3, 1, 0, 2], 4),
            ("ep:4", [{"name": "ep", "size": 4}], [1, 3, 2, 0], 4),
            ("cp:2", [{"name": "cp", "size": 2}], [1, 0], 2),
            ("dp:2", [{"name": "dp", "size": 2}], [0, 1], 2),
            ("pp2_tp2", [{"name": "pp", "size": 2}, {"name": "tp", "size": 2}], [2, 0, 3, 1], 4),
            ("pp2_ep2", [{"name": "pp", "size": 2}, {"name": "ep", "size": 2}], [3, 2, 1, 0], 4),
            ("pp2_cp2", [{"name": "pp", "size": 2}, {"name": "cp", "size": 2}], [1, 3, 0, 2], 4),
            ("pp2_dp2", [{"name": "pp", "size": 2}, {"name": "dp", "size": 2}], [2, 3, 0, 1], 4),
            ("tp2_ep2", [{"name": "tp", "size": 2}, {"name": "ep", "size": 2}], [2, 3, 0, 1], 4),
            ("tp2_cp2", [{"name": "tp", "size": 2}, {"name": "cp", "size": 2}], [1, 0, 3, 2], 4),
            ("tp2_dp2", [{"name": "tp", "size": 2}, {"name": "dp", "size": 2}], [0, 2, 1, 3], 4),
            ("ep2_cp2", [{"name": "ep", "size": 2}, {"name": "cp", "size": 2}], [3, 1, 2, 0], 4),
            ("ep2_dp2", [{"name": "ep", "size": 2}, {"name": "dp", "size": 2}], [1, 2, 0, 3], 4),
            ("cp2_dp2", [{"name": "cp", "size": 2}, {"name": "dp", "size": 2}], [1, 0, 3, 2], 4),
            ("pp2_tp2_ep2", [{"name": "pp", "size": 2}, {"name": "tp", "size": 2}, {"name": "ep", "size": 2}],
             [7, 5, 3, 1, 6, 4, 2, 0], 8),
        ]
        for label, axes, binding, total in configs:
            spec = _make_axis_graph_spec(label, axes, binding=binding)
            res = self._dist_check(spec)
            self.assertEqual(res["verdict"], "Feasible", (label, res))
            self.assertEqual(res["used_chips"], total, (label, res))
            self.assertTrue(res["reconstruction_verified"], (label, res))
            self.assertTrue(res["communicator_verified"], (label, res))
            self.assertEqual(set(res["placement"]), set(range(total)), (label, res["placement"]))

        # 2-hop call_schedule cycle negative control (0 -> 1 -> 0).
        base = _make_axis_graph_spec("dp:2", [{"name": "dp", "size": 2}])
        good = self._dist_check(base)
        self.assertEqual(good["verdict"], "Feasible")
        cyc_spec = json.loads(json.dumps(base))
        cyc_spec["call_schedule"] = [
            {"call_id": 0, "region": "r0", "alloc_id": 0, "state_gen": 0, "predecessor_calls": [1]},
            {"call_id": 1, "region": "r1", "alloc_id": 1, "state_gen": 0, "predecessor_calls": [0]},
        ]
        r_cyc = self._dist_check({
            "mode": "verify_reconstruction",
            "spec": cyc_spec,
            "candidate": {
                "used_chips": good["used_chips"],
                "placement": good["placement"],
                "transfers": good["transfers"],
                "outputs": cyc_spec["outputs"],
            },
        })
        self.assertFalse(r_cyc["valid"], f"accepted 2-hop call_schedule cycle: {r_cyc}")
        self.assertTrue("cycl" in r_cyc["reason"].lower(), r_cyc)

        # Unused empty mesh ranks negative control: 8-rank mesh using only ranks 0..3.
        unused_spec = {
            "mode": "plan_and_verify",
            "mesh": {
                "axes": [{"name": "pp", "size": 2}, {"name": "tp", "size": 2}, {"name": "ep", "size": 2}],
                "binding": [7, 5, 3, 1, 6, 4, 2, 0],
            },
            "inputs": [{"id": 0, "bytes": 64, "owner": 0}],
            "ops": [
                {"id": 0, "kind": "add", "operands": [0], "results": [{"id": 1, "bytes": 64}], "pinned_rank": 0},
                {"id": 1, "kind": "add", "operands": [1], "results": [{"id": 2, "bytes": 64}], "pinned_rank": 1},
                {"id": 2, "kind": "add", "operands": [2], "results": [{"id": 3, "bytes": 64}], "pinned_rank": 2},
                {"id": 3, "kind": "add", "operands": [3], "results": [{"id": 4, "bytes": 64}], "pinned_rank": 3},
            ],
            "outputs": [{"val_id": 4, "rank": 3}],
            "hard_pins": [[0, 0], [1, 1], [2, 2], [3, 3]],
            "stages": 2,
        }
        r_unused = self._dist_check(unused_spec)
        self.assertNotEqual(r_unused["verdict"], "Feasible", f"empty mesh ranks 4..7 marked Feasible: {r_unused}")
        self.assertEqual(r_unused["used_chips"], 4, f"expected active used_chips=4, got {r_unused}")

    def test_03_manual_explicit_placement_state_pool_integrity_and_honest_verdicts(self):
        # 1. Manual mode=explicit placement must NOT silently move ops under overflow.
        lanes = d.PROFILES["mini"]
        g_fan = dist_base.fanout_feedback_onnx(lanes)
        raw_fan = g_fan.SerializeToString(deterministic=True)
        rng = np.random.default_rng(703)
        x_f = rng.integers(-4, 5, (1, lanes)).astype(np.float32)
        y_f = rng.integers(-4, 5, (1, lanes)).astype(np.float32)
        z_f = ReferenceEvaluator(g_fan).run(None, {"x": x_f, "y": y_f})[0]

        rc_exp, err_exp, _, _, _ = _compile_to_manifest(
            "mini", "selected", raw_fan,
            dist_opts="mode=explicit ranks=0,1 placement=0,0,0,0,0,1,1,1 outputs=1",
            schedule_opts="sram-words=6",
        )
        self.assertNotEqual(rc_exp, 0, "mode=explicit silently moved manually placed ops instead of failing")

        # Contrast: mode=constrained DOES repartition non-pinned ops and preserves pins 0 & 6.
        rc_con, err_con, _, phys_con, man_con = _compile_to_manifest(
            "mini", "selected", raw_fan,
            dist_opts="mode=constrained ranks=0,1 pins=0:0,6:1 placement=0,0,0,0,0,1,1,1 outputs=1",
            schedule_opts="sram-words=6",
        )
        self.assertEqual(rc_con, 0, f"mode=constrained feedback failed: {err_con[:300]}")
        m_rr = re.search(r"repartition_rounds = (\d+)", phys_con)
        self.assertTrue(m_rr and int(m_rr.group(1)) >= 1, phys_con[-400:])
        _run_iss_manifest("mini", man_con, [x_f, y_f], [z_f], rtol=1e-4, atol=1e-4)

        # 2. State-pool integrity + conflict feedback on PyTorch StateFanout across 3 dev.restart() steps.
        class StateFanout(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("acc", torch.zeros(16, dtype=torch.float32))

            def forward(self, x, y):
                before = self.acc.clone()
                t0 = x + y
                t1 = x - y
                t2 = x * y
                t3 = t0 + x
                t4 = t1 - y
                self.acc.add_(t0)
                after = self.acc.clone()
                s01 = t0 + t1
                s23 = t2 + t3
                s4a = t4 + after
                return before, after, s01 + s23 + s4a

        init_acc = rng.integers(-3, 4, size=(16,)).astype(np.float32)
        mod = StateFanout()
        mod.acc.copy_(torch.from_numpy(init_acc))
        ep = torch.export.export(mod, (torch.zeros(16), torch.ones(16)))
        buf = io.BytesIO()
        torch.export.save(ep, buf)
        ep_bytes = buf.getvalue()

        step_inputs = [
            (rng.integers(-3, 4, size=(16,)).astype(np.float32), rng.integers(-3, 4, size=(16,)).astype(np.float32))
            for _ in range(3)
        ]
        eager = StateFanout()
        eager.acc.copy_(torch.from_numpy(init_acc))
        step_refs = []
        for sx, sy in step_inputs:
            with torch.no_grad():
                b_ref, a_ref, o_ref = eager(torch.from_numpy(sx.copy()), torch.from_numpy(sy.copy()))
            step_refs.append((sx, sy, [b_ref.numpy(), a_ref.numpy(), o_ref.numpy()]))

        for mode in ("mandatory", "selected"):
            rc_st, err_st, _, phys_st, man_st = _compile_to_manifest(
                "mini", mode, ep_bytes, format_name="export",
                dist_opts="mode=constrained ranks=0,1 placement=0,0,0,0,0,0,0,0,0,0,0,1,1,1 outputs=0,0,1",
                schedule_opts="sram-words=8",
            )
            self.assertEqual(rc_st, 0, f"StateFanout/{mode} sram-words=8 failed: {err_st[:300]}")
            commit_chips = {int(c) for c in re.findall(r"tsp_tile\.commit .*?tsp_part\.chip = (\d+)", phys_st)}
            self.assertEqual(len(commit_chips), 1, f"state pool commits split across chips: {commit_chips}")

            asm = os.environ["OTS_ASM"]
            elfs = [iss.assemble(ch["assembly"], asm) for ch in man_st["chip"]]
            dev = iss.load_binding().System("mini", man_st["chips"], link_latency=209)
            for c, elf in enumerate(elfs):
                dev.load_object(c, elf)
            for c, ch in enumerate(man_st["chip"]):
                for w in ch["text_words"]:
                    dev.write_words(c, w["slice"], w["addr"], bytes.fromhex(w["hex"]))
                for p in ch["preload"]:
                    if p["kind"] == "const":
                        vec = np.frombuffer(bytes.fromhex(p["hex"]), d.DTYPES[p["home"]["dtype"]])
                        for sl, pl in zip(p["home"]["slices"], iss.planes(vec), strict=True):
                            dev.write_words(c, sl, p["home"]["addr"], pl)
            for c, ch in enumerate(man_st["chip"]):
                for a in ch["args"]:
                    if a["index"] == 0:
                        for sl, pl in zip(a["home"]["slices"], iss.planes(init_acc), strict=True):
                            dev.write_words(c, sl, a["home"]["addr"], pl)
            for step_i, (sx, sy, refs_i) in enumerate(step_refs):
                if step_i > 0:
                    dev.restart()
                for c, ch in enumerate(man_st["chip"]):
                    for a in ch["args"]:
                        if a["index"] in (1, 2):
                            val = sx if a["index"] == 1 else sy
                            for sl, pl in zip(a["home"]["slices"], iss.planes(val), strict=True):
                                dev.write_words(c, sl, a["home"]["addr"], pl)
                out = dev.run()
                self.assertEqual(out["reason"], "done", out)
                for oi, exp in enumerate(refs_i):
                    rh = man_st["results"][oi]
                    got = iss.from_planes([dev.read_words(rh["chip"], sl, rh["home"]["addr"], 1) for sl in rh["home"]["slices"]], np.float32)
                    np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5, strict=True)

        # 3. Honest PlanningUnresolved vs PhysicalImpossibility when all ops are hard-pinned.
        rc_unres, err_unres, _, _, _ = _compile_to_manifest(
            "mini", "selected", raw_fan,
            dist_opts="mode=constrained ranks=0,1 pins=0:0,1:0,2:0,3:0,4:0,5:0,6:0,7:0 placement=0,0,0,0,0,0,0,0 outputs=0",
            schedule_opts="sram-words=3",
        )
        self.assertNotEqual(rc_unres, 0)
        self.assertIn("PlanningUnresolved", err_unres, f"expected PlanningUnresolved at sram-words=3, got: {err_unres[:300]}")
        self.assertNotIn("PhysicalImpossibility", err_unres)

        rc_imp, err_imp, _, _, _ = _compile_to_manifest(
            "mini", "selected", raw_fan,
            dist_opts="mode=constrained ranks=0,1 pins=0:0,1:0,2:0,3:0,4:0,5:0,6:0,7:0 placement=0,0,0,0,0,0,0,0 outputs=0",
            schedule_opts="sram-words=1",
        )
        self.assertNotEqual(rc_imp, 0)
        self.assertIn("PhysicalImpossibility", err_imp, f"expected PhysicalImpossibility at sram-words=1, got: {err_imp[:300]}")

    def test_04_all_to_all_uneven_counts_multivec_capacity_and_embedded_iss(self):
        rng = np.random.default_rng(704)

        # 1. all_to_all with uneven & zero counts [1, 2, 0, 0, 1, 1, 1, 0, 1] across chips [2, 0, 1].
        a2a_uneven = (
            "module {\n"
            "  func.func @tile(%a0: vector<16xf32>, %a1: vector<16xf32>, %a2: vector<16xf32>,\n"
            "                  %a3: vector<16xf32>, %a4: vector<16xf32>, %a5: vector<16xf32>,\n"
            "                  %a6: vector<16xf32>) -> (vector<16xf32>, vector<16xf32>, vector<16xf32>,\n"
            "                                         vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>) {\n"
            '    %r:7 = tsp_part.all_to_all %a0, %a1, %a2, %a3, %a4, %a5, %a6 chips [2, 0, 1] '
            'counts [1, 2, 0, 0, 1, 1, 1, 0, 1] algo "direct" : '
            "(vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>) -> "
            "(vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>)\n"
            "    return %r#0, %r#1, %r#2, %r#3, %r#4, %r#5, %r#6 : vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>\n"
            "  }\n}\n"
        )
        ins_u = [rng.integers(-5, 6, size=(16,)).astype(np.float32) for _ in range(7)]
        exp_u = [ins_u[0], ins_u[5], ins_u[1], ins_u[2], ins_u[3], ins_u[4], ins_u[6]]
        for mode in ("mandatory", "selected"):
            rc, err, _, _, man = _compile_to_manifest(
                "mini", mode, a2a_uneven.encode(), format_name="stablehlo",
                dist_opts="mode=explicit ranks=0,1,2 inputs=2,2,2,0,0,1,1 outputs=2,2,0,0,0,1,1 placement=2,2",
            )
            self.assertEqual(rc, 0, f"uneven all_to_all {mode} failed: {err[:300]}")
            _run_iss_manifest("mini", man, ins_u, exp_u, rtol=1e-5, atol=1e-5)

        # 2. Embedded collective chain with all_reduce -> reduce_scatter -> all_gather -> all_to_all(counts) -> arith.addf.
        emb = (
            "module {\n"
            "  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> (vector<16xf32>, vector<16xf32>) {\n"
            '    %r:2 = tsp_part.all_reduce %a, %b chips [0, 1] kind "add" tree "balanced" : (vector<16xf32>, vector<16xf32>) -> (vector<16xf32>, vector<16xf32>)\n'
            '    %s = tsp_part.reduce_scatter %r#0, %r#1 chips [0, 1] kind "add" tree "balanced" counts [0, 1] : (vector<16xf32>, vector<16xf32>) -> vector<16xf32>\n'
            '    %g:2 = tsp_part.all_gather %s chips [0, 1] counts [0, 1] : (vector<16xf32>) -> (vector<16xf32>, vector<16xf32>)\n'
            '    %t:4 = tsp_part.all_to_all %g#0, %a, %r#0, %g#1 chips [0, 1] counts [2, 1, 0, 1] : (vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>) -> (vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>)\n'
            "    %z0 = arith.addf %t#0, %t#1 : vector<16xf32>\n"
            "    %z1 = arith.addf %t#2, %t#3 : vector<16xf32>\n"
            "    return %z0, %z1 : vector<16xf32>, vector<16xf32>\n"
            "  }\n}\n"
        )
        ea = rng.integers(-4, 5, size=(16,)).astype(np.float32)
        eb = rng.integers(-4, 5, size=(16,)).astype(np.float32)
        ez0 = np.float32(2.0) * (ea + eb) + ea
        ez1 = np.float32(3.0) * (ea + eb)
        for mode in ("mandatory", "selected"):
            rc, err, _, _, man = _compile_to_manifest(
                "mini", mode, emb.encode(), format_name="stablehlo",
                dist_opts="mode=explicit ranks=0,1 inputs=0,1 outputs=0,1 placement=0,0,0,0,0,1,0",
            )
            self.assertEqual(rc, 0, f"embedded all_to_all chain {mode} failed: {err[:300]}")
            _run_iss_manifest("mini", man, [ea, eb], [ez0, ez1], rtol=1e-5, atol=1e-5)

        # 3. Sub-lane logical capacity preservation on vector<5xf32> (mini VL=16).
        sublane = (
            "module {\n"
            "  func.func @tile(%a: vector<5xf32>, %b: vector<5xf32>) -> (vector<5xf32>, vector<5xf32>) {\n"
            '    %r:2 = tsp_part.all_reduce %a, %b chips [0, 1] kind "add" tree "balanced" : (vector<5xf32>, vector<5xf32>) -> (vector<5xf32>, vector<5xf32>)\n'
            "    return %r#0, %r#1 : vector<5xf32>, vector<5xf32>\n"
            "  }\n}\n"
        )
        s0 = rng.integers(-5, 6, size=(5,)).astype(np.float32)
        s1 = rng.integers(-5, 6, size=(5,)).astype(np.float32)
        rc, err, _, _, man_sub = _compile_to_manifest(
            "mini", "selected", sublane.encode(), format_name="stablehlo",
            dist_opts="mode=explicit ranks=0,1 inputs=0,1 outputs=0,1 placement=0,0",
        )
        self.assertEqual(rc, 0, f"sub-lane collective failed: {err[:300]}")
        for entry in man_sub["vector_abi"]["outputs"]:
            self.assertEqual(entry[2], 5, f"logical capacity corrupted to {entry[2]} instead of 5: {man_sub['vector_abi']}")
        _run_iss_manifest("mini", man_sub, [s0, s1], [s0 + s1, s0 + s1], rtol=1e-5, atol=1e-5)

        # 4a. Multi-vector collective on vector<32xf32> (2 physical vectors on mini VL=16).
        multivec = (
            "module {\n"
            "  func.func @tile(%a: vector<32xf32>, %b: vector<32xf32>) -> (vector<32xf32>, vector<32xf32>) {\n"
            '    %r:2 = tsp_part.all_reduce %a, %b chips [0, 1] kind "add" tree "balanced" : (vector<32xf32>, vector<32xf32>) -> (vector<32xf32>, vector<32xf32>)\n'
            "    return %r#0, %r#1 : vector<32xf32>, vector<32xf32>\n"
            "  }\n}\n"
        )
        m0 = rng.integers(-4, 5, size=(32,)).astype(np.float32)
        m1 = rng.integers(-4, 5, size=(32,)).astype(np.float32)
        rc, err, _, _, man_mv = _compile_to_manifest(
            "mini", "selected", multivec.encode(), format_name="stablehlo",
            dist_opts="mode=explicit ranks=0,1 inputs=0,1 outputs=0,1 placement=0,0",
        )
        self.assertEqual(rc, 0, f"multi-vector collective failed: {err[:300]}")
        _run_iss_manifest("mini", man_mv, [m0, m1], [m0 + m1, m0 + m1], rtol=1e-5, atol=1e-5)

        # 4b. Integer vector<16xi32> collective on 2-chip ISS.
        ivec = (
            "module {\n"
            "  func.func @tile(%a: vector<16xi32>, %b: vector<16xi32>) -> (vector<16xi32>, vector<16xi32>, vector<16xi32>, vector<16xi32>) {\n"
            '    %r:4 = tsp_part.all_gather %a, %b chips [0, 1] counts [1, 1] : (vector<16xi32>, vector<16xi32>) -> (vector<16xi32>, vector<16xi32>, vector<16xi32>, vector<16xi32>)\n'
            "    return %r#0, %r#1, %r#2, %r#3 : vector<16xi32>, vector<16xi32>, vector<16xi32>, vector<16xi32>\n"
            "  }\n}\n"
        )
        i0 = rng.integers(-200, 200, size=(16,), dtype=np.int32)
        i1 = rng.integers(-200, 200, size=(16,), dtype=np.int32)
        rc, err, _, _, man_iv = _compile_to_manifest(
            "mini", "selected", ivec.encode(), format_name="stablehlo",
            dist_opts="mode=explicit ranks=0,1 inputs=0,1 outputs=0,0,1,1 placement=0,0",
        )
        self.assertEqual(rc, 0, f"i32 collective failed: {err[:300]}")
        _run_iss_manifest("mini", man_iv, [i0, i1], [i0, i1, i0, i1])

    def test_05_independent_timing_with_coupled_collective_group(self):
        rng = np.random.default_rng(705)
        ind_coll = (
            "module {\n"
            "  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {\n"
            "    %a1 = arith.addf %a, %a : vector<16xf32>\n"
            "    %b1 = arith.addf %b, %b : vector<16xf32>\n"
            '    %r:2 = tsp_part.all_reduce %a1, %b1 chips [0, 1] kind "add" tree "balanced" : (vector<16xf32>, vector<16xf32>) -> (vector<16xf32>, vector<16xf32>)\n'
            "    %z = arith.mulf %r#0, %a : vector<16xf32>\n"
            "    return %z : vector<16xf32>\n"
            "  }\n}\n"
        )
        va = rng.integers(-4, 5, size=(16,)).astype(np.float32)
        vb = rng.integers(-4, 5, size=(16,)).astype(np.float32)
        vz_ref = (np.float32(2.0) * va + np.float32(2.0) * vb) * va
        asm = os.environ["OTS_ASM"]

        for mode in ("mandatory", "selected"):
            rc, err, _, _, man = _compile_to_manifest(
                "mini", mode, ind_coll.encode(), format_name="stablehlo",
                dist_opts="mode=explicit timing=independent ranks=0,1 inputs=0,1 outputs=0 placement=0,1,0,0,0",
            )
            self.assertEqual(rc, 0, f"independent timing with coupled collective ({mode}) failed: {err[:300]}")
            self.assertEqual(man.get("format"), "opentsp.independent-groups.v1")
            coupled = [grp for grp in man["groups"] if len(grp["chip"]) >= 2]
            self.assertTrue(coupled, f"expected coupled multi-chip group inside independent_groups: {man}")
            self.assertTrue(any(grp.get("plane_hops", 0) > 0 and grp.get("topology") for grp in coupled), coupled)

            captured = {}
            initial = {0: va, 1: vb}
            for grp in man["groups"]:
                chips = grp["chip"]
                if len(chips) == 1:
                    dev = iss.Machine("mini")
                    ch = chips[0]
                    for w in ch["text_words"]:
                        dev.write_words(w["slice"], w["addr"], bytes.fromhex(w["hex"]))
                    for p in ch["preload"]:
                        if p["kind"] == "const":
                            vec = np.frombuffer(bytes.fromhex(p["hex"]), d.DTYPES[p["home"]["dtype"]])
                            dev.write_vec(p["home"]["slices"], p["home"]["addr"], vec)
                    for a in ch["args"]:
                        gid = a["global_index"]
                        val_vec = captured[gid] if gid in captured else initial[gid]
                        dev.write_vec(a["home"]["slices"], a["home"]["addr"], val_vec)
                    elf = iss.assemble(ch["assembly"], asm)
                    res_run = dev.run(elf)
                    self.assertFalse(isinstance(res_run, tuple) and len(res_run) > 2 and res_run[2], res_run)
                    for prod in grp.get("produces", []):
                        rh = prod["home"]
                        captured[prod["global_value"]] = dev.read_vec(rh["slices"], rh["addr"], d.DTYPES[rh["dtype"]])
                else:
                    K = len(chips)
                    sys_dev = iss.load_binding().System("mini", K, link_latency=209)
                    sys_dev.observe_link_receives()
                    elfs = [iss.assemble(ch["assembly"], asm) for ch in chips]
                    for c, elf in enumerate(elfs):
                        sys_dev.load_object(c, elf)
                    for c, ch in enumerate(chips):
                        for w in ch["text_words"]:
                            sys_dev.write_words(c, w["slice"], w["addr"], bytes.fromhex(w["hex"]))
                        for p in ch["preload"]:
                            if p["kind"] == "const":
                                vec = np.frombuffer(bytes.fromhex(p["hex"]), d.DTYPES[p["home"]["dtype"]])
                                for sl, pl in zip(p["home"]["slices"], iss.planes(vec), strict=True):
                                    sys_dev.write_words(c, sl, p["home"]["addr"], pl)
                        for a in ch["args"]:
                            gid = a["global_index"]
                            val_vec = captured[gid] if gid in captured else initial[gid]
                            for sl, pl in zip(a["home"]["slices"], iss.planes(val_vec), strict=True):
                                sys_dev.write_words(c, sl, a["home"]["addr"], pl)
                    res_sys = sys_dev.run()
                    self.assertEqual(res_sys["reason"], "done", res_sys)
                    rx = sum(len(sys_dev.drain_link_receives(c)) for c in range(K))
                    self.assertEqual(rx, grp["plane_hops"])
                    self.assertGreater(rx, 0)
                    for prod in grp.get("produces", []):
                        rc_chip = prod.get("chip", 0)
                        rh = prod["home"]
                        captured[prod["global_value"]] = iss.from_planes(
                            [sys_dev.read_words(rc_chip, sl, rh["addr"], 1) for sl in rh["slices"]],
                            d.DTYPES[rh["dtype"]],
                        )
            final_id = man["final_result_ids"][0]
            np.testing.assert_allclose(captured[final_id], vz_ref, rtol=1e-4, atol=1e-4, strict=True)

    def _run_exact(self, profile, mode, graph, x, mesh, **run):
        rc, err, ir2, phys, man = _compile_to_manifest(
            profile, mode, graph.SerializeToString(deterministic=True), dist_opts=f"mode=constrained mesh={mesh}")
        self.assertEqual(rc, 0, err[:600])
        _run_iss_manifest(profile, man, [x], ReferenceEvaluator(graph).run(None, {"x": x}), rtol=0, atol=0, **run)
        return ir2, phys

    def _assert_rejected(self, ir2, old, new, reason):
        """The verifier accepts `ir2` unedited and refuses `ir2` after one non-empty edit."""
        self.assertTrue(old, "empty edit target")
        self.assertNotEqual(old, new, f"no-op edit specification: {old}")
        self.assertIn(old, ir2, f"nothing to edit: {old}")
        mutated = ir2.replace(old, new, 1)
        self.assertNotEqual(mutated, ir2, f"nothing to edit: {old}")
        for text, accepted in ((ir2, True), (mutated, False)):
            check = subprocess.run([str(ARGS.opt), "--tspc-machine=mini", "--verify-roundtrip"],
                                   input=text.encode(), capture_output=True)
            stderr = check.stderr.decode(errors="replace")
            self.assertEqual(check.returncode == 0, accepted, stderr[:600])
            if not accepted:
                self.assertIn(reason, stderr)

    def test_06_every_mesh_axis_cuts_the_graph_and_every_chip_computes(self):
        graph = dist_base.pp_tp_mesh_onnx()
        x = np.random.default_rng(311).integers(-3, 4, size=(2, 4)).astype(np.float32)
        for mesh in ("pp:2,tp:2", "tp:2,dp:2", "dp:2,tp:2", "tp:2,ep:2", "tp:2,cp:2", "pp:2,tp:2,dp:2"):
            for profile in ("mini", "ref"):
                for mode in ("mandatory", "selected"):
                    with self.subTest(mesh=mesh, profile=profile, mode=mode):
                        ir2, phys = self._run_exact(profile, mode, graph, x, mesh, check_all_compute=True)
                        dist = _extract_attr_block(ir2, "tsp.distribution")
                        cut_axes = set(re.findall(r'axis = "([a-z*]+)"', dist))
                        self.assertEqual(cut_axes, {axis.split(":")[0] for axis in mesh.split(",")} - {"pp"})
                        self.assertNotIn("unsharded_axes", dist)
                        self.assertNotIn("idle_ranks", dist)
                        # One reduction for each half of the batch, or for the whole batch.
                        rows = 1 if mesh == "pp:2,tp:2" else 2
                        self.assertEqual(len(set(re.findall(r"tsp_part\.all_reduce.*?chips (\[[^\]]*\])", phys))), rows)

    def test_07_what_a_mesh_cannot_cut_is_stated(self):
        # One row and one column: nothing to cut, and one operation leaves a chip with no work.
        x = np.array([[3, -2, 1, 5]], np.float32)
        graph = model([h.make_node("MatMul", ["x", "w"], ["y"])], [tensor("x", [1, 4], T.FLOAT)],
                      [tensor("y", [1, 1], T.FLOAT)], [nh.from_array(np.arange(4, dtype=np.float32).reshape(4, 1), "w")])
        ir2, _ = self._run_exact("mini", "selected", graph, x, "tp:2,dp:2")
        dist = _extract_attr_block(ir2, "tsp.distribution")
        self.assertIn('unsharded_axes = ["tp", "dp"]', dist)
        self.assertIn("idle_ranks = array<i64: 1, 2, 3>", dist)
        reason = "unsharded axes or idle ranks differ"
        self._assert_rejected(ir2, 'unsharded_axes = ["tp", "dp"]', 'unsharded_axes = ["tp"]', reason)
        self._assert_rejected(ir2, "idle_ranks = array<i64: 1, 2, 3>", "idle_ranks = array<i64: 1, 2>", reason)

    def test_08_residual_maps_do_not_depend_on_operand_order(self):
        identity = nh.from_array(np.eye(4, dtype=np.float32), "w")
        for rows in (2, 3, 4):
            x = np.random.default_rng(rows).integers(-9, 10, size=(rows, 4)).astype(np.float32)
            for op, operands in (("Add", ["m", "x"]), ("Add", ["x", "m"]), ("Sub", ["m", "x"]), ("Sub", ["x", "m"])):
                graph = model([h.make_node("MatMul", ["x", "w"], ["m"]), h.make_node(op, operands, ["y"])],
                              [tensor("x", [rows, 4], T.FLOAT)], [tensor("y", [rows, 4], T.FLOAT)], [identity])
                for profile in ("mini", "ref"):
                    for mode in ("mandatory", "selected"):
                        with self.subTest(rows=rows, op=op, operands=operands, profile=profile, mode=mode):
                            ir2, _ = self._run_exact(profile, mode, graph, x, "dp:2", check_all_compute=True)
                            self.assertEqual(ir2.count('axis = "dp"'), 2)

    def test_09_sharding_descriptors_are_closed(self):
        raw = dist_base.pp_tp_mesh_onnx().SerializeToString(deterministic=True)
        rc, err, ir2, _, _ = _compile_to_manifest("mini", "selected", raw, dist_opts="mode=constrained mesh=pp:2,tp:2")
        self.assertEqual(rc, 0, err[:600])
        dist_blk = _extract_attr_block(ir2, "tsp.distribution")
        self.assertIsNotNone(dist_blk, "missing tsp.distribution in IR-2")
        sharding_blk = _extract_attr_block(dist_blk, "sharding")
        self.assertIsNotNone(sharding_blk, "missing sharding descriptors in tsp.distribution")
        descriptors = re.findall(r"\{[^{}]+\}", sharding_blk)
        complete_descs = [d for d in descriptors if re.search(r'\bkind\s*=\s*"complete"', d)]
        partial_descs = [d for d in descriptors if re.search(r'\bkind\s*=\s*"partial"', d)]
        self.assertTrue(complete_descs, f"missing complete sharding descriptor in {sharding_blk}")
        self.assertTrue(partial_descs, f"missing partial sharding descriptor in {sharding_blk}")

        comp_desc = complete_descs[0]
        part_desc = partial_descs[0]
        self.assertRegex(comp_desc, r'\bop\s*=\s*\d+\s*:\s*i64')
        self.assertRegex(comp_desc, r'\bvalue\s*=\s*\d+\s*:\s*i64')
        self.assertRegex(part_desc, r'\bop\s*=\s*\d+\s*:\s*i64')
        self.assertRegex(part_desc, r'\bvalue\s*=\s*\d+\s*:\s*i64')

        m_counts = re.search(r"(counts\s*=\s*array<i64:\s*([0-9,\s]+)>)", comp_desc)
        self.assertIsNotNone(m_counts, f"missing counts array in complete descriptor: {comp_desc}")
        orig_counts_attr = m_counts.group(1)
        counts = [int(tok.strip()) for tok in m_counts.group(2).split(",")]
        self.assertTrue(len(counts) >= 2 and all(c > 0 for c in counts), f"counts must be positive: {counts}")
        self.assertEqual(sum(counts), 6, f"expected global dimension sum 6, got {counts}")
        m_total = re.search(r"\btotal\s*=\s*(\d+)\s*:\s*i64", comp_desc)
        if m_total:
            self.assertEqual(int(m_total.group(1)), sum(counts), comp_desc)
        bad_counts = list(counts)
        bad_counts[-1] += 1
        self.assertEqual(sum(bad_counts), sum(counts) + 1)
        bad_counts_attr = "counts = array<i64: " + ", ".join(str(c) for c in bad_counts) + ">"

        def mutate_field(desc, pattern, repl):
            updated, n_hits = re.subn(pattern, repl, desc, count=1)
            self.assertEqual(n_hits, 1, f"expected 1 hit for {pattern!r} in {desc}")
            self.assertNotEqual(updated, desc, f"no-op descriptor edit for {pattern!r}")
            return updated

        mutations = (
            ("complete_axis", comp_desc, mutate_field(comp_desc, r'\baxis\s*=\s*"tp"', 'axis = "unknown"'), "unknown sharding axis"),
            ("partial_kind", part_desc, mutate_field(part_desc, r'\bkind\s*=\s*"partial"', 'kind = "unreduced"'), "unknown sharding kind"),
            ("partial_combine", part_desc, mutate_field(part_desc, r'\bcombine\s*=\s*"add"', 'combine = "max"'), "invalid partial sharding"),
            ("complete_counts_sum", comp_desc, mutate_field(comp_desc, re.escape(orig_counts_attr), bad_counts_attr), "counts sum mismatches"),
            ("complete_dim", comp_desc, mutate_field(comp_desc, r"\bdim\s*=\s*1\s*:\s*i64", "dim = 0 : i64"), "invalid complete sharding"),
        )
        executed = []
        for label, old_desc, new_desc, reason in mutations:
            with self.subTest(mutation=label, reason=reason):
                self._assert_rejected(ir2, old_desc, new_desc, reason)
                executed.append(label)
        self.assertEqual(len(executed), 5, executed)

        # Ensure stale no-op edits fail loudly BEFORE invoking the native verifier.
        with self.assertRaisesRegex(AssertionError, "nothing to edit"):
            self._assert_rejected(ir2, "counts = array<i64: 3, 3>", "counts = array<i64: 3, 4>", "counts sum mismatches")

        rc, err, *_ = _compile_to_manifest("mini", "selected", raw, dist_opts="mode=constrained mesh=pp:2,zz:2")
        self.assertNotEqual(rc, 0)
        self.assertIn("unknown mesh axis 'zz'", err)

    def test_10_unlimited_search_tries_every_placement(self):
        nodes = [
            ("Mul", "x", "x", "v0"), ("Add", "x", "x", "v1"), ("Mul", "v1", "v1", "v2"),
            ("Add", "v1", "v1", "v3"), ("Add", "v1", "v2", "v4"), ("Sub", "v4", "v2", "v5"),
            ("Add", "v3", "v4", "v6"), ("Sub", "v1", "v4", "v7"), ("Sub", "v6", "v7", "v8"),
            ("Add", "v0", "v5", "o0"), ("Add", "o0", "v8", "o1"),
        ]
        lanes = d.PROFILES["mini"]
        result = nodes[-1][3]
        graph = model([h.make_node(op, [a, b], [out]) for op, a, b, out in nodes], [tensor("x", [1, lanes], T.INT32)],
                      [tensor(result, [1, lanes], T.INT32)], [])
        raw = graph.SerializeToString(deterministic=True)

        def schedule(options):
            return _compile_to_manifest("mini", "selected", raw, dist_opts="mode=constrained mesh=pp:2",
                                        schedule_opts=options)

        rc, err, *_ = schedule("sram-words=4")
        self.assertNotEqual(rc, 0)
        self.assertIn("PlanningUnresolved: conflict feedback exhausted budget (128 rounds)", err)
        rc, err, _, phys, manifest = schedule("sram-words=4 search-budget=0")
        self.assertEqual(rc, 0, err[:600])
        rounds = int(re.search(r"repartition_rounds = (\d+)", phys).group(1))
        self.assertGreater(rounds, 128)
        x = np.arange(lanes, dtype=np.int32)[None] - 3
        _run_iss_manifest("mini", manifest, [x], ReferenceEvaluator(graph).run(None, {"x": x}))
        self.assertEqual(schedule(f"sram-words=4 search-budget={rounds}")[0], 0)
        self.assertNotEqual(schedule(f"sram-words=4 search-budget={rounds - 1}")[0], 0)

        # Every placement tried is not a proof of impossibility: each was tried with one schedule.
        rc, err, *_ = schedule("sram-words=3 search-budget=0")
        self.assertNotEqual(rc, 0)
        self.assertIn(f"PlanningUnresolved: no schedule found for any placement of {len(nodes)} operation groups", err)
        self.assertNotIn("PhysicalImpossibility", err)


if __name__ == "__main__":
    unittest.main(argv=UNITTEST_ARGV)
