"""End-to-end distributed compilation, collective execution, feedback repartitioning, and ISS checks."""
import argparse
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator
import torch

import compiler_device_execution as d
from compiler_onnx_import_check import model, tensor
from tspc import collectives, iss
from tspc.driver import run_cycles


def N(op, inputs, outputs, **attrs):
    return h.make_node(op, inputs, outputs, **attrs)


def diamond_onnx(lanes):
    # Forward diamond with skip: s=a+b, l=s*a, r=s-b, u=l-r, z=u+s
    return model(
        [
            N("Add", ["a", "b"], ["s"]),
            N("Mul", ["s", "a"], ["l"]),
            N("Sub", ["s", "b"], ["r"]),
            N("Sub", ["l", "r"], ["u"]),
            N("Add", ["u", "s"], ["z"]),
        ],
        [tensor("a", [1, lanes], T.FLOAT), tensor("b", [1, lanes], T.FLOAT)],
        [tensor("z", [1, lanes], T.FLOAT)],
    )


def chain_onnx(length, lanes):
    nodes = [N("Add", ["x", "y"], ["v0"])]
    for i in range(1, length):
        prev = f"v{i - 1}"
        op = "Add" if i % 3 == 0 else ("Sub" if i % 3 == 1 else "Mul")
        rhs = "x" if i % 2 == 0 else "y"
        nodes.append(N(op, [prev, rhs], [f"v{i}"]))
    return model(
        nodes,
        [tensor("x", [1, lanes], T.FLOAT), tensor("y", [1, lanes], T.FLOAT)],
        [tensor(f"v{length - 1}", [1, lanes], T.FLOAT)],
    )


def fanout_feedback_onnx(lanes):
    # Requires 4 simultaneous Bank-1 live words on a single rank, forcing feedback repartitioning at sram-words=3.
    return model(
        [
            N("Add", ["x", "y"], ["t0"]),
            N("Sub", ["x", "y"], ["t1"]),
            N("Mul", ["x", "y"], ["t2"]),
            N("Add", ["t0", "x"], ["t3"]),
            N("Add", ["t0", "t1"], ["s01"]),
            N("Add", ["t2", "t3"], ["s23"]),
            N("Add", ["s01", "s23"], ["out"]),
        ],
        [tensor("x", [1, lanes], T.FLOAT), tensor("y", [1, lanes], T.FLOAT)],
        [tensor("out", [1, lanes], T.FLOAT)],
    )


def pp_tp_mesh_onnx():
    # Worked PP2xTP2 computation H = ReLU(X @ W), Y = H @ U + X.
    rng = np.random.default_rng(7)
    w = rng.integers(-2, 3, size=(4, 6)).astype(np.float32)
    u = rng.integers(-2, 3, size=(6, 4)).astype(np.float32)
    return model(
        [
            N("MatMul", ["x", "w"], ["xw"]),
            N("Relu", ["xw"], ["h"]),
            N("MatMul", ["h", "u"], ["hu"]),
            N("Add", ["hu", "x"], ["y"]),
        ],
        [tensor("x", [2, 4], T.FLOAT)],
        [tensor("y", [2, 4], T.FLOAT)],
        [nh.from_array(w, "w"), nh.from_array(u, "u")],
    )


class DualStateCounter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("acc", torch.tensor([3.0, -2.0], dtype=torch.float32))

    def forward(self, x):
        before = self.acc.clone()
        self.acc.add_(x)
        after = self.acc.clone()
        return before, after, after + x


def compile_dist_program(args, profile, mode, raw, *, dist_opts, schedule_opts=None, format_name="onnx"):
    import_flags = ["--format=" + format_name]
    root = d.invoke(args.driver, import_flags, raw)
    target = "--tspc-machine=" + profile
    flags = [target, "--tsp-semantics", "--tsp-structure"]
    if mode == "selected":
        flags.append("--tsp-merge")
    dist_flag = "--tsp-distribute" + ("=" + dist_opts if dist_opts else "")
    sched_parts = []
    if mode == "mandatory":
        sched_parts.append("mandatory-only=true")
    if schedule_opts:
        sched_parts.extend(schedule_opts.split())
    sched_flag = "--tsp-schedule" + ("=" + " ".join(sched_parts) if sched_parts else "")
    bc = d.invoke(args.opt, flags + [dist_flag, "--tsp-tile", sched_flag, "--emit-bytecode"], root)
    physical = d.invoke(args.opt, [target, "--verify-roundtrip"], bc).decode()
    asm = os.environ["OTS_ASM"]
    with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as work:
        wpath = Path(work)
        ots_prefix = wpath / "prog"
        man_path = wpath / "prog.json"
        d.invoke(args.sched, ["-", "--machine=" + profile, "-o", ots_prefix, "--ots-asm", asm, "--manifest", man_path],
                 bc)
        manifest = json.loads(man_path.read_text())
        # Materialize assembly texts in manifest before temp dir cleans up.
        if manifest.get("format") == "opentsp.independent-groups.v1":
            for grp in manifest["groups"]:
                if "ots" in grp and "assembly" not in grp:
                    grp["assembly"] = Path(grp["ots"]).read_text()
                for ch in grp.get("chip", []):
                    if "ots" in ch and "assembly" not in ch:
                        ch["assembly"] = Path(ch["ots"]).read_text()
        elif "chip" in manifest:
            for ch in manifest["chip"]:
                if "ots" in ch and "assembly" not in ch:
                    ch["assembly"] = Path(ch["ots"]).read_text()
    return physical, manifest


def encode_abi_vectors(manifest, inputs, reference, lanes, state=None):
    abi = d.signature(inputs, reference, lanes, state=state)
    assert manifest["vector_abi"] == abi, (manifest["vector_abi"], abi)
    in_vals = list(inputs.values())
    vecs = {}
    for i, b in enumerate(abi["inputs"]):
        slot, start, valid = b[:3]
        arr = np.ascontiguousarray(in_vals[slot]).reshape(-1)
        dt = arr.dtype
        data = np.full(lanes, -999, dtype=dt)
        part = arr[start:start + valid]
        data[:part.size] = part
        if part.size < valid:
            data[part.size:valid] = 0
        vecs[i] = data
    return abi, vecs


def preload_and_run_system(profile, manifest, arg_vecs, outputs_meta, expected_refs, abi, state_inits=None,
                           verify_c2c=True, state_reads=None):
    asm = os.environ["OTS_ASM"]
    d.PROFILES[profile]
    elfs = [iss.assemble(c["assembly"], asm) for c in manifest["chip"]]
    opts_list = [{}]
    if manifest["chips"] > 1:
        opts_list = [{"link_latency": 209}, {"link_latency": 228}, {"link_jitter_seed": 7}]
    all_cycles = []
    first_outs = None
    for opts in opts_list:
        dev = iss.load_binding().System(profile, manifest["chips"], **opts)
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
                idx = a["index"]
                if state_inits is not None and idx in state_inits:
                    vec = state_inits[idx]
                else:
                    vec = arg_vecs[idx]
                h_info = a["home"]
                for sl, pl in zip(h_info["slices"], iss.planes(vec), strict=True):
                    dev.write_words(c, sl, h_info["addr"], pl)
        out = dev.run()
        assert out["reason"] == "done", out
        cyc = run_cycles(dev, manifest["chips"])
        assert cyc >= manifest["timing_table"]["schedule_end"], (cyc, manifest["timing_table"]["schedule_end"])
        if manifest["chips"] > 1 and verify_c2c:
            rx = sum(len(dev.drain_link_receives(c)) for c in range(manifest["chips"]))
            assert rx == manifest["plane_hops"] and rx > 0, (rx, manifest["plane_hops"])
        all_cycles.append(cyc)

        # Decode outputs from owning chips with closed 1-to-1 ordered contiguous slice verification.
        ref_vals = list(expected_refs.values())
        res_homes = manifest["results"]
        assert len(res_homes) == len(abi["outputs"]), (len(res_homes), len(abi["outputs"]))
        slot_bufs = {s: np.empty(ref_vals[s].size, dtype=ref_vals[s].dtype) for s in range(len(ref_vals))}
        cursors = {s: 0 for s in range(len(ref_vals))}
        for out_idx, b in enumerate(abi["outputs"]):
            slot, start, valid = b[:3]
            assert 0 <= slot < len(ref_vals), (out_idx, slot, len(ref_vals))
            assert start == cursors[slot] and valid >= 0 and start + valid <= ref_vals[slot].size, (
                out_idx, slot, start, valid, cursors[slot], ref_vals[slot].size
            )
            r_entry = res_homes[out_idx]
            rc = r_entry["chip"]
            rh = r_entry["home"]
            dt = ref_vals[slot].dtype
            vec = iss.from_planes([dev.read_words(rc, sl, rh["addr"], 1) for sl in rh["slices"]], dt)
            slot_bufs[slot][start:start + valid] = vec[:valid]
            cursors[slot] = start + valid
        for s in range(len(ref_vals)):
            assert cursors[s] == ref_vals[s].size, (s, cursors[s], ref_vals[s].size)
        for slot, (name, ref_arr) in enumerate(expected_refs.items()):
            actual = slot_bufs[slot].reshape(ref_arr.shape)
            if actual.dtype.kind == "f":
                np.testing.assert_allclose(actual, ref_arr, rtol=1e-4, atol=1e-4, strict=True)
            else:
                np.testing.assert_array_equal(actual, ref_arr, strict=True)
        if state_reads is not None:
            for c, chip in enumerate(manifest["chip"]):
                for a in chip["args"]:
                    if a["index"] in state_reads:
                        exp = state_reads[a["index"]]
                        rh = a["home"]
                        got_s = iss.from_planes([dev.read_words(c, sl, rh["addr"], 1) for sl in rh["slices"]],
                                                exp.dtype)[:exp.size]
                        np.testing.assert_allclose(got_s, exp, rtol=1e-5, atol=1e-5, strict=True)
        first_outs = slot_bufs
    assert len(set(all_cycles)) == 1, f"latency-dependent cycles: {all_cycles}"
    return all_cycles[0], first_outs


def check_multi_rank_graphs(args):
    out = []
    for profile in d.PROFILES:
        lanes = d.PROFILES[profile]
        g = diamond_onnx(lanes)
        raw = g.SerializeToString(deterministic=True)
        rng = np.random.default_rng(19)
        feeds = {"a": rng.integers(-7, 8, (1, lanes)).astype(np.float32),
                 "b": rng.integers(-7, 8, (1, lanes)).astype(np.float32)}
        ref = {"z": ReferenceEvaluator(g).run(None, feeds)[0]}
        for mode in ("mandatory", "selected"):
            # Explicit 4-rank permuted diamond (ops 0..4 + return; op4 back on rank 0).
            phys, man = compile_dist_program(
                args, profile, mode, raw,
                dist_opts="mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0 binding=2,0,3,1")
            assert man["chips"] == 4 and man["plane_hops"] > 0
            abi, vecs = encode_abi_vectors(man, feeds, ref, lanes)
            cyc, _ = preload_and_run_system(profile, man, vecs, man["results"], ref, abi)
            out.append({"id": f"diamond/{profile}/{mode}", "cycles": cyc, "hops": man["plane_hops"]})

            # Automatic 2-rank pipeline over 6-op residual chain (no manual placement).
            cg = chain_onnx(6, lanes)
            craw = cg.SerializeToString(deterministic=True)
            cfeeds = {"x": feeds["a"], "y": feeds["b"]}
            cref = {cg.graph.output[0].name: ReferenceEvaluator(cg).run(None, cfeeds)[0]}
            _, cman = compile_dist_program(args, profile, mode, craw, dist_opts="mode=automatic auto-ranks=2 stages=2")
            assert cman["chips"] == 2
            cabi, cvecs = encode_abi_vectors(cman, cfeeds, cref, lanes)
            ccyc, _ = preload_and_run_system(profile, cman, cvecs, cman["results"], cref, cabi)
            out.append({"id": f"auto-2rank/{profile}/{mode}", "cycles": ccyc})

            # Constrained PP2xTP2 mesh (pp:2,tp:2 -> 4 ranks) on H=ReLU(X@W), Y=H@U+X.
            mg = pp_tp_mesh_onnx()
            mraw = mg.SerializeToString(deterministic=True)
            x_m = rng.integers(-2, 3, size=(2, 4)).astype(np.float32)
            mref = {"y": ReferenceEvaluator(mg).run(None, {"x": x_m})[0]}
            mphys, mman = compile_dist_program(args, profile, mode, mraw, dist_opts="mode=constrained mesh=pp:2,tp:2")
            assert "tsp_part.all_reduce" in mphys, (
                f"expected mesh=pp:2,tp:2 to synthesize real TP tsp_part.all_reduce on {profile}/{mode}"
            )
            assert mman["chips"] == 4
            mabi, mvecs = encode_abi_vectors(mman, {"x": x_m}, mref, lanes)
            mcyc, _ = preload_and_run_system(profile, mman, mvecs, mman["results"], mref, mabi)
            out.append({"id": f"mesh-pp2tp2/{profile}/{mode}", "cycles": mcyc})
    return out


def check_collectives_end_to_end(args):
    out = []
    for profile in d.PROFILES:
        lanes = d.PROFILES[profile]
        rng = np.random.default_rng(42)
        for mode in ("mandatory", "selected"):
            # 1. AllReduce on permuted ranks [2, 0, 1].
            ar_mlir = collectives.all_reduce([2, 0, 1], 1, lanes=lanes, dtype="f32", kind="add", tree="balanced")
            ar_in = [rng.integers(-5, 6, size=(lanes,)).astype(np.float32) for _ in range(3)]
            ar_ref_one = ar_in[0] + ar_in[1] + ar_in[2]
            ar_feeds = {i: v for i, v in enumerate(ar_in)}
            ar_refs = {i: ar_ref_one for i in range(3)}
            _, ar_man = compile_dist_program(args, profile, mode, ar_mlir.encode(), format_name="stablehlo",
                                             dist_opts="mode=explicit ranks=0,1,2 inputs=2,0,1 outputs=2,0,1 placement=2,2")
            abi, vecs = encode_abi_vectors(ar_man, ar_feeds, ar_refs, lanes)
            cyc, _ = preload_and_run_system(profile, ar_man, vecs, ar_man["results"], ar_refs, abi)
            out.append({"id": f"all_reduce/{profile}/{mode}", "cycles": cyc})

            # 2. ReduceScatter + AllGather with uneven & ZERO owner count [2, 0, 1].
            rs_mlir = collectives.reduce_scatter([2, 0, 1], 3, lanes=lanes, dtype="f16", kind="max",
                                                 tree="linear", counts=[2, 0, 1])
            rs_in = [rng.integers(-4, 5, size=(lanes,)).astype(np.float16) for _ in range(9)]
            # Global maximum over the 3 ranks' 3-vector chunks.
            mat = [rs_in[r * 3 + v] for r in range(3) for v in range(3)]
            rs_out = [np.maximum(np.maximum(mat[v], mat[3 + v]), mat[6 + v]) for v in range(3)]
            rs_feeds = {i: v for i, v in enumerate(rs_in)}
            rs_refs = {i: v for i, v in enumerate(rs_out)}
            _, rs_man = compile_dist_program(
                args, profile, mode, rs_mlir.encode(), format_name="stablehlo",
                dist_opts="mode=explicit ranks=0,1,2 inputs=2,2,2,0,0,0,1,1,1 outputs=2,2,1 placement=2,2")
            abi, vecs = encode_abi_vectors(rs_man, rs_feeds, rs_refs, lanes)
            cyc, _ = preload_and_run_system(profile, rs_man, vecs, rs_man["results"], rs_refs, abi)
            out.append({"id": f"reduce_scatter_zero_owner/{profile}/{mode}", "cycles": cyc})

            # 3. Embedded interleaved collectives (all_reduce -> reduce_scatter -> all_gather -> arith.addf).
            emb_mlir = (
                "module {\n"
                f"  func.func @tile(%a: vector<{lanes}xf32>, %b: vector<{lanes}xf32>) -> (vector<{lanes}xf32>, vector<{lanes}xf32>) {{\n"
                f'    %r:2 = tsp_part.all_reduce %a, %b chips [1, 0] kind "max" tree "linear" : (vector<{lanes}xf32>, vector<{lanes}xf32>) -> (vector<{lanes}xf32>, vector<{lanes}xf32>)\n'
                f'    %s = tsp_part.reduce_scatter %r#1, %r#0 chips [0, 1] kind "add" tree "balanced" counts [0, 1] : (vector<{lanes}xf32>, vector<{lanes}xf32>) -> vector<{lanes}xf32>\n'
                f'    %g:2 = tsp_part.all_gather %s chips [0, 1] counts [0, 1] : (vector<{lanes}xf32>) -> (vector<{lanes}xf32>, vector<{lanes}xf32>)\n'
                f"    %d = arith.addf %g#0, %r#0 : vector<{lanes}xf32>\n"
                f"    return %d, %g#1 : vector<{lanes}xf32>, vector<{lanes}xf32>\n"
                "  }\n}\n"
            )
            e0 = rng.integers(-6, 7, size=(lanes,)).astype(np.float32)
            e1 = rng.integers(-6, 7, size=(lanes,)).astype(np.float32)
            r_max = np.maximum(e0, e1)
            s_sum = r_max + r_max
            emb_refs = {0: s_sum + r_max, 1: s_sum}
            _, emb_man = compile_dist_program(
                args, profile, mode, emb_mlir.encode(), format_name="stablehlo",
                dist_opts="mode=explicit ranks=0,1 inputs=1,0 outputs=0,1 placement=1,0,0,0,0")
            abi, vecs = encode_abi_vectors(emb_man, {0: e0, 1: e1}, emb_refs, lanes)
            cyc, _ = preload_and_run_system(profile, emb_man, vecs, emb_man["results"], emb_refs, abi)
            out.append({"id": f"embedded_collectives/{profile}/{mode}", "cycles": cyc})

            # 4. Standalone AllToAll on permuted ranks [1, 0].
            aa_mlir = collectives.all_to_all([1, 0], 1, lanes=lanes, dtype="f32")
            aa_in = [rng.integers(-5, 6, size=(lanes,)).astype(np.float32) for _ in range(4)]
            aa_feeds = {i: v for i, v in enumerate(aa_in)}
            aa_refs = {dst * 2 + src: aa_in[src * 2 + dst] for dst in range(2) for src in range(2)}
            _, aa_man = compile_dist_program(
                args, profile, mode, aa_mlir.encode(), format_name="stablehlo",
                dist_opts="mode=explicit ranks=0,1 inputs=1,1,0,0 outputs=1,1,0,0 placement=1,1")
            abi, vecs = encode_abi_vectors(aa_man, aa_feeds, aa_refs, lanes)
            cyc, _ = preload_and_run_system(profile, aa_man, vecs, aa_man["results"], aa_refs, abi)
            out.append({"id": f"all_to_all/{profile}/{mode}", "cycles": cyc})
    return out


def check_multi_rank_state_and_feedback(args):
    out = []
    # Multi-rank persistent state accumulation.
    for profile in d.PROFILES:
        lanes = d.PROFILES[profile]
        x0 = torch.tensor([1.0, 2.0], dtype=torch.float32)
        mod = DualStateCounter()
        ep = torch.export.export(mod, (x0,))
        blob = io.BytesIO()
        torch.export.save(ep, blob)
        steps = [np.array([1.0, 2.0], np.float32), np.array([3.0, -1.0], np.float32), np.array([-2.0, 4.0], np.float32)]
        eager = DualStateCounter()
        refs = []
        for s in steps:
            b, a, p = eager(torch.from_numpy(s))
            refs.append((s, [b.numpy(), a.numpy(), p.numpy()], eager.acc.clone().numpy()))
        for mode in ("mandatory", "selected"):
            _, man = compile_dist_program(args, profile, mode, blob.getvalue(), format_name="export",
                                          dist_opts="mode=automatic auto-ranks=2")
            assert man["chips"] == 2
            init_acc = np.array([3.0, -2.0], np.float32)
            # Execute sequential invocations sharing device state across 2 chips.
            asm = os.environ["OTS_ASM"]
            elfs = [iss.assemble(c["assembly"], asm) for c in man["chip"]]
            dev = iss.load_binding().System(profile, man["chips"], link_latency=209)
            for c, elf in enumerate(elfs):
                dev.load_object(c, elf)
            for c, chip in enumerate(man["chip"]):
                for w in chip["text_words"]:
                    dev.write_words(c, w["slice"], w["addr"], bytes.fromhex(w["hex"]))
                for p in chip["preload"]:
                    h_info = p["home"]
                    if p["kind"] == "const":
                        vec = np.frombuffer(bytes.fromhex(p["hex"]), d.DTYPES[h_info["dtype"]])
                        for sl, pl in zip(h_info["slices"], iss.planes(vec), strict=True):
                            dev.write_words(c, sl, h_info["addr"], pl)
            # Arg 0 is state buffer; arg 1 is x input.
            for c, chip in enumerate(man["chip"]):
                for a in chip["args"]:
                    if a["index"] == 0:
                        padded = np.zeros(lanes, np.float32)
                        padded[:2] = init_acc
                        for sl, pl in zip(a["home"]["slices"], iss.planes(padded), strict=True):
                            dev.write_words(c, sl, a["home"]["addr"], pl)
            for s, expected_list, expected_acc in refs:
                for c, chip in enumerate(man["chip"]):
                    for a in chip["args"]:
                        if a["index"] == 1:
                            padded = np.zeros(lanes, np.float32)
                            padded[:2] = s
                            for sl, pl in zip(a["home"]["slices"], iss.planes(padded), strict=True):
                                dev.write_words(c, sl, a["home"]["addr"], pl)
                r = dev.run()
                assert r["reason"] == "done"
                for oi, exp in enumerate(expected_list):
                    rh = man["results"][oi]
                    got = iss.from_planes([dev.read_words(rh["chip"], sl, rh["home"]["addr"], 1)
                                           for sl in rh["home"]["slices"]], np.float32)[:2]
                    np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5, strict=True)
                dev.restart()
            out.append({"id": f"state/{profile}/{mode}", "steps": len(refs)})

    # Physical-conflict-to-logical-planning feedback repartitioning on mini.
    lanes = d.PROFILES["mini"]
    cg = fanout_feedback_onnx(lanes)
    craw = cg.SerializeToString(deterministic=True)
    rng = np.random.default_rng(5)
    cfeeds = {"x": rng.integers(-4, 5, (1, lanes)).astype(np.float32),
              "y": rng.integers(-4, 5, (1, lanes)).astype(np.float32)}
    cref = {cg.graph.output[0].name: ReferenceEvaluator(cg).run(None, cfeeds)[0]}
    for mode in ("mandatory", "selected"):
        # Hard pin op 0 -> rank 0, op 6 -> rank 1, unbalanced initial placement=[0,0,0,0,0,1,1,1] with tight sram-words=6
        # on Chip 0 forces feedback repartitioning onto balanced 2-rank cuts!
        phys, man = compile_dist_program(
            args, "mini", mode, craw,
            dist_opts="mode=constrained ranks=0,1 pins=0:0,6:1 placement=0,0,0,0,0,1,1,1 outputs=1",
            schedule_opts="sram-words=6")
        m = re.search(r"repartition_rounds = (\d+) : i64", phys)
        assert m and int(m.group(1)) >= 1, phys[-400:]
        abi, vecs = encode_abi_vectors(man, cfeeds, cref, lanes)
        cyc, _ = preload_and_run_system("mini", man, vecs, man["results"], cref, abi)
        out.append({"id": f"repartition_feedback/mini/{mode}", "rounds": int(m.group(1)), "cycles": cyc})
    return out


def check_independent_groups_and_negatives(args):
    out = []
    # Independent timing groups on 4-rank A->B->A diamond.
    for profile in d.PROFILES:
        lanes = d.PROFILES[profile]
        g = diamond_onnx(lanes)
        raw = g.SerializeToString(deterministic=True)
        rng = np.random.default_rng(101)
        feeds = {"a": rng.integers(-4, 5, (1, lanes)).astype(np.float32),
                 "b": rng.integers(-4, 5, (1, lanes)).astype(np.float32)}
        ref = {"z": ReferenceEvaluator(g).run(None, feeds)[0]}
        for mode in ("mandatory", "selected"):
            phys, man = compile_dist_program(
                args, profile, mode, raw,
                dist_opts="mode=explicit ranks=0,1,2,3 timing=independent placement=0,1,2,3,0,0 outputs=0")
            assert man["format"] == "opentsp.independent-groups.v1" and len(man["groups"]) >= 2, man.get("format")
            assert "credits" in man and "epochs" in man and "transfers" in man
            # Execute groups sequentially on single/multi-chip ISS honoring inter-group transfers & state_gen.
            asm = os.environ["OTS_ASM"]
            abi, vecs = encode_abi_vectors(man, feeds, ref, lanes)
            # Final result check on last group executing return.
            captured_val = {}
            for grp in man["groups"]:
                chip_dev = iss.Machine(profile)
                ch = grp["chip"][0]
                for w in ch["text_words"]:
                    chip_dev.write_words(w["slice"], w["addr"], bytes.fromhex(w["hex"]))
                for p in ch["preload"]:
                    h_info = p["home"]
                    if p["kind"] == "const":
                        vec = np.frombuffer(bytes.fromhex(p["hex"]), d.DTYPES[h_info["dtype"]])
                        chip_dev.write_vec(h_info["slices"], h_info["addr"], vec)
                for a in ch["args"]:
                    gidx = a["global_index"]
                    v = captured_val[gidx] if gidx in captured_val else vecs[gidx]
                    chip_dev.write_vec(a["home"]["slices"], a["home"]["addr"], v)
                elf = iss.assemble(ch["assembly"], asm)
                res_run = chip_dev.run(elf)
                assert not (isinstance(res_run, tuple) and len(res_run) > 2 and res_run[2]), res_run
                for res_item in grp.get("produces", []):
                    rh = res_item["home"]
                    captured_val[res_item["global_value"]] = chip_dev.read_vec(rh["slices"], rh["addr"],
                                                                               d.DTYPES[rh["dtype"]])
            final_ref = ref["z"].reshape(-1)
            np.testing.assert_allclose(captured_val[man["final_result_ids"][0]][:final_ref.size], final_ref,
                                       rtol=1e-4, atol=1e-4, strict=True)
            out.append({"id": f"independent_groups/{profile}/{mode}", "groups": len(man["groups"])})

    # Real IR-2 / IR-4 distributed negative controls verified with tspc-opt --verify-roundtrip.
    lanes = 16
    g = diamond_onnx(lanes)
    raw = g.SerializeToString(deterministic=True)
    root = d.invoke(args.driver, ["--format=onnx"], raw)
    ir2 = d.invoke(args.opt, ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure",
                              "--tsp-distribute=mode=constrained ranks=0,1,2,3 pins=0:0,1:1 placement=0,1,2,3,0,0 outputs=0"],
                   root).decode()

    # 1. Omitted transfer.
    bad_omit, c1 = re.subn(r"transfers = \[array<i64: [^>]+>, ", "transfers = [", ir2, count=1)
    assert c1 == 1
    assert subprocess.run([args.opt, "--tspc-machine=mini", "--verify-roundtrip"],
                          input=bad_omit.encode(), capture_output=True).returncode != 0

    # 2. Duplicated partial.
    bad_dup, c2 = re.subn(r"timing = \"coupled\"", 'duplicated_partial_ops = array<i64: 0>, timing = "coupled"', ir2, count=1)
    assert c2 == 1
    p_dup = subprocess.run([args.opt, "--tspc-machine=mini", "--verify-roundtrip"],
                           input=bad_dup.encode(), capture_output=True)
    assert p_dup.returncode != 0 and b"duplicated partial" in p_dup.stderr, p_dup.stderr[:300]

    # 3. Reordered rank in outputs.
    bad_rank, c3 = re.subn(r"outputs = array<i64: 0>", "outputs = array<i64: 1>", ir2, count=1)
    assert c3 == 1
    assert subprocess.run([args.opt, "--tspc-machine=mini", "--verify-roundtrip"],
                          input=bad_rank.encode(), capture_output=True).returncode != 0

    # 4. Relaxed placement constraint on hard-pinned op in IR-2.
    bad_pin, c4 = re.subn(r"pins = \[array<i64: 0, 0>, array<i64: 1, 1>\]",
                          "pins = [array<i64: 0, 0>, array<i64: 1, 2>]", ir2, count=1)
    assert c4 == 1
    p_pin = subprocess.run([args.opt, "--tspc-machine=mini", "--verify-roundtrip"],
                           input=bad_pin.encode(), capture_output=True)
    assert p_pin.returncode != 0 and b"placement constraint" in p_pin.stderr, p_pin.stderr[:300]

    # 5. Tampering chip_assignment on a hard-pinned op in scheduled IR-4.
    ir4 = d.invoke(args.opt, [
        "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure",
        "--tsp-distribute=mode=constrained ranks=0,1,2,3 pins=0:0,1:1 placement=0,1,2,3,0,0 outputs=0",
        "--tsp-tile", "--tsp-schedule"
    ], root).decode()
    bad_ir4, c5 = re.subn(r"chip_assignment = array<i64: 0,", "chip_assignment = array<i64: 1,", ir4, count=1)
    assert c5 == 1
    p_ir4 = subprocess.run([args.opt, "--tspc-machine=mini", "--verify-roundtrip"],
                           input=bad_ir4.encode(), capture_output=True)
    assert p_ir4.returncode != 0 and b"placement constraint" in p_ir4.stderr, p_ir4.stderr[:300]

    out.append({"id": "ir2_ir4_negative_controls", "verified": 5})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    report = {
        "multi_rank_graphs": check_multi_rank_graphs(args),
        "collectives": check_collectives_end_to_end(args),
        "state_and_feedback": check_multi_rank_state_and_feedback(args),
        "independent_and_negatives": check_independent_groups_and_negatives(args),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
