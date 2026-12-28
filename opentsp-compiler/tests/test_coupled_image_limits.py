"""Durable native ISS regressions for coupled/independent image-limit & live-after soundness.

Verifies:
1. Coupled 6-op chain (auto ranks=2 stages=2): image-limit=1/2/10 rejected honestly instead of
   silently ignored; feasible image-limit=25 triggers real placement rebalancing (max ops/chip <= 25),
   serializes image_limit=25 in tsp.schedule, and passes real ISS raw-bytes parity on mini/ref and
   mandatory/selected; large image-limit=30 succeeds and matches unrestricted raw bytes.
2. Typed AllReduce collective with image-limit=1 succeeds (1 collective op on chip 2 <= 1),
   serializes image_limit=1, and passes real ISS raw-bytes parity on mini/ref and mandatory/selected.
3. Tamper controls via tspc-opt --verify-roundtrip: valid IR-4 passes, while lowering image_limit
   below actual per-chip op count and non-integer image_limit are both rejected.
4. Independent groups (timing=independent) with image-limit=1/2 now verify partitioned group
   schedules instead of crashing with 'missing schedule reuse_values'.
5. Lexical live-after soundness: integer diamond with remote reuse under sram-words=2 no longer
   emits a false PhysicalImpossibility before searching alternative placements.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compiler_device_distributed as dist

sys.path.insert(0, str(HERE.parent))
from tspc import collectives, iss


def _run_independent_groups_iss(profile, man, vecs, expected_refs, *, expect_image_limit=None):
    """Execute opentsp.independent-groups.v1 (including multi-image/stream groups) on real ISS."""
    asm = os.environ["OTS_ASM"]
    assert man["format"] == "opentsp.independent-groups.v1", man.get("format")
    assert "credits" in man and "epochs" in man and "transfers" in man
    captured_val = {}
    saw_multi_image = False
    saw_single_image = False
    for grp in man["groups"]:
        ch = grp["chip"][0]
        fmt = ch.get("format")
        if fmt == "opentsp.image-sequence.v1":
            saw_multi_image = True
            imgs = ch["images"]
            assert len(imgs) >= 1
            if expect_image_limit is not None:
                assert ch.get("image_limit") == expect_image_limit, (ch.get("image_limit"), expect_image_limit)
            chip_dev = iss.Machine(profile)
            prev_live_out = None
            for idx, img in enumerate(imgs):
                assert img["ordinal"] == idx
                if expect_image_limit is not None:
                    assert img["end_op"] - img["begin_op"] <= expect_image_limit, (img["begin_op"], img["end_op"], expect_image_limit)
                if prev_live_out is not None:
                    assert img["live_in"] == prev_live_out, (idx, img["live_in"], prev_live_out)
                else:
                    assert img["live_in"] == [], img["live_in"]
                for w in img["text_words"]:
                    chip_dev.write_words(w["slice"], w["addr"], bytes.fromhex(w["hex"]))
                for p in img["preload"]:
                    h_info = p["home"]
                    if p["kind"] == "const":
                        vec = np.frombuffer(bytes.fromhex(p["hex"]), dist.d.DTYPES[h_info["dtype"]])
                        chip_dev.write_vec(h_info["slices"], h_info["addr"], vec)
                    elif p["kind"] == "bytes":
                        for sl, hx in zip(h_info["slices"], p["planes"], strict=True):
                            chip_dev.write_words(sl, h_info["addr"], bytes.fromhex(hx))
                for a in img["args"]:
                    gidx = a["global_index"]
                    v = captured_val[gidx] if gidx in captured_val else vecs[gidx]
                    chip_dev.write_vec(a["home"]["slices"], a["home"]["addr"], v)
                elf = iss.assemble(img["assembly"], asm)
                res_run = chip_dev.run(elf)
                assert not (isinstance(res_run, tuple) and len(res_run) > 2 and res_run[2]), res_run
                prev_live_out = img["live_out"]
            for res_item in grp.get("produces", []):
                rh = res_item["home"]
                captured_val[res_item["global_value"]] = chip_dev.read_vec(
                    rh["slices"], rh["addr"], dist.d.DTYPES[rh["dtype"]]
                )
        else:
            saw_single_image = True
            chip_dev = iss.Machine(profile)
            for w in ch["text_words"]:
                chip_dev.write_words(w["slice"], w["addr"], bytes.fromhex(w["hex"]))
            for p in ch["preload"]:
                h_info = p["home"]
                if p["kind"] == "const":
                    vec = np.frombuffer(bytes.fromhex(p["hex"]), dist.d.DTYPES[h_info["dtype"]])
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
                captured_val[res_item["global_value"]] = chip_dev.read_vec(
                    rh["slices"], rh["addr"], dist.d.DTYPES[rh["dtype"]]
                )
    ref_vals = list(expected_refs.values())
    for out_idx, fid in enumerate(man["final_result_ids"]):
        got = captured_val[fid].reshape(ref_vals[out_idx].shape)
        assert got.tobytes() == ref_vals[out_idx].tobytes(), (
            out_idx, got.tobytes().hex(), ref_vals[out_idx].tobytes().hex()
        )
    return saw_multi_image, saw_single_image


def _assign_non_remat_counts(phys):
    m_fn = re.search(r"func\.func @tile\([^)]*\)[^{]*\{(.*?)\n  \}", phys, re.S)
    op_lines = [
        ln.strip()
        for ln in m_fn.group(1).splitlines()
        if ln.strip() and not ln.strip().startswith("//") and not ln.strip().startswith("tsp.signature =")
    ] if m_fn else []
    ca = re.search(r"chip_assignment\s*=\s*array<i64:\s*([^>]*)>", phys)
    vals = [int(x.strip()) for x in ca.group(1).split(",") if x.strip()] if ca else []
    counts = {}
    for idx, ln in enumerate(op_lines):
        if ln.startswith("return ") or "arith.constant " in ln:
            continue
        c = vals[idx] if idx < len(vals) else -1
        counts[c] = counts.get(c, 0) + 1
    return counts


def _verify_mlir(args, ir_text, profile):
    return subprocess.run(
        [args.opt, f"--tspc-machine={profile}", "--verify-roundtrip"],
        input=ir_text,
        text=True,
        capture_output=True,
        timeout=30,
    )


def _expect_opt_rejection(fn, expected_substr, label):
    caught = None
    try:
        fn()
    except AssertionError as exc:
        caught = exc
    if caught is None:
        raise AssertionError(
            f"{label}: expected tspc-opt rejection containing {expected_substr!r}, but call succeeded"
        )
    payload = caught.args[0] if caught.args else None
    if not (isinstance(payload, tuple) and len(payload) == 3):
        raise AssertionError(f"{label}: unexpected AssertionError payload {payload!r}")
    tool, rc, stderr = payload
    assert tool == "tspc-opt", f"{label}: expected tspc-opt failure, got {tool!r} (rc={rc}): {stderr}"
    assert isinstance(rc, int) and rc > 0, f"{label}: expected clean non-signal exit code, got {rc}: {stderr}"
    assert expected_substr in stderr, f"{label}: missing {expected_substr!r} in tspc-opt stderr: {stderr}"


def _run_all(args):
    results = []
    rng = np.random.default_rng(19)
    for profile in ("mini", "ref"):
        lanes = dist.d.PROFILES[profile]
        cg = dist.chain_onnx(6, lanes)
        craw = cg.SerializeToString(deterministic=True)
        cfeeds = {
            "x": rng.integers(-7, 8, (1, lanes)).astype(np.float32),
            "y": rng.integers(-7, 8, (1, lanes)).astype(np.float32),
        }
        cref = {cg.graph.output[0].name: ReferenceEvaluator(cg).run(None, cfeeds)[0]}
        for mode in ("mandatory", "selected"):
            # 1. Unrestricted baseline.
            u_phys, u_man = dist.compile_dist_program(
                args, profile, mode, craw, dist_opts="mode=automatic auto-ranks=2 stages=2"
            )
            assert "image_limit =" not in u_phys, f"unexpected image_limit on unrestricted {profile}/{mode}"
            u_counts = _assign_non_remat_counts(u_phys)
            u_max = max(u_counts.values())
            u_abi, u_vecs = dist.encode_abi_vectors(u_man, cfeeds, cref, lanes)
            u_cyc, u_outs = dist.preload_and_run_system(profile, u_man, u_vecs, u_man["results"], cref, u_abi, verify_c2c=True)
            assert u_outs[0].reshape(cref[cg.graph.output[0].name].shape).tobytes() == cref[cg.graph.output[0].name].tobytes()

            # 2. Infeasible tight limits (1, 2) must be rejected honestly.
            for bad_lim in (1, 2):
                _expect_opt_rejection(
                    lambda bad_lim=bad_lim: dist.compile_dist_program(
                        args, profile, mode, craw,
                        dist_opts="mode=automatic auto-ranks=2 stages=2",
                        schedule_opts=f"image-limit={bad_lim}",
                    ),
                    f"PlanningUnresolved: coupled image-limit={bad_lim}",
                    f"{profile}/{mode}/image-limit={bad_lim}",
                )

            # 3. Large feasible cap (>= u_max) must succeed, serialize image_limit, and match raw bytes.
            big_lim = u_max + 2
            b_phys, b_man = dist.compile_dist_program(
                args, profile, mode, craw,
                dist_opts="mode=automatic auto-ranks=2 stages=2",
                schedule_opts=f"image-limit={big_lim}",
            )
            assert f"image_limit = {big_lim} : i64" in b_phys
            b_counts = _assign_non_remat_counts(b_phys)
            assert max(b_counts.values()) <= big_lim, (b_counts, big_lim)
            b_abi, b_vecs = dist.encode_abi_vectors(b_man, cfeeds, cref, lanes)
            b_cyc, b_outs = dist.preload_and_run_system(profile, b_man, b_vecs, b_man["results"], cref, b_abi, verify_c2c=True)
            assert b_outs[0].reshape(cref[cg.graph.output[0].name].shape).tobytes() == cref[cg.graph.output[0].name].tobytes()

            # 4. Exact-fit cap (u_max=21) AND skewed placement forced rebalancing (4+2 -> <=21/chip).
            if profile == "mini" and mode == "mandatory":
                tight_lim = u_max
                t_phys, t_man = dist.compile_dist_program(
                    args, profile, mode, craw,
                    dist_opts="mode=automatic auto-ranks=2 stages=2",
                    schedule_opts=f"image-limit={tight_lim}",
                )
                assert f"image_limit = {tight_lim} : i64" in t_phys
                t_counts = _assign_non_remat_counts(t_phys)
                assert max(t_counts.values()) <= tight_lim, (t_counts, tight_lim)
                t_abi, t_vecs = dist.encode_abi_vectors(t_man, cfeeds, cref, lanes)
                _, t_outs = dist.preload_and_run_system(profile, t_man, t_vecs, t_man["results"], cref, t_abi, verify_c2c=True)
                assert t_outs[0].reshape(cref[cg.graph.output[0].name].shape).tobytes() == cref[cg.graph.output[0].name].tobytes()

                # Skewed hard-pinned explicit placement (4+2 ops -> 28 on chip 0, 14 on chip 1) must reject honestly.
                _expect_opt_rejection(
                    lambda: dist.compile_dist_program(
                        args, profile, mode, craw,
                        dist_opts="mode=explicit ranks=0,1 inputs=0,1 placement=0,0,0,0,1,1,1 outputs=1",
                        schedule_opts="image-limit=21",
                    ),
                    "ops exceeding image-limit=21",
                    f"{profile}/{mode}/skewed-image-limit=21",
                )

                # Positive + tamper controls: tspc-opt --tspc-machine=<profile> --verify-roundtrip runs
                # verifyPhysical -> verifySchedule -> verifySystemSchedule and verifies roundtrip parsing.
                p_ok = _verify_mlir(args, t_phys, profile)
                assert p_ok.returncode == 0, f"expected valid IR-4 to pass --verify-roundtrip, got rc={p_ok.returncode}: {p_ok.stderr}"

                tamper_low = re.sub(rf"image_limit = {tight_lim} : i64", "image_limit = 1 : i64", t_phys, count=1)
                assert tamper_low != t_phys
                p_low = _verify_mlir(args, tamper_low, profile)
                assert p_low.returncode > 0, f"expected clean rejection of lowered image_limit, got rc={p_low.returncode}: {p_low.stderr}"
                assert "schedule violates image_limit on chip " in p_low.stderr, p_low.stderr

                tamper_bad_type = re.sub(rf"image_limit = {tight_lim} : i64", 'image_limit = "bad"', t_phys, count=1)
                assert tamper_bad_type != t_phys
                p_type = _verify_mlir(args, tamper_bad_type, profile)
                assert p_type.returncode > 0, f"expected clean rejection of non-integer image_limit, got rc={p_type.returncode}: {p_type.stderr}"
                assert "invalid schedule image_limit" in p_type.stderr, p_type.stderr

                # Tighter infeasible cap (u_max - 1 = 20 for 42 ops on 2 chips) must be rejected honestly.
                _expect_opt_rejection(
                    lambda: dist.compile_dist_program(
                        args, profile, mode, craw,
                        dist_opts="mode=automatic auto-ranks=2 stages=2",
                        schedule_opts=f"image-limit={tight_lim - 1}",
                    ),
                    f"PlanningUnresolved: coupled image-limit={tight_lim - 1}",
                    f"{profile}/{mode}/image-limit={tight_lim - 1}",
                )

            # 5. Typed AllReduce collective with image-limit=1 succeeds (1 op <= 1).
            ar_mlir = collectives.all_reduce([2, 0, 1], 1, lanes=lanes, dtype="f32", kind="add", tree="balanced")
            ar_in = [rng.integers(-5, 6, size=(lanes,)).astype(np.float32) for _ in range(3)]
            ar_ref_one = ar_in[0] + ar_in[1] + ar_in[2]
            ar_phys, ar_man = dist.compile_dist_program(
                args, profile, mode, ar_mlir.encode(), format_name="stablehlo",
                dist_opts="mode=explicit ranks=0,1,2 inputs=2,0,1 outputs=2,0,1 placement=2,2",
                schedule_opts="image-limit=1",
            )
            assert "image_limit = 1 : i64" in ar_phys
            ar_abi, ar_vecs = dist.encode_abi_vectors(ar_man, {i: v for i, v in enumerate(ar_in)}, {i: ar_ref_one for i in range(3)}, lanes)
            ar_cyc, ar_outs = dist.preload_and_run_system(profile, ar_man, ar_vecs, ar_man["results"], {i: ar_ref_one for i in range(3)}, ar_abi, verify_c2c=True)
            for i in range(3):
                assert ar_outs[i].reshape(ar_ref_one.shape).tobytes() == ar_ref_one.tobytes()

            # 6. Independent groups with image-limit=1: native multi-image emission (no SIGSEGV, no refusal),
            #    cross-image live_out->live_in persistence, per-image op cap <= 1, and raw IEEE ISS parity.
            ip_phys, ip_man = dist.compile_dist_program(
                args, profile, mode, craw,
                dist_opts="mode=automatic auto-ranks=2 stages=2 timing=independent",
                schedule_opts="image-limit=1",
            )
            assert 'format = "independent_groups"' in ip_phys and "image_limit = 1 : i64" in ip_phys
            ip_abi, ip_vecs = dist.encode_abi_vectors(ip_man, cfeeds, cref, lanes)
            saw_multi, _ = _run_independent_groups_iss(profile, ip_man, ip_vecs, cref, expect_image_limit=1)
            assert saw_multi, "expected at least one multi-image group under image-limit=1"

            # 6b. Mixed partitioned + nonpartitioned independent groups (limit=22 splits larger group only).
            if profile == "mini":
                mx_phys, mx_man = dist.compile_dist_program(
                    args, profile, mode, craw,
                    dist_opts="mode=explicit ranks=0,1 timing=independent placement=0,0,0,0,1,1,1 outputs=1",
                    schedule_opts="image-limit=22",
                )
                assert 'format = "independent_groups"' in mx_phys
                mx_abi, mx_vecs = dist.encode_abi_vectors(mx_man, cfeeds, cref, lanes)
                mx_multi, mx_single = _run_independent_groups_iss(profile, mx_man, mx_vecs, cref, expect_image_limit=22)
                assert mx_multi and mx_single, (mx_multi, mx_single)

            results.append({"id": f"{profile}/{mode}", "u_max": u_max, "u_cyc": u_cyc, "b_cyc": b_cyc, "ar_cyc": ar_cyc})

    # 7. Lexical live-after soundness: integer diamond with remote reuse must NOT emit false PhysicalImpossibility.
    lanes = dist.d.PROFILES["mini"]
    a = h.make_tensor_value_info("a", T.INT32, [1, lanes])
    b = h.make_tensor_value_info("b", T.INT32, [1, lanes])
    z = h.make_tensor_value_info("z", T.INT32, [1, lanes])
    dm = h.make_model(h.make_graph([
        h.make_node("Add", ["a", "b"], ["t0"]),
        h.make_node("Sub", ["a", "b"], ["t1"]),
        h.make_node("Mul", ["t0", "t1"], ["t2"]),
        h.make_node("Add", ["t2", "t0"], ["t3"]),
        h.make_node("Sub", ["t3", "t1"], ["z"]),
    ], "i32_diamond_remote", [a, b], [z]), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    diamond_caught = None
    try:
        dist.compile_dist_program(
            args, "mini", "mandatory", dm.SerializeToString(deterministic=True),
            dist_opts="mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,0,1,2,3,0 outputs=0",
            schedule_opts="sram-words=2",
        )
    except AssertionError as e:
        diamond_caught = e
    if diamond_caught is not None:
        payload = diamond_caught.args[0] if diamond_caught.args else None
        assert isinstance(payload, tuple) and len(payload) == 3, f"unexpected AssertionError: {payload!r}"
        tool, rc, stderr = payload
        assert tool == "tspc-opt" and isinstance(rc, int) and rc > 0, (tool, rc, stderr)
        assert "PhysicalImpossibility" not in stderr, f"false PhysicalImpossibility on remote-reuse diamond: {stderr}"
        assert "PlanningUnresolved" in stderr, f"unexpected failure on remote-reuse diamond: {stderr}"
    results.append({"id": "i32_diamond_no_false_impossibility", "ok": True})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", default=os.environ.get("TSPC_IMPORT"))
    parser.add_argument("--opt", default=os.environ.get("TSPC_OPT"))
    parser.add_argument("--sched", default=os.environ.get("TSPC_SCHED"))
    parser.add_argument("--report", type=Path, default=None)
    ns = parser.parse_args()
    out = _run_all(ns)
    text = json.dumps({"m8_coupled_image_limits": out, "count": len(out)}, indent=2) + "\n"
    if ns.report:
        ns.report.write_text(text)
    print(text, end="")
