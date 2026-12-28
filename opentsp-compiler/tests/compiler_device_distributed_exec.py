"""Distributed linking, multi-node paths, 24-binding, 30-profile, cross-rack C2C, and 289-chip synth36L_fp8 checks."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
for path_entry in (HERE, BASE):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

import compiler_device_distributed as dist_base
import compiler_device_execution as d
import full_deployment_check as full_dep
import profile_matrix_check
import opentsp_models
from tspc import collectives, iss, machine, search, staged
from tspc._links import verify_links
from tspc.contracts import CompilationError
from tspc.driver import run_cycles
from opentsp_models.spec import ModelSpec


VXM_MXM_SXM_RE = re.compile(r"VXM\[|MXM\[|SXM\[")

EXPECTED_FLOOR_REASONS = {
    "test/fetch_alt": "slices_per_hemisphere >= 16, got 4",
    "test/link_tight": "slices_per_hemisphere >= 16, got 8",
    "test/mid_min": "slices_per_hemisphere >= 16, got 4",
    "test/mini_small": "slices_per_hemisphere >= 16, got 8",
    "test/one_plane": "mxm.planes_per_hemisphere >= 2, got 1",
    "test/ref_small": "slices_per_hemisphere >= 16, got 8",
}


class Observed:
    """Record every host SRAM read/write against the ISS System."""

    def __init__(self, device):
        self.device = device
        self.io = []
        self.done = False

    def run(self, **options):
        assert not self.done, "duplicate issue"
        result = self.device.run(**options)
        assert result["reason"] == "done", result
        self.done = True
        return result

    def __getattr__(self, name):
        return getattr(self.device, name)

    def read_words(self, c, s, a, n):
        assert self.done, "premature read_words"
        self.io.append(("read", c, s, a, n))
        return self.device.read_words(c, s, a, n)

    def write_words(self, c, s, a, data):
        assert not self.done and len(data) % self.device.vlanes == 0, "late write or short word"
        self.io.append(("write", c, s, a, len(data) // self.device.vlanes))
        return self.device.write_words(c, s, a, data)

    def restart(self):
        assert self.done, "in-flight restart"
        self.device.restart()
        self.done = False


def resolve_tsp_iss():
    if env_val := os.environ.get("TSP_ISS"):
        return env_val
    return str(Path(os.environ["OTS_ASM"]).with_name("tsp-iss"))


def compile_dist(args, profile, mode, raw, *, dist_opts, schedule_opts=None, format_name="onnx", topology_path=None):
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
    if topology_path is not None:
        sched_parts.append(f"topology={topology_path}")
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
        sched_cmd = ["-", "--machine=" + profile, "-o", ots_prefix, "--ots-asm", asm, "--manifest", man_path]
        if topology_path is not None:
            sched_cmd.append(f"--topology={topology_path}")
        d.invoke(args.sched, sched_cmd, bc)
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
    return bc, physical, manifest


def observed_compute_chips_from_asm(manifest):
    return [c for c, ch in enumerate(manifest["chip"]) if VXM_MXM_SXM_RE.search(ch["assembly"])]


def reconcile_manifest_and_iss(
    profile,
    manifest,
    expected_refs_list,
    feeds_vecs_list,
    require_routes=True,
    check_all_chips_compute=False,
    timing_specs=None,
    expected_hops=None,
    check_host_io=False,
    bit_exact=False,
):
    from tspc._links import reconcile_iss_receives, reconcile_link_payloads

    m = machine.load(profile)
    # 1. Reject silently substituted profile or machine digest.
    man_m = manifest.get("machine", {})
    assert man_m.get("profile") == m.raw.get("profile", profile), f"profile mismatch: {man_m} != {m.raw.get('profile')}"
    assert man_m.get("sha256") == m.sha256, f"machine sha256 mismatch for {profile}"

    # 2. Require explicit role, active compute, relay, and transfer route provenance.
    for key in ("chip_roles", "active_compute_chips", "relay_chips", "transfer_routes"):
        assert key in manifest, f"manifest missing distributed provenance key '{key}'"

    K = manifest["chips"]
    assert len(manifest["chip_roles"]) == K, (len(manifest["chip_roles"]), K)
    obs_compute = observed_compute_chips_from_asm(manifest)
    assert sorted(manifest["active_compute_chips"]) == obs_compute, (
        f"active_compute_chips mismatch: {manifest['active_compute_chips']} != {obs_compute}"
    )
    if check_all_chips_compute:
        assert obs_compute == list(range(K)), f"idle chip counted or missing compute: {obs_compute} vs 0..{K-1}"
    for c, role in enumerate(manifest["chip_roles"]):
        if c in obs_compute:
            assert role == "compute", f"chip {c} has VXM/MXM/SXM compute but role={role}"
        else:
            assert role in ("relay_only", "idle"), f"idle/relay chip {c} mislabeled as {role}"

    # 3. Independently verify C2C links & check relay transparency.
    ots_texts = [ch["assembly"] for ch in manifest["chip"]]
    link_receives, peak_rx = verify_links(ots_texts, manifest["topology"], m.c2c, manifest.get("link_dispatch"))
    assert peak_rx <= m.c2c["rx_depth"], (peak_rx, m.c2c["rx_depth"])

    route_relays = sorted({
        int(hop)
        for tr in manifest["transfer_routes"]
        for hop in tr.get("path", [])[1:-1]
    })
    listed_relays = sorted(set(manifest["relay_chips"]))
    for rr in route_relays:
        assert rr in listed_relays, f"hidden relay chip {rr} in transfer_routes not in relay_chips {listed_relays}"
    if manifest["plane_hops"] > 0 and require_routes:
        assert len(manifest["transfer_routes"]) >= 1, manifest["transfer_routes"]
    if expected_hops is not None:
        assert manifest["plane_hops"] == expected_hops, (manifest["plane_hops"], expected_hops)

    allowed_io = []
    if check_host_io:
        for c, chip in enumerate(manifest["chip"]):
            for a in chip["args"]:
                h_info = a["home"]
                allowed_io.extend(("write", c, sl, h_info["addr"], 1) for sl in h_info["slices"])
        for r_entry in manifest["results"]:
            h_info = r_entry["home"]
            allowed_io.extend(("read", r_entry["chip"], sl, h_info["addr"], 1) for sl in h_info["slices"])

    # 4. Run on ISS across timing/jitter specs with dev.restart() across ALL feeds.
    asm = os.environ["OTS_ASM"]
    elfs = [iss.assemble(txt, asm) for txt in ots_texts]
    if timing_specs is None:
        if K > 1:
            c2c = m.c2c
            timing_specs = [
                {"link_latency": int(c2c["link_latency_min"])},
                {"link_latency": int(c2c["link_latency_max"])},
                {"link_jitter_seed": 7},
            ]
        else:
            timing_specs = [{}]

    all_cycles = []
    for spec_idx, opts in enumerate(timing_specs):
        # The stream trace is slow, and one run shows the bytes on the links.
        traced = K > 1 and spec_idx == 0
        raw_dev = iss.load_binding().System(m.asm_name, K, **opts, **({"trace": True} if traced else {}))
        dev = Observed(raw_dev) if check_host_io else raw_dev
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

        for feed_idx, (arg_vecs, expected_refs, abi) in enumerate(
            zip(feeds_vecs_list, expected_refs_list, [manifest["vector_abi"]] * len(feeds_vecs_list), strict=True)
        ):
            if feed_idx > 0:
                dev.restart()
            if check_host_io:
                dev.io.clear()
            if K > 1:
                dev.observe_link_receives()
            for c, chip in enumerate(manifest["chip"]):
                for a in chip["args"]:
                    h_info = a["home"]
                    vec = arg_vecs[a["index"]]
                    for sl, pl in zip(h_info["slices"], iss.planes(vec), strict=True):
                        dev.write_words(c, sl, h_info["addr"], pl)
            out = dev.run()
            assert out["reason"] == "done", out
            cyc = run_cycles(dev, K)
            assert cyc >= manifest["timing_table"]["schedule_end"], (cyc, manifest["timing_table"]["schedule_end"])
            all_cycles.append(cyc)
            if K > 1:
                per_chip_raw_rx = {c: list(dev.drain_link_receives(c)) for c in range(K)}
                reconcile_iss_receives(link_receives, per_chip_raw_rx)
                if traced:
                    payloads = reconcile_link_payloads(
                        manifest["link_dispatch"], manifest["topology"], [raw_dev.trace(c)[0] for c in range(K)], m
                    )
                    assert len(payloads) == len(link_receives), (len(payloads), len(link_receives))
                for rr in route_relays:
                    assert len(per_chip_raw_rx[rr]) > 0, f"expected ISS transit receives on relay chip {rr}: {per_chip_raw_rx}"
                for rc, role in enumerate(manifest["chip_roles"]):
                    if role == "relay_only":
                        assert len(per_chip_raw_rx[rc]) > 0, f"chip {rc} marked relay_only had zero ISS receives"

            ref_vals = list(expected_refs.values())
            slot_bufs = {s: np.empty(ref_vals[s].size, dtype=ref_vals[s].dtype) for s in range(len(ref_vals))}
            for out_idx, b in enumerate(abi["outputs"]):
                slot, start, valid = b[:3]
                r_entry = manifest["results"][out_idx]
                rc, rh = r_entry["chip"], r_entry["home"]
                vec = iss.from_planes([dev.read_words(rc, sl, rh["addr"], 1) for sl in rh["slices"]], ref_vals[slot].dtype)
                slot_bufs[slot][start:start + valid] = vec[:valid]
            if check_host_io:
                assert Counter(allowed_io) == Counter(dev.io), f"unexpected host I/O on {profile}: {dev.io}"
            for slot, (_, ref_arr) in enumerate(expected_refs.items()):
                actual = slot_bufs[slot].reshape(ref_arr.shape)
                if bit_exact and actual.dtype == np.float32:
                    np.testing.assert_array_equal(actual.view("u4"), ref_arr.view("u4"), strict=True)
                elif actual.dtype.kind == "f":
                    np.testing.assert_allclose(actual, ref_arr, rtol=1e-4, atol=1e-4, strict=True)
                else:
                    np.testing.assert_array_equal(actual, ref_arr, strict=True)

    assert len(set(all_cycles)) == 1, f"latency/jitter-dependent cycles on {profile}: {all_cycles}"
    return all_cycles[0], obs_compute, listed_relays


def check_24_diamond_bindings_and_repeated_groups(args):
    from tspc._links import audit_diamond_binding

    perms = list(itertools.permutations(range(4)))
    assert len(perms) == 24

    combo_rows = {}
    for profile in ("mini", "ref"):
        lanes = d.PROFILES[profile]
        m = machine.load(profile)
        g = dist_base.diamond_onnx(lanes)
        raw = g.SerializeToString(deterministic=True)
        feeds_list = []
        for seed in (53, 97):
            rng_s = np.random.default_rng(seed)
            feeds_list.append({
                "a": rng_s.integers(-7, 8, (1, lanes)).astype(np.float32),
                "b": rng_s.integers(-7, 8, (1, lanes)).astype(np.float32),
            })
        refs_list = [{"z": ReferenceEvaluator(g).run(None, f)[0]} for f in feeds_list]

        for mode in ("mandatory", "selected"):
            def compile_perm(perm, _prof=profile, _mode=mode, _raw=raw):
                b_str = ",".join(map(str, perm))
                _, _, man = compile_dist(
                    args, _prof, _mode, _raw,
                    dist_opts=f"mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0 binding={b_str}",
                )
                return perm, man

            with ThreadPoolExecutor(max_workers=8) as pool:
                compiled = list(pool.map(compile_perm, perms))

            rows = []
            for perm, man in compiled:
                owners = tuple(perm) + (perm[0],)
                audit_diamond_binding(man, owners=owners, limits=m.c2c)
                vecs_list = []
                for f, r in zip(feeds_list, refs_list, strict=True):
                    _, vecs = dist_base.encode_abi_vectors(man, f, r, lanes)
                    vecs_list.append(vecs)
                cyc, obs_compute, _ = reconcile_manifest_and_iss(
                    profile, man, refs_list, vecs_list,
                    check_all_chips_compute=True, expected_hops=20,
                    check_host_io=True, bit_exact=True,
                )
                rows.append({"binding": list(perm), "cycles": cyc, "active_compute_chips": obs_compute})
            combo_rows[f"{profile}/{mode}"] = {
                "bindings_tested": len(rows),
                "invocations": len(rows) * 6,
                "cycles_set": sorted({r["cycles"] for r in rows}),
            }

    # Repeated execution across 3 feeds in timing=independent groups (5-group diamond + A->B->A reuse) on mini & ref.
    asm = os.environ["OTS_ASM"]
    ind_rows = []
    aba_rows = []
    rng_grp = np.random.default_rng(177)
    for profile in ("mini", "ref"):
        pl = d.PROFILES[profile]
        dg = dist_base.diamond_onnx(pl)
        draw = dg.SerializeToString(deterministic=True)
        _, _, iman = compile_dist(
            args, profile, "selected", draw,
            dist_opts="mode=explicit ranks=0,1,2,3 timing=independent placement=0,1,2,3,0,0 outputs=0",
        )
        assert iman["format"] == "opentsp.independent-groups.v1" and len(iman["groups"]) == 5
        for gi, grp in enumerate(iman["groups"]):
            assert "active_compute_chips" in grp and grp["active_compute_chips"] == [grp["chip_id"]], grp
            assert grp["epoch"] == gi
        for _step in range(3):
            fd = {"a": rng_grp.integers(-6, 7, (1, pl)).astype(np.float32),
                  "b": rng_grp.integers(-6, 7, (1, pl)).astype(np.float32)}
            rf = {"z": ReferenceEvaluator(dg).run(None, fd)[0]}
            _, vecs = dist_base.encode_abi_vectors(iman, fd, rf, pl)
            captured = {}
            for grp in iman["groups"]:
                dev = iss.Machine(profile)
                ch = grp["chip"][0]
                for w in ch["text_words"]:
                    dev.write_words(w["slice"], w["addr"], bytes.fromhex(w["hex"]))
                for p in ch["preload"]:
                    if p["kind"] == "const":
                        vec = np.frombuffer(bytes.fromhex(p["hex"]), d.DTYPES[p["home"]["dtype"]])
                        dev.write_vec(p["home"]["slices"], p["home"]["addr"], vec)
                for a in ch["args"]:
                    gi_id = a["global_index"]
                    val_vec = captured[gi_id] if gi_id in captured else vecs[gi_id]
                    dev.write_vec(a["home"]["slices"], a["home"]["addr"], val_vec)
                elf = iss.assemble(ch["assembly"], asm)
                res_run = dev.run(elf)
                assert not (isinstance(res_run, tuple) and len(res_run) > 2 and res_run[2]), res_run
                for prod in grp["produces"]:
                    rh = prod["home"]
                    captured[prod["global_value"]] = dev.read_vec(rh["slices"], rh["addr"], d.DTYPES[rh["dtype"]])
            got_z = captured[iman["final_result_ids"][0]][:rf["z"].size].reshape(rf["z"].shape)
            np.testing.assert_array_equal(got_z.view("u4"), rf["z"].view("u4"), strict=True)
        ind_rows.append({"profile": profile, "groups": len(iman["groups"]), "steps": 3})

        # A -> B -> A group reuse: Add(a, b) on 0 -> Mul(s0, a) on 1 -> Sub(s1, b) on 0
        g_aba = h.make_model(
            h.make_graph(
                [
                    h.make_node("Add", ["a", "b"], ["s0"]),
                    h.make_node("Mul", ["s0", "a"], ["s1"]),
                    h.make_node("Sub", ["s1", "b"], ["z"]),
                ],
                "aba_reuse",
                [dist_base.tensor("a", [1, pl], T.FLOAT), dist_base.tensor("b", [1, pl], T.FLOAT)],
                [dist_base.tensor("z", [1, pl], T.FLOAT)],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        raw_aba = g_aba.SerializeToString(deterministic=True)
        _, _, aman = compile_dist(
            args, profile, "selected", raw_aba,
            dist_opts="mode=explicit ranks=0,1 inputs=0,0 timing=independent placement=0,1,0,0 outputs=0",
        )
        assert aman["format"] == "opentsp.independent-groups.v1"
        assert [grp["chip_id"] for grp in aman["groups"]] == [0, 1, 0], aman["groups"]
        assert [grp["epoch"] for grp in aman["groups"]] == [0, 1, 2], aman["groups"]
        for _step in range(3):
            fd = {"a": rng_grp.integers(-6, 7, (1, pl)).astype(np.float32),
                  "b": rng_grp.integers(-6, 7, (1, pl)).astype(np.float32)}
            rf = {"z": ReferenceEvaluator(g_aba).run(None, fd)[0]}
            _, vecs = dist_base.encode_abi_vectors(aman, fd, rf, pl)
            captured = {}
            for grp in aman["groups"]:
                dev = iss.Machine(profile)
                ch = grp["chip"][0]
                for w in ch["text_words"]:
                    dev.write_words(w["slice"], w["addr"], bytes.fromhex(w["hex"]))
                for p in ch["preload"]:
                    if p["kind"] == "const":
                        vec = np.frombuffer(bytes.fromhex(p["hex"]), d.DTYPES[p["home"]["dtype"]])
                        dev.write_vec(p["home"]["slices"], p["home"]["addr"], vec)
                for a in ch["args"]:
                    gi_id = a["global_index"]
                    val_vec = captured[gi_id] if gi_id in captured else vecs[gi_id]
                    dev.write_vec(a["home"]["slices"], a["home"]["addr"], val_vec)
                elf = iss.assemble(ch["assembly"], asm)
                res_run = dev.run(elf)
                assert not (isinstance(res_run, tuple) and len(res_run) > 2 and res_run[2]), res_run
                for prod in grp["produces"]:
                    rh = prod["home"]
                    captured[prod["global_value"]] = dev.read_vec(rh["slices"], rh["addr"], d.DTYPES[rh["dtype"]])
            got_z = captured[aman["final_result_ids"][0]][:rf["z"].size].reshape(rf["z"].shape)
            np.testing.assert_array_equal(got_z.view("u4"), rf["z"].view("u4"), strict=True)
        aba_rows.append({"profile": profile, "chip_sequence": [0, 1, 0], "steps": 3})

    return {"combos": combo_rows, "independent_repeated": ind_rows, "aba_group_reuse": aba_rows}


def _assert_profile_floor_rejected(args, target_arg, expected_prof, expected_reason):
    m = machine.load(target_arg)
    g = dist_base.diamond_onnx(int(m.vlanes))
    raw = g.SerializeToString(deterministic=True)
    root = d.invoke(args.driver, ["--format=onnx"], raw)
    p_opt = subprocess.run(
        [args.opt, f"--tspc-machine={target_arg}", "--tsp-semantics", "--tsp-structure",
         "--tsp-distribute=mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0",
         "--tsp-tile"],
        input=root, capture_output=True,
    )
    err = p_opt.stderr.decode("utf-8", errors="replace")
    assert p_opt.returncode > 0, (expected_prof, p_opt.returncode, err)
    assert expected_prof in err, f"tspc-opt floor error missing profile '{expected_prof}': {err[:300]}"
    assert expected_reason in err, f"tspc-opt floor error missing '{expected_reason}': {err[:300]}"

    with tempfile.TemporaryDirectory(prefix="tspc-floor-") as td:
        p_sc = subprocess.run(
            [args.sched, "-", f"--machine={target_arg}", "-o", os.path.join(td, "unused"),
             "--ots-asm", os.environ["OTS_ASM"], "--manifest", os.path.join(td, "unused.json")],
            input=b"", capture_output=True,
        )
    sc_err = p_sc.stderr.decode("utf-8", errors="replace")
    assert p_sc.returncode > 0 and expected_prof in sc_err and expected_reason in sc_err, (
        expected_prof, p_sc.returncode, sc_err[:300]
    )


def check_profile_matrix(args):
    supported, rejected = [], []
    discovered = {}
    for fn in sorted(os.listdir(machine.MACHINES)):
        if not fn.endswith(".json"):
            continue
        prof = ("test/" + fn[5:-5]) if fn.startswith("test_") else fn[:-5]
        m = machine.load(prof)
        discovered[prof] = m
        if m.planes_per_hemisphere >= 2 and machine.supports_placement(m.slices_per_hemisphere):
            supported.append((prof, m))
        else:
            rejected.append((prof, m))
    assert len(supported) == 24 and len(rejected) == 6, (len(supported), len(rejected))

    # 1. Parity against external saved profile_matrix_full.json (names + 5 geometry/rate fields).
    baseline_path = getattr(args, "profile_matrix_baseline", None)
    if baseline_path is None:
        env_path = os.environ.get("OPENTSP_PROFILE_MATRIX_BASELINE", "").strip()
        baseline_path = Path(env_path) if env_path else None
    if baseline_path is None or not baseline_path.is_file():
        raise FileNotFoundError(
            "missing profile matrix baseline JSON: pass --profile-matrix-baseline or set OPENTSP_PROFILE_MATRIX_BASELINE"
        )
    c7_baseline = json.loads(baseline_path.read_text())
    assert {e["profile"] for e in c7_baseline["supported"]} == {p for p, _ in supported}
    assert {e["profile"] for e in c7_baseline["rejected"]} == {p for p, _ in rejected}
    for entry in c7_baseline["supported"]:
        m = discovered[entry["profile"]]
        actual_fields = {
            "vlanes": int(m.vlanes),
            "planes_per_hemisphere": int(m.planes_per_hemisphere),
            "slices_per_hemisphere": int(m.slices_per_hemisphere),
            "fp8_rate": int(m.raw["mxm"].get("fp8_rate", 1)),
            "mxm_rows": int(m.raw["mxm"]["rows"]),
        }
        for field, val in actual_fields.items():
            assert entry[field] == val, (entry["profile"], field, entry[field], val)

    # 2. Positive diamond across all 24 supported (selected) + representative mandatory profiles, per-case deterministic RNG.
    def run_pos(item):
        idx, prof, m, mode = item
        lanes = int(m.vlanes)
        g = dist_base.diamond_onnx(lanes)
        raw = g.SerializeToString(deterministic=True)
        rng_i = np.random.default_rng(123 + idx)
        feeds = {"a": rng_i.integers(-5, 6, (1, lanes)).astype(np.float32),
                 "b": rng_i.integers(-5, 6, (1, lanes)).astype(np.float32)}
        ref = {"z": ReferenceEvaluator(g).run(None, feeds)[0]}
        _, _, man = compile_dist(
            args, prof, mode, raw,
            dist_opts="mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0 binding=2,0,3,1",
        )
        _, vecs = dist_base.encode_abi_vectors(man, feeds, ref, lanes)
        cyc, obs_comp, _ = reconcile_manifest_and_iss(
            prof, man, [ref], [vecs], check_all_chips_compute=True, expected_hops=20,
            check_host_io=True, bit_exact=True,
        )
        return {"profile": prof, "mode": mode, "lanes": lanes, "cycles": cyc, "active_compute_chips": obs_comp}

    jobs = [(idx, prof, m, "selected") for idx, (prof, m) in enumerate(supported)]
    for m_idx, prof in enumerate(("mini", "ref", "test/fp8_rate2", "test/sl32")):
        jobs.append((100 + m_idx, prof, discovered[prof], "mandatory"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run_pos, jobs))

    # 3. F16 + FP8 dense + fp8_pair_witness via profile_matrix_check on key profiles.
    class _PMArgs:
        tspc_opt = str(args.opt)
        tspc_sched = str(args.sched)
        asm = os.environ["OTS_ASM"]

    f16_fp8_rows = []
    with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as pm_work:
        for prof in ("mini", "ref", "tang138k", "test/fp8_rate2"):
            m = discovered[prof]
            info = {
                "profile": prof,
                "vlanes": int(m.vlanes),
                "planes_per_hemisphere": int(m.planes_per_hemisphere),
                "slices_per_hemisphere": int(m.slices_per_hemisphere),
                "fp8_rate": int(m.raw["mxm"].get("fp8_rate", 1)),
                "mxm_rows": int(m.raw["mxm"]["rows"]),
            }
            f16_fp8_rows.append(profile_matrix_check._test_supported_profile(info, _PMArgs(), pm_work))

    # 4. Exact target-specific rejection reasons on all 6 rejected profiles.
    rej_rows = []
    for prof, _ in rejected:
        _assert_profile_floor_rejected(args, prof, prof, EXPECTED_FLOOR_REASONS[prof])
        rej_rows.append({"profile": prof, "expected_reason": EXPECTED_FLOOR_REASONS[prof]})

    # 5. Held-out unseen valid & boundary-invalid custom machine JSONs.
    heldout_valid = []
    heldout_invalid = []
    mini_raw = json.loads((Path(machine.MACHINES) / "mini.json").read_text())
    with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as td:
        td = Path(td)
        valid_specs = [
            ("heldout_s24_fp8r2", lambda o: (o.update({"profile": "heldout_s24_fp8r2", "asm_name": "mini", "slices_per_hemisphere": 24}), o["mxm"].update({"fp8_rate": 2}))),
            ("heldout_s32_lat", lambda o: o.update({"profile": "heldout_s32_lat", "asm_name": "mini", "slices_per_hemisphere": 32, "fetch_latency": int(o["fetch_latency"]) + 2})),
        ]
        for vname, mutate in valid_specs:
            obj = deepcopy(mini_raw)
            mutate(obj)
            p = td / f"{vname}.json"
            p.write_text(json.dumps(obj))
            for mode in ("mandatory", "selected"):
                row = run_pos((200 + len(heldout_valid), str(p), machine.load(str(p)), mode))
                row["heldout_name"] = vname
                heldout_valid.append(row)

        invalid_specs = [
            ("heldout_bad_s15", "slices_per_hemisphere >= 16, got 15",
             lambda o: o.update({"profile": "heldout_bad_s15", "asm_name": "mini", "slices_per_hemisphere": 15})),
            ("heldout_bad_p1", "mxm.planes_per_hemisphere >= 2, got 1",
             lambda o: (o.update({"profile": "heldout_bad_p1", "asm_name": "mini"}), o["mxm"].update({"planes_per_hemisphere": 1}))),
        ]
        for iname, reason, mutate in invalid_specs:
            obj = deepcopy(mini_raw)
            mutate(obj)
            p = td / f"{iname}.json"
            p.write_text(json.dumps(obj))
            _assert_profile_floor_rejected(args, str(p), iname, reason)
            heldout_invalid.append({"profile": iname, "expected_reason": reason})

    return {
        "supported_passed": len(supported),
        "mandatory_checked": 4,
        "f16_fp8_profiles": [r["profile"] for r in f16_fp8_rows],
        "rejected_passed": len(rej_rows),
        "heldout_valid": heldout_valid,
        "heldout_invalid": heldout_invalid,
    }


def check_multinode_contention_and_relays(args):
    lanes = d.PROFILES["mini"]
    rng = np.random.default_rng(314)

    # 1. 16-chip 2-node Dragonfly concurrent V=4 all_reduce across Node 0 (0..7) and Node 1 (8..15).
    ar16 = collectives.all_reduce(list(range(16)), 4, lanes=lanes, dtype="f16", kind="add", tree="balanced")
    ar_in = [rng.integers(-3, 4, size=(lanes,)).astype(np.float16) for _ in range(64)]
    ar_refs_v = [sum((ar_in[r * 4 + v] for r in range(16)), start=np.zeros(lanes, np.float16)) for v in range(4)]
    ar_feeds = {i: v for i, v in enumerate(ar_in)}
    ar_refs = {i: ar_refs_v[i % 4] for i in range(64)}
    in_ranks = ",".join(str(r) for r in range(16) for _ in range(4))
    out_ranks = ",".join(str(r) for r in range(16) for _ in range(4))
    _, _, man16 = compile_dist(
        args, "mini", "selected", ar16.encode(), format_name="stablehlo",
        dist_opts=f"mode=explicit ranks={','.join(map(str, range(16)))} inputs={in_ranks} outputs={out_ranks} placement=0,0",
    )
    _, vecs16 = dist_base.encode_abi_vectors(man16, ar_feeds, ar_refs, lanes)
    cyc16, comp16, _ = reconcile_manifest_and_iss(
        "mini", man16, [ar_refs], [vecs16], check_all_chips_compute=False,
        timing_specs=[{"link_latency": 209}, {"link_latency": 228}, {"link_jitter_seed": 7}, {"link_jitter_seed": 19}],
    )
    assert "idle" not in man16["chip_roles"] and 0 in comp16 and 8 in comp16, man16["chip_roles"]
    cross_node = [tr for tr in man16["transfer_routes"] if (tr["from"] // 8) != (tr["to"] // 8)]
    assert cross_node and all(tr["hops"] >= 1 and len(tr["path"]) == tr["hops"] + 1 for tr in cross_node), cross_node[:5]

    # 2. Multi-node 2-hop explicit transit relay on 16-chip Dragonfly: compute on 0 (Node 0) and 9 (Node 1) -> relay via 8!
    g2 = h.make_model(
        h.make_graph(
            [h.make_node("Add", ["x", "y"], ["s"]), h.make_node("Mul", ["s", "x"], ["z"])],
            "twohop", [dist_base.tensor("x", [1, lanes], T.FLOAT), dist_base.tensor("y", [1, lanes], T.FLOAT)],
            [dist_base.tensor("z", [1, lanes], T.FLOAT)],
        ),
        opset_imports=[h.make_opsetid("", 18)],
    )
    topo16 = search.dragonfly_topology(16, links=16)
    f2 = {"x": rng.integers(-4, 5, (1, lanes)).astype(np.float32),
          "y": rng.integers(-4, 5, (1, lanes)).astype(np.float32)}
    r2 = {"z": ReferenceEvaluator(g2).run(None, f2)[0]}
    with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as td:
        t16_path = Path(td) / "topo16.json"
        t16_path.write_text(json.dumps({"chips": 16, "links": topo16["links"]}))
        _, _, man_2hop = compile_dist(
            args, "mini", "selected", g2.SerializeToString(deterministic=True),
            dist_opts="mode=explicit ranks=0,1 inputs=0,0 placement=0,1,1 outputs=1 binding=0,9",
            topology_path=t16_path,
        )
        _, vecs2 = dist_base.encode_abi_vectors(man_2hop, f2, r2, lanes)
        cyc_2hop, comp2, relays2 = reconcile_manifest_and_iss("mini", man_2hop, [r2], [vecs2])
        assert comp2 == [0, 9], comp2
        assert 8 in relays2 and man_2hop["chip_roles"][8] == "relay_only", (relays2, man_2hop["chip_roles"])
        assert any(tr["path"] == [0, 8, 9] and tr["hops"] == 2 for tr in man_2hop["transfer_routes"]), man_2hop["transfer_routes"]

        # 3. Custom 3-chip line topology forcing 0 -> 1 -> 2 relay through chip 1.
        t3_path = Path(td) / "topo3_line.json"
        t3_path.write_text(json.dumps({"chips": 3, "links": [{"a": [0, 0], "b": [1, 1]}, {"a": [1, 0], "b": [2, 1]}]}))
        _, _, man_line = compile_dist(
            args, "mini", "selected", g2.SerializeToString(deterministic=True),
            dist_opts="mode=explicit ranks=0,1 inputs=0,0 placement=0,1,1 outputs=1 binding=0,2",
            topology_path=t3_path,
        )
        _, vecs_l = dist_base.encode_abi_vectors(man_line, f2, r2, lanes)
        cyc_line, comp_l, relays_l = reconcile_manifest_and_iss("mini", man_line, [r2], [vecs_l])
        assert comp_l == [0, 2] and relays_l == [1] and man_line["chip_roles"] == ["compute", "relay_only", "compute"]
        assert man_line["transfer_routes"][0]["path"] == [0, 1, 2] and man_line["transfer_routes"][0]["hops"] == 2

    return {
        "dragonfly16_all_reduce": {"chips": 16, "cycles": cyc16, "cross_node_transfers": len(cross_node)},
        "dragonfly16_2hop_relay": {"cycles": cyc_2hop, "compute": comp2, "relays": relays2},
        "custom3_line_relay": {"cycles": cyc_line, "compute": comp_l, "relays": relays_l},
    }


def check_289_chip_relocated(args):
    """Compile and execute the real 289-chip synth36L_fp8 dense decoder on ref with real device output forwarding."""
    spec36 = ModelSpec(
        family="llama", layers=36, hidden=640, heads=16, kv_heads=16, head_dim=40,
        ffn=1280, vocab=640, max_positions=256, norm="rmsnorm", norm_eps=1e-6,
        positions="rope", rope_theta=10000.0, mlp="swiglu", tied_head=False,
    )
    ml36 = opentsp_models.ModelLayers.from_spec("dense", spec36, label="synth36L_fp8", weight_dtype="fp8")
    plan_289 = {
        "version": 1, "profile": "ref", "objective": "latency",
        "rows": 1, "groups": 1, "budget": 1.0, "identity_order": False,
        "meshes": [
            {"name": f"m{i}", "axes": [{"name": "tp", "size": 8}], "chips": list(range(8 * i, 8 * (i + 1)))}
            for i in range(36)
        ] + [{"name": "m_head", "axes": [{"name": "tp", "size": 1}], "chips": [288]}],
        "stages": [
            {"id": i, "mesh": f"m{i}", "mode": "explicit", "first_layer": i, "end_layer": i + 1}
            for i in range(36)
        ] + [{"id": 36, "mesh": "m_head", "mode": "explicit", "template": "head"}],
    }
    asm = os.environ["OTS_ASM"]
    with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as td:
        tpath = Path(td)
        comp289 = staged.compile_plan_compositional(
            ml36, plan_289, str(args.opt), str(args.sched), asm,
            rows=1, slots=32, state_slots=4, work_dir=str(tpath / "build_289"),
        )
        assert comp289["total_stages"] == 37 and comp289["unique_compiles"] == 2, comp289
        report = full_dep.qualify_loaded_deployment(
            comp289["deployment_manifest"], asm,
            work_dir=tpath / "qualify_289", steps=2, required_chips=289,
        )
        expected = full_dep.read_expectation(tpath / "qualify_289" / "expectation.json")
    # The plan above, not the run, states what this workload has to cover.
    assert expected.placement == tuple(tuple(mesh["chips"]) for mesh in plan_289["meshes"]), expected.placement
    assert expected.state_tensors == (32,) * 36 + (0,), expected.state_tensors
    assert report["profile"] == "ref", report
    assert report["chips"] == 289, report
    assert report["state_comparisons"] == 2304, report
    assert report["boundary_transport"] == "host_mediated", report
    assert report["hardware_rack_crossings"] == 0, report
    assert len(report["instance_records"]) == 74, len(report["instance_records"])
    full_dep.validate_complete_evidence(report, required_chips=289, expected=expected)
    for name, forged in full_dep.forged_receipts(report):
        try:
            full_dep.validate_complete_evidence(forged, required_chips=289, expected=expected)
        except ValueError:
            continue
        raise AssertionError(f"accepted forged 289-chip receipt: {name}")
    return {
        "profile": report["profile"],
        "chips": report["chips"],
        "stages": report["stages"],
        "steps": report["steps"],
        "state_comparisons": report["state_comparisons"],
        "instance_records": len(report["instance_records"]),
        "boundary_transport": report["boundary_transport"],
        "hardware_rack_crossings": report["hardware_rack_crossings"],
        "device_cycles": report["device_cycles"],
    }


def _run_296_cross_rack_case(args, profile, binding, *, seed):
    from opentsp_tools import profile as ot_profile
    from tspc._links import verify_cross_rack_manifest

    asm = os.environ["OTS_ASM"]
    tsp_iss = resolve_tsp_iss()
    lanes = d.PROFILES[profile]
    topo_296 = search.dragonfly_topology(296, links=16)
    g2 = h.make_model(
        h.make_graph(
            [h.make_node("Add", ["x", "y"], ["s"]), h.make_node("Mul", ["s", "x"], ["z"])],
            "crossrack",
            [dist_base.tensor("x", [1, lanes], T.FLOAT), dist_base.tensor("y", [1, lanes], T.FLOAT)],
            [dist_base.tensor("z", [1, lanes], T.FLOAT)],
        ),
        opset_imports=[h.make_opsetid("", 18)],
    )
    rng = np.random.default_rng(seed)
    fd = {
        "x": rng.integers(-5, 6, (1, lanes)).astype(np.float32),
        "y": rng.integers(-5, 6, (1, lanes)).astype(np.float32),
    }
    rf = {"z": ReferenceEvaluator(g2).run(None, fd)[0]}

    with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as td:
        td = Path(td)
        tp = td / "topo296.json"
        tp.write_text(json.dumps({"chips": 296, "links": topo_296["links"]}))
        b_str = ",".join(map(str, binding))
        _, _, man = compile_dist(
            args, profile, "selected", g2.SerializeToString(deterministic=True),
            dist_opts=f"mode=explicit ranks=0,1 inputs=0,0 placement=0,1,1 outputs=1 binding={b_str}",
            topology_path=tp,
        )
        assert man["chips"] == 296, man["chips"]
        assert man.get("racks_used") == [0, 1], man.get("racks_used")
        assert int(man.get("rack_crossings", 0)) >= 1, man.get("rack_crossings")
        ir_links = man.get("inter_rack_links", [])
        assert len(ir_links) >= 1 and all(
            11 <= int(e["from_link"]) < 16 and 11 <= int(e["to_link"]) < 16 for e in ir_links
        ), ir_links
        assert man["transfer_routes"] and all("edge_links" in tr for tr in man["transfer_routes"]), man["transfer_routes"]
        verify_cross_rack_manifest(man, topo_296)

        cache_elf = {}
        elves = []
        for ch in man["chip"]:
            txt = ch["assembly"]
            if txt not in cache_elf:
                ep = td / f"u_{len(cache_elf)}.elf"
                ep.write_bytes(iss.assemble(txt, asm))
                cache_elf[txt] = str(ep)
            elves.append(cache_elf[txt])
        otsm = str(td / "multi296.otsm")
        subprocess.run([asm, "mpack", "--profile", profile, "--topology", str(tp), "-o", otsm, *elves], check=True)
        subprocess.run([tsp_iss, "verify", otsm, "--profile", profile, "--topology", str(tp)], check=True)
        images = subprocess.run([asm, "mobjinput", otsm], text=True, capture_output=True, check=True).stdout

        _, vecs = dist_base.encode_abi_vectors(man, fd, rf, lanes)
        cmds = []
        for c, ch in enumerate(man["chip"]):
            chip_cmds = []
            for w in ch["text_words"]:
                data = bytes.fromhex(w["hex"])
                for wi in range(len(data) // lanes):
                    chip_cmds.append(f"S {w['slice']:x} {w['addr'] + wi:x} {data[wi * lanes:(wi + 1) * lanes].hex(' ')}\n")
            for p in ch["preload"]:
                if p["kind"] == "const":
                    vec = np.frombuffer(bytes.fromhex(p["hex"]), d.DTYPES[p["home"]["dtype"]])
                    for sl, pl in zip(p["home"]["slices"], iss.planes(vec), strict=True):
                        chip_cmds.append(f"S {sl:x} {p['home']['addr']:x} {pl.hex(' ')}\n")
                elif p["kind"] == "bytes":
                    for sl, hx in zip(p["home"]["slices"], p["planes"], strict=True):
                        chip_cmds.append(f"S {sl:x} {p['home']['addr']:x} {bytes.fromhex(hx).hex(' ')}\n")
            for a in ch["args"]:
                for sl, pl in zip(a["home"]["slices"], iss.planes(vecs[a["index"]]), strict=True):
                    chip_cmds.append(f"S {sl:x} {a['home']['addr']:x} {pl.hex(' ')}\n")
            if chip_cmds:
                cmds.append(f"C {c:x}\n" + "".join(chip_cmds))
        res0 = man["results"][0]
        rc, rh = res0["chip"], res0["home"]
        dump_cmds = f"C {rc:x}\n" + "".join(f"D {sl:x} {rh['addr']:x}\n" for sl in rh["slices"])
        harness = "".join(cmds) + dump_cmds + images
        cfg_path = ot_profile.load(profile).path
        for opt, val in (("link-latency", 209), ("link-latency", 228), ("link-jitter-seed", 7)):
            r = subprocess.run(
                [tsp_iss, cfg_path, "--topology", str(tp), f"--{opt}", str(val)],
                input=harness, text=True, capture_output=True, check=True,
            )
            lines = r.stdout.splitlines()
            errs = [ln for ln in lines if ln.startswith("E ")]
            assert errs == ["E - -1 0"] * 296, set(errs)
            idx = lines.index(f"C {rc}")
            plane_bytes = []
            for ln in lines[idx + 2:idx + 2 + len(rh["slices"])]:
                parts = ln.split()
                assert parts[0] == "W", ln
                plane_bytes.append(bytes.fromhex("".join(parts[3:]))[:lanes])
            got = iss.from_planes(plane_bytes, np.float32)[:rf["z"].size].reshape(rf["z"].shape)
            np.testing.assert_array_equal(got.view("u4"), rf["z"].view("u4"), strict=True)
        return {
            "profile": profile,
            "binding": list(binding),
            "racks_used": man["racks_used"],
            "rack_crossings": man["rack_crossings"],
            "relay_chips": man["relay_chips"],
            "routes": man["transfer_routes"],
            "plane_hops": man["plane_hops"],
        }


def check_296_cross_rack_c2c(args):
    direct_mini = _run_296_cross_rack_case(args, "mini", (0, 256), seed=296)
    direct_ref = _run_296_cross_rack_case(args, "ref", (0, 256), seed=297)
    relay_mini = _run_296_cross_rack_case(args, "mini", (0, 257), seed=298)
    assert relay_mini["relay_chips"] == [1] and relay_mini["routes"][0]["path"] == [0, 1, 257] and relay_mini["rack_crossings"] >= 1, relay_mini
    return {"direct_mini": direct_mini, "direct_ref": direct_ref, "relay_mini": relay_mini}


def _valid_289_expectation():
    from tspc.evidence import DeploymentExpectation

    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()

    return DeploymentExpectation(
        placement=tuple(tuple(range(8 * s, 8 * s + 8)) for s in range(36)) + ((288,),),
        weight_fingerprints=tuple(sha(f"stage-{s}") for s in range(37)),
        state_tensors=(32,) * 36 + (0,),
        stage_cycles=(1000,) * 37,
        output_sha256=tuple(tuple(sha(f"out-{step}-{s}") for s in range(37)) for step in range(2)),
    )


def _valid_289_evidence_report():
    fingerprints = [hashlib.sha256(f"stage-{s}".encode()).hexdigest() for s in range(37)]
    records = []
    for step in range(2):
        prev_sha = None
        for sid in range(37):
            phys = list(range(8 * sid, 8 * (sid + 1))) if sid < 36 else [288]
            out_sha = hashlib.sha256(f"out-{step}-{sid}".encode()).hexdigest()
            records.append({
                "step": step,
                "stage_id": sid,
                "phys_chips": phys,
                "weight_fingerprint": fingerprints[sid],
                "output_compared": True,
                "output_sha256": out_sha,
                "input_source": "external" if sid == 0 else "predecessor_device_output",
                "predecessor_stage_id": None if sid == 0 else sid - 1,
                "predecessor_output_sha256": prev_sha,
                "state_comparisons": 32 if sid < 36 else 0,
                "cycles": 1000,
            })
            prev_sha = out_sha
    return {
        "chips": 289,
        "stages": 37,
        "steps": 2,
        "loaded_stages": 37,
        "stage_executions": 74,
        "stage_output_comparisons": 74,
        "state_comparisons": 2304,
        "device_cycles": 74 * 1000,
        "weight_fingerprints": fingerprints,
        "instance_records": records,
        "boundary_transport": "host_mediated",
        "hardware_rack_crossings": 0,
        "persistent_state_verified": True,
        "distinct_stage_weights": True,
        "relocated_bundle": True,
        "full_deployment_execution": True,
        "passed": True,
    }


def check_negative_controls(args):
    from tspc._links import audit_diamond_binding, reconcile_iss_receives, verify_cross_rack_manifest

    lanes = d.PROFILES["mini"]
    m_mini = machine.load("mini")
    g = dist_base.diamond_onnx(lanes)
    raw = g.SerializeToString(deterministic=True)
    bc, _, man = compile_dist(
        args, "mini", "selected", raw,
        dist_opts="mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0 binding=2,0,3,1",
    )

    with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as td:
        # 1. Silently substituted profile must reject at both tspc-opt and tspc-sched.
        p_opt = subprocess.run([args.opt, "--tspc-machine=ref", "--verify-roundtrip"], input=bc, capture_output=True)
        assert p_opt.returncode != 0 and b"digest mismatch" in p_opt.stderr, p_opt.stderr[:250]
        p_sc = subprocess.run(
            [args.sched, "-", "--machine=ref", "-o", str(Path(td) / "sub"), "--ots-asm", os.environ["OTS_ASM"],
             "--manifest", str(Path(td) / "sub.json")],
            input=bc, capture_output=True,
        )
        assert p_sc.returncode != 0 and b"digest mismatch" in p_sc.stderr, p_sc.stderr[:250]

        # 2. Idle chip counted as compute fails reconciliation.
        g2 = h.make_model(
            h.make_graph(
                [h.make_node("Add", ["x", "y"], ["s"]), h.make_node("Mul", ["s", "x"], ["z"])],
                "idle", [dist_base.tensor("x", [1, lanes], T.FLOAT), dist_base.tensor("y", [1, lanes], T.FLOAT)],
                [dist_base.tensor("z", [1, lanes], T.FLOAT)],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        t3_path = Path(td) / "t3.json"
        t3_path.write_text(json.dumps({"chips": 3, "links": [{"a": [0, 0], "b": [1, 1]}, {"a": [1, 0], "b": [2, 1]}]}))
        bc_line, _, man_line = compile_dist(
            args, "mini", "selected", g2.SerializeToString(deterministic=True),
            dist_opts="mode=explicit ranks=0,1 inputs=0,0 placement=0,1,1 outputs=1 binding=0,2",
            topology_path=t3_path,
        )
        rng = np.random.default_rng(9)
        f2 = {"x": rng.integers(-3, 4, (1, lanes)).astype(np.float32),
              "y": rng.integers(-3, 4, (1, lanes)).astype(np.float32)}
        r2 = {"z": ReferenceEvaluator(g2).run(None, f2)[0]}
        _, vecs_l = dist_base.encode_abi_vectors(man_line, f2, r2, lanes)
        bad_idle = json.loads(json.dumps(man_line))
        bad_idle["active_compute_chips"] = [0, 1, 2]
        caught_idle = False
        try:
            reconcile_manifest_and_iss("mini", bad_idle, [r2], [vecs_l])
        except AssertionError:
            caught_idle = True
        assert caught_idle

        # 3. Hidden relay chip fails reconciliation.
        bad_relay = json.loads(json.dumps(man_line))
        bad_relay["relay_chips"] = []
        caught_relay = False
        try:
            reconcile_manifest_and_iss("mini", bad_relay, [r2], [vecs_l])
        except AssertionError:
            caught_relay = True
        assert caught_relay

        # 4 & 5. Per-instance and completeness negative controls fail validate_complete_evidence.
        base_289 = _valid_289_evidence_report()
        exp_289 = _valid_289_expectation()
        full_dep.validate_complete_evidence(base_289, required_chips=289, expected=exp_289)
        for field, val in (
            ("loaded_stages", 36),
            ("stage_executions", 72),
            ("state_comparisons", 1),
            ("distinct_stage_weights", False),
            ("full_deployment_execution", False),
            ("rack_crossings", 1),
            ("hardware_rack_crossings", 1),
        ):
            bad = deepcopy(base_289)
            bad[field] = val
            caught_ev = False
            try:
                full_dep.validate_complete_evidence(bad, required_chips=289, expected=exp_289)
            except ValueError:
                caught_ev = True
            assert caught_ev, field

        for mut_name, mut_fn in (
            ("missing_instance_records", lambda b: b.pop("instance_records")),
            ("omitted_instance", lambda b: b.__setitem__("instance_records", b["instance_records"][:-1])),
            ("reference_input_source", lambda b: b["instance_records"][1].__setitem__("input_source", "reference")),
            ("broken_predecessor_sha", lambda b: b["instance_records"][1].__setitem__("predecessor_output_sha256", "f" * 64)),
        ):
            bad = deepcopy(base_289)
            mut_fn(bad)
            caught_mut = False
            try:
                full_dep.validate_complete_evidence(bad, required_chips=289, expected=exp_289)
            except ValueError:
                caught_mut = True
            assert caught_mut, mut_name

        # 6. Topology mismatch at tspc-sched & verify_links link tampering fail cleanly.
        t3_alt = Path(td) / "t3_alt.json"
        t3_alt.write_text(json.dumps({"chips": 3, "links": [{"a": [0, 1], "b": [2, 0]}, {"a": [1, 0], "b": [2, 1]}]}))
        p_topo = subprocess.run(
            [args.sched, "-", "--machine=mini", f"--topology={t3_alt}", "-o", str(Path(td) / "badt"),
             "--ots-asm", os.environ["OTS_ASM"], "--manifest", str(Path(td) / "badt.json")],
            input=bc_line, capture_output=True,
        )
        assert p_topo.returncode != 0 and b"topology" in p_topo.stderr, p_topo.stderr[:250]
        caught_link = False
        try:
            verify_links([ch["assembly"] for ch in man["chip"]], man["topology"], m_mini.c2c, man["link_dispatch"][:-1])
        except CompilationError:
            caught_link = True
        assert caught_link

        # 7. Exact (chip, cycle, port) ISS receive reconciliation rejects +1 cycle shift & wrong port.
        exp_rx, _ = verify_links([ch["assembly"] for ch in man["chip"]], man["topology"], m_mini.c2c, man.get("link_dispatch"))
        by_chip = {c: [] for c in range(man["chips"])}
        for c, cyc, port in exp_rx:
            by_chip[c].append((cyc, port))
        shifted = deepcopy(by_chip)
        first_c = next(c for c, evs in shifted.items() if evs)
        shifted[first_c][0] = (shifted[first_c][0][0] + 1, shifted[first_c][0][1])
        caught_shift = False
        try:
            reconcile_iss_receives(exp_rx, shifted)
        except (CompilationError, AssertionError, ValueError):
            caught_shift = True
        assert caught_shift

        wrong_port = deepcopy(by_chip)
        wrong_port[first_c][0] = (wrong_port[first_c][0][0], wrong_port[first_c][0][1] ^ 1)
        caught_port = False
        try:
            reconcile_iss_receives(exp_rx, wrong_port)
        except (CompilationError, AssertionError, ValueError):
            caught_port = True
        assert caught_port

        # 8. Swapped diamond binding & fabricated intra-rack rack_crossings reject.
        caught_perm = False
        try:
            audit_diamond_binding(man, owners=(0, 2, 3, 1, 0), limits=m_mini.c2c)
        except (CompilationError, AssertionError, ValueError):
            caught_perm = True
        assert caught_perm

        fake_xr = json.loads(json.dumps(man))
        fake_xr["rack_crossings"] = 1
        fake_xr["racks_used"] = [0, 1]
        caught_xr = False
        try:
            verify_cross_rack_manifest(fake_xr, {"chips": 4, "links": []})
        except (CompilationError, AssertionError, ValueError):
            caught_xr = True
        assert caught_xr

    return {"negative_controls_verified": 10}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument(
        "--profile-matrix-baseline",
        type=Path,
        default=Path(os.environ["OPENTSP_PROFILE_MATRIX_BASELINE"]) if os.environ.get("OPENTSP_PROFILE_MATRIX_BASELINE") else None,
    )
    args = p.parse_args()
    report = {
        "diamond_24_and_groups": check_24_diamond_bindings_and_repeated_groups(args),
        "profile_matrix_30": check_profile_matrix(args),
        "multinode_and_relays": check_multinode_contention_and_relays(args),
        "multirack_289_synth36L_fp8": check_289_chip_relocated(args),
        "cross_rack_296_c2c": check_296_cross_rack_c2c(args),
        "negative_controls": check_negative_controls(args),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
