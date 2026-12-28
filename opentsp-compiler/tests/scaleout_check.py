#!/usr/bin/env python3
"""Scale-out verification suite: multi-rack scale-out (>264 chips & --topology JSON), cross-node tp>8 (16/32)
with striped multi-node collectives, native OpenTSP FP8 (e4m3 & fp8_rate=2), and compositional verification.

Set TSP_ISS to the Rust ISS CLI executable or pass --tsp-iss.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

def _argument_parser(bootstrap=False):
    """Create the CLI grammar shared by bootstrap and normal execution."""
    ap = argparse.ArgumentParser(description='Scale-out verification suite')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true', help='run lightweight synthetic/smoke verification (default)')
    mode.add_argument('--full', action='store_true', help='include full-size frontier compositional runs (heavy)')
    ap.add_argument('--tspc-opt', default=None if bootstrap else os.environ.get('TSPC_OPT', os.path.join(TSPC_ROOT, 'compiler/build/bin/tspc-opt')))
    ap.add_argument('--tspc-sched', default=None if bootstrap else os.environ.get('TSPC_SCHED', os.path.join(TSPC_ROOT, 'compiler/build/bin/tspc-sched')))
    ap.add_argument('--asm', default=None if bootstrap else os.environ.get('OTS_ASM', 'ots-asm'))
    ap.add_argument('--tsp-iss', default=None if bootstrap else os.environ.get('TSP_ISS'))
    ap.add_argument('--cache-dir', default=None if bootstrap else search.DEFAULT_CACHE_DIR)
    ap.add_argument('--work', required=True, help='persisted work directory')
    ap.add_argument('--out', required=True, help='output JSON report path')
    ap.add_argument('--resume', action='store_true', help='resume check4_compositional from existing --out JSON')
    return ap


from qualification_report import early_begin
early_begin(enabled=__name__ == '__main__', output_flag='--out', tier='scaleout', parser_factory=lambda: _argument_parser(bootstrap=True))

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TSPC_ROOT = os.path.normpath(os.path.join(HERE, ".."))
for p in (TSPC_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import opentsp_models  # noqa: E402
from tspc import machine, runtime, search, staged, step_args, tile_interp, tile_ref as T  # noqa: E402
from opentsp_models.spec import ModelSpec  # noqa: E402


FRONTIER_MODELS = (
    ("Qwen3.5-4B", os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3.5-4B"), (("f16", 512), ("fp8", 512)), 512, 0, 16, "auto"),
    ("Qwen3-8B", os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3-8B"), (("f16", 512), ("fp8", 512)), 512, 0, 16, "auto"),
    ("Qwen3.8-Flash-Next", os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3.8-Flash-Next"), (("f16", 512), ("fp8", 128)), 8192, 32, 16, 2),
    # Omit f16: f16 needs 7171 vs 7168 KiB SRAM at E/ep=1, tp=8 and o_groups=8 forbids tp > 8; native fp8 unlocks DeepSeek-V4.1-Flash.
    ("DeepSeek-V4.1-Flash", os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "DeepSeek-V4.1-Flash"), (("fp8", 384),), 16384, 96, 8, 2),
    # Omit f16 at 512-chip stage scale: native fp8 enables Kimi-K3 within 512 chips per stage.
    ("Kimi-K3", os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Kimi-K3"), (("fp8", 512),), 49152, 32, 32, 2),
)


def _run_cmd(cmd, stdin_text=None, expect_ok=True):
    p = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, check=False)
    if expect_ok and p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}"
        )
    if not expect_ok and p.returncode == 0:
        raise RuntimeError(f"Command unexpectedly succeeded: {' '.join(cmd)}")
    return p


def _assert_bit_eq(a, b, label=""):
    aa, bb = np.asarray(a), np.asarray(b)
    assert aa.shape == bb.shape and aa.dtype == bb.dtype, (
        f"{label}: shape/dtype mismatch {aa.shape}/{aa.dtype} vs {bb.shape}/{bb.dtype}"
    )
    vt = np.uint8 if aa.dtype == np.uint8 else (np.uint16 if aa.dtype == np.float16 else np.uint32)
    if not np.array_equal(aa.view(vt), bb.view(vt)):
        diff = float(np.max(np.abs(aa.astype(np.float32) - bb.astype(np.float32))))
        raise AssertionError(f"{label}: L1 != ISS bit mismatch (max_abs={diff})")


def _dense_spec(layers=1, hidden=640, ffn=1280, heads=16, kv_heads=16, head_dim=40, vocab=640):
    return ModelSpec(
        family="llama",
        layers=layers,
        hidden=hidden,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        ffn=ffn,
        vocab=vocab,
        max_positions=256,
        norm="rmsnorm",
        norm_eps=1e-6,
        positions="rope",
        rope_theta=10000.0,
        mlp="swiglu",
        tied_head=False,
    )


def _compile_and_run_layer_l0(l0_text, arg_specs, chips, profile, work_dir, a,
                              mode="explicit", ep=1, weight_banks=1, lat_spec="209",
                              compile_only=False):
    os.makedirs(work_dir, exist_ok=True)
    l0_path = os.path.join(work_dir, "step.l0.mlir")
    l1_path = os.path.join(work_dir, "step.l1.mlir")
    plan_path = os.path.join(work_dir, "plan.json")
    man_path = os.path.join(work_dir, "sys.json")
    ots_prefix = os.path.join(work_dir, "sys")

    axes = [{"name": "tp", "size": chips}] if ep == 1 else [
        {"name": "ep", "size": ep}, {"name": "tp", "size": chips // ep}
    ]
    st_entry = {"id": 0, "mesh": "m0", "mode": mode, "chips": list(range(chips))}
    if ep > 1:
        st_entry["ep"] = ep
    plan_obj = {
        "version": 1,
        "profile": profile,
        "objective": "latency",
        "rows": arg_specs[0][1][0],
        "groups": 1,
        "budget": 1.0,
        "identity_order": False,
        "meshes": [{"name": "m0", "axes": axes, "chips": list(range(chips))}],
        "stages": [st_entry],
    }
    if weight_banks != 1:
        plan_obj["weight_banks"] = weight_banks
    open(l0_path, "w").write(l0_text)
    json.dump(plan_obj, open(plan_path, "w"), indent=2)

    opt_cmd = [
        a.tspc_opt, f"--tspc-machine={profile}",
        f"--tspc-partition=plan={plan_path} machine={profile}",
        f"--tspc-lower-general=machine={profile}",
        "--mlir-print-op-generic", l0_path,
    ]
    l1_text = _run_cmd(opt_cmd).stdout
    open(l1_path, "w").write(l1_text)

    sched_cmd = [
        a.tspc_sched, "--system", l1_path, "-o", ots_prefix, "--manifest", man_path,
        "--ots-asm", a.asm, f"--machine={profile}", f"--weight-banks={weight_banks}",
        "--max-chips=4096",
    ]
    _run_cmd(sched_cmd)
    man = json.load(open(man_path))
    if compile_only:
        return man, ots_prefix, None, None

    machine.use(profile)
    VL = machine.get().vlanes
    syn = staged._synthesize_stage_args(arg_specs, seed=17)
    vis = staged._default_visible_fn(syn)
    l1_res = step_args.residents(arg_specs, syn, VL, l1_text=l1_text)
    iss_res = {k: v.copy() for k, v in l1_res.items()}
    la = step_args.l1_args(step_args.arg_listing(l1_text), syn, VL, vis)

    l1_outs = tile_interp.run(l1_text, l1_res, la)
    sys_opts = {"link_jitter_seed": int(lat_spec.split(":")[1])} if str(lat_spec).startswith("jitter:") else {
        "link_latency": int(lat_spec)
    }
    rt = runtime.Runtime(man, iss_res, a.asm, **sys_opts)
    R_stage = arg_specs[0][1][0]
    slot = [int(x) for x in syn["slots"]] if "slots" in syn else [0] * R_stage
    iss_outs, cyc = rt.step(la, slot)

    assert len(iss_outs) == len(l1_outs)
    for idx, (yo, lo) in enumerate(zip(iss_outs, l1_outs)):
        _assert_bit_eq(yo, lo, label=f"{work_dir}/out[{idx}]")
    for sym, p_iss in rt.pools().items():
        _assert_bit_eq(p_iss, l1_res[sym], label=f"{work_dir}/pool[{sym}]")
    return man, ots_prefix, cyc, l1_outs


def _validate_topology_schema(topo, K):
    assert int(topo["chips"]) == K, f"expected chips={K}, got {topo['chips']}"
    edges = set()
    used_ports = set()
    rack_links = []
    for e in topo["links"]:
        ca, la = int(e["a"][0]), int(e["a"][1])
        cb, lb = int(e["b"][0]), int(e["b"][1])
        assert 0 <= ca < K and 0 <= cb < K
        assert 0 <= la < 16 and 0 <= lb < 16
        assert (ca, la) not in used_ports and (cb, lb) not in used_ports
        used_ports.add((ca, la))
        used_ports.add((cb, lb))
        edges.add(((ca, la), (cb, lb)))
        edges.add(((cb, lb), (ca, la)))
        if (ca // 256) != (cb // 256):
            rack_links.append((ca, la, cb, lb))
            assert 11 <= la < 16 and 11 <= lb < 16, f"inter-rack edge must use links 11..15: {(ca, la)}<->{(cb, lb)}"
    if K > 256:
        assert len(rack_links) > 0, f"K={K} > 256 has no inter-rack links"
    return len(edges) // 2, rack_links


def _execute_cross_rack(a, work, topology_path):
    from opentsp_tools import profile

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    header = ".arch opentsp-tsa\n.profile ref\n.section text\n"
    # Send two distinct SRAM words from chip 0 to chip 256 on inter-rack link 11.
    # For ref, a MEM[0] read reaches the TX queue 19 cycles later. The RX writes
    # the eastbound stream one cycle after issue, followed by 13 cycles to MEM[0].
    send = header
    receive = header
    for index in range(2):
        offset = 64 * index
        send += (
            f"bundle @cycle={10 + offset} {{\n  MEM[0]: read {index:#x}, W:0, 0x0\n}}\n"
            f"bundle @cycle={29 + offset} {{\n  C2C.W.TX[0]: send 0x100, 0xb, W:0\n}}\n"
        )
        receive += (
            f"bundle @cycle={300 + offset} {{\n  C2C.W.RX[0]: receive 0x0, 0xb, E:0\n}}\n"
            f"bundle @cycle={314 + offset} {{\n  MEM[0]: write {index:#x}, E:0, 0x0\n}}\n"
        )
    objects = {}
    for name, program in (("send0", send), ("recv256", receive), ("nop", header)):
        source, obj = work / f"{name}.ots", work / f"{name}.elf"
        source.write_text(program)
        _run_cmd([a.asm, "asm", "-o", str(obj), str(source)])
        objects[name] = str(obj)
    elves = [objects["nop"]] * 272
    elves[0], elves[256] = objects["send0"], objects["recv256"]
    manifest = str(work / "multi272.otsm")
    _run_cmd([a.asm, "mpack", "--profile", "ref", "--topology", topology_path, "-o", manifest, *elves])
    _run_cmd([a.tsp_iss, "verify", manifest, "--profile", "ref", "--topology", topology_path])

    # Use the verified object's IQ images with explicit nonzero SRAM preloads
    # and receiver-side dumps through the ISS harness.
    images = _run_cmd([a.asm, "mobjinput", manifest]).stdout
    ref = profile.load("ref")
    words = [bytes((index + lane) % 251 + 1 for lane in range(ref.vlanes)) for index in (0, 37)]
    preloads = "".join(f"S 0 {index:x} {word.hex(' ')}\n" for index, word in enumerate(words))
    harness = f"C 0\n{preloads}C 100\nD 0 0\nD 0 1\n{images}"
    (work / "sram.in").write_text(harness)
    modes = (("link-latency", 209), ("link-latency", 228), ("link-jitter-seed", 7))
    for option, value in modes:
        result = _run_cmd([a.tsp_iss, ref.path, "--topology", topology_path, f"--{option}", str(value)],
                          stdin_text=harness)
        (work / f"{option}-{value}.out").write_text(result.stdout)
        lines = result.stdout.splitlines()
        errors = [line for line in lines if line.startswith("E ")]
        assert errors == ["E - -1 0"] * 272, f"cross-rack ISS diagnostics ({option} {value}): {set(errors)}"
        receiver = lines.index("C 256")
        assert lines[receiver + 1:receiver + 4] == [
            "E - -1 0", *(f"W 0 {index:x} {word.hex(' ')}" for index, word in enumerate(words))
        ], f"incorrect destination SRAM ({option} {value})"
    return dict(fixed_link_latencies=[209, 228], link_jitter_seed=7, words_per_run=len(words),
                evidence_level="cross_rack_transfer", full_deployment_execution=False)


def check1_multi_rack(a, work):
    w = os.path.join(work, "check1_multirack")
    os.makedirs(w, exist_ok=True)

    # 1a. LinkLedger C++ 8-check self-test
    st_p = _run_cmd([a.tspc_sched, "--selftest-links"])
    assert "ALL 8 CHECKS PASSED" in (st_p.stdout + st_p.stderr), st_p.stdout + st_p.stderr

    # 1b. Python & C++ topology.md sec.7 JSON emission & validation for K=272 and K=512
    topo_272 = search.dragonfly_topology(272, links=16)
    e272, rlinks_272 = _validate_topology_schema(topo_272, 272)
    topo_272_path = os.path.join(w, "topo_272.json")
    json.dump(topo_272, open(topo_272_path, "w"))

    topo_512 = search.dragonfly_topology(512, links=16)
    e512, rlinks_512 = _validate_topology_schema(topo_512, 512)
    topo_512_path = os.path.join(w, "topo_512.json")
    json.dump(topo_512, open(topo_512_path, "w"))

    # Verify cross-rack shortest path routing between chip 0 and chip 256 (direct link 11 hop) & chip 271
    p_0_256 = search.topology_route_hops(topo_272, 0, 256)
    p_0_271 = search.topology_route_hops(topo_272, 0, 271)
    assert p_0_256 == [0, 256], f"expected direct rack hop [0, 256], got {p_0_256}"
    assert len(p_0_271) >= 2 and p_0_271[0] == 0 and p_0_271[-1] == 271

    # 1b-2. 41,600-chip (163 racks) 2D HyperX multi-rack sanity check
    topo_41600 = search.dragonfly_topology(41600, links=16)
    e41600, rl41600 = _validate_topology_schema(topo_41600, 41600)
    p_0_41599 = search.topology_route_hops(topo_41600, 0, 41599)
    assert len(p_0_41599) >= 2 and p_0_41599[0] == 0 and p_0_41599[-1] == 41599, (
        f"expected valid route 0..41599, got {p_0_41599}"
    )

    iss_272 = _execute_cross_rack(a, Path(w) / "iss_272", topo_272_path)

    # 1d. 272-chip (34 stages x 8 chips) synthetic multi-rack plan via tspc-opt + tspc-sched --cost-only --topology --emit-topology
    spec_34 = _dense_spec(layers=34, hidden=320, ffn=640, heads=8, kv_heads=8, head_dim=40, vocab=320)
    ml_34 = opentsp_models.ModelLayers.from_spec("dense", spec_34, label="synth_34L")
    l0_34 = ml_34.make_full_l0(rows=1, pages=2, slots=32, state_slots=4)
    plan_272 = {
        "version": 1,
        "profile": "ref",
        "objective": "latency",
        "rows": 1,
        "groups": 1,
        "budget": 1.0,
        "identity_order": False,
        "meshes": [
            {"name": f"m{i}", "axes": [{"name": "tp", "size": 8}], "chips": list(range(8 * i, 8 * (i + 1)))}
            for i in range(34)
        ],
        "stages": [
            (
                {"id": i, "mesh": f"m{i}", "mode": "explicit", "first_layer": i, "end_layer": i + 1}
                if i < 33
                else {"id": 33, "mesh": "m33", "mode": "explicit", "first_layer": 33, "end_layer": 34, "template": "shared_head"}
            )
            for i in range(34)
        ],
    }
    l0_34_path = os.path.join(w, "synth34.l0.mlir")
    l1_34_path = os.path.join(w, "synth34.l1.mlir")
    plan_272_path = os.path.join(w, "plan_272.json")
    emitted_topo_path = os.path.join(w, "emitted_272.json")
    open(l0_34_path, "w").write(l0_34)
    json.dump(plan_272, open(plan_272_path, "w"), indent=2)
    l1_34 = _run_cmd([
        a.tspc_opt, "--tspc-machine=ref",
        f"--tspc-partition=plan={plan_272_path} machine=ref",
        "--tspc-lower-general=machine=ref",
        "--mlir-print-op-generic", l0_34_path,
    ]).stdout
    open(l1_34_path, "w").write(l1_34)

    emitted_topo_gen_path = os.path.join(w, "emitted_gen_272.json")
    cost_gen_p = _run_cmd([
        a.tspc_sched, "--system", "--cost-only", l1_34_path,
        "--machine=ref", "--max-chips=4096", f"--plan={plan_272_path}",
        f"--emit-topology={emitted_topo_gen_path}",
    ])
    cost_gen_272 = json.loads(cost_gen_p.stdout)
    assert int(cost_gen_272["chips"]) == 272, cost_gen_272
    _validate_topology_schema(json.load(open(emitted_topo_gen_path)), 272)

    cost_p = _run_cmd([
        a.tspc_sched, "--system", "--cost-only", l1_34_path,
        "--machine=ref", "--max-chips=4096", f"--plan={plan_272_path}",
        f"--topology={topo_272_path}", f"--emit-topology={emitted_topo_path}",
    ])
    cost_272 = json.loads(cost_p.stdout)
    assert int(cost_272["chips"]) == 272, cost_272
    assert os.path.isfile(emitted_topo_path)
    _validate_topology_schema(json.load(open(emitted_topo_path)), 272)

    # 1e. Verify K > 512 fails cleanly without --cost-only due to 9-bit chip_id limit
    spec_65 = _dense_spec(layers=65, hidden=320, ffn=640, heads=8, kv_heads=8, head_dim=40, vocab=320)
    ml_65 = opentsp_models.ModelLayers.from_spec("dense", spec_65, label="synth_65L")
    l0_65 = ml_65.make_full_l0(rows=1, pages=2, slots=32, state_slots=4)
    plan_520 = {
        "version": 1,
        "profile": "ref",
        "objective": "latency",
        "rows": 1,
        "groups": 1,
        "budget": 1.0,
        "identity_order": False,
        "meshes": [
            {"name": f"m{i}", "axes": [{"name": "tp", "size": 8}], "chips": list(range(8 * i, 8 * (i + 1)))}
            for i in range(65)
        ],
        "stages": [
            (
                {"id": i, "mesh": f"m{i}", "mode": "explicit", "first_layer": i, "end_layer": i + 1}
                if i < 64
                else {"id": 64, "mesh": "m64", "mode": "explicit", "first_layer": 64, "end_layer": 65, "template": "shared_head"}
            )
            for i in range(65)
        ],
    }
    l0_65_path = os.path.join(w, "synth65.l0.mlir")
    l1_65_path = os.path.join(w, "synth65.l1.mlir")
    plan_520_path = os.path.join(w, "plan_520.json")
    open(l0_65_path, "w").write(l0_65)
    json.dump(plan_520, open(plan_520_path, "w"), indent=2)
    l1_65 = _run_cmd([
        a.tspc_opt, "--tspc-machine=ref",
        f"--tspc-partition=plan={plan_520_path} machine=ref",
        "--tspc-lower-general=machine=ref",
        "--mlir-print-op-generic", l0_65_path,
    ]).stdout
    open(l1_65_path, "w").write(l1_65)
    # Cost-only succeeds at K=520; full system assembly rejects >512 cleanly
    cost_520 = json.loads(_run_cmd([
        a.tspc_sched, "--system", "--cost-only", l1_65_path, "--machine=ref", "--max-chips=4096",
    ]).stdout)
    assert int(cost_520["chips"]) == 520, cost_520
    fail_520 = _run_cmd([
        a.tspc_sched, "--system", l1_65_path, "-o", os.path.join(w, "bad520"),
        "--manifest", os.path.join(w, "bad520.json"), "--ots-asm", a.asm,
        "--machine=ref", "--max-chips=4096",
    ], expect_ok=False)
    err_520 = fail_520.stderr + fail_520.stdout
    assert "512" in err_520 and ("chip_id" in err_520 or "9-bit" in err_520), err_520

    return {
        "selftest_links": "ALL 8 CHECKS PASSED",
        "topo_272_edges": e272,
        "topo_272_rack_links": len(rlinks_272),
        "topo_512_edges": e512,
        "topo_512_rack_links": len(rlinks_512),
        "topo_41600_edges": e41600,
        "topo_41600_rack_links": len(rl41600),
        "rust_iss_272_verified": True,
        "rust_iss_272_execution": iss_272,
        "cost_only_272_schedule_end": cost_272["schedule_end"],
        "cost_only_evidence_level": "cost_only",
        "cost_only_520_chips": cost_520["chips"],
        "gt512_diag_rejected": True,
        "passed": True,
    }


def _collect_inter_node_links(ots_prefix, chips):
    pat = re.compile(r'send\s+0x([0-9a-fA-F]+),\s*0x([0-9a-fA-F]+),')
    links = set()
    endpoints = set()
    dirs = set()
    cross_sends = 0
    for c in range(chips):
        path = f"{ots_prefix}.chip{c}.ots"
        text = open(path).read()
        for dst_h, link_h in pat.findall(text):
            dst = int(dst_h, 16)
            link = int(link_h, 16)
            if (dst // 8) != (c // 8):
                cross_sends += 1
                links.add(link)
                endpoints.add((c, link, dst))
                dirs.add((c // 8, dst // 8))
    return cross_sends, sorted(links), sorted(endpoints), sorted(dirs)


def _man_stats(man):
    chips = man.get("chip", [])
    end = max([int(c.get("last", 0)) for c in chips] or [0])
    fp8_pair = sum(int(c.get("stats", {}).get("fp8_pair", 0)) for c in chips)
    weight_words = 0
    for c in chips:
        for p in c.get("preload", []):
            if p.get("kind") == "block":
                rows = int(p["rows"])
                rpl = 16 if p.get("dtype") == "e4m3" else 8
                weight_words += len(p["group"]) * ((rows + rpl - 1) // rpl)
    return {"end": end, "fp8_pair": fp8_pair, "weight_words": weight_words}


def check2_tp_gt8(a, work):
    w = os.path.join(work, "check2_tp_gt8")
    os.makedirs(w, exist_ok=True)

    # Check tp=16 (2 nodes) on L1 == ISS under both fixed latency and jitter, plus bidirectional cross-node sends
    spec16 = _dense_spec(layers=1, hidden=640, ffn=1280, heads=16, kv_heads=16, head_dim=40, vocab=640)
    ml16 = opentsp_models.ModelLayers.from_spec("dense", spec16, label="synth_tp16")
    l0_16 = ml16.make_layer_l0("decoder", 1, rows=1, pages=2, slots=32, state_slots=4)
    specs16, _, _ = staged._parse_func_specs(l0_16, "main")

    man16_lat, pfx16, cyc16_209, _ = _compile_and_run_layer_l0(
        l0_16, specs16, 16, "ref", os.path.join(w, "tp16_lat209"), a, lat_spec="209"
    )
    _, _, cyc16_jit, _ = _compile_and_run_layer_l0(
        l0_16, specs16, 16, "ref", os.path.join(w, "tp16_jitter7"), a, lat_spec="jitter:7"
    )
    assert cyc16_209 == cyc16_jit, f"tp=16 timing changed with link jitter: {cyc16_209} vs {cyc16_jit}"
    cross_sends16, inter_links16, endpoints16, dirs16 = _collect_inter_node_links(pfx16, 16)
    assert cross_sends16 > 0 and len(dirs16) == 2 and len(endpoints16) >= 2, (
        f"expected bidirectional cross-node traffic on tp=16, got dirs={dirs16}, endpoints={endpoints16}"
    )

    # Verify parallel-link striping with a 16-chip topology adding parallel links between node 0 and node 1 (link 7 & 8)
    topo16_dual = search.dragonfly_topology(16, links=16)
    topo16_dual["links"].append({"a": [0, 8], "b": [8, 8]})
    topo16_dual_path = os.path.join(w, "topo16_dual.json")
    json.dump(topo16_dual, open(topo16_dual_path, "w"))
    d_dual = os.path.join(w, "tp16_dual_link")
    os.makedirs(d_dual, exist_ok=True)
    open(os.path.join(d_dual, "step.l0.mlir"), "w").write(l0_16)
    plan16 = {
        "version": 1, "profile": "ref", "objective": "latency", "rows": 1, "groups": 1,
        "budget": 1.0, "identity_order": False,
        "meshes": [{"name": "m0", "axes": [{"name": "tp", "size": 16}], "chips": list(range(16))}],
        "stages": [{"id": 0, "mesh": "m0", "mode": "explicit", "chips": list(range(16))}],
    }
    json.dump(plan16, open(os.path.join(d_dual, "plan.json"), "w"), indent=2)
    l1_dual = _run_cmd([
        a.tspc_opt, "--tspc-machine=ref",
        f"--tspc-partition=plan={os.path.join(d_dual, 'plan.json')} machine=ref",
        "--tspc-lower-general=machine=ref", "--mlir-print-op-generic", os.path.join(d_dual, "step.l0.mlir"),
    ]).stdout
    open(os.path.join(d_dual, "step.l1.mlir"), "w").write(l1_dual)
    _run_cmd([
        a.tspc_sched, "--system", os.path.join(d_dual, "step.l1.mlir"),
        "-o", os.path.join(d_dual, "sys"), "--manifest", os.path.join(d_dual, "sys.json"),
        "--ots-asm", a.asm, "--machine=ref", f"--topology={topo16_dual_path}",
    ])
    _, striped_links16, striped_eps16, _ = _collect_inter_node_links(os.path.join(d_dual, "sys"), 16)
    assert len(striped_links16) >= 2, f"expected multi-link striping over links [7, 8], got {striped_links16}"

    # Check tp=32 (4 nodes, 32 chips) on L1 == ISS
    spec32 = _dense_spec(layers=1, hidden=640, ffn=1280, heads=32, kv_heads=32, head_dim=20, vocab=640)
    ml32 = opentsp_models.ModelLayers.from_spec("dense", spec32, label="synth_tp32")
    l0_32 = ml32.make_layer_l0("decoder", 1, rows=1, pages=2, slots=32, state_slots=4)
    specs32, _, _ = staged._parse_func_specs(l0_32, "main")
    man32, pfx32, cyc32_209, _ = _compile_and_run_layer_l0(
        l0_32, specs32, 32, "ref", os.path.join(w, "tp32_lat209"), a, lat_spec="209"
    )
    cross_sends32, inter_links32, endpoints32, dirs32 = _collect_inter_node_links(pfx32, 32)
    assert cross_sends32 > 0 and len(endpoints32) >= 4, (cross_sends32, endpoints32)

    s16 = _man_stats(man16_lat)
    s32 = _man_stats(man32)
    return {
        "tp16_schedule_end": s16["end"],
        "tp16_iss_cyc_209": cyc16_209,
        "tp16_iss_cyc_jitter7": cyc16_jit,
        "tp16_cross_sends": cross_sends16,
        "tp16_inter_node_links": inter_links16,
        "tp16_dual_striped_links": striped_links16,
        "tp16_dual_striped_endpoints": striped_eps16,
        "tp32_schedule_end": s32["end"],
        "tp32_iss_cyc_209": cyc32_209,
        "tp32_cross_sends": cross_sends32,
        "tp32_inter_node_endpoints": endpoints32,
        "passed": True,
    }


def _check_fp8_edge_numerics(a, w):
    """Exact bit-for-bit check of E4M3 conversions and abc.e4m3 edge cases: subnormals, +0/-0, RNE ties,
    maxfin (+-448), overflow (+-464, +-1e5), +-inf, and NaN."""
    import torch

    class _EdgeStep(torch.nn.Module):
        def forward(self, x, w):
            xr = x.to(torch.float8_e4m3fn).float()
            y1 = torch.nn.functional.linear(xr, w.float())
            x16 = x.half().to(torch.float8_e4m3fn).float()
            y2 = torch.nn.functional.linear(x16, w.float())
            return y1 + y2

    from tspc import fx
    specs = [("x", [1, 320], "f32", "runtime"), ("w", [320, 320], "f8E4M3FN", "weight")]
    l0 = fx.module(_EdgeStep(), specs, fx.dummy_args(specs), name="fp8_edge")
    edge_dir = os.path.join(w, "fp8_edge")
    os.makedirs(edge_dir, exist_ok=True)
    l0_p = os.path.join(edge_dir, "edge.l0.mlir")
    l1_p = os.path.join(edge_dir, "edge.l1.mlir")
    man_p = os.path.join(edge_dir, "edge.json")
    open(l0_p, "w").write(l0)
    l1 = _run_cmd([a.tspc_opt, "--tspc-machine=ref", "--tspc-lower-general=machine=ref", "--mlir-print-op-generic", l0_p]).stdout
    open(l1_p, "w").write(l1)
    _run_cmd([a.tspc_sched, "--system", l1_p, "-o", os.path.join(edge_dir, "edge"), "--manifest", man_p, "--ots-asm", a.asm, "--machine=ref"])
    man = json.load(open(man_p))

    machine.use("ref")
    rng = np.random.default_rng(123)
    x_vec = np.zeros(320, dtype=np.float32)
    specials = np.array([
        0.0, -0.0, 2.0 ** -10, -(2.0 ** -10), 2.0 ** -9, -(2.0 ** -9), 1.5 * (2.0 ** -9),
        416.0, 432.0, -432.0, 448.0, -448.0, 464.0, -464.0, 1e5, -1e5, np.inf, -np.inf,
    ], dtype=np.float32)
    x_vec[:len(specials)] = specials
    x_vec[len(specials):] = rng.normal(0.0, 1.0, size=320 - len(specials)).astype(np.float32)

    W_bytes = np.zeros((320, 320), dtype=np.uint8)
    # Row 0: identity unit on lane 2 (subnormal threshold), Row 1: exact +0/-0 (-0.0 * +0.0 everywhere else),
    # Row 2: cancellation +448 + -448 = +0.0, Row 3: RNE tie on 432 -> 448, Row 4: NaN propagation row,
    # Rows 5..319: random finite E4M3 weights.
    W_bytes[0, 2] = T.to_e4m3(np.array([1.0], np.float32))[0]
    W_bytes[1, :] = 0x80  # -0.0
    W_bytes[2, 10] = T.to_e4m3(np.array([1.0], np.float32))[0]
    W_bytes[2, 11] = T.to_e4m3(np.array([1.0], np.float32))[0]
    W_bytes[3, 8] = T.to_e4m3(np.array([1.0], np.float32))[0]
    W_bytes[4, 0] = 0x7F  # NaN
    # Row 5: every product has opposite sign bits and zero weight -> exact -0.0 sum
    W_bytes[5, :] = np.where(np.signbit(x_vec), np.uint8(0x00), np.uint8(0x80))
    W_bytes[6:, :] = T.to_e4m3(rng.normal(0.0, 0.5, size=(314, 320)).astype(np.float32))

    # Also test tile_ref direct vector edge conversions on NaN separately
    x_with_nan = x_vec.copy()
    x_with_nan[18] = np.nan
    assert int(T.to_e4m3(np.array([np.nan], np.float32))[0]) == 0x7F
    assert int(T.to_e4m3(np.array([np.inf], np.float32))[0]) == 0x7E
    assert int(T.to_e4m3(np.array([-np.inf], np.float32))[0]) == 0xFE
    assert int(T.to_e4m3(np.array([432.0], np.float32))[0]) == 0x7E
    assert int(T.to_e4m3(np.array([-0.0], np.float32))[0]) == 0x80

    # Pure L1 vs ISS check on edge input (finite + specials + +/-inf + overflow)
    res_l1 = {"w": W_bytes}
    res_iss = {"w": W_bytes.copy()}
    la = [x_vec]
    l1_out = tile_interp.run(l1, res_l1, la)
    rt = runtime.Runtime(man, res_iss, a.asm, link_latency=209)
    iss_out, cyc = rt.step(la, [0])
    assert len(iss_out) == len(l1_out) == 1
    _assert_bit_eq(iss_out[0], l1_out[0], label="fp8_edge")
    assert np.isnan(iss_out[0][4]), "expected NaN row output in lane 4"
    return {"cycles": cyc, "specials_tested": int(len(specials)), "nan_row_verified": True}


def check3_fp8(a, work):
    w = os.path.join(work, "check3_fp8")
    os.makedirs(w, exist_ok=True)

    edge_res = _check_fp8_edge_numerics(a, w)

    # Compare FP16 vs FP8 SRAM usage & L1 == ISS on 1L dense transformer (ref tp=1, ref tp=2, test/fp8_rate2 tp=1)
    spec = _dense_spec(layers=1, hidden=640, ffn=1280, heads=8, kv_heads=8, head_dim=80, vocab=640)
    ml_f16 = opentsp_models.ModelLayers.from_spec("dense", spec, label="dense_f16", weight_dtype="f16")
    ml_fp8 = opentsp_models.ModelLayers.from_spec("dense", spec, label="dense_fp8", weight_dtype="fp8")

    l0_f16 = ml_f16.make_layer_l0("decoder", 1, rows=1, pages=2, slots=32, state_slots=4)
    l0_fp8 = ml_fp8.make_layer_l0("decoder", 1, rows=1, pages=2, slots=32, state_slots=4)
    l0_fp8_r2 = ml_fp8.make_layer_l0("decoder", 1, rows=2, pages=2, slots=32, state_slots=4)
    sp_f16, _, _ = staged._parse_func_specs(l0_f16, "main")
    sp_fp8, _, _ = staged._parse_func_specs(l0_fp8, "main")
    sp_fp8_r2, _, _ = staged._parse_func_specs(l0_fp8_r2, "main")

    man_f16, _, _, _ = _compile_and_run_layer_l0(l0_f16, sp_f16, 1, "ref", os.path.join(w, "dense_f16_tp1"), a)
    man_fp8_1, _, cyc_fp8_1, _ = _compile_and_run_layer_l0(l0_fp8, sp_fp8, 1, "ref", os.path.join(w, "dense_fp8_tp1"), a)
    man_fp8_2, _, cyc_fp8_2, _ = _compile_and_run_layer_l0(l0_fp8, sp_fp8, 2, "ref", os.path.join(w, "dense_fp8_tp2"), a)
    man_r2, _, cyc_r2, _ = _compile_and_run_layer_l0(
        l0_fp8_r2, sp_fp8_r2, 1, "test/fp8_rate2", os.path.join(w, "dense_fp8_rate2_tp1_r2"), a
    )

    sf16 = _man_stats(man_f16)
    sfp8 = _man_stats(man_fp8_1)
    sr2 = _man_stats(man_r2)
    assert sfp8["weight_words"] < sf16["weight_words"], (
        f"expected FP8 weight_words ({sfp8['weight_words']}) < FP16 weight_words ({sf16['weight_words']})"
    )
    fp8_pairs_dense = sr2["fp8_pair"]
    assert fp8_pairs_dense > 0, f"expected fp8_pair > 0 on test/fp8_rate2 (rows=2), got {sr2}"

    # MoE FP8 FFN on ref (ep=2, rows=1) and test/fp8_rate2 (tp=1, rows=2)
    l0_moe = opentsp_models.make_moe_ffn_l0(rows=1, hidden=320, experts=4, moe_inter=320, topk=2, weight_dtype="fp8")
    sp_moe, _, _ = staged._parse_func_specs(l0_moe, "main")
    man_moe_ref, _, cyc_moe_ref, _ = _compile_and_run_layer_l0(
        l0_moe, sp_moe, 2, "ref", os.path.join(w, "moe_fp8_ep2"), a, ep=2
    )
    l0_moe_r2 = opentsp_models.make_moe_ffn_l0(rows=2, hidden=320, experts=4, moe_inter=320, topk=2, weight_dtype="fp8")
    sp_moe_r2, _, _ = staged._parse_func_specs(l0_moe_r2, "main")
    man_moe_r2, _, cyc_moe_r2, _ = _compile_and_run_layer_l0(
        l0_moe_r2, sp_moe_r2, 1, "test/fp8_rate2", os.path.join(w, "moe_fp8_rate2_r2"), a
    )
    smoe_r2 = _man_stats(man_moe_r2)
    assert smoe_r2["fp8_pair"] > 0, f"expected fp8_pair > 0 on MoE test/fp8_rate2 (rows=2), got {smoe_r2}"

    return {
        "edge_numerics": edge_res,
        "weight_words_f16": sf16["weight_words"],
        "weight_words_fp8": sfp8["weight_words"],
        "dense_fp8_tp1_cycles": cyc_fp8_1,
        "dense_fp8_tp2_cycles": cyc_fp8_2,
        "dense_fp8_rate2_cycles": cyc_r2,
        "dense_fp8_rate2_pairs": fp8_pairs_dense,
        "moe_fp8_ep2_cycles": cyc_moe_ref,
        "moe_fp8_rate2_cycles": cyc_moe_r2,
        "moe_fp8_rate2_pairs": smoe_r2["fp8_pair"],
        "passed": True,
    }


def _run_stitched_end_to_end(comp_res, ots_asm, seed=77):
    """Execute compiled stages end-to-end forwarding activations on both L1 interpreter and Rust ISS."""
    machine.use(comp_res["profile"])
    VL = machine.get().vlanes
    stages = comp_res["stages"]
    templates = comp_res["templates"]

    act_l1 = None
    act_iss = None
    total_cyc = 0
    for st in stages:
        tmpl = templates[st["tmpl_key"]]
        syn = staged._synthesize_stage_args(tmpl["arg_specs"], seed=seed + st["stage_id"])
        if act_l1 is not None:
            x_name = tmpl["arg_specs"][0][0]
            syn_l1 = dict(syn)
            syn_iss = dict(syn)
            syn_l1[x_name] = act_l1
            syn_iss[x_name] = act_iss
        else:
            syn_l1, syn_iss = syn, syn

        vis = staged._default_visible_fn(syn_l1)
        desc = step_args.arg_listing(tmpl["l1_text"])
        l1_res = step_args.residents(tmpl["arg_specs"], syn_l1, VL, l1_text=tmpl["l1_text"])
        iss_res = step_args.residents(tmpl["arg_specs"], syn_iss, VL, l1_text=tmpl["l1_text"])
        la_l1 = step_args.l1_args(desc, syn_l1, VL, vis)
        la_iss = step_args.l1_args(desc, syn_iss, VL, vis)

        l1_outs = tile_interp.run(tmpl["l1_text"], l1_res, la_l1)
        rt = runtime.Runtime(tmpl["manifest"], iss_res, ots_asm, link_latency=209)
        R_stage = tmpl["arg_specs"][0][1][0]
        slot = [int(x) for x in syn_iss["slots"]] if "slots" in syn_iss else [0] * R_stage
        iss_outs, cyc = rt.step(la_iss, slot)
        total_cyc += cyc

        out_shape, out_dt = tmpl["out_specs"][0]
        assert out_dt == "f32" and len(out_shape) == 2
        cols = out_shape[1]
        ch = (cols + VL - 1) // VL
        act_l1 = np.stack([np.concatenate(l1_outs[r * ch:(r + 1) * ch])[:cols] for r in range(R_stage)]).astype(np.float32)
        act_iss = np.stack([np.concatenate(iss_outs[r * ch:(r + 1) * ch])[:cols] for r in range(R_stage)]).astype(np.float32)
        _assert_bit_eq(act_iss, act_l1, label=f"stitched_stage_{st['stage_id']}")
    return act_iss, total_cyc


def check4_compositional(a, work, full=False, report=None, out_path=None, resume=False):
    w = os.path.join(work, "check4_compositional")
    os.makedirs(w, exist_ok=True)
    results = {}
    if resume and out_path and os.path.isfile(out_path):
        with open(out_path) as f:
            prev_c4 = json.load(f).get("check4_compositional", {}) or {}
        for k, v in prev_c4.items():
            if isinstance(v, dict) and v.get("passed") is True:
                results[k] = v

    def _checkpoint():
        if out_path is None:
            return
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        payload = report if report is not None else {}
        payload["check4_compositional"] = results
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)

    # 4a. 4L synthetic dense multi-stage (2L + 2L + head = 3 stages, 2 unique compiles) in f16 and fp8 + stitched run
    for wdt in ("f16", "fp8"):
        key4 = f"4L_{wdt}"
        if resume and results.get(key4, {}).get("passed") is True:
            if report is not None:
                report.setdefault("skipped_reused_evidence", []).append(f"check4_compositional/{key4}")
            print(f"[scaleout planning] {key4}: skipped (--resume, already passed)", flush=True)
            continue
        spec4 = _dense_spec(layers=4, hidden=320, ffn=640, heads=4, kv_heads=4, head_dim=80, vocab=320)
        ml4 = opentsp_models.ModelLayers.from_spec("dense", spec4, label=f"synth4L_{wdt}", weight_dtype=wdt)
        plan4 = {
            "version": 1,
            "profile": "ref",
            "objective": "latency",
            "rows": 1,
            "groups": 1,
            "budget": 1.0,
            "identity_order": False,
            "meshes": [
                {"name": "m0", "axes": [{"name": "tp", "size": 1}], "chips": [0]},
                {"name": "m1", "axes": [{"name": "tp", "size": 1}], "chips": [1]},
                {"name": "m_head", "axes": [{"name": "tp", "size": 1}], "chips": [2]},
            ],
            "stages": [
                {"id": 0, "mesh": "m0", "mode": "explicit", "first_layer": 0, "end_layer": 2},
                {"id": 1, "mesh": "m1", "mode": "explicit", "first_layer": 2, "end_layer": 4},
                {"id": 2, "mesh": "m_head", "mode": "explicit", "template": "head"},
            ],
        }
        comp4 = staged.compile_plan_compositional(
            ml4, plan4, a.tspc_opt, a.tspc_sched, a.asm,
            rows=1, slots=32, state_slots=4, work_dir=os.path.join(w, f"4L_{wdt}"),
        )
        assert comp4["total_stages"] == 3 and comp4["unique_compiles"] == 2, comp4
        rep4 = staged.verify_compositional(comp4, plan4, a.asm, run_iss=True)
        assert rep4["all_iss_checked"], rep4
        _, stitched_cyc = _run_stitched_end_to_end(comp4, a.asm)
        rep4["stitched_cycles"] = stitched_cyc
        rep4["evidence_level"] = "per_template_and_stitched_stage_execution"
        rep4["relocated_deployment_execution"] = False
        results[f"4L_{wdt}"] = rep4

    # 4b. Multi-rack >264-chip synthetic compositional check (36L dense * 8 chips = 288 chips + head, solve_dp + verify_compositional)
    if resume and results.get("multirack_289_fp8", {}).get("passed") is True:
        if report is not None:
            report.setdefault("skipped_reused_evidence", []).append("check4_compositional/multirack_289_fp8")
        print("[scaleout planning] multirack_289_fp8: skipped (--resume, already passed)", flush=True)
    else:
        spec36 = _dense_spec(layers=36, hidden=640, ffn=1280, heads=16, kv_heads=16, head_dim=40, vocab=640)
        ml36 = opentsp_models.ModelLayers.from_spec("dense", spec36, label="synth36L_fp8", weight_dtype="fp8")
        # Build multi-rack explicit 36-stage x 8-chip + head = 289 chips plan across Rack 0 (chips 0..255) & Rack 1 (256..288)
        topo_296 = search.dragonfly_topology(296, links=16)
        topo_296_path = os.path.join(w, "topo_296.json")
        json.dump(topo_296, open(topo_296_path, "w"))
        plan_289 = {
            "version": 1,
            "profile": "ref",
            "objective": "latency",
            "rows": 1,
            "groups": 1,
            "budget": 1.0,
            "identity_order": False,
            "meshes": [
                {"name": f"m{i}", "axes": [{"name": "tp", "size": 8}], "chips": list(range(8 * i, 8 * (i + 1)))}
                for i in range(36)
            ] + [{"name": "m_head", "axes": [{"name": "tp", "size": 1}], "chips": [288]}],
            "stages": [
                {"id": i, "mesh": f"m{i}", "mode": "explicit", "first_layer": i, "end_layer": i + 1}
                for i in range(36)
            ] + [{"id": 36, "mesh": "m_head", "mode": "explicit", "template": "head"}],
        }
        comp289 = staged.compile_plan_compositional(
            ml36, plan_289, a.tspc_opt, a.tspc_sched, a.asm,
            rows=1, slots=32, state_slots=4, work_dir=os.path.join(w, "multirack_289"),
        )
        assert comp289["total_stages"] == 37 and comp289["unique_compiles"] == 2
        rep289 = staged.verify_compositional(comp289, plan_289, a.asm, topology=topo_296, run_iss=True)
        assert rep289["all_iss_checked"], rep289
        assert len(rep289["racks_used"]) == 2 and rep289["rack_crossings"] >= 1, rep289
        results["multirack_289_fp8"] = rep289
        rep289["evidence_level"] = "per_template_execution"
        rep289["relocated_deployment_execution"] = False
        _checkpoint()

    if full:
        cc = search.CostCache(a.tspc_opt, a.tspc_sched, cache_dir=a.cache_dir)
        for label, mdir, dtypes, max_c, ep_cap, tp_cap, wb_arg in FRONTIER_MODELS:
            for wdt, smax in dtypes:
                key = f"{label}_{wdt}"
                if resume and results.get(key, {}).get("passed") is True:
                    if report is not None:
                        report.setdefault("skipped_reused_evidence", []).append(f"check4_compositional/{key}")
                    print(f"[scaleout planning] {key}: skipped (--resume, already passed)", flush=True)
                    continue
                model_wdir = os.path.join(w, key)
                print(
                    f"[scaleout planning] {key}: starting solve_dp (max_chips={max_c}, stage_max={smax}, ep_max={ep_cap}, tp_max={tp_cap}, wb={wb_arg})...",
                    flush=True,
                )
                ml = opentsp_models.ModelLayers(mdir, weight_dtype=wdt)
                plan_obj, analysis = search.solve_dp(
                    ml, cc, profile="ref", objective="latency", max_chips=max_c,
                    slots=256, state_slots=4, rows=1, groups=1, parallel="auto",
                    ep_max=ep_cap, tp_max=tp_cap, weight_banks=wb_arg, stage_max_chips=smax,
                )
                print(
                    f"[scaleout planning] {key}: solve_dp finished in {analysis['search_s']}s "
                    f"(chips={analysis['chips']}, pred_cycles={analysis['predicted_cycles']}, "
                    f"stages={len(analysis['stages'])}); compiling...",
                    flush=True,
                )
                comp = staged.compile_plan_compositional(
                    ml, plan_obj, a.tspc_opt, a.tspc_sched, a.asm,
                    rows=1, slots=256, state_slots=4,
                    work_dir=model_wdir,
                )
                compile_s_total = round(sum(float(t["compile_s"]) for t in comp["templates"].values()), 3)
                print(
                    f"[scaleout planning] {key}: compile_plan_compositional finished "
                    f"(total_stages={comp['total_stages']}, unique={comp['unique_compiles']}, "
                    f"compile_s_total={compile_s_total}s); verifying...",
                    flush=True,
                )
                rep = staged.verify_compositional(comp, plan_obj, a.asm, run_iss=False)
                rep["evidence_level"] = "compile_and_composition_only"
                rep["relocated_deployment_execution"] = False
                print(
                    f"[scaleout planning] {key}: verify_compositional finished "
                    f"(racks={rep['racks_used']}, all_iss={rep['all_iss_checked']})",
                    flush=True,
                )
                rep["dp_chips"] = analysis["chips"]
                rep["dp_predicted_cycles"] = analysis["predicted_cycles"]
                rep["dp_search_s"] = analysis["search_s"]
                rep["compile_s_total"] = compile_s_total
                results[key] = rep

                for l1_path in glob.glob(os.path.join(model_wdir, "**", "*.l1.mlir"), recursive=True):
                    os.remove(l1_path)
                for tmpl in comp.get("templates", {}).values():
                    for k_drop in ("l0_text", "l1_text", "manifest"):
                        tmpl.pop(k_drop, None)
                comp["templates"].clear()
                del comp, ml, plan_obj, analysis
                _checkpoint()

    return results


def main():
    ap = _argument_parser()
    a = ap.parse_args()
    prev_report = {}
    if a.resume and os.path.isfile(a.out):
        with open(a.out) as f:
            prev_report = json.load(f) or {}

    from qualification_report import begin
    begin(a.out, "scaleout")
    if not __debug__:
        ap.error("scaleout_check requires Python assertions to be enabled")
    for executable in (a.tspc_opt, a.tspc_sched, a.asm, a.tsp_iss):
        if not executable or not shutil.which(executable):
            ap.error(f"all four native tools must name executables (missing: {executable})")

    t0 = time.time()
    os.makedirs(a.work, exist_ok=True)
    report = {"mode": "full" if a.full else "smoke", "passed": False, "skipped_reused_evidence": [],
              "model_quality": "not_measured", "full_multirack_deployment_execution": False}
    for cname, fn in (
        ("check1_multi_rack", check1_multi_rack),
        ("check2_tp_gt8", check2_tp_gt8),
        ("check3_fp8", check3_fp8),
    ):
        if a.resume and cname != "check1_multi_rack" and prev_report.get(cname, {}).get("passed") is True:
            report["skipped_reused_evidence"].append(cname)
            print(f"[scaleout] {cname}: skipped (--resume, already passed)", flush=True)
            report[cname] = prev_report[cname]
        else:
            report[cname] = fn(a, a.work)
    report["check4_compositional"] = check4_compositional(
        a, a.work, full=a.full, report=report, out_path=a.out, resume=a.resume
    )
    report["elapsed_s"] = round(time.time() - t0, 2)
    report["passed"] = True

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=2)
    print(f"scaleout {report['mode']} ALL 4 CHECKS PASSED in {report['elapsed_s']}s -> {a.out}")


if __name__ == "__main__":
    main()
