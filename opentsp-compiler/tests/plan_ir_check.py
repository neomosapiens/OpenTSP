"""Plan IR verification suite (tsp_part): identity-plan regression, explicit/stage placement,
--cost-only exactness, profile floor, and ISS bit-exactness across families and supported profiles.

Usage:
  python3 tests/plan_ir_check.py \
    --tspc-opt ... --tspc-sched ... --asm ... --baseline-sched $TSPC_BASELINE_SCHED \
    --gpt2 $OPENTSP_MODELS_DIR/gpt2 --work $TSPC_TEST_WORK_ROOT/plan_ir --out ...
"""
import tempfile
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from tspc import fx, machine, runtime, tile_interp, timing  # noqa: E402
from opentsp_models import qwen3_5 as Q, transformer  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402
from qwen35_check import TINY  # noqa: E402
from general_l1_check import chunked, core  # noqa: E402

NP = {"f32": np.float32, "f16": np.float16, "i32": np.int32}


def _export_dense(s, rows, pages, slots, name="porbeagle_step"):
    specs = transformer.arg_specs(s, rows, pages, slots)
    return fx.module(transformer.Step(s, rows, pages, slots), specs, fx.dummy_args(specs), name=name)


def run_cmd(cmd, stdin_text=None, expect_ok=True):
    p = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True)
    if expect_ok and p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout[-1200:]}\nSTDERR:\n{p.stderr[-1200:]}"
        )
    if not expect_ok and p.returncode == 0:
        raise RuntimeError(f"Command unexpectedly succeeded: {' '.join(cmd)}")
    return p


def make_identity_plan(profile="ref", rows=1, groups=1, budget=1.0):
    return {
        "version": 1,
        "profile": profile,
        "objective": "latency",
        "rows": rows,
        "groups": groups,
        "budget": budget,
        "identity_order": False,
        "meshes": [
            {
                "name": "m0",
                "axes": [
                    {"name": "tp", "size": 1},
                    {"name": "ep", "size": 1},
                    {"name": "cp", "size": 1},
                    {"name": "dp", "size": 1},
                ],
            }
        ],
        "stages": [{"id": 0, "mesh": "m0", "mode": "cutter", "template": "identity"}],
    }


def export_tiny_q35(R=1, P=2, S=64, SS=4):
    import torch
    c = Q.Config(dict(TINY))
    specs = Q.arg_specs(c, R, P, S, SS)
    rng = np.random.default_rng(7)
    pages = rng.permutation(S // 16)[:P]
    lens = [P * 16 - 3 - r for r in range(R)]
    args = {}
    for name, shape, dt, role in specs:
        if name == "tables":
            x = np.tile(pages, (R, 1))
        elif name == "lens":
            x = np.array(lens)
        elif name == "slots":
            x = np.array([pages[(l - 1) // 16] * 16 + (l - 1) % 16 for l in lens])
        elif name == "pos":
            x = np.array([l - 1 for l in lens])
        elif name == "sslots":
            x = np.array([(3 * r + 1) % SS for r in range(R)])
        elif "A_log" in name:
            x = np.log(rng.uniform(1, 16, shape))
        elif role == "weight" and len(shape) == 2:
            x = rng.standard_normal(shape) * 0.08
        elif role == "weight":
            x = rng.standard_normal(shape) * 0.1
        else:
            x = rng.standard_normal(shape) * 0.5
        args[name] = np.ascontiguousarray(np.asarray(x).astype(NP[dt]))
    step = Q.Step(c, R, P, S, SS, f16=True)
    l0 = fx.module(step, specs, [torch.from_numpy(args[n]) for n, *_ in specs], name="step")
    return c, specs, args, pages, lens, l0


def check_verifier(tspc_opt, work):
    d = os.path.join(work, "check1_verifier")
    os.makedirs(d, exist_ok=True)
    _, _, _, _, _, l0 = export_tiny_q35(R=1)
    l0_path = os.path.join(d, "q35_l0.mlir")
    open(l0_path, "w").write(l0)

    emitted_plan = os.path.join(d, "emitted_plan.json")
    attached_path = os.path.join(d, "q35_l0_attached.mlir")
    p = run_cmd([
        tspc_opt, "--tspc-machine=ref",
        f"--tspc-attach-plan=machine=ref annotate-ops=true emit-plan={emitted_plan}",
        l0_path,
    ])
    open(attached_path, "w").write(p.stdout)
    assert "tsp_part.mesh @m0" in p.stdout
    assert "tsp_part.plan" in p.stdout
    assert "tsp_part.stages" in p.stdout
    assert "tsp_part.sharding" in p.stdout
    assert "tsp_part.stage = 0 : i64" in p.stdout

    plan_obj = json.load(open(emitted_plan))
    assert plan_obj["version"] == 1 and plan_obj["meshes"][0]["name"] == "m0"

    # Re-parse annotated module via tspc-opt.
    run_cmd([tspc_opt, "--tspc-machine=ref", attached_path])

    # Positive hand-written module with mesh, sharding, partial, stage, chip.
    pos_mlir = """
module attributes {tsp_part.plan = {version = 1 : i64, objective = "latency"}, tsp_part.stages = [{id = 0 : i64, mesh = @m0, mode = "explicit"}]} {
  tsp_part.mesh @m0 axes [{name = "tp", size = 2 : i64}, {name = "ep", size = 1 : i64}] chips [0, 1]
  func.func @f(%x: tensor<2x4xf32> {tsp_part.sharding = {mesh = @m0, dims = [{axes = [], open = false}, {axes = ["tp"], open = false}]}}) -> (tensor<2x4xf32> {tsp_part.sharding = {mesh = @m0, dims = [{axes = [], open = false}, {axes = []}], partial = [{axis = "tp", kind = "sum"}]}}) {
    %y = stablehlo.add %x, %x {tsp_part.stage = 0 : i64, tsp_part.chip = 0 : i64, tsp_part.sharding = {mesh = @m0, dims = [{axes = []}, {axes = ["tp"]}]}} : tensor<2x4xf32>
    return %y : tensor<2x4xf32>
  }
}
"""
    run_cmd([tspc_opt], stdin_text=pos_mlir)

    neg_cases = {
        "unknown_mesh": """
module {
  tsp_part.mesh @m0 axes [{name = "tp", size = 1 : i64}]
  func.func @f(%x: tensor<2x4xf32> {tsp_part.sharding = {mesh = @nope, dims = [{axes = []}, {axes = []}]}}) -> tensor<2x4xf32> {
    return %x : tensor<2x4xf32>
  }
}
""",
        "dup_axis": """
module {
  tsp_part.mesh @m0 axes [{name = "tp", size = 2 : i64}]
  func.func @f(%x: tensor<2x4xf32> {tsp_part.sharding = {mesh = @m0, dims = [{axes = ["tp"]}, {axes = ["tp"]}]}}) -> tensor<2x4xf32> {
    return %x : tensor<2x4xf32>
  }
}
""",
        "bad_partial": """
module {
  tsp_part.mesh @m0 axes [{name = "tp", size = 2 : i64}]
  func.func @f(%x: tensor<2x4xf32>) -> (tensor<2x4xf32> {tsp_part.sharding = {mesh = @m0, dims = [{axes = []}, {axes = []}], partial = [{axis = "tp", kind = "prod"}]}}) {
    return %x : tensor<2x4xf32>
  }
}
""",
        "neg_chip": """
module {
  func.func @f(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.add %x, %x {tsp_part.chip = -1 : i64} : tensor<2x4xf32>
    return %y : tensor<2x4xf32>
  }
}
""",
        "neg_stage": """
module {
  func.func @f(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.add %x, %x {tsp_part.stage = -1 : i64} : tensor<2x4xf32>
    return %y : tensor<2x4xf32>
  }
}
""",
        "unknown_attr": """
module {
  func.func @f(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.add %x, %x {tsp_part.bogus = 1 : i64} : tensor<2x4xf32>
    return %y : tensor<2x4xf32>
  }
}
""",
        "bad_mesh_chips": """
module {
  tsp_part.mesh @m0 axes [{name = "tp", size = 2 : i64}] chips [0, 0]
}
""",
    }
    for name, src in neg_cases.items():
        p = run_cmd([tspc_opt], stdin_text=src, expect_ok=False)
        assert p.returncode != 0, name

    return {"status": "ok", "neg_cases_rejected": sorted(neg_cases.keys())}


def run_l1_interp(l1_text, specs, args, pages, lens, R, VL):
    res0 = {}
    for name, shape, dt, role in specs:
        if role == "weight":
            res0[name] = args[name].copy()
        elif role == "state":
            if "pool" in name and dt == "f16":
                res0[name] = args[name].reshape(shape[0], -1).copy()
            else:
                res0[name] = chunked(args[name], VL).copy()

    from mlir import ir
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        mod = ir.Module.parse(l1_text)
        desc = None
        for op in mod.body.operations:
            if op.operation.name == "func.func" and "tsp_tile.args" in op.attributes:
                desc = [[str(s).strip('"') for s in d] for d in op.attributes["tsp_tile.args"]]
        assert desc is not None

    l1args = []
    for d in desc:
        kind, r_ = d[0], int(d[1])
        if kind == "mask":
            mask = np.full(VL, -np.inf, np.float32)
            idx = [pages[cc // 16] * 16 + cc % 16 for cc in range(lens[r_])]
            mask[[i for i in idx if i < VL]] = 0
            l1args.append(mask)
        elif len(d) == 2:
            l1args.append(int(args[kind][r_]))
        else:
            i, j = int(d[2]), int(d[3])
            x = args[kind][r_]
            s = core(x.shape) if x.ndim else [1]
            x = x.reshape(-1, s[-1])[i]
            v = np.zeros(VL, np.float32)
            w = min(VL, x.shape[0] - VL * j)
            v[:w] = x[VL * j:VL * j + w]
            l1args.append(v)

    res_post = {k: v.copy() for k, v in res0.items()}
    l1_out = tile_interp.run(l1_text, res_post, l1args)
    return res0, res_post, l1args, l1_out


def check_tile_interp_transparency(tspc_opt, work):
    d = os.path.join(work, "check2_interp")
    os.makedirs(d, exist_ok=True)
    _, specs, args, pages, lens, l0 = export_tiny_q35(R=2)
    m = machine.use("ref")
    plain_l1 = run_cmd([tspc_opt, "--tspc-machine=ref", "--tspc-lower-general=machine=ref", "--mlir-print-op-generic"], stdin_text=l0).stdout
    annot_l1 = run_cmd([
        tspc_opt, "--tspc-machine=ref",
        "--tspc-attach-plan=machine=ref annotate-ops=true",
        "--tspc-lower-general=machine=ref", "--mlir-print-op-generic",
    ], stdin_text=l0).stdout
    assert "tsp_part.mesh" in annot_l1
    assert "tsp_part.stage = 0 : i64" in annot_l1
    assert "tsp_part.sharding" in annot_l1

    _, post_p, _, out_p = run_l1_interp(plain_l1, specs, args, pages, lens, 2, m.vlanes)
    _, post_a, _, out_a = run_l1_interp(annot_l1, specs, args, pages, lens, 2, m.vlanes)
    assert len(out_p) == len(out_a)
    for a, b in zip(out_p, out_a):
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), "annotated L1 logits differ from plain L1"
    for sym in post_p:
        assert np.array_equal(post_p[sym].view(np.uint8), post_a[sym].view(np.uint8)), f"state pool {sym} differs"
    return {"status": "ok", "vectors_compared": len(out_p), "pools_compared": len(post_p)}


def _norm_manifest(m):
    m = json.loads(json.dumps(m))
    for k in ("timing", "timing_table", "machine", "state_layout"):
        m.pop(k, None)
    for c in m["chip"]:
        c.pop("ots", None)
        c.pop("end", None)
    return m


def _compare_sched_dirs(dir_a, dir_b, label):
    ma = _norm_manifest(json.load(open(os.path.join(dir_a, "d.json"))))
    mb = _norm_manifest(json.load(open(os.path.join(dir_b, "d.json"))))
    if ("arg_listing" in ma) != ("arg_listing" in mb):
        ma.pop("arg_listing", None)
        mb.pop("arg_listing", None)
    scatter_maps = [
        [entry for chip in m["chip"] for entry in chip["runtime"] if entry["kind"] in ("vmap", "kmap")]
        for m in (ma, mb)
    ]
    if any("arg" in entry for entry in scatter_maps[0]) != any("arg" in entry for entry in scatter_maps[1]):
        # The legacy baseline had only the wave row. Compare bindings when both schedulers emit them.
        for entries in scatter_maps:
            for entry in entries:
                entry.pop("arg", None)
    assert ma == mb, f"{label}: manifest differs"
    ots_a = sorted(glob.glob(os.path.join(dir_a, "d.chip*.ots")))
    ots_b = sorted(glob.glob(os.path.join(dir_b, "d.chip*.ots")))
    assert len(ots_a) == len(ots_b) and len(ots_a) > 0
    for fa, fb in zip(ots_a, ots_b):
        assert open(fa).read() == open(fb).read(), f"{label}: OTS differs for {os.path.basename(fa)}"
    return ma["chips"]


def check_identity_regression(tspc_opt, tspc_sched, baseline_sched, ots_asm, gpt2_dir, work):
    d = os.path.join(work, "check3_regress")
    os.makedirs(d, exist_ok=True)
    configs = [
        ("gpt2_r1_w4", gpt2_dir, 1, 4, 1),
        ("gpt2_r8_w4_g2", gpt2_dir, 8, 4, 2),
    ]
    for name, path in [
        ("gpt2_medium_r1_w4", os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "gpt2-medium")),
        ("qwen3_06b_r1_w4", os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3-0.6B")),
    ]:
        if os.path.isdir(path):
            configs.append((name, path, 1, 4, 1))

    cached_l1 = {}
    for cand in [p for p in os.environ.get("TSPC_BASELINE_CANDIDATES", "").split(os.pathsep) if p]:
        if os.path.isdir(cand):
            for f in glob.glob(os.path.join(cand, "**", "*.mlir"), recursive=True):
                cached_l1[os.path.basename(f)] = f

    results = {}
    for name, mpath, rows, window, groups in configs:
        s = from_hf(mpath)
        l0 = _export_dense(s, rows, 4, 256)
        l1 = run_cmd([tspc_opt, f"--tspc-lower-general=machine=ref window={window}", "--mlir-print-op-generic"], stdin_text=l0).stdout
        l1_file = os.path.join(d, f"{name}.l1.mlir")
        open(l1_file, "w").write(l1)

        da, db, dc, dd = [os.path.join(d, name, tag) for tag in ("base", "new_plain", "new_id_plan", "new_rt_plan")]
        for x in (da, db, dc, dd):
            os.makedirs(x, exist_ok=True)
        id_plan = os.path.join(d, f"{name}_id.json")
        rt_plan = os.path.join(d, f"{name}_rt.json")
        json.dump(make_identity_plan("ref", rows=rows, groups=groups), open(id_plan, "w"))

        run_cmd([baseline_sched, "--system", l1_file, "-o", os.path.join(da, "d"), "--manifest", os.path.join(da, "d.json"), "--ots-asm", ots_asm, f"--groups={groups}"])
        run_cmd([tspc_sched, "--system", l1_file, "-o", os.path.join(db, "d"), "--manifest", os.path.join(db, "d.json"), "--ots-asm", ots_asm, f"--groups={groups}"])
        run_cmd([tspc_sched, "--system", l1_file, "-o", os.path.join(dc, "d"), "--manifest", os.path.join(dc, "d.json"), "--ots-asm", ots_asm, f"--plan={id_plan}", f"--emit-plan={rt_plan}"])
        run_cmd([tspc_sched, "--system", l1_file, "-o", os.path.join(dd, "d"), "--manifest", os.path.join(dd, "d.json"), "--ots-asm", ots_asm, f"--plan={rt_plan}"])

        # Multi-row cache writes can alias at runtime. The ordered scatter schedule may differ from the legacy one.
        compare_legacy = rows == 1
        if compare_legacy:
            _compare_sched_dirs(da, db, f"{name} legacy baseline")
        chips = _compare_sched_dirs(db, dc, f"{name} identity-plan")
        _compare_sched_dirs(db, dd, f"{name} roundtrip-plan")
        man_a = json.load(open(os.path.join(da, "d.json")))
        man_c = json.load(open(os.path.join(dc, "d.json")))
        assert (man_a["chips"], man_a["cuts"], man_a["transferred_planes"]) == (
            man_c["chips"], man_c["cuts"], man_c["transferred_planes"]
        )
        if compare_legacy:
            assert man_a["timing_table"]["schedule_end"] == man_c["timing_table"]["schedule_end"]

        l0_att = run_cmd([tspc_opt, "--tspc-attach-plan=machine=ref annotate-ops=true"], stdin_text=l0).stdout
        l1_att = run_cmd([tspc_opt, f"--tspc-lower-general=machine=ref window={window}", "--mlir-print-op-generic"], stdin_text=l0_att).stdout
        l1_att_file = os.path.join(d, f"{name}.att.l1.mlir")
        open(l1_att_file, "w").write(l1_att)
        de = os.path.join(d, name, "new_l0_att")
        os.makedirs(de, exist_ok=True)
        run_cmd([tspc_sched, "--system", l1_att_file, "-o", os.path.join(de, "d"), "--manifest", os.path.join(de, "d.json"), "--ots-asm", ots_asm, f"--groups={groups}"])
        _compare_sched_dirs(db, de, f"{name} l0-attached")

        results[name] = {
            "chips": chips,
            "schedule_end": man_c["timing_table"]["schedule_end"],
            "baseline_identical": True if compare_legacy else None,
            "baseline_schedule_end": man_a["timing_table"]["schedule_end"],
        }

    for tag, pattern in [("gpt2_medium_cached", "med.*\\.l1\\.mlir"), ("qwen3_06b_cached", "qwen.*\\.l1\\.mlir")]:
        matches = [v for k, v in sorted(cached_l1.items()) if re.search(pattern, k)]
        if matches:
            l1_file = matches[0]
            da, db, dc = [os.path.join(d, tag, x) for x in ("base", "new_plain", "new_id")]
            for x in (da, db, dc):
                os.makedirs(x, exist_ok=True)
            id_plan = os.path.join(d, f"{tag}_id.json")
            json.dump(make_identity_plan("ref", rows=1, groups=1), open(id_plan, "w"))
            run_cmd([baseline_sched, "--system", l1_file, "-o", os.path.join(da, "d"), "--manifest", os.path.join(da, "d.json"), "--ots-asm", ots_asm])
            run_cmd([tspc_sched, "--system", l1_file, "-o", os.path.join(db, "d"), "--manifest", os.path.join(db, "d.json"), "--ots-asm", ots_asm])
            run_cmd([tspc_sched, "--system", l1_file, "-o", os.path.join(dc, "d"), "--manifest", os.path.join(dc, "d.json"), "--ots-asm", ots_asm, f"--plan={id_plan}"])
            chips = _compare_sched_dirs(da, db, f"{tag} plain")
            _compare_sched_dirs(da, dc, f"{tag} identity-plan")
            man_c = json.load(open(os.path.join(dc, "d.json")))
            results[tag] = {"chips": chips, "schedule_end": man_c["timing_table"]["schedule_end"], "baseline_identical": True}

    return results


def _iss_vs_l1_check(l1_text, specs, args, pages, lens, R, profile, tspc_sched, ots_asm, work_dir, plan_file=None):
    m = machine.use(profile)
    VL = m.vlanes
    l1_file = os.path.join(work_dir, "prog.l1.mlir")
    man_file = os.path.join(work_dir, "prog.json")
    open(l1_file, "w").write(l1_text)
    cmd = [tspc_sched, "--system", l1_file, "-o", os.path.join(work_dir, "prog"), "--manifest", man_file,
           "--ots-asm", ots_asm, f"--machine={profile}"]
    if plan_file:
        cmd.append(f"--plan={plan_file}")
    run_cmd(cmd)
    man = json.load(open(man_file))
    res0, res_post, l1args, l1_out = run_l1_interp(l1_text, specs, args, pages, lens, R, VL)

    slots_arg = [int(args["slots"][r_]) for r_ in range(R)] if "slots" in args else [0] * R
    for lat in (209, 228):
        rt = runtime.Runtime(man, {k: v.copy() for k, v in res0.items()}, ots_asm, link_latency=lat)
        cal = timing.calibrate(rt)
        rt = runtime.Runtime(man, {k: v.copy() for k, v in res0.items()}, ots_asm, link_latency=lat)
        iss_out, cyc = rt.step(l1args, slots_arg)
        assert cyc == cal, (cyc, cal)
        assert len(iss_out) == len(l1_out)
        for a, b in zip(iss_out, l1_out):
            assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), f"ISS != L1 logit vector ({profile}, lat={lat})"
        pools = rt.pools()
        for sym, arr in pools.items():
            assert np.array_equal(arr.view(np.uint8), res_post[sym].view(np.uint8)), f"ISS != L1 pool {sym} ({profile}, lat={lat})"
    return {"chips": man["chips"], "schedule_end": man["timing_table"]["schedule_end"], "iss_cycles": cal}


def check_families_and_profiles(tspc_opt, tspc_sched, ots_asm, work):
    d = os.path.join(work, "check4_matrix")
    os.makedirs(d, exist_ok=True)
    out = {"families": {}, "profiles": {}}

    # Generate tiny-gpt2 and tiny-qwen3 via tiny_model.py into work/tiny_models.
    tiny_dir = os.path.join(d, "tiny_models")
    if not os.path.isdir(os.path.join(tiny_dir, "tiny-qwen3")):
        run_cmd([sys.executable, os.path.join(HERE, "tiny_model.py"), tiny_dir])

    fam_cmds = {
        "tiny_gpt2": [sys.executable, os.path.join(HERE, "general_l1_check.py"), "--hf", os.path.join(tiny_dir, "tiny-gpt2"), "--rows=1"],
        "tiny_qwen3": [sys.executable, os.path.join(HERE, "general_l1_check.py"), "--hf", os.path.join(tiny_dir, "tiny-qwen3"), "--rows=1"],
        "tiny_qwen35": [sys.executable, os.path.join(HERE, "general_l1_check.py"), "--rows=1"],
        "tiny_qwen4": [sys.executable, os.path.join(HERE, "general_l1_check.py"), "--qwen4", "--rows=1"],
    }
    kimi_dir = os.environ.get("KIMI_MODEL_DIR") or os.path.join(os.environ.get("OPENTSP_MODELS_DIR", ""), "Kimi-K3")
    if kimi_dir and os.path.isdir(kimi_dir):
        fam_cmds["tiny_kimi"] = [sys.executable, os.path.join(HERE, "general_l1_check.py"), "--kimi", kimi_dir, "--rows=1"]

    for fam, cmd in fam_cmds.items():
        wd = os.path.join(d, fam)
        os.makedirs(wd, exist_ok=True)
        out_j = os.path.join(wd, "res.json")
        run_cmd(cmd + ["--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", ots_asm, "--work", wd, "--out", out_j])
        res = json.load(open(out_j))
        assert res["iss_bit_identical"] is True
        l1_file = os.path.join(wd, "l1.mlir")
        id_plan = os.path.join(wd, "id.json")
        json.dump(make_identity_plan("ref", rows=1, groups=1), open(id_plan, "w"))
        da, db = os.path.join(wd, "plain"), os.path.join(wd, "idplan")
        os.makedirs(da, exist_ok=True)
        os.makedirs(db, exist_ok=True)
        run_cmd([tspc_sched, "--system", l1_file, "-o", os.path.join(da, "d"), "--manifest", os.path.join(da, "d.json"), "--ots-asm", ots_asm])
        run_cmd([tspc_sched, "--system", l1_file, "-o", os.path.join(db, "d"), "--manifest", os.path.join(db, "d.json"), "--ots-asm", ots_asm, f"--plan={id_plan}"])
        _compare_sched_dirs(da, db, f"{fam} identity")
        l0_file = os.path.join(wd, "l0.mlir")
        l0_att = run_cmd([tspc_opt, "--tspc-machine=ref", f"--tspc-attach-plan=machine=ref plan={id_plan} annotate-ops=true"], stdin_text=open(l0_file).read()).stdout
        l1_att = run_cmd([tspc_opt, "--tspc-machine=ref", "--tspc-lower-general=machine=ref", "--mlir-print-op-generic"], stdin_text=l0_att).stdout
        l1_att_f = os.path.join(wd, "l1_att.mlir")
        open(l1_att_f, "w").write(l1_att)
        dc = os.path.join(wd, "l0att")
        os.makedirs(dc, exist_ok=True)
        run_cmd([tspc_sched, "--system", l1_att_f, "-o", os.path.join(dc, "d"), "--manifest", os.path.join(dc, "d.json"), "--ots-asm", ots_asm, f"--plan={id_plan}"])
        _compare_sched_dirs(da, dc, f"{fam} l0-attached identity")
        out["families"][fam] = res["iss"]

    _, specs, args, pages, lens, l0 = export_tiny_q35(R=2)
    for prof in ["ref", "test/sl8", "test/sl32", "test/w16", "test/ref_slow", "test/ref_hw", "test/f16_tandem"]:
        tag = prof.replace("/", "_")
        wd = os.path.join(d, f"prof_{tag}")
        os.makedirs(wd, exist_ok=True)
        id_plan = os.path.join(wd, "id.json")
        json.dump(make_identity_plan(prof, rows=2, groups=1), open(id_plan, "w"))
        l0_att = run_cmd([tspc_opt, f"--tspc-machine={prof}", f"--tspc-attach-plan=machine={prof} plan={id_plan} annotate-ops=true"], stdin_text=l0).stdout
        l1_att = run_cmd([tspc_opt, f"--tspc-machine={prof}", f"--tspc-lower-general=machine={prof}", "--mlir-print-op-generic"], stdin_text=l0_att).stdout
        l1_plain = run_cmd([tspc_opt, f"--tspc-machine={prof}", f"--tspc-lower-general=machine={prof}", "--mlir-print-op-generic"], stdin_text=l0).stdout
        os.makedirs(os.path.join(wd, "att"), exist_ok=True)
        r_att = _iss_vs_l1_check(l1_att, specs, args, pages, lens, 2, prof, tspc_sched, ots_asm, os.path.join(wd, "att"), plan_file=id_plan)
        os.makedirs(os.path.join(wd, "plain"), exist_ok=True)
        plain_l1f = os.path.join(wd, "plain", "prog.l1.mlir")
        open(plain_l1f, "w").write(l1_plain)
        run_cmd([tspc_sched, "--system", plain_l1f, "-o", os.path.join(wd, "plain", "prog"),
                 "--manifest", os.path.join(wd, "plain", "prog.json"), "--ots-asm", ots_asm, f"--machine={prof}"])
        pman = json.load(open(os.path.join(wd, "plain", "prog.json")))
        assert pman["chips"] == r_att["chips"]
        assert pman["timing_table"]["schedule_end"] == r_att["schedule_end"]
        out["profiles"][prof] = r_att

    wd_mini = os.path.join(d, "prof_mini")
    os.makedirs(wd_mini, exist_ok=True)
    run_cmd([sys.executable, os.path.join(HERE, "micro_check.py"), "--tspc-opt", tspc_opt,
             "--tspc-sched", tspc_sched, "--asm", ots_asm, "--profile", "mini", "--work", wd_mini])
    out["profiles"]["mini"] = {"micro_check": "ok"}
    return out


def check_explicit_and_multistage(tspc_opt, tspc_sched, ots_asm, work):
    d = os.path.join(work, "check5_explicit_stage")
    os.makedirs(d, exist_ok=True)
    _, specs, args, pages, lens, l0 = export_tiny_q35(R=1)
    l1_text = run_cmd([tspc_opt, "--tspc-machine=ref", "--tspc-lower-general=machine=ref", "--mlir-print-op-generic"], stdin_text=l0).stdout

    l1_file = os.path.join(d, "q35.l1.mlir")
    open(l1_file, "w").write(l1_text)
    cut_plan_path = os.path.join(d, "budget_cut.json")
    os.makedirs(os.path.join(d, "bcut"), exist_ok=True)
    run_cmd([
        tspc_sched, "--system", l1_file, "-o", os.path.join(d, "bcut", "p"),
        "--manifest", os.path.join(d, "bcut", "p.json"), "--ots-asm", ots_asm,
        "--budget=0.05", f"--emit-plan={cut_plan_path}",
    ])
    bman = json.load(open(os.path.join(d, "bcut", "p.json")))
    cuts = bman["cuts"]
    assert len(cuts) >= 2, f"expected >=2 chips at budget=0.05, got {len(cuts)}"
    cut0 = cuts[0][0]

    from mlir import ir

    def annotate_l1(mode_attr_fn):
        with ir.Context() as ctx:
            ctx.allow_unregistered_dialects = True
            mod = ir.Module.parse(l1_text)
            fn = next(op for op in mod.body.operations if op.operation.name == "func.func" and str(op.attributes["sym_name"]).strip('"') == "tile")
            blk = fn.regions[0].blocks[0]
            for idx, op in enumerate(blk.operations):
                if op.operation.name == "func.return":
                    continue
                val = mode_attr_fn(idx, op)
                if val is not None:
                    k, v = val
                    op.attributes[k] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), v)
            return mod.operation.get_asm(print_generic_op_form=True)

    # 5a: Explicit tsp_part.chip assignment with physical chip order [1, 0].
    l1_exp = annotate_l1(lambda idx, op: ("tsp_part.chip", 0 if idx < cut0 else 1))
    exp_plan = {
        "version": 1, "profile": "ref", "objective": "latency", "rows": 1, "groups": 1, "budget": 1.0,
        "identity_order": False,
        "meshes": [{"name": "m0", "axes": [{"name": "tp", "size": 1}, {"name": "ep", "size": 1}, {"name": "cp", "size": 1}, {"name": "dp", "size": 1}]}],
        "stages": [{"id": 0, "mesh": "m0", "mode": "explicit", "chips": [1, 0]}],
    }
    exp_plan_file = os.path.join(d, "exp_plan.json")
    json.dump(exp_plan, open(exp_plan_file, "w"))
    l1_exp_v = run_cmd([tspc_opt, "--tspc-machine=ref", "--mlir-print-op-generic"], stdin_text=l1_exp).stdout
    os.makedirs(os.path.join(d, "exp_iss"), exist_ok=True)
    r_exp = _iss_vs_l1_check(l1_exp_v, specs, args, pages, lens, 1, "ref", tspc_sched, ots_asm, os.path.join(d, "exp_iss"), plan_file=exp_plan_file)
    exp_man = json.load(open(os.path.join(d, "exp_iss", "prog.json")))
    assert exp_man["stage_chips"] == [1, 0]

    # Negative: incomplete tsp_part.chip
    first_non_remat = None
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        mod = ir.Module.parse(l1_text)
        fn = next(op for op in mod.body.operations if op.operation.name == "func.func")
        for idx, op in enumerate(fn.regions[0].blocks[0].operations):
            if op.operation.name not in ("arith.constant", "func.return"):
                first_non_remat = idx
                break
    l1_inc = annotate_l1(lambda idx, op: None if idx == first_non_remat else ("tsp_part.chip", 0))
    l1_inc_f = os.path.join(d, "inc.l1.mlir")
    open(l1_inc_f, "w").write(l1_inc)
    p_inc = run_cmd([tspc_sched, "--system", "--cost-only", l1_inc_f], expect_ok=False)
    assert "incomplete tsp_part.chip" in p_inc.stderr

    # Negative: state pool spanning multiple explicit chips
    pool_ops = []
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        mod = ir.Module.parse(l1_text)
        fn = next(op for op in mod.body.operations if op.operation.name == "func.func")
        for idx, op in enumerate(fn.regions[0].blocks[0].operations):
            if op.operation.name in ("tsp_tile.state_load", "tsp_tile.state_store"):
                pool_ops.append((idx, str(op.attributes["table"])))
    assert len(pool_ops) >= 2
    target_sym = pool_ops[0][1]
    same_sym = [idx for idx, s in pool_ops if s == target_sym]
    assert len(same_sym) >= 2
    l1_split_pool = annotate_l1(lambda idx, op: ("tsp_part.chip", 1 if idx == same_sym[-1] else 0))
    l1_sp_f = os.path.join(d, "sp.l1.mlir")
    open(l1_sp_f, "w").write(l1_split_pool)
    p_sp = run_cmd([tspc_sched, "--system", "--cost-only", l1_sp_f], expect_ok=False)
    assert "cannot span chips" in p_sp.stderr

    # 5b: Multi-stage tsp_part.stage cutter
    l1_st = annotate_l1(lambda idx, op: ("tsp_part.stage", 0 if idx < cut0 else 1))
    st_plan = {
        "version": 1, "profile": "ref", "objective": "latency", "rows": 1, "groups": 1, "budget": 1.0,
        "identity_order": False,
        "meshes": [{"name": "m0", "axes": [{"name": "tp", "size": 1}, {"name": "ep", "size": 1}, {"name": "cp", "size": 1}, {"name": "dp", "size": 1}]}],
        "stages": [
            {"id": 0, "mesh": "m0", "mode": "cutter"},
            {"id": 1, "mesh": "m0", "mode": "cutter"},
        ],
    }
    st_plan_file = os.path.join(d, "st_plan.json")
    json.dump(st_plan, open(st_plan_file, "w"))
    l1_st_v = run_cmd([tspc_opt, "--tspc-machine=ref", "--mlir-print-op-generic"], stdin_text=l1_st).stdout
    os.makedirs(os.path.join(d, "st_iss"), exist_ok=True)
    r_st = _iss_vs_l1_check(l1_st_v, specs, args, pages, lens, 1, "ref", tspc_sched, ots_asm, os.path.join(d, "st_iss"), plan_file=st_plan_file)
    assert r_st["chips"] >= 2

    # Negative: stage boundary strictly inside a state pool's uses
    bad_cut = same_sym[0] + 1
    assert bad_cut <= same_sym[-1]
    l1_st_bad = annotate_l1(lambda idx, op: ("tsp_part.stage", 0 if idx < bad_cut else 1))
    l1_stb_f = os.path.join(d, "st_bad.l1.mlir")
    open(l1_stb_f, "w").write(l1_st_bad)
    p_stb = run_cmd([tspc_sched, "--system", "--cost-only", l1_stb_f, f"--plan={st_plan_file}"], expect_ok=False)
    assert "crosses stage boundary" in p_stb.stderr

    return {"explicit_2chip": r_exp, "multistage_2chip": r_st, "negatives_ok": True}


def check_cost_only(tspc_opt, tspc_sched, ots_asm, gpt2_dir, work):
    d = os.path.join(work, "check6_cost_only")
    os.makedirs(d, exist_ok=True)
    cases = []

    _, _, _, _, _, l0_q35 = export_tiny_q35(R=2)
    l1_q35 = run_cmd([tspc_opt, "--tspc-machine=ref", "--tspc-lower-general=machine=ref", "--mlir-print-op-generic"], stdin_text=l0_q35).stdout
    p_q35 = os.path.join(d, "tiny_q35.l1.mlir")
    open(p_q35, "w").write(l1_q35)
    cases.append(("tiny_q35_r2", p_q35, 1))

    s_g2 = from_hf(gpt2_dir)
    for rows, groups in [(1, 1), (8, 2)]:
        l0 = _export_dense(s_g2, rows, 4, 256)
        l1 = run_cmd([tspc_opt, "--tspc-lower-general=machine=ref window=4", "--mlir-print-op-generic"], stdin_text=l0).stdout
        p_g2 = os.path.join(d, f"gpt2_r{rows}_g{groups}.l1.mlir")
        open(p_g2, "w").write(l1)
        cases.append((f"gpt2_r{rows}_g{groups}", p_g2, groups))

    for tag, mpath in [
        ("qwen3_06b", os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3-0.6B")),
        ("qwen3_8b_l2", os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3-8B")),
    ]:
        if os.path.isdir(mpath):
            s = from_hf(mpath)
            if "8b" in tag:
                import dataclasses
                s = dataclasses.replace(s, layers=2)
            l0 = _export_dense(s, 1, 4, 256)
            l1 = run_cmd([tspc_opt, "--tspc-lower-general=machine=ref window=4", "--mlir-print-op-generic"], stdin_text=l0).stdout
            lp = os.path.join(d, f"{tag}.l1.mlir")
            open(lp, "w").write(l1)
            cases.append((tag, lp, 1))
            break

    out = {}
    for name, l1_file, groups in cases:
        wd = os.path.join(d, name)
        os.makedirs(wd, exist_ok=True)
        full_man = os.path.join(wd, "full.json")
        cost_man = os.path.join(wd, "cost.json")
        run_cmd([tspc_sched, "--system", l1_file, "-o", os.path.join(wd, "full"), "--manifest", full_man, "--ots-asm", ots_asm, f"--groups={groups}"])
        run_cmd([tspc_sched, "--system", "--cost-only", l1_file, "--manifest", cost_man, f"--groups={groups}"])
        fm = json.load(open(full_man))
        cm = json.load(open(cost_man))
        assert cm["cost_only"] is True
        assert cm["chips"] == fm["chips"], (name, cm["chips"], fm["chips"])
        assert cm["schedule_end"] == fm["timing_table"]["schedule_end"], (name, cm["schedule_end"], fm["timing_table"]["schedule_end"])
        assert cm["chip_end"] == fm["timing_table"]["chip_end"]
        assert cm["cuts"] == fm["cuts"]
        assert cm["transfers"] == fm["transfers"]
        assert cm["transferred_planes"] == fm["transferred_planes"]
        assert cm["plane_hops"] == fm["plane_hops"]
        assert [c["text_blocks"] for c in cm["per_chip"]] == [c["text_blocks"] for c in fm["chip"]]
        for pc in cm["per_chip"]:
            assert 0 <= pc["bank0_max_words"] <= pc["bank0_cap_words"]
            assert 0 <= pc["bank1_max_words"] <= pc["bank1_cap_words"]
        out[name] = {
            "chips": cm["chips"],
            "schedule_end": cm["schedule_end"],
            "full_s": round(fm["timing"]["total_s"], 3),
            "cost_only_s": round(cm["timing"]["total_s"], 3),
            "speedup": round(fm["timing"]["total_s"] / max(cm["timing"]["total_s"], 1e-6), 2),
        }
    return out


def check_profile_floor(tspc_sched, work):
    d = os.path.join(work, "check7_floor")
    os.makedirs(d, exist_ok=True)
    dummy_l1 = os.path.join(d, "empty.mlir")
    open(dummy_l1, "w").write("module {}\n")
    out = {}
    for prof in ["test/one_plane", "test/ref_small", "test/link_tight", "test/mini_small", "test/mid_min", "test/fetch_alt"]:
        p = run_cmd([tspc_sched, f"--machine={prof}", "--system", "--cost-only", dummy_l1], expect_ok=False)
        assert "below supported floor" in p.stderr, (prof, p.stderr)
        out[prof] = p.stderr.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tspc-sched", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--baseline-sched", required=True)
    ap.add_argument("--gpt2", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "gpt2"))
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "plan_ir"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.work, exist_ok=True)
    t0 = time.time()
    summary = {}
    for key, fn in [
        ("check1_verifier", lambda: check_verifier(a.tspc_opt, a.work)),
        ("check2_tile_interp_transparency", lambda: check_tile_interp_transparency(a.tspc_opt, a.work)),
        ("check3_identity_regression", lambda: check_identity_regression(a.tspc_opt, a.tspc_sched, a.baseline_sched, a.asm, a.gpt2, a.work)),
        ("check4_families_and_profiles", lambda: check_families_and_profiles(a.tspc_opt, a.tspc_sched, a.asm, a.work)),
        ("check5_explicit_and_multistage", lambda: check_explicit_and_multistage(a.tspc_opt, a.tspc_sched, a.asm, a.work)),
        ("check6_cost_only", lambda: check_cost_only(a.tspc_opt, a.tspc_sched, a.asm, a.gpt2, a.work)),
        ("check7_profile_floor", lambda: check_profile_floor(a.tspc_sched, a.work)),
    ]:
        ct0 = time.time()
        print(f"[c1] running {key}...", flush=True)
        summary[key] = fn()
        print(f"[c1] {key} passed ({time.time() - ct0:.1f}s)", flush=True)
    summary["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
