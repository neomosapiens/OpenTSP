#!/usr/bin/env python3
"""30-profile OpenTSP compatibility matrix check (--smoke and --full).

Enumerates all JSON profiles in `compiler/machines/`, verifies that every profile meeting the
compiler floor (at least two planes per hemisphere and a supported slice layout) compiles and executes FP16 & FP8
bit-exactly on OpenTSP's ISS vs the L1 interpreter, and verifies all below-floor profiles reject cleanly.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

def _argument_parser(bootstrap=False):
    """Create the CLI grammar shared by bootstrap and normal execution."""
    ap = argparse.ArgumentParser(description='30-profile OpenTSP compatibility matrix check')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true', help='check representative smoke profiles + 6 rejected (default)')
    mode.add_argument('--full', action='store_true', help='check all 24 supported + 6 rejected profiles')
    ap.add_argument('--tspc-opt', default=None if bootstrap else os.environ.get('TSPC_OPT', os.path.join(TSPC_ROOT, 'compiler/build/bin/tspc-opt')))
    ap.add_argument('--tspc-sched', default=None if bootstrap else os.environ.get('TSPC_SCHED', os.path.join(TSPC_ROOT, 'compiler/build/bin/tspc-sched')))
    ap.add_argument('--asm', default=None if bootstrap else os.environ.get('OTS_ASM', 'ots-asm'))
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    return ap


from qualification_report import early_begin
early_begin(enabled=__name__ == '__main__', output_flag='--out', tier='profile_matrix', parser_factory=lambda: _argument_parser(bootstrap=True))

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TSPC_ROOT = os.path.normpath(os.path.join(HERE, ".."))
for p in (TSPC_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import opentsp_models  # noqa: E402
from tspc import machine, runtime, staged, step_args, tile_interp  # noqa: E402
from opentsp_models.spec import ModelSpec  # noqa: E402


SMOKE_PROFILES = ("ref", "mini", "tang138k", "test/fp8_rate2", "test/sl32")


def _discover_profiles():
    supported, rejected = [], []
    for fn in sorted(os.listdir(machine.MACHINES)):
        if not fn.endswith(".json"):
            continue
        prof = ("test/" + fn[5:-5]) if fn.startswith("test_") else fn[:-5]
        with open(os.path.join(machine.MACHINES, fn)) as stream:
            raw = json.load(stream)
        mxm = raw["mxm"]
        pph = int(mxm["planes_per_hemisphere"])
        sph = int(raw["slices_per_hemisphere"])
        item = {
            "profile": prof,
            "vlanes": int(raw["vlanes"]),
            "planes_per_hemisphere": pph,
            "slices_per_hemisphere": sph,
            "fp8_rate": int(mxm.get("fp8_rate", 1)),
            "mxm_rows": int(mxm["rows"]),
        }
        if pph >= 2 and machine.supports_placement(sph):
            supported.append(item)
        else:
            rejected.append(item)
    return supported, rejected


def _run_cmd(cmd):
    return subprocess.run(cmd, text=True, capture_output=True, check=False)


def _assert_bit_eq(a, b, label=""):
    aa, bb = np.asarray(a), np.asarray(b)
    assert aa.shape == bb.shape and aa.dtype == bb.dtype
    vt = np.uint8 if aa.dtype == np.uint8 else (np.uint16 if aa.dtype == np.float16 else np.uint32)
    if not np.array_equal(aa.view(vt), bb.view(vt)):
        diff = float(np.max(np.abs(aa.astype(np.float32) - bb.astype(np.float32))))
        raise AssertionError(f"{label}: L1 != ISS mismatch (max_abs={diff})")


def _test_fp8_pair(info, a, work):
    """Qualify dual issue with two ready activations sharing one resident block."""
    from collective_plan_check import compile_and_iss
    assert info['fp8_rate'] >= 2
    profile, lanes = info['profile'], info['vlanes']
    rows = min(lanes, info['mxm_rows'])
    packed, full = f'vector<{lanes}xf8E4M3FN>', f'vector<{lanes}xf32>'
    source = f'''module {{
      tsp_tile.resident @w : tensor<{rows}x{lanes}xf8E4M3FN> role "weight" arg 0
      func.func @tile(%a: {packed}, %b: {packed}) -> ({full}, {full}) {{
        %x = tsp_tile.matvec @w[0 len {rows}, 0 len {lanes}], %a : {packed} -> {full}
        %y = tsp_tile.matvec @w[0 len {rows}, 0 len {lanes}], %b : {packed} -> {full}
        return %x, %y : {full}, {full}
      }} }}'''
    # E4M3FN encodes +1 as 0x38 and -1 as 0xb8. Exact integer sums
    # independently distinguish both activations and the odd accumulator.
    weights = np.full((rows, lanes), 0x38, np.uint8)
    arguments = [np.full(lanes, 0x38, np.uint8), np.full(lanes, 0xb8, np.uint8)]
    directory = os.path.join(work, profile.replace('/', '_'), 'fp8_pair_witness')
    result = compile_and_iss(source, {'w': weights}, arguments,
                             a.tspc_opt, a.tspc_sched, a.asm, directory,
                             profile=profile, latencies=('209',))
    assert result['chips'] == 1, 'pair witness must keep both activations on one chip'
    assert len(result['got']) == 2
    for actual, sign in zip(result['got'], (1, -1)):
        expected = np.zeros(lanes, np.float32)
        expected[:rows] = sign*lanes
        _assert_bit_eq(actual, expected, f'{profile}/fp8_pair/{sign}')
    with open(os.path.join(directory, 'prog.json')) as stream:
        manifest = json.load(stream)
    pairs = sum(int(chip.get('stats', {}).get('fp8_pair', 0)) for chip in manifest['chip'])
    assert pairs > 0, f'{profile}: eligible FP8 pair was not emitted'
    return {'chips': result['chips'], 'cycles': result['iss_cycles'], 'fp8_pair': pairs,
            'source_oracle': 'exact signed integer sums of E4M3FN ones'}


def _test_supported_profile(info, a, work):
    prof = info["profile"]
    VL = info["vlanes"]
    # Keep dimensions tailored cleanly to each profile's SRAM & VL class:
    # - VL=16 or 32 (256 words/slice): micro-size 1L dense (heads=2, kv_heads=1, D=16, hidden=32, ffn=64)
    # - VL>=128 (8192+ words/slice): D=64, hidden=256 (or 512 on test/sl32 where mxm.rows=320 < VL=512)
    if VL < 64:
        D, hidden, heads, kv_heads, ffn, slots = 16, 32, 2, 1, 64, 16
    else:
        D = 64
        hidden = 512 if info["mxm_rows"] < VL else 256
        heads = hidden // D
        kv_heads = heads
        ffn = hidden * 2
        slots = 16
    spec = ModelSpec(
        family="llama",
        layers=1,
        hidden=hidden,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=D,
        ffn=ffn,
        vocab=hidden,
        max_positions=128,
        norm="rmsnorm",
        norm_eps=1e-6,
        positions="rope",
        rope_theta=10000.0,
        mlp="swiglu",
        tied_head=False,
    )

    out = dict(info)
    for wdt in ("f16", "fp8"):
        rows = 2 if (wdt == "fp8" and info["fp8_rate"] >= 2) else 1
        ml = opentsp_models.ModelLayers.from_spec("dense", spec, label=f"prof_{prof}_{wdt}", weight_dtype=wdt)
        l0 = ml.make_layer_l0("decoder", 1, rows=rows, pages=1, slots=slots, state_slots=4)
        arg_specs, _, _ = staged._parse_func_specs(l0, "main")

        pdir = os.path.join(work, prof.replace("/", "_"), wdt)
        os.makedirs(pdir, exist_ok=True)
        l0_p = os.path.join(pdir, "step.l0.mlir")
        l1_p = os.path.join(pdir, "step.l1.mlir")
        man_p = os.path.join(pdir, "sys.json")
        pfx = os.path.join(pdir, "sys")
        open(l0_p, "w").write(l0)

        p_opt = _run_cmd([
            a.tspc_opt, f"--tspc-machine={prof}",
            f"--tspc-lower-general=machine={prof}",
            "--mlir-print-op-generic", l0_p,
        ])
        if p_opt.returncode != 0:
            raise RuntimeError(f"{prof} ({wdt}) tspc-opt failed:\n{p_opt.stderr[-1200:]}")
        open(l1_p, "w").write(p_opt.stdout)

        p_sc = _run_cmd([
            a.tspc_sched, "--system", l1_p, "-o", pfx, "--manifest", man_p,
            "--ots-asm", a.asm, f"--machine={prof}", "--weight-banks=2",
        ])
        if p_sc.returncode != 0:
            raise RuntimeError(f"{prof} ({wdt}) tspc-sched failed:\n{p_sc.stderr[-1200:]}")
        man = json.load(open(man_p))
        chip_list = man.get("chip", [])
        fp8_pairs = sum(int(c.get("stats", {}).get("fp8_pair", 0)) for c in chip_list)
        sched_end = max([int(c.get("last", 0)) for c in chip_list] or [0])
        machine.use(prof)
        syn = staged._synthesize_stage_args(arg_specs, seed=31)
        vis = staged._default_visible_fn(syn)
        l1_res = step_args.residents(arg_specs, syn, VL, l1_text=p_opt.stdout)
        iss_res = {k: v.copy() for k, v in l1_res.items()}
        la = step_args.l1_args(step_args.arg_listing(p_opt.stdout), syn, VL, vis)

        l1_outs = tile_interp.run(p_opt.stdout, l1_res, la)
        rt = runtime.Runtime(man, iss_res, a.asm, link_latency=209)
        iss_outs, cyc = rt.step(la, [int(x) for x in syn["slots"]])
        assert len(iss_outs) == len(l1_outs) > 0, f"{prof}/{wdt}: unexpected output counts"
        for idx, (yo, lo) in enumerate(zip(iss_outs, l1_outs)):
            _assert_bit_eq(yo, lo, label=f"{prof}/{wdt}/out[{idx}]")
        for sym, p_iss in rt.pools().items():
            _assert_bit_eq(p_iss, l1_res[sym], label=f"{prof}/{wdt}/pool[{sym}]")
        out[wdt] = {
            "chips": int(man["chips"]),
            "cycles": cyc,
            "schedule_end": sched_end,
            "fp8_pair": fp8_pairs,
        }
    if info['fp8_rate'] >= 2:
        # Capacity cuts or activation readiness can legitimately leave this
        # dense program unpaired. Preserve its actual count and require a
        # separate eligible witness, with native numerical execution, instead.
        out['fp8_pair_witness'] = _test_fp8_pair(info, a, work)
    return out


def _test_rejected_profile(info, a, work):
    prof = info["profile"]
    VL = info["vlanes"]
    if VL < 64:
        D, hidden, heads, kv_heads, ffn = min(16, VL), max(32, VL), 2, 1, 64
    else:
        D, hidden, heads, kv_heads, ffn = 64, 256, 4, 4, 512
    spec = ModelSpec(
        family="llama", layers=1, hidden=hidden, heads=heads, kv_heads=kv_heads, head_dim=D,
        ffn=ffn, vocab=hidden, max_positions=128, norm="rmsnorm", norm_eps=1e-6,
        positions="rope", rope_theta=10000.0, mlp="swiglu", tied_head=False,
    )
    ml = opentsp_models.ModelLayers.from_spec("dense", spec, label=f"rej_{prof}")
    l0 = ml.make_layer_l0("decoder", 1, rows=1, pages=1, slots=16, state_slots=4)
    pdir = os.path.join(work, "rejected", prof.replace("/", "_"))
    os.makedirs(pdir, exist_ok=True)
    l0_p = os.path.join(pdir, "step.l0.mlir")
    open(l0_p, "w").write(l0)

    # Check either tspc-opt or tspc-sched rejects below-floor profiles cleanly (non-zero, no SIGSEGV/SIGABRT)
    p_opt = _run_cmd([a.tspc_opt, f"--tspc-machine={prof}", f"--tspc-lower-general=machine={prof}", "--mlir-print-op-generic", l0_p])
    if p_opt.returncode != 0:
        assert p_opt.returncode > 0, f"{prof}: tspc-opt killed by signal {-p_opt.returncode}"
        msg = (p_opt.stderr + p_opt.stdout).strip()
        assert "below supported floor" in msg, f"{prof}: unexpected rejection diagnostic: {msg}"
        return {"profile": prof, "stage": "tspc-opt", "returncode": p_opt.returncode, "diagnostic": msg.splitlines()[-1][:200]}

    l1_p = os.path.join(pdir, "step.l1.mlir")
    man_p = os.path.join(pdir, "sys.json")
    open(l1_p, "w").write(p_opt.stdout)
    p_sc = _run_cmd([
        a.tspc_sched, "--system", l1_p, "-o", os.path.join(pdir, "sys"),
        "--manifest", man_p, "--ots-asm", a.asm, f"--machine={prof}",
    ])
    assert p_sc.returncode != 0, f"{prof}: expected tspc-sched rejection, got 0"
    assert p_sc.returncode > 0, f"{prof}: tspc-sched killed by signal {-p_sc.returncode}"
    msg = (p_sc.stderr + p_sc.stdout).strip()
    assert "below supported floor" in msg, f"{prof}: unexpected rejection diagnostic: {msg}"
    return {"profile": prof, "stage": "tspc-sched", "returncode": p_sc.returncode, "diagnostic": msg.splitlines()[-1][:200]}


def main():
    ap = _argument_parser()
    a = ap.parse_args()
    from qualification_report import begin
    begin(a.out, "profile_matrix")
    if not __debug__:
        ap.error("the profile matrix requires Python assertions to be enabled")
    for executable in (a.tspc_opt, a.tspc_sched, a.asm):
        if not executable or not shutil.which(executable):
            ap.error(f"missing executable: {executable}")

    t0 = time.time()
    os.makedirs(a.work, exist_ok=True)
    supported_all, rejected_all = _discover_profiles()
    assert len(supported_all) == 24 and len(rejected_all) == 6, (len(supported_all), len(rejected_all))

    targets = supported_all if a.full else [p for p in supported_all if p["profile"] in SMOKE_PROFILES]
    assert targets and (a.full or {p["profile"] for p in targets} == set(SMOKE_PROFILES)), "empty or incomplete profile selection"
    sup_results, rej_results = [], []

    report = {
        "mode": "full" if a.full else "smoke",
        "evidence_level": "per_template_execution",
        "oracle": "L1 interpreter versus ISS; not independent source semantics",
        "model_quality": "not_measured",
        "skipped": [],
        "total_supported_discovered": len(supported_all),
        "total_rejected_discovered": len(rejected_all),
        "supported_tested": len(sup_results),
        "rejected_tested": len(rej_results),
        "supported": sup_results,
        "rejected": rej_results,
        "elapsed_s": round(time.time() - t0, 2),
        "passed": False,
    }
    from pathlib import Path
    from tspc.loader import _write_json_atomic
    output = Path(a.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        report.update(supported_tested=len(sup_results), rejected_tested=len(rej_results),
                      elapsed_s=round(time.time() - t0, 2))
        _write_json_atomic(output, report)

    save()
    for phase, profiles, results, check in (("supported", targets, sup_results, _test_supported_profile),
                                             ("rejected", rejected_all, rej_results, _test_rejected_profile)):
        for info in profiles:
            report['current_profile'] = info['profile']
            try:
                results.append(check(info, a, a.work))
            except Exception as exc:
                report['failure'] = {'phase': phase, 'profile': info['profile'], 'error': str(exc)}
                save()
                raise
            save()
    report['current_profile'] = None
    report['passed'] = True
    save()
    print(
        f"Profile matrix ({report['mode']}): {len(sup_results)} supported + {len(rej_results)} rejected "
        f"PASSED in {report['elapsed_s']}s -> {a.out}"
    )


if __name__ == "__main__":
    main()
