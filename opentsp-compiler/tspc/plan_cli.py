#!/usr/bin/env python3
"""tspc-plan: automatic cross-chip placement planner CLI.

Prices each layer type and LM head via `tspc-sched --system --cost-only`, runs chain DP over pipeline stages
under SRAM and text constraints (with optional bank-1 weight spilling), maps stages onto the Dragonfly
topology, and emits versioned `tsp_part` `plan.json` (plus optional `--explain`, `--pareto`, and `--verify-cost-only`).
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
from tspc import machine, search  # noqa: E402
from tspc.loader import _write_json_atomic


def load_provider(name, model, options):
    """Open `model` with the workload provider MODULE:CLASS."""
    module, _, attribute = name.partition(":")
    try:
        provider = getattr(importlib.import_module(module), attribute)
    except (ImportError, ValueError, AttributeError) as error:
        raise SystemExit(f"tspc-plan: workload provider {name!r} cannot be imported: {error}") from error
    return provider(model, **options)


def _option(text):
    name, equals, value = text.partition("=")
    if not equals or not name.isidentifier():
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    try:
        return name, json.loads(value)
    except ValueError:
        return name, value


def main():
    ap = argparse.ArgumentParser(description="tspc cross-chip placement search CLI")
    ap.add_argument("--model", required=True, help="model directory, as the workload provider reads it")
    ap.add_argument("--provider", default="opentsp_models:ModelLayers", metavar="MODULE:CLASS",
                    help="the tspc.workloads.WorkloadProvider that opens --model")
    ap.add_argument("--provider-option", type=_option, action="append", default=[], metavar="NAME=VALUE",
                    help="a further argument of the provider (VALUE is JSON, or else text); can be repeated")
    ap.add_argument("--layers", type=int, default=0, help="slice first N layers (0: full model)")
    ap.add_argument("--profile", default="ref", help="OpenTSP machine profile")
    ap.add_argument("--objective", default="latency", choices=["latency", "throughput"])
    ap.add_argument("--chips", type=int, default=4096, help="maximum chip budget")
    ap.add_argument("--slots", type=int, default=256, help="KV/state pool slots")
    ap.add_argument("--context", type=int, default=0, help="minimum context slots required (raises slots if needed)")
    ap.add_argument("--state-slots", type=int, default=4, help="hybrid per-sequence state pool slots")
    ap.add_argument("--rows", type=int, default=1, help="wave rows per step")
    ap.add_argument("--groups", type=int, default=1, help="pipelined row groups")
    ap.add_argument("--window", type=int, default=0, help="paged attention window in pages")
    ap.add_argument("--parallel", default="auto",
                    choices=["auto", "pp", "tp+pp", "tp+pp+dp", "moe-tp", "ep", "moe-tp+ep",
                             "cp", "dp", "dp-attn", "tp+pp+cp", "dp+cp", "dp-attn+ep"])
    ap.add_argument("--tp-max", type=int, default=8, help="max TP degree per stage mesh (0: auto up to 32)")
    ap.add_argument("--ep-max", type=int, default=0, help="max EP degree per stage mesh (0: auto)")
    ap.add_argument("--cp-max", type=int, default=0, help="max CP degree per stage mesh (0: auto for --context > VL)")
    ap.add_argument("--dp-max", type=int, default=1, help="max intra-stage DP degree (must divide --rows)")
    ap.add_argument("--experts", type=int, default=0, help="override number of routed experts (0: use config)")
    ap.add_argument("--weight-banks", default="auto", choices=["auto", "1", "2"])
    ap.add_argument("--weight-dtype", default="f16", choices=["f16", "fp8"], help="projection/MoE weight dtype")
    ap.add_argument("--vocab-argmax", action="store_true", help="include vocab-parallel argmax in LM head")
    ap.add_argument("--topology", default="", help="input OpenTSP topology.md sec.7 JSON file")
    ap.add_argument("--emit-topology", default="", help="write realized OpenTSP topology.md sec.7 JSON file")
    ap.add_argument("--plan", default="", help="output PlanSpec JSON path")
    ap.add_argument("--analysis", default="", help="write modeled costs, realized schedules and rejection evidence")
    ap.add_argument("--max-realization-attempts", type=int, default=64, help="bounded native-stage rejection/retry budget")
    ap.add_argument("--explain", action="store_true", help="print stage breakdown and latency/throughput analysis")
    ap.add_argument("--pareto", nargs="?", const="-", default="", help="print Pareto frontier (optional JSON path)")
    ap.add_argument("--cache-dir", default=search.DEFAULT_CACHE_DIR, help="per-layer cost cache directory")
    ap.add_argument("--tspc-opt", default=os.environ.get("TSPC_OPT") or shutil.which('tspc-opt') or os.path.join(ROOT, "compiler", "build", "bin", "tspc-opt"))
    ap.add_argument("--tspc-sched", default=os.environ.get("TSPC_SCHED") or shutil.which('tspc-sched') or os.path.join(ROOT, "compiler", "build", "bin", "tspc-sched"))
    ap.add_argument("--verify-cost-only", action="store_true", help="compile full model with --cost-only to verify DP")
    ap.add_argument("--estimate-only", action="store_true", help="skip selected-stage realization; output is an unverified estimate")
    ap.add_argument("--compare-pp", action="store_true", help="also solve PP-only baseline for comparison")
    a = ap.parse_args()
    if a.estimate_only and a.verify_cost_only:
        ap.error('--estimate-only conflicts with --verify-cost-only')
    if a.max_realization_attempts < 1:
        ap.error('--max-realization-attempts must be positive')
    if a.analysis:
        Path(a.analysis).parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(Path(a.analysis), {'passed': False, 'status': 'incomplete'})

    slots = max(a.slots, ((a.context + 15) // 16) * 16 if a.context > 0 else a.slots)
    ml = load_provider(a.provider, a.model, dict(layers=a.layers, experts=(a.experts or None),
                                                 weight_dtype=a.weight_dtype) | dict(a.provider_option))
    cc = search.CostCache(a.tspc_opt, a.tspc_sched, cache_dir=a.cache_dir)
    dp_rep = (a.parallel == "tp+pp+dp") or (a.parallel == "auto" and a.objective == "throughput")
    search_options = dict(profile=a.profile, objective=a.objective, max_chips=a.chips,
        slots=slots, state_slots=a.state_slots, rows=a.rows, groups=a.groups, window=a.window,
        parallel=a.parallel, tp_max=a.tp_max, ep_max=a.ep_max, cp_max=a.cp_max, dp_max=a.dp_max,
        weight_banks=a.weight_banks, vocab_argmax=a.vocab_argmax, dp_replicate=dp_rep,
        topology_path=(a.topology or None),
    )

    if a.estimate_only:
        plan_obj, analysis = search.solve_dp(ml, cc, **search_options)
        analysis['evidence'] = 'estimated'
    else:
        from tspc.compilation import RealizationFailure
        from tspc.realize import solve_realized_plan
        try:
            plan_obj, analysis = solve_realized_plan(ml, cc, a.tspc_opt, a.tspc_sched,
                solve_options=search_options, max_attempts=a.max_realization_attempts)
        except RealizationFailure as error:
            if a.analysis:
                _write_json_atomic(Path(a.analysis), {'passed': False, 'status': 'realization_failed',
                    'error': str(error), 'realization_rejections': error.rejections})
            raise
    plan_obj['qualification'] = {'evidence': analysis['evidence'], 'numerically_verified': False,
                                 'device_timing_calibrated': False}
    plan_obj['qualification']['compiler_sha256'] = {
        'optimizer': search._bin_sig(a.tspc_opt), 'scheduler': search._bin_sig(a.tspc_sched)}
    plan_obj['qualification']['workload_signature'] = getattr(ml, 'arch_sig', None)
    if 'selected_realization' in analysis:
        plan_obj['qualification'].update(realization=analysis['selected_realization'],
            realization_attempts=analysis['realization_attempts'],
            realization_rejections=analysis['realization_rejections'])

    if a.emit_topology:
        mcfg = machine.load(a.profile)
        topo_json = (
            search.load_topology(a.topology)
            if a.topology
            else search.dragonfly_topology(max(1, analysis["chips"]), links=mcfg.c2c["links"])
        )
        os.makedirs(os.path.dirname(os.path.abspath(a.emit_topology)), exist_ok=True)
        json.dump(topo_json, open(a.emit_topology, "w"))

    pp_analysis = None
    if a.compare_pp:
        _, pp_analysis = search.solve_dp(
            ml, cc, profile=a.profile, objective=a.objective, max_chips=max(a.chips, 512),
            slots=slots, state_slots=a.state_slots, rows=a.rows, groups=a.groups, window=a.window,
            parallel="pp", tp_max=1, weight_banks=a.weight_banks, vocab_argmax=a.vocab_argmax,
            topology_path=(a.topology or None),
        )
        analysis["pp_baseline"] = {
            "chips": pp_analysis["chips"],
            "predicted_cycles": pp_analysis["predicted_cycles"],
            "speedup": round(pp_analysis["predicted_cycles"] / max(1, analysis["predicted_cycles"]), 3),
        }

    if a.verify_cost_only:
        real = search.verify_plan_cost_only(
            ml, plan_obj, a.tspc_opt, a.tspc_sched, rows=a.rows, slots=slots, state_slots=a.state_slots,
            window=a.window, groups=a.groups, vocab_argmax=a.vocab_argmax,
            max_chips=max(a.chips, analysis["chips"], 512), topology_path=(a.topology or None),
        )
        rel_err = abs(analysis["predicted_cycles"] - real["schedule_end"]) / max(1, real["schedule_end"])
        analysis["realized"] = {
            "chips": real["chips"],
            "schedule_end": real["schedule_end"],
            "rel_err": round(rel_err, 5),
            "transferred_planes": real["transferred_planes"],
            "plane_hops": real["plane_hops"],
            "compile_seconds": real["compile_seconds"],
        }

    if a.plan:
        os.makedirs(os.path.dirname(os.path.abspath(a.plan)), exist_ok=True)
        _write_json_atomic(Path(a.plan), plan_obj)

    if a.explain or (not a.plan and not a.pareto):
        print(search.format_explain(analysis, pp_analysis))
        print(f"=== selected-plan feasibility: {analysis['evidence']}; table objective costs remain modeled ===")
        if 'selected_realization' in analysis:
            selected = analysis['selected_realization']
            print(f"=== realized selected stage schedule sum={selected['schedule_end']}; "
                  f"host forwarding excluded; attempts={analysis['realization_attempts']} ===")
        if a.verify_cost_only:
            r = analysis["realized"]
            print(
                f"=== verified --cost-only: chips={r['chips']} actual_schedule_end={r['schedule_end']} "
                f"dp_pred={analysis['predicted_cycles']} rel_err={r['rel_err'] * 100:.2f}% "
                f"compile={r['compile_seconds']} ==="
            )

    if a.pareto:
        print(search.format_pareto(analysis))
        if a.pareto != "-":
            os.makedirs(os.path.dirname(os.path.abspath(a.pareto)), exist_ok=True)
            json.dump(analysis["pareto"], open(a.pareto, "w"), indent=2)

    if a.analysis:
        _write_json_atomic(Path(a.analysis), dict(analysis, passed=True, status='complete',
                                                qualification=plan_obj['qualification']))

    return 0


if __name__ == "__main__":
    sys.exit(main())
