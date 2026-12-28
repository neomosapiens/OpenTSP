"""Placement Search: per-layer-type cost cache (via tspc-sched --cost-only), chain DP over pipeline stages
(latency and throughput objectives, bank-0/bank-1/text SRAM and bank-1 weight spilling constraints), node-aware
Dragonfly physical mapper, Pareto frontier extraction, and human-readable explanations.

Emits valid version-1 PlanSpec JSON (`tsp_part`) consumable directly by:
  tspc-opt --tspc-partition=plan=plan.json ...
  tspc-sched --system --plan=plan.json ...
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

from tspc import machine
from tspc.loader import _write_json_atomic
from tspc.topology import load_topology
from tspc import topology as _fabric
from tspc.workloads import WorkloadProvider
from tspc.workloads import HEAD_CANDIDATES as _HEAD_CANDIDATES

# Preserve the planning module's existing topology/provider export surface.
_topology_adj = _fabric._topology_adj
dragonfly_topology = _fabric.dragonfly_topology
topology_route_hops = _fabric.topology_route_hops
HEAD_CANDIDATES = _HEAD_CANDIDATES
from tspc.compilation import NoFeasiblePlacement, stage_key
from tspc._chain_dp import ChainPrefix, insert_prefix, throughput_frontier


DEFAULT_CACHE_DIR = os.environ.get("TSPC_CACHE_DIR", os.path.expanduser("~/.cache/opentsp/tspc_cost_v1"))


@dataclass
class LayerCost:
    layer_type: str
    tp: int
    weight_banks: int
    feasible: bool
    reason: str = ""
    chips_per_layer: int = 1
    single_cycles: int = 0
    startup_cycles: int = 0
    body_cycles: int = 0
    weight_words_per_layer: int = 0
    weight_words_base: int = 0
    state_b0_per_layer: int = 0
    state_b1_per_layer: int = 0
    other_b0_per_layer: int = 0
    other_b0_base: int = 0
    transient_b1_words: int = 0
    text_blocks_per_layer: int = 0
    text_blocks_base: int = 0
    bank0_cap_words: int = 4096
    bank0_spill_lim: int = 3840
    bank1_cap_words: int = 3072
    text_cap_blocks: int = 45056
    from_cache: bool = False
    ep: int = 1
    bank1_max_words: int = 0
    cp: int = 1
    dp: int = 1
    template: str = ""


@dataclass
class HeadCost:
    chips: int          # 0 means cutter mode, else explicit Ph >= 1
    actual_chips: int
    weight_banks: int
    feasible: bool
    reason: str = ""
    cycles: int = 0
    weight_words: int = 0
    other_b0_words: int = 0
    transient_b1_words: int = 0
    text_blocks: int = 0
    bank0_cap_words: int = 4096
    bank0_spill_lim: int = 3840
    bank1_cap_words: int = 3072
    text_cap_blocks: int = 45056
    from_cache: bool = False
    ep: int = 1
    bank1_max_words: int = 0
    cp: int = 1
    dp: int = 1
    template: str = ""


def _bin_sig(path):
    path = shutil.which(os.fspath(path)) or path
    with open(path, "rb") as executable:
        return hashlib.file_digest(executable, "sha256").hexdigest()


def _probe_profile(profile):
    # Delegate to machine.load so TSPC_MACHINES_DIR precedence, Path handling, and
    # named-profile impersonation checks match Machine.cpp:defaultMachinePath.
    return machine.load(profile).sha256


def _short_err(stderr, limit=1500):
    lines = [l[:300] for l in (stderr or "").splitlines() if "see current operation" not in l]
    text = "\n".join(lines).strip()
    return text[:limit] if text else (stderr or "").strip()[:limit]


def _probe_failure(proc, tool_name):
    reason = _short_err(proc.stderr, 400)
    if proc.returncode < 0 and (proc.returncode != -signal.SIGABRT or not reason):
        raise RuntimeError(f"{tool_name} killed by signal {-proc.returncode}")
    return {"feasible": False, "reason": reason}


def _run_cost_probe(l0_text, tspc_opt, tspc_sched, profile, part_arg, wb, rows, groups, window, canonical_tp,
                    plan_obj=None, max_chips=512):
    with tempfile.TemporaryDirectory(prefix="tspc_probe_") as td:
        l0_path = os.path.join(td, "l0.mlir")
        l1_path = os.path.join(td, "l1.mlir")
        open(l0_path, "w").write(l0_text)
        opt_cmd = [tspc_opt, f"--tspc-machine={profile}"]
        plan_file = None
        if plan_obj is not None:
            plan_file = os.path.join(td, "plan.json")
            json.dump(plan_obj, open(plan_file, "w"))
            opt_cmd.append(f"--tspc-partition=plan={plan_file} machine={profile}")
        else:
            opt_cmd.append(f"--tspc-partition={part_arg}")
        lg_arg = f"--tspc-lower-general=machine={profile} canonical-tp={canonical_tp}"
        if window:
            lg_arg += f" window={window}"
        opt_cmd += [lg_arg, "--mlir-print-op-generic", l0_path]
        po = subprocess.run(opt_cmd, capture_output=True, text=True)
        if po.returncode != 0:
            return _probe_failure(po, "tspc-opt")
        open(l1_path, "w").write(po.stdout)
        sched_cmd = [
            tspc_sched, "--system", "--cost-only", l1_path,
            f"--machine={profile}", f"--weight-banks={wb}", f"--groups={groups}", f"--max-chips={max_chips}",
        ]
        if plan_file is not None:
            sched_cmd.append(f"--plan={plan_file}")
        ps = subprocess.run(sched_cmd, capture_output=True, text=True)
        if ps.returncode != 0:
            return _probe_failure(ps, "tspc-sched")
        data = json.loads(ps.stdout)
        return {"feasible": True, "cost": data}


def _agg_cost(cost_json):
    """Extract worst-case per-chip metrics across participating chips of a single-stage cost probe."""
    pc = cost_json["per_chip"]
    c0 = pc[0]
    b0_caps = [c["bank0_cap_words"] for c in pc]
    b1_caps = [c["bank1_cap_words"] for c in pc]
    sp_lims = [c["bank0_spill_lim"] for c in pc]
    return {
        "chips": int(cost_json["chips"]),
        "schedule_end": int(cost_json["schedule_end"]),
        "weight_words": max(c["weight_words"] for c in pc),
        "weight_b0_words": max(c["weight_b0_words"] for c in pc),
        "weight_b1_words": max(c["weight_b1_words"] for c in pc),
        "state_b0_words": max(c["state_b0_words"] for c in pc),
        "state_b1_words": max(c["state_b1_words"] for c in pc),
        "other_b0_words": max(c["other_b0_words"] for c in pc),
        "transient_b1_words": max(c["transient_b1_words"] for c in pc),
        "text_blocks": max(c["text_blocks"] for c in pc),
        "bank0_cap_words": min(b0_caps),
        "bank1_cap_words": min(b1_caps),
        "bank0_spill_lim": min(sp_lims),
        "bank1_max_words": max(c.get("bank1_max_words", 0) for c in pc),
        "text_cap_blocks": int(c0["text_cap_blocks"]),
    }


class CostCache:
    """Disk-backed per-(layer_type, tp, wb, ...) and LM-head cost cache using tspc-sched --cost-only."""

    def __init__(self, tspc_opt, tspc_sched, cache_dir=DEFAULT_CACHE_DIR):
        self.tspc_opt = tspc_opt
        self.tspc_sched = tspc_sched
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.opt_sig = _bin_sig(tspc_opt)
        self.sched_sig = _bin_sig(tspc_sched)
        self.hits = 0
        self.misses = 0

    def _key_path(self, key_obj):
        raw = json.dumps(key_obj, sort_keys=True).encode()
        h = hashlib.sha256(raw).hexdigest()[:24]
        return os.path.join(self.cache_dir, f"{h}.json")

    def _cached_probe(self, key_obj, make_fn):
        path = Path(self._key_path(key_obj))
        try:
            result = json.loads(path.read_bytes())
        except (FileNotFoundError, ValueError):
            pass
        else:
            self.hits += 1
            return result, True
        self.misses += 1
        res = make_fn()
        _write_json_atomic(path, res)
        return res, False

    def price_layer(self, model_layers, layer_type, tp, wb, profile, rows, pages, slots, state_slots, groups,
                    window, canonical_tp, ep=1, cp=1, dp=1, template=""):
        base_key = {
            "kind": "layer_probe", "v": 2, "opt": self.opt_sig, "sched": self.sched_sig,
            "arch": model_layers.arch_sig, "lt": layer_type, "tp": tp, "wb": wb, "profile": _probe_profile(profile),
            "rows": rows, "pages": pages, "slots": slots, "ss": state_slots, "groups": groups,
            "window": window, "canon": canonical_tp,
        }
        if ep > 1:
            base_key["ep"] = ep
        if cp > 1 or dp > 1 or template:
            base_key["v"] = 3
            base_key["cp"] = cp
            base_key["dp"] = dp
            if template:
                base_key["tpl"] = template
        part_parts = []
        if dp > 1:
            part_parts.append(f"dp={dp}")
        if ep > 1:
            part_parts.append(f"ep={ep}")
        if cp > 1:
            part_parts.append(f"cp={cp}")
        part_parts.append(f"tp={tp}")
        part_parts.extend(["stages=1", "head-chips=0", f"machine={profile}"])
        if template == "dp_attn" and dp > 1:
            part_parts.append("dp-attn")
        part_arg = " ".join(part_parts)
        tot_mesh = dp * ep * cp * tp

        def probe_n(n):
            l0 = model_layers.get_layer_l0(layer_type, n, rows, pages, slots, state_slots)
            k = dict(base_key, n=n, l0=hashlib.sha256(l0.encode()).hexdigest())
            return self._cached_probe(
                k,
                lambda: _run_cost_probe(
                    l0, self.tspc_opt, self.tspc_sched, profile, part_arg,
                    wb, rows, groups, window, canonical_tp, max_chips=max(512, tot_mesh),
                ),
            )

        r1, h1 = probe_n(1)
        if not r1["feasible"]:
            return LayerCost(layer_type, tp, wb, False, reason=r1["reason"], from_cache=h1, ep=ep, cp=cp, dp=dp, template=template)

        a1 = _agg_cost(r1["cost"])
        if a1["chips"] != tot_mesh and tot_mesh > 1:
            return LayerCost(
                layer_type, tp, wb, False,
                reason=f"dp={dp} ep={ep} cp={cp} tp={tp} unexpectedly spilled to {a1['chips']} chips",
                from_cache=h1, ep=ep, cp=cp, dp=dp, template=template,
            )

        # If tot_mesh == 1 and 1 layer needed >1 PP chips, it cannot pack multiple layers onto 1 chip.
        can_try_2 = (a1["chips"] == 1 or tot_mesh > 1) and model_layers.layers >= 2
        if can_try_2:
            # Quick check whether 2 layers clearly overflow before spawning a subprocess
            if a1["weight_words"] * 2 + a1["state_b0_words"] * 2 > a1["bank0_cap_words"] + a1["bank1_cap_words"]:
                can_try_2 = False
        r2, h2 = (probe_n(2) if can_try_2 else ({"feasible": False}, True))

        if r2.get("feasible"):
            a2 = _agg_cost(r2["cost"])
            body_cyc = max(1, a2["schedule_end"] - a1["schedule_end"])
            start_cyc = a1["schedule_end"] - body_cyc
            w_per = max(0, a2["weight_words"] - a1["weight_words"])
            w_base = max(0, a1["weight_words"] - w_per)
            sb0 = max(0, a2["state_b0_words"] - a1["state_b0_words"])
            sb1 = max(0, a2["state_b1_words"] - a1["state_b1_words"])
            ob0_per = max(0, a2["other_b0_words"] - a1["other_b0_words"])
            ob0_base = max(0, a1["other_b0_words"] - ob0_per)
            tb1 = max(a1["transient_b1_words"], a2["transient_b1_words"])
            txt_per = max(1, a2["text_blocks"] - a1["text_blocks"])
            txt_base = max(0, a1["text_blocks"] - txt_per)
            from_cache = h1 and h2
        else:
            body_cyc = a1["schedule_end"]
            start_cyc = 0
            w_per = a1["weight_words"]
            w_base = 0
            sb0 = a1["state_b0_words"]
            sb1 = a1["state_b1_words"]
            ob0_per = a1["other_b0_words"]
            ob0_base = 0
            tb1 = a1["transient_b1_words"]
            txt_per = a1["text_blocks"]
            txt_base = 0
            from_cache = h1

        return LayerCost(
            layer_type=layer_type, tp=tp, weight_banks=wb, feasible=True,
            chips_per_layer=a1["chips"], single_cycles=a1["schedule_end"],
            startup_cycles=start_cyc, body_cycles=body_cyc,
            weight_words_per_layer=w_per, weight_words_base=w_base,
            state_b0_per_layer=sb0, state_b1_per_layer=sb1,
            other_b0_per_layer=ob0_per, other_b0_base=ob0_base,
            transient_b1_words=tb1, text_blocks_per_layer=txt_per, text_blocks_base=txt_base,
            bank0_cap_words=a1["bank0_cap_words"], bank0_spill_lim=a1["bank0_spill_lim"],
            bank1_cap_words=a1["bank1_cap_words"], text_cap_blocks=a1["text_cap_blocks"],
            from_cache=from_cache, ep=ep, bank1_max_words=a1["bank1_max_words"],
            cp=cp, dp=dp, template=template,
        )

    def price_head(self, model_layers, head_chips, wb, profile, rows, groups, canonical_tp, vocab_argmax):
        l0 = model_layers.get_head_l0(rows, vocab_argmax=vocab_argmax)
        key = {
            "kind": "head_probe", "v": 2, "opt": self.opt_sig, "sched": self.sched_sig,
            "arch": model_layers.arch_sig, "head_chips": head_chips, "wb": wb, "profile": _probe_profile(profile),
            "l0": hashlib.sha256(l0.encode()).hexdigest(),
            "rows": rows, "groups": groups, "canon": canonical_tp, "va": int(vocab_argmax),
        }

        def run():
            if head_chips <= 0:
                return _run_cost_probe(
                    l0, self.tspc_opt, self.tspc_sched, profile,
                    f"tp=1 stages=1 head-chips=0 machine={profile}",
                    wb, rows, groups, 0, canonical_tp,
                )
            p_obj = {
                "version": 1, "profile": profile, "objective": "latency", "rows": rows,
                "groups": groups, "weight_banks": wb, "budget": 1.0, "identity_order": False,
                "meshes": [{"name": "m_head", "axes": [{"name": "tp", "size": head_chips}],
                            "chips": list(range(head_chips))}],
                "stages": [{"id": 0, "mesh": "m_head", "mode": "explicit", "template": "head",
                            "chips": list(range(head_chips))}],
            }
            return _run_cost_probe(
                l0, self.tspc_opt, self.tspc_sched, profile, "",
                wb, rows, groups, 0, canonical_tp, plan_obj=p_obj, max_chips=max(512, head_chips),
            )

        res, hit = self._cached_probe(key, run)
        if not res["feasible"]:
            return HeadCost(head_chips, 0, wb, False, reason=res["reason"], from_cache=hit)
        agg = _agg_cost(res["cost"])
        return HeadCost(
            chips=head_chips, actual_chips=agg["chips"], weight_banks=wb, feasible=True,
            cycles=agg["schedule_end"], weight_words=agg["weight_words"],
            other_b0_words=agg["other_b0_words"], transient_b1_words=agg["transient_b1_words"],
            text_blocks=agg["text_blocks"], bank0_cap_words=agg["bank0_cap_words"],
            bank0_spill_lim=agg["bank0_spill_lim"], bank1_cap_words=agg["bank1_cap_words"],
            text_cap_blocks=agg["text_cap_blocks"], from_cache=hit,
        )


def _lookup_cost(costs_by_type, lt, ep, tp, wb, cp=1, dp=1, template=""):
    c = costs_by_type.get((lt, ep, tp, cp, dp, template, wb))
    if c is None and cp == 1 and dp == 1 and not template:
        c = costs_by_type.get((lt, ep, tp, wb))
    if c is None and ep == 1 and cp == 1 and dp == 1 and not template:
        c = costs_by_type.get((lt, tp, wb))
    return c


def stage_fits(counts, tp, wb, costs_by_type, head_cost=None, force_cutter=False, ep=1, receive_b1_words=0,
               cp=1, dp=1, template=""):
    """Exact per-chip bank-0, bank-1 (including wb=2 spilling) and text SRAM check for a stage holding `counts`."""
    if not counts and head_cost is None:
        return False, {}
    w_words = 0
    w_base = 0
    s0 = 0
    s1 = 0
    o0 = 0
    o0_base = 0
    t1 = 0
    txt = 0
    txt_base = 0
    ref_c = None
    total_layers = sum(counts.values())
    tot_mesh = dp * ep * cp * tp
    for lt, cnt in counts.items():
        if cnt <= 0:
            continue
        c = _lookup_cost(costs_by_type, lt, ep, tp, wb, cp=cp, dp=dp, template=template)
        if c is None or not c.feasible:
            return False, {"reason": "infeasible layer cost"}
        if tot_mesh == 1 and c.chips_per_layer > 1 and (total_layers > 1 or head_cost is not None):
            return False, {"reason": "1-chip layer already exceeds 1 chip"}
        ref_c = c
        w_words += cnt * c.weight_words_per_layer
        w_base = max(w_base, c.weight_words_base)
        s0 += cnt * c.state_b0_per_layer
        s1 += cnt * c.state_b1_per_layer
        o0 += cnt * c.other_b0_per_layer
        o0_base = max(o0_base, c.other_b0_base)
        t1 = max(t1, c.transient_b1_words)
        txt += cnt * c.text_blocks_per_layer
        txt_base = max(txt_base, c.text_blocks_base)

    w_tot = w_words + w_base
    o0_tot = o0 + o0_base
    txt_tot = txt + txt_base
    if head_cost is not None:
        if not head_cost.feasible or head_cost.actual_chips != tp or ep != 1 or cp != 1 or dp != 1:
            return False, {"reason": "head incompatible with stage mesh"}
        w_tot += head_cost.weight_words
        o0_tot += head_cost.other_b0_words
        t1 = max(t1, head_cost.transient_b1_words)
        txt_tot += head_cost.text_blocks
        if ref_c is None:
            ref_c = head_cost

    # If tot_mesh == 1 needed cutter > 1 chip for 1 single layer, accept it as a cutter stage directly
    if tot_mesh == 1 and total_layers == 1 and head_cost is None and ref_c.chips_per_layer > 1:
        return True, {
            "chips": ref_c.chips_per_layer,
            "b0_pct": 100.0,
            "b1_pct": round(100.0 * (s1 + t1) / max(1, ref_c.bank1_cap_words), 1),
            "text_pct": round(100.0 * txt_tot / max(1, ref_c.text_cap_blocks), 1),
            "mode": "cutter",
        }

    # A single-layer explicit config already compiled and verified feasible by tspc-sched --cost-only
    # fits on (dp * ep * cp * tp) chips by construction.
    if total_layers == 1 and head_cost is None and not force_cutter and ref_c.chips_per_layer == tot_mesh:
        b0_cap = ref_c.bank0_cap_words
        b1_cap = ref_c.bank1_cap_words
        sp_lim = ref_c.bank0_spill_lim
        txt_cap = ref_c.text_cap_blocks
        if receive_b1_words > 0 and ref_c.bank1_max_words > 0 and ref_c.bank1_max_words + receive_b1_words + 16 > b1_cap:
            return False, {"b1_max": ref_c.bank1_max_words, "receive_b1": receive_b1_words, "b1_cap": b1_cap}
        if txt_tot > int(txt_cap * 0.95):
            return False, {"text_blocks": txt_tot, "text_cap": txt_cap}
        if wb == 1:
            b0_used = min(b0_cap, w_tot + s0 + o0_tot)
            b1_used = min(b1_cap, s1 + t1)
        else:
            avail_b0 = max(0, sp_lim - s0 - o0_tot)
            w_b0 = min(w_tot, avail_b0)
            w_b1 = w_tot - w_b0
            b0_used = min(b0_cap, w_b0 + s0 + o0_tot)
            b1_used = min(b1_cap, w_b1 + s1 + t1)
        return True, {
            "chips": tot_mesh,
            "b0_used": int(b0_used),
            "b1_used": int(b1_used),
            "b0_pct": round(100.0 * b0_used / max(1, b0_cap), 1),
            "b1_pct": round(100.0 * b1_used / max(1, b1_cap), 1),
            "text_blocks": int(txt_tot),
            "text_pct": round(100.0 * txt_tot / max(1, txt_cap), 1),
            "mode": "explicit",
        }

    b0_cap = ref_c.bank0_cap_words
    b1_cap = ref_c.bank1_cap_words
    sp_lim = ref_c.bank0_spill_lim
    txt_cap = ref_c.text_cap_blocks

    # Slight headroom margin for multi-group rounding / transient buffer growth on full models
    if wb == 1:
        b0_used = w_tot + s0 + o0_tot
        b1_used = s1 + t1
        if b0_used > int(b0_cap * 0.96) or b1_used > int(b1_cap * 0.94):
            return False, {"b0_used": b0_used, "b1_used": b1_used}
    else:
        avail_b0 = max(0, sp_lim - s0 - o0_tot)
        w_b0 = min(w_tot, avail_b0)
        w_b1 = w_tot - w_b0
        b0_used = w_b0 + s0 + o0_tot
        b1_used = w_b1 + s1 + t1
        if b0_used > b0_cap - 48 or b1_used > int(b1_cap * 0.94):
            return False, {"b0_used": b0_used, "b1_used": b1_used}

    # Text uses Bank-1 above allocated values/weights up to SliceWords; ensure comfortable fit
    if txt_tot > int(txt_cap * 0.95):
        return False, {"text_blocks": txt_tot, "text_cap": txt_cap}

    chips_used = head_cost.actual_chips if (not counts and head_cost is not None) else tot_mesh
    return True, {
        "chips": chips_used,
        "b0_used": int(b0_used),
        "b1_used": int(b1_used),
        "b0_pct": round(100.0 * b0_used / max(1, b0_cap), 1),
        "b1_pct": round(100.0 * b1_used / max(1, b1_cap), 1),
        "text_blocks": int(txt_tot),
        "text_pct": round(100.0 * txt_tot / max(1, txt_cap), 1),
        "mode": "cutter" if force_cutter else "explicit",
    }


def stage_cycles(counts, tp, wb, costs_by_type, head_cost=None, ep=1, cp=1, dp=1, template=""):
    startup = 0
    body = 0
    for lt, cnt in counts.items():
        if cnt <= 0:
            continue
        c = _lookup_cost(costs_by_type, lt, ep, tp, wb, cp=cp, dp=dp, template=template)
        startup = max(startup, c.startup_cycles)
        body += cnt * c.body_cycles
    tot = startup + body
    if head_cost is not None:
        tot += head_cost.cycles
    return tot


def handoff_cycles(hidden, mcfg, same_node, dst_tp, inter_rack=False):
    vx = math.ceil(hidden / mcfg.vlanes)
    planes = 4 * vx
    L = int(mcfg.c2c["link_latency_max"])
    B = int(mcfg.c2c["cycles_per_vector"])
    if same_node:
        return L + max(0, planes - 1) * B + 20
    if inter_rack:
        base_l = 2 * L if dst_tp == 1 else 3 * L
        return base_l + max(0, planes - 1) * B + 60
    if dst_tp == 1:
        return L + max(0, planes - 1) * B + 20
    # Cross-node into multi-chip stage: 1 global hop + parallel intra-node fanout + recv settling
    return 2 * L + max(0, planes - 1) * B + 40


def _append_chips(used_chips, add_chips):
    """Track chip allocation respecting 8-chip Dragonfly node boundaries.
    Returns (new_used_chips, same_node_with_prev)."""
    if used_chips == 0:
        return add_chips, False
    rem = used_chips % 8
    if add_chips <= 8 and rem != 0 and rem + add_chips <= 8:
        return used_chips + add_chips, True
    pad = (8 - rem) % 8
    return used_chips + pad + add_chips, False


@dataclass
class StagePlanEntry:
    first_layer: int
    end_layer: int
    tp: int
    chips_used: int
    mode: str
    wb: int
    cycles: int
    stats: dict
    is_head: bool = False
    shared_head: bool = False
    phys_chips: list = field(default_factory=list)
    handoff_from_prev: int = 0
    ep: int = 1
    cp: int = 1
    dp: int = 1
    template: str = ""


def map_physical_chips(stages, hidden, mcfg, head_hidden=None, topology=None):
    """Node- and rack-aware Dragonfly physical chip mapper with gateway entry alignment."""
    def _assign(respect_racks):
        cur_node = 0
        used_in_node = 0
        for st in stages:
            cnt = st.chips_used
            if cnt <= 8:
                if used_in_node + cnt > 8:
                    cur_node += 1
                    used_in_node = 0
                base = 8 * cur_node + used_in_node
                st.phys_chips = list(range(base, base + cnt))
                used_in_node += cnt
                if used_in_node == 8:
                    cur_node += 1
                    used_in_node = 0
            else:
                if used_in_node > 0:
                    cur_node += 1
                    used_in_node = 0
                need_nodes = (cnt + 7) // 8
                if respect_racks and cnt <= 256:
                    if (cur_node // 32) != ((cur_node + need_nodes - 1) // 32):
                        cur_node = ((cur_node // 32) + 1) * 32
                base = 8 * cur_node
                st.phys_chips = list(range(base, base + cnt))
                cur_node += cnt // 8
                used_in_node = cnt % 8
        return max((max(st.phys_chips) for st in stages), default=0) + 1

    total_chips = _assign(respect_racks=False)
    if total_chips > 264:
        total_chips = _assign(respect_racks=True)
    N = (total_chips + 7) // 8

    # Align entry gateway chip on each cross-node transition so chips[0] is directly connected to prev node
    for idx in range(1, len(stages)):
        prev_st, cur_st = stages[idx - 1], stages[idx]
        m1, m2 = prev_st.phys_chips[0] // 8, cur_st.phys_chips[0] // 8
        all_same = all(c // 8 == m1 for c in prev_st.phys_chips) and all(c // 8 == m1 for c in cur_st.phys_chips)
        inter_rack = (total_chips > 264) and ((m1 // 32) != (m2 // 32))
        ho_width = head_hidden if (head_hidden is not None and cur_st.is_head) else hidden
        cur_st.handoff_from_prev = handoff_cycles(ho_width, mcfg, all_same, len(cur_st.phys_chips), inter_rack=inter_rack)
        # Preserve local chip 0 (Dragonfly hub to sibling nodes) as rank 0 on multi-chip ep/cp/dp stages;
        # align entry gateway only on 1D explicit TP stages and LM head.
        if m1 != m2 and N > 1 and cur_st.ep == 1 and cur_st.cp == 1 and cur_st.dp == 1 and cur_st.tp <= 8:
            if total_chips <= 264:
                p = (m2 - m1 - 1) % N
                if p < N - 1 and p < 32:
                    p2 = N - 2 - p
                    entry_chip = 8 * m2 + p2 // 4
                    sub_lim = len(cur_st.phys_chips) if cur_st.ep == 1 else cur_st.tp
                    if entry_chip in cur_st.phys_chips[:sub_lim] and cur_st.phys_chips[0] != entry_chip:
                        pos = cur_st.phys_chips.index(entry_chip)
                        cur_st.phys_chips[0], cur_st.phys_chips[pos] = cur_st.phys_chips[pos], cur_st.phys_chips[0]
            elif (m1 // 32) == (m2 // 32):
                gbase = 32 * (m1 // 32)
                ng = min(32, N - gbase)
                lm1, lm2 = m1 - gbase, m2 - gbase
                p = (lm2 - lm1 - 1) % ng
                if p < ng - 1 and p < 32:
                    p2 = ng - 2 - p
                    entry_chip = 8 * m2 + p2 // 4
                    if entry_chip in cur_st.phys_chips and cur_st.phys_chips[0] != entry_chip:
                        pos = cur_st.phys_chips.index(entry_chip)
                        cur_st.phys_chips[0], cur_st.phys_chips[pos] = cur_st.phys_chips[pos], cur_st.phys_chips[0]

    # Verify invariants
    seen = set()
    for st in stages:
        for c in st.phys_chips:
            assert 0 <= c < total_chips, f"chip {c} out of range"
            assert c not in seen, f"duplicate chip {c}"
            seen.add(c)
        if st.mode == "explicit":
            if st.tp <= 8:
                if st.chips_used <= 8:
                    nodes = {c // 8 for c in st.phys_chips}
                    assert len(nodes) == 1, f"stage <=8 chips split across nodes: {st.phys_chips}"
                else:
                    n_tp_grp = st.dp * st.ep * st.cp
                    for gi in range(n_tp_grp):
                        sub = st.phys_chips[gi * st.tp : (gi + 1) * st.tp]
                        assert len(sub) == st.tp and len({c // 8 for c in sub}) == 1, (
                            f"TP subgroup {gi} split across nodes: {sub}"
                        )
            else:
                if st.is_head:
                    nodes = sorted({c // 8 for c in st.phys_chips})
                    exp_nodes = (st.tp + 7) // 8
                    assert len(st.phys_chips) == st.tp and len(nodes) == exp_nodes, (
                        f"cross-node explicit head stage must occupy {exp_nodes} contiguous nodes: {st.phys_chips}"
                    )
                else:
                    assert st.tp % 8 == 0, f"cross-node explicit tp > 8 must be multiple of 8, got {st.tp}"
                    n_tp_grp = st.dp * st.ep * st.cp
                    nodes_per_tp = st.tp // 8
                    for gi in range(n_tp_grp):
                        sub = st.phys_chips[gi * st.tp : (gi + 1) * st.tp]
                        nodes = sorted({c // 8 for c in sub})
                        assert len(sub) == st.tp and len(nodes) == nodes_per_tp, (
                            f"cross-node TP subgroup {gi} must occupy {nodes_per_tp} full nodes: {sub}"
                        )
    return total_chips


def solve_dp(model_layers: WorkloadProvider, cost_cache, profile="ref", objective="latency", max_chips=4096,
             slots=256, state_slots=4, rows=1, groups=1, window=0, parallel="auto",
             tp_max=8, weight_banks="auto", vocab_argmax=False, dp_replicate=False, ep_max=0,
             cp_max=0, dp_max=1, topology_path=None, stage_max_chips=0, excluded_stages=()):
    """Search a provider's chain and return modeled candidates, pending realization."""
    t_start = time.time()
    excluded_stages = frozenset(excluded_stages)
    mcfg = machine.load(profile)
    if mcfg.planes_per_hemisphere < 2 or not machine.supports_placement(mcfg.slices_per_hemisphere):
        raise ValueError(f"profile {profile} is below supported compiler floor")
    if int(tp_max) == 0:
        tp_max = min(32, max_chips)
    topo_obj = load_topology(topology_path) if topology_path else None
    if topo_obj is not None:
        max_chips = min(max_chips, int(topo_obj["chips"]))

    vl = mcfg.vlanes
    cp_req = 1
    while (slots + cp_req - 1) // cp_req > vl:
        cp_req *= 2
    if cp_max and cp_max > 0:
        if cp_max < cp_req:
            raise ValueError(f"slots={slots} > VL={vl} requires cp >= {cp_req}, got cp_max={cp_max}")
        cp_cap = cp_max
    else:
        cp_cap = max(cp_req, 8 if "cp" in parallel else 1)

    dp_cap = dp_max if (dp_max and dp_max > 1) else (rows if (rows > 1 and ("dp" in parallel.split("+") or "dp-attn" in parallel)) else 1)

    pages = max(1, (slots + 15) // 16)
    wb_list = [1, 2] if str(weight_banks) == "auto" else [int(weight_banks)]
    L = model_layers.layers

    if parallel in ("pp", "tp+pp", "tp+pp+dp", "moe-tp", "cp", "dp"):
        ep_cap = 1
    elif ep_max and ep_max > 0:
        ep_cap = min(ep_max, max_chips, model_layers.experts) if (model_layers.is_moe_model and model_layers.experts > 1) else 1
    else:
        ep_cap = min(max_chips, model_layers.experts) if (model_layers.is_moe_model and model_layers.experts > 1) else 1

    # Gather valid (ep, tp, cp, dp, template) configs per layer type (single stage <= stage_max_chips)
    stage_max_chips = min(max_chips, int(stage_max_chips) if stage_max_chips and int(stage_max_chips) > 0 else 512)
    cfg_by_type = {
        lt: model_layers.valid_layer_configs(
            lt, tp_max=tp_max, ep_max=ep_cap, max_chips=stage_max_chips, parallel=parallel,
            profile=profile, weight_banks=max(wb_list),
            cp_max=cp_cap, dp_max=dp_cap, rows=rows, slots=slots, cp_min=cp_req,
        )
        for lt in model_layers.unique_types
    }
    all_cfgs = sorted(
        {cfg for cfgs in cfg_by_type.values() for cfg in cfgs},
        key=lambda t: (t[0] * t[1] * t[2] * t[3], t[3], t[2], t[1], t[0], t[4]),
    )
    head_cands = model_layers.valid_head_chips(stage_max_chips, mcfg.vlanes, parallel=parallel, tp_max=tp_max)

    # 1. Populate cost cache (layers & heads in parallel)
    layer_tasks = []
    for wb in wb_list:
        for lt in model_layers.unique_types:
            for (ep, tp, cp, dp, tpl) in cfg_by_type[lt]:
                layer_tasks.append((lt, ep, tp, cp, dp, tpl, wb))
    head_tasks = [(hc, wb) for wb in wb_list for hc in head_cands]

    layer_costs = {}
    head_costs = {}
    workers = (
        min(4, max(2, (os.cpu_count() or 4) // 32))
        if (model_layers.is_moe_model and model_layers.experts >= 128)
        else min(8, max(1, (os.cpu_count() or 4) // 2))
    )
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs_l = {
            ex.submit(
                cost_cache.price_layer, model_layers, lt, tp, wb, profile,
                rows, pages, slots, state_slots, groups, window, 1,
                ep=ep, cp=cp, dp=dp, template=tpl,
            ): (lt, ep, tp, cp, dp, tpl, wb)
            for (lt, ep, tp, cp, dp, tpl, wb) in layer_tasks
        }
        futs_h = {
            ex.submit(
                cost_cache.price_head, model_layers, hc, wb, profile,
                rows, groups, 1, vocab_argmax,
            ): (hc, wb)
            for (hc, wb) in head_tasks
        }
        for f, k in futs_l.items():
            layer_costs[k] = f.result()
        for f, k in futs_h.items():
            head_costs[k] = f.result()

    # Prefix counts per layer type for O(1) slice range lookup
    pref = {lt: [0] * (L + 1) for lt in model_layers.unique_types}
    for i, lt in enumerate(model_layers.layer_types):
        for t_ in model_layers.unique_types:
            pref[t_][i + 1] = pref[t_][i] + (1 if t_ == lt else 0)

    def counts_between(a, b):
        return {lt: pref[lt][b] - pref[lt][a] for lt in model_layers.unique_types if pref[lt][b] > pref[lt][a]}

    # 2. Precompute valid layer intervals [a, b) for each (ep, tp, cp, dp, tpl, wb)
    # Scheduler::receive/storePlanes distributes vector chunks across 4-slice quads
    # rather than piling all chunks onto a single slice (recv_quads = 9 on ref).
    recv_quads = max(1, (mcfg.slices_per_hemisphere // 4) - 2)
    handoff_chunks = ((model_layers.handoff_width + mcfg.vlanes - 1) // mcfg.vlanes) * rows
    recv_b1_per_slice = (handoff_chunks + recv_quads - 1) // recv_quads
    transitions_by_wb = {}
    for wb in wb_list:
        trans = [[] for _ in range(L + 1)]  # trans[a] = [(b, ep, tp, cp, dp, tpl, cyc, stats), ...]
        for a in range(L):
            for (ep, tp, cp, dp, tpl) in all_cfgs:
                if any(
                    pref[lt][a + 1] > pref[lt][a] and (
                        (lt, ep, tp, cp, dp, tpl, wb) not in layer_costs
                        or not layer_costs[(lt, ep, tp, cp, dp, tpl, wb)].feasible
                    )
                    for lt in model_layers.unique_types
                ):
                    continue
                for b in range(a + 1, L + 1):
                    cnts = counts_between(a, b)
                    if not all(
                        (lt, ep, tp, cp, dp, tpl, wb) in layer_costs and layer_costs[(lt, ep, tp, cp, dp, tpl, wb)].feasible
                        for lt in cnts
                    ):
                        break
                    ok, st = stage_fits(
                        cnts, tp, wb, layer_costs,
                        force_cutter=(parallel == "pp" and cp == 1 and dp == 1), ep=ep,
                        receive_b1_words=0 if a == 0 else recv_b1_per_slice,
                        cp=cp, dp=dp, template=tpl,
                    )
                    if not ok:
                        # Singleton stage_fits checks receive_b1_words, whereas >=2-layer stages
                        # use max(transient_b1_words) <= 0.94 * b1_cap (nonmonotone boundary).
                        if b == a + 1 and st.get("receive_b1"):
                            continue
                        break
                    cyc = stage_cycles(cnts, tp, wb, layer_costs, ep=ep, cp=cp, dp=dp, template=tpl)
                    trans[a].append((b, ep, tp, cp, dp, tpl, cyc, st))
        transitions_by_wb[wb] = trans

    # 3. Chain DP for each weight_banks setting and plan_kind -> candidate full solutions (with head).
    # Mirror map_physical_chips._assign(respect_racks) with two regimes when max_chips > 264:
    #   respect_racks=False: raw packing only, accepting final raw total <= min(max_chips, 264).
    #   respect_racks=True:  rack-padded packing, accepting final raw total > 264 and phys total <= max_chips.
    @dataclass(frozen=True)
    class _RackPrefix(ChainPrefix):
        raw_chips: int = 0
        entry_node: int = 0

    def _rack_append_step(used_chips, add_chips):
        if used_chips == 0:
            cur_node, used_in_node = 0, 0
        else:
            cur_node, used_in_node = used_chips // 8, used_chips % 8
        if add_chips <= 8:
            if used_in_node + add_chips > 8:
                cur_node += 1
                used_in_node = 0
            return 8 * cur_node + used_in_node + add_chips, cur_node
        if used_in_node > 0:
            cur_node += 1
        need_nodes = (add_chips + 7) // 8
        if add_chips <= 256 and (cur_node // 32) != ((cur_node + need_nodes - 1) // 32):
            cur_node = ((cur_node // 32) + 1) * 32
        return 8 * cur_node + add_chips, cur_node

    regimes = (False, True) if max_chips > 264 else (False,)
    plan_kinds = ["cutter"] if (parallel == "pp" and cp_cap == 1 and dp_cap == 1) else ["explicit", "cutter"]
    candidates = []  # list of dicts: chips, latency, bottleneck, throughput, wb, stages_list

    for wb in wb_list:
        trans = transitions_by_wb[wb]
        for plan_kind in plan_kinds:
            if plan_kind == 'cutter' and stage_key(first_layer=0, end_layer=L, mode='cutter',
                    weight_banks=wb, shared_head=True) in excluded_stages:
                continue
            feasible_heads = [
                head_costs[(hc, wb)]
                for hc in head_cands
                if head_costs[(hc, wb)].feasible and (hc == 0 if plan_kind == "cutter" else hc > 0)
            ]
            if not feasible_heads:
                continue

            for respect_racks in regimes:
                dp = [{} for _ in range(L + 1)]
                dp[0][(0, False, None)] = [_RackPrefix(0, 0, 0, raw_chips=0, entry_node=0)]

                for a in range(L):
                    if not dp[a]:
                        continue
                    for prefix in (p for frontier in dp[a].values() for p in frontier):
                        c_used, lat_prev, bot_prev = prefix.chips, prefix.latency, prefix.bottleneck
                        for b, ep, tp, cp, dp_v, tpl, st_cyc, st_stats in trans[a]:
                            if plan_kind == "explicit":
                                if st_stats["mode"] != "explicit":
                                    continue
                                seg_mode = "explicit"
                            else:
                                if ep != 1 or tp != 1 or cp != 1 or dp_v != 1:
                                    continue
                                seg_mode = "cutter"
                            if stage_key(first_layer=a, end_layer=b, ep=ep, tp=tp, cp=cp, dp=dp_v,
                                         template=tpl, mode=seg_mode, weight_banks=wb) in excluded_stages:
                                continue
                            add_c = st_stats["chips"]
                            if add_c > max_chips:
                                continue
                            raw_next, raw_same = _append_chips(prefix.raw_chips, add_c)
                            raw_sat = min(raw_next, 265)
                            if respect_racks:
                                new_c, entry_node = _rack_append_step(c_used, add_c)
                                if new_c > max_chips:
                                    continue
                                same_node = bool(
                                    prefix.stage is not None
                                    and prefix.stage.chips_used <= 8
                                    and add_c <= 8
                                    and prefix.entry_node == entry_node
                                )
                                inter_rack = bool(
                                    prefix.stage is not None
                                    and (prefix.entry_node // 32) != (entry_node // 32)
                                )
                            else:
                                if raw_next > min(max_chips, 264):
                                    continue
                                new_c = raw_next
                                entry_node = (new_c - add_c) // 8
                                same_node = bool(
                                    raw_same and prefix.stage is not None and prefix.stage.chips_used <= 8
                                )
                                inter_rack = False
                            h_cyc = 0 if c_used == 0 else handoff_cycles(
                                model_layers.handoff_width, mcfg, same_node, add_c, inter_rack=inter_rack
                            )
                            new_lat = lat_prev + h_cyc + st_cyc
                            new_bot = max(bot_prev, st_cyc)
                            # Head fusion depends on the last interval and mesh; trailing >8-chip
                            # stages span multiple nodes (no same-node handoff). In the rack regime,
                            # raw_sat (<=264 exact, 265 saturated) and entry_rack distinguish rack crossings.
                            tail_single = (new_c % 8 != 0) and (add_c <= 8)
                            term_tag = (a, ep, tp, cp, dp_v, tpl) if b == L else None
                            if respect_racks:
                                key = (new_c, raw_sat, tail_single, entry_node // 32, term_tag)
                            else:
                                key = (new_c, tail_single, term_tag)
                            seg = StagePlanEntry(a, b, tp, add_c, seg_mode, wb, st_cyc, st_stats,
                                                 ep=ep, cp=cp, dp=dp_v, template=tpl)
                            insert_prefix(
                                dp[b], key,
                                _RackPrefix(new_c, new_lat, new_bot, seg, prefix,
                                            raw_chips=raw_sat, entry_node=entry_node),
                                latency_only=(objective == 'latency'),
                            )

                # Finalize at L with LM head
                for prefix in (p for frontier in dp[L].values() for p in frontier):
                    c_used, lat_L, bot_L = prefix.chips, prefix.latency, prefix.bottleneck
                    last_seg = prefix.stage

                    # Reconstruct stage sequence up to L
                    def reconstruct():
                        seq = []
                        current = prefix
                        while current.previous is not None:
                            seq.append(dataclasses.replace(current.stage))
                            current = current.previous
                        seq.reverse()
                        return seq

                    # Option A: dedicated LM head stage
                    for hc in feasible_heads:
                        if stage_key(first_layer=L, end_layer=L, tp=max(1, hc.chips),
                                     mode='cutter' if hc.chips == 0 else 'explicit',
                                     weight_banks=wb, is_head=True) in excluded_stages:
                            continue
                        h_chips = hc.actual_chips
                        raw_tot, raw_same = _append_chips(prefix.raw_chips, h_chips)
                        if respect_racks:
                            if raw_tot <= 264:
                                continue
                            tot_c, h_entry = _rack_append_step(c_used, h_chips)
                            if tot_c > max_chips:
                                continue
                            same_node = bool(
                                last_seg is not None and last_seg.chips_used <= 8
                                and h_chips <= 8 and prefix.entry_node == h_entry
                            )
                            inter_rack = bool(
                                last_seg is not None and (prefix.entry_node // 32) != (h_entry // 32)
                            )
                        else:
                            if raw_tot > min(max_chips, 264):
                                continue
                            tot_c = raw_tot
                            same_node = bool(raw_same and last_seg is not None and last_seg.chips_used <= 8)
                            inter_rack = False
                        ho = handoff_cycles(
                            model_layers.head_handoff_width, mcfg, same_node, h_chips, inter_rack=inter_rack
                        )
                        tot_lat = lat_L + ho + hc.cycles
                        tot_bot = max(bot_L, hc.cycles)
                        seq = reconstruct() + [
                            StagePlanEntry(
                                L, L, max(1, hc.chips), h_chips,
                                "cutter" if hc.chips == 0 else "explicit",
                                wb, hc.cycles,
                                {"chips": h_chips, "b0_used": 0, "b1_used": 0, "text_blocks": hc.text_blocks},
                                is_head=True,
                            )
                        ]
                        candidates.append({
                            "wb": wb, "chips": tot_c, "latency": tot_lat, "bottleneck": tot_bot, "stages": seq,
                        })

                    # Option B: shared head on last layer stage (when all fit together cleanly)
                    if (
                        last_seg is not None and last_seg.mode == "explicit"
                        and last_seg.ep == 1 and last_seg.cp == 1 and last_seg.dp == 1
                    ):
                        if respect_racks and prefix.raw_chips <= 264:
                            continue
                        if not respect_racks and prefix.raw_chips > min(max_chips, 264):
                            continue
                        shared_hc = head_costs.get((last_seg.tp, wb))
                        if shared_hc and shared_hc.feasible:
                            cnts_last = counts_between(last_seg.first_layer, last_seg.end_layer)
                            ok, st_shared = stage_fits(
                                cnts_last, last_seg.tp, wb, layer_costs, head_cost=shared_hc, ep=last_seg.ep
                            )
                            if ok:
                                new_last_cyc = stage_cycles(
                                    cnts_last, last_seg.tp, wb, layer_costs, head_cost=shared_hc, ep=last_seg.ep
                                )
                                seq = reconstruct()
                                seq[-1].cycles = new_last_cyc
                                seq[-1].stats = st_shared
                                seq[-1].shared_head = True
                                if stage_key(first_layer=last_seg.first_layer, end_layer=last_seg.end_layer,
                                        tp=last_seg.tp, ep=last_seg.ep, cp=last_seg.cp, dp=last_seg.dp,
                                        template=last_seg.template, mode=last_seg.mode, weight_banks=wb,
                                        shared_head=True) in excluded_stages:
                                    continue
                                tot_lat = lat_L - last_seg.cycles + new_last_cyc
                                tot_bot = max(s.cycles for s in seq)
                                candidates.append({
                                    "wb": wb, "chips": c_used, "latency": tot_lat, "bottleneck": tot_bot, "stages": seq,
                                })

    if not candidates:
        raise NoFeasiblePlacement(
            f"tspc.search: no feasible placement for {model_layers.model_dir} "
            f"(layers={L}, profile={profile}, max_chips={max_chips}, parallel={parallel}, weight_banks={weight_banks})"
        )

    # Map physical chips and finalize exact cycle accounting for all Pareto/best candidates
    for cand in candidates:
        phys_total = map_physical_chips(
            cand["stages"], model_layers.handoff_width, mcfg, head_hidden=model_layers.head_handoff_width,
            topology=topo_obj,
        )
        cand["chips"] = phys_total
    candidates = [c for c in candidates if c["chips"] <= max_chips]
    if not candidates:
        raise NoFeasiblePlacement(
            f"tspc.search: no feasible placement for {model_layers.model_dir} "
            f"(layers={L}, profile={profile}, max_chips={max_chips}, parallel={parallel}, weight_banks={weight_banks})"
        )
    for cand in candidates:
        phys_total = cand["chips"]
        dp_mult = (max_chips // phys_total) if (dp_replicate and objective == "throughput") else 1
        max_intra_dp = max([1] + [s.dp for s in cand["stages"] if not s.is_head])
        max_cp = max([1] + [s.cp for s in cand["stages"] if not s.is_head])
        any_dp_attn = any(s.template == "dp_attn" for s in cand["stages"])
        tot_slots = slots * max_intra_dp * dp_mult
        ctx_len = window * 16 if window > 0 else slots
        cand["dp_replicas"] = dp_mult
        cand["capacity"] = {
            "slots": tot_slots,
            "per_replica_slots": slots,
            "context": ctx_len,
            "slots_x_context": f"{tot_slots}x{ctx_len}",
            "total_kv_entries": tot_slots * ctx_len,
            "cp": max_cp,
            "dp": max_intra_dp,
            "dp_replicas": dp_mult,
            "dp_attn": any_dp_attn,
        }
        cand["tok_per_mcyc_single"] = round(rows * 1e6 / max(1, cand["bottleneck"]), 3)
        cand["tok_per_mcyc"] = round(dp_mult * rows * 1e6 / max(1, cand["bottleneck"]), 3)
        cand['_throughput'] = Fraction(dp_mult * rows) / Fraction(str(max(1, cand['bottleneck'])))
        cand["latency"] = sum(s.cycles + s.handoff_from_prev for s in cand["stages"])

    # Compute Pareto frontier over (chips, objective)
    if objective == "latency":
        sorted_cands = sorted(candidates, key=lambda x: (x["chips"], x["latency"], x["bottleneck"]))
        pareto = []
        best_lat = 10**18
        for c in sorted_cands:
            if c["latency"] < best_lat:
                pareto.append(c)
                best_lat = c["latency"]
        best = min(pareto, key=lambda x: (x["latency"], x["chips"]))
    else:
        pareto = throughput_frontier(candidates)
        best = max(pareto, key=lambda x: (x['_throughput'], -x['latency'], -x['chips']))

    # Remap winning plan clean
    plan_spec = _build_plan_spec(best, profile, objective, rows, groups, model_layers)

    analysis = {
        "evidence": "estimated",
        "timing_domain": "modeled_device_with_c2c_handoffs",
        "throughput_assumptions": ["concurrent_pipeline_stages", "concurrent_dp_replicas"],
        "reference_cluster_execution": "serial_stages_and_replicas",
        "pareto_axes": (["chips", "modeled_latency"] if objective == "latency" else
                        ["chips", "exact_modeled_throughput", "modeled_latency"]),
        "model": os.path.basename(model_layers.model_dir.rstrip("/")),
        "layers": L,
        "layer_types": model_layers.unique_types,
        "profile": profile,
        "objective": objective,
        "parallel": parallel,
        "weight_banks": best["wb"],
        "slots": slots,
        "rows": rows,
        "groups": groups,
        "window": window,
        "max_chips": max_chips,
        "chips": best["chips"],
        "predicted_cycles": best["latency"],
        "bottleneck_cycles": best["bottleneck"],
        "tok_per_mcyc": best["tok_per_mcyc"],
        "tok_per_mcyc_single": best["tok_per_mcyc_single"],
        "dp_replicas": best["dp_replicas"],
        "capacity": best["capacity"],
        "cache_hits": cost_cache.hits,
        "cache_misses": cost_cache.misses,
        "search_s": round(time.time() - t_start, 3),
        "stages": [
            {
                "id": idx,
                "first_layer": st.first_layer,
                "end_layer": st.end_layer,
                "is_head": st.is_head,
                "shared_head": st.shared_head,
                "dp": st.dp,
                "ep": st.ep,
                "cp": st.cp,
                "tp": st.tp,
                "template": st.template,
                "chips_used": st.chips_used,
                "mode": st.mode,
                "phys_chips": st.phys_chips,
                "nodes": sorted({c // 8 for c in st.phys_chips}),
                "racks": sorted({c // 256 for c in st.phys_chips}),
                "stage_cycles": st.cycles,
                "handoff_cycles": st.handoff_from_prev,
                "stats": st.stats,
            }
            for idx, st in enumerate(best["stages"])
        ],
        "pareto": [
            {
                "chips": p["chips"],
                "wb": p["wb"],
                "latency_cycles": p["latency"],
                "bottleneck_cycles": p["bottleneck"],
                "tok_per_mcyc": p["tok_per_mcyc"],
                "dp_replicas": p["dp_replicas"],
                "capacity": p["capacity"],
                "stages": len(p["stages"]),
                "dps": sorted({s.dp for s in p["stages"]}),
                "eps": sorted({s.ep for s in p["stages"]}),
                "cps": sorted({s.cp for s in p["stages"]}),
                "tps": sorted({s.tp for s in p["stages"]}),
            }
            for p in pareto
        ],
    }
    return plan_spec, analysis


def _build_plan_spec(cand, profile, objective, rows, groups, model_layers):
    wb = cand["wb"]
    stages = cand["stages"]
    all_cutter = all(st.mode == "cutter" for st in stages)

    if all_cutter:
        out = {
            "version": 1,
            "profile": profile,
            "objective": objective,
            "rows": rows,
            "groups": groups,
            "weight_banks": wb,
            "budget": 1.0,
            "identity_order": False,
            "meshes": [{"name": "m0", "axes": [{"name": "tp", "size": 1}]}],
            "stages": [{"id": 0, "mesh": "m0", "mode": "cutter", "template": "identity"}],
        }
        if "capacity" in cand:
            out["capacity"] = cand["capacity"]
        return out

    meshes = []
    stage_specs = []
    for idx, st in enumerate(stages):
        mname = "m_head" if st.is_head else f"m{idx}"
        if st.dp > 1 or st.ep > 1 or st.cp > 1:
            axes = []
            if st.dp > 1:
                axes.append({"name": "dp", "size": st.dp})
            if st.ep > 1:
                axes.append({"name": "ep", "size": st.ep})
            if st.cp > 1:
                axes.append({"name": "cp", "size": st.cp})
            if st.tp > 1 or not axes:
                axes.append({"name": "tp", "size": st.tp})
        else:
            axes = [{"name": "tp", "size": len(st.phys_chips)}]
        meshes.append({
            "name": mname,
            "axes": axes,
            "chips": list(st.phys_chips),
        })
        so = {
            "id": idx,
            "mesh": mname,
            "mode": st.mode,
            "chips": list(st.phys_chips),
        }
        if st.ep > 1:
            so["ep"] = st.ep
        if st.is_head:
            so["template"] = "head"
        else:
            if st.template:
                so["template"] = st.template
            elif st.shared_head:
                so["template"] = "shared_head"
            so["first_layer"] = st.first_layer
            so["end_layer"] = st.end_layer
        stage_specs.append(so)

    out = {
        "version": 1,
        "profile": profile,
        "objective": objective,
        "rows": rows,
        "groups": groups,
        "budget": 1.0,
        "identity_order": False,
        "meshes": meshes,
        "stages": stage_specs,
    }
    if wb != 1:
        out["weight_banks"] = wb
    if "capacity" in cand:
        out["capacity"] = cand["capacity"]
    return out


def format_explain(analysis, pp_analysis=None):
    cap = analysis.get("capacity", {})
    default_sx = f"{analysis['slots']}x{analysis['slots']}"
    cap_str = (
        f"capacity={cap.get('slots_x_context', default_sx)} "
        f"(cp={cap.get('cp', 1)}, dp={cap.get('dp', 1)}, dp_rep={cap.get('dp_replicas', analysis['dp_replicas'])}, "
        f"dp_attn={cap.get('dp_attn', False)})"
    )
    lines = [
        f"=== tspc placement plan: {analysis['model']} ({analysis['layers']}L, profile={analysis['profile']}) ===",
        f"objective={analysis['objective']}  parallel={analysis['parallel']}  weight_banks={analysis['weight_banks']}  "
        f"chips={analysis['chips']}  predicted_cycles={analysis['predicted_cycles']}  "
        f"bottleneck={analysis['bottleneck_cycles']}  tok/Mcyc={analysis['tok_per_mcyc']} "
        f"(dp={analysis['dp_replicas']})  {cap_str}  search={analysis['search_s']}s "
        f"(cache hits={analysis['cache_hits']} misses={analysis['cache_misses']})",
        f"{'st':>2}  {'span':<12}  {'mode':<8}  {'dp':>2}  {'ep':>3}  {'cp':>2}  {'tp':>2}  {'tpl':<8}  {'nodes':<8}  {'chips':<18}  {'b0%':>5}  {'b1%':>5}  {'txt%':>5}  {'ho':>6}  {'cyc':>7}",
    ]
    for st in analysis["stages"]:
        span = "LM_HEAD" if st["is_head"] else f"L{st['first_layer']}..{st['end_layer'] - 1}"
        if st.get("shared_head"):
            span += "+HEAD"
        ch = st["phys_chips"]
        ch_str = f"[{ch[0]}..{ch[-1]}]" if len(ch) > 2 else str(ch)
        nd_str = ",".join(map(str, st["nodes"]))
        s = st["stats"]
        tpl = "head" if st["is_head"] else (st.get("template") or ("shared" if st.get("shared_head") else "-"))
        lines.append(
            f"{st['id']:>2}  {span:<12}  {st['mode']:<8}  {st.get('dp', 1):>2}  {st.get('ep', 1):>3}  "
            f"{st.get('cp', 1):>2}  {st['tp']:>2}  {tpl:<8}  {nd_str:<8}  {ch_str:<18}  "
            f"{str(s.get('b0_pct', '-')):>5}  {str(s.get('b1_pct', '-')):>5}  {str(s.get('text_pct', '-')):>5}  "
            f"{st['handoff_cycles']:>6}  {st['stage_cycles']:>7}"
        )
    if pp_analysis is not None:
        spd = pp_analysis["predicted_cycles"] / max(1, analysis["predicted_cycles"])
        lines.append(
            f"--- vs PP-only: pp_chips={pp_analysis['chips']} pp_cycles={pp_analysis['predicted_cycles']} -> "
            f"auto_chips={analysis['chips']} auto_cycles={analysis['predicted_cycles']} ({spd:.2f}x faster)"
        )
    return "\n".join(lines)


def format_pareto(analysis):
    lines = [
        f"=== Pareto frontier ({analysis['model']}, {analysis['profile']}, obj={analysis['objective']}) ===",
        f"{'chips':>5}  {'wb':>2}  {'stages':>6}  {'dps':<10}  {'eps':<12}  {'cps':<10}  {'tps':<12}  {'slots_x_ctx':<12}  {'latency_cyc':>11}  {'bottleneck':>10}  {'tok/Mcyc':>10}",
    ]
    for p in analysis["pareto"]:
        cap = p.get("capacity", {})
        lines.append(
            f"{p['chips']:>5}  {p['wb']:>2}  {p['stages']:>6}  {str(p.get('dps', [1])):<10}  "
            f"{str(p.get('eps', [1])):<12}  {str(p.get('cps', [1])):<10}  {str(p['tps']):<12}  "
            f"{cap.get('slots_x_context', '-'):<12}  {p['latency_cycles']:>11}  {p['bottleneck_cycles']:>10}  {p['tok_per_mcyc']:>10}"
        )
    return "\n".join(lines)


def verify_plan_cost_only(model_layers, plan_obj, tspc_opt, tspc_sched, rows=1, slots=256, state_slots=4,
                          window=0, groups=1, canonical_tp=1, vocab_argmax=False, max_chips=4096, topology_path=None):
    """Compile the full model under `plan_obj` with tspc-opt + tspc-sched --cost-only and return realized stats."""
    profile = plan_obj["profile"]
    wb = plan_obj.get("weight_banks", 1)
    pages = max(1, (slots + 15) // 16)
    l0 = model_layers.make_full_l0(rows, pages, slots, state_slots, vocab_argmax=vocab_argmax)
    with tempfile.TemporaryDirectory(prefix="tspc_full_") as td:
        l0_path = os.path.join(td, "full.l0.mlir")
        l1_path = os.path.join(td, "full.l1.mlir")
        plan_path = os.path.join(td, "plan.json")
        open(l0_path, "w").write(l0)
        json.dump(plan_obj, open(plan_path, "w"), indent=2)

        t0 = time.time()
        opt_cmd = [
            tspc_opt, f"--tspc-machine={profile}",
            f"--tspc-partition=plan={plan_path} machine={profile}",
            f"--tspc-lower-general=machine={profile} canonical-tp={canonical_tp}"
            + (f" window={window}" if window else ""),
            "--mlir-print-op-generic", l0_path,
        ]
        po = subprocess.run(opt_cmd, capture_output=True, text=True)
        if po.returncode != 0:
            raise RuntimeError(f"tspc-opt failed:\n{_short_err(po.stderr)}")
        open(l1_path, "w").write(po.stdout)
        t_opt = time.time() - t0

        t1 = time.time()
        sched_cmd = [
            tspc_sched, "--system", "--cost-only", l1_path,
            f"--machine={profile}", f"--weight-banks={wb}", f"--groups={groups}",
            f"--max-chips={max_chips}", f"--plan={plan_path}",
        ]
        if topology_path:
            sched_cmd.append(f"--topology={topology_path}")
        ps = subprocess.run(sched_cmd, capture_output=True, text=True)
        if ps.returncode != 0:
            raise RuntimeError(f"tspc-sched --cost-only failed:\n{_short_err(ps.stderr)}")
        t_sched = time.time() - t1
        cost = json.loads(ps.stdout)
        cost["compile_seconds"] = {"opt": round(t_opt, 2), "sched": round(t_sched, 2)}
        return cost
