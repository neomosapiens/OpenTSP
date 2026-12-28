"""External configuration planner, Pareto frontier, paired block bootstrap, calibration & legacy compat."""

from __future__ import annotations

from math import ceil
import random
from typing import Callable

from .admission import verify_candidate_legality
from .contracts import (
    CalibrationReport,
    CandidateEvaluation,
    RecommendationReport,
    ReplayReport,
    ScenarioCost,
    ServiceRequirements,
    _digest,
    _is_finite_num,
    _is_int,
)
from .replay import simulate_service


EVIDENCE_RANK = {"E0": 0, "E1": 1, "E2": 2, "E3": 3}
EVIDENCE_DOMAIN_RANK = {"analytical": 0, "planned": 1, "scheduled": 2, "ISS": 3, "hardware": 4}


def _merge_signatures(pf_sigs, dc_sigs) -> tuple[dict, ...]:
    if not pf_sigs or not dc_sigs:
        return ()
    seen: set[tuple] = set()
    merged: list[dict] = []
    for sig in (*pf_sigs, *dc_sigs):
        key = (str(sig["name"]), tuple(int(d) for d in sig["shape"]), str(sig["dtype"]))
        if key not in seen:
            seen.add(key)
            merged.append(dict(sig))
    return tuple(merged)


def _pair_disaggregated(catalog: list[CandidateEvaluation]) -> list[CandidateEvaluation]:
    prefills = [c for c in catalog if c.role == "prefill"]
    decodes = [c for c in catalog if c.role == "decode"]
    paired: list[CandidateEvaluation] = []
    for pf in prefills:
        for dc in decodes:
            if pf.profile != dc.profile or pf.machine != dc.machine or pf.source != dc.source:
                continue
            common_sc = set(pf.scenario_costs) & set(dc.scenario_costs)
            sc_map = {}
            for s_name in common_sc:
                ps = pf.scenario_costs[s_name]
                ds = dc.scenario_costs[s_name]
                sc_map[s_name] = ScenarioCost(
                    scenario=s_name,
                    prefill_duration=ps.prefill_duration if ps.prefill_duration is not None else ps.single_pass_duration,
                    decode_step_duration=ds.decode_step_duration if ds.decode_step_duration is not None else ds.single_pass_duration,
                    kv_transfer_bytes=ps.kv_transfer_bytes or ds.kv_transfer_bytes,
                    prefix_cached_speedup=ps.prefix_cached_speedup,
                    variant_id=f"{ps.variant_id}+{ds.variant_id}",
                )
            weak_lvl = min((pf.attained_level, dc.attained_level), key=lambda lv: EVIDENCE_RANK[lv])
            weak_dom = min((pf.evidence_domain, dc.evidence_domain), key=lambda d: EVIDENCE_DOMAIN_RANK[d])
            precision_recipe = (
                pf.precision_recipe if pf.precision_recipe == dc.precision_recipe else f"{pf.precision_recipe}+{dc.precision_recipe}"
            )
            policy = pf.policy if pf.policy == dc.policy else f"{pf.policy}+{dc.policy}"
            route = pf.route if pf.route == dc.route else f"{pf.route}+{dc.route}"
            ii_vals = [v for v in (pf.initiation_interval, dc.initiation_interval) if v is not None]
            kv_vals = [v for v in (pf.kv_slots_capacity, dc.kv_slots_capacity) if v is not None]
            raw_recs = tuple(
                r for r in (pf.raw_record, dc.raw_record, *pf.component_raw_records, *dc.component_raw_records) if r is not None
            )
            envs = tuple(
                e for e in (pf.envelope, dc.envelope, *pf.component_envelopes, *dc.component_envelopes) if e is not None
            )
            paired.append(
                CandidateEvaluation(
                    deployment_id=f"{pf.deployment_id}+{dc.deployment_id}",
                    source=pf.source,
                    machine=pf.machine,
                    profile=pf.profile,
                    attained_level=weak_lvl,
                    evidence_domain=weak_dom,
                    hardware_claim=(bool(pf.hardware_claim or dc.hardware_claim) if weak_dom != "ISS" else False),
                    role="disaggregated",
                    ranks=pf.ranks + dc.ranks,
                    pp_stages=pf.pp_stages + dc.pp_stages,
                    tp_per_stage=max(pf.tp_per_stage, dc.tp_per_stage),
                    ep=max(pf.ep, dc.ep),
                    cp=max(pf.cp, dc.cp),
                    dp=max(pf.dp, dc.dp),
                    policy=policy,
                    route=route,
                    precision_recipe=precision_recipe,
                    requires=tuple(sorted(set(pf.requires) | set(dc.requires))),
                    input_signatures=_merge_signatures(pf.input_signatures, dc.input_signatures),
                    scenario_costs=sc_map,
                    overlap=pf.overlap and dc.overlap,
                    max_inflight=min(pf.max_inflight, dc.max_inflight),
                    buffer_versions=min(pf.buffer_versions, dc.buffer_versions),
                    initiation_interval=(max(ii_vals) if ii_vals else None),
                    overlap_double_counted=bool(pf.overlap_double_counted or dc.overlap_double_counted),
                    peak_sram_bytes=max(pf.peak_sram_bytes, dc.peak_sram_bytes),
                    kv_slots_capacity=(min(kv_vals) if kv_vals else None),
                    prefill_ranks=pf.ranks,
                    decode_ranks=dc.ranks,
                    kv_transfer_duration=pf.kv_transfer_duration if pf.kv_transfer_duration is not None else dc.kv_transfer_duration,
                    state_conversion_cost=pf.state_conversion_cost if pf.state_conversion_cost is not None else dc.state_conversion_cost,
                    component_raw_records=raw_recs,
                    component_envelopes=envs,
                    components=(pf, dc),
                )
            )
    return paired


def _dominates(a: ReplayReport, b: ReplayReport) -> bool:
    va = (a.misses, a.p99_completion, a.chips, -a.qualifying_arrivals_per_chip_window_unit)
    vb = (b.misses, b.p99_completion, b.chips, -b.qualifying_arrivals_per_chip_window_unit)
    return all(x <= y for x, y in zip(va, vb)) and any(x < y for x, y in zip(va, vb))


def _paired_block_bootstrap(
    report: ReplayReport,
    requirements: ServiceRequirements,
    *,
    seed: int = 20261216,
) -> dict[str, object]:
    n = report.total_arrivals
    replicates = max(1, requirements.domain.bootstrap_replicates)
    objs = requirements.objectives
    per_req_pass = []
    for i, ev in enumerate(requirements.arrivals):
        cancelled = ev.cancel_at is not None and (ev.arrival_time + report.completion_latencies[i]) > ev.cancel_at
        failed = bool(ev.inject_failure) or cancelled
        timed_out = (
            objs.window_end_policy == "timeout"
            and objs.window_duration is not None
            and (ev.arrival_time + report.completion_latencies[i]) > objs.window_duration
        )
        ok = (not failed) and (not timed_out)
        if ok and objs.ttft_limit is not None and report.ttft_observations[i] > objs.ttft_limit:
            ok = False
        if ok and objs.completion_limit is not None and report.completion_latencies[i] > objs.completion_limit:
            ok = False
        if (
            ok
            and objs.itl_limit is not None
            and i < len(report.per_request_max_gap)
            and report.per_request_max_gap[i] is not None
            and report.per_request_max_gap[i] > objs.itl_limit
        ):
            ok = False
        per_req_pass.append(1 if ok else 0)

    # Preserve session/trace correlation using contiguous or session-grouped blocks.
    blocks: dict[str, list[int]] = {}
    block_size = max(1, min(4, n // 4 if n >= 8 else n))
    for i, ev in enumerate(requirements.arrivals):
        bkey = f"sess:{ev.session_id}" if ev.session_id else f"blk:{i // block_size}"
        blocks.setdefault(bkey, []).append(i)
    block_list = list(blocks.values())
    rng = random.Random(seed)
    boot_rates = []
    m_blocks = len(block_list)
    for _ in range(replicates):
        chosen = [block_list[rng.randrange(m_blocks)] for _ in range(m_blocks)]
        flat = [idx for blk in chosen for idx in blk]
        boot_rates.append(sum(per_req_pass[j] for j in flat) / len(flat))
    boot_rates.sort()
    lo_idx = max(0, int(0.025 * len(boot_rates)))
    hi_idx = min(len(boot_rates) - 1, ceil(0.975 * len(boot_rates)) - 1)
    return {
        "replicates": replicates,
        "blocks": m_blocks,
        "seed": seed,
        "joint_success_rate_ci95": [boot_rates[lo_idx], boot_rates[hi_idx]],
    }


def configure(
    catalog: list[CandidateEvaluation],
    requirements: ServiceRequirements,
    *,
    evaluator: Callable[[CandidateEvaluation], CandidateEvaluation] | None = None,
) -> RecommendationReport:
    """Rank legal `(candidate, replicas)` deployments by exact discrete-event replay under hard pins & SLOs."""
    caps = requirements.capabilities
    hard = requirements.hard
    domain = requirements.domain
    objs = requirements.objectives

    expanded = list(catalog)
    if "disaggregated" in domain.allowed_role_modes:
        expanded.extend(_pair_disaggregated(expanded))

    if evaluator is not None:
        refined = []
        for c in expanded:
            if EVIDENCE_RANK[c.attained_level] < EVIDENCE_RANK["E2"]:
                refined.append(evaluator(c))
            else:
                refined.append(c)
        expanded = refined

    evaluated_pairs = 0
    legal_reports: list[ReplayReport] = []
    excluded: list[dict[str, object]] = []
    cand_map: dict[str, CandidateEvaluation] = {}

    max_rep_cap = domain.max_replicas if domain.max_replicas is not None else caps.available_chips
    for cand in expanded:
        chips_per = cand.total_chips_per_replica
        if hard.replicas is not None:
            rep_range = (hard.replicas,)
        else:
            max_r = min(len(requirements.arrivals), max_rep_cap, max(1, caps.available_chips // max(1, chips_per)))
            # Always try at least replica=1 so over-budget candidates appear in the excluded list.
            rep_range = tuple(range(1, max_r + 1))

        for rep in rep_range:
            if evaluated_pairs >= domain.max_candidates_evaluated:
                break
            evaluated_pairs += 1
            violations = verify_candidate_legality(cand, rep, requirements)
            if violations:
                excluded.append({"deployment_id": cand.deployment_id, "replicas": rep, "reasons": violations})
                continue
            sim = simulate_service(cand, rep, requirements)
            legal_reports.append(sim)
            cand_map[sim.key] = cand

    legal_reports.sort(
        key=lambda r: (
            0 if r.slo_met else 1,
            r.misses,
            r.p99_completion,
            r.p95_ttft if r.p95_ttft is not None else r.p99_completion,
            r.chips,
            -r.qualifying_arrivals_per_chip_window_unit,
            r.finish_time,
            r.deployment_id,
            r.replicas,
        )
    )

    pareto_reports = [
        c for i, c in enumerate(legal_reports) if not any(_dominates(o, c) for j, o in enumerate(legal_reports) if i != j)
    ]
    pareto_keys = [c.key for c in pareto_reports]

    compliant = [c for c in legal_reports if c.slo_met]
    if compliant:
        chosen = compliant[0]
        rec_dict = chosen.to_summary_dict()
        status = "recommended"
    elif not objs.reject_on_slo_miss and legal_reports:
        chosen = legal_reports[0]
        rec_dict = chosen.to_summary_dict()
        status = "recommended_unconstrained"
    else:
        chosen = None
        rec_dict = None
        status = "no_compliant_recommendation" if legal_reports else "no_eligible_candidates"

    # Retain sample of discarded / non-chosen candidates for calibration checks.
    calibration_sample = [
        c.to_summary_dict() for c in legal_reports if chosen is None or c.key != chosen.key
    ][: min(8, len(legal_reports))]

    if chosen is not None:
        uncertainty = _paired_block_bootstrap(chosen, requirements)
    elif legal_reports:
        uncertainty = _paired_block_bootstrap(legal_reports[0], requirements)
    else:
        uncertainty = {"replicates": 0, "blocks": 0, "joint_success_rate_ci95": [0.0, 0.0]}

    # Track weakest evidence level & domain
    active_set = [chosen] if chosen is not None else legal_reports
    if active_set:
        weakest_lvl = min((c.attained_level for c in active_set), key=lambda lv: EVIDENCE_RANK[lv])
        ev_domain = min((c.evidence_domain for c in active_set), key=lambda d: EVIDENCE_DOMAIN_RANK[d])
    else:
        weakest_lvl = "E0"
        ev_domain = "ISS"

    prov_reasons: list[str] = []
    if weakest_lvl != "E3":
        prov_reasons.append(f"weakest_evidence_level:{weakest_lvl}")
    if ev_domain != "hardware":
        prov_reasons.append(f"evidence_domain:{ev_domain}")
    if caps.calibrated_domain is not None:
        trace_scenarios = {a.scenario for a in requirements.arrivals}
        if not trace_scenarios <= set(caps.calibrated_domain):
            prov_reasons.append("outside_calibrated_domain")
    ci = uncertainty.get("joint_success_rate_ci95", [0.0, 0.0])
    if chosen is not None and ci[0] < float(objs.min_success_fraction):
        prov_reasons.append("uncertainty_ci_overlaps_slo_threshold")

    return RecommendationReport(
        version=2,
        status=status,
        provisional=bool(prov_reasons),
        provisional_reasons=tuple(prov_reasons),
        weakest_evidence_level=weakest_lvl,
        evidence_domain=ev_domain,
        capabilities_digest=caps.capabilities_digest,
        trace_digest=_digest([a.to_dict() for a in requirements.arrivals]),
        recommendation=rec_dict,
        candidates=legal_reports,
        pareto_keys=pareto_keys,
        excluded=excluded,
        calibration_sample=calibration_sample,
        uncertainty=uncertainty,
        assumptions=(
            f"unit={objs.unit}",
            f"clock_domain={objs.clock_domain}",
            f"active_class={caps.active_class}",
            f"link_slots={caps.link_slots}",
            f"window_end_policy={objs.window_end_policy}",
        ),
    )


def evaluate_held_out(
    report: RecommendationReport,
    *,
    observed_metrics: dict[str, dict[str, float | int | bool]],
) -> CalibrationReport:
    """Compare configurator predictions against observed held-out outcomes & compute regret."""
    pred_by_key = {c.key: c for c in report.candidates}
    if not pred_by_key or set(pred_by_key) - set(observed_metrics):
        raise ValueError("incomplete held-out observations for candidate catalog")
    # An unreported SLO outcome is unknown, so it must not count as compliant.
    for key, row in sorted(observed_metrics.items()):
        if type(row.get("slo_met")) is not bool:
            raise ValueError(f"held-out observation {key!r} needs a boolean slo_met")
        for metric_name in ("p99", "goodput"):
            val = row.get(metric_name)
            if not _is_finite_num(val) or val < 0:
                raise ValueError(f"held-out observation {key!r} needs a non-negative finite {metric_name}")
        for opt_name in ("misses", "utilization"):
            val = row.get(opt_name)
            if val is not None and (not _is_finite_num(val) or val < 0):
                raise ValueError(f"held-out observation {key!r} needs a non-negative finite {opt_name}")
        chips_val = row.get("chips")
        if chips_val is not None and (not _is_int(chips_val) or chips_val < 1):
            raise ValueError(f"held-out observation {key!r} needs a positive integer chips")

    keys = sorted(pred_by_key)
    reversals = [
        (a, b)
        for i, a in enumerate(keys)
        for b in keys[i + 1 :]
        if (pred_by_key[a].p99_completion - pred_by_key[b].p99_completion)
        * (float(observed_metrics[a]["p99"]) - float(observed_metrics[b]["p99"]))
        < 0
    ]

    tail_abs_errs = [abs(float(pred_by_key[k].p99_completion) - float(observed_metrics[k]["p99"])) for k in keys]
    tail_signed_errs = [float(pred_by_key[k].p99_completion) - float(observed_metrics[k]["p99"]) for k in keys]
    goodput_errs = [
        abs(float(pred_by_key[k].qualifying_arrivals_per_chip_window_unit) - float(observed_metrics[k]["goodput"]))
        for k in keys
    ]
    if all(observed_metrics[k].get("utilization") is not None for k in keys):
        util_errs = [
            abs(float(pred_by_key[k].chip_utilization) - float(observed_metrics[k]["utilization"]))
            for k in keys
        ]
        worst_util_err: float | None = max(util_errs)
    else:
        worst_util_err = None
    # Regression where observed is worse than predicted (observed > predicted for lower-is-better p99).
    regressions = [
        max(0.0, float(observed_metrics[k]["p99"]) - float(pred_by_key[k].p99_completion)) for k in keys
    ]
    worst_reg = max(regressions)

    obs_keys = sorted(observed_metrics)
    compliant_obs = [k for k in obs_keys if observed_metrics[k]["slo_met"]]
    if compliant_obs:
        best_obs_key = min(
            compliant_obs,
            key=lambda k: (
                float(observed_metrics[k].get("misses", 0)),
                float(observed_metrics[k]["p99"]),
                int(observed_metrics[k].get("chips", pred_by_key[k].chips if k in pred_by_key else 0)),
                -float(observed_metrics[k]["goodput"]),
            ),
        )
    else:
        best_obs_key = None

    rec_key = report.recommendation["key"] if report.recommendation else None
    regret: float | None = 0.0
    dominated = False
    rec_failed_slo = False
    if rec_key is not None:
        ro = observed_metrics[rec_key]
        rec_slo_ok = ro["slo_met"]
        rec_failed_slo = not rec_slo_ok
        if best_obs_key is None:
            regret = None
        else:
            bo = observed_metrics[best_obs_key]
            regret = max(0.0, float(ro["p99"]) - float(bo["p99"]))
            if best_obs_key != rec_key:
                if not rec_slo_ok:
                    dominated = True
                elif (
                    float(bo.get("misses", 0)) <= float(ro.get("misses", 0))
                    and float(bo["p99"]) <= float(ro["p99"])
                    and float(bo["goodput"]) >= float(ro["goodput"])
                    and (
                        float(bo.get("misses", 0)) < float(ro.get("misses", 0))
                        or float(bo["p99"]) < float(ro["p99"])
                        or float(bo["goodput"]) > float(ro["goodput"])
                    )
                ):
                    dominated = True
    elif best_obs_key is not None:
        regret = None
        dominated = True

    provisional_after = bool(
        report.provisional
        or bool(reversals)
        or dominated
        or rec_failed_slo
        or (regret is None)
        or (regret > 0.0)
        or (worst_reg > 0.0)
        or (worst_util_err is None)
    )
    return CalibrationReport(
        reversals=reversals,
        worst_tail_abs_error=max(tail_abs_errs),
        worst_signed_tail_error=max(tail_signed_errs, key=abs),
        worst_goodput_error=max(goodput_errs),
        worst_utilization_error=worst_util_err,
        worst_regression=worst_reg,
        measured_optimum_key=best_obs_key,
        recommended_key=rec_key,
        regret=regret,
        recommended_dominated=dominated,
        provisional_after_calibration=provisional_after,
    )


def _curve(records):
    table = {}
    for record in records:
        row = dict(record)
        if row.pop("measurement") != _digest(row):
            raise ValueError("changed evidence")
        if (
            row["version"] != 2
            or row["level"] != "E3"
            or row["evidence"] != "ISS"
            or row["config"]["state"]
            or row["config"]["policy"] != "device-resident"
            or type(row["cycles"]) is not int
            or row["cycles"] <= 0
            or _digest(row["envelope"]) != _digest(dict(group="synchronous", issue="serial", max_inflight=1))
        ):
            raise ValueError("requires measured serial stateless ISS costs")
        key = row["deployment"], row["scenario"]
        if key in table:
            raise ValueError("duplicate measurement")
        table[key] = row
    return table


def recommend(records, arrivals, *, chips, deadline_cycles):
    """Backward-compatible FIFO replay recommendation across replicated E3 ISS observations."""
    if any(type(n) is not int or n <= 0 for n in (chips, deadline_cycles)):
        raise ValueError("positive budget and deadline required")
    table = _curve(records)
    arrivals = list(arrivals)
    if not arrivals or not table or any(type(at) is not int or at < 0 for at, _ in arrivals):
        raise ValueError("empty or invalid trace")
    if any(b[0] < a[0] for a, b in zip(arrivals, arrivals[1:])):
        raise ValueError("arrivals must be ordered")
    if len({(v["source"], v["machine"]) for v in table.values()}) != 1:
        raise ValueError("source or target clock domain differs")
    scores = []
    for identity in sorted({k for k, _ in table}):
        rows = [table[identity, case] for _, case in arrivals]
        cost = rows[0]["config"]["ranks"]
        if type(cost) is not int or cost <= 0:
            raise ValueError("invalid rank count")
        for replicas in range(1, min(len(arrivals), chips // cost) + 1):
            free = [0] * replicas
            latencies = []
            for row, (at, _) in zip(rows, arrivals, strict=True):
                rank = min(range(replicas), key=free.__getitem__)
                free[rank] = max(at, free[rank]) + row["cycles"]
                latencies.append(free[rank] - at)
            scores.append(
                dict(
                    deployment=identity,
                    replicas=replicas,
                    chips=cost * replicas,
                    p99=sorted(latencies)[ceil(0.99 * len(latencies)) - 1],
                    misses=sum(t > deadline_cycles for t in latencies),
                    worst=max(latencies),
                    finish=max(free),
                )
            )
    if not scores:
        raise ValueError("no measured candidate fits")
    scores.sort(key=lambda r: (r["misses"], r["p99"], r["chips"], r["finish"]))
    return dict(
        version=2,
        provisional=True,
        unit="device cycles",
        trace=_digest(arrivals),
        recommendation=scores[0],
        candidates=scores,
    )


def validate(predictions, held_out):
    """Compare observed and predicted tails on the same held-out traffic."""
    if not predictions or predictions.keys() != held_out.keys():
        raise ValueError("incomplete held-out measurements")
    if any(type(x) is not int or x <= 0 for x in (*predictions.values(), *held_out.values())):
        raise ValueError("expected positive integer cycle counts")
    ids = sorted(predictions)
    reversals = [
        (a, b)
        for i, a in enumerate(ids)
        for b in ids[i + 1 :]
        if (predictions[a] - predictions[b]) * (held_out[a] - held_out[b]) < 0
    ]
    return dict(reversals=reversals, worst_error=max(abs(predictions[k] - held_out[k]) for k in ids))
