"""Admission, overlap proof, hard-constraint, and resource-budget legality checks."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .contracts import (
    CandidateEvaluation,
    ServiceRequirements,
    StageSpec,
    _digest,
    record_evidence_domain,
)


def _sig_key(sig: dict) -> tuple:
    return (str(sig["name"]), tuple(int(d) for d in sig["shape"]), str(sig["dtype"]))


def _strict_bool(value) -> bool:
    if type(value) is not bool:
        raise ValueError(f"expected bool, got {type(value).__name__}")
    return value


def _strict_int(value, *, min_value: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"expected int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"expected int >= {min_value}, got {value}")
    return value


def _validate_scenario_names(raw) -> list[str]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("scenario_names must be a non-empty sequence of strings")
    names: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if type(item) is not str or not item:
            raise ValueError(f"invalid scenario name: {item!r}")
        if item in seen:
            raise ValueError(f"duplicate scenario name: {item!r}")
        seen.add(item)
        names.append(item)
    return names


def _envelope_digest_payload(env: dict) -> dict:
    credits_raw = env["credits"]
    if not isinstance(credits_raw, dict):
        raise ValueError("envelope credits must be a dict")
    credits = {k: _strict_int(v, min_value=0) for k, v in credits_raw.items()}
    payload = {
        "program_identity": env["program_identity"],
        "target_sha256": env["target_sha256"],
        "scheduler_policy": env["scheduler_policy"],
        "credits": credits,
        "transfer_modes": list(env["transfer_modes"]),
        "variant_combination": list(env["variant_combination"]),
        "population": env["population"],
        "single_pass_cycles": _strict_int(env["single_pass_cycles"], min_value=1),
        "initiation_interval": _strict_int(env["initiation_interval"], min_value=1),
        "initiation_interval_proved": _strict_bool(env["initiation_interval_proved"]),
    }
    if "scenario_names" in env:
        names = _validate_scenario_names(env["scenario_names"])
        payload["scenario_names"] = names
    return payload


def _proved_min_ii(stages: Iterable[StageSpec], chips: int) -> tuple[float, float, float]:
    """Lower bounds on the initiation interval: `(named resources, physical chips, serial total)`.

    Distinct resource names do not make distinct chips, so the chip bound holds
    whatever the stages are called: their chip-time must fit in `II * chips`, and
    stages each needing more than half of the chips cannot run side by side.
    """
    by_resource: dict[str, float] = defaultdict(float)
    total = chip_time = exclusive = 0.0
    for s in stages:
        dur = float(s.duration)
        by_resource[s.resource] += dur
        total += dur
        chip_time += dur * s.chips
        if 2 * s.chips > chips:
            exclusive += dur
    if not by_resource:
        return total, total, total
    return max(by_resource.values()), max(chip_time / chips, exclusive), total


def _unbound_evidence(candidate: CandidateEvaluation) -> list[str]:
    """Claims of `candidate` that differ from the measured record it carries."""
    record = candidate.raw_record
    if record is None:
        return []
    config = record.get("config") or {}
    claims = [
        ("evidence_domain", candidate.evidence_domain, record_evidence_domain(record)),
        ("attained_level", candidate.attained_level, record.get("level")),
        ("deployment", candidate.deployment_id, record.get("deployment")),
        ("source", candidate.source, record.get("source")),
        ("machine", candidate.machine, record.get("machine")),
        ("ranks", candidate.ranks, config.get("ranks", 1)),
        ("policy", candidate.policy, config.get("policy", "device-resident")),
    ]
    if "profile" in record:
        claims.append(("profile", candidate.profile, record.get("profile")))
    if "route" in record:
        claims.append(("route", candidate.route, record.get("route")))
    if "stages" in config:
        claims.append(("pp_stages", candidate.pp_stages, config.get("stages")))
    bad = [name for name, claimed, measured in claims if claimed != measured]
    if "requires" in record:
        raw_req = record.get("requires")
        if not isinstance(raw_req, (list, tuple)) or any(type(f) is not str for f in raw_req):
            bad.append("requires")
        elif not set(raw_req) <= set(candidate.requires):
            bad.append("requires")
    if "input_signatures" in record:
        raw_sigs = record.get("input_signatures")
        if not isinstance(raw_sigs, (list, tuple)):
            bad.append("input_signatures")
        else:
            try:
                if {_sig_key(s) for s in raw_sigs} != {_sig_key(s) for s in candidate.input_signatures}:
                    bad.append("input_signatures")
            except (KeyError, TypeError, ValueError):
                bad.append("input_signatures")
    digest = record.get("measurement")
    if (digest is None and record.get("level") == "E3") or candidate.measurement not in (None, digest):
        bad.append("measurement")

    # One record measures one pass of one scenario, so it can only attest that cost.
    # Reject duplicate scenario entries and mismatched identity/config on component records.
    records: dict[str, object] = {}
    for idx, r in enumerate((record, *candidate.component_raw_records)):
        if idx > 0:
            r_cfg = r.get("config") or {}
            if (
                record_evidence_domain(r) != candidate.evidence_domain
                or r.get("level") != candidate.attained_level
                or r.get("source") != candidate.source
                or r.get("machine") != candidate.machine
                or ("deployment" in r and r.get("deployment") != candidate.deployment_id)
                or ("profile" in r and r.get("profile") != candidate.profile)
                or ("route" in r and r.get("route") != candidate.route)
                or ("ranks" in r_cfg and r_cfg.get("ranks") != candidate.ranks)
                or ("stages" in r_cfg and r_cfg.get("stages") != candidate.pp_stages)
                or ("policy" in r_cfg and r_cfg.get("policy") != candidate.policy)
            ):
                bad.append("component_identity")
            if "requires" in r:
                raw_req = r.get("requires")
                if not isinstance(raw_req, (list, tuple)) or not set(raw_req) <= set(candidate.requires):
                    bad.append("requires")
            if "input_signatures" in r:
                try:
                    if {_sig_key(s) for s in r["input_signatures"]} != {_sig_key(s) for s in candidate.input_signatures}:
                        bad.append("input_signatures")
                except (KeyError, TypeError, ValueError):
                    bad.append("input_signatures")
            if r.get("level") == "E3" and r.get("measurement") is None:
                bad.append("measurement")
        sc_name = str(r.get("scenario", "default"))
        if sc_name in records:
            bad.append("duplicate_scenario_record")
            continue
        records[sc_name] = r.get("cycles")
    if set(candidate.scenario_costs) - set(records):
        bad.append("scenario")
    costs = [
        (records[name], cost)
        for name, sc in candidate.scenario_costs.items()
        if name in records
        for cost in (
            sc.single_pass_duration,
            sc.prefill_duration,
            sc.decode_step_duration,
            sum(s.duration for s in sc.stages) if sc.stages else None,
            sum(s.duration for s in candidate.stages) if candidate.stages and not sc.stages else None,
        )
    ]
    if any(cost is not None and cost != measured for measured, cost in costs):
        bad.append("cost")
    return [f"INTEGRITY_UNBOUND_EVIDENCE:{name}" for name in dict.fromkeys(bad)]


def _parallelism(candidate: CandidateEvaluation) -> int:
    return candidate.pp_stages * candidate.tp_per_stage * candidate.ep * candidate.cp * candidate.dp


def verify_candidate_legality(
    candidate: CandidateEvaluation,
    replicas: int,
    requirements: ServiceRequirements,
) -> list[str]:
    """Return all legality/admission/constraint violations for `(candidate, replicas)`."""
    reasons: list[str] = []
    caps = requirements.capabilities
    hard = requirements.hard
    domain = requirements.domain
    objs = requirements.objectives

    if type(replicas) is not int or replicas < 1:
        reasons.append("HIDDEN_RESOURCE_DEMAND:invalid_replica_count")
        return reasons

    # 1. Integrity & evidence verification
    raw_records = ([candidate.raw_record] if candidate.raw_record is not None else []) + list(
        candidate.component_raw_records
    )
    for raw_rec in raw_records:
        if "measurement" in raw_rec:
            row = dict(raw_rec)
            meas = row.pop("measurement")
            if meas != _digest(row):
                reasons.append("INTEGRITY_TAMPERED_MEASUREMENT")
                break
    roles = candidate.components or (candidate,)
    reasons.extend(dict.fromkeys(reason for role in roles for reason in _unbound_evidence(role)))
    if candidate.overlap_double_counted:
        reasons.append("DOUBLE_COUNTED_OVERLAP")
    if candidate.evidence_domain == "ISS" and candidate.hardware_claim:
        reasons.append("INTEGRITY_ISS_HARDWARE_CLAIM")
    if domain.require_calibrated_hardware and candidate.evidence_domain != "hardware":
        reasons.append("UNSUPPORTED_EVIDENCE:uncalibrated_for_hardware_claim")
    envelopes = ([candidate.envelope] if candidate.envelope is not None else []) + list(
        candidate.component_envelopes
    )
    tampered_env = False
    malformed_env = False
    unproved_env = False
    for env in envelopes:
        if not isinstance(env, dict):
            malformed_env = True
            continue
        if "envelope_digest" in env:
            try:
                if env.get("envelope_digest") != _digest(_envelope_digest_payload(env)):
                    tampered_env = True
            except (KeyError, TypeError, ValueError):
                malformed_env = True
        try:
            policy = env.get("scheduler_policy")
            if type(policy) is not str or not policy:
                malformed_env = True
                continue
            sp_cyc = _strict_int(env.get("single_pass_cycles"), min_value=1)
            ii_cyc = _strict_int(env.get("initiation_interval"), min_value=1)
            ii_proved = _strict_bool(env.get("initiation_interval_proved"))
            credits_raw = env.get("credits")
            if not isinstance(credits_raw, dict):
                malformed_env = True
                continue
            credit_vals = [_strict_int(v, min_value=0) for v in credits_raw.values()]
            if ii_cyc > sp_cyc:
                unproved_env = True
            if ii_proved:
                if policy == "serial" or not credit_vals or min(credit_vals) < 2:
                    unproved_env = True
            else:
                if ii_cyc != sp_cyc:
                    unproved_env = True
            if policy == "pipelined" and (not ii_proved or not credit_vals or min(credit_vals) < 2):
                unproved_env = True
        except (TypeError, ValueError):
            malformed_env = True
    if tampered_env:
        reasons.append("INTEGRITY_TAMPERED_ENVELOPE")
    if malformed_env:
        reasons.append("INTEGRITY_MALFORMED_ENVELOPE")
    if unproved_env:
        reasons.append("IMPOSSIBLE_OVERLAP:unproved_envelope")

    # 2. Target profile, machine, features, policy & signatures
    if candidate.profile != caps.profile or candidate.machine != caps.machine:
        reasons.append("UNSUPPORTED_CAPABILITY:profile_or_machine_mismatch")
    missing_features = sorted(set(candidate.requires) - set(caps.features))
    if missing_features:
        reasons.append("UNSUPPORTED_CAPABILITY:missing_features:" + ",".join(missing_features))
    if candidate.policy != caps.transfer_policy:
        reasons.append("UNSUPPORTED_CAPABILITY:transfer_policy_mismatch")
    if caps.input_signatures:
        if not candidate.input_signatures:
            reasons.append("UNSUPPORTED_INPUT_SIGNATURE:missing_candidate_signatures")
        else:
            cap_sigs = {_sig_key(s) for s in caps.input_signatures}
            cand_sigs = {_sig_key(s) for s in candidate.input_signatures}
            if not cand_sigs <= cap_sigs:
                reasons.append("UNSUPPORTED_INPUT_SIGNATURE:exceeds_runtime_capabilities")
    if hard.required_input_signatures:
        req_sigs = {_sig_key(s) for s in hard.required_input_signatures}
        cand_sigs = {_sig_key(s) for s in candidate.input_signatures}
        if not req_sigs <= cand_sigs:
            reasons.append("HARD_CONSTRAINT_VIOLATION:required_input_signatures")

    # 3. Hard constraints & search domain
    pin_checks = (
        ("profile", hard.profile, candidate.profile),
        ("machine", hard.machine, candidate.machine),
        ("policy", hard.policy, candidate.policy),
        ("route", hard.route, candidate.route),
        ("precision_recipe", hard.precision_recipe, candidate.precision_recipe),
        ("ranks", hard.ranks, candidate.total_chips_per_replica),
        ("pp_stages", hard.pp_stages, candidate.pp_stages),
        ("role_mode", hard.role_mode, candidate.role),
        ("replicas", hard.replicas, replicas),
    )
    for field_name, pinned, actual in pin_checks:
        if pinned is not None and actual != pinned:
            reasons.append(f"HARD_CONSTRAINT_VIOLATION:{field_name}")
    for axis in ("tp_per_stage", "ep", "cp", "dp"):
        pinned = getattr(hard, axis)
        if pinned is not None and any(getattr(role, axis) != pinned for role in roles):
            reasons.append(f"HARD_CONSTRAINT_VIOLATION:{axis}")

    if domain.allowed_role_modes and candidate.role not in domain.allowed_role_modes:
        reasons.append("SEARCH_DOMAIN_EXCLUDED:role_mode")
    if domain.allowed_policies and candidate.policy not in domain.allowed_policies:
        reasons.append("SEARCH_DOMAIN_EXCLUDED:policy")
    if domain.allowed_routes and candidate.route not in domain.allowed_routes:
        reasons.append("SEARCH_DOMAIN_EXCLUDED:route")
    if domain.max_replicas is not None and replicas > domain.max_replicas:
        reasons.append("SEARCH_DOMAIN_EXCLUDED:max_replicas")

    # 4. Disaggregated state transfer / conversion check
    if candidate.role == "disaggregated":
        if candidate.prefill_ranks < 1 or candidate.decode_ranks < 1:
            reasons.append("HIDDEN_RESOURCE_DEMAND:missing_disaggregated_role_ranks")
        if not caps.supports_disaggregated_kv_transfer and candidate.state_conversion_cost is None:
            reasons.append("UNSUPPORTED_STATE_TRANSFER:disaggregated_kv_not_supported_or_priced")
        has_bw = caps.kv_transfer_bw_bytes_per_unit is not None and caps.kv_transfer_bw_bytes_per_unit > 0
        if candidate.kv_transfer_duration is None and not has_bw:
            has_scenario_kv = any(sc.kv_transfer_bytes > 0 for sc in candidate.scenario_costs.values())
            has_arrival_kv = any(
                ev.kv_bytes_per_token > 0 and ev.prompt_tokens > 0 for ev in requirements.arrivals
            )
            if has_scenario_kv or has_arrival_kv:
                reasons.append("HIDDEN_RESOURCE_DEMAND:unpriced_kv_transfer")

    # 5. Overlap & concurrency proof from physical reservations
    claims_overlap = bool(candidate.overlap or candidate.max_inflight > 1)
    if claims_overlap:
        if not caps.overlap or caps.active_class == "serial":
            reasons.append("IMPOSSIBLE_OVERLAP:runtime_overlap_disabled")
        if candidate.max_inflight < 2 or caps.max_inflight < 2:
            reasons.append("IMPOSSIBLE_OVERLAP:insufficient_max_inflight")
        if candidate.max_inflight > caps.max_inflight:
            reasons.append("IMPOSSIBLE_OVERLAP:max_inflight_exceeds_runtime")
        if candidate.buffer_versions < 2 or caps.buffer_versions < 2 or candidate.buffer_versions > caps.buffer_versions:
            reasons.append("IMPOSSIBLE_OVERLAP:insufficient_buffer_versions")
        stage_lists = [candidate.stages] if candidate.stages else []
        for sc in candidate.scenario_costs.values():
            if sc.stages:
                stage_lists.append(sc.stages)
        if not stage_lists or not all(any(s.chips for s in st_list) for st_list in stage_lists):
            reasons.append("IMPOSSIBLE_OVERLAP:unproved_stage_resources")
        for st_list in stage_lists:
            min_ii, chip_ii, total = _proved_min_ii(st_list, candidate.total_chips_per_replica)
            # Without a declared interval, replay issues as fast as the named resources allow.
            claimed_ii = min_ii if candidate.initiation_interval is None else float(candidate.initiation_interval)
            if claimed_ii < chip_ii - 1e-9:
                reasons.append("IMPOSSIBLE_OVERLAP:chip_time_exceeds_replica_capacity")
            if min_ii >= total - 1e-9:
                reasons.append("IMPOSSIBLE_OVERLAP:shared_resource_serialization")
            if candidate.initiation_interval is not None and float(candidate.initiation_interval) < min_ii - 1e-9:
                reasons.append("IMPOSSIBLE_OVERLAP:initiation_interval_below_resource_bound")

    # 6. Physical chip, parallelism, stage chips, SRAM, KV capacity, cost & scenario coverage checks
    if any(_parallelism(role) > role.total_chips_per_replica for role in roles):
        reasons.append("HIDDEN_RESOURCE_DEMAND:parallelism_exceeds_ranks")
    stage_lists_all = [candidate.stages] if candidate.stages else []
    for sc in candidate.scenario_costs.values():
        if sc.stages:
            stage_lists_all.append(sc.stages)
    if any(s.chips > candidate.total_chips_per_replica for st_list in stage_lists_all for s in st_list):
        reasons.append("HIDDEN_RESOURCE_DEMAND:stage_chips_exceed_ranks")

    total_chips = replicas * candidate.total_chips_per_replica
    if total_chips > caps.available_chips:
        reasons.append("HIDDEN_RESOURCE_DEMAND:chip_budget_exceeded")
    if hard.max_chips is not None and total_chips > hard.max_chips:
        reasons.append("HIDDEN_RESOURCE_DEMAND:hard_max_chips_exceeded")
    if (caps.sram_bytes_per_chip is not None or hard.max_sram_bytes_per_chip is not None) and candidate.peak_sram_bytes <= 0:
        reasons.append("HIDDEN_RESOURCE_DEMAND:missing_peak_sram_bytes")
    if caps.sram_bytes_per_chip is not None and candidate.peak_sram_bytes > caps.sram_bytes_per_chip:
        reasons.append("HIDDEN_RESOURCE_DEMAND:sram_exceeds_chip_capacity")
    if hard.max_sram_bytes_per_chip is not None and candidate.peak_sram_bytes > hard.max_sram_bytes_per_chip:
        reasons.append("HIDDEN_RESOURCE_DEMAND:sram_exceeds_hard_limit")
    if objs.max_budget_cost is not None and (total_chips * caps.cost_per_chip_unit) > float(objs.max_budget_cost) + 1e-12:
        reasons.append("HIDDEN_RESOURCE_DEMAND:cost_budget_exceeded")

    runtime_kv_cap = (
        caps.kv_slots_per_chip * candidate.total_chips_per_replica
        if caps.kv_slots_per_chip is not None
        else None
    )
    if candidate.kv_slots_capacity is not None and candidate.kv_slots_capacity <= 0:
        reasons.append("HIDDEN_RESOURCE_DEMAND:invalid_kv_slots_capacity")
    if candidate.kv_slots_capacity is not None and runtime_kv_cap is not None:
        if candidate.kv_slots_capacity > runtime_kv_cap:
            reasons.append("HIDDEN_RESOURCE_DEMAND:kv_slots_exceed_runtime_capacity")
    kv_bounds = [b for b in (candidate.kv_slots_capacity, runtime_kv_cap) if b is not None]
    effective_kv_cap = min(kv_bounds) if kv_bounds else None
    if hard.min_kv_slots_per_replica is not None:
        if effective_kv_cap is None or effective_kv_cap < hard.min_kv_slots_per_replica:
            reasons.append("HARD_CONSTRAINT_VIOLATION:min_kv_slots_per_replica")
    if effective_kv_cap is not None:
        max_req_tokens = max(ev.prompt_tokens + ev.output_tokens for ev in requirements.arrivals)
        if max_req_tokens > effective_kv_cap:
            reasons.append("HIDDEN_RESOURCE_DEMAND:request_exceeds_replica_kv_slots")

    needed_scenarios = {ev.scenario for ev in requirements.arrivals}
    missing_scen = sorted(needed_scenarios - set(candidate.scenario_costs))
    if missing_scen:
        reasons.append("MISSING_SCENARIO_COST:" + ",".join(missing_scen))

    return reasons
