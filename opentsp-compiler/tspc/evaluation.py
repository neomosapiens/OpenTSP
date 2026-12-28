"""Independent analytical, planned, scheduled and observed evidence surfaces."""

from collections import Counter
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import math
from math import prod
from numbers import Real
from pathlib import Path

import numpy as np

from .contracts import decode, digest


_KNOWN_DRIVER_FEATURES = (
    "static-system",
    "quiescent-run",
    "private-iss-v1",
    "persistent-sram",
    "replace-objects",
    "observe-c2c",
)


def _strict_bool(value, label):
    if type(value) is not bool:
        raise ValueError(f"{label} must be a bool, got {type(value).__name__}")
    return value


def _strict_int(value, label, *, min_value=None):
    if type(value) is not int:
        raise ValueError(f"{label} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{label} must be >= {min_value}, got {value}")
    return value


def _strict_finite_real(value, label, *, positive=False, nonnegative=False):
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{label} must be a finite real number, got {type(value).__name__}")
    if not isinstance(value, (int, float, Real, Decimal, np.integer, np.floating)):
        raise ValueError(f"{label} must be a finite real number, got {type(value).__name__}")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{label} must be finite, got {value!r}")
    elif isinstance(value, (int, np.integer, Fraction)):
        pass
    else:
        try:
            as_float = float(value)
        except OverflowError as exc:
            raise ValueError(f"{label} overflows finite range") from exc
        if not math.isfinite(as_float):
            raise ValueError(f"{label} must be finite, got {value!r}")
    if positive and value <= 0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    if nonnegative and value < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return value


def _to_exact_fraction(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    if isinstance(value, Decimal):
        return Fraction(value)
    return Fraction(float(value))


def _canonical_number_token(value):
    """Exact string encoding for sealing numbers into scenario_pricing digests."""
    if isinstance(value, (int, np.integer)):
        return f"int:{int(value)}"
    if isinstance(value, Fraction):
        return f"frac:{value.numerator}/{value.denominator}"
    if isinstance(value, Decimal):
        return f"dec:{value}"
    return f"float:{float(value).hex()}"


def _parse_number_token(token):
    if type(token) is not str or ":" not in token:
        raise ValueError(f"invalid numeric token {token!r}")
    kind, body = token.split(":", 1)
    if kind == "int":
        return int(body)
    if kind == "frac":
        num, den = body.split("/", 1)
        return Fraction(int(num), int(den))
    if kind == "dec":
        val = Decimal(body)
        if not val.is_finite():
            raise ValueError(f"non-finite Decimal token {token!r}")
        return val
    if kind == "float":
        val = float.fromhex(body)
        if not math.isfinite(val):
            raise ValueError(f"non-finite float token {token!r}")
        return val
    raise ValueError(f"unknown numeric token kind {kind!r}")


def _roofline_cycles(elapsed_span, fl, by, peak_rate, peak_bw):
    """Exact unit-explicit roofline calculation without float underflow/roundoff."""
    span_f = Fraction(elapsed_span)
    rate_f = _to_exact_fraction(peak_rate)
    bw_f = _to_exact_fraction(peak_bw)
    comp_f = _to_exact_fraction(fl) * 1_000_000 / rate_f
    bw_cyc_f = _to_exact_fraction(by) * 1_000_000 / bw_f
    best = max(span_f, comp_f, bw_cyc_f)
    if best <= 0:
        raise ValueError("non-positive roofline cost")
    if best == span_f:
        return elapsed_span
    if best.denominator == 1:
        return int(best.numerator)
    try:
        as_float = float(best)
    except OverflowError as exc:
        raise ValueError("roofline cost overflows finite float64 range") from exc
    if not math.isfinite(as_float) or as_float <= 0 or Fraction(as_float) < span_f:
        raise ValueError("roofline cost cannot be represented as finite float64 >= elapsed span")
    return as_float


def _scenario_entry_meta(sc):
    if hasattr(sc, "to_dict") and callable(sc.to_dict):
        return sc.to_dict()
    if isinstance(sc, dict):
        return dict(sc)
    return {"name": sc.name}


def _check_resource_intervals(groups, transfers):
    """Reject duplicate group IDs and overlapping positive-duration uses of the same resource."""
    seen_group_ids = set()
    by_resource = {}
    for g in groups:
        if isinstance(g, dict):
            gid = _strict_int(g.get("group_id"), "group_costs.group_id", min_value=0)
            start = _strict_int(g.get("start_cycles"), "group_costs.start_cycles", min_value=0)
            dur = _strict_int(g.get("duration_cycles"), "group_costs.duration_cycles", min_value=1)
            res = g.get("resources", ())
        else:
            gid = _strict_int(g.group_id, "group_cost.group_id", min_value=0)
            start = _strict_int(g.start_cycles, "group_cost.start_cycles", min_value=0)
            dur = _strict_int(g.duration_cycles, "group_cost.duration_cycles", min_value=1)
            res = g.resources
        if gid in seen_group_ids:
            raise ValueError(f"duplicate group_id {gid}")
        seen_group_ids.add(gid)
        if isinstance(res, (str, bytes)) or not hasattr(res, "__iter__"):
            raise ValueError("group_costs.resources must be a sequence of strings")
        res_list = list(res)
        for r in res_list:
            if type(r) is not str or not r:
                raise ValueError(f"invalid resource name {r!r}")
            by_resource.setdefault(r, []).append((start, start + dur, f"group:{gid}"))
    for t in transfers:
        if isinstance(t, dict):
            start = _strict_int(t.get("start_cycles"), "transfer_costs.start_cycles", min_value=0)
            dur = _strict_int(t.get("duration_cycles"), "transfer_costs.duration_cycles", min_value=0)
            edge = t.get("edge", "")
            if "bytes" in t:
                _strict_int(t["bytes"], "transfer_costs.bytes", min_value=0)
            if "hops" in t:
                _strict_int(t["hops"], "transfer_costs.hops", min_value=0)
            r = t.get("resource")
        else:
            start = _strict_int(t.start_cycles, "transfer_cost.start_cycles", min_value=0)
            dur = _strict_int(t.duration_cycles, "transfer_cost.duration_cycles", min_value=0)
            edge = t.edge
            _strict_int(t.bytes, "transfer_cost.bytes", min_value=0)
            _strict_int(t.hops, "transfer_cost.hops", min_value=0)
            r = t.resource
        if type(edge) is not str or not edge:
            raise ValueError(f"invalid transfer edge {edge!r}")
        if type(r) is not str or not r:
            raise ValueError(f"invalid transfer resource {r!r}")
        if dur > 0:
            by_resource.setdefault(r, []).append((start, start + dur, f"transfer:{edge}"))
    for r, intervals in by_resource.items():
        intervals.sort(key=lambda item: (item[0], item[1]))
        prev_end = -1
        prev_owner = None
        for start, end, owner in intervals:
            if start < prev_end:
                raise ValueError(f"overlapping uses of resource {r!r} between {prev_owner} and {owner}")
            prev_end = end
            prev_owner = owner


def _scenario_names(scenario_grid, *, allow_str=False):
    if isinstance(scenario_grid, (str, bytes)) or not hasattr(scenario_grid, "__iter__"):
        raise ValueError("scenario_grid must be a sequence of scenarios")
    names = []
    seen = set()
    for sc in scenario_grid:
        if allow_str and type(sc) is str:
            name = sc
        elif hasattr(sc, "name"):
            name = sc.name
        elif isinstance(sc, dict) and "name" in sc:
            name = sc["name"]
        else:
            raise ValueError(f"invalid scenario entry: {sc!r}")
        if type(name) is not str or not name:
            raise ValueError(f"scenario name must be a non-empty string, got {name!r}")
        if name in seen:
            raise ValueError(f"duplicate scenario name {name!r}")
        seen.add(name)
        names.append(name)
    if not names:
        raise ValueError("scenario_grid must not be empty")
    return tuple(names)


@dataclass(frozen=True)
class Scenario:
    name: str
    batch_rows: int = 1
    token_count: int = 1
    context_length: int = 1
    state_occupancy: int = 0
    distribution: str = "uniform"

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class EvaluationRequest:
    program_identity: str
    configuration: dict
    target_snapshot: str
    scenario_grid: list
    requested_level: str = "E2"
    objective: str = "latency"
    search_limits: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "program_identity": self.program_identity,
            "configuration": dict(self.configuration),
            "target_snapshot": self.target_snapshot,
            "scenario_grid": [s.to_dict() if hasattr(s, "to_dict") else dict(s) for s in self.scenario_grid],
            "requested_level": self.requested_level,
            "objective": self.objective,
            "search_limits": dict(self.search_limits),
        }


@dataclass(frozen=True)
class RankCost:
    rank: int
    compute_cycles: int
    sram_bytes: int
    transfer_bytes: int

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class GroupCost:
    group_id: int
    start_cycles: int
    duration_cycles: int
    resources: tuple = ()

    def to_dict(self):
        return {
            "group_id": self.group_id,
            "start_cycles": self.start_cycles,
            "duration_cycles": self.duration_cycles,
            "resources": list(self.resources),
        }


@dataclass(frozen=True)
class TransferCost:
    edge: str
    bytes: int
    hops: int
    start_cycles: int
    duration_cycles: int
    resource: str

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class VariantCost:
    variant_id: str
    rank_costs: list
    total_cycles: int
    peak_sram_bytes: int

    def to_dict(self):
        return {
            "variant_id": self.variant_id,
            "rank_costs": [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in self.rank_costs],
            "total_cycles": self.total_cycles,
            "peak_sram_bytes": self.peak_sram_bytes,
        }


def _envelope_digest_payload(env):
    payload = {
        "program_identity": env["program_identity"],
        "target_sha256": env["target_sha256"],
        "scheduler_policy": env["scheduler_policy"],
        "credits": dict(env["credits"]),
        "transfer_modes": list(env["transfer_modes"]),
        "variant_combination": list(env["variant_combination"]),
        "population": env["population"],
        "single_pass_cycles": _strict_int(env["single_pass_cycles"], "envelope.single_pass_cycles", min_value=1),
        "initiation_interval": _strict_int(env["initiation_interval"], "envelope.initiation_interval", min_value=1),
        "initiation_interval_proved": _strict_bool(
            env["initiation_interval_proved"], "envelope.initiation_interval_proved"
        ),
    }
    if env.get("scenario_names"):
        payload["scenario_names"] = list(env["scenario_names"])
    return payload


@dataclass(frozen=True)
class ExecutionEnvelope:
    program_identity: str
    target_sha256: str
    scheduler_policy: str
    credits: dict
    transfer_modes: tuple
    variant_combination: tuple
    population: str
    single_pass_cycles: int
    initiation_interval: int
    initiation_interval_proved: bool
    envelope_digest: str
    scenario_names: tuple = ()

    def to_dict(self):
        out = {
            "program_identity": self.program_identity,
            "target_sha256": self.target_sha256,
            "scheduler_policy": self.scheduler_policy,
            "credits": dict(self.credits),
            "transfer_modes": list(self.transfer_modes),
            "variant_combination": list(self.variant_combination),
            "population": self.population,
            "single_pass_cycles": self.single_pass_cycles,
            "initiation_interval": self.initiation_interval,
            "initiation_interval_proved": self.initiation_interval_proved,
            "envelope_digest": self.envelope_digest,
        }
        if self.scenario_names:
            out["scenario_names"] = list(self.scenario_names)
        return out


@dataclass(frozen=True)
class Evaluation:
    program_identity: str
    target_sha256: str
    attained_level: str
    evidence_domain: str
    hardware_claim: bool
    scenario_costs: dict
    group_costs: list
    transfer_costs: list
    elapsed_span_cycles: int
    overlap_double_counted: bool
    envelope: ExecutionEnvelope
    deployment: str | None = None
    scenario_pricing: dict | None = None

    def to_dict(self):
        out = {
            "program_identity": self.program_identity,
            "target_sha256": self.target_sha256,
            "attained_level": self.attained_level,
            "evidence_domain": self.evidence_domain,
            "hardware_claim": self.hardware_claim,
            "scenario_costs": dict(self.scenario_costs),
            "group_costs": [g.to_dict() if hasattr(g, "to_dict") else dict(g) for g in self.group_costs],
            "transfer_costs": [t.to_dict() if hasattr(t, "to_dict") else dict(t) for t in self.transfer_costs],
            "elapsed_span_cycles": self.elapsed_span_cycles,
            "overlap_double_counted": self.overlap_double_counted,
            "envelope": self.envelope.to_dict(),
            "deployment": self.deployment,
        }
        if self.scenario_pricing is not None:
            out["scenario_pricing"] = dict(self.scenario_pricing)
        return out


def build_execution_envelope(
    *,
    program_identity,
    target_sha256,
    scheduler_policy,
    credits,
    transfer_modes,
    variant_combination,
    population,
    stage_durations,
    transfer_duration=0,
    independent_resources=False,
    max_inflight=1,
    claim_proved_overlap=None,
    scenario_names=None,
):
    if type(scheduler_policy) is not str or not scheduler_policy:
        raise ValueError("scheduler_policy must be a non-empty string")
    if not isinstance(credits, dict):
        raise ValueError("credits must be a dict")
    checked_credits = {
        k: _strict_int(v, f"credits[{k!r}]", min_value=0) for k, v in credits.items()
    }
    inflight = _strict_int(max_inflight, "max_inflight", min_value=1)
    xfer = _strict_int(transfer_duration, "transfer_duration", min_value=0)
    durations = [_strict_int(d, "stage_duration", min_value=1) for d in stage_durations]
    indep = _strict_bool(independent_resources, "independent_resources")
    if claim_proved_overlap is not None:
        _strict_bool(claim_proved_overlap, "claim_proved_overlap")
    min_credit = min(checked_credits.values(), default=0)
    proved = (
        indep
        and inflight >= 2
        and min_credit >= 2
        and scheduler_policy != "serial"
    )
    if claim_proved_overlap is True and not proved:
        raise ValueError(
            "cannot claim proved overlap without independent resources, max_inflight >= 2, and all buffer credits >= 2"
        )
    if any(d <= 0 for d in durations) or xfer < 0:
        raise ValueError("stage durations must be positive and transfer duration non-negative")
    if not durations and xfer == 0:
        raise ValueError("at least one positive stage or transfer duration is required")
    single_pass = sum(durations) + xfer
    ii = max([*durations, xfer]) if proved and durations else single_pass
    norm_scenarios = (
        _scenario_names(scenario_names, allow_str=True) if scenario_names is not None else ()
    )
    payload = {
        "program_identity": program_identity,
        "target_sha256": target_sha256,
        "scheduler_policy": scheduler_policy,
        "credits": checked_credits,
        "transfer_modes": tuple(transfer_modes),
        "variant_combination": tuple(variant_combination),
        "population": population,
        "single_pass_cycles": single_pass,
        "initiation_interval": ii,
        "initiation_interval_proved": proved,
        "scenario_names": norm_scenarios,
    }
    env_digest = digest(_envelope_digest_payload(payload))
    return ExecutionEnvelope(envelope_digest=env_digest, **payload)


def replay_envelope_arrivals(envelope, arrivals, *, deadline):
    next_free = 0
    responses = []
    met = 0
    for arrival in arrivals:
        a = int(arrival)
        start = max(a, next_free)
        finish = start + int(envelope.single_pass_cycles)
        response = finish - a
        responses.append(response)
        next_free = start + int(envelope.initiation_interval)
        if response <= deadline:
            met += 1
    return {"responses": responses, "meeting_deadline": met}


def _checked_record(deployment):
    """Validate a self-contained compiled deployment descriptor with zero launch side effects."""
    from . import machine
    from .deployment import _validate

    if deployment is None:
        raise ValueError("deployment required")
    payload = Path(deployment.path).read_bytes()
    if sha256(payload).hexdigest() != deployment.identity:
        raise ValueError("deployment changed")
    try:
        record = decode(payload)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid deployment descriptor: {exc}") from exc
    if not isinstance(record, dict) or digest(record) != deployment.identity:
        raise ValueError("deployment changed")
    try:
        profile = record["profile"]
        if type(profile) is not str or not profile:
            raise ValueError("invalid deployment profile")
        cfg = record["config"]
        if not isinstance(cfg, dict):
            raise ValueError("invalid deployment config")
        ranks = _strict_int(cfg["ranks"], "config.ranks", min_value=1)
        target = machine.load(profile)
        snapshot = {
            "version": 2,
            "profile": profile,
            "machine": target.sha256,
            "ranks": ranks,
            "features": list(_KNOWN_DRIVER_FEATURES),
            "latency": None,
        }
        _validate(record, snapshot)
    except ValueError:
        raise
    except (KeyError, IndexError, TypeError, AttributeError, OSError) as exc:
        raise ValueError(f"invalid deployment descriptor: {exc}") from exc

    if hasattr(deployment, "source"):
        if deployment.source is not None and deployment.source != record["source"]:
            raise ValueError("deployment source differs from descriptor")
    if hasattr(deployment, "plan"):
        if deployment.plan is not None and deployment.plan != digest(record["plan"]):
            raise ValueError("deployment plan differs from descriptor")
    if hasattr(deployment, "route"):
        if deployment.route is not None and deployment.route != record["route"]:
            raise ValueError("deployment route differs from descriptor")
    if hasattr(deployment, "cycles"):
        dep_cycles = deployment.cycles
        if type(dep_cycles) is not int or dep_cycles != record["cycles"]:
            raise ValueError("deployment cycles differ from descriptor")
    return record


def _launch_cost(record):
    """The one synchronous launch of a compiled program, on all its chips, with its calibrated length."""
    cycles = _strict_int(record["cycles"], "deployment.cycles", min_value=1)
    binding = record["binding"]
    if not isinstance(binding, list) or not binding:
        raise ValueError("deployment has no chip binding")
    chips = [_strict_int(chip, "deployment.binding[]", min_value=0) for chip in binding]
    if len(set(chips)) != len(chips):
        raise ValueError("deployment binding has duplicate chips")
    return GroupCost(0, 0, cycles, tuple(f"chip{chip}" for chip in chips))


def evaluate_request(  # Library API: the compiler itself does not consult these estimates.
    request,
    *,
    work_flops,
    required_bytes,
    peak_rate,
    peak_bw,
    group_costs=(),
    transfer_costs=(),
    evidence_domain="scheduled",
    deployment=None,
):
    """Estimate a request. Costs that the caller states stop at E1. Only a compiled `deployment` reaches E2, and
    then its own schedule supplies the costs."""
    if evidence_domain == "ISS":
        raise ValueError("evaluate_request computes analytical/scheduled estimates and cannot assert ISS execution")
    if evidence_domain not in ("scheduled", "analytical"):
        raise ValueError(f"unsupported evidence_domain {evidence_domain!r} for evaluate_request")
    if request.requested_level not in ("E0", "E1", "E2", "E3"):
        raise ValueError(f"invalid requested_level {request.requested_level!r}")
    if type(request.program_identity) is not str or not request.program_identity:
        raise ValueError("program_identity must be a non-empty string")
    if type(request.target_snapshot) is not str or not request.target_snapshot:
        raise ValueError("target_snapshot must be a non-empty string")
    scenario_names = _scenario_names(request.scenario_grid)
    if not isinstance(work_flops, dict) or not isinstance(required_bytes, dict):
        raise ValueError("work_flops and required_bytes must be dicts keyed by scenario name")
    if set(work_flops.keys()) != set(scenario_names):
        raise ValueError(
            f"work_flops keys {sorted(map(str, work_flops.keys()))} do not match requested scenarios {sorted(scenario_names)}"
        )
    if set(required_bytes.keys()) != set(scenario_names):
        raise ValueError(
            f"required_bytes keys {sorted(map(str, required_bytes.keys()))} do not match requested scenarios {sorted(scenario_names)}"
        )
    _strict_finite_real(peak_rate, "peak_rate", positive=True)
    _strict_finite_real(peak_bw, "peak_bw", positive=True)
    if isinstance(group_costs, (str, bytes)) or isinstance(transfer_costs, (str, bytes)):
        raise ValueError("group_costs and transfer_costs must be sequences")
    groups = list(group_costs)
    transfers = list(transfer_costs)
    dep_transport = None
    if deployment is not None:
        if evidence_domain != "scheduled" or groups or transfers:
            raise ValueError("a deployment supplies its own scheduled costs")
        record = _checked_record(deployment)
        if (request.program_identity, request.target_snapshot) != (record["source"], record["machine"]):
            raise ValueError("deployment was compiled from another program or for another machine")
        cfg = request.configuration if isinstance(request.configuration, dict) else {}
        if "profile" in cfg and cfg["profile"] != record["profile"]:
            raise ValueError("request profile disagrees with deployment profile")
        if "ranks" in cfg and cfg["ranks"] != record["config"]["ranks"]:
            raise ValueError("request ranks disagree with deployment ranks")
        if "stages" in cfg and cfg["stages"] != record["config"]["stages"]:
            raise ValueError("request stages disagree with deployment stages")
        if "binding" in cfg and list(cfg["binding"]) != list(record["binding"]):
            raise ValueError("request binding disagrees with deployment binding")
        if "policy" in cfg and cfg["policy"] != record["config"]["policy"]:
            raise ValueError("request policy disagrees with deployment policy")
        groups = [_launch_cost(record)]
        has_c2c = (
            record["config"]["ranks"] > 1
            or (isinstance(record.get("system"), dict) and int(record["system"].get("plane_hops", 0)) > 0)
            or (record.get("route") == "linked" and bool((record.get("plan") or {}).get("receives")))
        )
        dep_transport = ("c2c",) if has_c2c else ("local",)
    _check_resource_intervals(groups, transfers)
    attained_level = min(request.requested_level, "E1" if deployment is None else "E2")
    starts = [g.start_cycles for g in groups] + [t.start_cycles for t in transfers]
    ends = [g.start_cycles + g.duration_cycles for g in groups] + [
        t.start_cycles + t.duration_cycles for t in transfers
    ]
    elapsed_span = (max(ends) - min(starts)) if starts else 0
    scenario_entries = list(request.scenario_grid)
    scenario_costs = {}
    pricing_scenarios = {}
    for sc, name in zip(scenario_entries, scenario_names, strict=True):
        fl = work_flops[name]
        by = required_bytes[name]
        _strict_finite_real(fl, f"work_flops[{name!r}]", positive=True)
        _strict_finite_real(by, f"required_bytes[{name!r}]", positive=True)
        roofline_cycles = _roofline_cycles(elapsed_span, fl, by, peak_rate, peak_bw)
        scenario_costs[name] = roofline_cycles
        pricing_scenarios[name] = {
            "meta": _scenario_entry_meta(sc),
            "work_flops": _canonical_number_token(fl),
            "required_bytes": _canonical_number_token(by),
            "cost": _canonical_number_token(roofline_cycles),
        }
    pricing_payload = {
        "units": {"rate": "flops_per_s", "bw": "bytes_per_s", "cycles": "device_cycles"},
        "peak_rate": _canonical_number_token(peak_rate),
        "peak_bw": _canonical_number_token(peak_bw),
        "elapsed_span_cycles": elapsed_span,
        "scenarios": pricing_scenarios,
    }
    scenario_pricing = {**pricing_payload, "digest": digest(pricing_payload)}
    stage_durations = [g.duration_cycles for g in groups]
    transfer_dur = sum(t.duration_cycles for t in transfers)
    if not stage_durations and transfer_dur == 0:
        stage_durations = [max(1, elapsed_span)]
    env = build_execution_envelope(
        program_identity=request.program_identity,
        target_sha256=request.target_snapshot,
        scheduler_policy="interval",
        credits={"stages": len(stage_durations) or 1},
        transfer_modes=dep_transport if dep_transport is not None else (("c2c",) if transfers else ("local",)),
        variant_combination=("default",),
        population=str(request.configuration.get("profile", "default")),
        stage_durations=stage_durations,
        transfer_duration=transfer_dur,
        independent_resources=False,
        max_inflight=1,
        scenario_names=scenario_names,
    )
    return Evaluation(
        program_identity=request.program_identity,
        target_sha256=request.target_snapshot,
        attained_level=attained_level,
        evidence_domain=evidence_domain,
        hardware_claim=False,
        scenario_costs=scenario_costs,
        group_costs=groups,
        transfer_costs=transfers,
        elapsed_span_cycles=elapsed_span,
        overlap_double_counted=False,
        envelope=env,
        deployment=None if deployment is None else deployment.identity,
        scenario_pricing=scenario_pricing,
    )


def verify_evaluation_accounting(record, *, deployment=None, expected_scenarios=None, expected_request=None):
    """Check that a record's level, span and costs follow from the groups and transfers it lists.

    A record that names a compiled deployment, as level E2 must, is checked against that deployment.
    """
    if not isinstance(record, dict):
        raise ValueError("evaluation record must be a dict")
    if record.get("evidence_domain") == "ISS" and record.get("hardware_claim"):
        raise ValueError("ISS evidence cannot claim hardware verdict")
    level = record.get("attained_level")
    if level not in ("E0", "E1", "E2"):
        raise ValueError(f"an estimate cannot attain level {level!r}, only observe() records an execution")
    domain = record.get("evidence_domain")
    if domain not in ("analytical", "scheduled"):
        raise ValueError(f"invalid evidence_domain {domain!r} for estimate level {level!r}")
    hw_claim = record.get("hardware_claim", False)
    if _strict_bool(hw_claim, "hardware_claim"):
        raise ValueError("estimate cannot claim hardware verdict")
    groups = record.get("group_costs", [])
    transfers = record.get("transfer_costs", [])
    if not isinstance(groups, (list, tuple)) or not isinstance(transfers, (list, tuple)):
        raise ValueError("group_costs and transfer_costs must be sequences")
    if level == "E2" or record.get("deployment") is not None:
        if deployment is None or record.get("deployment") != deployment.identity:
            raise ValueError("level E2 requires the compiled deployment it was derived from")
        compiled = _checked_record(deployment)
        if (domain != "scheduled" or transfers
                or any(not isinstance(g, dict) for g in groups)
                or [dict(g) for g in groups] != [_launch_cost(compiled).to_dict()]
                or (record.get("program_identity"), record.get("target_sha256"))
                != (compiled["source"], compiled["machine"])):
            raise ValueError("the record differs from the schedule of its deployment")
    env = record.get("envelope")
    if not isinstance(env, dict):
        raise ValueError("evaluation record missing envelope")
    env_scenarios = None
    if "scenario_names" in env:
        raw_sn = env["scenario_names"]
        if not isinstance(raw_sn, (list, tuple)):
            raise ValueError("envelope.scenario_names must be a sequence of strings")
        env_scenarios = _scenario_names(raw_sn, allow_str=True)
    elif level == "E2":
        raise ValueError("level E2 evaluation record missing scenario_names in envelope")
    credits_map = env.get("credits")
    if not isinstance(credits_map, dict):
        raise ValueError("envelope.credits must be a dict")
    for ck, cv in credits_map.items():
        _strict_int(cv, f"envelope.credits[{ck!r}]", min_value=0)
    try:
        expected_digest = digest(_envelope_digest_payload(env))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid execution envelope: {exc}") from exc
    if env.get("envelope_digest") != expected_digest:
        raise ValueError("corrupt execution envelope digest")
    if "program_identity" in record and env.get("program_identity") != record.get("program_identity"):
        raise ValueError("envelope program_identity disagrees with record")
    if "target_sha256" in record and env.get("target_sha256") != record.get("target_sha256"):
        raise ValueError("envelope target_sha256 disagrees with record")
    policy = env.get("scheduler_policy")
    if type(policy) is not str or not policy:
        raise ValueError("envelope scheduler_policy must be a non-empty string")
    sp_cyc = _strict_int(env.get("single_pass_cycles"), "envelope.single_pass_cycles", min_value=1)
    ii_cyc = _strict_int(env.get("initiation_interval"), "envelope.initiation_interval", min_value=1)
    ii_proved = _strict_bool(env.get("initiation_interval_proved"), "envelope.initiation_interval_proved")
    min_credit = min(credits_map.values(), default=0)
    if ii_cyc > sp_cyc:
        raise ValueError("initiation interval exceeds single pass cycles")
    if ii_proved:
        if policy == "serial" or min_credit < 2:
            raise ValueError("unproved overlap initiation interval claim")
    else:
        if ii_cyc != sp_cyc:
            raise ValueError("unproved initiation interval must equal single pass cycles")
    if policy == "pipelined" and (not ii_proved or min_credit < 2):
        raise ValueError("pipelined scheduler policy requires proved initiation interval with all credits >= 2")
    if level == "E2" and ii_proved:
        raise ValueError("level E2 synchronous deployment cannot claim proved overlap")
    overlap = record.get("overlap_double_counted", False)
    if _strict_bool(overlap, "overlap_double_counted"):
        raise ValueError("overlap durations double-counted")
    starts, ends, durations = [], [], []
    for item in groups:
        if not isinstance(item, dict):
            raise ValueError("group_costs entries must be dicts")
        sc_start = _strict_int(item.get("start_cycles"), "group_costs.start_cycles", min_value=0)
        sc_dur = _strict_int(item.get("duration_cycles"), "group_costs.duration_cycles", min_value=1)
        starts.append(sc_start)
        ends.append(sc_start + sc_dur)
        durations.append(sc_dur)
    for item in transfers:
        if not isinstance(item, dict):
            raise ValueError("transfer_costs entries must be dicts")
        tr_start = _strict_int(item.get("start_cycles"), "transfer_costs.start_cycles", min_value=0)
        tr_dur = _strict_int(item.get("duration_cycles"), "transfer_costs.duration_cycles", min_value=0)
        starts.append(tr_start)
        ends.append(tr_start + tr_dur)
        durations.append(tr_dur)
    _check_resource_intervals(groups, transfers)
    elapsed = _strict_int(record.get("elapsed_span_cycles"), "elapsed_span_cycles", min_value=0)
    if starts:
        union_span = max(ends) - min(starts)
        if elapsed > union_span:
            raise ValueError("elapsed span exceeds interval union span (double-counted overlap)")
        if elapsed < union_span:
            raise ValueError("elapsed span is less than interval union span (understated critical span)")
    elif elapsed:
        raise ValueError("elapsed span without any scheduled interval")
    if sp_cyc != (sum(durations) or 1):
        raise ValueError("groups and transfers do not add up to the envelope's single pass")
    sc = record.get("scenario_costs")
    if not isinstance(sc, dict) or not sc:
        raise ValueError("missing or empty scenario cost")
    for k, v in sc.items():
        if type(k) is not str or not k:
            raise ValueError(f"scenario cost key must be a non-empty string, got {k!r}")
        _strict_finite_real(v, f"scenario_costs[{k!r}]", positive=True)
        if _to_exact_fraction(v) < elapsed:
            raise ValueError("scenario cost is below the elapsed span")
    if env_scenarios is not None and set(sc.keys()) != set(env_scenarios):
        raise ValueError(
            f"scenario_costs keys {sorted(sc.keys())} do not match requested scenarios {sorted(env_scenarios)}"
        )
    if expected_scenarios is not None:
        exp_names = _scenario_names(expected_scenarios, allow_str=True)
        if set(sc.keys()) != set(exp_names):
            raise ValueError(
                f"scenario_costs keys {sorted(sc.keys())} do not match expected scenarios {sorted(exp_names)}"
            )
        if env_scenarios is not None and set(env_scenarios) != set(exp_names):
            raise ValueError(
                f"envelope.scenario_names {sorted(env_scenarios)} do not match expected scenarios {sorted(exp_names)}"
            )
    if "scenario_pricing" in record:
        pricing = record["scenario_pricing"]
        if not isinstance(pricing, dict):
            raise ValueError("scenario_pricing must be a dict")
        p_body = {k: v for k, v in pricing.items() if k != "digest"}
        if pricing.get("digest") != digest(p_body):
            raise ValueError("corrupt scenario_pricing digest")
        if pricing.get("elapsed_span_cycles") != elapsed:
            raise ValueError("scenario_pricing elapsed_span_cycles disagrees with record")
        p_rate = _strict_finite_real(_parse_number_token(pricing["peak_rate"]), "scenario_pricing.peak_rate", positive=True)
        p_bw = _strict_finite_real(_parse_number_token(pricing["peak_bw"]), "scenario_pricing.peak_bw", positive=True)
        p_sc = pricing.get("scenarios")
        if not isinstance(p_sc, dict) or set(p_sc.keys()) != set(sc.keys()):
            raise ValueError("scenario_pricing keys disagree with scenario_costs")
        for k, entry in p_sc.items():
            fl = _strict_finite_real(_parse_number_token(entry["work_flops"]), f"work_flops[{k!r}]", positive=True)
            by = _strict_finite_real(_parse_number_token(entry["required_bytes"]), f"required_bytes[{k!r}]", positive=True)
            sealed_cost = _parse_number_token(entry["cost"])
            expected_cost = _roofline_cycles(elapsed, fl, by, p_rate, p_bw)
            if _to_exact_fraction(sealed_cost) != _to_exact_fraction(expected_cost):
                raise ValueError(f"scenario_pricing cost mismatch for {k!r}")
            if _to_exact_fraction(sc[k]) != _to_exact_fraction(expected_cost):
                raise ValueError(f"scenario_costs[{k!r}] disagrees with sealed pricing")
    if expected_request is not None:
        if record.get("program_identity") != expected_request.program_identity:
            raise ValueError("record program_identity disagrees with expected_request")
        if record.get("target_sha256") != expected_request.target_snapshot:
            raise ValueError("record target_sha256 disagrees with expected_request")
        req_names = _scenario_names(expected_request.scenario_grid)
        if set(sc.keys()) != set(req_names):
            raise ValueError("scenario_costs keys disagree with expected_request")
        if "scenario_pricing" in record:
            req_meta = {_scenario_entry_meta(s)["name"]: _scenario_entry_meta(s) for s in expected_request.scenario_grid}
            for k, entry in record["scenario_pricing"]["scenarios"].items():
                if entry.get("meta") != req_meta[k]:
                    raise ValueError(f"scenario metadata mismatch for {k!r}")
    return True


def pareto_frontier(candidates, keys):
    def dominates(a, b):
        return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)

    return [c for i, c in enumerate(candidates) if not any(dominates(other, c) for j, other in enumerate(candidates) if i != j)]


def estimate(program, config=None):
    def nbytes(t):
        if t.dtype == "int4":
            return (prod(t.shape) + 1) // 2
        return prod(t.shape) * np.dtype(t.dtype).itemsize

    sizes = {v.name: nbytes(v) for v in program.values}
    result = dict(
        version=2,
        source=program.revision,
        level="E0",
        operators=dict(Counter(n.kind for n in program.nodes)),
        inputs_bytes=sum(map(nbytes, program.inputs)),
        outputs_bytes=sum(map(nbytes, program.outputs)),
        constants_bytes=sum(sizes[k] for k, _ in program.weights),
    )
    if config is not None:
        from .distribution import partition, verify_plan

        p = partition(program, config)
        verify_plan(program, config, p)
        result.update(
            level="E1",
            config=digest(config),
            plan=digest(p),
            logical_transfer_bytes=sum(sizes[v] for *_, v in p.transfers),
            operand_uses=len(p.transfers),
            rank_operations=[p.owners.count(i) for i in range(config.ranks)],
        )
    return result


def _sequence(record):
    manifest = record.get("native_manifest")
    return isinstance(manifest, dict) and len(manifest.get("images") or manifest.get("launches") or ()) > 1


def evaluate(deployment):
    record = _checked_record(deployment)
    return dict(
        version=2,
        level="E2",
        evidence="ISS calibration",
        deployment=deployment.identity,
        source=record["source"],
        machine=record["machine"],
        plan=digest(record["plan"]),
        config=record["config"],
        route=record["route"],
        cycles=record["cycles"],
        image_bytes=record["image_bytes"],
        # Every call loads the images of a sequence again. `cycles` does not contain that transfer.
        reloaded_bytes=record["image_bytes"] if _sequence(record) else 0,
        envelope=record["envelope"],
        binding=record["binding"],
        attempts=record["attempts"],
        peak_fifo=record.get("peak_fifo"),
        launches=(
            len(record["launches"])
            if "launches" in record
            else len(record["native_manifest"]["images"])
            if isinstance(record.get("native_manifest"), dict)
            and "images" in record["native_manifest"]
            else len(record["native_manifest"]["launches"])
            if isinstance(record.get("native_manifest"), dict)
            and "launches" in record["native_manifest"]
            else (
                1
                if "resident" in record.get("layout", {})
                else record.get("layout", {}).get("vectors", 1)
            )
        ),
        profile=record["profile"],
        requires=list(record["requires"]),
        input_signatures=[
            {"name": x["name"], "shape": list(x["shape"]), "dtype": x["dtype"]}
            for x in record["inputs"]
        ],
        plane_hops=(
            int(record["system"].get("plane_hops", 0))
            if isinstance(record.get("system"), dict)
            else len(record["plan"]["receives"])
            if record.get("route") == "linked"
            and isinstance(record.get("plan"), dict)
            and isinstance(record["plan"].get("receives"), list)
            else 0
        ),
        evidence_domain="ISS",
        provenance=record["provenance"],
    )


def _freeze_value(value):
    if value is None or isinstance(value, (str, bytes)):
        return value
    if isinstance(value, (list, tuple)):
        return [_freeze_value(item) for item in value]
    return value.copy(order="C")


def _object_item_bytes(item):
    if item is None:
        return b"N"
    if type(item) is str:
        raw = item.encode("utf-8")
        return b"S" + len(raw).to_bytes(8, "little") + raw
    if isinstance(item, (bytes, bytearray)):
        raw = bytes(item)
        return b"B" + len(raw).to_bytes(8, "little") + raw
    raise TypeError(f"unsupported object array element type: {type(item).__name__}")


def _value_identity(value):
    if value is None:
        return None
    if type(value) is str:
        raw = value.encode("utf-8")
        return ("str", len(raw), sha256(raw).hexdigest())
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        return ("bytes", len(raw), sha256(raw).hexdigest())
    if isinstance(value, (list, tuple)):
        return [_value_identity(item) for item in value]
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        h = sha256()
        for item in value.flat:
            h.update(_object_item_bytes(item))
        return (value.dtype.str, value.shape, h.hexdigest())
    return (value.dtype.str, value.shape, sha256(value.tobytes()).hexdigest())


def _identity(values):
    return digest({k: _value_identity(v) for k, v in values.items()})


def observe(deployment, feeds, *, scenario):
    """Execute once on an isolated ISS. Installation and host overhead are excluded from cycles."""
    from .deployment import load

    if type(scenario) is not str or not scenario:
        raise ValueError("scenario name required")
    result = evaluate(deployment)
    frozen = {k: _freeze_value(v) for k, v in feeds.items()}
    with load(deployment) as handle:
        actual = handle.invoke(frozen)
    result.update(
        level="E3",
        evidence="ISS",
        scenario=scenario,
        inputs=_identity(frozen),
        outputs=_identity(actual.outputs),
        cycles=actual.cycles,
        rank_cycles=list(actual.per_chip),
        receives=len(actual.receives) if actual.per_chip else None,
    )
    if hasattr(actual, "image_loads"):
        result["image_loads"] = actual.image_loads
    if hasattr(actual, "image_load_bytes"):
        result["image_load_bytes"] = actual.image_load_bytes
    result["measurement"] = digest(result)
    return result


def _validate_calibrated_domain(value, label):
    if isinstance(value, (str, bytes, dict)) or not hasattr(value, "__iter__"):
        raise ValueError(f"{label} must be a sequence of non-empty strings")
    items = list(value)
    if not items or any(type(item) is not str or not item for item in items):
        raise ValueError(f"{label} must contain only non-empty strings")
    if len(set(items)) != len(items):
        raise ValueError(f"{label} contains duplicate entries")
    return items


def _validate_input_signatures(value, label):
    if isinstance(value, (str, bytes, dict)) or not hasattr(value, "__iter__"):
        raise ValueError(f"{label} must be a sequence of signature dicts")
    sigs = []
    seen_names = set()
    for s in value:
        if not isinstance(s, dict):
            raise ValueError(f"{label} entries must be dicts")
        name = s.get("name")
        dtype = s.get("dtype")
        shape = s.get("shape")
        if type(name) is not str or not name:
            raise ValueError(f"{label} name must be a non-empty string")
        if name in seen_names:
            raise ValueError(f"{label} contains duplicate name {name!r}")
        seen_names.add(name)
        if type(dtype) is not str or not dtype:
            raise ValueError(f"{label} dtype must be a non-empty string")
        if not isinstance(shape, (list, tuple)):
            raise ValueError(f"{label} shape must be a list or tuple of ints")
        clean_shape = [_strict_int(d, f"{label}[{name!r}].shape[]", min_value=-1) for d in shape]
        sigs.append({"name": name, "shape": clean_shape, "dtype": dtype})
    return sigs


def runtime_capabilities_record(
    source,
    *,
    available_chips=None,
    overlap=False,
    max_inflight=None,
    buffer_versions=1,
    transfer_policy=None,
    input_signatures=(),
    link_slots=1,
    kv_transfer_bw_bytes_per_unit=None,
    kv_transfer_overhead=0,
    startup_delay=0,
    drain_time=0,
    unit="device_cycles",
    clock_domain="device_cycles",
    sram_bytes_per_chip=None,
    kv_slots_per_chip=None,
    supports_disaggregated_kv_transfer=False,
    state_conversion_cost=None,
    cost_per_chip_unit=1.0,
    active_class=None,
    calibrated_domain=None,
):
    """Build a canonical runtime capability descriptor from a driver, snapshot, or live handle."""
    from . import machine

    if isinstance(source, dict):
        snapshot = dict(source)
    elif hasattr(source, "describe") and callable(source.describe):
        snapshot = dict(source.describe())
    elif hasattr(source, "profile") and hasattr(source, "features"):
        snapshot = {
            "profile": source.profile,
            "features": source.features,
            "policy": getattr(source, "policy", "device-resident"),
            "max_inflight": getattr(source, "max_inflight", 1),
            "binding": list(getattr(source, "binding", ())),
        }
        if hasattr(source, "calibrated_domain"):
            snapshot["calibrated_domain"] = source.calibrated_domain
        if hasattr(source, "input_signatures"):
            snapshot["input_signatures"] = source.input_signatures
    else:
        raise TypeError("source must be a RuntimeCapabilities, driver snapshot dict, or driver")

    profile = snapshot.get("profile")
    if type(profile) is not str or not profile:
        raise ValueError("runtime capability profile must be a non-empty string")
    expected_machine = machine.load(profile).sha256
    if "machine" in snapshot and snapshot["machine"] is not None:
        if snapshot["machine"] != expected_machine:
            raise ValueError(f"runtime capability machine SHA {snapshot['machine']!r} disagrees with profile {profile!r}")
    machine_sha = expected_machine

    raw_features = snapshot.get("features", ())
    if isinstance(raw_features, (str, bytes, dict)) or not hasattr(raw_features, "__iter__"):
        raise ValueError("invalid runtime feature set")
    features = list(raw_features)
    if any(type(f) is not str or not f for f in features) or len(set(features)) != len(features):
        raise ValueError("invalid runtime feature set")

    if available_chips is not None:
        chips = available_chips
    elif "ranks" in snapshot:
        chips = snapshot["ranks"]
    elif snapshot.get("binding"):
        chips = len(snapshot["binding"])
    else:
        chips = 1
    if type(chips) is not int or chips < 1:
        raise ValueError("available_chips must be a positive integer")

    if max_inflight is None:
        raw_inflight = snapshot.get("max_inflight", 1)
        inflight = _strict_int(raw_inflight, "source.max_inflight", min_value=1)
    else:
        inflight = _strict_int(max_inflight, "max_inflight", min_value=1)
    if type(buffer_versions) is not int or buffer_versions < 1:
        raise ValueError("buffer_versions must be a positive integer")
    overlap_flag = _strict_bool(overlap, "overlap")
    if overlap_flag and not (inflight >= 2 and buffer_versions >= 2):
        raise ValueError("overlap requires max_inflight >= 2 and buffer_versions >= 2")

    resolved_class = active_class if active_class is not None else ("pipeline" if overlap_flag else "serial")
    if resolved_class not in ("serial", "pipeline"):
        raise ValueError("active_class must be 'serial' or 'pipeline'")
    if resolved_class == "serial" and overlap_flag:
        raise ValueError("serial active_class cannot claim overlap=True")
    if resolved_class == "pipeline" and not overlap_flag:
        raise ValueError("pipeline active_class requires overlap=True")

    if transfer_policy is None:
        raw_policy = snapshot.get("policy", "device-resident")
        if type(raw_policy) is not str:
            raise ValueError("unknown transfer_policy")
        policy = raw_policy
    else:
        if type(transfer_policy) is not str:
            raise ValueError("unknown transfer_policy")
        policy = transfer_policy
    if policy not in ("device-resident", "host-checkpoint", "host-transfer"):
        raise ValueError("unknown transfer_policy")

    if type(link_slots) is not int or link_slots < 1:
        raise ValueError("link_slots must be a positive integer")
    _strict_finite_real(kv_transfer_overhead, "kv_transfer_overhead", nonnegative=True)
    _strict_finite_real(startup_delay, "startup_delay", nonnegative=True)
    _strict_finite_real(drain_time, "drain_time", nonnegative=True)
    _strict_finite_real(cost_per_chip_unit, "cost_per_chip_unit", positive=True)
    cost_float = float(cost_per_chip_unit)
    if not math.isfinite(cost_float) or cost_float <= 0:
        raise ValueError("cost_per_chip_unit must be a finite positive float")
    if unit not in ("ms", "us", "device_cycles") or type(clock_domain) is not str or not clock_domain:
        raise ValueError("invalid unit or clock_domain")
    if sram_bytes_per_chip is not None and (type(sram_bytes_per_chip) is not int or sram_bytes_per_chip <= 0):
        raise ValueError("sram_bytes_per_chip must be positive")
    if kv_slots_per_chip is not None and (type(kv_slots_per_chip) is not int or kv_slots_per_chip <= 0):
        raise ValueError("kv_slots_per_chip must be positive")
    if kv_transfer_bw_bytes_per_unit is not None:
        _strict_finite_real(kv_transfer_bw_bytes_per_unit, "kv_transfer_bw_bytes_per_unit", positive=True)
    if state_conversion_cost is not None:
        _strict_finite_real(state_conversion_cost, "state_conversion_cost", nonnegative=True)
    disagg_supported = _strict_bool(supports_disaggregated_kv_transfer, "supports_disaggregated_kv_transfer")

    snap_cal_dom = None
    if "calibrated_domain" in snapshot and snapshot["calibrated_domain"] is not None:
        snap_cal_dom = _validate_calibrated_domain(snapshot["calibrated_domain"], "source.calibrated_domain")
    if calibrated_domain is not None:
        kw_cal_dom = _validate_calibrated_domain(calibrated_domain, "calibrated_domain")
        if snap_cal_dom is not None and not set(kw_cal_dom) <= set(snap_cal_dom):
            raise ValueError(
                f"calibrated_domain {kw_cal_dom} cannot widen source calibrated_domain {snap_cal_dom}"
            )
        cal_dom_list = kw_cal_dom
    else:
        cal_dom_list = snap_cal_dom

    snap_sigs = None
    if "input_signatures" in snapshot and snapshot["input_signatures"] is not None:
        snap_sigs = _validate_input_signatures(snapshot["input_signatures"], "source.input_signatures")
    if input_signatures:
        sigs = _validate_input_signatures(input_signatures, "input_signatures")
    elif snap_sigs is not None:
        sigs = snap_sigs
    else:
        sigs = []

    canonical_fields = {
        "profile": profile,
        "machine": machine_sha,
        "available_chips": chips,
        "features": features,
        "transfer_policy": policy,
        "max_inflight": inflight,
        "buffer_versions": buffer_versions,
        "overlap": overlap_flag,
        "active_class": resolved_class,
        "input_signatures": sigs,
        "link_slots": link_slots,
        "kv_transfer_bw_bytes_per_unit": kv_transfer_bw_bytes_per_unit,
        "kv_transfer_overhead": kv_transfer_overhead,
        "startup_delay": startup_delay,
        "drain_time": drain_time,
        "unit": unit,
        "clock_domain": clock_domain,
        "sram_bytes_per_chip": sram_bytes_per_chip,
        "kv_slots_per_chip": kv_slots_per_chip,
        "supports_disaggregated_kv_transfer": disagg_supported,
        "state_conversion_cost": state_conversion_cost,
        "cost_per_chip_unit": cost_float,
        "calibrated_domain": cal_dom_list,
    }
    cap_digest = digest(canonical_fields)
    return {
        "version": 2,
        **canonical_fields,
        "capabilities_digest": cap_digest,
    }
