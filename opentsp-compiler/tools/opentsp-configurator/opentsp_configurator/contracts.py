"""Versioned contracts and strict validation for the external configurator (pure stdlib)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
from typing import Any

VALID_UNITS = ("ms", "us", "device_cycles")
VALID_ESTIMATORS = ("nearest_rank", "linear")
VALID_EVIDENCE_LEVELS = ("E0", "E1", "E2", "E3")
VALID_EVIDENCE_DOMAINS = ("analytical", "planned", "scheduled", "ISS", "hardware")
VALID_POLICIES = ("device-resident", "host-checkpoint", "host-transfer")


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        default=lambda x: asdict(x) if hasattr(x, "__dataclass_fields__") else vars(x),
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def _digest(row: Any) -> str:
    return sha256(_canonical(row)).hexdigest()


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_finite_num(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(float(v))


@dataclass(frozen=True)
class ObservationDefinition:
    name: str
    start_event: str
    stop_event: str
    unit: str = "device_cycles"
    clock_domain: str = "device_cycles"
    includes_tokenization: bool = False
    includes_network: bool = False
    estimator: str = "nearest_rank"

    def __post_init__(self):
        for field_name in ("name", "start_event", "stop_event", "clock_domain"):
            val = getattr(self, field_name)
            if type(val) is not str or not val:
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.unit not in VALID_UNITS:
            raise ValueError(f"unsupported latency unit: {self.unit!r}")
        if self.estimator not in VALID_ESTIMATORS:
            raise ValueError(f"unsupported quantile estimator: {self.estimator!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ServiceObjectives:
    population: str
    ttft_obs: ObservationDefinition | None = None
    ttft_limit: int | float | None = None
    ttft_percentile: float = 0.95
    itl_obs: ObservationDefinition | None = None
    itl_limit: int | float | None = None
    itl_percentile: float = 0.95
    completion_obs: ObservationDefinition | None = None
    completion_limit: int | float | None = None
    completion_percentile: float = 0.99
    min_success_fraction: float = 0.99
    window_duration: int | float | None = None
    window_end_policy: str = "drain"
    max_budget_cost: float | None = None
    reject_on_slo_miss: bool = True

    def __post_init__(self):
        if type(self.population) is not str or not self.population:
            raise ValueError("population must be a non-empty string")
        for p_name in ("ttft_percentile", "itl_percentile", "completion_percentile"):
            p = getattr(self, p_name)
            if not _is_finite_num(p) or not (0.0 < float(p) <= 1.0):
                raise ValueError(f"{p_name} must be in (0, 1]")
        if not _is_finite_num(self.min_success_fraction) or not (0.0 < float(self.min_success_fraction) <= 1.0):
            raise ValueError("min_success_fraction must be in (0, 1]")
        if self.window_end_policy not in ("drain", "timeout"):
            raise ValueError("window_end_policy must be 'drain' or 'timeout'")
        if self.window_duration is not None and (not _is_finite_num(self.window_duration) or self.window_duration <= 0):
            raise ValueError("window_duration must be positive")
        if self.max_budget_cost is not None and (not _is_finite_num(self.max_budget_cost) or self.max_budget_cost <= 0):
            raise ValueError("max_budget_cost must be positive")

        obs_pairs = (
            ("ttft", self.ttft_obs, self.ttft_limit),
            ("itl", self.itl_obs, self.itl_limit),
            ("completion", self.completion_obs, self.completion_limit),
        )
        supplied_obs = []
        for label, obs, limit in obs_pairs:
            if limit is not None:
                if obs is None:
                    raise ValueError(f"{label}_limit requires an explicit ObservationDefinition")
                if not _is_finite_num(limit) or limit <= 0:
                    raise ValueError(f"{label}_limit must be positive")
            if obs is not None:
                supplied_obs.append(obs)
        if not any(limit is not None for _, _, limit in obs_pairs):
            raise ValueError("at least one SLO latency limit with an ObservationDefinition is required")

        units = {o.unit for o in supplied_obs}
        domains = {o.clock_domain for o in supplied_obs}
        if len(units) > 1 or len(domains) > 1:
            raise ValueError("mixed latency units or clock domains across ServiceObjectives")

    @property
    def unit(self) -> str:
        for obs in (self.completion_obs, self.ttft_obs, self.itl_obs):
            if obs is not None:
                return obs.unit
        raise ValueError("missing ObservationDefinition")

    @property
    def clock_domain(self) -> str:
        for obs in (self.completion_obs, self.ttft_obs, self.itl_obs):
            if obs is not None:
                return obs.clock_domain
        raise ValueError("missing ObservationDefinition")

    def to_dict(self) -> dict[str, Any]:
        return {
            "population": self.population,
            "ttft_obs": self.ttft_obs.to_dict() if self.ttft_obs else None,
            "ttft_limit": self.ttft_limit,
            "ttft_percentile": self.ttft_percentile,
            "itl_obs": self.itl_obs.to_dict() if self.itl_obs else None,
            "itl_limit": self.itl_limit,
            "itl_percentile": self.itl_percentile,
            "completion_obs": self.completion_obs.to_dict() if self.completion_obs else None,
            "completion_limit": self.completion_limit,
            "completion_percentile": self.completion_percentile,
            "min_success_fraction": self.min_success_fraction,
            "window_duration": self.window_duration,
            "window_end_policy": self.window_end_policy,
            "max_budget_cost": self.max_budget_cost,
            "reject_on_slo_miss": self.reject_on_slo_miss,
        }


@dataclass(frozen=True)
class ArrivalEvent:
    request_id: str
    arrival_time: int | float
    prompt_tokens: int = 1
    output_tokens: int = 1
    prefix_hit_tokens: int = 0
    scenario: str = "default"
    session_id: str | None = None
    cancel_at: int | float | None = None
    kv_bytes_per_token: int = 0
    inject_failure: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_trace(arrivals: tuple[ArrivalEvent, ...] | list[ArrivalEvent], *, closed_loop_concurrency: int | None = None):
    if closed_loop_concurrency is not None and (not _is_int(closed_loop_concurrency) or closed_loop_concurrency < 1):
        raise ValueError("closed_loop_concurrency must be a positive integer")
    events = tuple(arrivals)
    if not events:
        raise ValueError("empty arrival trace")
    seen_ids = set()
    prev_t = None
    for ev in events:
        if type(ev.request_id) is not str or not ev.request_id:
            raise ValueError("request_id must be a non-empty string")
        if ev.request_id in seen_ids:
            raise ValueError(f"duplicate request_id: {ev.request_id!r}")
        seen_ids.add(ev.request_id)
        if not _is_finite_num(ev.arrival_time) or ev.arrival_time < 0:
            raise ValueError(f"invalid arrival_time on {ev.request_id!r}")
        if prev_t is not None and ev.arrival_time < prev_t:
            raise ValueError("arrivals must be ordered in non-decreasing time")
        prev_t = ev.arrival_time
        if not _is_int(ev.prompt_tokens) or ev.prompt_tokens <= 0:
            raise ValueError(f"impossible prompt_tokens on {ev.request_id!r}")
        if not _is_int(ev.output_tokens) or ev.output_tokens <= 0:
            raise ValueError(f"impossible output_tokens on {ev.request_id!r}")
        if not _is_int(ev.prefix_hit_tokens) or not (0 <= ev.prefix_hit_tokens <= ev.prompt_tokens):
            raise ValueError(f"impossible prefix_hit_tokens on {ev.request_id!r}")
        if not _is_int(ev.kv_bytes_per_token) or ev.kv_bytes_per_token < 0:
            raise ValueError(f"invalid kv_bytes_per_token on {ev.request_id!r}")
        if type(ev.scenario) is not str or not ev.scenario:
            raise ValueError(f"invalid scenario on {ev.request_id!r}")
        if ev.cancel_at is not None and (not _is_finite_num(ev.cancel_at) or ev.cancel_at < ev.arrival_time):
            raise ValueError(f"invalid cancel_at on {ev.request_id!r}")
    return events


@dataclass(frozen=True)
class RuntimeCapabilitiesSpec:
    profile: str
    machine: str
    available_chips: int
    features: tuple[str, ...]
    transfer_policy: str = "device-resident"
    max_inflight: int = 1
    buffer_versions: int = 1
    overlap: bool = False
    active_class: str = "serial"
    input_signatures: tuple[dict[str, Any], ...] = ()
    link_slots: int = 1
    kv_transfer_bw_bytes_per_unit: float | None = None
    kv_transfer_overhead: int | float = 0
    startup_delay: int | float = 0
    drain_time: int | float = 0
    unit: str = "device_cycles"
    clock_domain: str = "device_cycles"
    sram_bytes_per_chip: int | None = None
    kv_slots_per_chip: int | None = None
    supports_disaggregated_kv_transfer: bool = False
    state_conversion_cost: int | float | None = None
    cost_per_chip_unit: float = 1.0
    calibrated_domain: tuple[str, ...] | None = None
    capabilities_digest: str = ""

    def __post_init__(self):
        if type(self.profile) is not str or not self.profile:
            raise ValueError("invalid profile")
        if type(self.machine) is not str or not self.machine:
            raise ValueError("invalid machine")
        if not _is_int(self.available_chips) or self.available_chips < 1:
            raise ValueError("available_chips must be a positive integer")
        if self.transfer_policy not in VALID_POLICIES:
            raise ValueError("unknown transfer_policy")
        if not _is_int(self.max_inflight) or self.max_inflight < 1:
            raise ValueError("max_inflight must be >= 1")
        if not _is_int(self.buffer_versions) or self.buffer_versions < 1:
            raise ValueError("buffer_versions must be >= 1")
        if not _is_int(self.link_slots) or self.link_slots < 1:
            raise ValueError("link_slots must be >= 1")
        if self.active_class not in ("serial", "pipeline"):
            raise ValueError("active_class must be 'serial' or 'pipeline'")
        if self.unit not in VALID_UNITS or type(self.clock_domain) is not str or not self.clock_domain:
            raise ValueError("invalid unit or clock_domain")
        if self.sram_bytes_per_chip is not None and (not _is_int(self.sram_bytes_per_chip) or self.sram_bytes_per_chip <= 0):
            raise ValueError("sram_bytes_per_chip must be positive")
        if self.kv_slots_per_chip is not None and (not _is_int(self.kv_slots_per_chip) or self.kv_slots_per_chip <= 0):
            raise ValueError("kv_slots_per_chip must be positive")
        if self.kv_transfer_bw_bytes_per_unit is not None and (
            not _is_finite_num(self.kv_transfer_bw_bytes_per_unit) or self.kv_transfer_bw_bytes_per_unit <= 0
        ):
            raise ValueError("kv_transfer_bw_bytes_per_unit must be positive")
        for attr in ("kv_transfer_overhead", "startup_delay", "drain_time"):
            val = getattr(self, attr)
            if not _is_finite_num(val) or val < 0:
                raise ValueError(f"{attr} must be a non-negative finite number")
        if self.state_conversion_cost is not None and (
            not _is_finite_num(self.state_conversion_cost) or self.state_conversion_cost < 0
        ):
            raise ValueError("state_conversion_cost must be a non-negative finite number")
        if not _is_finite_num(self.cost_per_chip_unit) or self.cost_per_chip_unit <= 0:
            raise ValueError("cost_per_chip_unit must be positive")
        payload = self.to_dict()
        payload.pop("capabilities_digest", None)
        expected = _digest(payload)
        if not self.capabilities_digest:
            object.__setattr__(self, "capabilities_digest", expected)
        elif self.capabilities_digest != expected:
            raise ValueError("capabilities_digest mismatch")

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "machine": self.machine,
            "available_chips": self.available_chips,
            "features": list(self.features),
            "transfer_policy": self.transfer_policy,
            "max_inflight": self.max_inflight,
            "buffer_versions": self.buffer_versions,
            "overlap": self.overlap,
            "active_class": self.active_class,
            "input_signatures": [dict(s) for s in self.input_signatures],
            "link_slots": self.link_slots,
            "kv_transfer_bw_bytes_per_unit": self.kv_transfer_bw_bytes_per_unit,
            "kv_transfer_overhead": self.kv_transfer_overhead,
            "startup_delay": self.startup_delay,
            "drain_time": self.drain_time,
            "unit": self.unit,
            "clock_domain": self.clock_domain,
            "sram_bytes_per_chip": self.sram_bytes_per_chip,
            "kv_slots_per_chip": self.kv_slots_per_chip,
            "supports_disaggregated_kv_transfer": self.supports_disaggregated_kv_transfer,
            "state_conversion_cost": self.state_conversion_cost,
            "cost_per_chip_unit": self.cost_per_chip_unit,
            "calibrated_domain": list(self.calibrated_domain) if self.calibrated_domain is not None else None,
            "capabilities_digest": self.capabilities_digest,
        }


@dataclass(frozen=True)
class HardConstraints:
    profile: str | None = None
    machine: str | None = None
    policy: str | None = None
    route: str | None = None
    precision_recipe: str | None = None
    ranks: int | None = None
    replicas: int | None = None
    pp_stages: int | None = None
    tp_per_stage: int | None = None
    ep: int | None = None
    cp: int | None = None
    dp: int | None = None
    role_mode: str | None = None
    required_input_signatures: tuple[dict[str, Any], ...] = ()
    max_chips: int | None = None
    max_sram_bytes_per_chip: int | None = None
    min_kv_slots_per_replica: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "machine": self.machine,
            "policy": self.policy,
            "route": self.route,
            "precision_recipe": self.precision_recipe,
            "ranks": self.ranks,
            "replicas": self.replicas,
            "pp_stages": self.pp_stages,
            "tp_per_stage": self.tp_per_stage,
            "ep": self.ep,
            "cp": self.cp,
            "dp": self.dp,
            "role_mode": self.role_mode,
            "required_input_signatures": [dict(s) for s in self.required_input_signatures],
            "max_chips": self.max_chips,
            "max_sram_bytes_per_chip": self.max_sram_bytes_per_chip,
            "min_kv_slots_per_replica": self.min_kv_slots_per_replica,
        }


@dataclass(frozen=True)
class SearchDomain:
    allowed_role_modes: tuple[str, ...] = ("aggregated", "disaggregated")
    allowed_policies: tuple[str, ...] = ()
    allowed_routes: tuple[str, ...] = ()
    max_replicas: int | None = None
    max_candidates_evaluated: int = 256
    preferences: tuple[str, ...] = ("minimize-misses", "minimize-p99", "minimize-chips", "maximize-goodput")
    require_calibrated_hardware: bool = False
    bootstrap_replicates: int = 200

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_role_modes": list(self.allowed_role_modes),
            "allowed_policies": list(self.allowed_policies),
            "allowed_routes": list(self.allowed_routes),
            "max_replicas": self.max_replicas,
            "max_candidates_evaluated": self.max_candidates_evaluated,
            "preferences": list(self.preferences),
            "require_calibrated_hardware": self.require_calibrated_hardware,
            "bootstrap_replicates": self.bootstrap_replicates,
        }


@dataclass(frozen=True)
class ServiceRequirements:
    model: str
    arrivals: tuple[ArrivalEvent, ...]
    objectives: ServiceObjectives
    capabilities: RuntimeCapabilitiesSpec
    hard: HardConstraints = field(default_factory=HardConstraints)
    domain: SearchDomain = field(default_factory=SearchDomain)
    closed_loop_concurrency: int | None = None

    def __post_init__(self):
        if type(self.model) is not str or not self.model:
            raise ValueError("model must be a non-empty string")
        validate_trace(self.arrivals, closed_loop_concurrency=self.closed_loop_concurrency)
        if self.objectives.unit != self.capabilities.unit or self.objectives.clock_domain != self.capabilities.clock_domain:
            raise ValueError("mixed latency unit or clock domain between objectives and runtime capabilities")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "arrivals": [a.to_dict() for a in self.arrivals],
            "objectives": self.objectives.to_dict(),
            "capabilities": self.capabilities.to_dict(),
            "hard": self.hard.to_dict(),
            "domain": self.domain.to_dict(),
            "closed_loop_concurrency": self.closed_loop_concurrency,
        }


@dataclass(frozen=True)
class StageSpec:
    name: str
    duration: int | float
    resource: str
    chips: int = 1  # 0: the stage occupies only its named resource, such as a link

    def __post_init__(self):
        if type(self.name) is not str or not self.name:
            raise ValueError("stage name required")
        if type(self.resource) is not str or not self.resource:
            raise ValueError("stage resource required")
        if not _is_finite_num(self.duration) or self.duration <= 0:
            raise ValueError("stage duration must be positive")
        if not _is_int(self.chips) or self.chips < 0:
            raise ValueError("stage chips must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScenarioCost:
    scenario: str
    prefill_duration: int | float | None = None
    decode_step_duration: int | float | None = None
    single_pass_duration: int | float | None = None
    kv_transfer_bytes: int = 0
    prefix_cached_speedup: float = 1.0
    stages: tuple[StageSpec, ...] = ()
    variant_id: str = "default"

    def __post_init__(self):
        if self.prefill_duration is None and self.single_pass_duration is None and not self.stages:
            raise ValueError(f"scenario {self.scenario!r} requires prefill_duration, single_pass_duration, or stages")
        for attr in ("prefill_duration", "decode_step_duration", "single_pass_duration"):
            val = getattr(self, attr)
            if val is not None and (not _is_finite_num(val) or val < 0):
                raise ValueError(f"{attr} must be non-negative")
        if not _is_int(self.kv_transfer_bytes) or self.kv_transfer_bytes < 0:
            raise ValueError("kv_transfer_bytes must be a non-negative integer")
        if not _is_finite_num(self.prefix_cached_speedup) or not (0.0 <= float(self.prefix_cached_speedup) <= 1.0):
            raise ValueError("prefix_cached_speedup must be finite in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "prefill_duration": self.prefill_duration,
            "decode_step_duration": self.decode_step_duration,
            "single_pass_duration": self.single_pass_duration,
            "kv_transfer_bytes": self.kv_transfer_bytes,
            "prefix_cached_speedup": self.prefix_cached_speedup,
            "stages": [s.to_dict() for s in self.stages],
            "variant_id": self.variant_id,
        }


@dataclass(frozen=True)
class CandidateEvaluation:
    deployment_id: str
    source: str
    machine: str
    profile: str
    attained_level: str = "E3"
    evidence_domain: str = "ISS"
    hardware_claim: bool = False
    role: str = "aggregated"
    ranks: int = 1
    pp_stages: int = 1
    tp_per_stage: int = 1
    ep: int = 1
    cp: int = 1
    dp: int = 1
    policy: str = "device-resident"
    route: str = "static"
    precision_recipe: str = "f32"
    requires: tuple[str, ...] = ()
    input_signatures: tuple[dict[str, Any], ...] = ()
    scenario_costs: dict[str, ScenarioCost] = field(default_factory=dict)
    stages: tuple[StageSpec, ...] = ()
    overlap: bool = False
    max_inflight: int = 1
    buffer_versions: int = 1
    initiation_interval: int | float | None = None
    overlap_double_counted: bool = False
    peak_sram_bytes: int = 0
    kv_slots_capacity: int | None = None
    variant_switch_costs: dict[tuple[str, str], int | float] = field(default_factory=dict)
    measurement: str | None = None
    envelope: dict[str, Any] | None = None
    raw_record: dict[str, Any] | None = None
    prefill_ranks: int = 0
    decode_ranks: int = 0
    kv_transfer_duration: int | float | None = None
    state_conversion_cost: int | float | None = None
    component_raw_records: tuple[dict[str, Any], ...] = ()
    component_envelopes: tuple[dict[str, Any], ...] = ()
    # The (prefill, decode) evaluations a disaggregated pair was built from. The
    # pair's own axes are summaries; pins and evidence are checked per role.
    components: tuple[CandidateEvaluation, ...] = ()

    def __post_init__(self):
        if self.attained_level not in VALID_EVIDENCE_LEVELS:
            raise ValueError(f"unknown attained_level: {self.attained_level!r}")
        if self.evidence_domain not in VALID_EVIDENCE_DOMAINS:
            raise ValueError(f"unknown evidence_domain: {self.evidence_domain!r}")
        if self.evidence_domain == "ISS" and self.hardware_claim:
            raise ValueError("ISS evidence cannot claim hardware verdict")
        if self.role not in ("aggregated", "disaggregated", "prefill", "decode"):
            raise ValueError(f"unknown candidate role: {self.role!r}")
        if self.initiation_interval is not None and (
            not _is_finite_num(self.initiation_interval) or self.initiation_interval <= 0
        ):
            raise ValueError("initiation_interval must be positive")
        if not _is_int(self.peak_sram_bytes) or self.peak_sram_bytes < 0:
            raise ValueError("peak_sram_bytes must be a non-negative integer")
        for attr in ("ranks", "pp_stages", "tp_per_stage", "ep", "cp", "dp", "max_inflight", "buffer_versions"):
            val = getattr(self, attr)
            if not _is_int(val) or val < 1:
                raise ValueError(f"{attr} must be a positive integer")
        for attr in ("prefill_ranks", "decode_ranks"):
            val = getattr(self, attr)
            if not _is_int(val) or val < 0:
                raise ValueError(f"{attr} must be a non-negative integer")
        for attr in ("kv_transfer_duration", "state_conversion_cost"):
            val = getattr(self, attr)
            if val is not None and (not _is_finite_num(val) or val < 0):
                raise ValueError(f"{attr} must be a non-negative finite number")

    @property
    def total_chips_per_replica(self) -> int:
        if self.role == "disaggregated" and (self.prefill_ranks > 0 or self.decode_ranks > 0):
            return self.prefill_ranks + self.decode_ranks
        return self.ranks

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "source": self.source,
            "machine": self.machine,
            "profile": self.profile,
            "attained_level": self.attained_level,
            "evidence_domain": self.evidence_domain,
            "hardware_claim": self.hardware_claim,
            "role": self.role,
            "ranks": self.ranks,
            "pp_stages": self.pp_stages,
            "tp_per_stage": self.tp_per_stage,
            "ep": self.ep,
            "cp": self.cp,
            "dp": self.dp,
            "policy": self.policy,
            "route": self.route,
            "precision_recipe": self.precision_recipe,
            "requires": list(self.requires),
            "input_signatures": [dict(s) for s in self.input_signatures],
            "scenario_costs": {k: v.to_dict() for k, v in self.scenario_costs.items()},
            "stages": [s.to_dict() for s in self.stages],
            "overlap": self.overlap,
            "max_inflight": self.max_inflight,
            "buffer_versions": self.buffer_versions,
            "initiation_interval": self.initiation_interval,
            "overlap_double_counted": self.overlap_double_counted,
            "peak_sram_bytes": self.peak_sram_bytes,
            "kv_slots_capacity": self.kv_slots_capacity,
            "variant_switch_costs": {f"{a}->{b}": c for (a, b), c in self.variant_switch_costs.items()},
            "measurement": self.measurement,
            "envelope": dict(self.envelope) if self.envelope is not None else None,
            "raw_record": dict(self.raw_record) if self.raw_record is not None else None,
            "prefill_ranks": self.prefill_ranks,
            "decode_ranks": self.decode_ranks,
            "kv_transfer_duration": self.kv_transfer_duration,
            "state_conversion_cost": self.state_conversion_cost,
            "component_raw_records": [dict(r) for r in self.component_raw_records],
            "component_envelopes": [dict(e) for e in self.component_envelopes],
            "components": [c.to_dict() for c in self.components],
        }


@dataclass(frozen=True)
class ReplayReport:
    key: str
    deployment_id: str
    replicas: int
    chips: int
    role: str
    unit: str
    clock_domain: str
    total_arrivals: int
    qualifying_count: int
    misses: int
    n_failed: int
    n_cancelled: int
    n_censored: int
    joint_success_rate: float
    slo_met: bool
    qualifying_arrivals_per_window_unit: float
    qualifying_arrivals_per_chip_window_unit: float
    achieved_completions_per_wall_unit: float
    window_duration: float
    wall_duration: float
    completion_latencies: list[int | float]
    ttft_observations: list[int | float]
    request_max_gaps: list[int | float]
    request_mean_decode_intervals: list[float]
    itl_gap_n_obs: int
    p95_ttft: int | float | None
    p95_itl: int | float | None
    p95_completion: int | float
    p99_completion: int | float
    worst_completion: int | float
    peak_queue_depth: int
    kv_pool_high_water: int
    link_high_water: int
    chip_utilization: float
    finish_time: int | float
    attained_level: str
    evidence_domain: str
    per_request_max_gap: list[int | float | None] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "deployment_id": self.deployment_id,
            "replicas": self.replicas,
            "chips": self.chips,
            "role": self.role,
            "total_arrivals": self.total_arrivals,
            "qualifying_count": self.qualifying_count,
            "misses": self.misses,
            "n_failed": self.n_failed,
            "n_cancelled": self.n_cancelled,
            "n_censored": self.n_censored,
            "joint_success_rate": self.joint_success_rate,
            "slo_met": self.slo_met,
            "qualifying_arrivals_per_window_unit": self.qualifying_arrivals_per_window_unit,
            "qualifying_arrivals_per_chip_window_unit": self.qualifying_arrivals_per_chip_window_unit,
            "achieved_completions_per_wall_unit": self.achieved_completions_per_wall_unit,
            "p95_ttft": self.p95_ttft,
            "p95_itl": self.p95_itl,
            "p95_completion": self.p95_completion,
            "p99_completion": self.p99_completion,
            "worst_completion": self.worst_completion,
            "peak_queue_depth": self.peak_queue_depth,
            "kv_pool_high_water": self.kv_pool_high_water,
            "link_high_water": self.link_high_water,
            "chip_utilization": self.chip_utilization,
            "finish_time": self.finish_time,
            "attained_level": self.attained_level,
            "evidence_domain": self.evidence_domain,
        }


@dataclass(frozen=True)
class RecommendationReport:
    version: int
    status: str
    provisional: bool
    provisional_reasons: tuple[str, ...]
    weakest_evidence_level: str
    evidence_domain: str
    capabilities_digest: str
    trace_digest: str
    recommendation: dict[str, Any] | None
    candidates: list[ReplayReport]
    pareto_keys: list[str]
    excluded: list[dict[str, Any]]
    calibration_sample: list[dict[str, Any]]
    uncertainty: dict[str, Any]
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "status": self.status,
            "provisional": self.provisional,
            "provisional_reasons": list(self.provisional_reasons),
            "weakest_evidence_level": self.weakest_evidence_level,
            "evidence_domain": self.evidence_domain,
            "capabilities_digest": self.capabilities_digest,
            "trace_digest": self.trace_digest,
            "recommendation": self.recommendation,
            "candidates": [c.to_summary_dict() for c in self.candidates],
            "pareto_keys": self.pareto_keys,
            "excluded": self.excluded,
            "calibration_sample": self.calibration_sample,
            "uncertainty": self.uncertainty,
            "assumptions": list(self.assumptions),
        }


@dataclass(frozen=True)
class CalibrationReport:
    reversals: list[tuple[str, str]]
    worst_tail_abs_error: float
    worst_signed_tail_error: float
    worst_goodput_error: float
    worst_utilization_error: float | None
    worst_regression: float
    measured_optimum_key: str | None
    recommended_key: str | None
    regret: float | None
    recommended_dominated: bool
    provisional_after_calibration: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def capabilities_from_dict(data: dict[str, Any]) -> RuntimeCapabilitiesSpec:
    return RuntimeCapabilitiesSpec(
        profile=data["profile"],
        machine=data["machine"],
        available_chips=int(data["available_chips"]),
        features=tuple(data.get("features", ())),
        transfer_policy=data.get("transfer_policy", "device-resident"),
        max_inflight=int(data.get("max_inflight", 1)),
        buffer_versions=int(data.get("buffer_versions", 1)),
        overlap=bool(data.get("overlap", False)),
        active_class=data.get("active_class", "serial"),
        input_signatures=tuple(data.get("input_signatures", ())),
        link_slots=int(data.get("link_slots", 1)),
        kv_transfer_bw_bytes_per_unit=data.get("kv_transfer_bw_bytes_per_unit"),
        kv_transfer_overhead=data.get("kv_transfer_overhead", 0),
        startup_delay=data.get("startup_delay", 0),
        drain_time=data.get("drain_time", 0),
        unit=data.get("unit", "device_cycles"),
        clock_domain=data.get("clock_domain", "device_cycles"),
        sram_bytes_per_chip=data.get("sram_bytes_per_chip"),
        kv_slots_per_chip=data.get("kv_slots_per_chip"),
        supports_disaggregated_kv_transfer=bool(data.get("supports_disaggregated_kv_transfer", False)),
        state_conversion_cost=data.get("state_conversion_cost"),
        cost_per_chip_unit=float(data.get("cost_per_chip_unit", 1.0)),
        calibrated_domain=tuple(data["calibrated_domain"]) if data.get("calibrated_domain") is not None else None,
        capabilities_digest=data.get("capabilities_digest", ""),
    )


def _stage_from_dict(s: dict[str, Any]) -> StageSpec:
    return StageSpec(name=s["name"], duration=s["duration"], resource=s["resource"], chips=int(s.get("chips", 1)))


def _scenario_cost_from_dict(k: str, d: dict[str, Any]) -> ScenarioCost:
    return ScenarioCost(
        scenario=d.get("scenario", k),
        prefill_duration=d.get("prefill_duration"),
        decode_step_duration=d.get("decode_step_duration"),
        single_pass_duration=d.get("single_pass_duration"),
        kv_transfer_bytes=int(d.get("kv_transfer_bytes", 0)),
        prefix_cached_speedup=float(d.get("prefix_cached_speedup", 1.0)),
        stages=tuple(_stage_from_dict(x) for x in d.get("stages", ())),
        variant_id=str(d.get("variant_id", "default")),
    )


def candidate_from_dict(data: dict[str, Any]) -> CandidateEvaluation:
    switch_costs = {}
    for pair_key, cost in (data.get("variant_switch_costs") or {}).items():
        if "->" in pair_key:
            a, b = pair_key.split("->", 1)
            switch_costs[(a, b)] = cost
    return CandidateEvaluation(
        deployment_id=data["deployment_id"],
        source=data["source"],
        machine=data["machine"],
        profile=data["profile"],
        attained_level=data.get("attained_level", "E3"),
        evidence_domain=data.get("evidence_domain", "ISS"),
        hardware_claim=bool(data.get("hardware_claim", False)),
        role=data.get("role", "aggregated"),
        ranks=int(data.get("ranks", 1)),
        pp_stages=int(data.get("pp_stages", 1)),
        tp_per_stage=int(data.get("tp_per_stage", 1)),
        ep=int(data.get("ep", 1)),
        cp=int(data.get("cp", 1)),
        dp=int(data.get("dp", 1)),
        policy=data.get("policy", "device-resident"),
        route=data.get("route", "static"),
        precision_recipe=data.get("precision_recipe", "f32"),
        requires=tuple(data.get("requires", ())),
        input_signatures=tuple(data.get("input_signatures", ())),
        scenario_costs={k: _scenario_cost_from_dict(k, v) for k, v in (data.get("scenario_costs") or {}).items()},
        stages=tuple(_stage_from_dict(s) for s in data.get("stages", ())),
        overlap=bool(data.get("overlap", False)),
        max_inflight=int(data.get("max_inflight", 1)),
        buffer_versions=int(data.get("buffer_versions", 1)),
        initiation_interval=data.get("initiation_interval"),
        overlap_double_counted=bool(data.get("overlap_double_counted", False)),
        peak_sram_bytes=int(data.get("peak_sram_bytes", 0)),
        kv_slots_capacity=data.get("kv_slots_capacity"),
        variant_switch_costs=switch_costs,
        measurement=data.get("measurement"),
        envelope=data.get("envelope"),
        raw_record=data.get("raw_record"),
        prefill_ranks=int(data.get("prefill_ranks", 0)),
        decode_ranks=int(data.get("decode_ranks", 0)),
        kv_transfer_duration=data.get("kv_transfer_duration"),
        state_conversion_cost=data.get("state_conversion_cost"),
        component_raw_records=tuple(dict(r) for r in (data.get("component_raw_records") or ())),
        component_envelopes=tuple(dict(e) for e in (data.get("component_envelopes") or ())),
        components=tuple(candidate_from_dict(c) for c in (data.get("components") or ())),
    )


def record_evidence_domain(record: dict[str, Any]) -> str:
    """Evidence domain attested by a `tspc.evaluation` record."""
    if record.get("evidence") in ("ISS", "ISS calibration"):
        return "ISS"
    return str(record.get("evidence_domain", "ISS"))


def candidate_from_evaluation(
    record: dict[str, Any],
    *,
    pp_stages: int = 1,
    tp_per_stage: int = 1,
    precision_recipe: str = "f32",
    role: str = "aggregated",
) -> CandidateEvaluation:
    """Convert a serialized `tspc.evaluation.{evaluate, observe}` record to `CandidateEvaluation`."""
    cfg = dict(record.get("config", {}))
    scen = str(record.get("scenario", "default"))
    cyc = record["cycles"]
    if not _is_int(cyc) or cyc <= 0:
        raise ValueError(f"cycles must be a positive integer, got {cyc!r}")
    ranks = cfg.get("ranks", 1)
    if not _is_int(ranks) or ranks <= 0:
        raise ValueError(f"ranks must be a positive integer, got {ranks!r}")
    env = record.get("envelope")
    if env is not None and not isinstance(env, dict):
        raise ValueError("envelope must be a dict or None")
    max_inflight = env.get("max_inflight", 1) if isinstance(env, dict) else 1
    if not _is_int(max_inflight) or max_inflight < 1:
        raise ValueError(f"max_inflight must be a positive integer, got {max_inflight!r}")
    stages = (StageSpec(name="device_step", duration=cyc, resource="replica", chips=ranks),)
    return CandidateEvaluation(
        deployment_id=str(record["deployment"]),
        source=str(record["source"]),
        machine=str(record["machine"]),
        profile=str(record.get("profile") or cfg.get("profile", "mini")),
        attained_level=str(record.get("level", "E3")),
        evidence_domain=record_evidence_domain(record),
        hardware_claim=False,
        role=role,
        ranks=ranks,
        pp_stages=int(cfg.get("stages", pp_stages)),
        tp_per_stage=tp_per_stage,
        policy=str(cfg.get("policy", "device-resident")),
        route=str(record.get("route") or cfg.get("route", "static")),
        precision_recipe=precision_recipe,
        requires=tuple(record.get("requires", ())),
        input_signatures=tuple(record.get("input_signatures", ())),
        scenario_costs={scen: ScenarioCost(scenario=scen, single_pass_duration=cyc, stages=stages)},
        stages=stages,
        overlap=bool(max_inflight >= 2),
        max_inflight=max_inflight,
        buffer_versions=1,
        measurement=record.get("measurement"),
        envelope=dict(env) if isinstance(env, dict) else None,
        raw_record=dict(record),
    )


def _obs_from_dict(d: dict[str, Any] | None) -> ObservationDefinition | None:
    return ObservationDefinition(**d) if d is not None else None


def requirements_from_dict(data: dict[str, Any]) -> ServiceRequirements:
    od = data["objectives"]
    objs = ServiceObjectives(
        population=od["population"],
        ttft_obs=_obs_from_dict(od.get("ttft_obs")),
        ttft_limit=od.get("ttft_limit"),
        ttft_percentile=float(od.get("ttft_percentile", 0.95)),
        itl_obs=_obs_from_dict(od.get("itl_obs")),
        itl_limit=od.get("itl_limit"),
        itl_percentile=float(od.get("itl_percentile", 0.95)),
        completion_obs=_obs_from_dict(od.get("completion_obs")),
        completion_limit=od.get("completion_limit"),
        completion_percentile=float(od.get("completion_percentile", 0.99)),
        min_success_fraction=float(od.get("min_success_fraction", 0.99)),
        window_duration=od.get("window_duration"),
        window_end_policy=od.get("window_end_policy", "drain"),
        max_budget_cost=od.get("max_budget_cost"),
        reject_on_slo_miss=bool(od.get("reject_on_slo_miss", True)),
    )
    hd = data.get("hard") or {}
    hard = HardConstraints(
        profile=hd.get("profile"),
        machine=hd.get("machine"),
        policy=hd.get("policy"),
        route=hd.get("route"),
        precision_recipe=hd.get("precision_recipe"),
        ranks=hd.get("ranks"),
        replicas=hd.get("replicas"),
        pp_stages=hd.get("pp_stages"),
        tp_per_stage=hd.get("tp_per_stage"),
        ep=hd.get("ep"),
        cp=hd.get("cp"),
        dp=hd.get("dp"),
        role_mode=hd.get("role_mode"),
        required_input_signatures=tuple(hd.get("required_input_signatures", ())),
        max_chips=hd.get("max_chips"),
        max_sram_bytes_per_chip=hd.get("max_sram_bytes_per_chip"),
        min_kv_slots_per_replica=hd.get("min_kv_slots_per_replica"),
    )
    dd = data.get("domain") or {}
    domain = SearchDomain(
        allowed_role_modes=tuple(dd.get("allowed_role_modes", ("aggregated", "disaggregated"))),
        allowed_policies=tuple(dd.get("allowed_policies", ())),
        allowed_routes=tuple(dd.get("allowed_routes", ())),
        max_replicas=dd.get("max_replicas"),
        max_candidates_evaluated=int(dd.get("max_candidates_evaluated", 256)),
        preferences=tuple(dd.get("preferences", ("minimize-misses", "minimize-p99", "minimize-chips", "maximize-goodput"))),
        require_calibrated_hardware=bool(dd.get("require_calibrated_hardware", False)),
        bootstrap_replicates=int(dd.get("bootstrap_replicates", 200)),
    )
    return ServiceRequirements(
        model=data["model"],
        arrivals=tuple(ArrivalEvent(**a) for a in data["arrivals"]),
        objectives=objs,
        capabilities=capabilities_from_dict(data["capabilities"]),
        hard=hard,
        domain=domain,
        closed_loop_concurrency=data.get("closed_loop_concurrency"),
    )
