"""Production whole-deployment evidence validation for OpenTSP multi-stage executions."""

from collections.abc import Mapping
from dataclasses import dataclass
import re
from types import MappingProxyType

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HOP_INT_KEYS = ("from_chip", "from_link", "to_chip", "to_link", "from_rack", "to_rack")


def _strict_int(value, *, minimum=0):
    return type(value) is int and value >= minimum


def _is_sha256(value):
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def _validate_hardware_hop(hop, *, context="hardware_transfers"):
    if not isinstance(hop, Mapping):
        raise ValueError(f"{context} entries must be mappings")
    for key in _HOP_INT_KEYS:
        if key not in hop or not _strict_int(hop[key], minimum=0):
            raise ValueError(f"{context} entry missing valid non-negative int {key!r}")
    u, lu = hop["from_chip"], hop["from_link"]
    v, lv = hop["to_chip"], hop["to_link"]
    rk_from, rk_to = hop["from_rack"], hop["to_rack"]
    if rk_from != u // 256 or rk_to != v // 256 or rk_from == rk_to:
        raise ValueError(f"{context} entry has invalid rack ids for chips {u}->{v}: {rk_from}->{rk_to}")
    if not (11 <= lu < 16 and 11 <= lv < 16):
        raise ValueError(f"{context} entry must use inter-rack links 11..15 (got {lu}, {lv})")
    return MappingProxyType({k: hop[k] for k in hop})


@dataclass(frozen=True)
class DeploymentExpectation:
    """What a deployment must have done, from sources other than its report.

    A report agrees with itself however it was edited, so every claim is joined to
    the deployment manifest, the supplied weights and an output oracle instead.
    Fields are indexed by stage; `output_sha256` by step, then stage.
    """

    placement: tuple[tuple[int, ...], ...]
    weight_fingerprints: tuple[str, ...]
    state_tensors: tuple[int, ...]
    stage_cycles: tuple[int, ...]
    output_sha256: tuple[tuple[str, ...], ...]
    # Verified inter-rack hops of a hardware C2C deployment, as in the compiled
    # manifest's `inter_rack_links`. None means the host forwards boundaries.
    hardware_transfers: tuple[Mapping[str, int], ...] | None = None
    # Optional independently pre-declared completion and state verification requirements.
    # Leave as None only for legacy callers; `qualify_loaded_deployment` populates all of them.
    expected_status: str | None = None
    persistent_row_comparisons: int | None = None
    changed_state_comparisons: int | None = None
    state_names: tuple[tuple[str, ...], ...] | None = None
    oracle: str | None = None
    require_completion_fields: bool = False
    state_row_sha256: tuple[tuple[Mapping[str, str], ...], ...] | None = None
    first_row_sha256: tuple[Mapping[str, str], ...] | None = None
    expected_profile: str | None = None
    expected_physical_hardware: bool | None = None
    expected_independent_source_oracle: bool | None = None

    def __post_init__(self):
        stages = len(self.placement)
        chips = [chip for stage in self.placement for chip in stage]
        if not all(self.placement) or not all(_strict_int(c) for c in chips) or len(set(chips)) != len(chips):
            raise ValueError("expected placement must give every stage its own chips")
        if {len(self.weight_fingerprints), len(self.state_tensors), len(self.stage_cycles)} != {stages}:
            raise ValueError("deployment expectation must cover every stage")
        if not self.output_sha256 or any(len(step) != stages for step in self.output_sha256):
            raise ValueError("deployment expectation must cover every stage output on every step")
        hashes = [*self.weight_fingerprints, *(sha for step in self.output_sha256 for sha in step)]
        if not all(_is_sha256(sha) for sha in hashes):
            raise ValueError("deployment expectation needs SHA-256 digests")
        if not all(_strict_int(n) for n in self.state_tensors) or not all(
            _strict_int(n, minimum=1) for n in self.stage_cycles
        ):
            raise ValueError("invalid expected state or cycle count")
        if self.hardware_transfers is not None:
            frozen_hops = tuple(_validate_hardware_hop(h) for h in self.hardware_transfers)
            object.__setattr__(self, "hardware_transfers", frozen_hops)
        if self.expected_status is not None and self.expected_status != "complete":
            raise ValueError(f"invalid expected_status: {self.expected_status!r}")
        if self.persistent_row_comparisons is not None and not _strict_int(self.persistent_row_comparisons, minimum=0):
            raise ValueError("invalid expected persistent_row_comparisons")
        if self.changed_state_comparisons is not None and not _strict_int(self.changed_state_comparisons, minimum=0):
            raise ValueError("invalid expected changed_state_comparisons")
        if self.state_names is not None:
            if len(self.state_names) != stages:
                raise ValueError("state_names must cover every stage")
            for sid, names in enumerate(self.state_names):
                if (
                    not isinstance(names, tuple)
                    or len(names) != self.state_tensors[sid]
                    or not all(isinstance(n, str) and bool(n) for n in names)
                    or len(set(names)) != len(names)
                ):
                    raise ValueError(f"invalid expected state_names for stage {sid}")
        if self.oracle is not None and not (isinstance(self.oracle, str) and bool(self.oracle)):
            raise ValueError("invalid expected oracle")
        if type(self.require_completion_fields) is not bool:
            raise ValueError("require_completion_fields must be a boolean")
        if self.expected_profile is not None and not (
            isinstance(self.expected_profile, str) and bool(self.expected_profile)
        ):
            raise ValueError("invalid expected_profile")
        if self.expected_physical_hardware is not None and type(self.expected_physical_hardware) is not bool:
            raise ValueError("expected_physical_hardware must be a boolean")
        if self.expected_independent_source_oracle is not None and type(
            self.expected_independent_source_oracle
        ) is not bool:
            raise ValueError("expected_independent_source_oracle must be a boolean")
        if self.state_row_sha256 is not None:
            steps = len(self.output_sha256)
            if len(self.state_row_sha256) != steps or any(len(step) != stages for step in self.state_row_sha256):
                raise ValueError("state_row_sha256 must cover every (step, stage)")
            frozen_steps = []
            for step_idx, step_maps in enumerate(self.state_row_sha256):
                frozen_stages = []
                for sid, smap in enumerate(step_maps):
                    if not isinstance(smap, Mapping) or len(smap) != self.state_tensors[sid]:
                        raise ValueError(f"invalid state_row_sha256 map on stage {sid} step {step_idx}")
                    if self.state_names is not None and set(smap.keys()) != set(self.state_names[sid]):
                        raise ValueError(
                            f"state_row_sha256 keys disagree with state_names on stage {sid} step {step_idx}"
                        )
                    if not all(isinstance(k, str) and bool(k) and _is_sha256(v) for k, v in smap.items()):
                        raise ValueError(f"invalid state_row_sha256 digest on stage {sid} step {step_idx}")
                    frozen_stages.append(MappingProxyType(dict(smap)))
                frozen_steps.append(tuple(frozen_stages))
            object.__setattr__(self, "state_row_sha256", tuple(frozen_steps))
        if self.first_row_sha256 is not None:
            if len(self.first_row_sha256) != stages:
                raise ValueError("first_row_sha256 must cover every stage")
            frozen_first = []
            for sid, fmap in enumerate(self.first_row_sha256):
                if not isinstance(fmap, Mapping) or len(fmap) != self.state_tensors[sid]:
                    raise ValueError(f"invalid first_row_sha256 map on stage {sid}")
                if self.state_names is not None and set(fmap.keys()) != set(self.state_names[sid]):
                    raise ValueError(f"first_row_sha256 keys disagree with state_names on stage {sid}")
                if not all(isinstance(k, str) and bool(k) and _is_sha256(v) for k, v in fmap.items()):
                    raise ValueError(f"invalid first_row_sha256 digest on stage {sid}")
                frozen_first.append(MappingProxyType(dict(fmap)))
            object.__setattr__(self, "first_row_sha256", tuple(frozen_first))

    def _has_modern_fields(self):
        return any((
            self.require_completion_fields,
            self.expected_status is not None,
            self.persistent_row_comparisons is not None,
            self.changed_state_comparisons is not None,
            self.state_names is not None,
            self.oracle is not None,
            self.state_row_sha256 is not None,
            self.first_row_sha256 is not None,
            self.expected_profile is not None,
            self.expected_physical_hardware is not None,
            self.expected_independent_source_oracle is not None,
        ))

    def to_dict(self):
        return {
            "placement": [list(stage) for stage in self.placement],
            "weight_fingerprints": list(self.weight_fingerprints),
            "state_tensors": list(self.state_tensors),
            "stage_cycles": list(self.stage_cycles),
            "output_sha256": [list(step) for step in self.output_sha256],
            "hardware_transfers": None if self.hardware_transfers is None else [dict(h) for h in self.hardware_transfers],
            "expected_status": self.expected_status,
            "persistent_row_comparisons": self.persistent_row_comparisons,
            "changed_state_comparisons": self.changed_state_comparisons,
            "state_names": None if self.state_names is None else [list(s) for s in self.state_names],
            "oracle": self.oracle,
            "require_completion_fields": self.require_completion_fields,
            "state_row_sha256": (
                None
                if self.state_row_sha256 is None
                else [[dict(m) for m in step] for step in self.state_row_sha256]
            ),
            "first_row_sha256": (
                None if self.first_row_sha256 is None else [dict(m) for m in self.first_row_sha256]
            ),
            "expected_profile": self.expected_profile,
            "expected_physical_hardware": self.expected_physical_hardware,
            "expected_independent_source_oracle": self.expected_independent_source_oracle,
        }

    @classmethod
    def from_dict(cls, data):
        transfers = data["hardware_transfers"]
        if transfers is not None and (
            not isinstance(transfers, (list, tuple)) or not all(isinstance(h, Mapping) for h in transfers)
        ):
            raise ValueError("hardware_transfers must be null or a sequence of mappings")
        state_names = data.get("state_names")
        if state_names is not None:
            if not isinstance(state_names, (list, tuple)) or not all(
                isinstance(s, (list, tuple)) for s in state_names
            ):
                raise ValueError("state_names must be a sequence of string sequences")
            state_names = tuple(tuple(s) for s in state_names)
        state_row_sha256 = data.get("state_row_sha256")
        if state_row_sha256 is not None:
            if not isinstance(state_row_sha256, (list, tuple)) or not all(
                isinstance(step, (list, tuple)) and all(isinstance(m, Mapping) for m in step)
                for step in state_row_sha256
            ):
                raise ValueError("state_row_sha256 must be a nested sequence of mappings")
            state_row_sha256 = tuple(tuple(MappingProxyType(dict(m)) for m in step) for step in state_row_sha256)
        first_row_sha256 = data.get("first_row_sha256")
        if first_row_sha256 is not None:
            if not isinstance(first_row_sha256, (list, tuple)) or not all(
                isinstance(m, Mapping) for m in first_row_sha256
            ):
                raise ValueError("first_row_sha256 must be a sequence of mappings")
            first_row_sha256 = tuple(MappingProxyType(dict(m)) for m in first_row_sha256)
        return cls(
            placement=tuple(map(tuple, data["placement"])),
            weight_fingerprints=tuple(data["weight_fingerprints"]),
            state_tensors=tuple(data["state_tensors"]),
            stage_cycles=tuple(data["stage_cycles"]),
            output_sha256=tuple(map(tuple, data["output_sha256"])),
            hardware_transfers=None if transfers is None else tuple(MappingProxyType(dict(h)) for h in transfers),
            expected_status=data.get("expected_status"),
            persistent_row_comparisons=data.get("persistent_row_comparisons"),
            changed_state_comparisons=data.get("changed_state_comparisons"),
            state_names=state_names,
            oracle=data.get("oracle"),
            require_completion_fields=data.get("require_completion_fields", False),
            state_row_sha256=state_row_sha256,
            first_row_sha256=first_row_sha256,
            expected_profile=data.get("expected_profile"),
            expected_physical_hardware=data.get("expected_physical_hardware"),
            expected_independent_source_oracle=data.get("expected_independent_source_oracle"),
        )


def _validate_state_rows(rows, *, sid, step, expected_count, expected_names, expected_state_shas,
                         expected_first_shas, allow_non_persistent, first_row_by_key, prev_state_sha_by_key):
    if not isinstance(rows, list):
        raise ValueError(f"state_rows must be a list on stage {sid} step {step}")
    if len(rows) != expected_count:
        raise ValueError(
            f"state_rows count mismatch on stage {sid} step {step}: got {len(rows)}, expected {expected_count}"
        )
    seen_names = set()
    persistent_checked = 0
    changed_checked = 0
    changed_count = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"state_row must be a dict on stage {sid} step {step}")
        name = row.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"invalid state_row name on stage {sid} step {step}")
        if name in seen_names:
            raise ValueError(f"duplicate state_row {name!r} on stage {sid} step {step}")
        seen_names.add(name)
        p_chk = row.get("persistent_row_checked")
        c_chk = row.get("changed_checked")
        chg = row.get("changed")
        if type(p_chk) is not bool or type(c_chk) is not bool or type(chg) is not bool:
            raise ValueError(f"state_row flags must be booleans for {name!r} on stage {sid} step {step}")
        first_sha = row.get("first_row_sha256")
        state_sha = row.get("state_sha256")
        if not _is_sha256(first_sha) or not _is_sha256(state_sha):
            raise ValueError(f"invalid state_row SHA-256 for {name!r} on stage {sid} step {step}")
        if expected_state_shas is not None and expected_state_shas.get(name) != state_sha:
            raise ValueError(f"state_row state_sha256 disagrees with oracle for {name!r} on stage {sid} step {step}")
        if expected_first_shas is not None and expected_first_shas.get(name) != first_sha:
            raise ValueError(
                f"state_row first_row_sha256 disagrees with oracle for {name!r} on stage {sid} step {step}"
            )
        key = (sid, name)
        if step == 0:
            if p_chk or c_chk or chg:
                raise ValueError(f"step 0 state_row {name!r} on stage {sid} cannot claim cross-step comparison")
            first_row_by_key[key] = first_sha
        else:
            if key not in first_row_by_key or key not in prev_state_sha_by_key:
                raise ValueError(f"state_row {name!r} on stage {sid} step {step} missing prior step row")
            if not allow_non_persistent and not p_chk:
                raise ValueError(f"state_row {name!r} on stage {sid} step {step} missing persistent row check")
            if p_chk and first_sha != first_row_by_key[key]:
                raise ValueError(f"persistent first-row digest changed for {name!r} on stage {sid} step {step}")
            if not c_chk:
                raise ValueError(f"state_row {name!r} on stage {sid} step {step} missing changed-state check")
            actually_changed = state_sha != prev_state_sha_by_key[key]
            if chg != actually_changed:
                raise ValueError(
                    f"state_row changed={chg} contradicts state_sha256 transition for {name!r} on stage {sid} step {step}"
                )
        prev_state_sha_by_key[key] = state_sha
        persistent_checked += int(p_chk)
        changed_checked += int(c_chk)
        changed_count += int(chg)
    if expected_names is not None and seen_names != set(expected_names):
        raise ValueError(f"state_rows names disagree with compiled state layout on stage {sid} step {step}")
    if expected_state_shas is not None and seen_names != set(expected_state_shas.keys()):
        raise ValueError(f"state_rows names disagree with oracle state_row_sha256 on stage {sid} step {step}")
    if expected_first_shas is not None and seen_names != set(expected_first_shas.keys()):
        raise ValueError(f"state_rows names disagree with oracle first_row_sha256 on stage {sid} step {step}")
    return persistent_checked, changed_checked, changed_count


def validate_complete_evidence(report, *, required_chips, expected):
    """Validate a whole-deployment report against an independent `DeploymentExpectation`."""
    if not isinstance(report, dict):
        raise ValueError("evidence report must be a dictionary")
    if not isinstance(expected, DeploymentExpectation):
        raise ValueError("a report cannot certify itself: an independent DeploymentExpectation is required")

    for name in (
        "chips",
        "stages",
        "steps",
        "loaded_stages",
        "stage_executions",
        "stage_output_comparisons",
        "state_comparisons",
    ):
        if not _strict_int(report.get(name), minimum=1):
            raise ValueError(f"invalid whole-deployment count: {name}")

    chips = report["chips"]
    stages = report["stages"]
    steps = report["steps"]
    if chips != required_chips or stages < 2 or steps < 2:
        raise ValueError("qualification needs the required chip count and repeated multistage execution")

    if stages != len(expected.placement) or steps != len(expected.output_sha256):
        raise ValueError("report does not cover the expected stages and steps")
    executions = stages * steps
    if (
        report["loaded_stages"] != stages
        or report["stage_executions"] != executions
        or report["stage_output_comparisons"] != executions
    ):
        raise ValueError("all loaded stages must execute and compare on every step")

    for name in (
        "persistent_state_verified",
        "distinct_stage_weights",
        "relocated_bundle",
        "full_deployment_execution",
        "passed",
    ):
        if report.get(name) is not True:
            raise ValueError(f"incomplete whole-deployment evidence: {name}")

    enforce_modern = expected._has_modern_fields()
    if enforce_modern or "status" in report:
        want_status = expected.expected_status or "complete"
        if not isinstance(report.get("status"), str) or report.get("status") != want_status:
            raise ValueError(f"incomplete or contradictory status: {report.get('status')!r} != {want_status!r}")

    if "skipped" in report:
        skipped = report["skipped"]
        if not (skipped is None or skipped is False or (isinstance(skipped, list) and len(skipped) == 0)):
            raise ValueError(f"skipped execution cannot qualify a whole deployment: {skipped!r}")

    if "cleanup_errors" in report:
        cleanup = report["cleanup_errors"]
        if not (isinstance(cleanup, list) and len(cleanup) == 0):
            raise ValueError(f"cleanup_errors prevent qualifying a whole deployment: {cleanup!r}")

    if expected.require_completion_fields or "distinct_chips" in report:
        distinct = report.get("distinct_chips")
        if not _strict_int(distinct, minimum=1) or distinct != required_chips:
            raise ValueError(f"distinct_chips mismatch: {distinct!r} != {required_chips}")

    if expected.oracle is not None:
        if report.get("oracle") != expected.oracle:
            raise ValueError(f"oracle mismatch: {report.get('oracle')!r} != {expected.oracle!r}")
    elif "oracle" in report and not (isinstance(report["oracle"], str) and bool(report["oracle"])):
        raise ValueError(f"invalid oracle field: {report['oracle']!r}")

    if expected.expected_physical_hardware is not None:
        if report.get("physical_hardware") is not expected.expected_physical_hardware:
            raise ValueError(
                f"physical_hardware mismatch: {report.get('physical_hardware')!r} != {expected.expected_physical_hardware!r}"
            )
    elif "physical_hardware" in report and type(report["physical_hardware"]) is not bool:
        raise ValueError(f"physical_hardware must be a boolean: {report['physical_hardware']!r}")

    if expected.expected_independent_source_oracle is not None:
        if report.get("independent_source_oracle") is not expected.expected_independent_source_oracle:
            raise ValueError(
                f"independent_source_oracle mismatch: {report.get('independent_source_oracle')!r} != "
                f"{expected.expected_independent_source_oracle!r}"
            )
    elif "independent_source_oracle" in report and type(report["independent_source_oracle"]) is not bool:
        raise ValueError(f"independent_source_oracle must be a boolean: {report['independent_source_oracle']!r}")

    if expected.expected_profile is not None:
        if not isinstance(report.get("profile"), str) or report.get("profile") != expected.expected_profile:
            raise ValueError(f"profile mismatch: {report.get('profile')!r} != {expected.expected_profile!r}")
    elif "profile" in report and not (isinstance(report["profile"], str) and bool(report["profile"])):
        raise ValueError(f"invalid profile field: {report['profile']!r}")

    boundary_transport = report.get("boundary_transport")
    if boundary_transport not in ("host_mediated", "hardware_c2c"):
        raise ValueError(f"invalid or missing boundary_transport: {boundary_transport!r}")
    if "transport" in report and report["transport"] != boundary_transport:
        raise ValueError(
            f"contradictory transport {report['transport']!r} vs boundary_transport {boundary_transport!r}"
        )
    if boundary_transport == "host_mediated":
        if expected.require_completion_fields and "hardware_rack_crossings" not in report:
            raise ValueError("missing required hardware_rack_crossings on host_mediated report")
        for bad_key in ("rack_crossings", "hardware_rack_crossings"):
            if bad_key in report:
                val = report[bad_key]
                if not (type(val) is int and val == 0):
                    raise ValueError(f"host_mediated deployment cannot claim non-zero {bad_key}: {val!r}")
        if "cross_rack_transfers" in report:
            transfers_val = report["cross_rack_transfers"]
            if not (isinstance(transfers_val, list) and len(transfers_val) == 0):
                raise ValueError(
                    f"host_mediated deployment cannot claim cross_rack_transfers: {transfers_val!r}"
                )
        if expected.hardware_transfers is not None:
            raise ValueError("hardware C2C deployment reported as host_mediated")
    else:
        if expected.hardware_transfers is None:
            raise ValueError("hardware_c2c claimed for a deployment without verified C2C transfers")
        transfers = [dict(h) for h in expected.hardware_transfers]
        if required_chips > 256 and not transfers:
            raise ValueError("hardware_c2c deployment >256 chips requires verified rack crossings")
        got_transfers = report.get("cross_rack_transfers")
        if not isinstance(got_transfers, list) or len(got_transfers) != len(transfers):
            raise ValueError("cross_rack_transfers disagree with the verified routes")
        for h in got_transfers:
            _validate_hardware_hop(h, context="cross_rack_transfers")
        if got_transfers != transfers:
            raise ValueError("cross_rack_transfers disagree with the verified routes")
        crossings = report.get("hardware_rack_crossings")
        if type(crossings) is not int or crossings != len(transfers):
            raise ValueError("hardware_rack_crossings disagrees with the verified routes")
        if "rack_crossings" in report:
            rc = report["rack_crossings"]
            if type(rc) is not int or rc != len(transfers):
                raise ValueError("rack_crossings disagrees with the verified routes")

    wfps = report.get("weight_fingerprints")
    if (
        not isinstance(wfps, list)
        or len(wfps) != stages
        or not all(isinstance(fp, str) and bool(fp) for fp in wfps)
        or len(set(wfps)) != stages
    ):
        raise ValueError("weight_fingerprints must contain distinct non-empty digests for every stage")
    if tuple(wfps) != expected.weight_fingerprints:
        raise ValueError("weight_fingerprints disagree with the supplied weights")

    expected_repeat_states = sum(expected.state_tensors) * (steps - 1)
    expected_total_states = sum(expected.state_tensors) * steps
    has_persistent = expected.persistent_row_comparisons is not None or expected.require_completion_fields or (
        "persistent_row_comparisons" in report
    )
    if has_persistent:
        want_persistent = (
            expected.persistent_row_comparisons
            if expected.persistent_row_comparisons is not None
            else expected_repeat_states
        )
        got_persistent = report.get("persistent_row_comparisons")
        if not _strict_int(got_persistent, minimum=0) or got_persistent != want_persistent:
            raise ValueError(
                f"persistent_row_comparisons mismatch: {got_persistent!r} != {want_persistent!r}"
            )
    allow_non_persistent = expected.persistent_row_comparisons == 0

    has_changed = expected.changed_state_comparisons is not None or expected.require_completion_fields or (
        "changed_state_comparisons" in report
    )
    if has_changed:
        got_changed = report.get("changed_state_comparisons")
        if expected.changed_state_comparisons is not None:
            if not _strict_int(got_changed, minimum=0) or got_changed != expected.changed_state_comparisons:
                raise ValueError(
                    f"changed_state_comparisons mismatch: {got_changed!r} != {expected.changed_state_comparisons!r}"
                )
        else:
            if not _strict_int(got_changed, minimum=1) or got_changed > expected_repeat_states:
                raise ValueError(
                    f"invalid changed_state_comparisons: {got_changed!r} (expected 1..{expected_repeat_states})"
                )

    records = report.get("instance_records")
    if not isinstance(records, list) or len(records) != executions:
        raise ValueError("instance_records must contain one entry per (step, stage_id) execution")

    seen_pairs = set()
    by_step = {}
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError("each instance_record must be a dict")
        step = rec.get("step")
        sid = rec.get("stage_id")
        if not _strict_int(step, minimum=0) or step >= steps:
            raise ValueError(f"invalid instance_record step: {step!r}")
        if not _strict_int(sid, minimum=0) or sid >= stages:
            raise ValueError(f"invalid instance_record stage_id: {sid!r}")
        pair = (step, sid)
        if pair in seen_pairs:
            raise ValueError(f"duplicate instance_record for step={step}, stage_id={sid}")
        seen_pairs.add(pair)

        phys = rec.get("phys_chips")
        if (
            not isinstance(phys, list)
            or not phys
            or not all(_strict_int(c, minimum=0) for c in phys)
            or len(set(phys)) != len(phys)
        ):
            raise ValueError(f"invalid phys_chips on stage {sid} step {step}")
        if tuple(phys) != expected.placement[sid]:
            raise ValueError(f"phys_chips disagree with the deployed placement on stage {sid} step {step}")
        if rec.get("weight_fingerprint") != wfps[sid]:
            raise ValueError(f"weight_fingerprint mismatch on stage {sid} step {step}")
        if rec.get("output_compared") is not True:
            raise ValueError(f"missing output comparison on stage {sid} step {step}")
        out_sha = rec.get("output_sha256")
        if not _is_sha256(out_sha):
            raise ValueError(f"invalid output_sha256 on stage {sid} step {step}")
        if out_sha != expected.output_sha256[step][sid]:
            raise ValueError(f"output_sha256 disagrees with the oracle on stage {sid} step {step}")
        if not _strict_int(rec.get("cycles"), minimum=1) or rec["cycles"] != expected.stage_cycles[sid]:
            raise ValueError(f"invalid cycles on stage {sid} step {step}")
        if (
            not _strict_int(rec.get("state_comparisons"), minimum=0)
            or rec["state_comparisons"] != expected.state_tensors[sid]
        ):
            raise ValueError(f"invalid state_comparisons on stage {sid} step {step}")
        by_step.setdefault(step, {})[sid] = rec

    device_cycles = report.get("device_cycles")
    if not _strict_int(device_cycles, minimum=1) or device_cycles != sum(rec["cycles"] for rec in records):
        raise ValueError("device_cycles disagrees with the per-instance cycles")

    expected_pairs = {(step, sid) for step in range(steps) for sid in range(stages)}
    if seen_pairs != expected_pairs:
        raise ValueError("instance_records do not form a complete (step, stage_id) bijection")

    require_rows = (
        expected.state_names is not None
        or expected.state_row_sha256 is not None
        or expected.first_row_sha256 is not None
    )
    chips_by_sid = {}
    state_count_by_sid = {}
    total_state_checks = 0
    saw_state_rows = False
    total_row_persistent = 0
    total_row_changed_checked = 0
    total_row_changed = 0
    first_row_by_key = {}
    prev_state_sha_by_key = {}
    for step in range(steps):
        for sid in range(stages):
            rec = by_step[step][sid]
            phys_tuple = tuple(rec["phys_chips"])
            if sid in chips_by_sid and chips_by_sid[sid] != phys_tuple:
                raise ValueError(f"inconsistent phys_chips across steps for stage {sid}")
            chips_by_sid[sid] = phys_tuple

            sc = rec["state_comparisons"]
            if sid in state_count_by_sid and state_count_by_sid[sid] != sc:
                raise ValueError(f"inconsistent state_comparisons across steps for stage {sid}")
            state_count_by_sid[sid] = sc
            total_state_checks += sc

            if require_rows or "state_rows" in rec:
                saw_state_rows = True
                if "state_rows" not in rec:
                    raise ValueError(f"missing state_rows on stage {sid} step {step}")
                p_cnt, cc_cnt, c_cnt = _validate_state_rows(
                    rec["state_rows"],
                    sid=sid,
                    step=step,
                    expected_count=expected.state_tensors[sid],
                    expected_names=None if expected.state_names is None else expected.state_names[sid],
                    expected_state_shas=None if expected.state_row_sha256 is None else expected.state_row_sha256[step][sid],
                    expected_first_shas=None if expected.first_row_sha256 is None else expected.first_row_sha256[sid],
                    allow_non_persistent=allow_non_persistent,
                    first_row_by_key=first_row_by_key,
                    prev_state_sha_by_key=prev_state_sha_by_key,
                )
                if expected.require_completion_fields:
                    if "persistent_row_comparisons" not in rec:
                        raise ValueError(f"missing instance persistent_row_comparisons on stage {sid} step {step}")
                    if "changed_state_comparisons" not in rec:
                        raise ValueError(f"missing instance changed_state_comparisons on stage {sid} step {step}")
                if "persistent_row_comparisons" in rec:
                    rec_p = rec["persistent_row_comparisons"]
                    if not _strict_int(rec_p, minimum=0) or rec_p != p_cnt:
                        raise ValueError(f"instance persistent_row_comparisons mismatch on stage {sid} step {step}")
                if "changed_state_comparisons" in rec:
                    rec_c = rec["changed_state_comparisons"]
                    if not _strict_int(rec_c, minimum=0) or rec_c != c_cnt:
                        raise ValueError(f"instance changed_state_comparisons mismatch on stage {sid} step {step}")
                if "changed_checked_comparisons" in rec:
                    rec_cc = rec["changed_checked_comparisons"]
                    if not _strict_int(rec_cc, minimum=0) or rec_cc != cc_cnt:
                        raise ValueError(f"instance changed_checked_comparisons mismatch on stage {sid} step {step}")
                total_row_persistent += p_cnt
                total_row_changed_checked += cc_cnt
                total_row_changed += c_cnt
            else:
                max_step_rows = 0 if step == 0 else expected.state_tensors[sid]
                if "persistent_row_comparisons" in rec:
                    rec_p = rec["persistent_row_comparisons"]
                    if not _strict_int(rec_p, minimum=0) or rec_p > max_step_rows:
                        raise ValueError(f"invalid instance persistent_row_comparisons on stage {sid} step {step}")
                if "changed_state_comparisons" in rec:
                    rec_c = rec["changed_state_comparisons"]
                    if not _strict_int(rec_c, minimum=0) or rec_c > max_step_rows:
                        raise ValueError(f"invalid instance changed_state_comparisons on stage {sid} step {step}")

            if sid == 0:
                if (
                    rec.get("input_source") != "external"
                    or rec.get("predecessor_stage_id") is not None
                    or rec.get("predecessor_output_sha256") is not None
                ):
                    raise ValueError(f"stage 0 step {step} must declare external input")
            else:
                pred_sid = rec.get("predecessor_stage_id")
                pred_sha = rec.get("predecessor_output_sha256")
                if (
                    rec.get("input_source") != "predecessor_device_output"
                    or not _strict_int(pred_sid, minimum=0)
                    or pred_sid != sid - 1
                    or not _is_sha256(pred_sha)
                    or pred_sha != by_step[step][sid - 1]["output_sha256"]
                ):
                    raise ValueError(
                        f"stage {sid} step {step} lacks valid predecessor_device_output digest chain"
                    )

    if saw_state_rows:
        if has_persistent and total_row_persistent != report["persistent_row_comparisons"]:
            raise ValueError(
                f"state_rows persistent count {total_row_persistent} != {report['persistent_row_comparisons']}"
            )
        if total_row_changed_checked != expected_repeat_states:
            raise ValueError(
                f"state_rows changed_checked count {total_row_changed_checked} != {expected_repeat_states}"
            )
        if has_changed and total_row_changed != report["changed_state_comparisons"]:
            raise ValueError(
                f"state_rows changed count {total_row_changed} != {report['changed_state_comparisons']}"
            )

    chip_union = set()
    chip_count_sum = 0
    for sid in range(stages):
        chip_count_sum += len(chips_by_sid[sid])
        chip_union.update(chips_by_sid[sid])
    if len(chip_union) != chip_count_sum or len(chip_union) != required_chips:
        raise ValueError(
            f"stage phys_chips must partition {required_chips} unique chips (got {len(chip_union)})"
        )

    stateful_sids = [sid for sid, cnt in state_count_by_sid.items() if cnt >= 1]
    if not stateful_sids:
        raise ValueError("at least one stage must maintain verified persistent state")
    if (
        total_state_checks != report["state_comparisons"]
        or total_state_checks != expected_total_states
        or report["state_comparisons"] < len(stateful_sids) * steps
        or report["state_comparisons"] < steps
    ):
        raise ValueError("state_comparisons disagrees with per-instance verified state checks")
