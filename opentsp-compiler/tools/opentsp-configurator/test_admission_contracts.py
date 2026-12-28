"""Standalone pure-stdlib tests for runtime admission integrity, binding, and overlap checks."""

from __future__ import annotations

import sys
import unittest

from opentsp_configurator import admission as adm
from opentsp_configurator.contracts import (
    ArrivalEvent,
    CandidateEvaluation,
    HardConstraints,
    ObservationDefinition,
    RuntimeCapabilitiesSpec,
    ScenarioCost,
    SearchDomain,
    ServiceObjectives,
    ServiceRequirements,
    StageSpec,
    _digest,
)


def _seal(row: dict) -> dict:
    doc = dict(row)
    doc.pop("measurement", None)
    doc["measurement"] = _digest(doc)
    return doc


def _seal_env(payload: dict) -> dict:
    env = dict(payload)
    env.pop("envelope_digest", None)
    env["envelope_digest"] = _digest(adm._envelope_digest_payload(env))
    return env


def _caps(**overrides) -> RuntimeCapabilitiesSpec:
    base = dict(
        profile="mini",
        machine="b" * 64,
        available_chips=4,
        features=("static-system", "quiescent-run", "observe-c2c"),
        transfer_policy="device-resident",
        max_inflight=1,
        buffer_versions=1,
        overlap=False,
        active_class="serial",
        input_signatures=({"name": "x", "shape": [2, 2], "dtype": "float32"},),
        supports_disaggregated_kv_transfer=True,
        kv_transfer_bw_bytes_per_unit=None,
    )
    base.update(overrides)
    return RuntimeCapabilitiesSpec(**base)


def _reqs(*, arrivals=None, hard=None, domain=None, caps=None) -> ServiceRequirements:
    return ServiceRequirements(
        model="m",
        objectives=ServiceObjectives(
            population="mini",
            ttft_obs=ObservationDefinition("ttft", "start", "first", "device_cycles", "device_cycles"),
            ttft_limit=1000,
        ),
        capabilities=caps or _caps(),
        arrivals=arrivals or (ArrivalEvent("a1", 0.0, prompt_tokens=4, output_tokens=1, scenario="s"),),
        hard=hard or HardConstraints(),
        domain=domain or SearchDomain(),
    )


def _raw(**overrides) -> dict:
    base = dict(
        version=2,
        level="E3",
        evidence="ISS",
        evidence_domain="ISS",
        deployment="dep1",
        source="a" * 64,
        machine="b" * 64,
        profile="mini",
        route="static",
        requires=["static-system", "quiescent-run"],
        config={"ranks": 2, "stages": 2, "policy": "device-resident"},
        input_signatures=[{"name": "x", "shape": [2, 2], "dtype": "float32"}],
        scenario="s",
        cycles=100,
    )
    base.update(overrides)
    return _seal(base)


def _cand(*, raw_record=None, **overrides) -> CandidateEvaluation:
    raw = raw_record if raw_record is not None else _raw()
    base = dict(
        profile="mini",
        machine="b" * 64,
        policy="device-resident",
        route="static",
        source="a" * 64,
        deployment_id="dep1",
        ranks=2,
        pp_stages=2,
        tp_per_stage=1,
        requires=("static-system", "quiescent-run"),
        input_signatures=({"name": "x", "shape": [2, 2], "dtype": "float32"},),
        evidence_domain="ISS",
        attained_level="E3",
        measurement=raw["measurement"],
        raw_record=raw,
        scenario_costs={"s": ScenarioCost(scenario="s", single_pass_duration=100)},
    )
    base.update(overrides)
    return CandidateEvaluation(**base)


class StandaloneAdmissionR05Tests(unittest.TestCase):
    def test_no_tspc_or_ml_imports(self):
        forbidden = ("tspc", "numpy", "onnx", "torch", "safetensors")
        loaded = [m for m in sys.modules if any(m == f or m.startswith(f + ".") for f in forbidden)]
        self.assertEqual(loaded, [])

    def test_envelope_with_and_without_scenario_names(self):
        plain = _seal_env(
            {
                "program_identity": "a" * 64,
                "target_sha256": "b" * 64,
                "scheduler_policy": "interval",
                "credits": {"stages": 1},
                "transfer_modes": ["local"],
                "variant_combination": ["default"],
                "population": "mini",
                "single_pass_cycles": 100,
                "initiation_interval": 100,
                "initiation_interval_proved": False,
            }
        )
        self.assertEqual(adm.verify_candidate_legality(_cand(envelope=plain), 1, _reqs()), [])

        with_scenarios = _seal_env({**plain, "scenario_names": ["s"]})
        self.assertEqual(adm.verify_candidate_legality(_cand(envelope=with_scenarios), 1, _reqs()), [])

        # Tampered scenario_names without re-digest must fail INTEGRITY_TAMPERED_ENVELOPE.
        tampered = {**with_scenarios, "scenario_names": ["other"]}
        self.assertIn("INTEGRITY_TAMPERED_ENVELOPE", adm.verify_candidate_legality(_cand(envelope=tampered), 1, _reqs()))

        # Duplicate / empty / non-list scenario_names rejected as malformed.
        for bad_sn in (["s", "s"], [], [""], "s"):
            bad = {**plain, "scenario_names": bad_sn}
            bad["envelope_digest"] = "0" * 64
            with self.subTest(bad_sn=bad_sn):
                self.assertIn(
                    "INTEGRITY_MALFORMED_ENVELOPE",
                    adm.verify_candidate_legality(_cand(envelope=bad), 1, _reqs()),
                )

    def test_ambiguous_and_mismatched_component_raw_records(self):
        # Same scenario duplicated even with identical cycles=100 is rejected.
        dup_same_cycle = _raw(deployment="dep2", source="c" * 64, machine="f" * 64, profile="ref", route="reference")
        reasons = adm.verify_candidate_legality(_cand(component_raw_records=(dup_same_cycle,)), 1, _reqs())
        self.assertIn("INTEGRITY_UNBOUND_EVIDENCE:duplicate_scenario_record", reasons)
        self.assertIn("INTEGRITY_UNBOUND_EVIDENCE:component_identity", reasons)

        # Disjoint valid second scenario with matching identity is accepted.
        extra_ok = _raw(scenario="s2", cycles=120)
        reqs2 = _reqs(
            arrivals=(
                ArrivalEvent("a1", 0.0, prompt_tokens=4, output_tokens=1, scenario="s"),
                ArrivalEvent("a2", 1.0, prompt_tokens=4, output_tokens=1, scenario="s2"),
            )
        )
        cand_ok = _cand(
            component_raw_records=(extra_ok,),
            scenario_costs={
                "s": ScenarioCost(scenario="s", single_pass_duration=100),
                "s2": ScenarioCost(scenario="s2", single_pass_duration=120),
            },
        )
        self.assertEqual(adm.verify_candidate_legality(cand_ok, 1, reqs2), [])

        # Missing measurement on E3 component record rejected.
        no_meas = dict(extra_ok)
        no_meas.pop("measurement")
        self.assertIn(
            "INTEGRITY_UNBOUND_EVIDENCE:measurement",
            adm.verify_candidate_legality(_cand(component_raw_records=(no_meas,)), 1, _reqs()),
        )

    def test_outer_claims_bound_to_raw_record_fields(self):
        self.assertIn(
            "INTEGRITY_UNBOUND_EVIDENCE:pp_stages",
            adm.verify_candidate_legality(_cand(pp_stages=1), 1, _reqs(hard=HardConstraints(pp_stages=1))),
        )
        self.assertIn(
            "INTEGRITY_UNBOUND_EVIDENCE:route",
            adm.verify_candidate_legality(_cand(route="reference"), 1, _reqs(hard=HardConstraints(route="reference"))),
        )
        self.assertIn(
            "INTEGRITY_UNBOUND_EVIDENCE:profile",
            adm.verify_candidate_legality(_cand(raw_record=_raw(profile="ref")), 1, _reqs()),
        )
        self.assertIn(
            "INTEGRITY_UNBOUND_EVIDENCE:requires",
            adm.verify_candidate_legality(
                _cand(raw_record=_raw(requires=["static-system", "quiescent-run", "needs-missing"])),
                1,
                _reqs(),
            ),
        )
        self.assertIn(
            "INTEGRITY_UNBOUND_EVIDENCE:input_signatures",
            adm.verify_candidate_legality(
                _cand(raw_record=_raw(input_signatures=[{"name": "x", "shape": [4, 4], "dtype": "float32"}])),
                1,
                _reqs(),
            ),
        )

    def test_serial_ii_envelope_types_disagg_kv_and_overlap_chips(self):
        # Unproved serial envelope with II=1 for pass=100 rejected.
        bad_serial = _seal_env(
            {
                "program_identity": "a" * 64,
                "target_sha256": "b" * 64,
                "scheduler_policy": "serial",
                "credits": {"s": 1},
                "transfer_modes": ["local"],
                "variant_combination": ["d"],
                "population": "mini",
                "single_pass_cycles": 100,
                "initiation_interval": 1,
                "initiation_interval_proved": False,
            }
        )
        self.assertIn(
            "IMPOSSIBLE_OVERLAP:unproved_envelope",
            adm.verify_candidate_legality(_cand(envelope=bad_serial), 1, _reqs()),
        )

        # String "true" for initiation_interval_proved rejected as malformed.
        bad_bool = {**bad_serial, "initiation_interval_proved": "true"}
        self.assertIn(
            "INTEGRITY_MALFORMED_ENVELOPE",
            adm.verify_candidate_legality(_cand(envelope=bad_bool), 1, _reqs()),
        )

        # Disaggregated kv_transfer_bytes=0 with arrival kv_bytes_per_token>0 and no bw/duration rejected.
        disagg_bad = _cand(
            role="disaggregated",
            prefill_ranks=1,
            decode_ranks=1,
            kv_transfer_duration=None,
            scenario_costs={"s": ScenarioCost(scenario="s", single_pass_duration=100, kv_transfer_bytes=0)},
        )
        req_kv = _reqs(
            arrivals=(ArrivalEvent("a1", 0.0, prompt_tokens=8, output_tokens=2, scenario="s", kv_bytes_per_token=64),)
        )
        self.assertIn("HIDDEN_RESOURCE_DEMAND:unpriced_kv_transfer", adm.verify_candidate_legality(disagg_bad, 1, req_kv))

        # Overlap claim where no stage declares chip occupancy is rejected;
        # a mixed list with a 0-chip transfer stage between compute stages remains legal.
        pipe_caps = _caps(max_inflight=2, buffer_versions=2, overlap=True, active_class="pipeline")
        pipe_bad = _cand(
            overlap=True,
            max_inflight=2,
            buffer_versions=2,
            stages=(StageSpec("p", 50, "r0", chips=0), StageSpec("d", 50, "r1", chips=0)),
        )
        self.assertIn(
            "IMPOSSIBLE_OVERLAP:unproved_stage_resources",
            adm.verify_candidate_legality(pipe_bad, 1, _reqs(caps=pipe_caps)),
        )
        pipe_mixed = _cand(
            overlap=True,
            max_inflight=2,
            buffer_versions=2,
            stages=(StageSpec("p", 40, "r0", chips=1), StageSpec("xfer", 20, "link0", chips=0), StageSpec("d", 40, "r1", chips=1)),
        )
        self.assertEqual(adm.verify_candidate_legality(pipe_mixed, 1, _reqs(caps=pipe_caps)), [])

    def test_valid_disaggregated_paired_components_accepted(self):
        pf_raw = _raw(deployment="dep_pf", config={"ranks": 1, "stages": 1, "policy": "device-resident"}, cycles=60)
        dc_raw = _raw(deployment="dep_dc", config={"ranks": 1, "stages": 1, "policy": "device-resident"}, cycles=40)
        pf = _cand(
            deployment_id="dep_pf",
            ranks=1,
            pp_stages=1,
            raw_record=pf_raw,
            measurement=pf_raw["measurement"],
            scenario_costs={"s": ScenarioCost(scenario="s", single_pass_duration=60)},
        )
        dc = _cand(
            deployment_id="dep_dc",
            ranks=1,
            pp_stages=1,
            raw_record=dc_raw,
            measurement=dc_raw["measurement"],
            scenario_costs={"s": ScenarioCost(scenario="s", single_pass_duration=40)},
        )
        paired = CandidateEvaluation(
            deployment_id="dep_pf+dep_dc",
            source="a" * 64,
            machine="b" * 64,
            profile="mini",
            attained_level="E3",
            evidence_domain="ISS",
            role="disaggregated",
            ranks=2,
            pp_stages=2,
            tp_per_stage=1,
            policy="device-resident",
            route="static",
            requires=("static-system", "quiescent-run"),
            input_signatures=({"name": "x", "shape": [2, 2], "dtype": "float32"},),
            scenario_costs={"s": ScenarioCost(scenario="s", prefill_duration=60, decode_step_duration=40)},
            prefill_ranks=1,
            decode_ranks=1,
            kv_transfer_duration=10,
            component_raw_records=(pf_raw, dc_raw),
            components=(pf, dc),
        )
        self.assertEqual(adm.verify_candidate_legality(paired, 1, _reqs()), [])


if __name__ == "__main__":
    unittest.main()
