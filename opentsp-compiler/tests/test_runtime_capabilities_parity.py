"""Regression tests for runtime_capabilities_record calibration, typing, and configurator parity."""

from __future__ import annotations

from decimal import Decimal
import unittest

from tspc import evaluation as E
from tspc import machine
from tspc.contracts import digest


class RuntimeCapabilitiesRecordTests(unittest.TestCase):
    def test_calibrated_domain_preserved_narrowed_and_never_widened(self):
        for profile in ("mini", "ref"):
            target = machine.load(profile)
            snap = {
                "profile": profile,
                "machine": target.sha256,
                "features": ["static-system", "quiescent-run"],
                "calibrated_domain": ["decode_b1", "prefill_32"],
            }
            # Omitting kwarg preserves snapshot restriction.
            rec_keep = E.runtime_capabilities_record(snap)
            self.assertEqual(rec_keep["calibrated_domain"], ["decode_b1", "prefill_32"])
            self.assertEqual(rec_keep["machine"], target.sha256)
            body = {k: v for k, v in rec_keep.items() if k not in ("version", "capabilities_digest")}
            self.assertEqual(rec_keep["capabilities_digest"], digest(body))

            # Narrowing kwarg succeeds.
            rec_narrow = E.runtime_capabilities_record(snap, calibrated_domain=["decode_b1"])
            self.assertEqual(rec_narrow["calibrated_domain"], ["decode_b1"])

            # Widening or disjoint kwarg must raise ValueError.
            with self.assertRaises(ValueError):
                E.runtime_capabilities_record(snap, calibrated_domain=["decode_b1", "other"])
            with self.assertRaises(ValueError):
                E.runtime_capabilities_record(snap, calibrated_domain=["other"])

            # Malformed snapshot or duplicate calibrated_domain must raise ValueError.
            for bad_dom in ("decode_b1", [], [""], ["s", "s"], 123, {"s": 1}):
                with self.subTest(profile=profile, bad_dom=bad_dom), self.assertRaises(ValueError):
                    E.runtime_capabilities_record({**snap, "calibrated_domain": bad_dom})
            with self.assertRaises(ValueError):
                E.runtime_capabilities_record(
                    {"profile": profile, "machine": target.sha256, "features": []},
                    calibrated_domain=["s", "s"],
                )

    def test_strict_max_inflight_features_policy_and_booleans(self):
        target = machine.load("mini")
        base = {"profile": "mini", "machine": target.sha256, "features": ["static-system"]}

        for bad_inf in (True, False, 2.9, "2", 0, -1):
            with self.subTest(bad_inf=bad_inf), self.assertRaises(ValueError):
                E.runtime_capabilities_record({**base, "max_inflight": bad_inf})
            with self.subTest(kw_bad_inf=bad_inf), self.assertRaises(ValueError):
                E.runtime_capabilities_record(base, max_inflight=bad_inf)

        for bad_feat in ("abc", b"abc", None, 123, {"a": 1}, [""], ["a", "a"]):
            with self.subTest(bad_feat=bad_feat), self.assertRaises(ValueError):
                E.runtime_capabilities_record({**base, "features": bad_feat})

        for bad_policy in (123, True, "unknown"):
            with self.subTest(bad_policy=bad_policy), self.assertRaises(ValueError):
                E.runtime_capabilities_record({**base, "policy": bad_policy})

        with self.assertRaises(ValueError):
            E.runtime_capabilities_record(base, supports_disaggregated_kv_transfer="false")
        with self.assertRaises(ValueError):
            E.runtime_capabilities_record(base, overlap="false", max_inflight=2, buffer_versions=2)
        with self.assertRaises(ValueError):
            E.runtime_capabilities_record(base, overlap=False, active_class="pipeline")

    def test_strict_finite_real_timing_and_cost_inputs(self):
        base = {"profile": "mini", "features": []}
        for bad in (float("nan"), float("inf"), float("-inf"), True, False, "1", Decimal("NaN"), Decimal("Infinity")):
            with self.subTest(field="cost_per_chip_unit", bad=bad), self.assertRaises(ValueError):
                E.runtime_capabilities_record(base, cost_per_chip_unit=bad)
            with self.subTest(field="kv_transfer_overhead", bad=bad), self.assertRaises(ValueError):
                E.runtime_capabilities_record(base, kv_transfer_overhead=bad)
            with self.subTest(field="startup_delay", bad=bad), self.assertRaises(ValueError):
                E.runtime_capabilities_record(base, startup_delay=bad)
            with self.subTest(field="drain_time", bad=bad), self.assertRaises(ValueError):
                E.runtime_capabilities_record(base, drain_time=bad)
            with self.subTest(field="kv_transfer_bw_bytes_per_unit", bad=bad), self.assertRaises(ValueError):
                E.runtime_capabilities_record(base, kv_transfer_bw_bytes_per_unit=bad)
            with self.subTest(field="state_conversion_cost", bad=bad), self.assertRaises(ValueError):
                E.runtime_capabilities_record(base, state_conversion_cost=bad)

    def test_input_signatures_preserved_and_strictly_validated(self):
        sig = {"name": "x", "shape": [2, 2], "dtype": "float32"}
        rec = E.runtime_capabilities_record({"profile": "mini", "features": [], "input_signatures": [sig]})
        self.assertEqual(rec["input_signatures"], [sig])

        # Dynamic extent -1 is valid; < -1, bool, float, empty name, bad dtype, duplicate name rejected.
        dyn = {"name": "x", "shape": [-1, 2], "dtype": "float32"}
        self.assertEqual(
            E.runtime_capabilities_record({"profile": "mini", "features": []}, input_signatures=[dyn])["input_signatures"],
            [dyn],
        )
        for bad_sigs in (
            [{"name": "x", "shape": [True, 2], "dtype": "float32"}],
            [{"name": "x", "shape": [2.9], "dtype": "float32"}],
            [{"name": "x", "shape": [-2], "dtype": "float32"}],
            [{"name": "", "shape": [2], "dtype": "float32"}],
            [{"name": "x", "shape": [2], "dtype": ""}],
            [{"name": "x", "shape": [2], "dtype": "float32"}, {"name": "x", "shape": [2], "dtype": "float32"}],
            "x",
            [123],
        ):
            with self.subTest(bad_sigs=bad_sigs), self.assertRaises(ValueError):
                E.runtime_capabilities_record({"profile": "mini", "features": []}, input_signatures=bad_sigs)

    def test_configurator_planner_flags_outside_calibrated_domain(self):
        from opentsp_configurator.contracts import (
            ArrivalEvent,
            CandidateEvaluation,
            ObservationDefinition,
            ScenarioCost,
            ServiceObjectives,
            ServiceRequirements,
            capabilities_from_dict,
        )
        from opentsp_configurator.planner import configure

        target = machine.load("mini")
        snap = {
            "profile": "mini",
            "machine": target.sha256,
            "features": ["static-system", "quiescent-run"],
            "calibrated_domain": ["in_domain"],
            "input_signatures": [{"name": "x", "shape": [2, 2], "dtype": "float32"}],
        }
        # End-to-end: restricted snapshot -> runtime_capabilities_record -> capabilities_from_dict -> configure.
        cap_rec = E.runtime_capabilities_record(snap, available_chips=2)
        caps = capabilities_from_dict(cap_rec)
        self.assertEqual(caps.calibrated_domain, ("in_domain",))

        cand = CandidateEvaluation(
            deployment_id="d1",
            source="a" * 64,
            machine=target.sha256,
            profile="mini",
            attained_level="E2",
            evidence_domain="ISS",
            ranks=1,
            pp_stages=1,
            tp_per_stage=1,
            requires=("static-system", "quiescent-run"),
            input_signatures=({"name": "x", "shape": [2, 2], "dtype": "float32"},),
            scenario_costs={"in_domain": ScenarioCost("in_domain", single_pass_duration=10), "out_domain": ScenarioCost("out_domain", single_pass_duration=10)},
        )
        objs = ServiceObjectives(
            population="mini",
            ttft_obs=ObservationDefinition("ttft", "start", "first", "device_cycles", "device_cycles"),
            ttft_limit=100,
        )
        req_in = ServiceRequirements(
            model="m",
            objectives=objs,
            capabilities=caps,
            arrivals=(ArrivalEvent("a1", 0.0, scenario="in_domain"),),
        )
        rep_in = configure([cand], req_in)
        self.assertNotIn("outside_calibrated_domain", rep_in.provisional_reasons)

        req_out = ServiceRequirements(
            model="m",
            objectives=objs,
            capabilities=caps,
            arrivals=(ArrivalEvent("a2", 0.0, scenario="out_domain"),),
        )
        rep_out = configure([cand], req_out)
        self.assertTrue(rep_out.provisional)
        self.assertIn("outside_calibrated_domain", rep_out.provisional_reasons)


if __name__ == "__main__":
    unittest.main()
