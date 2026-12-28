"""Cost-accounting tests covering pure validation controls and live compiled deployments."""

from __future__ import annotations

import base64
import dataclasses
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc import evaluation as E
from tspc import iss
from tspc.contracts import DeploymentConfig, canonical, decode, digest
from tspc.deployment import load
from tspc.pipeline import compile_onnx
from tspc.semantic import import_program


def _mul_add_model(*, with_default_weight=False):
    x = h.make_tensor_value_info("x", T.FLOAT, [2, 2])
    y = h.make_tensor_value_info("y", T.FLOAT, [2, 2])
    if with_default_weight:
        w_val = np.array([3.0, -1.0], dtype=np.float32)
        w = h.make_tensor_value_info("w", T.FLOAT, [2])
        graph = h.make_graph(
            [h.make_node("Mul", ["x", "w"], ["y"])],
            "r05_mul_default",
            [x, w],
            [y],
            [nh.from_array(w_val, "w")],
        )
        return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10), w_val
    z = h.make_tensor_value_info("z", T.FLOAT, [2, 2])
    graph = h.make_graph(
        [h.make_node("Mul", ["x", "y"], ["p"]), h.make_node("Add", ["p", "x"], ["z"])],
        "r05_mul_add",
        [x, y],
        [z],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10), None


def _repack(path: Path, doc: dict):
    payload = canonical(doc)
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


class TestCostAccountingPureControls(unittest.TestCase):
    def _base_req(self, scenarios=None, level="E2"):
        return E.EvaluationRequest(
            program_identity="a" * 64,
            configuration={"profile": "mini"},
            target_snapshot="b" * 64,
            scenario_grid=list(scenarios if scenarios is not None else [E.Scenario("s")]),
            requested_level=level,
        )

    def test_thin_four_field_descriptor_rejected(self):
        thin = {
            "binding": [0],
            "source": "a" * 64,
            "machine": "b" * 64,
            "cycles": 1,
        }
        with TemporaryDirectory(prefix="eval-thin-") as td:
            p = Path(td) / "thin.json"
            ident = _repack(p, thin)
            dep = SimpleNamespace(path=p, identity=ident, cycles=1)
            with self.assertRaises(ValueError):
                E.evaluate_request(
                    self._base_req(),
                    work_flops={"s": 1.0},
                    required_bytes={"s": 1.0},
                    peak_rate=1e6,
                    peak_bw=1e6,
                    deployment=dep,
                )
            with self.assertRaises(ValueError):
                E.evaluate(dep)

            # Even a self-consistent forged E2 record referencing the thin descriptor must fail.
            forged = E.evaluate_request(
                self._base_req(),
                work_flops={"s": 1.0},
                required_bytes={"s": 1.0},
                peak_rate=1e6,
                peak_bw=1e6,
                group_costs=[E.GroupCost(0, 0, 1, ("chip0",))],
            ).to_dict()
            forged["attained_level"] = "E2"
            forged["deployment"] = ident
            with self.assertRaises(ValueError):
                E.verify_evaluation_accounting(forged, deployment=dep)

    def test_scenario_grid_and_cost_key_controls(self):
        # Empty, duplicate, invalid scenario names in evaluate_request.
        for bad_grid in (
            [],
            [E.Scenario("s"), E.Scenario("s")],
            [E.Scenario("")],
            [E.Scenario(123)],
            [{"other": "s"}],
            "s",
        ):
            with self.subTest(bad_grid=bad_grid), self.assertRaises(ValueError):
                E.evaluate_request(
                    self._base_req(scenarios=bad_grid),
                    work_flops={"s": 1.0},
                    required_bytes={"s": 1.0},
                    peak_rate=1e6,
                    peak_bw=1e6,
                )

        # Missing or extra scenario keys in work_flops / required_bytes.
        req2 = self._base_req(scenarios=[E.Scenario("a"), E.Scenario("b")], level="E1")
        for wf, rb in (
            ({"a": 1.0}, {"a": 1.0, "b": 1.0}),
            ({"a": 1.0, "b": 1.0}, {"a": 1.0}),
            ({"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 1.0, "b": 1.0}),
            ({"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 1.0, "c": 1.0}),
            ({"other": 1.0, "b": 1.0}, {"a": 1.0, "b": 1.0}),
        ):
            with self.subTest(wf=wf, rb=rb), self.assertRaises(ValueError):
                E.evaluate_request(req2, work_flops=wf, required_bytes=rb, peak_rate=1e6, peak_bw=1e6)

        good = E.evaluate_request(
            req2,
            work_flops={"a": 10.5, "b": 20.25},
            required_bytes={"a": 4.0, "b": 8.0},
            peak_rate=1e6,
            peak_bw=1e6,
            group_costs=[E.GroupCost(0, 0, 10)],
        ).to_dict()
        self.assertTrue(E.verify_evaluation_accounting(good))
        self.assertTrue(E.verify_evaluation_accounting(good, expected_scenarios=["a", "b"]))

        # Missing, extra, swapped, and wrong expected_scenarios in verify_evaluation_accounting.
        for bad_sc in (
            {},
            {"a": 10.5},
            {"a": 10.5, "b": 20.25, "c": 30.0},
            {"other": 1e9, "b": 20.25},
        ):
            with self.subTest(bad_sc=bad_sc), self.assertRaises(ValueError):
                E.verify_evaluation_accounting({**good, "scenario_costs": bad_sc})
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting(good, expected_scenarios=["a"])
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting(good, expected_scenarios=["a", "b", "c"])
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting(good, expected_scenarios=["a", "a"])

        # Duplicate scenario_names in envelope rejected even with valid digest.
        dup_env = dict(good["envelope"])
        dup_env["scenario_names"] = ["a", "a"]
        dup_env["envelope_digest"] = digest(E._envelope_digest_payload(dup_env))
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting({**good, "envelope": dup_env})

    def test_nan_inf_strings_bool_and_invalid_types_rejected(self):
        bad_values = [
            float("nan"),
            float("inf"),
            float("-inf"),
            "nan",
            "NaN",
            "inf",
            "-inf",
            "100",
            True,
            False,
            np.bool_(True),
            None,
            0,
            0.0,
            -1.0,
            complex(1, 0),
            Decimal("NaN"),
            Decimal("Infinity"),
            Decimal("-Infinity"),
            [],
            {},
        ]
        req = self._base_req(level="E1")
        for bad in bad_values:
            with self.subTest(target="work_flops", bad=bad), self.assertRaises(ValueError):
                E.evaluate_request(req, work_flops={"s": bad}, required_bytes={"s": 1.0}, peak_rate=1e6, peak_bw=1e6)
            with self.subTest(target="required_bytes", bad=bad), self.assertRaises(ValueError):
                E.evaluate_request(req, work_flops={"s": 1.0}, required_bytes={"s": bad}, peak_rate=1e6, peak_bw=1e6)
            with self.subTest(target="peak_rate", bad=bad), self.assertRaises(ValueError):
                E.evaluate_request(req, work_flops={"s": 1.0}, required_bytes={"s": 1.0}, peak_rate=bad, peak_bw=1e6)
            with self.subTest(target="peak_bw", bad=bad), self.assertRaises(ValueError):
                E.evaluate_request(req, work_flops={"s": 1.0}, required_bytes={"s": 1.0}, peak_rate=1e6, peak_bw=bad)

        good_zero_span = E.evaluate_request(
            req,
            work_flops={"s": 1.0},
            required_bytes={"s": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
        ).to_dict()
        self.assertEqual(good_zero_span["elapsed_span_cycles"], 0)
        for bad in bad_values:
            with self.subTest(target="scenario_costs", bad=bad), self.assertRaises(ValueError):
                E.verify_evaluation_accounting({**good_zero_span, "scenario_costs": {"s": bad}})

        # Invalid cycle types on GroupCost / TransferCost / record fields.
        for bad_cyc in (True, False, 1.5, "10", -1, 0):
            with self.subTest(bad_dur=bad_cyc), self.assertRaises(ValueError):
                E.evaluate_request(
                    req,
                    work_flops={"s": 1.0},
                    required_bytes={"s": 1.0},
                    peak_rate=1e6,
                    peak_bw=1e6,
                    group_costs=[E.GroupCost(0, 0, bad_cyc)],
                )
        for bad_start in (True, False, 1.5, "0", -1):
            with self.subTest(bad_start=bad_start), self.assertRaises(ValueError):
                E.evaluate_request(
                    req,
                    work_flops={"s": 1.0},
                    required_bytes={"s": 1.0},
                    peak_rate=1e6,
                    peak_bw=1e6,
                    group_costs=[E.GroupCost(0, bad_start, 5)],
                )

        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting({**good_zero_span, "hardware_claim": True})
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting({**good_zero_span, "hardware_claim": "false"})
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting({**good_zero_span, "overlap_double_counted": "false"})
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting({**good_zero_span, "elapsed_span_cycles": False})

        # Cannot claim E3 or ISS domain in evaluate_request.
        with self.assertRaises(ValueError):
            E.evaluate_request(
                req,
                work_flops={"s": 1.0},
                required_bytes={"s": 1.0},
                peak_rate=1e6,
                peak_bw=1e6,
                evidence_domain="ISS",
            )

    def test_legitimate_fractional_costs_and_scenario_types(self):
        scenarios = [
            E.Scenario("dc", batch_rows=4, token_count=16, context_length=128, state_occupancy=32, distribution="skewed"),
            {"name": "dict_sc", "batch_rows": 2, "token_count": 8},
            SimpleNamespace(name="ns_sc"),
        ]
        req = self._base_req(scenarios=scenarios, level="E1")
        ev = E.evaluate_request(
            req,
            work_flops={"dc": Fraction(3, 2), "dict_sc": Decimal("2.5"), "ns_sc": 100.75},
            required_bytes={"dc": 0.5, "dict_sc": Fraction(5, 4), "ns_sc": Decimal("1.25")},
            peak_rate=1e6,
            peak_bw=1e6,
        )
        self.assertEqual(ev.attained_level, "E1")
        rec = ev.to_dict()
        self.assertAlmostEqual(rec["scenario_costs"]["dc"], 1.5, places=9)
        self.assertAlmostEqual(rec["scenario_costs"]["dict_sc"], 2.5, places=9)
        self.assertAlmostEqual(rec["scenario_costs"]["ns_sc"], 100.75, places=9)
        self.assertTrue(E.verify_evaluation_accounting(rec))
        self.assertTrue(E.verify_evaluation_accounting(json.loads(json.dumps(rec))))

        # Fractional Decimal and Fraction values also accepted directly by verify_evaluation_accounting.
        self.assertTrue(
            E.verify_evaluation_accounting(
                {**rec, "scenario_costs": {"dc": Fraction(3, 2), "dict_sc": Decimal("2.5"), "ns_sc": 100.75}}
            )
        )

        # E0 request remains valid.
        ev0 = E.evaluate_request(
            self._base_req(level="E0"),
            work_flops={"s": 1.0},
            required_bytes={"s": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            evidence_domain="analytical",
        )
        self.assertEqual(ev0.attained_level, "E0")
        self.assertTrue(E.verify_evaluation_accounting(ev0.to_dict()))

        # E1 with explicit group + transfer remains valid.
        ev1 = E.evaluate_request(
            self._base_req(level="E1"),
            work_flops={"s": 1.0},
            required_bytes={"s": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            group_costs=[E.GroupCost(0, 0, 12, ("chip0",)), E.GroupCost(1, 15, 9, ("chip1",))],
            transfer_costs=[E.TransferCost("0->1", 128, 1, 12, 3, "c2c_0_1")],
        )
        self.assertEqual(ev1.attained_level, "E1")
        self.assertEqual(ev1.elapsed_span_cycles, 24)
        self.assertTrue(E.verify_evaluation_accounting(ev1.to_dict()))

        # Pipelined envelope backward compatibility (no scenario_names).
        pipe_env = E.build_execution_envelope(
            program_identity="a" * 64,
            target_sha256="b" * 64,
            scheduler_policy="pipelined",
            credits={"s0": 2, "s1": 2},
            transfer_modes=("c2c",),
            variant_combination=("default",),
            population="mini",
            stage_durations=[12, 9],
            transfer_duration=3,
            independent_resources=True,
            max_inflight=2,
        )
        self.assertTrue(pipe_env.initiation_interval_proved)
        self.assertNotIn("scenario_names", pipe_env.to_dict())


class TestCostAccountingCompiledDescriptors(unittest.TestCase):
    def test_profiles_modes_ranks_and_negative_controls(self):
        rng = np.random.default_rng(505)
        model_ma, _ = _mul_add_model(with_default_weight=False)
        model_def, w_def = _mul_add_model(with_default_weight=True)
        program_ma, _ = import_program(model_ma)

        feeds_ma = {
            "x": rng.standard_normal((2, 2), dtype=np.float32),
            "y": rng.standard_normal((2, 2), dtype=np.float32),
        }
        want_ma = (feeds_ma["x"] * feeds_ma["y"]) + feeds_ma["x"]
        feeds_def = {"x": np.ones((2, 2), dtype=np.float32)}
        want_def = feeds_def["x"] * w_def

        with TemporaryDirectory(prefix="eval-live-") as td:
            top = Path(td)
            compiled_by_profile = {}
            for profile in ("mini", "ref"):
                e0 = E.estimate(program_ma)
                self.assertEqual(e0["level"], "E0")
                for opt in (False, True):
                    for ranks in (1, 2):
                        cfg = DeploymentConfig(profile=profile, ranks=ranks, stages=ranks, optimize=opt)
                        e1 = E.estimate(program_ma, cfg)
                        self.assertEqual(e1["level"], "E1")
                        dep = compile_onnx(model_ma, work_dir=top / f"ma_{profile}_{int(opt)}_r{ranks}", config=cfg)
                        compiled_by_profile[(profile, opt, ranks)] = dep

                        # Pure accounting must NOT invoke iss.load_binding (zero launch side effects).
                        with mock.patch.object(iss, "load_binding", side_effect=AssertionError("must not launch ISS")):
                            facts = E.evaluate(dep)
                            self.assertEqual(facts["level"], "E2")
                            self.assertEqual(facts["profile"], profile)
                            self.assertEqual(facts["cycles"], dep.cycles)
                            raw_doc = decode(dep.path.read_bytes())
                            self.assertEqual(
                                facts["image_bytes"],
                                sum(len(base64.b64decode(o, validate=True)) for o in raw_doc["objects"]),
                            )

                            # Fractional roofline cost above elapsed_span_cycles.
                            roof_target = float(dep.cycles) + 0.25
                            req = E.EvaluationRequest(
                                facts["source"],
                                {"profile": profile},
                                facts["machine"],
                                [E.Scenario("s", batch_rows=1, token_count=4)],
                                requested_level="E3",
                            )
                            ev = E.evaluate_request(
                                req,
                                work_flops={"s": roof_target},
                                required_bytes={"s": 1.0},
                                peak_rate=1e6,
                                peak_bw=1e6,
                                deployment=dep,
                            )
                            self.assertEqual(ev.attained_level, "E2")
                            self.assertEqual(ev.evidence_domain, "scheduled")
                            self.assertEqual(ev.elapsed_span_cycles, dep.cycles)
                            self.assertAlmostEqual(ev.scenario_costs["s"], roof_target, places=9)
                            rec = json.loads(json.dumps(ev.to_dict()))
                            self.assertTrue(E.verify_evaluation_accounting(rec, deployment=dep))
                            self.assertTrue(
                                E.verify_evaluation_accounting(rec, deployment=dep, expected_scenarios=["s"])
                            )

                            # Negative controls on the genuine compiled E2 record.
                            for label, mut in (
                                ("swapped_scenario", {"scenario_costs": {"other": 1e9}}),
                                ("extra_scenario", {"scenario_costs": {"s": roof_target, "extra": roof_target}}),
                                ("empty_scenario", {"scenario_costs": {}}),
                                ("nan_str", {"scenario_costs": {"s": "nan"}}),
                                ("inf_str", {"scenario_costs": {"s": "inf"}}),
                                ("nan_float", {"scenario_costs": {"s": float("nan")}}),
                                ("inf_float", {"scenario_costs": {"s": float("inf")}}),
                                ("bool_cost", {"scenario_costs": {"s": True}}),
                                ("zero_cost", {"scenario_costs": {"s": 0}}),
                                ("below_span", {"scenario_costs": {"s": float(dep.cycles) - 0.5}}),
                                ("e3_claim", {"attained_level": "E3"}),
                                ("iss_domain", {"evidence_domain": "ISS"}),
                                ("hw_claim", {"hardware_claim": True}),
                            ):
                                with self.subTest(profile=profile, opt=opt, ranks=ranks, label=label):
                                    with self.assertRaises(ValueError):
                                        E.verify_evaluation_accounting({**rec, **mut}, deployment=dep)

                            # Stripping scenario_names from E2 envelope (with recomputed digest) must fail.
                            no_sn_env = {k: v for k, v in rec["envelope"].items() if k != "scenario_names"}
                            no_sn_env["envelope_digest"] = digest(E._envelope_digest_payload(no_sn_env))
                            with self.assertRaises(ValueError):
                                E.verify_evaluation_accounting({**rec, "envelope": no_sn_env}, deployment=dep)

                        # Real public load/invoke + E3 observe verification with raw IEEE bytes.
                        with load(dep) as handle:
                            actual = handle.invoke(feeds_ma)
                        self.assertEqual(actual.cycles, dep.cycles)
                        np.testing.assert_allclose(actual.outputs["z"], want_ma, rtol=1e-5, atol=1e-5)
                        e3 = E.observe(dep, feeds_ma, scenario="s")
                        self.assertEqual(e3["level"], "E3")
                        self.assertEqual(e3["evidence"], "ISS")
                        self.assertEqual(e3["cycles"], dep.cycles)

                # Default-weight model: verify raw IEEE bytes and descriptor tampering controls.
                dep_def = compile_onnx(
                    model_def,
                    work_dir=top / f"def_{profile}",
                    config=DeploymentConfig(profile=profile),
                )
                with load(dep_def) as handle:
                    got_def = handle.invoke(feeds_def)
                self.assertEqual(got_def.outputs["y"].tobytes(), want_def.tobytes())
                self.assertEqual(got_def.cycles, dep_def.cycles)

                d = decode(dep_def.path.read_bytes())
                req_def = E.EvaluationRequest(
                    d["source"], {"profile": profile}, d["machine"], [E.Scenario("s")], requested_level="E2"
                )
                # (1) 4-field minimal record with recomputed outer digest.
                thin = {k: d[k] for k in ("binding", "source", "machine")}
                thin["cycles"] = 1
                p_thin = top / f"thin_{profile}.json"
                id_thin = _repack(p_thin, thin)
                dep_thin = dataclasses.replace(dep_def, path=p_thin, identity=id_thin, cycles=1)
                with self.assertRaises(ValueError):
                    E.evaluate_request(
                        req_def, work_flops={"s": 1.0}, required_bytes={"s": 1.0},
                        peak_rate=1e6, peak_bw=1e6, deployment=dep_thin,
                    )

                # (2) Tampered cycles with recomputed outer digest (breaks build_seal).
                bad_cyc = decode(dep_def.path.read_bytes())
                bad_cyc["cycles"] = 1
                p_cyc = top / f"badcyc_{profile}.json"
                id_cyc = _repack(p_cyc, bad_cyc)
                dep_cyc = dataclasses.replace(dep_def, path=p_cyc, identity=id_cyc, cycles=1)
                with self.assertRaises(ValueError):
                    E.evaluate_request(
                        req_def, work_flops={"s": 1.0}, required_bytes={"s": 1.0},
                        peak_rate=1e6, peak_bw=1e6, deployment=dep_cyc,
                    )

                # (3) Tampered default weights with recomputed outer digest (breaks build_seal).
                bad_def = decode(dep_def.path.read_bytes())
                bad_def["defaults"]["w"]["data"] = base64.b64encode(
                    np.array([9.0, 9.0], dtype=np.float32).tobytes()
                ).decode()
                p_def = top / f"baddef_{profile}.json"
                id_def = _repack(p_def, bad_def)
                dep_baddef = dataclasses.replace(dep_def, path=p_def, identity=id_def)
                with self.assertRaises(ValueError):
                    E.evaluate_request(
                        req_def, work_flops={"s": 1.0}, required_bytes={"s": 1.0},
                        peak_rate=1e6, peak_bw=1e6, deployment=dep_baddef,
                    )

                # (4) Tampered object bytes / image_bytes / wrapper cycles.
                bad_obj = decode(dep_def.path.read_bytes())
                raw0 = bytearray(base64.b64decode(bad_obj["objects"][0], validate=True))
                raw0[0] ^= 0xFF
                bad_obj["objects"][0] = base64.b64encode(bytes(raw0)).decode()
                p_obj = top / f"badobj_{profile}.json"
                id_obj = _repack(p_obj, bad_obj)
                dep_obj = dataclasses.replace(dep_def, path=p_obj, identity=id_obj)
                with self.assertRaises(ValueError):
                    E.evaluate_request(
                        req_def, work_flops={"s": 1.0}, required_bytes={"s": 1.0},
                        peak_rate=1e6, peak_bw=1e6, deployment=dep_obj,
                    )
                with self.assertRaises(ValueError):
                    E.evaluate_request(
                        req_def, work_flops={"s": 1.0}, required_bytes={"s": 1.0},
                        peak_rate=1e6, peak_bw=1e6,
                        deployment=dataclasses.replace(dep_def, cycles=dep_def.cycles + 1),
                    )

                # (5) Cross-descriptor mismatch (mini vs ref) rejected.
                other_profile = "ref" if profile == "mini" else "mini"
                if (other_profile, False, 1) in compiled_by_profile:
                    other_dep = compiled_by_profile[(other_profile, False, 1)]
                    this_dep = compiled_by_profile[(profile, False, 1)]
                    this_facts = E.evaluate(this_dep)
                    this_req = E.EvaluationRequest(
                        this_facts["source"], {"profile": profile}, this_facts["machine"],
                        [E.Scenario("s")], requested_level="E2",
                    )
                    this_ev = E.evaluate_request(
                        this_req, work_flops={"s": 1.0}, required_bytes={"s": 1.0},
                        peak_rate=1e6, peak_bw=1e6, deployment=this_dep,
                    ).to_dict()
                    with self.assertRaises(ValueError):
                        E.verify_evaluation_accounting(this_ev, deployment=other_dep)


class TestCostAccountingValidationControls(unittest.TestCase):
    def _req(self, scenarios=None, level="E1", config=None):
        return E.EvaluationRequest(
            program_identity="a" * 64,
            configuration=dict(config if config is not None else {"profile": "mini"}),
            target_snapshot="b" * 64,
            scenario_grid=list(scenarios if scenarios is not None else [E.Scenario("s")]),
            requested_level=level,
        )

    def test_transfer_only_generators_and_resource_intervals(self):
        # Transfer-only positive duration must pass its own verifier (single_pass == 7).
        ev_x = E.evaluate_request(
            self._req(),
            work_flops={"s": 1.0},
            required_bytes={"s": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            transfer_costs=[E.TransferCost("0->1", 4, 1, 0, 7, "link0")],
        )
        self.assertEqual(ev_x.elapsed_span_cycles, 7)
        self.assertEqual(ev_x.envelope.single_pass_cycles, 7)
        self.assertTrue(E.verify_evaluation_accounting(ev_x.to_dict()))

        # Zero-duration transfer-only stays consistent (span=0, single_pass=1).
        ev_z = E.evaluate_request(
            self._req(),
            work_flops={"s": 1.0},
            required_bytes={"s": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            transfer_costs=[E.TransferCost("0->1", 0, 0, 0, 0, "link0")],
        )
        self.assertEqual(ev_z.elapsed_span_cycles, 0)
        self.assertEqual(ev_z.envelope.single_pass_cycles, 1)
        self.assertTrue(E.verify_evaluation_accounting(ev_z.to_dict()))

        # Generator inputs must be materialized once rather than silently drained.
        ev_gen = E.evaluate_request(
            self._req(),
            work_flops={"s": 1.0},
            required_bytes={"s": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            group_costs=(g for g in [E.GroupCost(0, 0, 10, ("chip0",))]),
            transfer_costs=(t for t in [E.TransferCost("0->1", 8, 1, 10, 3, "c2c0")]),
        )
        self.assertEqual(len(ev_gen.group_costs), 1)
        self.assertEqual(len(ev_gen.transfer_costs), 1)
        self.assertEqual(ev_gen.elapsed_span_cycles, 13)
        self.assertTrue(E.verify_evaluation_accounting(ev_gen.to_dict()))

        # Disjoint resources overlapping in time are legal (span=15, single_pass=20).
        ev_disj = E.evaluate_request(
            self._req(),
            work_flops={"s": 1.0},
            required_bytes={"s": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            group_costs=[
                E.GroupCost(0, 0, 10, ("chip0",)),
                E.GroupCost(1, 5, 10, ("chip1",)),
            ],
        )
        self.assertEqual(ev_disj.elapsed_span_cycles, 15)
        self.assertEqual(ev_disj.envelope.single_pass_cycles, 20)
        self.assertTrue(E.verify_evaluation_accounting(ev_disj.to_dict()))

        # Overlapping same-resource uses, duplicate group_id, and bad transfer fields rejected.
        with self.assertRaises(ValueError):
            E.evaluate_request(
                self._req(),
                work_flops={"s": 1.0},
                required_bytes={"s": 1.0},
                peak_rate=1e6,
                peak_bw=1e6,
                group_costs=[
                    E.GroupCost(0, 0, 10, ("chip0",)),
                    E.GroupCost(1, 5, 10, ("chip0",)),
                ],
            )
        with self.assertRaises(ValueError):
            E.evaluate_request(
                self._req(),
                work_flops={"s": 1.0},
                required_bytes={"s": 1.0},
                peak_rate=1e6,
                peak_bw=1e6,
                group_costs=[
                    E.GroupCost(0, 0, 5, ("chip0",)),
                    E.GroupCost(0, 5, 5, ("chip1",)),
                ],
            )
        for bad_t in (
            E.TransferCost("0->1", -4, 1, 0, 5, "link0"),
            E.TransferCost("0->1", 4, -1, 0, 5, "link0"),
            E.TransferCost("0->1", 4, 1, 0, 5, ""),
            E.TransferCost("", 4, 1, 0, 5, "link0"),
        ):
            with self.subTest(bad_t=bad_t), self.assertRaises(ValueError):
                E.evaluate_request(
                    self._req(),
                    work_flops={"s": 1.0},
                    required_bytes={"s": 1.0},
                    peak_rate=1e6,
                    peak_bw=1e6,
                    transfer_costs=[bad_t],
                )

    def test_exact_numeric_decimal_and_large_duration(self):
        ev_tiny = E.evaluate_request(
            self._req(),
            work_flops={"s": Decimal("1e-400")},
            required_bytes={"s": Decimal("1e-400")},
            peak_rate=Decimal("1e-400"),
            peak_bw=Decimal("1e-400"),
        )
        self.assertEqual(ev_tiny.scenario_costs["s"], 1_000_000)
        self.assertTrue(E.verify_evaluation_accounting(ev_tiny.to_dict()))

        ev_huge = E.evaluate_request(
            self._req(),
            work_flops={"s": Decimal("1e400")},
            required_bytes={"s": 1},
            peak_rate=1_000_000,
            peak_bw=1_000_000,
        )
        self.assertEqual(ev_huge.scenario_costs["s"], 10**400)
        self.assertTrue(E.verify_evaluation_accounting(json.loads(json.dumps(ev_huge.to_dict()))))

        big = (1 << 53) + 1
        ev_big = E.evaluate_request(
            self._req(),
            work_flops={"s": 1.0},
            required_bytes={"s": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            group_costs=[E.GroupCost(0, 0, big, ("chip0",))],
        )
        self.assertEqual(ev_big.elapsed_span_cycles, big)
        self.assertEqual(ev_big.scenario_costs["s"], big)
        self.assertTrue(E.verify_evaluation_accounting(ev_big.to_dict()))

    def test_domain_overlap_pricing_and_capabilities_controls(self):
        ev = E.evaluate_request(
            self._req(),
            work_flops={"s": 1.0},
            required_bytes={"s": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            group_costs=[E.GroupCost(0, 0, 100, ("chip0",))],
        ).to_dict()
        for bad_dom in ("ISS", "hardware", "unknown", None):
            with self.subTest(bad_dom=bad_dom), self.assertRaises(ValueError):
                E.verify_evaluation_accounting({**ev, "evidence_domain": bad_dom})

        with self.assertRaises(ValueError):
            E.build_execution_envelope(
                program_identity="a" * 64,
                target_sha256="b" * 64,
                scheduler_policy="pipelined",
                credits={"s0": 2, "s1": 2},
                transfer_modes=("c2c",),
                variant_combination=("d",),
                population="mini",
                stage_durations=[10, 10],
                independent_resources="false",
                max_inflight=2,
            )

        bad_env = dict(ev["envelope"])
        bad_env["scheduler_policy"] = "serial"
        bad_env["initiation_interval"] = 1
        bad_env["initiation_interval_proved"] = False
        bad_env["envelope_digest"] = digest(E._envelope_digest_payload(bad_env))
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting({**ev, "envelope": bad_env})

        # Swapped scenario costs and altered scenario metadata caught.
        req2 = self._req(
            scenarios=[
                E.Scenario("s1", batch_rows=1, context_length=16),
                E.Scenario("s2", batch_rows=4, context_length=64),
            ]
        )
        ev2 = E.evaluate_request(
            req2,
            work_flops={"s1": 120.0, "s2": 200.0},
            required_bytes={"s1": 1.0, "s2": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            group_costs=[E.GroupCost(0, 0, 100, ("chip0",))],
        ).to_dict()
        self.assertTrue(E.verify_evaluation_accounting(ev2, expected_request=req2))
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting({**ev2, "scenario_costs": {"s1": 200.0, "s2": 120.0}})
        alt_req2 = self._req(
            scenarios=[
                E.Scenario("s1", batch_rows=2, context_length=16),
                E.Scenario("s2", batch_rows=4, context_length=64),
            ]
        )
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting(ev2, expected_request=alt_req2)

        # runtime_capabilities_record strictness.
        with self.assertRaises(ValueError):
            E.runtime_capabilities_record({"profile": "mini", "machine": "f" * 64, "features": []})
        with self.assertRaises(ValueError):
            E.runtime_capabilities_record(
                {"profile": "mini", "features": []}, overlap="false", max_inflight=2, buffer_versions=2
            )
        with self.assertRaises(ValueError):
            E.runtime_capabilities_record(
                {"profile": "mini", "features": []}, overlap=False, active_class="pipeline"
            )

    def test_e3_string_identity_and_zero_length_numeric(self):
        s1 = np.array(["".join(["hel", "lo"]), "".join(["wor", "ld"])], dtype=object)
        s2 = np.array(["".join(["h", "ello"]), "".join(["w", "orld"])], dtype=object)
        self.assertEqual(E._value_identity(s1), E._value_identity(s2))
        self.assertNotEqual(
            E._value_identity(np.array(["ab", "c"], dtype=object)),
            E._value_identity(np.array(["a", "bc"], dtype=object)),
        )
        self.assertEqual(E._freeze_value(["hello", "world"]), ["hello", "world"])
        self.assertEqual(E._value_identity("hello"), E._value_identity("".join(["he", "llo"])))
        z_f32 = np.zeros((0, 4), dtype=np.float32)
        z_i32 = np.zeros((0, 4), dtype=np.int32)
        self.assertNotEqual(E._value_identity(z_f32), E._value_identity(z_i32))

    def test_multichip_1_to_4_cost_objects_and_arrival_percentiles(self):
        for n_chips in (1, 2, 3, 4):
            groups = [
                E.GroupCost(i, i * 10, 8, (f"chip{i}",))
                for i in range(n_chips)
            ]
            xfers = [
                E.TransferCost(f"{i}->{i+1}", 128, 1, i * 10 + 8, 2, f"c2c_{i}_{i+1}")
                for i in range(n_chips - 1)
            ]
            ev = E.evaluate_request(
                self._req(config={"profile": "mini", "ranks": n_chips}),
                work_flops={"s": 1.0},
                required_bytes={"s": 1.0},
                peak_rate=1e6,
                peak_bw=1e6,
                group_costs=groups,
                transfer_costs=xfers,
            )
            self.assertTrue(E.verify_evaluation_accounting(ev.to_dict()))
            rep = E.replay_envelope_arrivals(ev.envelope, [0, 5, 10, 15, 20], deadline=200)
            p50 = float(np.percentile(rep["responses"], 50))
            p95 = float(np.percentile(rep["responses"], 95))
            self.assertLessEqual(p50, p95)
            self.assertEqual(rep["meeting_deadline"], 5)


if __name__ == "__main__":
    unittest.main()
