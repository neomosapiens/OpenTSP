"""Focused regression tests for whole-deployment evidence validation.

Covers:
1. Unit controls (pure stdlib CPU): completion status, persistent/changed/changed_checked counts,
   transport vs cross_rack_transfers, cleanup_errors, distinct_chips, profile/hardware/oracle
   pinning, legitimate pre-declared zeros vs undeclared zeros, zero-state stage, 1-step refusal,
   coherent first_row_sha256 substitution, direct & JSON roundtrip, DeploymentExpectation
   immutability and non-aliasing, hardware_c2c rack/link invariants, strict predecessor_stage_id
   typing, omitted serialized status enforcement, and dropped/extra/duplicated/tampered state rows
   and instance records.
2. Live ISS two-stage two-chip ref FP8 deployment (skipped when native tools unavailable).
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from full_deployment_check import read_expectation, validate_complete_evidence
from tspc.evidence import DeploymentExpectation


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _make_strict_fixture(*, stages=2, steps=3, state_names=(("k0", "v0"), ("k1", "v1")),
                         persistent_override=None, changed_override=None, same_state=False,
                         profile="ref"):
    fps = tuple(_sha(f"w-{s}") for s in range(stages))
    out_shas = tuple(tuple(_sha(f"out-{st}-{s}") for s in range(stages)) for st in range(steps))
    records = []
    state_row_sha256 = []
    first_row_sha256 = tuple({name: _sha(f"first-{sid}-{name}") for name in state_names[sid]} for sid in range(stages))
    p_total = 0
    c_total = 0
    for step in range(steps):
        prev_sha = None
        step_state_maps = []
        for sid in range(stages):
            rows = []
            stage_state_map = {}
            p_inst = 0
            c_inst = 0
            for name in state_names[sid]:
                first_sha = first_row_sha256[sid][name]
                state_sha = first_sha if same_state else _sha(f"state-{sid}-{name}-{step}")
                stage_state_map[name] = state_sha
                if step == 0:
                    p_chk = False
                    c_chk = False
                    chg = False
                else:
                    p_chk = persistent_override != 0
                    c_chk = True
                    chg = not same_state
                rows.append({
                    "name": name,
                    "persistent_row_checked": p_chk,
                    "changed_checked": c_chk,
                    "changed": chg,
                    "first_row_sha256": first_sha,
                    "state_sha256": state_sha,
                })
                p_inst += int(p_chk)
                c_inst += int(chg)
            step_state_maps.append(stage_state_map)
            p_total += p_inst
            c_total += c_inst
            records.append({
                "step": step,
                "stage_id": sid,
                "phys_chips": [sid],
                "weight_fingerprint": fps[sid],
                "output_compared": True,
                "output_sha256": out_shas[step][sid],
                "input_source": "external" if sid == 0 else "predecessor_device_output",
                "predecessor_stage_id": None if sid == 0 else sid - 1,
                "predecessor_output_sha256": prev_sha,
                "state_comparisons": len(state_names[sid]),
                "persistent_row_comparisons": p_inst,
                "changed_state_comparisons": c_inst,
                "state_rows": rows,
                "cycles": 1000 + sid,
            })
            prev_sha = out_shas[step][sid]
        state_row_sha256.append(tuple(step_state_maps))
    report = {
        "chips": stages,
        "distinct_chips": stages,
        "stages": stages,
        "steps": steps,
        "loaded_stages": stages,
        "stage_executions": stages * steps,
        "stage_output_comparisons": stages * steps,
        "state_comparisons": sum(len(n) for n in state_names) * steps,
        "persistent_row_comparisons": p_total,
        "changed_state_comparisons": c_total,
        "device_cycles": sum(r["cycles"] for r in records),
        "weight_fingerprints": list(fps),
        "instance_records": records,
        "boundary_transport": "host_mediated",
        "hardware_rack_crossings": 0,
        "oracle": "persistent_L1_interpreter",
        "profile": profile,
        "status": "complete",
        "skipped": [],
        "physical_hardware": False,
        "independent_source_oracle": False,
        "persistent_state_verified": True,
        "distinct_stage_weights": True,
        "relocated_bundle": True,
        "full_deployment_execution": True,
        "passed": True,
    }
    expected = DeploymentExpectation(
        placement=tuple((s,) for s in range(stages)),
        weight_fingerprints=fps,
        state_tensors=tuple(len(n) for n in state_names),
        stage_cycles=tuple(1000 + s for s in range(stages)),
        output_sha256=out_shas,
        expected_status="complete",
        persistent_row_comparisons=p_total if persistent_override is None else persistent_override,
        changed_state_comparisons=c_total if changed_override is None else changed_override,
        state_names=state_names,
        oracle="persistent_L1_interpreter",
        require_completion_fields=True,
        state_row_sha256=tuple(state_row_sha256),
        first_row_sha256=first_row_sha256,
        expected_profile=profile,
        expected_physical_hardware=False,
        expected_independent_source_oracle=False,
    )
    return report, expected


def _run_exhaustive_controls(tc, report, expected, required_chips):
    # Positive baseline must pass, and both direct and JSON round-trips match identically.
    direct_rt = DeploymentExpectation.from_dict(expected.to_dict())
    tc.assertEqual(direct_rt, expected)
    rt = DeploymentExpectation.from_dict(json.loads(json.dumps(expected.to_dict())))
    tc.assertEqual(rt, expected)
    validate_complete_evidence(deepcopy(report), required_chips=required_chips, expected=rt)

    # Shuffled instance_records order remains valid (bijection by (step, stage_id)).
    shuffled = deepcopy(report)
    shuffled["instance_records"] = list(reversed(shuffled["instance_records"]))
    validate_complete_evidence(shuffled, required_chips=required_chips, expected=rt)

    # Single-field contradictions and invalid types.
    bad_fields = [
        ("status", "failed"),
        ("status", "incomplete"),
        ("status", ""),
        ("status", None),
        ("status", True),
        ("passed", False),
        ("passed", 1),
        ("changed_state_comparisons", 0),
        ("changed_state_comparisons", -1),
        ("changed_state_comparisons", True),
        ("changed_state_comparisons", report["changed_state_comparisons"] - 1),
        ("changed_state_comparisons", report["changed_state_comparisons"] + 1),
        ("persistent_row_comparisons", 0),
        ("persistent_row_comparisons", -1),
        ("persistent_row_comparisons", True),
        ("persistent_row_comparisons", report["persistent_row_comparisons"] - 1),
        ("persistent_row_comparisons", report["persistent_row_comparisons"] + 1),
        ("state_comparisons", 0),
        ("state_comparisons", report["state_comparisons"] - 1),
        ("stage_executions", 0),
        ("stage_executions", report["stage_executions"] - 1),
        ("stage_output_comparisons", 0),
        ("stage_output_comparisons", report["stage_output_comparisons"] - 1),
        ("loaded_stages", 0),
        ("loaded_stages", report["loaded_stages"] - 1),
        ("device_cycles", 0),
        ("device_cycles", report["device_cycles"] + 1),
        ("device_cycles", True),
        ("cross_rack_transfers", 66),
        ("cross_rack_transfers", [None]),
        ("cross_rack_transfers", [{"from_chip": 0, "to_chip": 1}]),
        ("cross_rack_transfers", None),
        ("hardware_rack_crossings", 1),
        ("hardware_rack_crossings", False),
        ("rack_crossings", 1),
        ("transport", "hardware"),
        ("boundary_transport", "hardware_c2c"),
        ("cleanup_errors", ["write still live"]),
        ("cleanup_errors", "err"),
        ("distinct_chips", 0),
        ("distinct_chips", required_chips - 1),
        ("distinct_chips", True),
        ("skipped", ["stage_0"]),
        ("skipped", True),
        ("oracle", "other"),
        ("profile", "mini" if report.get("profile") == "ref" else "ref"),
        ("physical_hardware", True),
        ("physical_hardware", "no"),
        ("independent_source_oracle", True),
        ("independent_source_oracle", 0),
        ("persistent_state_verified", False),
        ("distinct_stage_weights", False),
        ("relocated_bundle", False),
        ("full_deployment_execution", False),
    ]
    for field, val in bad_fields:
        bad = deepcopy(report)
        bad[field] = val
        with tc.subTest(field=field, val=val), tc.assertRaises(ValueError):
            validate_complete_evidence(bad, required_chips=required_chips, expected=rt)

    # Deleting required completion/state/provenance fields must fail.
    for key in (
        "status",
        "persistent_row_comparisons",
        "changed_state_comparisons",
        "oracle",
        "boundary_transport",
        "distinct_chips",
        "hardware_rack_crossings",
        "physical_hardware",
        "independent_source_oracle",
        "profile",
    ):
        bad = deepcopy(report)
        bad.pop(key, None)
        with tc.subTest(deleted=key), tc.assertRaises(ValueError):
            validate_complete_evidence(bad, required_chips=required_chips, expected=rt)

    # Dropped, extra, and duplicated instance records must fail.
    for name, mutate in (
        ("dropped_instance", lambda r: r["instance_records"].pop()),
        ("extra_instance", lambda r: r["instance_records"].append(dict(deepcopy(r["instance_records"][0]), step=r["steps"]))),
        ("duplicate_instance", lambda r: r["instance_records"].append(deepcopy(r["instance_records"][0]))),
    ):
        bad = deepcopy(report)
        mutate(bad)
        with tc.subTest(case=name), tc.assertRaises(ValueError):
            validate_complete_evidence(bad, required_chips=required_chips, expected=rt)

    # Strict predecessor_stage_id typing (reject False == 0 and 0.0 == 0).
    stage1_idx = next(i for i, rec in enumerate(report["instance_records"]) if rec["stage_id"] == 1)
    for bad_pred in (False, 0.0, "0"):
        bad = deepcopy(report)
        bad["instance_records"][stage1_idx]["predecessor_stage_id"] = bad_pred
        with tc.subTest(bad_pred=bad_pred), tc.assertRaises(ValueError):
            validate_complete_evidence(bad, required_chips=required_chips, expected=rt)

    # Dropped, extra, duplicated, deleted counters, and tampered state_rows must fail.
    target_idx = next(i for i, rec in enumerate(report["instance_records"]) if rec["step"] >= 1 and rec["state_rows"])
    for name, mutate in (
        ("dropped_state_row", lambda rec: rec["state_rows"].pop()),
        ("extra_state_row", lambda rec: rec["state_rows"].append(dict(deepcopy(rec["state_rows"][0]), name="__extra__"))),
        ("duplicate_state_row", lambda rec: rec["state_rows"].append(deepcopy(rec["state_rows"][0]))),
        ("renamed_state_row", lambda rec: rec["state_rows"][0].__setitem__("name", "__wrong__")),
        ("missing_state_rows", lambda rec: rec.pop("state_rows")),
        ("persistent_flag_false", lambda rec: rec["state_rows"][0].__setitem__("persistent_row_checked", False)),
        ("changed_flag_lie", lambda rec: rec["state_rows"][0].__setitem__("changed", not rec["state_rows"][0]["changed"])),
        ("first_row_sha_drift", lambda rec: rec["state_rows"][0].__setitem__("first_row_sha256", "f" * 64)),
        ("state_sha_tamper", lambda rec: rec["state_rows"][0].__setitem__("state_sha256", "e" * 64)),
        ("instance_persistent_lie", lambda rec: rec.__setitem__("persistent_row_comparisons", 0)),
        ("instance_changed_lie", lambda rec: rec.__setitem__("changed_state_comparisons", 0)),
        ("instance_persistent_deleted", lambda rec: rec.pop("persistent_row_comparisons")),
        ("instance_changed_deleted", lambda rec: rec.pop("changed_state_comparisons")),
    ):
        bad = deepcopy(report)
        mutate(bad["instance_records"][target_idx])
        with tc.subTest(case=name), tc.assertRaises(ValueError):
            validate_complete_evidence(bad, required_chips=required_chips, expected=rt)

    # Coherent first_row_sha256 substitution across ALL steps together must fail when oracle-pinned.
    bad_first = deepcopy(report)
    first_sid = report["instance_records"][target_idx]["stage_id"]
    first_name = report["instance_records"][target_idx]["state_rows"][0]["name"]
    for rec in bad_first["instance_records"]:
        if rec["stage_id"] == first_sid:
            for row in rec["state_rows"]:
                if row["name"] == first_name:
                    row["first_row_sha256"] = "a" * 64
    with tc.subTest(case="coherent_first_row_sha_substitution"), tc.assertRaises(ValueError):
        validate_complete_evidence(bad_first, required_chips=required_chips, expected=rt)

    # Step 0 cannot claim cross-step checks.
    step0_idx = next(i for i, rec in enumerate(report["instance_records"]) if rec["step"] == 0 and rec["state_rows"])
    for flag in ("persistent_row_checked", "changed_checked", "changed"):
        bad = deepcopy(report)
        bad["instance_records"][step0_idx]["state_rows"][0][flag] = True
        with tc.subTest(step0_flag=flag), tc.assertRaises(ValueError):
            validate_complete_evidence(bad, required_chips=required_chips, expected=rt)

    # Empty cross_rack_transfers and empty cleanup_errors are legitimate host_mediated zeros.
    clean = deepcopy(report)
    clean["cross_rack_transfers"] = []
    clean["cleanup_errors"] = []
    clean["rack_crossings"] = 0
    validate_complete_evidence(clean, required_chips=required_chips, expected=rt)


class DeploymentEvidenceUnitTests(unittest.TestCase):
    def test_strict_unit_controls(self):
        report, expected = _make_strict_fixture()
        _run_exhaustive_controls(self, report, expected, required_chips=2)

    def test_legitimate_predeclared_zero_changed_and_persistent(self):
        report_chg0, exp_chg0 = _make_strict_fixture(same_state=True, changed_override=0)
        validate_complete_evidence(report_chg0, required_chips=2, expected=exp_chg0)
        bad_chg = deepcopy(report_chg0)
        bad_chg["changed_state_comparisons"] = 1
        with self.assertRaises(ValueError):
            validate_complete_evidence(bad_chg, required_chips=2, expected=exp_chg0)

        report_p0, exp_p0 = _make_strict_fixture(persistent_override=0)
        validate_complete_evidence(report_p0, required_chips=2, expected=exp_p0)
        bad_p = deepcopy(report_p0)
        bad_p["persistent_row_comparisons"] = 1
        with self.assertRaises(ValueError):
            validate_complete_evidence(bad_p, required_chips=2, expected=exp_p0)

    def test_zero_state_stage_one_step_and_swapped_identity(self):
        rep_z, exp_z = _make_strict_fixture(state_names=(("k0", "v0"), ()))
        validate_complete_evidence(rep_z, required_chips=2, expected=exp_z)

        rep_1, exp_1 = _make_strict_fixture(steps=1)
        with self.assertRaises(ValueError):
            validate_complete_evidence(rep_1, required_chips=2, expected=exp_1)

        rep_sw, exp_sw = _make_strict_fixture()
        for rec in rep_sw["instance_records"]:
            rec["stage_id"] = 1 - rec["stage_id"]
        with self.assertRaises(ValueError):
            validate_complete_evidence(rep_sw, required_chips=2, expected=exp_sw)

    def test_immutability_and_omitted_serialized_status_enforcement(self):
        rep, exp = _make_strict_fixture()
        with self.assertRaises(TypeError):
            exp.state_row_sha256[0][0]["k0"] = "0" * 64
        with self.assertRaises(TypeError):
            exp.first_row_sha256[0]["k0"] = "0" * 64

        # Stripping expected_status and require_completion_fields from a modern serialized
        # expectation must STILL reject a report that omits status.
        d_exp = json.loads(json.dumps(exp.to_dict()))
        d_exp.pop("expected_status", None)
        d_exp.pop("require_completion_fields", None)
        e_modern = DeploymentExpectation.from_dict(d_exp)
        rep_no_status = deepcopy(rep)
        del rep_no_status["status"]
        with self.assertRaises(ValueError):
            validate_complete_evidence(rep_no_status, required_chips=2, expected=e_modern)

        # Expectation carrying state_row_sha256 without state_names still requires state_rows.
        e_noname = DeploymentExpectation(
            placement=exp.placement,
            weight_fingerprints=exp.weight_fingerprints,
            state_tensors=exp.state_tensors,
            stage_cycles=exp.stage_cycles,
            output_sha256=exp.output_sha256,
            state_row_sha256=exp.state_row_sha256,
        )
        rep_no_rows = deepcopy(rep)
        for rec in rep_no_rows["instance_records"]:
            del rec["state_rows"]
        with self.assertRaises(ValueError):
            validate_complete_evidence(rep_no_rows, required_chips=2, expected=e_noname)

    def test_legacy_expectation_still_rejects_contradictory_fields(self):
        report, strict_exp = _make_strict_fixture()
        legacy_exp = DeploymentExpectation(
            placement=strict_exp.placement,
            weight_fingerprints=strict_exp.weight_fingerprints,
            state_tensors=strict_exp.state_tensors,
            stage_cycles=strict_exp.stage_cycles,
            output_sha256=strict_exp.output_sha256,
        )
        validate_complete_evidence(report, required_chips=2, expected=legacy_exp)
        for field, val in (
            ("status", "failed"),
            ("changed_state_comparisons", 0),
            ("persistent_row_comparisons", 0),
            ("cross_rack_transfers", 66),
            ("transport", "hardware"),
            ("cleanup_errors", ["write still live"]),
            ("distinct_chips", 0),
        ):
            bad = deepcopy(report)
            bad[field] = val
            with self.subTest(legacy_field=field), self.assertRaises(ValueError):
                validate_complete_evidence(bad, required_chips=2, expected=legacy_exp)

        # Legacy per-record counters without state_rows remain bounded by stage state count.
        rep_bound = deepcopy(report)
        for rec in rep_bound["instance_records"]:
            del rec["state_rows"]
        rep_bound["instance_records"][0]["persistent_row_comparisons"] = 999
        with self.assertRaises(ValueError):
            validate_complete_evidence(rep_bound, required_chips=2, expected=legacy_exp)

    def test_hardware_c2c_controls_and_hop_immutability(self):
        # Valid inter-rack hop matching tspc/_links.py (chip // 256, links 11..15).
        hop_src = {"from_chip": 0, "from_link": 11, "to_chip": 256, "to_link": 11, "from_rack": 0, "to_rack": 1}
        report, strict_exp = _make_strict_fixture()
        c2c_exp = DeploymentExpectation(
            placement=strict_exp.placement,
            weight_fingerprints=strict_exp.weight_fingerprints,
            state_tensors=strict_exp.state_tensors,
            stage_cycles=strict_exp.stage_cycles,
            output_sha256=strict_exp.output_sha256,
            hardware_transfers=(hop_src,),
            expected_status="complete",
            persistent_row_comparisons=strict_exp.persistent_row_comparisons,
            changed_state_comparisons=strict_exp.changed_state_comparisons,
            state_names=strict_exp.state_names,
            oracle=strict_exp.oracle,
            require_completion_fields=True,
            state_row_sha256=strict_exp.state_row_sha256,
            first_row_sha256=strict_exp.first_row_sha256,
            expected_profile=strict_exp.expected_profile,
            expected_physical_hardware=False,
            expected_independent_source_oracle=False,
        )
        # Mutating caller dict must NOT mutate frozen expectation.
        hop_copy = deepcopy(hop_src)
        hop_src["to_link"] = 15
        with self.assertRaises(TypeError):
            c2c_exp.hardware_transfers[0]["to_link"] = 12
        self.assertEqual(c2c_exp.hardware_transfers[0]["to_link"], 11)
        self.assertEqual(DeploymentExpectation.from_dict(c2c_exp.to_dict()), c2c_exp)

        c2c_rep = deepcopy(report)
        c2c_rep.update(
            boundary_transport="hardware_c2c",
            transport="hardware_c2c",
            cross_rack_transfers=[hop_copy],
            hardware_rack_crossings=1,
            rack_crossings=1,
        )
        validate_complete_evidence(c2c_rep, required_chips=2, expected=c2c_exp)
        for patch_dict in (
            {"transport": "host_mediated"},
            {"cross_rack_transfers": [deepcopy(hop_copy), deepcopy(hop_copy)]},
            {"cross_rack_transfers": []},
            {"rack_crossings": 0},
            {"hardware_rack_crossings": 0},
        ):
            bad = deepcopy(c2c_rep)
            bad.update(patch_dict)
            with self.subTest(c2c_patch=patch_dict), self.assertRaises(ValueError):
                validate_complete_evidence(bad, required_chips=2, expected=c2c_exp)

        # Invalid rack ids and invalid link indices rejected at expectation construction.
        for bad_hop in (
            {"from_chip": 0, "from_link": 11, "to_chip": 1, "to_link": 11, "from_rack": 0, "to_rack": 1},
            {"from_chip": 0, "from_link": 10, "to_chip": 256, "to_link": 11, "from_rack": 0, "to_rack": 1},
            {"from_chip": 0, "from_link": 11, "to_chip": 256, "to_link": 11, "from_rack": False, "to_rack": 1},
        ):
            with self.subTest(bad_hop=bad_hop), self.assertRaises(ValueError):
                DeploymentExpectation(
                    placement=strict_exp.placement,
                    weight_fingerprints=strict_exp.weight_fingerprints,
                    state_tensors=strict_exp.state_tensors,
                    stage_cycles=strict_exp.stage_cycles,
                    output_sha256=strict_exp.output_sha256,
                    hardware_transfers=(bad_hop,),
                )


class DeploymentEvidenceLiveTests(unittest.TestCase):
    def test_two_stage_two_chip_ref_fp8_live_positive_and_controls(self):
        import opentsp_models
        from opentsp_models.spec import ModelSpec
        from tspc import staged
        from full_deployment_check import qualify_loaded_deployment

        spec = ModelSpec(
            family="llama", layers=2, hidden=32, heads=2, kv_heads=2,
            head_dim=16, ffn=64, vocab=32, max_positions=64,
            norm="rmsnorm", norm_eps=1e-6, positions="rope",
            rope_theta=10000., mlp="swiglu", tied_head=False,
        )
        provider = opentsp_models.ModelLayers.from_spec("dense", spec, weight_dtype="fp8")
        plan = {
            "version": 1,
            "profile": "ref",
            "meshes": [
                {"name": f"m{i}", "axes": [{"name": "tp", "size": 1}], "chips": [i]}
                for i in range(2)
            ],
            "stages": [
                {"id": i, "mesh": f"m{i}", "mode": "explicit", "first_layer": i,
                 "end_layer": i + 1, "shared_head": (i == 1)}
                for i in range(2)
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            compiled = staged.compile_plan_compositional(
                provider, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"],
                os.environ["OTS_ASM"], slots=32, work_dir=root / "compiled",
            )
            report = qualify_loaded_deployment(
                compiled["deployment_manifest"], os.environ["OTS_ASM"],
                work_dir=root / "run", steps=3, required_chips=2,
            )
            expected = read_expectation(root / "run" / "expectation.json")
            want_exec = len(expected.placement) * len(expected.output_sha256)
            want_states = sum(expected.state_tensors) * len(expected.output_sha256)
            self.assertEqual(report["stage_executions"], want_exec)
            self.assertEqual(report["stage_output_comparisons"], want_exec)
            self.assertEqual(report["state_comparisons"], want_states)
            self.assertEqual(report["persistent_row_comparisons"], expected.persistent_row_comparisons)
            self.assertEqual(report["changed_state_comparisons"], expected.changed_state_comparisons)
            self.assertEqual(report["boundary_transport"], "host_mediated")
            self.assertFalse(report["physical_hardware"])
            self.assertFalse(report["independent_source_oracle"])
            _run_exhaustive_controls(self, report, expected, required_chips=2)


if __name__ == "__main__":
    unittest.main()
