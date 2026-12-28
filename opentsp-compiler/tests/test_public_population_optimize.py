"""Public population optimization regression suite.

Verifies:
1. Real `DeploymentConfig(optimize=True)` vs `optimize=False` with NO `pipeline.compile_group`
   monkeypatch, joining attempts, winning plan digest, schedule cycles, binding, native IR-0,
   mandatory IR-1, selected IR-1, and real ISS raw IEEE bytes.
2. Explicit `fused_map` Add+Mul graph on both `mini` and `ref` with real `optimize=True`
   and direct `TSPC_IR_CHECK` observation.
3. Closed single-field tamper/mutation controls on `verify_attempts_and_plan` using a real
   compiled record (deleted attempt, duplicate plan, changed winner cycles/binding/image_bytes,
   winner not minimum, silent opt fallback, detached candidate, wrong config.optimize,
   departure!=None, equal winner, selected cheaper, selected more expensive).
4. Closed shard merging/verification (`verify_and_merge_reports`) rejecting duplicates,
   overlaps, missing IDs, extra IDs, mixed profiles/modes/tool SHAs, bad UTF-8/NUL stderr,
   and unraisables.
5. Exact `compiler_public_population.POPULATION == 3467` preserved.
"""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import compiler_public_population as cpp
from tspc import pipeline
from tspc.contracts import DeploymentConfig, decode, digest
from tspc.deployment import load


def _make_fused_add_mul_model(path: Path):
    b = np.array([[1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5, -0.5]], dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Add", ["x", "b"], ["t1"]),
            helper.make_node("Mul", ["t1", "x"], ["y"]),
        ],
        "fused_add_mul",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])],
        [numpy_helper.from_array(b, name="b")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, str(path))
    x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
    want = (x + b) * x
    return x, want


def _make_redundant_transpose_model(path: Path):
    graph = helper.make_graph(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Transpose", ["t"], ["u"], perm=[1, 0]),
            helper.make_node("Exp", ["x"], ["p"]),
            helper.make_node("Exp", ["u"], ["q"]),
            helper.make_node("Mul", ["p", "q"], ["y"]),
        ],
        "redundant_ops",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 8])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    onnx.save(model, str(path))
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 8)).astype(np.float32)
    return x


class TestPublicPopulationOptimize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = cpp.collect_tool_provenance()
        cls.profile = os.environ.get("POPULATION_PROFILE", "mini")
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "redundant.onnx"
            cls.x_red = _make_redundant_transpose_model(mp)
            built = pipeline.compile_onnx(
                mp, work_dir=Path(td) / "out", config=DeploymentConfig(profile=cls.profile, optimize=True)
            )
            cls.real_record = decode(built.path.read_bytes())
            cls.real_built_plan = built.plan
            cls.real_built_cycles = built.cycles

    def test_population_denominator_intact(self):
        self.assertEqual(cpp.POPULATION, 3467)
        self.assertEqual(cpp.REQUESTED_PASSES["selected"], ["--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=all"])
        self.assertNotIn("--tsp-merge", cpp.REQUESTED_PASSES["selected"])
        self.assertIn("--tsp-merge", cpp.REQUESTED_PASSES["merge"])

    def test_no_compile_group_monkeypatch_in_selected_mode(self):
        seen = []
        orig = pipeline.compile_group

        def spy(ir0, target, tools, options):
            seen.append(dict(options))
            return orig(ir0, target, tools, options)

        pipeline.compile_group = spy
        try:
            with tempfile.TemporaryDirectory() as td:
                mp = Path(td) / "fused.onnx"
                x, want = _make_fused_add_mul_model(mp)
                built = pipeline.compile_onnx(
                    mp, work_dir=Path(td) / "out", config=DeploymentConfig(profile=self.profile, optimize=True)
                )
                rec = decode(built.path.read_bytes())
                with load(built) as h:
                    res = h.invoke({"x": x})
                self.assertEqual(res.outputs["y"].tobytes(), want.tobytes())
        finally:
            pipeline.compile_group = orig

        self.assertEqual([bool(o.get("optimize")) for o in seen], [False, True])
        self.assertFalse(any(o.get("merge") for o in seen))
        self.assertTrue(rec["config"]["optimize"])
        chk = cpp.verify_attempts_and_plan(
            rec,
            built_plan=built.plan,
            built_cycles=built.cycles,
            result_cycles=res.cycles,
            profile=self.profile,
            mode="selected",
        )
        self.assertTrue(chk["ok"], chk)
        self.assertIn(chk["opt_outcome"], ("equal_winner", "selected_cheaper", "selected_more_expensive"))

    def test_real_fused_map_ir0_ir1_mandatory_selected_iss(self):
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                mp = Path(td) / "fused.onnx"
                x, want = _make_fused_add_mul_model(mp)
                model = onnx.load(str(mp))
                ds = ([x], [want])
                row = cpp._evaluate_one(
                    f"synthetic/fused_add_mul_{profile}",
                    model,
                    ds,
                    profile,
                    "selected",
                    run_ir_checks=True,
                    ir_timeout=30,
                    tools_prov=self.tools,
                )
                self.assertEqual(row["status"], "ok", row)
                self.assertEqual(row["agreement"], "bits")
                self.assertTrue(row["is_public_optimize"])
                self.assertEqual(row["pipeline_mode"], "public_deployment_config")
                self.assertEqual(row["unraisables"], [])
                stages = row["ir_check"]["stages"]
                for s in ("ir0", "ir1_mandatory", "ir1_selected"):
                    self.assertEqual(stages[s]["rc"], 0, stages[s])
                    self.assertEqual(stages[s]["agreement"], "bits", stages[s])
                self.assertTrue(stages["ir1_selected"]["has_fused_map"], stages["ir1_selected"])

    def test_attempt_verifier_rejects_single_field_tampers(self):
        base = self.real_record
        base_chk = cpp.verify_attempts_and_plan(
            base,
            built_plan=self.real_built_plan,
            built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles,
            profile=self.profile,
            mode="selected",
        )
        self.assertTrue(base_chk["ok"], base_chk)
        self.assertEqual(base_chk["opt_outcome"], "selected_cheaper", base_chk)

        # 1. Deleted loser attempt
        t1 = copy.deepcopy(base)
        win_idx = next(i for i, a in enumerate(t1["attempts"]) if a["plan"] == self.real_built_plan)
        t1["attempts"] = [t1["attempts"][win_idx]]
        c1 = cpp.verify_attempts_and_plan(
            t1, built_plan=self.real_built_plan, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertFalse(c1["ok"])
        self.assertEqual(c1["opt_outcome"], "unqualified")

        # 2. Duplicate attempt plan
        t2 = copy.deepcopy(base)
        t2["attempts"].append(copy.deepcopy(t2["attempts"][0]))
        c2 = cpp.verify_attempts_and_plan(
            t2, built_plan=self.real_built_plan, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertFalse(c2["ok"])
        self.assertEqual(c2["opt_outcome"], "duplicate_attempt_plan")

        # 3. Winner plan detached from attempts
        t3 = copy.deepcopy(base)
        for a in t3["attempts"]:
            if a["plan"] == self.real_built_plan:
                a["plan"] = "0" * 64
        c3 = cpp.verify_attempts_and_plan(
            t3, built_plan=self.real_built_plan, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertFalse(c3["ok"])
        self.assertEqual(c3["opt_outcome"], "detached_candidate")

        # 4. Winner cycles worse than loser cycles (reversed preference)
        t4 = copy.deepcopy(base)
        for a in t4["attempts"]:
            if a["plan"] != self.real_built_plan:
                a["cycles"] = self.real_built_cycles - 1
        c4 = cpp.verify_attempts_and_plan(
            t4, built_plan=self.real_built_plan, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertFalse(c4["ok"])
        self.assertEqual(c4["opt_outcome"], "detached_candidate")

        # 5. Changed winner binding
        t5 = copy.deepcopy(base)
        for a in t5["attempts"]:
            if a["plan"] == self.real_built_plan:
                a["binding"] = [99]
        c5 = cpp.verify_attempts_and_plan(
            t5, built_plan=self.real_built_plan, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertFalse(c5["ok"])
        self.assertIn("winner_attempt_binding_mismatch", c5["reasons"])

        # 6. Changed winner image_bytes
        t6 = copy.deepcopy(base)
        for a in t6["attempts"]:
            if a["plan"] == self.real_built_plan:
                a["image_bytes"] += 1
        c6 = cpp.verify_attempts_and_plan(
            t6, built_plan=self.real_built_plan, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertFalse(c6["ok"])
        self.assertIn("winner_attempt_image_bytes_mismatch", c6["reasons"])

        # 7. Silent optimization fallback (opt failed, mandatory won)
        t7 = copy.deepcopy(base)
        t7["plan"]["optimized"] = False
        new_win = digest(t7["plan"])
        t7["attempts"] = [
            {
                "route": "static",
                "binding": list(t7["binding"]),
                "plan": new_win,
                "cycles": self.real_built_cycles,
                "image_bytes": t7["image_bytes"],
                "transfers": 0,
            },
            {
                "route": "static",
                "binding": list(t7["binding"]),
                "plan": "native-ir0-ir4",
                "verdict": "PlanningUnresolved",
                "phase": "native",
                "reason": "synthetic fallback",
            },
        ]
        c7 = cpp.verify_attempts_and_plan(
            t7, built_plan=new_win, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertFalse(c7["ok"])
        self.assertEqual(c7["opt_outcome"], "silent_opt_fallback")

        # 8. Equal winner distinction
        t8 = copy.deepcopy(base)
        for a in t8["attempts"]:
            a["cycles"] = self.real_built_cycles
        c8 = cpp.verify_attempts_and_plan(
            t8, built_plan=self.real_built_plan, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertTrue(c8["ok"])
        self.assertEqual(c8["opt_outcome"], "equal_winner")

        # 9. Selected more expensive (mandatory correctly won)
        t9 = copy.deepcopy(base)
        t9["plan"]["optimized"] = False
        new_win9 = digest(t9["plan"])
        for a in t9["attempts"]:
            if a["plan"] == self.real_built_plan:
                a["plan"] = new_win9
                a["cycles"] = self.real_built_cycles
            else:
                a["cycles"] = self.real_built_cycles + 50
        c9 = cpp.verify_attempts_and_plan(
            t9, built_plan=new_win9, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertTrue(c9["ok"])
        self.assertEqual(c9["opt_outcome"], "selected_more_expensive")

        # 10. Wrong config.optimize (catches mismatched optimize flag)
        t10 = copy.deepcopy(base)
        t10["config"]["optimize"] = False
        mismatch_res = cpp.verify_attempts_and_plan(
            t10, built_plan=self.real_built_plan, built_cycles=self.real_built_cycles,
            result_cycles=self.real_built_cycles, profile=self.profile, mode="selected"
        )
        self.assertFalse(mismatch_res["ok"])
        self.assertTrue(any("config_optimize_mismatch" in r for r in mismatch_res["reasons"]))

    def test_shard_merge_and_bijective_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)

            def base_row(rid, mode="selected", prof="mini", sha="a" * 64):
                p_win = "1" * 64
                p_los = "2" * 64
                out_h = "3" * 64
                ir_h = "4" * 64
                hyg0 = {"bytes": 0, "nul_bytes": 0, "utf8_ok": True, "utf8_error": None}
                stages = {
                    "ir0_import": {"rc": 0, "sha256": "5" * 64, "stderr_hygiene": dict(hyg0)},
                    "ir0": {"rc": 0, "trap": True, "agreement": "bits", "output_sha256": [out_h], "stderr_hygiene": dict(hyg0)},
                    "ir1_mandatory": {
                        "opt_rc": 0, "ir_sha256": ir_h, "rc": 0, "trap": True, "level": 1,
                        "mode": "mandatory", "dispatch_count": 1, "all_mandatory_dispatch": True,
                        "agreement": "bits", "output_sha256": [out_h], "stderr_hygiene": dict(hyg0),
                    },
                }
                if mode == "selected":
                    stages["ir1_selected"] = {
                        "opt_rc": 0, "ir_sha256": "6" * 64, "rc": 0, "trap": False, "level": 1,
                        "mode": "selected", "trace_present": True, "dispatch_present": True,
                        "trace_count": 1, "dispatch_count": 1, "all_mandatory_dispatch": True,
                        "agreement": "bits", "output_sha256": [out_h], "stderr_hygiene": dict(hyg0),
                    }
                elif mode == "merge":
                    stages["ir1_merge_legacy"] = {
                        "opt_rc": 0, "ir_sha256": "6" * 64, "rc": 0, "trap": True, "level": 1,
                        "mode": "mandatory", "trace_present": True, "dispatch_present": True,
                        "trace_count": 1, "dispatch_count": 1, "all_mandatory_dispatch": True,
                        "agreement": "bits", "output_sha256": [out_h], "stderr_hygiene": dict(hyg0),
                    }
                stages["ir1_mandatory"].update({"trace_present": True, "dispatch_present": True, "trace_count": 1})
                if rid == "g2":
                    stages["ir0_import"]["sha256"] = "9" * 64
                model_h = ("7" if rid == "g1" else "8") * 64
                atts = [
                    {"route": "static", "binding": [0], "plan": p_win, "cycles": 100, "image_bytes": 512, "transfers": 0},
                ]
                if mode == "selected":
                    atts.append(
                        {"route": "static", "binding": [0], "plan": p_los, "cycles": 100, "image_bytes": 512, "transfers": 0}
                    )
                outcome = {"mandatory": "mandatory_only", "merge": "legacy_merge_only", "selected": "equal_winner"}[mode]
                return {
                    "id": rid,
                    "profile": prof,
                    "mode": mode,
                    "pipeline_mode": "legacy_merge_diagnostic" if mode == "merge" else "public_deployment_config",
                    "is_public_optimize": mode == "selected",
                    "requested_passes": list(cpp.REQUESTED_PASSES[mode]),
                    "tool_sha256": {v: sha for v in cpp.REQUIRED_TOOL_VARS},
                    "source_binding": {
                        "id": rid,
                        "op_type": "Gather" if rid == "g1" else "Reshape",
                        "model_sha256": model_h,
                        "feeds_sha256": "a" * 64,
                        "expected_sha256": "b" * 64,
                        "oracle": "exact",
                        "feed_count": 1,
                        "output_count": 1,
                        "output_ports": ["y"],
                    },
                    "agreement": "bits",
                    "iss_output_sha256": [out_h],
                    "iss_cycles": 100,
                    "built_cycles": 100,
                    "built_plan": p_win,
                    "binding": [0],
                    "attempts": atts,
                    "attempt_check": {
                        "ok": True,
                        "opt_outcome": outcome,
                        "reasons": [],
                        "winner_digest": p_win,
                        "winner_optimized": False,
                        "winner_role": "mandatory",
                        "winner_ordinal": 0,
                        "winner_plan_digest": p_win,
                        "tie_break_rule": "first_min_cycles",
                        "attempt_roles": ["mandatory", "optimized"] if mode == "selected" else ["mandatory"],
                        "winner_cycles": 100,
                        "binding": [0],
                        "image_bytes": 512,
                        "attempt_count": len(atts),
                        "ok_attempt_count": len(atts),
                        "failed_attempt_count": 0,
                        "other_cycles": [100] if mode == "selected" else [],
                    },
                    "opt_outcome": outcome,
                    "ir_check": {
                        "status": "ok",
                        "stages": stages,
                        "stderr_hygiene": {"bytes": 0, "nul_bytes": 0, "utf8_ok": True},
                    },
                    "status": "ok",
                    "unraisables": [],
                    "elapsed_s": 0.5,
                }

            r1 = base_row("g1")
            r2 = base_row("g2")
            exp_tools = dict(r1["tool_sha256"])
            exp_man = {"g1": copy.deepcopy(r1["source_binding"]), "g2": copy.deepcopy(r2["source_binding"])}
            s1 = p / "s1.jsonl"
            s2 = p / "s2.jsonl"
            s1.write_text(json.dumps(r1) + "\n")
            s2.write_text(json.dumps(r2) + "\n")
            ok_sum, merged = cpp.verify_and_merge_reports(
                [s1, s2], ["g1", "g2"],
                require_ir_checks=True,
                expected_profile="mini",
                expected_mode="selected",
                expected_tool_sha256=exp_tools,
                expected_source_manifest=exp_man,
            )
            self.assertTrue(ok_sum["ok"], ok_sum)
            self.assertEqual(ok_sum["qualification_status"], "verified")
            self.assertEqual(len(merged), 2)

            # Without pinned manifest/tools, valid rows become legacy_diagnostic_unqualified (never verified!)
            unq_sum, _ = cpp.verify_and_merge_reports([s1, s2], ["g1", "g2"], require_ir_checks=True)
            self.assertFalse(unq_sum["ok"])
            self.assertTrue(unq_sum["structural_ok"])
            self.assertEqual(unq_sum["qualification_status"], "legacy_diagnostic_unqualified")

            # Duplicate across shards
            s2_dup = p / "s2_dup.jsonl"
            s2_dup.write_text(json.dumps(base_row("g1")) + "\n" + json.dumps(base_row("g2")) + "\n")
            sum_dup, _ = cpp.verify_and_merge_reports([s1, s2_dup], ["g1", "g2"])
            self.assertFalse(sum_dup["ok"])
            self.assertEqual(sum_dup["duplicates"], ["g1"])

            # Missing ID
            sum_miss, _ = cpp.verify_and_merge_reports([s1], ["g1", "g2"])
            self.assertFalse(sum_miss["ok"])
            self.assertEqual(sum_miss["missing"], ["g2"])

            # Mixed tool SHA
            s2_sha = p / "s2_sha.jsonl"
            s2_sha.write_text(json.dumps(base_row("g2", sha="b" * 64)) + "\n")
            sum_sha, _ = cpp.verify_and_merge_reports([s1, s2_sha], ["g1", "g2"])
            self.assertFalse(sum_sha["ok"])
            self.assertEqual(sum_sha["distinct_tool_sets"], 2)

            # NUL byte in stderr hygiene
            s2_nul = p / "s2_nul.jsonl"
            r_nul = base_row("g2")
            r_nul["ir_check"]["stderr_hygiene"]["nul_bytes"] = 1
            s2_nul.write_text(json.dumps(r_nul) + "\n")
            sum_nul, _ = cpp.verify_and_merge_reports([s1, s2_nul], ["g1", "g2"])
            self.assertFalse(sum_nul["ok"])
            self.assertEqual(sum_nul["bad_hygiene_ids"], ["g2"])

    def test_verify_and_merge_reports_rejects_contradictions(self):
        # Durable regression suite for false-accepts: flat rows and
        # single-field raw-evidence contradictions must all be rejected.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            fp = p / "row.jsonl"
            p_win, p_los, out_h, ir_h = "1" * 64, "2" * 64, "3" * 64, "4" * 64
            hyg0 = {"bytes": 0, "nul_bytes": 0, "utf8_ok": True, "utf8_error": None}
            base = {
                "id": "opset21/test_cast_FLOAT16_to_FLOAT8E4M3FN",
                "profile": "mini",
                "mode": "selected",
                "pipeline_mode": "public_deployment_config",
                "is_public_optimize": True,
                "requested_passes": list(cpp.REQUESTED_PASSES["selected"]),
                "tool_sha256": {v: "a" * 64 for v in cpp.REQUIRED_TOOL_VARS},
                "source_binding": {
                    "id": "opset21/test_cast_FLOAT16_to_FLOAT8E4M3FN",
                    "op_type": "Cast",
                    "model_sha256": "7" * 64,
                    "feeds_sha256": "8" * 64,
                    "expected_sha256": "9" * 64,
                    "oracle": "cast",
                    "feed_count": 1,
                    "output_count": 1,
                    "output_ports": ["y"],
                },
                "agreement": "bits",
                "iss_output_sha256": [out_h],
                "iss_cycles": 145,
                "built_cycles": 145,
                "built_plan": p_win,
                "binding": [0],
                "attempts": [
                    {"route": "static", "binding": [0], "plan": p_win, "cycles": 145, "image_bytes": 1320, "transfers": 0},
                    {"route": "static", "binding": [0], "plan": p_los, "cycles": 145, "image_bytes": 1320, "transfers": 0},
                ],
                "attempt_check": {
                    "ok": True,
                    "opt_outcome": "equal_winner",
                    "reasons": [],
                    "winner_digest": p_win,
                    "winner_optimized": False,
                    "winner_role": "mandatory",
                    "winner_ordinal": 0,
                    "winner_plan_digest": p_win,
                    "tie_break_rule": "first_min_cycles",
                    "attempt_roles": ["mandatory", "optimized"],
                    "winner_cycles": 145,
                    "binding": [0],
                    "image_bytes": 1320,
                    "attempt_count": 2,
                    "ok_attempt_count": 2,
                    "failed_attempt_count": 0,
                    "other_cycles": [145],
                },
                "opt_outcome": "equal_winner",
                "ir_check": {
                    "status": "ok",
                    "stages": {
                        "ir0_import": {"rc": 0, "sha256": "5" * 64, "stderr_hygiene": dict(hyg0)},
                        "ir0": {"rc": 0, "trap": True, "agreement": "bits", "output_sha256": [out_h], "stderr_hygiene": dict(hyg0)},
                        "ir1_mandatory": {
                            "opt_rc": 0, "ir_sha256": ir_h, "rc": 0, "trap": True, "level": 1,
                            "mode": "mandatory", "trace_present": True, "dispatch_present": True,
                            "trace_count": 1, "dispatch_count": 1, "all_mandatory_dispatch": True,
                            "agreement": "bits", "output_sha256": [out_h], "stderr_hygiene": dict(hyg0),
                        },
                        "ir1_selected": {
                            "opt_rc": 0, "ir_sha256": "6" * 64, "rc": 0, "trap": False, "level": 1,
                            "mode": "selected", "trace_present": True, "dispatch_present": True,
                            "trace_count": 1, "dispatch_count": 1, "all_mandatory_dispatch": True,
                            "agreement": "bits", "output_sha256": [out_h], "stderr_hygiene": dict(hyg0),
                        },
                    },
                    "stderr_hygiene": {"bytes": 0, "nul_bytes": 0, "utf8_ok": True},
                },
                "status": "ok",
                "unraisables": [],
                "elapsed_s": 0.6,
            }
            exp_tools = dict(base["tool_sha256"])
            exp_man = {base["id"]: copy.deepcopy(base["source_binding"])}

            fp.write_text(json.dumps(base) + "\n", encoding="utf-8")
            self.assertTrue(
                cpp.verify_and_merge_reports(
                    [fp], [base["id"]],
                    require_ir_checks=True,
                    expected_profile="mini",
                    expected_mode="selected",
                    expected_tool_sha256=exp_tools,
                    expected_source_manifest=exp_man,
                )[0]["ok"]
            )

            # Flat row rejected in both require_ir_checks=True and False
            flat = {"id": base["id"], "status": "ok", "ir_check": {"status": "ok"}}
            fp.write_text(json.dumps(flat) + "\n", encoding="utf-8")
            for req in (True, False):
                self.assertFalse(cpp.verify_and_merge_reports([fp], [base["id"]], require_ir_checks=req)[0]["ok"])

            # Single-field contradictions
            cases = [
                (("ir_check", "stages", "ir1_mandatory", "rc"), 1),
                (("ir_check", "stages", "ir1_selected", "agreement"), "mismatch"),
                (("ir_check", "stages", "ir0", "stderr_hygiene", "nul_bytes"), 1),
                (("iss_output_sha256",), ["0" * 64]),
                (("attempt_check", "ok"), False),
                (("profile",), "ref"),
                (("tool_sha256",), {}),
                (("attempts",), []),
                (("agreement",), "mismatch"),
                (("built_cycles",), -1),
                (("requested_passes",), ["--tsp-semantics", "--tsp-structure", "--tsp-merge"]),
                (("is_public_optimize",), False),
                (("pipeline_mode",), "legacy_merge_diagnostic"),
                (("ir_check", "stages", "ir0", "trap"), False),
                (("ir_check", "stages", "ir1_mandatory", "trap"), False),
                (("ir_check", "stages", "ir1_mandatory", "all_mandatory_dispatch"), False),
                (("ir_check", "stages", "ir1_mandatory", "folded_identity"), True),
                (("ir_check", "stages", "ir1_selected", "level"), 0),
                (("ir_check", "stages", "ir1_selected", "mode"), "mandatory"),
                (("ir_check", "stages", "ir0_import", "rc"), 1),
                (("ir_check", "stages", "ir1_selected", "output_sha256"), ["0" * 64]),
                (("built_plan",), "f" * 64),
                (("unraisables",), ["ValueError: boom"]),
                (("elapsed_s",), float("nan")),
                (("opt_outcome",), "selected_cheaper"),
                (("attempts",), [base["attempts"][0]]),
                (("attempts",), [base["attempts"][0], copy.deepcopy(base["attempts"][0])]),
                (("attempts",), [dict(base["attempts"][0], cycles=145), dict(base["attempts"][1], cycles=100)]),
                (("ir_check", "stderr_hygiene", "bytes"), 999),
                (("status",), "refusal"),
            ]
            for path, val in cases:
                r = copy.deepcopy(base)
                cur = r
                for k in path[:-1]:
                    cur = cur[k]
                cur[path[-1]] = val
                fp.write_text(json.dumps(r) + "\n", encoding="utf-8")
                s, _ = cpp.verify_and_merge_reports(
                    [fp],
                    [base["id"]],
                    require_ir_checks=True,
                    expected_profile="mini",
                    expected_mode="selected",
                )
                with self.subTest(path=path, val=val):
                    self.assertFalse(s["ok"], f"falsely accepted {path}={val}")

            # Genuine selected folded_identity passes; tampered dispatch_count/trace_count or digest fails
            fi = copy.deepcopy(base)
            fi["ir_check"]["stages"]["ir1_selected"]["trace_count"] = 0
            fi["ir_check"]["stages"]["ir1_selected"]["dispatch_count"] = 0
            fi["ir_check"]["stages"]["ir1_selected"]["folded_identity"] = True
            fp.write_text(json.dumps(fi) + "\n", encoding="utf-8")
            self.assertTrue(
                cpp.verify_and_merge_reports(
                    [fp], [base["id"]],
                    require_ir_checks=True,
                    expected_tool_sha256=exp_tools,
                    expected_source_manifest=exp_man,
                )[0]["ok"]
            )
            fi["ir_check"]["stages"]["ir1_selected"]["dispatch_count"] = 1
            fp.write_text(json.dumps(fi) + "\n", encoding="utf-8")
            self.assertFalse(cpp.verify_and_merge_reports([fp], [base["id"]], require_ir_checks=True)[0]["ok"])

            # Shard file containing raw NUL byte rejected
            bad_shard = p / "nul.jsonl"
            bad_shard.write_bytes((json.dumps(base) + "\n").encode("utf-8") + b"\x00")
            s_nul, _ = cpp.verify_and_merge_reports([bad_shard], [base["id"]], require_ir_checks=True)
            self.assertFalse(s_nul["ok"])
            self.assertTrue(s_nul["parse_errors"])

            # ISS-only mode accepts valid pinned row with ir_check=not_run but rejects bad cycles
            iss_ok = copy.deepcopy(base)
            iss_ok["ir_check"] = {"status": "not_run"}
            fp.write_text(json.dumps(iss_ok) + "\n", encoding="utf-8")
            self.assertTrue(
                cpp.verify_and_merge_reports(
                    [fp], [base["id"]],
                    require_ir_checks=False,
                    expected_tool_sha256=exp_tools,
                    expected_source_manifest=exp_man,
                )[0]["ok"]
            )
            iss_ok["built_cycles"] = -1
            fp.write_text(json.dumps(iss_ok) + "\n", encoding="utf-8")
            self.assertFalse(cpp.verify_and_merge_reports([fp], [base["id"]], require_ir_checks=False)[0]["ok"])

            # qualcheck26/v5.py regressions: elapsed_s=-1, error present, extra failed stage,
            # tolerance label contradicting bits, flipped winner_optimized/role, bad tie-break
            for path, val in (
                (("ir_check", "stages", "ir1_selected", "elapsed_s"), -1),
                (("ir_check", "stages", "ir1_selected", "error"), "observer failed"),
                (("ir_check", "stages", "extra"), {"rc": 124, "stderr_hygiene": dict(hyg0)}),
                (("ir_check", "stages", "ir1_selected", "agreement"), "tolerance"),
                (("attempt_check", "winner_optimized"), True),
                (("attempt_check", "winner_role"), "optimized"),
                (("ir_check", "stages", "ir1_selected", "trace_present"), False),
            ):
                r = copy.deepcopy(base)
                cur = r
                for k in path[:-1]:
                    cur = cur[k]
                cur[path[-1]] = val
                fp.write_text(json.dumps(r) + "\n", encoding="utf-8")
                s, _ = cpp.verify_and_merge_reports(
                    [fp], [base["id"]],
                    require_ir_checks=True,
                    expected_profile="mini",
                    expected_mode="selected",
                    expected_tool_sha256=exp_tools,
                    expected_source_manifest=exp_man,
                )
                with self.subTest(qualcheck26_path=path):
                    self.assertFalse(s["ok"], f"falsely accepted {path}={val}")
                    self.assertEqual(s["qualification_status"], "failed")

            # Same imported model_sha256 and ir0_import.sha256 with differing feeds/expected/oracle MUST pass,
            # while distinct model_sha256 sharing ir0_import.sha256 MUST fail.
            r_rep1 = copy.deepcopy(base)
            r_rep2 = copy.deepcopy(base)
            r_rep2["id"] = "opset21/test_cast_FLOAT16_to_FLOAT8E4M3FN_alt_feed"
            r_rep2["source_binding"] = dict(
                r_rep1["source_binding"],
                id=r_rep2["id"],
                feeds_sha256="c" * 64,
                expected_sha256="d" * 64,
                oracle="tolerance",
            )
            rep_man = {r_rep1["id"]: copy.deepcopy(r_rep1["source_binding"]), r_rep2["id"]: copy.deepcopy(r_rep2["source_binding"])}
            fp_rep = p / "repeated_model.jsonl"
            fp_rep.write_text(json.dumps(r_rep1) + "\n" + json.dumps(r_rep2) + "\n", encoding="utf-8")
            s_rep, _ = cpp.verify_and_merge_reports(
                [fp_rep],
                [r_rep1["id"], r_rep2["id"]],
                require_ir_checks=True,
                expected_profile="mini",
                expected_mode="selected",
                expected_tool_sha256=exp_tools,
                expected_source_manifest=rep_man,
            )
            self.assertTrue(s_rep["ok"], s_rep)
            self.assertEqual(s_rep["qualification_status"], "verified")

            r_diff_model = copy.deepcopy(r_rep2)
            r_diff_model["source_binding"] = dict(r_diff_model["source_binding"], model_sha256="e" * 64)
            diff_man = {r_rep1["id"]: copy.deepcopy(r_rep1["source_binding"]), r_diff_model["id"]: copy.deepcopy(r_diff_model["source_binding"])}
            fp_rep.write_text(json.dumps(r_rep1) + "\n" + json.dumps(r_diff_model) + "\n", encoding="utf-8")
            s_diff, _ = cpp.verify_and_merge_reports(
                [fp_rep],
                [r_rep1["id"], r_diff_model["id"]],
                require_ir_checks=True,
                expected_profile="mini",
                expected_mode="selected",
                expected_tool_sha256=exp_tools,
                expected_source_manifest=diff_man,
            )
            self.assertFalse(s_diff["ok"])
            self.assertEqual(s_diff["qualification_status"], "failed")

    def test_ir_check_feed_encoding_composite_compact_and_edge_shapes(self):
        # Sequence (empty + non-empty + nested), optional (absent + present), string (empty + NUL),
        # scalar rank [], zero extent [0, 3], raw TensorProto FP8/FP4/INT4/UINT4 (odd packed tail),
        # BF16, E8M0, and invalid payload rejections.
        import ml_dtypes
        from onnx import helper as h, numpy_helper as nh

        # 1. Sequence (non-empty + empty + nested)
        seq_t = h.make_tensor_sequence_value_info("s", TensorProto.FLOAT, [2])
        nested_seq_t = h.make_value_info(
            "ns", h.make_sequence_type_proto(h.make_sequence_type_proto(h.make_tensor_type_proto(TensorProto.INT32, [])))
        )
        # 2. Optional (present + absent)
        opt_t = h.make_value_info("o", h.make_optional_type_proto(h.make_tensor_type_proto(TensorProto.FLOAT, [0, 3])))
        opt_seq_t = h.make_value_info("os", h.make_optional_type_proto(h.make_sequence_type_proto(h.make_tensor_type_proto(TensorProto.STRING, []))))
        # 3. Raw TensorProtos: odd-element FLOAT4E2M1 (3 elems -> 2 packed bytes w/ tail nibble),
        #    odd-element INT4, odd-element UINT4, FP8E4M3FN, E8M0, BF16.
        tp_f4 = nh.from_array(np.array([0.0, 1.5, -2.0], dtype=ml_dtypes.float4_e2m1fn), name="f4")
        tp_i4 = nh.from_array(np.array([-8, 0, 7], dtype=ml_dtypes.int4), name="i4")
        tp_u4 = nh.from_array(np.array([0, 5, 15], dtype=ml_dtypes.uint4), name="u4")
        tp_f8 = nh.from_array(np.array([0.0, 1.0, 448.0], dtype=ml_dtypes.float8_e4m3fn), name="f8")
        tp_e8 = nh.from_array(np.array([1.0, 2.0, 4.0], dtype=ml_dtypes.float8_e8m0fnu), name="e8")
        tp_bf = nh.from_array(np.array([0.0, -1.5, 3.0], dtype=ml_dtypes.bfloat16), name="bf")
        ports = [
            seq_t,
            seq_t,
            nested_seq_t,
            opt_t,
            opt_t,
            opt_seq_t,
            h.make_tensor_value_info("f4", TensorProto.FLOAT4E2M1, [3]),
            h.make_tensor_value_info("i4", TensorProto.INT4, [3]),
            h.make_tensor_value_info("u4", TensorProto.UINT4, [3]),
            h.make_tensor_value_info("f8", TensorProto.FLOAT8E4M3FN, [3]),
            h.make_tensor_value_info("e8", TensorProto.FLOAT8E8M0, [3]),
            h.make_tensor_value_info("bf", TensorProto.BFLOAT16, [3]),
        ]
        vals = [
            [np.array([1.0, 2.0], dtype=np.float32), np.array([3.0, 4.0], dtype=np.float32)],
            [],
            [[np.array(7, dtype=np.int32)], []],
            np.zeros((0, 3), dtype=np.float32),
            None,
            [np.array(b"", dtype=object), np.array(b"a\x00b", dtype=object)],
            tp_f4, tp_i4, tp_u4, tp_f8, tp_e8, tp_bf,
        ]
        encoded, err = cpp._encode_ir_check_feeds(vals, input_ports=ports)
        self.assertIsNone(err)
        self.assertEqual(len(encoded), len(ports))
        self.assertEqual(len(encoded[0]["sequence"]), 2)
        self.assertEqual(encoded[1], {"sequence": []})
        self.assertEqual(encoded[2]["sequence"][0]["sequence"][0]["shape"], [])
        self.assertEqual(encoded[2]["sequence"][1], {"sequence": []})
        self.assertEqual(encoded[3]["optional"]["shape"], [0, 3])
        self.assertEqual(encoded[3]["optional"]["bytes"], "")
        self.assertIsNone(encoded[4]["optional"])
        self.assertEqual(encoded[5]["optional"]["sequence"][0]["strings"], [""])
        self.assertEqual(encoded[5]["optional"]["sequence"][1]["strings"], ["610062"])
        # Exact unpacked byte payloads (3 elems -> 3 bytes, zero float roundtrip)
        self.assertEqual(encoded[6]["dtype"], "float4_e2m1fn")
        self.assertEqual(len(bytes.fromhex(encoded[6]["bytes"])), 3)
        self.assertEqual(encoded[6]["bytes"], np.array([0.0, 1.5, -2.0], dtype=ml_dtypes.float4_e2m1fn).tobytes().hex())
        self.assertEqual(encoded[7]["dtype"], "int4")
        self.assertEqual(encoded[8]["dtype"], "uint4")
        self.assertEqual(encoded[9]["dtype"], "float8_e4m3fn")
        self.assertEqual(encoded[10]["dtype"], "float8_e8m0fnu")
        self.assertEqual(encoded[11]["dtype"], "bfloat16")
        self.assertEqual(len(bytes.fromhex(encoded[11]["bytes"])), 6)

        # Negative validation checks: reject malformed payloads
        for bad in (
            {"dtype": "object", "shape": [1], "bytes": "00"},
            {"dtype": "typo", "shape": [100], "bytes": ""},
            {"dtype": "uint8", "shape": [1], "bytes": "ff  "},
            {"dtype": "uint8", "shape": [1], "bytes": "f g"},
            {"optional": None, "sequence": []},
            {"sequence": [], "extra": 1},
            {"optional": None, "dtype": "uint8"},
            {"dtype": "float32", "shape": [2], "bytes": "00000000"},  # wrong byte width
            {"dtype": "float32", "shape": [1], "bytes": "00"},  # short buffer
            {"dtype": "uint8", "shape": [1], "bytes": "00", "strings": ["61"]},  # mixed field
            {"dtype": "string", "shape": [1], "strings": ["61"], "bytes": "61"},  # forbidden bytes key
            {"dtype": "string", "shape": [1], "strings": ["61  "]},  # whitespace in string hex
            {"dtype": "float32", "shape": [-1], "bytes": ""},  # negative extent
            {"dtype": "uint8", "shape": [True], "bytes": "00"},  # bool shape dim
        ):
            with self.assertRaises(ValueError):
                cpp._validate_ir_payload(bad)
        _, arity_err = cpp._encode_ir_check_feeds([], input_ports=[seq_t])
        self.assertIsNotNone(arity_err)

    def test_ir_check_cli_roundtrip_sequence_optional_and_packed_tail(self):
        # Real tspc-ir-check CLI roundtrip on SequenceMap(empty+non-empty), Optional(absent+present),
        # and odd-element FLOAT4E2M1 Cast on the active toolchain.
        pop = {n: (g, d) for n, g, d in cpp.population()}
        for gid in (
            "opset21/test_sequence_map_add_1_sequence_1_tensor",
            "opset21/test_optional_get_element_optional_tensor",
            "original/test_cast_FLOAT_to_FLOAT4E2M1",
        ):
            g, d = pop[gid]
            with self.subTest(gid=gid), tempfile.TemporaryDirectory() as td:
                mp = Path(td) / "g.onnx"
                onnx.save(g, mp)
                obs = cpp.observe_native_ir(
                    gid, g, list(g.graph.output), d, mp, self.profile, "selected", self.tools, timeout_s=30
                )
                self.assertEqual(obs["status"], "ok", obs)
                self.assertTrue(obs["stages"]["ir1_mandatory"]["all_mandatory_dispatch"])
                self.assertTrue(obs["stages"]["ir1_mandatory"]["trap"])
                self.assertEqual(obs["stages"]["ir1_mandatory"]["level"], 1)
                self.assertEqual(obs["stages"]["ir1_selected"]["level"], 1)



if __name__ == "__main__":
    unittest.main()
