"""ISS-simulated regression tests for DP=2 per-rank handoff, reordering, and isolation."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from opentsp_adapters.campaign_verify import eager_reference_generate_dense
from opentsp_adapters.compiled_chip import CompiledChip
from opentsp_adapters.observer import HostDeviceLedger, HostExecutionGuard, LedgerExpectation, reconcile_ledger
from opentsp_models import ModelLayers
from opentsp_vllm.contracts import PlanRequest, StepPlanError
from tspc import staged
from tspc.faults import AdmissionError, DeviceFault
from tspc.loader import DeploymentManifest


def _make_dense_gpt2(target: Path) -> Path:
    from test_dp_collective_regressions import DpCollectiveRegressionTests

    return DpCollectiveRegressionTests()._make_dense_gpt2(target)


def _build_dp2_bundle(work_dir: Path, dense: Path, *, state_slots: int = 2, slots: int = 128):
    plan = dict(
        version=1,
        profile="ref",
        rows=2,
        input_mode="token_ids",
        output_mode="greedy_id",
        capacity=dict(context=64),
        meshes=[dict(name="m", axes=[dict(name="dp", size=2)], chips=[0, 1])],
        stages=[dict(id=0, mesh="m", mode="cutter")],
    )
    ml = ModelLayers(str(dense), input_mode="token_ids", context_bound=64)
    return staged.compile_plan_compositional(
        ml, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"], os.environ["OTS_ASM"],
        rows=2, slots=slots, state_slots=state_slots, work_dir=work_dir,
    )


class DpHandoffDeviceTests(unittest.TestCase):
    def test_dp2_export_import_both_ranks_bit_exact_and_reordered_continuation(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            dense = _make_dense_gpt2(base / "gen")
            rng = np.random.default_rng(911)
            p0 = rng.integers(1, 63, size=6).tolist()
            p1 = rng.integers(1, 63, size=5).tolist()
            # Independent eager CPU oracle for both full continuations (4 greedy tokens each).
            oracle0, oracle1 = eager_reference_generate_dense(dense, [p0, p1], max_tokens=4)

            built = _build_dp2_bundle(base / "built", dense, state_slots=2, slots=128)
            manifest_path = Path(built["deployment_manifest"])
            man = DeploymentManifest.read(manifest_path)
            self.assertEqual(man.data["dp_replicas"], 1)
            self.assertEqual(man.data["stages"][0]["phys_chips"], [0, 1])

            chip = CompiledChip(manifest_path, dense, ots_asm=os.environ["OTS_ASM"])
            try:
                chip.load_model(str(dense))
                self.assertEqual((chip._dp_size, chip._rows_per_dp), (2, 1))

                # Prefill p0 (rank 0, block 1) and p1 (rank 1, block 2) concurrently across DP ranks.
                ids0, ids1 = list(p0), list(p1)
                pos0 = pos1 = 0
                out0, out1 = [], []
                while pos0 < len(p0) or pos1 < len(p1):
                    reqs = []
                    if pos0 < len(p0):
                        reqs.append(PlanRequest("p0", ids0, [1, 3], pos0, 1))
                    if pos1 < len(p1):
                        reqs.append(PlanRequest("p1", ids1, [2, 4], pos1, 1))
                    sp = chip.plan_step(reqs)
                    res = chip.step(sp)
                    got = dict(zip(sp.logit_req_ids, res.sampled_token_ids.tolist(), strict=True))
                    if pos0 < len(p0):
                        pos0 += 1
                        if "p0" in got:
                            tok = int(got["p0"])
                            out0.append(tok)
                            ids0.append(tok)
                    if pos1 < len(p1):
                        pos1 += 1
                        if "p1" in got:
                            tok = int(got["p1"])
                            out1.append(tok)
                            ids1.append(tok)
                self.assertEqual(chip._req_dp, {"p0": 0, "p1": 1})

                # Negative control 1: ambiguous export_state WITHOUT dp_shard must still be refused.
                sample_key = next(iter(chip._replica._layout))
                with self.assertRaisesRegex(DeviceFault, "unambiguous in-stage replica"):
                    chip._replica.export_state(sample_key[0], 0, sample_key[1], (0, 1))
                # Negative control 2: out-of-range and bool dp_shard must be refused.
                with self.assertRaises(DeviceFault):
                    chip._replica.export_state(sample_key[0], 0, sample_key[1], (0, 1), dp_shard=2)
                with self.assertRaises(DeviceFault):
                    chip._replica.export_state(sample_key[0], 0, sample_key[1], (0, 1), dp_shard=True)

                # Export BOTH rank-0 (p0) and rank-1 (p1) request states.
                exp0 = chip.export_request_state("p0")
                exp1 = chip.export_request_state("p1")
                self.assertEqual(exp0["dp_rank"], 0)
                self.assertEqual(exp1["dp_rank"], 1)
                self.assertEqual(exp0["position"], len(p0))
                self.assertEqual(exp1["position"], len(p1))
                self.assertEqual(exp0["prefix"], tuple(p0))
                self.assertEqual(exp1["prefix"], tuple(p1))
                # Distinct rank contents: at least one KV tensor must differ in raw bytes.
                differs = False
                for key in exp0["kv_blocks"]:
                    a = exp0["kv_blocks"][key][0][2].view(np.uint8)
                    b = exp1["kv_blocks"][key][0][2].view(np.uint8)
                    if not np.array_equal(a, b):
                        differs = True
                        break
                self.assertTrue(differs, "rank-0 and rank-1 exported KV bytes must differ")

                # Negative control 3: importing without dp_rank or with wrong rank must be refused.
                bad_missing = {k: v for k, v in exp0.items() if k != "dp_rank"}
                with self.assertRaisesRegex(AdmissionError, "dp_rank"):
                    chip.import_request_state("bad0", bad_missing, [5])
                bad_wrong_rank = dict(exp0, dp_rank=1)
                with self.assertRaisesRegex(AdmissionError, "DP rank"):
                    chip.import_request_state("p0", bad_wrong_rank, [5])

                # Clear the entire device pool, then import into NEW physical blocks [5] (rank 0) and [6] (rank 1).
                chip.zero_pool()
                chip.import_request_state("p0_imp", exp0, [5])
                chip.import_request_state("p1_imp", exp1, [6])
                self.assertEqual(chip._req_dp, {"p0_imp": 0, "p1_imp": 1})
                self.assertEqual(chip._page_dp[5], 0)
                self.assertEqual(chip._page_dp[6], 1)

                # Verify bit-exact round-trip of exported KV bytes on BOTH ranks.
                re0 = chip.export_request_state("p0_imp")
                re1 = chip.export_request_state("p1_imp")
                for key in exp0["kv_blocks"]:
                    for (_, _, before), (_, _, after) in zip(exp0["kv_blocks"][key], re0["kv_blocks"][key], strict=True):
                        self.assertTrue(np.array_equal(before.view(np.uint8), after.view(np.uint8)))
                    for (_, _, before), (_, _, after) in zip(exp1["kv_blocks"][key], re1["kv_blocks"][key], strict=True):
                        self.assertTrue(np.array_equal(before.view(np.uint8), after.view(np.uint8)))

                # Continue BOTH imported requests with REORDERED [p1_imp, p0_imp] <-> [p0_imp, p1_imp] steps.
                step_i = 0
                while len(out0) < 4 or len(out1) < 4:
                    reqs = []
                    if len(out0) < 4:
                        reqs.append(PlanRequest("p0_imp", ids0, [5, 3], pos0, 1))
                    if len(out1) < 4:
                        reqs.append(PlanRequest("p1_imp", ids1, [6, 4], pos1, 1))
                    if step_i % 2 == 0:
                        reqs.reverse()  # start immediately with [p1_imp, p0_imp]!
                    sp = chip.plan_step(reqs)
                    res = chip.step(sp)
                    got = dict(zip(sp.logit_req_ids, res.sampled_token_ids.tolist(), strict=True))
                    self.assertEqual(chip._req_dp["p0_imp"], 0)
                    self.assertEqual(chip._req_dp["p1_imp"], 1)
                    if len(out0) < 4:
                        pos0 += 1
                        tok = int(got["p0_imp"])
                        out0.append(tok)
                        ids0.append(tok)
                    if len(out1) < 4:
                        pos1 += 1
                        tok = int(got["p1_imp"])
                        out1.append(tok)
                        ids1.append(tok)
                    step_i += 1
                self.assertEqual(out0, oracle0)
                self.assertEqual(out1, oracle1)

                # Negative control 4: rank-1 imported request cannot reuse rank-0 imported prefix block.
                chip.release_requests(["p0_imp"])
                with self.assertRaisesRegex(StepPlanError, "another DP rank"):
                    chip.plan_step([PlanRequest("p1_imp", list(ids0[:pos0]) + [9], [5, 3], pos0, 1)])
            finally:
                chip.close()

    def test_dp2_cross_rank_isolation_and_ledger_reconciliation(self):
        """ISS-simulated ledger check for concurrent dp=2 prompts under strict HostExecutionGuard."""
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            dense = _make_dense_gpt2(base / "gen")
            rng = np.random.default_rng(1203)
            prompts = [rng.integers(1, 63, size=k).tolist() for k in (4, 6)]
            oracle = eager_reference_generate_dense(dense, prompts, max_tokens=3)
            built = _build_dp2_bundle(base / "built", dense, state_slots=2, slots=96)
            manifest_path = Path(built["deployment_manifest"])
            man = DeploymentManifest.read(manifest_path)

            ledger_path = base / "dp2.jsonl"
            ledger = HostDeviceLedger(ledger_path)
            chip = CompiledChip(manifest_path, dense, ots_asm=os.environ["OTS_ASM"], observer=ledger)
            try:
                chip.load_model(str(dense))
                with HostExecutionGuard(ledger=ledger, strict_math=True, disallow_undeclared_reads=True, disallow_model_helpers=True):
                    outputs = []
                    for idx, prompt in enumerate(prompts):
                        chip.zero_pool()
                        ids = list(prompt)
                        toks = []
                        pos = 0
                        while len(toks) < 3:
                            n = min(len(ids) - pos, 2)
                            sp = chip.plan_step([PlanRequest(f"q{idx}", ids, [1, 2], pos, n)])
                            res = chip.step(sp)
                            pos += n
                            if pos == len(ids):
                                tok = int(res.sampled_token_ids[0])
                                ids.append(tok)
                                toks.append(tok)
                        outputs.append(toks)
                self.assertEqual(outputs, oracle)
            finally:
                chip.close()
            expected = LedgerExpectation.from_bundle(man, zip(prompts, oracle, strict=True))
            rec = reconcile_ledger(ledger_path, expected=expected)
            self.assertGreater(rec["trace_ids_matched"], 0)
            self.assertGreater(rec["total_cycles"], 0)

    def test_non_dp_bundle_handoff_backward_compat_and_isolation(self):
        """Ensure dp_shard support never alters non-DP (dp_size=1) payload format, handoff, or isolation."""
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            dense = _make_dense_gpt2(base / "gen")
            rng = np.random.default_rng(1409)
            p0 = rng.integers(1, 63, size=5).tolist()
            p1 = rng.integers(1, 63, size=4).tolist()
            want0, want1 = eager_reference_generate_dense(dense, [p0, p1], max_tokens=2)

            plan = dict(
                version=1,
                profile="ref",
                rows=2,
                input_mode="token_ids",
                output_mode="greedy_id",
                capacity=dict(context=64),
                meshes=[dict(name="m", axes=[dict(name="tp", size=1)], chips=[0])],
                stages=[dict(id=0, mesh="m", mode="cutter")],
            )
            ml = ModelLayers(str(dense), input_mode="token_ids", context_bound=64)
            built = staged.compile_plan_compositional(
                ml, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"], os.environ["OTS_ASM"],
                rows=2, slots=128, state_slots=2, work_dir=base / "built",
            )
            chip = CompiledChip(Path(built["deployment_manifest"]), dense, ots_asm=os.environ["OTS_ASM"])
            try:
                chip.load_model(str(dense))
                self.assertEqual(chip._dp_size, 1)
                for req, prompt, blk in [("s0", p0, [1]), ("s1", p1, [2])]:
                    for pos in range(len(prompt)):
                        sp = chip.plan_step([PlanRequest(req, prompt, blk, pos, 1)])
                        chip.step(sp)
                # Old export_state without dp_shard works; invalid dp_shard=1 is strictly refused.
                sample_key = next(iter(chip._replica._layout))
                raw_span = chip._replica.export_state(sample_key[0], 0, sample_key[1], (0, 1))
                self.assertEqual(raw_span.shape[0], 1)
                with self.assertRaisesRegex(DeviceFault, "unknown in-stage DP shard"):
                    chip._replica.export_state(sample_key[0], 0, sample_key[1], (0, 1), dp_shard=1)

                # Old payload schema has no 'dp_rank' key.
                exp0 = chip.export_request_state("s0")
                exp1 = chip.export_request_state("s1")
                self.assertNotIn("dp_rank", exp0)
                self.assertNotIn("dp_rank", exp1)

                # Cross-request isolation: cannot import onto another live request's held block.
                with self.assertRaisesRegex(AdmissionError, "destination blocks hold the state"):
                    chip.import_request_state("s_alias", exp0, [2])

                # Clear and import old payloads (no dp_rank key) into new blocks [5], [6]; verify bit-exact & eager match.
                chip.zero_pool()
                chip.import_request_state("s0_imp", exp0, [5])
                chip.import_request_state("s1_imp", exp1, [6])
                re0 = chip.export_request_state("s0_imp")
                for key in exp0["kv_blocks"]:
                    for (_, _, before), (_, _, after) in zip(exp0["kv_blocks"][key], re0["kv_blocks"][key], strict=True):
                        self.assertTrue(np.array_equal(before.view(np.uint8), after.view(np.uint8)))
                # Continue s0_imp on block 5 and s1_imp on block 6.
                ids0 = list(p0)
                got0 = chip.step(chip.plan_step([PlanRequest("s0_imp", ids0 + [want0[0]], [5, 3], len(p0), 1)])).sampled_token_ids[0]
                got1 = chip.step(chip.plan_step([PlanRequest("s1_imp", list(p1) + [want1[0]], [6, 4], len(p1), 1)])).sampled_token_ids[0]
                self.assertEqual(int(got0), want0[1])
                self.assertEqual(int(got1), want1[1])
            finally:
                chip.close()


if __name__ == "__main__":
    unittest.main()
