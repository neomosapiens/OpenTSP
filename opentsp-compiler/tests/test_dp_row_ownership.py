"""ISS-simulated regression tests for persistent per-sequence DP-rank ownership within one replica.

Uses real CompiledChip, real ReplicaExecutor, and real ISS execution. A thin recording wrapper
forwards every call unchanged to the underlying ReplicaExecutor without stubbing or simulating outputs.
"""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from opentsp_adapters.campaign_verify import eager_reference_generate_dense
from opentsp_adapters.compiled_chip import CompiledChip
from opentsp_models import ModelLayers
from opentsp_vllm.contracts import PlanRequest, StepPlanError
from tspc import staged
from tspc.executor import StepBatch
from tspc.faults import DeviceFault


class _RecordingReplica:
    """Transparent delegating wrapper around a real ReplicaExecutor that records actual StepBatches."""

    def __init__(self, inner):
        self._inner = inner
        self.batches = []
        self.classified = []

    def classify(self, batch, prev_variant=None):
        out = self._inner.classify(batch, prev_variant=prev_variant)
        self.classified.append((batch, out))
        return out

    def step(self, batch):
        out = self._inner.step(batch)
        self.batches.append((batch, out))
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _make_dense_gpt2(target: Path) -> Path:
    from test_dp_collective_regressions import DpCollectiveRegressionTests

    return DpCollectiveRegressionTests()._make_dense_gpt2(target)


def _build_dp2_bundle(work_dir: Path, dense: Path) -> Path:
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
    built = staged.compile_plan_compositional(
        ml, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"], os.environ["OTS_ASM"],
        rows=2, slots=128, state_slots=2, work_dir=work_dir,
    )
    return Path(built["deployment_manifest"])


def _run(chip, *requests):
    plan = chip.plan_step([PlanRequest(*r) for r in requests])
    res = chip.step(plan)
    return dict(zip(plan.logit_req_ids, res.sampled_token_ids.tolist(), strict=True)), plan


class DpRowOwnershipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name)
        cls._dense = _make_dense_gpt2(base / "gen")
        cls._manifest = _build_dp2_bundle(base / "built", cls._dense)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _open_chip(self, budget=32):
        chip = CompiledChip(self._manifest, self._dense, ots_asm=os.environ["OTS_ASM"])
        chip.load_model(str(self._dense))
        chip._budget = budget
        rec = _RecordingReplica(chip._replica)
        chip._replica = rec
        return chip, rec

    def _placement(self, batch):
        return batch.row_placement.tolist()

    def test_single_request_packed_stays_on_one_dp_rank(self):
        rng = np.random.default_rng(101)
        prompt = rng.integers(1, 63, size=4).tolist()
        want = eager_reference_generate_dense(self._dense, [prompt], max_tokens=2)[0]
        chip, rec = self._open_chip(budget=4)
        try:
            self.assertEqual((chip._dp_size, chip._rows_per_dp), (2, 1))
            out0, _ = _run(chip, ("p0", prompt, (1, 2), 0, 2))
            self.assertEqual(out0, {})
            out1, _ = _run(chip, ("p0", prompt, (1, 2), 2, 2))
            self.assertEqual(out1, {"p0": want[0]})
            # Four real device waves, every single one strictly on device row 0 (DP rank 0).
            self.assertEqual(len(rec.batches), 4)
            self.assertEqual(len(rec.classified), 4)
            for batch, _ in rec.batches:
                self.assertEqual(self._placement(batch), [0])
            self.assertEqual(chip._req_dp, {"p0": 0})
            out2, _ = _run(chip, ("p0", prompt + [want[0]], (1, 2), 4, 1))
            self.assertEqual(out2, {"p0": want[1]})
            self.assertEqual(self._placement(rec.batches[-1][0]), [0])
        finally:
            chip.close()

    def test_concurrent_requests_pack_across_ranks_and_survive_reordering(self):
        rng = np.random.default_rng(202)
        pa = rng.integers(1, 63, size=4).tolist()
        pb = rng.integers(1, 63, size=4).tolist()
        wa, wb = eager_reference_generate_dense(self._dense, [pa, pb], max_tokens=3)
        chip, rec = self._open_chip(budget=4)
        try:
            ids_a, ids_b = list(pa), list(pb)
            out_a, out_b = [], []
            # Step 0: [a, b] pack in ONE wave at rows [0, 1] (ranks 0 and 1).
            got, plan = _run(chip, ("a", ids_a, (1,), 0, 1), ("b", ids_b, (2,), 0, 1))
            self.assertEqual(got, {})
            self.assertEqual(len(rec.batches), 1)
            self.assertEqual(self._placement(rec.batches[0][0]), [0, 1])
            self.assertEqual(chip._req_dp, {"a": 0, "b": 1})

            pos = 1
            while len(out_a) < 3:
                reqs = [("a", ids_a, (1,), pos, 1), ("b", ids_b, (2,), pos, 1)]
                if pos % 2 == 1:
                    reqs.reverse()  # Reordered [b, a] must keep b on row 1 and a on row 0!
                got, plan = _run(chip, *reqs)
                expected_rows = [1, 0] if pos % 2 == 1 else [0, 1]
                expected_order = ("b", "a") if (pos % 2 == 1 and got) else (("a", "b") if got else ())
                self.assertEqual(self._placement(rec.batches[-1][0]), expected_rows)
                self.assertEqual(plan.logit_req_ids, expected_order)
                self.assertEqual(chip._req_dp, {"a": 0, "b": 1})
                if got:
                    out_a.append(got["a"])
                    ids_a.append(got["a"])
                    out_b.append(got["b"])
                    ids_b.append(got["b"])
                pos += 1
            self.assertEqual(out_a, wa)
            self.assertEqual(out_b, wb)
        finally:
            chip.close()

    def test_sparse_rank1_only_wave_and_release_reuse(self):
        rng = np.random.default_rng(303)
        pa = rng.integers(1, 63, size=3).tolist()
        pb = rng.integers(1, 63, size=3).tolist()
        pc = rng.integers(1, 63, size=3).tolist()
        wb, wc = eager_reference_generate_dense(self._dense, [pb, pc], max_tokens=2)
        chip, rec = self._open_chip(budget=4)
        try:
            _run(chip, ("a", pa, (1,), 0, 1), ("b", pb, (2,), 0, 1))
            chip.release_requests(["a"])
            self.assertEqual(chip._req_dp, {"b": 1})
            # Rank-1-only sparse step must execute solely on device row 1 (rank 0 idle/padded).
            got, _ = _run(chip, ("b", pb, (2,), 1, 1))
            self.assertEqual(got, {})
            self.assertEqual(self._placement(rec.batches[-1][0]), [1])
            # New request c must reuse free rank 0 alongside b on rank 1 in ONE wave.
            got_b, got_c = [], []
            ids_b, ids_c = list(pb), list(pc)
            pos_b, pos_c = 2, 0
            while len(got_c) < 2:
                reqs = [("b", ids_b, (2,), pos_b, 1), ("c", ids_c, (3,), pos_c, 1)]
                got, plan = _run(chip, *reqs)
                self.assertEqual(self._placement(rec.batches[-1][0]), [1, 0])
                self.assertEqual(chip._req_dp, {"b": 1, "c": 0})
                if "b" in got:
                    got_b.append(got["b"])
                    ids_b.append(got["b"])
                if "c" in got:
                    got_c.append(got["c"])
                    ids_c.append(got["c"])
                pos_b += 1
                pos_c += 1
            self.assertEqual(got_b[:2], wb)
            self.assertEqual(got_c, wc)
        finally:
            chip.close()

    def test_prefix_reuse_inherits_rank_and_rejects_cross_rank_mismatch(self):
        rng = np.random.default_rng(404)
        prefix = rng.integers(1, 63, size=16).tolist()
        p_b = prefix + [int(rng.integers(1, 63))]
        p_fork = prefix + [int((p_b[-1] % 60) + 1)]
        w_b, w_fork = eager_reference_generate_dense(self._dense, [p_b, p_fork], max_tokens=1)
        chip, rec = self._open_chip(budget=32)
        try:
            # Put a on rank 0 (block 1) and b on rank 1 (blocks 2, 3), committing 16-token prefix on block 2.
            _run(chip, ("a", [5, 6], (1,), 0, 1), ("b", p_b, (2, 3), 0, 16))
            self.assertEqual(chip._req_dp["b"], 1)
            self.assertEqual(chip._page_dp[2], 1)
            got_b, _ = _run(chip, ("b", p_b, (2, 3), 16, 1))
            self.assertEqual(got_b, {"b": w_b[0]})
            # New request forked from b's cached prefix on block 2 inherits rank 1 and matches eager oracle.
            got_fork, _ = _run(chip, ("b_fork", p_fork, (2, 4), 16, 1))
            self.assertEqual(got_fork, {"b_fork": w_fork[0]})
            self.assertEqual(chip._req_dp["b_fork"], 1)
            self.assertEqual(self._placement(rec.batches[-1][0]), [1])
            # Existing rank-0 request a attempting to reuse rank 1's block 2 fails closed.
            with self.assertRaisesRegex(StepPlanError, "another DP rank"):
                chip.plan_step([PlanRequest("a", prefix + [9], (2, 5), 16, 1)])
            # Conflicting REAL prefix pages across rank 0 (block 6, page 0) and rank 1 (block 2, page 1) fail closed.
            chip.zero_pool()
            p_two = prefix + prefix + [9]
            _run(chip, ("r0", p_two, (6, 4, 5), 0, 16), ("r1", p_two, (3, 2, 1), 0, 16))
            _run(chip, ("r0", p_two, (6, 4, 5), 16, 16), ("r1", p_two, (3, 2, 1), 16, 16))
            self.assertEqual(chip._page_dp[6], 0)
            self.assertEqual(chip._page_dp[2], 1)
            with self.assertRaisesRegex(StepPlanError, "multiple DP ranks"):
                chip.plan_step([PlanRequest("bad", p_two, (6, 2, 5), 32, 1)])
        finally:
            chip.close()

    def test_block_and_pool_lifecycle_updates_dp_map(self):
        rng = np.random.default_rng(505)
        pa = rng.integers(1, 63, size=3).tolist()
        pb = rng.integers(1, 63, size=3).tolist()
        _, wb = eager_reference_generate_dense(self._dense, [pa, pb], max_tokens=1)
        chip, _ = self._open_chip(budget=4)
        try:
            _run(chip, ("a", pa, (1,), 0, 1), ("b", pb, (2,), 0, 1))
            self.assertEqual(chip._page_dp, {1: 0, 2: 1})
            # Copy rank-1 block 2 to block 5, continue b from copied block 5, verify real output!
            chip.copy_blocks([(2, 5)])
            self.assertEqual(chip._page_dp[5], 1)
            _run(chip, ("b", pb, (5,), 1, 1))
            got, _ = _run(chip, ("b", pb, (5,), 2, 1))
            self.assertEqual(got, {"b": wb[0]})
            chip.zero_blocks([1])
            self.assertNotIn(1, chip._page_dp)
            chip.zero_pool()
            self.assertEqual(chip._page_dp, {})
            self.assertEqual(chip._req_dp, {})
            self.assertEqual(chip._dp_seq, 0)
        finally:
            chip.close()

    def test_executor_row_placement_validation(self):
        chip, _ = self._open_chip(budget=4)
        try:
            ex = chip._replica._inner

            def make(rp):
                return StepBatch(
                    {"token_ids": np.array([5], np.int32)},
                    np.array([16], np.int32),
                    np.array([[1]], np.int32),
                    np.array([1], np.int32),
                    np.array([0, 1], np.int32),
                    np.array([0], np.int32),
                    np.array([0], np.int32),
                    row_placement=rp,
                )

            with self.assertRaises(DeviceFault):
                ex._prepare(make(np.array([2], np.int32)))  # out of range
            with self.assertRaises(DeviceFault):
                ex._prepare(make(np.array([0, 1], np.int32)))  # length mismatch
            with self.assertRaises(DeviceFault):
                ex._prepare(StepBatch(
                    {"token_ids": np.array([5, 6], np.int32)},
                    np.array([16, 17], np.int32),
                    np.array([[1], [2]], np.int32),
                    np.array([1, 1], np.int32),
                    np.array([0, 1, 2], np.int32),
                    np.array([0, 1], np.int32),
                    np.array([0, 1], np.int32),
                    row_placement=np.array([1, 1], np.int32),  # duplicate device row
                ))
        finally:
            chip.close()


if __name__ == "__main__":
    unittest.main()
