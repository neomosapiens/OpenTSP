"""ISS-simulated regression tests for causal prefix-chain identity and writable-page collision checks.

Covers:
1. Mixed causal history [page0_A, page1_B] where A=[P0_A, S], B=[P0_B, S] (P0_A != P0_B, identical 16-token suffix S):
   rejected atomically before device execution or metadata mutation.
2. Exact shared full prefix [P0_A, S] across distinct request IDs: allowed, matches eager oracle.
3. Same-step writable page collisions (write-write, write-read) rejected atomically; shared read-only prefix allowed.
4. Overwriting a live other request's held page rejected atomically; allowed after release_requests.
5. Valid block copy (copy_blocks) preserves causal chain while isolating generations against subsequent overwrite of src.
6. DP rank inheritance with holes (missing page 0 or cross-rank page 0/1) rejected atomically with no state mutation.
7. Non-DP (dp_size=1) and handoff export/import preserve causal-chain validation and eager oracle parity.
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


def _make_dense_gpt2(target: Path) -> Path:
    from test_dp_collective_regressions import DpCollectiveRegressionTests

    return DpCollectiveRegressionTests()._make_dense_gpt2(target)


def _build_bundle(work_dir: Path, dense: Path, *, axis: str = "dp", size: int = 2,
                  rows: int = 2, slots: int = 160, state_slots: int = 2) -> Path:
    plan = dict(
        version=1,
        profile="ref",
        rows=rows,
        input_mode="token_ids",
        output_mode="greedy_id",
        capacity=dict(context=64),
        meshes=[dict(name="m", axes=[dict(name=axis, size=size)], chips=list(range(size)))],
        stages=[dict(id=0, mesh="m", mode="cutter")],
    )
    ml = ModelLayers(str(dense), input_mode="token_ids", context_bound=64)
    built = staged.compile_plan_compositional(
        ml, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"], os.environ["OTS_ASM"],
        rows=rows, slots=slots, state_slots=state_slots, work_dir=work_dir,
    )
    return Path(built["deployment_manifest"])


def _run(chip, *requests):
    plan = chip.plan_step([PlanRequest(*r) for r in requests])
    res = chip.step(plan)
    return dict(zip(plan.logit_req_ids, res.sampled_token_ids.tolist(), strict=True)), plan


def _snapshot_meta(chip):
    return (
        dict(chip._pages),
        dict(chip._page_prefixes),
        dict(getattr(chip, "_page_dp", {})),
        dict(getattr(chip, "_req_dp", {})),
        dict(getattr(chip, "_page_chain", {})),
        dict(getattr(chip, "_page_gen", {})),
        {k: dict(v) for k, v in chip._req_state.items()},
        chip._generation,
        getattr(chip, "_dp_seq", 0),
    )


class DpPrefixChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name)
        cls._dense = _make_dense_gpt2(base / "gen")
        cls._dp2_manifest = _build_bundle(base / "dp2", cls._dense, axis="dp", size=2, rows=2, slots=160, state_slots=2)
        cls._tp1_manifest = _build_bundle(base / "tp1", cls._dense, axis="tp", size=1, rows=2, slots=160, state_slots=2)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _prompts(self):
        rng = np.random.default_rng(202612)
        p0_a = rng.integers(1, 63, size=16).tolist()
        p0_b = [((t + 17) % 62) + 1 for t in p0_a]
        self.assertNotEqual(p0_a, p0_b)
        shared_suffix = rng.integers(1, 63, size=16).tolist()
        next_tok = int(rng.integers(1, 63))
        prompt_a = p0_a + shared_suffix + [next_tok]
        prompt_b = p0_b + shared_suffix + [next_tok]
        return p0_a, p0_b, shared_suffix, next_tok, prompt_a, prompt_b

    def test_mixed_causal_prefix_pages_rejected_atomically_on_tp1_and_dp2(self):
        p0_a, p0_b, suffix, next_tok, prompt_a, prompt_b = self._prompts()
        want_a, want_b = eager_reference_generate_dense(self._dense, [prompt_a, prompt_b], max_tokens=1)
        for label, manifest in (("tp1", self._tp1_manifest), ("dp2", self._dp2_manifest)):
            with self.subTest(mesh=label):
                chip = CompiledChip(manifest, self._dense, ots_asm=os.environ["OTS_ASM"])
                try:
                    chip.load_model(str(self._dense))
                    chip._budget = 64
                    # Execute A on blocks [1, 2, 3] and B on blocks [4, 5, 6] separately on the same rank.
                    _run(chip, ("A", prompt_a, (1, 2, 3), 0, 16))
                    _run(chip, ("A", prompt_a, (1, 2, 3), 16, 16))
                    if label == "dp2":
                        # Pin a bystander request on rank 1 so B lands on rank 0 alongside A's blocks.
                        _run(chip, ("bystander", prompt_b, (8,), 0, 1))
                        self.assertEqual(chip._req_dp["bystander"], 1)
                    chip.release_requests(["A"])
                    _run(chip, ("B", prompt_b, (4, 5, 6), 0, 16))
                    _run(chip, ("B", prompt_b, (4, 5, 6), 16, 16))
                    if label == "dp2":
                        self.assertEqual(chip._req_dp["B"], 0)
                    # Verify B's own valid continuation matches eager oracle.
                    got_b, _ = _run(chip, ("B", prompt_b, (4, 5, 6), 32, 1))
                    self.assertEqual(got_b, {"B": want_b[0]})

                    # Now attempt mixed causal history: [page0_of_A (blk 1), page1_of_B (blk 5), blk 7] for A at pos=32.
                    before = _snapshot_meta(chip)
                    with self.assertRaisesRegex(StepPlanError, "causal prefix"):
                        chip.plan_step([PlanRequest("A_mixed", prompt_a, (1, 5, 7), 32, 1)])
                    self.assertEqual(_snapshot_meta(chip), before)

                    # Exact full prefix reuse [page0_of_A (blk 1), page1_of_A (blk 2), blk 7] still works and matches eager oracle!
                    got_a, _ = _run(chip, ("A_exact", prompt_a, (1, 2, 7), 32, 1))
                    self.assertEqual(got_a, {"A_exact": want_a[0]})
                finally:
                    chip.close()

    def test_same_step_writable_collision_and_live_owner_guard(self):
        p0_a, _, suffix, _, prompt_a, _ = self._prompts()
        want_a = eager_reference_generate_dense(self._dense, [prompt_a], max_tokens=1)[0]
        chip = CompiledChip(self._tp1_manifest, self._dense, ots_asm=os.environ["OTS_ASM"])
        try:
            chip.load_model(str(self._dense))
            chip._budget = 64
            # Two new requests sharing the same writable block 1 in the same step must be rejected atomically.
            before = _snapshot_meta(chip)
            with self.assertRaisesRegex(StepPlanError, "writable page"):
                chip.plan_step([
                    PlanRequest("x", prompt_a, (1, 2), 0, 1),
                    PlanRequest("y", prompt_a, (1, 3), 0, 1),
                ])
            self.assertEqual(_snapshot_meta(chip), before)

            # Commit full 32-token prefix for live owner A on blocks [1, 2].
            _run(chip, ("A", prompt_a, (1, 2, 3), 0, 16))
            _run(chip, ("A", prompt_a, (1, 2, 3), 16, 16))

            # Concurrent read-only sharing of A's committed [1, 2] by two distinct requests IS allowed!
            p_alt = p0_a + suffix + [((prompt_a[-1] + 5) % 62) + 1]
            want_alt = eager_reference_generate_dense(self._dense, [p_alt], max_tokens=1)[0]
            got, _ = _run(chip, ("A", prompt_a, (1, 2, 3), 32, 1), ("A_alt", p_alt, (1, 2, 4), 32, 1))
            self.assertEqual(got, {"A": want_a[0], "A_alt": want_alt[0]})

            # Overwriting live owner A's held block 1 from another request must fail atomically.
            before = _snapshot_meta(chip)
            with self.assertRaisesRegex(StepPlanError, "live request"):
                chip.plan_step([PlanRequest("intruder", prompt_a, (1, 5), 0, 1)])
            self.assertEqual(_snapshot_meta(chip), before)

            # After releasing A (and A_alt), block 1 is free to reuse again.
            chip.release_requests(["A", "A_alt"])
            got_reuse, _ = _run(chip, ("fresh", prompt_a, (1, 5), 0, 1))
            self.assertEqual(got_reuse, {})
        finally:
            chip.close()

    def test_copy_isolates_generation_and_preserves_causal_chain(self):
        p0_a, p0_b, suffix, _, prompt_a, prompt_b = self._prompts()
        want_a = eager_reference_generate_dense(self._dense, [prompt_a], max_tokens=1)[0]
        chip = CompiledChip(self._tp1_manifest, self._dense, ots_asm=os.environ["OTS_ASM"])
        try:
            chip.load_model(str(self._dense))
            chip._budget = 64
            _run(chip, ("A", prompt_a, (1, 2, 3), 0, 16))
            _run(chip, ("A", prompt_a, (1, 2, 3), 16, 16))
            # Copy page 1 (blk 2) to blk 6, then release A and overwrite blk 2 with B's page 1!
            chip.copy_blocks([(2, 6)])
            chip.release_requests(["A"])
            _run(chip, ("B", prompt_b, (4, 2, 5), 0, 16))
            _run(chip, ("B", prompt_b, (4, 2, 5), 16, 16))
            # Using overwritten blk 2 with A's page 0 MUST be rejected!
            with self.assertRaisesRegex(StepPlanError, "causal prefix"):
                chip.plan_step([PlanRequest("A_bad", prompt_a, (1, 2, 7), 32, 1)])
            # Using copied blk 6 with A's page 0 MUST succeed and match eager oracle!
            got, _ = _run(chip, ("A_copy", prompt_a, (1, 6, 7), 32, 1))
            self.assertEqual(got, {"A_copy": want_a[0]})
        finally:
            chip.close()

    def test_dp2_rank_inheritance_with_holes_fails_atomically(self):
        _, _, _, _, prompt_a, prompt_b = self._prompts()
        chip = CompiledChip(self._dp2_manifest, self._dense, ots_asm=os.environ["OTS_ASM"])
        try:
            chip.load_model(str(self._dense))
            chip._budget = 64
            # Put A on rank 0 (blocks 1, 2) and B on rank 1 (blocks 3, 4) with identical causal prefix so
            # cross-rank rejection specifically proves DP rank span detection rather than causal mismatch.
            _run(chip, ("A", prompt_a, (1, 2, 5), 0, 16), ("B", prompt_a, (3, 4, 6), 0, 16))
            _run(chip, ("A", prompt_a, (1, 2, 5), 16, 16), ("B", prompt_a, (3, 4, 6), 16, 16))
            self.assertEqual(chip._req_dp, {"A": 0, "B": 1})
            # Release A and zero block 1 so page 0 is a hole while page 1 (block 2) is on rank 0.
            chip.release_requests(["A"])
            chip.zero_blocks([1])
            before = _snapshot_meta(chip)
            with self.assertRaises(StepPlanError):
                chip.plan_step([PlanRequest("hole0", prompt_a, (1, 2, 7), 32, 1)])
            self.assertEqual(_snapshot_meta(chip), before)
            # Cross-rank mixed pages: identical causal prefix, page 0 on rank 0 (blk 1) and page 1 on rank 1 (blk 4).
            chip.release_requests(["B"])
            _run(chip, ("C", prompt_a, (1, 5, 7), 0, 16))
            before = _snapshot_meta(chip)
            with self.assertRaisesRegex(StepPlanError, "multiple DP ranks"):
                chip.plan_step([PlanRequest("cross", prompt_a, (1, 4, 8), 32, 1)])
            self.assertEqual(_snapshot_meta(chip), before)
        finally:
            chip.close()

    def test_handoff_preserves_causal_chain_validation(self):
        _, _, _, _, prompt_a, prompt_b = self._prompts()
        want_a = eager_reference_generate_dense(self._dense, [prompt_a], max_tokens=1)[0]
        chip = CompiledChip(self._dp2_manifest, self._dense, ots_asm=os.environ["OTS_ASM"])
        try:
            chip.load_model(str(self._dense))
            chip._budget = 64
            _run(chip, ("A", prompt_a, (1, 2, 3), 0, 16))
            _run(chip, ("A", prompt_a, (1, 2, 3), 16, 16))
            exp = chip.export_request_state("A")
            chip.zero_pool()
            chip.import_request_state("A_imp", exp, [5, 6])
            # Commit B on blocks [1, 2] (same rank 0 after releasing A_imp? keep A_imp live -> B goes to rank 1, so check same-rank overwrite rejection!).
            _run(chip, ("B", prompt_b, (1, 2, 3), 0, 16))
            _run(chip, ("B", prompt_b, (1, 2, 3), 16, 16))
            with self.assertRaises(StepPlanError):
                chip.plan_step([PlanRequest("mix_imp", prompt_a, (5, 2, 7), 32, 1)])
            got, _ = _run(chip, ("A_imp", prompt_a, (5, 6, 7), 32, 1))
            self.assertEqual(got, {"A_imp": want_a[0]})
        finally:
            chip.close()

    def test_multi_holder_live_owner_cannot_clobber_co_owner_in_either_order(self):
        """Both A and A_alt hold shared pages {1, 2}; neither owner may overwrite {1, 2} while the other is live."""
        p0_a, p0_b, suffix, _, prompt_a, prompt_b = self._prompts()
        p_alt = p0_a + suffix + [((prompt_a[-1] + 5) % 62) + 1]
        want_a, want_alt = eager_reference_generate_dense(self._dense, [prompt_a, p_alt], max_tokens=1)
        for first_id, second_id, first_p, second_p, second_want in (
            ("A", "A_alt", prompt_a, p_alt, want_alt[0]),
            ("A_alt", "A", p_alt, prompt_a, want_a[0]),
        ):
            with self.subTest(insertion_order=(first_id, second_id)):
                chip = CompiledChip(self._tp1_manifest, self._dense, ots_asm=os.environ["OTS_ASM"])
                try:
                    chip.load_model(str(self._dense))
                    chip._budget = 64
                    # Establish co-owners in explicit insertion order: first_id then second_id share {1, 2}.
                    _run(chip, (first_id, first_p, (1, 2, 3), 0, 16))
                    _run(chip, (first_id, first_p, (1, 2, 3), 16, 16))
                    _run(chip, (first_id, first_p, (1, 2, 3), 32, 1), (second_id, second_p, (1, 2, 4), 32, 1))
                    # FIRST owner tries full restart at pos=0 writing block 1 while second_id is idle and live.
                    before = _snapshot_meta(chip)
                    with self.assertRaisesRegex(StepPlanError, "live request"):
                        chip.plan_step([PlanRequest(first_id, prompt_b, (1, 5), 0, 1)])
                    self.assertEqual(_snapshot_meta(chip), before)
                    # FIRST owner tries partial restart at pos=16 replacing block 2 while second_id is live.
                    with self.assertRaisesRegex(StepPlanError, "live request"):
                        chip.plan_step([PlanRequest(first_id, p0_a + suffix[:16] + [1], (1, 2, 5), 16, 1)])
                    self.assertEqual(_snapshot_meta(chip), before)
                    # SECOND owner also cannot overwrite shared block 1 while first_id is live.
                    with self.assertRaisesRegex(StepPlanError, "live request"):
                        chip.plan_step([PlanRequest(second_id, prompt_b, (1, 6), 0, 1)])
                    self.assertEqual(_snapshot_meta(chip), before)
                    # Valid recovery/export from co-owner second_id still succeeds untouched.
                    exp = chip.export_request_state(second_id)
                    self.assertEqual(exp["position"], 33)
                    self.assertEqual(exp["prefix"], tuple(second_p))
                    # Release second_id -> single owner first_id may now restart on block 1!
                    chip.release_requests([second_id])
                    _run(chip, (first_id, prompt_b, (1, 5), 0, 1))
                    # Release first_id -> block 1 is reusable by any new request.
                    chip.release_requests([first_id])
                    _run(chip, ("fresh", first_p, (1, 6), 0, 1))
                finally:
                    chip.close()

    def test_copy_self_chained_stale_gen_and_holds_length_validation(self):
        p0_a, _, _, _, prompt_a, prompt_b = self._prompts()
        want_a = eager_reference_generate_dense(self._dense, [prompt_a], max_tokens=1)[0]
        chip = CompiledChip(self._tp1_manifest, self._dense, ots_asm=os.environ["OTS_ASM"])
        try:
            chip.load_model(str(self._dense))
            chip._budget = 64
            _run(chip, ("A", prompt_a, (1, 2, 3), 0, 16))
            _run(chip, ("A", prompt_a, (1, 2, 3), 16, 16))
            gen_before = chip._page_gen[2]
            # Self-copy copy_blocks([(2, 2)]) must not invalidate A's physical generation on block 2.
            chip.copy_blocks([(2, 2)])
            self.assertEqual(chip._page_gen[2], gen_before)
            self.assertTrue(chip._holds(chip._req_state["A"]))
            # Chained ordered copy: 2 -> 6 -> 7 preserves causal chain with independent generations.
            chip.copy_blocks([(2, 6), (6, 7)])
            self.assertEqual(chip._page_chain[6], chip._page_chain[2])
            self.assertEqual(chip._page_chain[7], chip._page_chain[2])
            self.assertNotEqual(chip._page_gen[6], chip._page_gen[2])
            self.assertNotEqual(chip._page_gen[7], chip._page_gen[6])
            # Zero block 2 -> A is invalidated (do not rely on stale state), while copied block 7 stays valid!
            chip.zero_blocks([2])
            self.assertFalse(chip._holds(chip._req_state["A"]))
            with self.assertRaises(StepPlanError):
                chip.plan_step([PlanRequest("A", prompt_a, (1, 2, 3), 32, 1)])
            # Overwrite block 6 via explicit copy from uninitialized block 8 -> invalidates block 6 only.
            chip.copy_blocks([(8, 6)])
            self.assertNotIn(6, chip._page_chain)
            # Continuing from untouched chained copy block 7 still works and matches eager oracle!
            got, _ = _run(chip, ("A_chain", prompt_a, (1, 7, 3), 32, 1))
            self.assertEqual(got, {"A_chain": want_a[0]})
            # Rewriting identical tokens into block 2 gives a NEW generation; stale A must still fail!
            chip.release_requests(["A_chain"])
            _run(chip, ("A_re", prompt_a, (1, 2, 3), 0, 16))
            _run(chip, ("A_re", prompt_a, (1, 2, 3), 16, 16))
            with self.assertRaisesRegex(StepPlanError, "generation"):
                chip.plan_step([PlanRequest("A", prompt_a, (1, 2, 3), 32, 1)])
            # _holds must reject truncated blocks or block_gens tuples.
            good = chip._req_state["A_re"]
            self.assertFalse(chip._holds(dict(good, blocks=good["blocks"][:1])))
            self.assertFalse(chip._holds(dict(good, block_gens=good["block_gens"][:1])))
            self.assertFalse(chip._holds(dict(good, next_position=good["next_position"] + 1)))
        finally:
            chip.close()


if __name__ == "__main__":
    unittest.main()
