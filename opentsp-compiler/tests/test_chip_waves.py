"""Host bookkeeping of one serving step that crosses page boundaries. The device part is a recorder."""

from threading import Lock
from types import SimpleNamespace as N
import unittest

import numpy as np

from opentsp_adapters.compiled_chip import CompiledChip


class Recorder:
    """A replica whose state is the number of tokens a slot consumed, and whose sample is the last token it saw."""

    def __init__(self, slots):
        self.slots, self.waves, self.program = [0] * slots, [], N(failed=False)

    def classify(self, batch):
        pass

    def read_state_slot(self, slot):
        return {"n": np.array(self.slots[slot])}

    def write_state_slot(self, slot, value):
        self.slots[slot] = int(value["n"])

    def step(self, batch):
        tokens, ends, slots, logits = (np.asarray(v) for v in batch)
        for slot, a, b in zip(slots, ends[:-1], ends[1:]):
            self.slots[slot] += int(b - a)
        self.waves.append(np.diff(ends).tolist())
        return N(outputs=tokens[logits], cycles=1)


def chip(rows=96, slots=4, budget=None):
    self = CompiledChip.__new__(CompiledChip)
    self.__dict__.update(
        _info=N(grid_c=(128,), vocab=1000, num_blocks=32), _rows=rows, _budget=budget or rows, _state_slots=slots, _lock=Lock(), _failure=None,
        _closed=False, _replica=Recorder(slots), _ledger=None, _embed=None, _generation=0, _pages={}, _page_prefixes={},
        _req_state={}, _slot_owner={}, _slot_seq=0, _state_snapshots={}, _active=None, _next_position=0, _prefix=(),
        _bundle=N(data=dict(output_mode="greedy_id", input_mode="token_ids")),
        _model=N(batch_inputs=lambda tokens, positions, embed, data: tokens))
    return self


class Waves(unittest.TestCase):
    def run_step(self, chip, *requests):
        from opentsp_vllm.contracts import PlanRequest
        import opentsp_adapters.compiled_chip as module
        original = module.StepBatch
        module.StepBatch = lambda tokens, slots, tables, visible, ends, state, logits: (tokens, ends, state, logits)
        try:
            plan = chip.plan_step([PlanRequest(*r) for r in requests])
            return dict(zip(plan.logit_req_ids, chip.step(plan).sampled_token_ids.tolist(), strict=True))
        finally:
            module.StepBatch = original

    def test_every_boundary_has_a_snapshot(self):
        self_chip, tokens = chip(), tuple(range(1, 71))
        got = self.run_step(self_chip, ("a", tokens, (1, 2, 3, 4, 5), 0, 70))
        self.assertEqual(got, {"a": 70})
        self.assertEqual(self_chip._replica.waves, [[16], [16], [16], [16], [6]])
        for n in (16, 32, 48, 64):
            self.assertEqual(int(self_chip._state_snapshots[tokens[:n]]["n"]), n)
        got = self.run_step(self_chip, ("b", (*tokens[:32], 99), (1, 2, 6), 32, 1))  # a hit on the middle one
        self.assertEqual(got, {"b": 99})
        self.assertEqual(self_chip._replica.slots[1], 33)

    def test_samples_keep_the_order_of_the_plan(self):
        """`long` ends two waves after `short`, and `part` does not end."""
        requests = [("long", tuple(range(100, 140)), (1, 2, 3), 0, 40), ("part", tuple(range(200, 230)), (4, 5), 0, 20),
                    ("short", tuple(range(300, 305)), (6,), 0, 5)]
        for order in (requests, requests[::-1]):
            self.assertEqual(self.run_step(chip(), *order), {"long": 139, "short": 304})

    def test_without_state_one_wave(self):
        self_chip = chip(slots=0)
        self_chip._replica = Recorder(1)
        self.run_step(self_chip, ("a", tuple(range(1, 41)), (1, 2, 3), 0, 40))
        self.assertEqual(self_chip._replica.waves, [[40]])

    def test_budget_above_rows(self):
        """An engine step of 11 tokens on a program of 4 rows runs as device steps of at most 4 tokens."""
        self_chip = chip(rows=4, slots=0, budget=11)
        self_chip._replica = Recorder(1)
        got = self.run_step(self_chip, ("a", tuple(range(1, 8)), (1,), 0, 7), ("b", tuple(range(20, 24)), (2,), 0, 4))
        self.assertEqual(got, {"a": 7, "b": 23})
        self.assertEqual(self_chip._replica.waves, [[4], [3, 1], [3]])

    def test_budget_above_rows_with_state(self):
        """Waves of at most rows tokens that also end at the page boundary, where the state is saved."""
        self_chip, tokens = chip(rows=8, slots=2, budget=18), tuple(range(1, 19))
        self.assertEqual(self.run_step(self_chip, ("a", tokens, (1, 2), 0, 18)), {"a": 18})
        self.assertEqual(self_chip._replica.waves, [[8], [8], [2]])
        self.assertEqual(int(self_chip._state_snapshots[tokens[:16]]["n"]), 16)

    def test_budget_is_a_bound(self):
        from opentsp_vllm.contracts import StepPlanError
        with self.assertRaisesRegex(StepPlanError, "token budget 6"):
            self.run_step(chip(rows=4, slots=0, budget=6), ("a", tuple(range(1, 8)), (1,), 0, 7))


if __name__ == "__main__":
    unittest.main()
