"""Reference SGLang model-runner and radix-cache translation."""

import numpy as np

from tspc.executor import StepBatch
from opentsp_adapters.vllm import KVConnector


class ModelRunner:
    """Translate a ForwardBatch after the scheduler has allocated physical pages."""

    def __init__(self, replica):
        self.replica = replica

    def forward(self, batch, host_inputs, logits_rows, extra_args=None):
        step = StepBatch(host_inputs, np.asarray(batch.out_cache_loc, np.int32),
                         np.asarray(batch.page_table, np.int32), np.asarray(batch.seq_lens, np.int32),
                         np.asarray(batch.cu_seqlens_q, np.int32), np.asarray(batch.state_slots, np.int32),
                         np.asarray(logits_rows, np.int32), extra_args or {})
        return self.replica.step(step)


class RadixState:
    def __init__(self, replica):
        self.replica = replica

    def snapshot(self, state_slot):
        return self.replica.read_state_slot(state_slot)

    def restore(self, state_slot, snapshot):
        self.replica.write_state_slot(state_slot, snapshot)

    def fork(self, source_slot, destination_slot):
        self.replica.copy_state_slot(source_slot, destination_slot)


class PrefillDecodeLink(KVConnector):
    """Use the same logical state span API for SGLang's PD transport."""
