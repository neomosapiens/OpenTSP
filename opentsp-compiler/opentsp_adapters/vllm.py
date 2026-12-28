"""Reference V1 worker translation from physical scheduler output."""

import numpy as np

from tspc.executor import StepBatch


class Worker:
    """Bind this object to one DP worker and translate its scheduled sequences."""

    def __init__(self, replica):
        self.replica = replica
        self.state_slots = {}

    def run(self, requests, inputs, logits_rows, extra_args=None):
        """Each request supplies req_id, local page_table, visible_len and new write slots."""
        requests = tuple(requests)
        slots = [int(slot) for request in requests for slot in request.slots]
        counts = [len(request.slots) for request in requests]
        width = max((len(request.page_table) for request in requests), default=0)
        table = np.zeros((len(requests), width), np.int32)
        for i, request in enumerate(requests):
            table[i, :len(request.page_table)] = request.page_table
        default = self.replica.capabilities.state_slots
        batch = StepBatch(inputs, np.asarray(slots, np.int32), table,
                          np.asarray([r.visible_len for r in requests], np.int32),
                          np.asarray([0, *np.cumsum(counts)], np.int32),
                          np.asarray([self.state_slots.get(r.req_id, default) for r in requests], np.int32),
                          np.asarray(logits_rows, np.int32), extra_args or {})
        return self.replica.step(batch)


class KVConnector:
    """Export and restore a logical tensor span for a prefill/decode transport."""

    def __init__(self, replica):
        self.replica = replica

    def export(self, stage_id, name, span):
        return self.replica.export_state(stage_id, self.replica.dp_rank, name, span, verify_replicas=True)

    def restore(self, stage_id, name, span, contents):
        self.replica.import_state(stage_id, self.replica.dp_rank, name, span, contents)
