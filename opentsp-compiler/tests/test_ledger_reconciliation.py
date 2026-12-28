"""A serving log has to show every selection that the requests needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opentsp_adapters.observer import (  # noqa: E402
    HostDeviceLedger, HostPolicyViolation, LedgerExpectation, reconcile_ledger,
)

SOURCE = "a" * 64


def _log(steps):
    events = []
    for index, (tokens, selected, outputs) in enumerate(steps):
        common = dict(trace_id=f"t{index}", pid=1, tid=1, source_digest=SOURCE)
        events += [
            dict(common, event="host_step", step=index, tokens=tokens, logit_rows=selected,
                 input_digest=HostDeviceLedger.digest_tokens(tokens, selected)),
            dict(common, event="device_run", run_id=f"r{index}", cycles=10, device_class="ISS", ranks=[0], chips=1,
                 link_receives=0),
            dict(common, event="host_step_complete", output_ids=outputs,
                 output_digest=HostDeviceLedger.digest_outputs(outputs)),
        ]
    return [dict(event, seq=seq) for seq, event in enumerate(events)]


class LedgerReconciliation(unittest.TestCase):
    def reconcile(self, steps, requests):
        expected = LedgerExpectation(SOURCE, 1, {0: [((0,), 0, 10, 1)]}, requests)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in _log(steps)))
            return reconcile_ledger(path, expected=expected)

    def test_equal_requests_need_a_selection_each(self):
        """Two equal requests make equal steps. A log without the last of them does not serve both."""
        request = ((5, 6), (7, 8))
        serve = [([[0, 0, 5]], [], []), ([[0, 1, 6]], [0], [7]), ([[0, 2, 7]], [0], [8])]
        self.assertEqual(self.reconcile(serve * 2, (request, request))["trace_ids_matched"], 6)
        for steps, requests in ((serve * 2, (request,)), ((serve * 2)[:-1], (request, request)),
                                (serve, (request, request))):
            with self.assertRaises(HostPolicyViolation):
                self.reconcile(steps, requests)

    def test_a_cached_prefix_is_consumed_once(self):
        """The prefix cache can serve the first row of the second request. Its selections still run."""
        request = ((5, 6), (7, 8))
        select = [([[0, 1, 6]], [0], [7]), ([[0, 2, 7]], [0], [8])]
        steps = [([[0, 0, 5]], [], []), *select, *select]
        self.assertEqual(self.reconcile(steps, (request, request))["trace_ids_matched"], 5)


if __name__ == "__main__":
    unittest.main()
