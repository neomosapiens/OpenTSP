"""Offline pure-Python regression tests for observer ledger invariants.

Exercises only the real standard APIs in `opentsp_adapters.observer` (no mocks, no
fake chip execution, no native SDK dependencies). Complements the real-ISS
suite in `test_ledger_reconciliation_device.py`.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opentsp_adapters.observer import (  # noqa: E402
    HostDeviceLedger,
    HostPolicyViolation,
    LedgerExpectation,
    _token_prefix_digest,
    reconcile_ledger,
)

SRC = "a" * 64


def _make_step(
    seq_base, step_idx, tokens, logit_rows, outputs, req_ids, *,
    dp_ranks=None, placement=None, prefix_d=None, chain_d=None,
    ts_base=1000, pid=100, tid=1, chips=(0,), cycles=10,
    include_complete_src=True, batch_info_extra=None,
):
    tr = f"{pid}-{tid}-{seq_base}-tr"
    bi = {"req_ids": list(req_ids)}
    if batch_info_extra:
        bi.update(batch_info_extra)
    h = {
        "event": "host_step", "pid": pid, "tid": tid, "seq": seq_base, "ts_ns": ts_base,
        "step": step_idx, "trace_id": tr, "engine": "iss_test",
        "source_digest": SRC, "expected_chips": len(chips),
        "tokens": tokens, "logit_rows": logit_rows,
        "input_digest": HostDeviceLedger.digest_tokens(tokens, logit_rows),
        "batch_info": bi, "row_req_ids": list(req_ids),
    }
    if dp_ranks is not None:
        h["row_dp_ranks"] = list(dp_ranks)
    if placement is not None:
        h["row_placement"] = list(placement)
    if prefix_d is not None:
        h["row_prefix_digests"] = list(prefix_d)
    if chain_d is not None:
        h["row_chain_digests"] = list(chain_d)
    d = {
        "event": "device_run", "pid": pid, "tid": tid, "seq": seq_base + 1, "ts_ns": ts_base + 1,
        "trace_id": tr, "run_id": f"run-{seq_base}", "device_class": "iss.System",
        "cycles": cycles, "chips": len(chips), "ranks": list(chips),
        "link_receives": 0, "source_digest": SRC,
    }
    c = {
        "event": "host_step_complete", "pid": pid, "tid": tid, "seq": seq_base + 2, "ts_ns": ts_base + 2,
        "trace_id": tr, "output_ids": list(outputs),
        "output_digest": HostDeviceLedger.digest_outputs(outputs),
    }
    if include_complete_src:
        c["source_digest"] = SRC
    return [h, d, c]


class ObserverLedgerOfflineTests(unittest.TestCase):
    def _reconcile(self, events, exp):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.jsonl"
            p.write_text("".join(json.dumps(e) + "\n" for e in events))
            return reconcile_ledger(p, expected=exp)

    def test_intra_step_prefix_reuse_rejected_and_same_req_chunking_allowed(self):
        exp_two = LedgerExpectation(SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1,), (9,)), ((1, 5), (42,))), dp_size=1)
        ev_intra = _make_step(
            1, 0, [[0, 0, 1], [0, 1, 5]], [0, 1], [9, 42], ["r0", "r1"],
            prefix_d=[_token_prefix_digest(()), _token_prefix_digest((1,))],
            chain_d=[_token_prefix_digest((1,)), _token_prefix_digest((1, 5))],
        )
        with self.assertRaises(HostPolicyViolation):
            self._reconcile(ev_intra, exp_two)

        # Same request spanning two contiguous rows in one step remains valid.
        exp_one = LedgerExpectation(SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1, 5), (42,)),), dp_size=1)
        ev_chunk = _make_step(
            1, 0, [[0, 0, 1], [0, 1, 5]], [1], [42], ["r0", "r0"], dp_ranks=[0, 0], placement=[0, 1],
            prefix_d=[_token_prefix_digest(()), _token_prefix_digest((1,))],
            chain_d=[_token_prefix_digest((1,)), _token_prefix_digest((1, 5))],
        )
        self.assertEqual(self._reconcile(ev_chunk, exp_one)["host_steps"], 1)

    def test_dp_prefix_isolation_and_prior_step_same_shard_reuse(self):
        exp_dp2_cross = LedgerExpectation(
            SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1,), (9,)), ((1, 5), (42,))), dp_size=2,
        )
        ev_cross = (
            _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"], dp_ranks=[0], placement=[0],
                       prefix_d=[_token_prefix_digest(())], chain_d=[_token_prefix_digest((1,))], ts_base=1000)
            + _make_step(4, 1, [[0, 1, 5]], [0], [42], ["r1"], dp_ranks=[1], placement=[1],
                         prefix_d=[_token_prefix_digest((1,))], chain_d=[_token_prefix_digest((1, 5))], ts_base=2000)
        )
        with self.assertRaises(HostPolicyViolation):
            self._reconcile(ev_cross, exp_dp2_cross)

        # Prior completed step on the SAME DP shard allows reuse, including concurrent reordered rows.
        exp_valid = LedgerExpectation(
            SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1,), (9,)), ((2,), (7,)), ((1, 5), (42,))), dp_size=2,
        )
        ev_valid = (
            _make_step(1, 0, [[0, 0, 1], [0, 0, 2]], [0, 1], [9, 7], ["r0", "r1"],
                       dp_ranks=[0, 1], placement=[0, 1],
                       prefix_d=[_token_prefix_digest(()), _token_prefix_digest(())],
                       chain_d=[_token_prefix_digest((1,)), _token_prefix_digest((2,))], ts_base=1000)
            + _make_step(4, 1, [[0, 1, 5]], [0], [42], ["r2"],
                         dp_ranks=[0], placement=[0],
                         prefix_d=[_token_prefix_digest((1,))], chain_d=[_token_prefix_digest((1, 5))], ts_base=2000)
        )
        self.assertEqual(self._reconcile(ev_valid, exp_valid)["host_steps"], 2)

    def test_duplicate_logit_rows_and_wrong_dp_shard_rejected(self):
        exp1 = LedgerExpectation(SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1,), (42,)),), dp_size=1)
        ev_dup_logit = _make_step(1, 0, [[0, 0, 1]], [0, 0], [999, 42], ["r0"])
        with self.assertRaises(HostPolicyViolation):
            self._reconcile(ev_dup_logit, exp1)

        ev_dp1_wrong = _make_step(1, 0, [[0, 0, 1]], [0], [42], ["r0"], dp_ranks=[5])
        with self.assertRaises(HostPolicyViolation):
            self._reconcile(ev_dp1_wrong, exp1)

        exp2 = LedgerExpectation(SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1, 5), (42,)),), dp_size=2)
        ev_dropped_dp = (
            _make_step(1, 0, [[0, 0, 1]], [], [], ["r0"], dp_ranks=[0], placement=[0], ts_base=1000)
            + _make_step(4, 1, [[0, 1, 5]], [0], [42], ["r0"], dp_ranks=None, ts_base=2000)
        )
        with self.assertRaises(HostPolicyViolation):
            self._reconcile(ev_dropped_dp, exp2)

    def test_row_placement_and_batch_info_consistency_checks(self):
        exp = LedgerExpectation(SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1,), (9,)), ((2,), (42,))), dp_size=2)
        bad_cases = [
            _make_step(1, 0, [[0, 0, 1], [0, 0, 2]], [0, 1], [9, 42], ["r0", "r1"], dp_ranks=[0, 1], placement=[0, 0]),
            _make_step(1, 0, [[0, 0, 1], [0, 0, 2]], [0, 1], [9, 42], ["r0", "r1"], dp_ranks=[0, 1], placement=[0, 99]),
            _make_step(1, 0, [[0, 0, 1], [0, 0, 2]], [0, 1], [9, 42], ["r0", "r1"], dp_ranks=[0, 1], placement=[0]),
            _make_step(1, 0, [[0, 0, 1], [0, 0, 2]], [0, 1], [9, 42], ["r0", "r1"], dp_ranks=[0, 1], placement=[1, 0]),
            _make_step(1, 0, [[0, 0, 1], [0, 0, 2]], [0, 1], [9, 42], ["r0", "r1"], dp_ranks=[0, 1], placement=[0, 1],
                       batch_info_extra={"row_placement": [1, 0]}),
            _make_step(1, 0, [[0, 0, 1], [0, 0, 2]], [0, 1], [9, 42], ["r0", "r1"], dp_ranks=[0, 1], placement=[0, 1],
                       batch_info_extra={"row_dp_ranks": [1, 0]}),
        ]
        for ev in bad_cases:
            with self.assertRaises(HostPolicyViolation):
                self._reconcile(ev, exp)

    def test_trace_step_emits_complete_source_digest_and_rejects_selective_strip(self):
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "emitted.jsonl"
            ledger = HostDeviceLedger(lp)
            with ledger.trace_step(
                "iss_test", input_digest="0" * 64, source_digest=SRC, expected_chips=1,
                tokens=[[0, 0, 1]], logit_rows=[0], row_req_ids=["r0"],
            ) as ctx:
                ledger.record_device_run(
                    "iss.System", chips=1, cycles=10, trace_id=ctx["trace_id"],
                    ranks=[0], link_receives=0, source_digest=SRC,
                )
                ctx["output_ids"] = [9]
            with ledger.trace_step(
                "iss_test", input_digest="0" * 64, source_digest=SRC, expected_chips=1,
                tokens=[[0, 1, 9]], logit_rows=[0], row_req_ids=["r0"],
            ) as ctx:
                ledger.record_device_run(
                    "iss.System", chips=1, cycles=10, trace_id=ctx["trace_id"],
                    ranks=[0], link_receives=0, source_digest=SRC,
                )
                ctx["output_ids"] = [42]
            events = ledger.read_events()
            completes = [e for e in events if e["event"] == "host_step_complete"]
            self.assertEqual(len(completes), 2)
            self.assertTrue(all(c.get("source_digest") == SRC for c in completes))
            exp = LedgerExpectation(SRC, 1, {0: [((0,), 0, 10, 1)]}, (((1,), (9, 42)),), dp_size=1)
            self.assertEqual(self._reconcile(events, exp)["host_steps"], 2)

            # Stripping source_digest from a single host_step_complete must be rejected.
            stripped = [dict(e) for e in events]
            next(e for e in stripped if e["event"] == "host_step_complete").pop("source_digest")
            with self.assertRaises(HostPolicyViolation):
                self._reconcile(stripped, exp)


if __name__ == "__main__":
    unittest.main()
