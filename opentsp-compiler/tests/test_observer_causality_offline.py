"""Offline pure-Python regression tests for causality, stage ordering, replica ownership, and strict types."""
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
    ts_h=1000, ts_d=1001, ts_c=1002, pid=100, tid=1, chips=(0,), cycles=10,
    link_receives=0, include_complete_src=True,
):
    tr = f"{pid}-{tid}-{seq_base}-tr"
    h = {
        "event": "host_step", "pid": pid, "tid": tid, "seq": seq_base, "ts_ns": ts_h,
        "step": step_idx, "trace_id": tr, "engine": "iss_test",
        "source_digest": SRC, "expected_chips": len(chips),
        "tokens": tokens, "logit_rows": logit_rows,
        "input_digest": HostDeviceLedger.digest_tokens(tokens, logit_rows),
        "batch_info": {"req_ids": list(req_ids)}, "row_req_ids": list(req_ids),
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
        "event": "device_run", "pid": pid, "tid": tid, "seq": seq_base + 1, "ts_ns": ts_d,
        "trace_id": tr, "run_id": f"run-{pid}-{seq_base}", "device_class": "iss.System",
        "cycles": cycles, "chips": len(chips), "ranks": list(chips),
        "link_receives": link_receives, "source_digest": SRC,
    }
    c = {
        "event": "host_step_complete", "pid": pid, "tid": tid, "seq": seq_base + 2, "ts_ns": ts_c,
        "trace_id": tr, "output_ids": list(outputs),
        "output_digest": HostDeviceLedger.digest_outputs(outputs),
    }
    if include_complete_src:
        c["source_digest"] = SRC
    return [h, d, c]


class ObserverCausalityOfflineTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])
        self.assertNotIn("torch", sys.modules)

    def _reconcile(self, events, exp):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.jsonl"
            p.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
            return reconcile_ledger(p, expected=exp)

    def test_overlapping_prefix_reuse_and_same_request_continuation_rejected(self):
        exp_ov = LedgerExpectation(SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1,), (9,)), ((1, 5), (42,))), dp_size=1)
        # Cross-PID overlap: B starts at t=1005 before A completes at t=1020.
        ev_cross_pid = (
            _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"],
                       prefix_d=[_token_prefix_digest(())], chain_d=[_token_prefix_digest((1,))],
                       ts_h=1000, ts_d=1010, ts_c=1020, pid=100)
            + _make_step(4, 0, [[0, 1, 5]], [0], [42], ["r1"],
                         prefix_d=[_token_prefix_digest((1,))], chain_d=[_token_prefix_digest((1, 5))],
                         ts_h=1005, ts_d=1015, ts_c=1025, pid=200)
        )
        with self.assertRaisesRegex(HostPolicyViolation, "before producer completion"):
            self._reconcile(ev_cross_pid, exp_ov)

        # Same-PID overlap: h_B seq=2 ts=1005 before c_A seq=4 ts=1020.
        hA, dA, cA = _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"],
                                prefix_d=[_token_prefix_digest(())], chain_d=[_token_prefix_digest((1,))],
                                ts_h=1000, ts_d=1010, ts_c=1020, pid=100)
        hB, dB, cB = _make_step(10, 1, [[0, 1, 5]], [0], [42], ["r1"],
                                prefix_d=[_token_prefix_digest((1,))], chain_d=[_token_prefix_digest((1, 5))],
                                ts_h=1005, ts_d=1021, ts_c=1025, pid=100)
        hB["seq"], dA["seq"], cA["seq"], dB["seq"], cB["seq"] = 2, 3, 4, 5, 6
        with self.assertRaisesRegex(HostPolicyViolation, "before producer completion"):
            self._reconcile([hA, hB, dA, cA, dB, cB], exp_ov)

        # Valid causal reuse: B starts at t=1025 after A completes at t=1020.
        ev_valid = (
            _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"],
                       prefix_d=[_token_prefix_digest(())], chain_d=[_token_prefix_digest((1,))],
                       ts_h=1000, ts_d=1010, ts_c=1020, pid=100)
            + _make_step(4, 1, [[0, 1, 5]], [0], [42], ["r1"],
                         prefix_d=[_token_prefix_digest((1,))], chain_d=[_token_prefix_digest((1, 5))],
                         ts_h=1025, ts_d=1026, ts_c=1027, pid=100)
        )
        self.assertEqual(self._reconcile(ev_valid, exp_ov)["host_steps"], 2)

        # Overlapping same-request continuation rejected.
        exp_same = LedgerExpectation(SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1,), (5, 42)),), dp_size=1)
        hA2, dA2, cA2 = _make_step(1, 0, [[0, 0, 1]], [0], [5], ["r0"], ts_h=1000, ts_d=1010, ts_c=1020)
        hB2, dB2, cB2 = _make_step(10, 1, [[0, 1, 5]], [0], [42], ["r0"], ts_h=1005, ts_d=1021, ts_c=1025)
        hB2["seq"], dA2["seq"], cA2["seq"], dB2["seq"], cB2["seq"] = 2, 3, 4, 5, 6
        with self.assertRaisesRegex(HostPolicyViolation, "before prior step completion"):
            self._reconcile([hA2, hB2, dA2, cA2, dB2, cB2], exp_same)

        # Overlapping INDEPENDENT requests remain valid (no prefix reuse).
        exp_indep = LedgerExpectation(SRC, 2, {0: [((0,), 0, 10, 1)]}, (((1,), (9,)), ((2,), (7,))), dp_size=1)
        ev_indep = (
            _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"], ts_h=1000, ts_d=1010, ts_c=1020, pid=100)
            + _make_step(4, 0, [[0, 0, 2]], [0], [7], ["r1"], ts_h=1005, ts_d=1011, ts_c=1015, pid=200)
        )
        self.assertEqual(self._reconcile(ev_indep, exp_indep)["host_steps"], 2)

    def test_stage_causal_order_enforced_while_jsonl_permutation_and_pipelining_allowed(self):
        exp_2st = LedgerExpectation(SRC, 1, {0: [((0,), 0, 10, 1), ((1,), 0, 12, 1)]}, (((1,), (9,)),), dp_size=1)
        h_s, d0, c_s = _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"], chips=(0,), cycles=10, ts_h=1000, ts_d=1001, ts_c=1010)
        h_s["expected_chips"] = 2
        d1 = dict(d0, seq=3, ts_ns=1002, run_id="run-s1", chips=1, ranks=[1], cycles=12)
        c_s["seq"] = 4

        # Reversed causal stage order rejected.
        d1_first = dict(d1, seq=2, ts_ns=1001)
        d0_second = dict(d0, seq=3, ts_ns=1002)
        with self.assertRaisesRegex(HostPolicyViolation, "out of stage order"):
            self._reconcile([h_s, d1_first, d0_second, c_s], exp_2st)

        # Pure JSONL line permutation preserving causal seq/ts_ns remains valid.
        self.assertEqual(self._reconcile([c_s, d1, d0, h_s], exp_2st)["device_runs"], 2)

        # Multi-wave pipelined order [stage0, stage0, stage1, stage1] remains valid.
        exp_2w = LedgerExpectation(SRC, 1, {0: [((0,), 0, 10, 1), ((1,), 0, 12, 1)]}, (((1,), (9,)), ((2,), (7,))), dp_size=1)
        hw, dw0, cw = _make_step(1, 0, [[0, 0, 1], [0, 0, 2]], [0, 1], [9, 7], ["r0", "r1"],
                                 chips=(0,), cycles=10, ts_h=1000, ts_d=1001, ts_c=1020)
        hw["expected_chips"] = 2
        dw0b = dict(dw0, seq=3, ts_ns=1002, run_id="run-w1-s0")
        dw1a = dict(dw0, seq=4, ts_ns=1003, run_id="run-w0-s1", ranks=[1], cycles=12)
        dw1b = dict(dw0, seq=5, ts_ns=1004, run_id="run-w1-s1", ranks=[1], cycles=12)
        cw["seq"] = 6
        self.assertEqual(self._reconcile([hw, dw0, dw0b, dw1a, dw1b, cw], exp_2w)["device_runs"], 4)

    def test_replica_prefix_and_request_isolation(self):
        exp_2rep = LedgerExpectation(
            SRC, 1, {0: [((0,), 0, 10, 1)], 1: [((1,), 0, 10, 1)]},
            (((1,), (9,)), ((1, 5), (42,))), dp_size=1,
        )
        ev_xrep = (
            _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"], chips=(0,),
                       prefix_d=[_token_prefix_digest(())], chain_d=[_token_prefix_digest((1,))],
                       ts_h=1000, ts_d=1001, ts_c=1002)
            + _make_step(4, 1, [[1, 1, 5]], [0], [42], ["r1"], chips=(1,),
                         prefix_d=[_token_prefix_digest((1,))], chain_d=[_token_prefix_digest((1, 5))],
                         ts_h=2000, ts_d=2001, ts_c=2002)
        )
        with self.assertRaisesRegex(HostPolicyViolation, "prior causal prefix"):
            self._reconcile(ev_xrep, exp_2rep)

        exp_1req = LedgerExpectation(
            SRC, 1, {0: [((0,), 0, 10, 1)], 1: [((1,), 0, 10, 1)]},
            (((1,), (5, 42)),), dp_size=1,
        )
        ev_switch = (
            _make_step(1, 0, [[0, 0, 1]], [0], [5], ["r0"], chips=(0,), ts_h=1000, ts_d=1001, ts_c=1002)
            + _make_step(4, 1, [[1, 1, 5]], [0], [42], ["r0"], chips=(1,), ts_h=2000, ts_d=2001, ts_c=2002)
        )
        with self.assertRaisesRegex(HostPolicyViolation, "migrated across replicas"):
            self._reconcile(ev_switch, exp_1req)

    def test_strict_rank_and_event_integer_types_reject_booleans(self):
        exp0 = LedgerExpectation(SRC, 1, {0: [((0,), 0, 10, 1)]}, (((1,), (9,)),), dp_size=1)
        exp1 = LedgerExpectation(SRC, 1, {0: [((0,), 1, 10, 1)]}, (((1,), (9,)),), dp_size=1)

        bad_cases = []
        ev_lr0 = _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"], link_receives=False)
        bad_cases.append(("bool_lr_false", ev_lr0, exp0))
        ev_lr1 = _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"], link_receives=True)
        bad_cases.append(("bool_lr_true", ev_lr1, exp1))

        ev_chips = _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"])
        ev_chips[1]["chips"] = True
        bad_cases.append(("bool_chips", ev_chips, exp0))

        ev_exp_chips = _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"])
        ev_exp_chips[0]["expected_chips"] = True
        bad_cases.append(("bool_expected_chips", ev_exp_chips, exp0))

        ev_pid = _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"], pid=True, tid=True)
        bad_cases.append(("bool_pid_tid", ev_pid, exp0))

        ev_ts = _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"])
        ev_ts[0]["ts_ns"] = False
        bad_cases.append(("bool_ts_ns", ev_ts, exp0))

        ev_bi_rows = _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"])
        ev_bi_rows[0].pop("row_req_ids")
        ev_bi_rows[0]["batch_info"] = {"req_ids": ["r0"], "rows": True}
        bad_cases.append(("bool_bi_rows", ev_bi_rows, exp0))

        exp_bool_key = LedgerExpectation(SRC, 1, {False: [((0,), 0, 10, 1)]}, (((1,), (9,)),), dp_size=1)
        bad_cases.append(("bool_runs_key", _make_step(1, 0, [[0, 0, 1]], [0], [9], ["r0"]), exp_bool_key))

        for label, ev, exp in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(HostPolicyViolation):
                    self._reconcile(ev, exp)


if __name__ == "__main__":
    unittest.main()
