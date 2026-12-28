"""ISS-simulated regression tests for request-level ledger reconciliation."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from opentsp_adapters.campaign_verify import eager_reference_generate_dense
from opentsp_adapters.compiled_chip import CompiledChip
from opentsp_adapters.observer import (
    HostDeviceLedger,
    HostExecutionGuard,
    HostPolicyViolation,
    LedgerExpectation,
    reconcile_ledger,
)
from opentsp_models import ModelLayers
from opentsp_vllm.contracts import PlanRequest
from tspc import staged
from tspc.loader import DeploymentManifest


def _make_dense_gpt2(target: Path) -> Path:
    from test_dp_collective_regressions import DpCollectiveRegressionTests

    return DpCollectiveRegressionTests()._make_dense_gpt2(target)


def _build_bundle(work_dir: Path, dense: Path, *, axis: str = "tp", size: int = 1,
                  rows: int = 2, slots: int = 128, state_slots: int = 2) -> Path:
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


class LedgerReconciliationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name)
        cls._dense = _make_dense_gpt2(base / "gen")
        cls._tp1_manifest = _build_bundle(base / "tp1", cls._dense, axis="tp", size=1, slots=96, state_slots=1)
        cls._dp2_manifest = _build_bundle(base / "dp2", cls._dense, axis="dp", size=2, slots=128, state_slots=2)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _check(self, td: Path, events, expected):
        p = td / "candidate.jsonl"
        p.write_text("".join(json.dumps(e) + "\n" for e in events))
        return reconcile_ledger(p, expected=expected)

    def test_negative_witnesses_and_pinned_request_ids(self):
        prompts = [[1, 5, 6], [2, 5, 6]]
        oracle = eager_reference_generate_dense(self._dense, prompts, max_tokens=2)
        man = DeploymentManifest.read(self._tp1_manifest)
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            ledger_path = td / "real.jsonl"
            ledger = HostDeviceLedger(ledger_path)
            chip = CompiledChip(self._tp1_manifest, self._dense, ots_asm=os.environ["OTS_ASM"], observer=ledger)
            outputs = []
            try:
                chip.load_model(str(self._dense))
                with HostExecutionGuard(ledger=ledger, strict_math=True, disallow_undeclared_reads=True, disallow_model_helpers=True):
                    for idx, prompt in enumerate(prompts):
                        chip.zero_pool()
                        ids = list(prompt)
                        toks = []
                        for pos in range(len(prompt) + 1):
                            sp = chip.plan_step([PlanRequest(f"r{idx}", ids, [1, 2], pos, 1)])
                            res = chip.step(sp)
                            if pos >= len(prompt) - 1:
                                t = int(res.sampled_token_ids[0])
                                ids.append(t)
                                toks.append(t)
                        outputs.append(toks)
            finally:
                chip.close()
            self.assertEqual(outputs, oracle)
            exp = LedgerExpectation.from_bundle(man, zip(prompts, oracle, strict=True))
            ev = ledger.read_events()
            hosts = [e for e in ev if e.get("event") == "host_step"]
            self.assertEqual(len(hosts), 8)

            # Control accepts cleanly.
            rec = self._check(td, ev, exp)
            self.assertEqual(rec["host_steps"], 8)
            self.assertEqual(rec["device_runs"], 8)

            # Explicit request_ids pin accepts matching order and rejects swapped IDs.
            exp_pin = LedgerExpectation.from_bundle(man, zip(prompts, oracle, strict=True), request_ids=("r0", "r1"))
            self._check(td, ev, exp_pin)
            exp_pin_bad = LedgerExpectation.from_bundle(man, zip(prompts, oracle, strict=True), request_ids=("r1", "r0"))
            with self.assertRaises(HostPolicyViolation):
                self._check(td, ev, exp_pin_bad)

            # Witness 1: swapped completions against unchanged real ledger.
            (a, u), (b, v) = exp.requests
            with self.assertRaises(HostPolicyViolation):
                self._check(td, ev, LedgerExpectation(exp.source_digest, exp.rows, exp.runs, ((a, v), (b, u)), dp_size=exp.dp_size))

            # Witness 2: mutate batch_info.req_ids to ['unknown'].
            t_id = deepcopy(ev)
            next(e for e in t_id if e["event"] == "host_step")["batch_info"]["req_ids"] = ["unknown"]
            with self.assertRaises(HostPolicyViolation):
                self._check(td, t_id, exp)

            # Witness 3: drop second request's pos=1 and reindex step ordinals contiguously 0..6.
            drop = hosts[5]["trace_id"]
            t_drop = [deepcopy(e) for e in ev if e.get("trace_id") != drop]
            for i, e in enumerate(x for x in t_drop if x["event"] == "host_step"):
                e["step"] = i
            with self.assertRaises(HostPolicyViolation):
                self._check(td, t_drop, exp)

            # Witness 4: swap first and last step numbers.
            t_swap = deepcopy(ev)
            hs = [e for e in t_swap if e["event"] == "host_step"]
            hs[0]["step"], hs[7]["step"] = hs[7]["step"], hs[0]["step"]
            with self.assertRaises(HostPolicyViolation):
                self._check(td, t_swap, exp)

            # Witness 5: device_class substring 'missing' (contains 'iss') on an execution device_run.
            t_cls = deepcopy(ev)
            next(
                e for e in t_cls
                if e["event"] == "device_run" and e.get("trace_id") == hosts[0]["trace_id"]
            )["device_class"] = "missing"
            with self.assertRaises(HostPolicyViolation):
                self._check(td, t_cls, exp)

            # Witness 6: host_step_complete source_digest tampered.
            t_done = deepcopy(ev)
            next(e for e in t_done if e["event"] == "host_step_complete")["source_digest"] = "0" * 64
            with self.assertRaises(HostPolicyViolation):
                self._check(td, t_done, exp)

            # Witness 7a: pure JSONL line-order permutation preserves causal (seq, ts_ns, step) and is accepted.
            final = hosts[7]["trace_id"]
            t_line_perm = [deepcopy(e) for e in ev if e.get("trace_id") == final] + [
                deepcopy(e) for e in ev if e.get("trace_id") != final
            ]
            self.assertEqual(self._check(td, t_line_perm, exp)["host_steps"], len(hosts))

            # Witness 7b: causal decode_first (decode actually carries earlier seq/ts_ns/step than prefill) must refuse.
            t_decode_first = deepcopy(ev)
            hs_df = [e for e in t_decode_first if e["event"] == "host_step"]
            first_tr, last_tr = hs_df[0]["trace_id"], hs_df[7]["trace_id"]
            first_ev = [e for e in t_decode_first if e.get("trace_id") == first_tr]
            last_ev = [e for e in t_decode_first if e.get("trace_id") == last_tr]
            first_meta = [(e["seq"], e.get("ts_ns")) for e in first_ev]
            last_meta = [(e["seq"], e.get("ts_ns")) for e in last_ev]
            for e, (s, t) in zip(first_ev, last_meta, strict=True):
                e["seq"] = s
                if t is not None:
                    e["ts_ns"] = t
            for e, (s, t) in zip(last_ev, first_meta, strict=True):
                e["seq"] = s
                if t is not None:
                    e["ts_ns"] = t
            hs_df[0]["step"], hs_df[7]["step"] = hs_df[7]["step"], hs_df[0]["step"]
            with self.assertRaises(HostPolicyViolation):
                self._check(td, t_decode_first, exp)

    def test_dp2_concurrent_reordered_and_prefix_reuse_ledger(self):
        rng = np.random.default_rng(3033)
        prefix = rng.integers(1, 63, size=16).tolist()
        p0 = rng.integers(1, 63, size=4).tolist()
        p1 = rng.integers(1, 63, size=4).tolist()
        p3 = prefix + [int(rng.integers(1, 63))]
        p4 = prefix + [int((p3[-1] % 60) + 1)]
        w0, w1 = eager_reference_generate_dense(self._dense, [p0, p1], max_tokens=2)
        w3, w4 = eager_reference_generate_dense(self._dense, [p3, p4], max_tokens=1)
        man = DeploymentManifest.read(self._dp2_manifest)

        # Sub-case 1: concurrent reordered [p0, p1] <-> [p1, p0] with row_dp_ranks and row_placement.
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            lp = td / "dp2.jsonl"
            ledger = HostDeviceLedger(lp)
            chip = CompiledChip(self._dp2_manifest, self._dense, ots_asm=os.environ["OTS_ASM"], observer=ledger)
            try:
                chip.load_model(str(self._dense))
                chip._budget = 32
                with HostExecutionGuard(ledger=ledger, strict_math=True, disallow_undeclared_reads=True, disallow_model_helpers=True):
                    ids0, ids1 = list(p0), list(p1)
                    out0, out1 = [], []
                    pos = 0
                    while len(out0) < 2:
                        reqs = [PlanRequest("a", ids0, [1], pos, 1), PlanRequest("b", ids1, [2], pos, 1)]
                        if pos % 2 == 1:
                            reqs.reverse()
                        sp = chip.plan_step(reqs)
                        res = chip.step(sp)
                        got = dict(zip(sp.logit_req_ids, res.sampled_token_ids.tolist(), strict=True))
                        if got:
                            out0.append(int(got["a"]))
                            ids0.append(int(got["a"]))
                            out1.append(int(got["b"]))
                            ids1.append(int(got["b"]))
                        pos += 1
                self.assertEqual((out0, out1), (w0, w1))
            finally:
                chip.close()
            ev = ledger.read_events()
            exp = LedgerExpectation.from_bundle(man, [(p0, w0), (p1, w1)], request_ids=("a", "b"))
            rec = self._check(td, ev, exp)
            self.assertEqual(rec["host_steps"], pos)
            # Negative: forging a DP rank migration for request 'a' on a step is refused.
            t_mig = deepcopy(ev)
            hosts = [e for e in t_mig if e["event"] == "host_step"]
            idx_a = hosts[-1]["row_req_ids"].index("a")
            hosts[-1]["row_dp_ranks"][idx_a] = 1 - hosts[-1]["row_dp_ranks"][idx_a]
            with self.assertRaises(HostPolicyViolation):
                self._check(td, t_mig, exp)

        # Sub-case 2: legitimate causal prefix reuse (p4 forks at pos=16 from p3's committed prefix).
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            lp = td / "prefix.jsonl"
            ledger = HostDeviceLedger(lp)
            chip = CompiledChip(self._dp2_manifest, self._dense, ots_asm=os.environ["OTS_ASM"], observer=ledger)
            try:
                chip.load_model(str(self._dense))
                chip._budget = 32
                with HostExecutionGuard(ledger=ledger, strict_math=True, disallow_undeclared_reads=True, disallow_model_helpers=True):
                    g3 = int(chip.step(chip.plan_step([PlanRequest("p3", p3, [1, 2], 0, 17)])).sampled_token_ids[0])
                    g4 = int(chip.step(chip.plan_step([PlanRequest("p4", p4, [1, 3], 16, 1)])).sampled_token_ids[0])
                self.assertEqual((g3, g4), (w3[0], w4[0]))
            finally:
                chip.close()
            ev = ledger.read_events()
            exp = LedgerExpectation.from_bundle(man, [(p3, w3), (p4, w4)], request_ids=("p3", "p4"))
            self._check(td, ev, exp)
            # Negative: tampering p4's row_prefix_digests is refused.
            t_bad = deepcopy(ev)
            h_p4 = next(e for e in t_bad if e["event"] == "host_step" and e.get("row_req_ids") == ["p4"])
            h_p4["row_prefix_digests"][0] = "0" * 64
            with self.assertRaises(HostPolicyViolation):
                self._check(td, t_bad, exp)


if __name__ == "__main__":
    unittest.main()
