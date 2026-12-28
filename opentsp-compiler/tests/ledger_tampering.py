"""Deterministic tampering mutations applied to a serving log."""
from copy import deepcopy
import json
from pathlib import Path

from opentsp_adapters.observer import HostPolicyViolation, reconcile_ledger


def _of(events, kind):
    return [e for e in events if e["event"] == kind and e.get("phase") != "calibration"]


def _drop_trace(index):
    def change(events):
        trace = _of(events, "host_step")[index]["trace_id"]
        events[:] = [e for e in events if e.get("trace_id") != trace]
    return change


def _drop_host_and_completion(events):
    trace = _of(events, "host_step")[0]["trace_id"]
    events[:] = [e for e in events if e.get("trace_id") != trace or e["event"] == "device_run"]


def _rogue_run(events):
    events.append({**_of(events, "device_run")[-1], "trace_id": "rogue", "run_id": "rogue", "pid": 999999,
                   "source_digest": "f" * 64, "cycles": 123_456_789})


def _each(kind, change):
    def apply(events):
        for event in _of(events, kind):
            change(event)
    return apply


def _runs_after_completion(events):
    last = max(e["seq"] for e in events)
    late = max(e["ts_ns"] for e in events)
    for offset, run in enumerate(_of(events, "device_run"), 1):
        run.update(seq=last + offset, ts_ns=late + offset)


def _forged_outputs(events):
    for run in _of(events, "device_run"):
        run["cycles"] = 1
    for host in _of(events, "host_step"):
        host.update(input_digest="", batch_info={})
    for done in _of(events, "host_step_complete"):
        done["output_digest"] = "x"


def _shift_ranks(run):
    run["ranks"] = [rank + 1000 for rank in run["ranks"]]


def _change_token(events):
    done = next(e for e in _of(events, "host_step_complete") if e["output_ids"])
    done["output_ids"][0] += 1


TAMPERINGS = {
    "first_trace_deleted": _drop_trace(0),
    "last_trace_deleted": _drop_trace(-1),
    "host_and_completion_deleted": _drop_host_and_completion,
    "rogue_run_added": _rogue_run,
    "ranks_removed": _each("device_run", lambda run: run.pop("ranks")),
    "ranks_shifted": _each("device_run", _shift_ranks),
    "completions_moved_to_other_pids": _each("host_step_complete", lambda e: e.update(pid=e["pid"] + 1)),
    "output_hashes_zeroed": _each("host_step_complete", lambda e: e.update(output_digest="0" * 64)),
    "runs_after_completion": _runs_after_completion,
    "one_cycle_runs_and_forged_outputs": _forged_outputs,
    "one_cycle_runs": _each("device_run", lambda run: run.update(cycles=1)),
    "tokens_removed": _each("host_step", lambda e: e.pop("tokens")),
    "output_token_changed": _change_token,
}


def check_tampering(ledger_path, expected, **options):
    """Require the real log to pass and every tampered copy of it to fail. Returns the rejected names."""
    reconcile_ledger(ledger_path, expected=expected, **options)
    source = [json.loads(line) for line in Path(ledger_path).read_text().splitlines()]
    cases = dict(TAMPERINGS)
    if any(run["link_receives"] for run in _of(source, "device_run")):
        cases["receives_zeroed"] = _each("device_run", lambda run: run.update(link_receives=0))
    copy = Path(ledger_path).with_suffix(".tampered.jsonl")
    try:
        for name, change in cases.items():
            events = deepcopy(source)
            change(events)
            if events == source:
                raise AssertionError(f"tampering {name!r} changed nothing")
            copy.write_text("".join(json.dumps(e) + "\n" for e in events))
            try:
                reconcile_ledger(copy, expected=expected, **options)
            except HostPolicyViolation:
                continue
            raise AssertionError(f"tampered log accepted: {name}")
    finally:
        copy.unlink(missing_ok=True)
    return sorted(cases)
