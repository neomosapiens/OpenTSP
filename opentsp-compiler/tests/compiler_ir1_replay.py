"""Rerun independent source oracles on both dispatch modes of the active structured program."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from compiler_ir_evaluation import digest


def _is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _valid_observation(obs, mode):
    if obs.get("mode") != mode or obs.get("code") not in (0, 1):
        return False
    if not (_is_hex64(obs.get("source")) and _is_hex64(obs.get("structured")) and _is_hex64(obs.get("feeds"))
            and _is_hex64(obs.get("program"))):
        return False
    if obs["source"] == obs["structured"]:
        return False
    if obs["code"] == 0:
        if obs.get("parent") != obs["source"]:  # The evaluator reports which program its body was lowered from.
            return False
        disp = obs.get("dispatch")
        trace = obs.get("trace")
        outputs = obs.get("outputs")
        if not isinstance(disp, list) or not disp or not isinstance(trace, list) or not trace:
            return False
        if not isinstance(outputs, list) or (not outputs and not obs.get("state")):
            return False
        if mode == "mandatory" and not all(
            isinstance(d, dict) and d.get("provider") == "mandatory" and d.get("optional") is False
            for d in disp
        ):
            return False
    else:
        reason = obs.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return False
    return True


def _obs_sig(obs):
    # The modes differ in their providers. Their sources are separate exports of one program, see `replay`.
    return Counter(digest({k: v for k, v in x.items() if k not in ("mode", "dispatch", "source", "structured", "parent")})
                   for x in obs)


def _bindings_match(comparisons, obs):
    """Join each comparison to one execution, by its program, its inputs and all that the execution returned."""
    if not obs or len({(x["source"], x["feeds"], x["code"]) for x in obs}) != len(obs):
        return False
    fields = ("bytecode", "inputs", "replay")
    if not all(_is_hex64(c.get(k)) for c in comparisons for k in fields):
        return False
    return Counter(tuple(c[k] for k in fields) for c in comparisons) == Counter(
        (x["source"], x["feeds"], digest(x)) for x in obs)


def run(suite, script, count, args):
    row = dict(id=suite, expected=count, matched=True)
    for mode in ("mandatory", "selected"):
        with tempfile.TemporaryDirectory() as work:
            report = Path(work) / "comparison"
            env = dict(os.environ, TSPC_IR1_OBSERVATIONS=work, TSPC_CHECK_MODE=mode,
                       TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            process = subprocess.run([sys.executable, str(Path(__file__).with_name(script)),
                                      "--driver", args.driver, "--opt", args.opt, "--evaluator", args.evaluator,
                                      "--report", str(report)], env=env, capture_output=True)
            comparisons = json.loads(report.read_text()) if report.exists() else []
            obs = [json.loads(file.read_text()) for file in Path(work).glob("*.json")]
            obs.sort(key=lambda x: (x.get("source", ""), x.get("feeds", ""), x.get("code", -1), digest(x.get("outputs"))))
            row[mode] = dict(exit=process.returncode, diagnostic=process.stderr.decode()[-600:],
                             comparisons=comparisons, observed=obs)
            ids = [str(r["id"]) for r in comparisons]
            row["matched"] &= (process.returncode == 0 and len(set(ids)) == len(comparisons) == count
                               and all(r["matched"] for r in comparisons) and len(obs) == count
                               and all(_valid_observation(x, mode) for x in obs)
                               and _bindings_match(comparisons, obs))
    if row["matched"]:
        row["matched"] &= (
            [x["id"] for x in row["mandatory"]["comparisons"]] == [x["id"] for x in row["selected"]["comparisons"]]
            and _obs_sig(row["mandatory"]["observed"]) == _obs_sig(row["selected"]["observed"])
        )
    return row


def qualify(suites):
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda x: run(*x, args), suites))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    if failed:
        raise AssertionError(f"IR-1 observations disagree with source execution or coverage for {failed}")
