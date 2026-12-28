"""Deliberately break one observed behavior per isolated native executable."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def fingerprint(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def build(name, unit, before, after, folder, commands):
    key = f"CMakeFiles/tspc-ir-check.dir/{unit}.o"
    cc, = [c for c in commands if " -o " + key + " -c " in c]
    ld, = [c for c in commands if " -o bin/tspc-ir-check " in c]
    cmd = shlex.split(cc)
    source = Path(cmd[-1])
    body = source.read_text()
    assert body.count(before) == 1, (name, before)
    modified = folder / source.name
    modified.write_text(body.replace(before, after))
    obj = folder / (source.name + ".o")
    edited = folder / "observer"
    params = [v.replace(key, str(obj)) for v in cmd[:-1]] + ["-I" + str(source.parent), str(modified)]
    subprocess.run(params, check=True)
    link = shlex.split(ld)
    assert link[:2] == [":", "&&"] and link[-2:] == ["&&", ":"]
    subprocess.run([v.replace(key, str(obj)) if v != "bin/tspc-ir-check" else str(edited)
                    for v in link[2:-2]], check=True)
    return edited


def probe(item):
    name, unit, before, after, script, subject = item
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        edited = build(name, unit, before, after, path, commands)
        report = path / "comparison"
        env = dict(os.environ, TSPC_CHECK_MODE="mandatory", TSPC_CHECK_TRAP="1")
        if script in ("ranking_check", "index_execution"):
            env["TSPC_IR1_OBSERVATIONS"] = folder
        result = subprocess.run([sys.executable, str(tests / ("compiler_" + script + ".py")),
                                 "--driver", "bin/tspc-import", "--opt", "bin/tspc-opt", "--evaluator", str(edited),
                                 "--report", str(report)], env=env, capture_output=True)
        failures = [r for r in json.loads(report.read_text()) if not r["matched"]] if report.exists() else []
        assert result.returncode == 1 and "AssertionError:" in result.stderr.decode(), (name, result.stderr[-450:])
        case, = [r for r in failures if subject(r)]
        print(name, len(failures), case["id"], flush=True)
        return dict(id=name, file=unit, original=before, replacement=after, script=script, exit=result.returncode,
                    failed=[r["id"] for r in failures], witness=case,
                    diagnostic=result.stderr.decode().split("AssertionError:")[-1].strip()[:290])


def completed(row):
    return not row["mandatory"]["exit"] and not row["selected"]["exit"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--tests", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    tests = args.tests.resolve()
    report = args.report.resolve()
    os.chdir(args.build)
    exe = "bin/tspc-ir-check"
    checksum = fingerprint(exe)
    commands = subprocess.check_output(["ninja", "-t", "commands", "tspc-ir-check"], text=True).splitlines()
    jobs = [
        ("reverse", "lib/Reference/Map.cpp", "    Tensor value;",
         '    if (code == "sub") std::swap(args[0], args[1]);\n    Tensor value;', "mapped_execution",
         lambda r: r["id"] == "21/float32/000" and completed(r)),
        ("disabled-child", "lib/Reference/Map.cpp", "policy.selected() || fault ==",
         "policy.selected() || n == 2 || fault ==", "mapped_execution",
         lambda r: r["id"] == "helper" and r["mandatory"]["exit"] == 1 and
         "disabled provider contiguous-add at step 2" in r["mandatory"]["error"]),
        ("truncate", "lib/Reference/Indexing.cpp", "indices.read<int64_t>(j) :",
         "int32_t(indices.read<int64_t>(j)) :", "index_execution",
         lambda r: r["id"].endswith("-bad-4294967296") and r["exit"] == 0 and r["id"] == "axis-0-int64-0-1-bad-4294967296"),
        ("tie", "lib/Reference/Ranking.cpp", "return a < b;", "return a > b;", "ranking_check",
         lambda r: str(r["id"]) == "live--1-7-True" and r["observed"] != r["expected"]),
        ("state-order", "test/ir-check.cpp", "    tspc::reference::Evaluator evaluator(",
         """    mlir::Operation *first = nullptr;
    module->walk([&](mlir::Operation *op) {
      if (op->getName().getStringRef() != "tsp_struct.serving") return;
      if (op->getAttrOfType<mlir::DictionaryAttr>("program").getAs<mlir::StringAttr>("kernel") != "state_write") return;
      if (first) op->moveBefore(first);
      else first = op;
    });
    tspc::reference::Evaluator evaluator(""", "event_execution", lambda r: r["id"] == "fork" and completed(r)),
    ]
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(probe, jobs))
    assert fingerprint(exe) == checksum
    report.write_text(json.dumps(dict(original=checksum, probes=rows), indent=2) + "\n")
