"""Use the verified, live structured program as the numerical test subject."""
from pathlib import Path
import json
import os
import subprocess
import tempfile

from compiler_ir_evaluation import tensor


def lower(args, source, fmt="onnx"):
    code = subprocess.check_output([args.driver, "--format=" + fmt], input=source)
    checked = subprocess.check_output([args.opt, "--tsp-semantics", "--tsp-structure"], input=code)
    assert b'tsp.lowering = ' in checked and b'level = 1 : i64' in checked
    return subprocess.check_output([args.opt, "--emit-bytecode"], input=checked)


def execute(args, bc, feeds, mode, *, root=".", fault=None):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "feeds.json"
        path.write_text(json.dumps([tensor(x) for x in feeds]))
        # The provider trap is local to this evaluator process. It must
        # distinguish a disabled provider from a selected provider declining.
        env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP="1" if mode == "mandatory" else "0")
        if fault:
            env["TSPC_CHECK_FAULT"] = fault
        proc = subprocess.run([args.evaluator, str(path), str(root)], input=bc,
                              capture_output=True, env=env)
        return proc, json.loads(proc.stdout) if not proc.returncode else {}
