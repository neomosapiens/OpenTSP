"""Run the public IR-1 walkthrough against the selected pair of binaries."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

p = argparse.ArgumentParser()
p.add_argument("--driver", required=True)
p.add_argument("--opt", required=True)
p.add_argument("--report", type=Path, required=True)
args = p.parse_args()
docs = Path(__file__).resolve().parents[1] / "tspc" / "docs"
page = docs / "native-structure" / "README.md"
scripts = re.findall(r"```bash\n(.*?)\n```", page.read_text() if page.exists() else "", re.DOTALL)
if len(scripts) != 1 or "(native-structure/README.md)" not in (docs / "README.md").read_text():
    raise AssertionError("missing runnable structured compiler walkthrough")
with tempfile.TemporaryDirectory() as tmp:
    env = dict(os.environ, TSPC_IMPORT=str(Path(args.driver).resolve()), TSPC_OPT=str(Path(args.opt).resolve()))
    subprocess.run(["bash", "-ec", scripts[0]], cwd=tmp, check=True, env=env, capture_output=True)
    folder = Path(tmp)
    data = json.loads((folder / "routes.json").read_text())
    text = (folder / "verified.mlir").read_text()
    ops = re.findall(r'= "tsp_struct\.(\w+)"\(', text)
    leaves = re.findall(r'leaf = "([^"]+)"', text)
    assert data["stablehlo"]["stablehlo.gather"] == "indexed"
    assert ops == ["map", "indexed", "fold"]
    assert leaves == ["add", "take", "maximum", "subtract_exp", "sum", "divide"]
    assert "tsp.lowering =" in text and "level = 1 : i64" in text
    args.report.write_text(json.dumps(dict(operations=ops, leaves=leaves, matched=True)) + "\n")
