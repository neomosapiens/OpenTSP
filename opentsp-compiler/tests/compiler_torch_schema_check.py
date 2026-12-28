"""Compare the native overload table to the installed, pinned dispatcher schemas."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import torch
from torch._export.serde.schema import SCHEMA_VERSION

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tspc import ops


@lru_cache(maxsize=None)
def _snapshot():
    # Torch registers more operators when an export runs or an extension is imported. The declared
    # environment is a fresh interpreter that has imported only this module.
    child = "import json, compiler_torch_schema_check as t; print(json.dumps(t.registered()))"
    return subprocess.check_output([sys.executable, "-W", "ignore", "-c", child], cwd=Path(__file__).parent)


def expected():
    return json.loads(_snapshot())


def registered():
    records = {}
    for schema in torch._C._jit_get_all_schemas():
        target = "torch.ops." + schema.name.replace("::", ".") + "." + (schema.overload_name or "default")
        if target in records:
            raise ValueError("duplicate " + target)
        row = {"signature": str(schema), "mutable": schema.is_mutable}
        for field, ports in (("inputs", schema.arguments), ("outputs", schema.returns)):
            row[field] = []
            for p in ports:
                record = {"name": p.name, "type": str(p.real_type), "keyword": p.kwarg_only}
                if p.has_default_value():
                    record["default"] = repr(p.default_value)
                if p.alias_info is not None:
                    a = p.alias_info
                    record["alias"] = dict(before=sorted(a.before_set), after=sorted(a.after_set), write=a.is_write)
                row[field].append(record)
        records[target] = row
    return records


def digest(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt")
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if torch.__version__.split("+")[0] != "2.13.0" or SCHEMA_VERSION != (8, 20):
        raise ValueError("expected pinned torch.export version 8.20")
    required = expected()
    if args.historical:
        # The legacy explicit registry exposed serving keys. Measure the gap
        # even granting it full torch declarations for those keys.
        records = {key: required[key] for key in ("torch.ops." + name for name in ops.SERVING_OPS)}
    else:
        result = json.loads(subprocess.check_output([args.driver, "--torch-schemas"]))
        records = result["operators"]
        if (result["torch"], result["export"], result["aten"]) != ("2.13.0", [8, 20], 10):
            raise AssertionError("incorrect native schema version")
    missing = sorted(required.keys() - records.keys())
    extra = sorted(records.keys() - required.keys())
    changed = sorted(k for k in required.keys() & records.keys() if records[k] != required[k])
    args.report.write_text(json.dumps({"torch": torch.__version__, "expected": digest(required),
        "actual": digest(records), "cases": len(required),
        "domains": Counter(k.split(".")[2] for k in required),
        "extra": extra, "missing": missing, "changed": changed}, indent=2) + "\n")
    if missing or extra or changed:
        raise AssertionError(f"{len(missing)} missing, {len(extra)} extra and {len(changed)} changed "
                             f"overloads including {(missing + extra + changed)[:3]}")
    # Remove the same overload from candidate-derived cases and observations.
    # Its scalar overload and the other adds still match.
    both = records.copy()
    both.pop("torch.ops.aten.add.Tensor")
    if required.keys() - both.keys() != {"torch.ops.aten.add.Tensor"}:
        raise AssertionError("missing overload survived")


if __name__ == "__main__":
    main()
