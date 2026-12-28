"""Compare traversal declarations against the complete pinned source environment."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from compiler_export_coverage import HISTORICAL
from compiler_source_inventory import external
from compiler_stablehlo_import_check import SERVING


HLO = """
module {
  func.func @main(%x: tensor<3xf32>, %y: tensor<3xf32>) -> (tensor<3xf32>, tensor<3xf32>) {
    %exp = "stablehlo.exp2"(%x) : (tensor<3xf32>) -> tensor<3xf32>
    %log = "stablehlo.log2"(%exp) : (tensor<3xf32>) -> tensor<3xf32>
    %f = "stablehlo.fma"(%x, %y, %log) : (tensor<3xf32>, tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    %r:2 = "stablehlo.optimization_barrier"(%f, %log) : (tensor<3xf32>, tensor<3xf32>) -> (tensor<3xf32>, tensor<3xf32>)
    return %r#1, %r#0 : tensor<3xf32>, tensor<3xf32>
  }
}
"""


POLICY = Path(__file__).with_name("fixtures") / "lowering_policy.json"


def names_digest(names):
    return sha256("\n".join(sorted(names)).encode()).hexdigest()


def drift(accounting, policy):
    """Targets whose route, domain or exclusion category is not the one on record, and changed categories.

    The record is a reviewed file. The compiler's own answer cannot change it, so an operator that loses its
    route fails here even if the compiler states a category and a reason for that.
    """
    routed = {name: domain for domain, names in policy["supported"].items() for name in names}
    broken = {k for k in routed.keys() | {k for k, v in accounting.items() if v.get("status") == "supported"}
              if accounting.get(k, {}).get("status") != "supported" or accounting[k].get("category") != routed.get(k)}
    groups = {}
    for name, entry in accounting.items():
        if entry.get("status") != "supported":
            groups.setdefault(entry.get("category"), []).append(name)
    broken |= {f"excluded/{k}" for k in groups.keys() | policy["excluded"].keys()
               if policy["excluded"].get(k) != dict(count=len(groups.get(k, ())), sha256=names_digest(groups.get(k, ())))}
    return sorted(broken)


def inventory():
    source = external()
    hlo = set(source["stablehlo"]["operations"])
    torch = set(source["torch"]["operators"]) | set(source["export_primitives"])
    required = ({"torch.ops.aten." + k for k in HISTORICAL} | set(source["export_primitives"]) |
                {f"torch.ops.{domain}.{op}.default" for domain in ("opentsp", "porbeagle") for op in SERVING})
    required.update("torch.ops.aten." + k for k in (
        "scalar_tensor.default", "scalar_tensor.out", "add.out", "sub.out", "max.dim_max"))
    required.update(f"torch.ops.aten._foreach_{op}.{kind}"
                    for op in ("add", "sub", "mul", "div")
                    for kind in ("List", "Scalar", "ScalarList", "Tensor")
                    if (op, kind) != ("sub", "Tensor"))
    assert required <= torch and len(hlo) == 121
    return hlo, torch, required


def problems(want, got, required):
    broken = []
    for key in sorted(want | set(got)):
        if key not in got or key not in want:
            broken.append(key)
        elif key in required and not got[key]:
            broken.append(key)
        elif got[key] is not None and (not isinstance(got[key], str) or not got[key]):
            broken.append(key)
    return broken


def accounting_problems(want, route_table, accounting_table, required):
    broken = []
    for key in sorted(want | set(accounting_table)):
        if key not in accounting_table or key not in want:
            broken.append(key)
            continue
        entry = accounting_table[key]
        if not isinstance(entry, dict):
            broken.append(key)
            continue
        status = entry.get("status")
        category = entry.get("category")
        reason = entry.get("reason")
        if status not in ("supported", "excluded") or not isinstance(category, str) or not category.strip() or (
                not isinstance(reason, str) or not reason.strip()):
            broken.append(key)
            continue
        routed = route_table.get(key) is not None
        if routed and status != "supported":
            broken.append(key)
        elif not routed and (status != "excluded" or key in required):
            broken.append(key)
    return broken


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    hlo, torch, required = inventory()
    source = subprocess.check_output([args.driver, "--format=stablehlo"], input=HLO.encode())
    proc = subprocess.run([args.opt, "--tsp-semantics", "--tsp-structure"], input=source, capture_output=True)
    flags = subprocess.check_output([args.driver, "--help"])
    routes = json.loads(subprocess.check_output([args.driver, "--structured-inventory"])) if (
        b"--structured-inventory" in flags) else {}
    stable, export = routes.get("stablehlo", {}), routes.get("export", {})
    accounting = routes.get("accounting", {})
    stable_acc = accounting.get("stablehlo", {}) if isinstance(accounting, dict) else {}
    export_acc = accounting.get("export", {}) if isinstance(accounting, dict) else {}
    # An unresolved custom_call has no executable meaning. It must never
    # receive a mandatory traversal by matching the dialect namespace.
    failures = problems(hlo, stable, hlo - {"stablehlo.custom_call"}) + problems(torch, export, required)
    if export.get("torch.ops.aten.scalar_tensor.out") != "write-version":
        failures.append("scalar tensor destination write")
    if stable.get("stablehlo.custom_call") is not None:
        failures.append("opaque custom_call")
    accounting_failures = (
        accounting_problems(hlo, stable, stable_acc, hlo - {"stablehlo.custom_call"})
        + accounting_problems(torch, export, export_acc, required)
    )
    policy = json.loads(POLICY.read_text())
    accounting_failures += drift(export_acc, policy)
    cc_acc = stable_acc.get("stablehlo.custom_call") if isinstance(stable_acc, dict) else None
    if not isinstance(cc_acc, dict) or cc_acc.get("status") != "excluded" or cc_acc.get("category") != "opaque-external":
        accounting_failures.append("stablehlo.custom_call")
    unaccounted = sorted(
        k for domain_name, want, acc_table in (("stablehlo", hlo, stable_acc), ("export", torch, export_acc))
        for k in want if not isinstance(acc_table, dict) or k not in acc_table
    )
    expected = ["coordinate-map", "coordinate-map", "coordinate-map", "barrier", "return"]
    found = re.findall(r'strategy = "(.*?)"', proc.stdout.decode())
    report = dict(source=dict(stablehlo=len(hlo), export=len(torch)), traversal=routes,
                  open=sorted(k for table in (stable, export) for k, v in table.items() if v is None),
                  unaccounted=unaccounted, accounting_failures=accounting_failures,
                  obligations=sorted(required), failures=failures,
                  expected=expected, actual=found, error=proc.stderr.decode(errors="replace")[:240])
    args.report.write_text(json.dumps(report, sort_keys=True) + "\n")
    if proc.returncode or expected != found or failures or unaccounted or accounting_failures:
        raise AssertionError(
            f"{len(failures)} missing traversal decisions, {len(unaccounted)} unaccounted entries, "
            f"{len(accounting_failures)} accounting failures, or broken direct HLO {report['error'][:124]}"
        )
    for k in ("_operator.getitem", "torch.ops.aten.mm.default", "torch.ops.aten._foreach_div.ScalarList", "torch.ops.opentsp.kv_write.default"):
        partial = dict(export)
        del partial[k]
        assert problems(torch, partial, required) == [k]
        partial[k] = None
        assert problems(torch, partial, required) == [k]
    # The compiler withdraws a route and explains it, moves one to another domain, and relabels an exclusion.
    pooled, relabelled = "torch.ops.aten.adaptive_avg_pool2d.default", "torch.ops.aten.stft.default"
    for target, entry, broken in (
        (pooled, dict(status="excluded", category="test", reason="x"), {pooled, "excluded/test"}),
        (pooled, dict(export_acc[pooled], category="broadcast"), {pooled}),
        (relabelled, dict(export_acc[relabelled], category="sparse-storage"),
         {"excluded/" + export_acc[relabelled]["category"], "excluded/sparse-storage"}),
    ):
        altered = deepcopy(export_acc)
        altered[target] = entry
        assert set(drift(altered, policy)) == broken
    del_acc = dict(export_acc)
    del del_acc["torch.ops.aten.mm.default"]
    assert "torch.ops.aten.mm.default" in accounting_problems(torch, export, del_acc, required)
    bad_cc = dict(stable_acc)
    bad_cc["stablehlo.custom_call"] = {"status": "supported", "category": "opaque-external", "reason": "forged"}
    assert "stablehlo.custom_call" in accounting_problems(hlo, stable, bad_cc, hlo - {"stablehlo.custom_call"})
    blank_reason = dict(export_acc)
    first_key = next(iter(blank_reason))
    blank_reason[first_key] = dict(blank_reason[first_key], reason=" ")
    assert first_key in accounting_problems(torch, export, blank_reason, required)
