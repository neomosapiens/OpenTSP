"""Reconcile all source declaration families independently of the candidate."""
import argparse
from copy import deepcopy
from hashlib import sha256
from importlib.resources import files
import inspect
import json
import operator
from pathlib import Path
import subprocess
import sys

import onnx
from onnx import TensorProto as T
from mlir.dialects import stablehlo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compiler_collective_source_check as collective_checks
from compiler_collective_source_check import ALGORITHMS
import compiler_formal_check as formal_checks
import compiler_onnx_binding_check as binding_checks
from compiler_onnx_binding_check import PROMISED
from compiler_schema_check import declaration, fingerprint, key
from compiler_stablehlo_import_check import SERVING

COLLECTIVE_TYPE_ORDER = ("f16", "f32", "i32", "i8", "ui8")
COLLECTIVE_TRANSPORT_OPS = ("all_gather", "all_to_all")
COLLECTIVE_REDUCE_OPS = ("all_reduce", "reduce_scatter")
COLLECTIVE_COUNT_OPS = ("reduce_scatter", "all_gather", "all_to_all")


def collective_authority():
    """Independent native collective declaration union (excludes standalone serving wrapper limits)."""
    out = {}
    for op, algorithms in ALGORITHMS.items():
        reduce = op in COLLECTIVE_REDUCE_OPS
        transport = op in COLLECTIVE_TRANSPORT_OPS
        out[op] = dict(
            version=1,
            algorithms=list(algorithms),
            types=["f16", "f32", "i32", "i8", "ui8"] if transport else ["f16", "f32", "i32"],
            reductions=["add", "max"] if reduce else [],
            trees=["balanced", "linear"] if reduce else [],
            counts=op in COLLECTIVE_COUNT_OPS,
        )
    return out


def collective_signature_ledger(cases):
    """Per-operation exact coverage ledger preventing union masking of missing forms."""
    ledger = {}
    for meta, _src, _fields in cases:
        name, dtype, algo, op, tree, _ranks, counts = meta
        ent = ledger.setdefault(
            name,
            dict(
                version=1,
                types=[],
                algorithms=[],
                reductions=[],
                trees=[],
                explicit_counts_seen=False,
                omitted_counts_seen=False,
                total_fixtures=0,
            ),
        )
        ent["total_fixtures"] += 1
        if counts is None:
            ent["omitted_counts_seen"] = True
        else:
            ent["explicit_counts_seen"] = True
        for field_name, val in (
            ("types", dtype),
            ("algorithms", algo),
            ("reductions", None if op == "none" else op),
            ("trees", None if tree == "none" else tree),
        ):
            if val is not None and val not in ent[field_name]:
                ent[field_name].append(val)
    for name, ent in ledger.items():
        ent["types"] = [t for t in COLLECTIVE_TYPE_ORDER if t in ent["types"]] + sorted(
            t for t in ent["types"] if t not in COLLECTIVE_TYPE_ORDER
        )
        if name in ALGORITHMS:
            algos = [a for a in ALGORITHMS[name] if a in ent["algorithms"]]
            ent["algorithms"] = algos if len(algos) == len(ent["algorithms"]) else sorted(ent["algorithms"])
        ent["reductions"].sort()
        ent["trees"].sort()
    return ledger


def collective_generated_from(cases):
    """Convert a fixture list to the schema shape compared against collective_authority()."""
    ledger = collective_signature_ledger(cases)
    out = {}
    for name, ent in ledger.items():
        out[name] = dict(
            version=ent["version"],
            algorithms=list(ent["algorithms"]),
            types=list(ent["types"]),
            reductions=list(ent["reductions"]),
            trees=list(ent["trees"]),
            counts=bool(ent["explicit_counts_seen"]),
        )
    return out


def prior():
    raw = files("tspc").joinpath("docs/onnx-opset18.json").read_bytes()
    if sha256(raw).hexdigest() != "bdd80beec9cb5014de92514ce942471d74abc945df29259c09506284cd883e82":
        raise AssertionError("published baseline changed")
    docs = json.loads(raw)["operators"]
    if set(docs).union({"ArgMin", "Clip"}) != PROMISED or len(PROMISED) != 70:
        raise AssertionError("historical promise set changed")
    return docs


def external():
    from compiler_torch_schema_check import expected as dispatcher

    history = list(onnx.defs.get_all_schemas_with_history())
    primitives = {"_operator." + name: 2 for name in
                  "add sub mul truediv floordiv mod pow le lt ge gt eq ne and_ or_ getitem".split()}
    primitives.update({"_operator.neg": 1, "_operator.not_": 1,
                       "torch.ops.higher_order.cond": 4, "torch.ops.higher_order.while_loop": 4})
    collective = collective_authority()
    stable = sorted({v.OPERATION_NAME for v in vars(stablehlo).values()
                     if hasattr(v, "OPERATION_NAME") and v.OPERATION_NAME.startswith("stablehlo.")})
    return {"onnx": sorted(map(declaration, history), key=key),
            "stablehlo": dict(operations=stable, version=stablehlo.get_current_version(),
                              minimum=stablehlo.get_minimum_version(),
                              composites=[dict(name="opentsp." + k, version=1, arguments=v, results=1)
                                          for k, v in sorted(SERVING.items())]),
            "torch": dict(operators=dispatcher(), export=[8, 20], aten=10, torch="2.13.0"),
            "export_primitives": primitives, "collectives": collective,
            "extensions": {"opentsp.integer_sum.v1": ["tensor(bool)", "tensor(int8)",
                                                       "tensor(int32)", "tensor(int64)"]}}


def historical(docs, rows):
    ports, issues = [], []
    for name, doc in sorted(docs.items()):
        candidates = [r for r in rows if not r["domain"] and r["name"] == name and r["since"] <= 18]
        if not candidates:
            issues.append("missing " + name)
            continue
        actual = max(candidates, key=lambda r: r["since"])
        if actual["since"] != doc["since"] or not set(doc["attributes"]) <= actual["attributes"].keys():
            issues.append(name + " revision or attribute")
        for direction in ("inputs", "outputs"):
            got = [dict(name=p["name"], slot=p["slot"], presence=p["presence"], schema_type=p["variable"])
                   for p in actual[direction]]
            if got != doc[direction]:
                issues.append(name + " " + direction)
            ports.extend((name, direction, p["slot"]) for p in doc[direction])
        if any(i >= len(actual["inputs"]) or i < 0 for i in doc["fixed_inputs"]):
            issues.append(name + " fixed operand")
    return {"operators": len(docs), "positions": len(ports),
            **{k: sum(len(doc[k]) for doc in docs.values()) for k in ("attributes", "fixed_inputs", "data_examples")},
            "historical_sha256": fingerprint(docs), "issues": issues}


def compare(authority, generated, actual):
    # Each source has its own lookup. A common omission in both the selected
    # tests and the candidate registry must leave an explicit discrepancy.
    return sorted(k for k in set(authority) | set(generated) | set(actual)
                  if k not in authority or authority[k] != generated.get(k) or authority[k] != actual.get(k))


def generated_onnx(cases):
    """The declarations that the generated cases exercise in full. Nothing here comes from the compiler."""
    missing = formal_checks.gaps(cases)
    history = [s for s in onnx.defs.get_all_schemas_with_history()
               if (s.domain, s.name, s.since_version) not in missing]
    return sorted(map(declaration, history), key=key)


def generated_inventory(query):
    import torch
    import compiler_export_check as export_checks

    collective_gen = collective_generated_from(
        list(collective_checks.fixtures()) + list(collective_checks.extended_fixtures())
    )

    sum_types = []
    for cid, g in binding_checks.cases():
        if cid.startswith("extension/"):
            dt = T.DataType.Name(g.graph.input[0].type.tensor_type.elem_type).lower()
            tname = f"tensor({dt})"
            if tname not in sum_types:
                sum_types.append(tname)

    routes = query("--structured-inventory")
    primitives = {}
    for target in routes.get("export", {}):
        if target.startswith("_operator."):
            attr = target.split(".", 1)[1]
            fn = getattr(operator, attr)
            primitives[target] = len(inspect.signature(fn).parameters)
        elif target.startswith("torch.ops.higher_order."):
            op_name = target.split(".")[-1]
            if op_name == "cond":
                ep = torch.export.export(
                    export_checks.Conditional(),
                    (torch.tensor(True), torch.ones(2, 3), torch.zeros(2, 3)),
                    strict=False,
                )
            elif op_name == "while_loop":
                ep = torch.export.export(
                    export_checks.Loop(),
                    (torch.ones(2, 3), torch.tensor(4), torch.full((2, 3), 2.0)),
                    strict=False,
                )
            else:
                continue
            node = next(n for n in ep.graph.nodes if target.endswith(str(n.target).split(".")[-1]))
            primitives[target] = len(node.args) + len(node.kwargs)

    return {
        "onnx": generated_onnx(list(formal_checks.population())),
        "stablehlo": query("--stablehlo-schemas"),
        "torch": query("--torch-schemas"),
        "export_primitives": primitives,
        "collectives": collective_gen,
        "extensions": {"opentsp.integer_sum.v1": sum_types},
    }


def main(args):
    docs, authority = prior(), external()

    def query(flag):
        return json.loads(subprocess.check_output([args.driver, flag]))

    if args.historical:
        actual = dict(onnx=query("--onnx-schemas=history"), stablehlo=query("--stablehlo-schemas"),
                      torch=query("--torch-schemas"))
        generated_all = generated_inventory(query)
        generated = {k: generated_all[k] for k in actual}
    else:
        actual = query("--source-inventory")
        generated = generated_inventory(query)
    mismatches = compare(authority, generated, actual)
    registered = historical(docs, actual["onnx"])
    report = {"historical": registered, "discrepancies": mismatches,
              "families": {k: {"expected": fingerprint(v), "observed": fingerprint(actual.get(k))}
                           for k, v in authority.items()}}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if mismatches or registered["issues"]:
        raise AssertionError(f"unreconciled source families {mismatches} or signatures {registered['issues']}")
    for family, key_ in (("torch", "torch.ops.aten.add.Tensor"), ("collectives", "reduce_scatter"),
                         ("export_primitives", "torch.ops.higher_order.cond")):
        altered = deepcopy(actual)
        table = altered[family]["operators"] if family == "torch" else altered[family]
        del table[key_]
        if compare(authority, altered, altered) != [family]:
            raise AssertionError(f"shared omission of {key_} escaped reconciliation")
    # Also verify an omission in `generated` alone (while `actual` keeps it) is caught.
    if not args.historical:
        gen_only = deepcopy(generated)
        del gen_only["collectives"]["all_reduce"]
        if compare(authority, gen_only, actual) != ["collectives"]:
            raise AssertionError("generator-only omission escaped reconciliation")
        # One case for each declaration still names all 659 of them.
        cases = {tuple(row[0][:3]): row for row in formal_checks.population()}
        if len(cases) != 659 or compare(authority, dict(generated, onnx=generated_onnx(list(cases.values()))),
                                        actual) != ["onnx"]:
            raise AssertionError("shrunken formal population escaped reconciliation")
    edited = deepcopy(actual["onnx"])
    row = next(r for r in edited if r["name"] == "TopK" and r["since"] == 11)
    row["inputs"][1]["presence"] = "Optional"
    if not historical(docs, edited)["issues"] or compare(authority, dict(actual, onnx=edited),
                                                           dict(actual, onnx=edited)) != ["onnx"]:
        raise AssertionError("changed historical slot escaped reconciliation")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt")
    p.add_argument("--historical", action="store_true")
    p.add_argument("--report", type=Path, required=True)
    main(p.parse_args())
