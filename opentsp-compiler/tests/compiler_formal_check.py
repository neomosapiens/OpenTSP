"""Differential logical type and slot binding, independent of shape legality.

Use the entire pinned registry. Every type of every formal is bound at
least once. Include empty optional positions, variadic tails and illegal
cross-slot substitutions. This tests the binder, not whole-model validity.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import subprocess

import onnx
from onnx import defs


def population():
    history = sorted(defs.get_all_schemas_with_history(), key=lambda s: (s.domain, s.name, s.since_version))
    if onnx.__version__ != "1.23.2" or len(history) != 659:
        raise ValueError("unexpected schema history")
    for s in history:
        formals = {"inputs": s.inputs, "outputs": s.outputs}
        base = {d: [min(p.types) for p in ps] for d, ps in formals.items()}
        for direction, ps in formals.items():
            for position, p in enumerate(ps):
                def make(label, values, legal):
                    case = [s.domain, s.name, s.since_version, direction, position, label]
                    args = dict(domain=s.domain, op=s.name, version=s.since_version, **values)
                    if not legal:
                        return case, args, None
                    result = {"since": s.since_version}
                    for d, types in values.items():
                        result[d] = []
                        for j, t in enumerate(types):
                            slot = min(j, len(formals[d]) - 1)
                            result[d].append([j, slot, formals[d][slot].type_str, t])
                    return case, args, result

                for ty in sorted(p.types):
                    values = {}
                    for d, params in formals.items():
                        values[d] = [ty if ((d, j) == (direction, position) or
                                           (p.is_homogeneous and q.is_homogeneous and q.type_str == p.type_str))
                                     else base[d][j] for j, q in enumerate(params)]
                    yield make("type/" + ty, values, True)
                changed = {d: list(v) for d, v in base.items()}
                changed[direction][position] = ""
                yield make("hole", changed, p.option.name != "Single")
                if p.option.name == "Variadic":
                    values = {d: list(v) for d, v in base.items()}
                    values[direction] += [min(p.types)] * 3
                    yield make("tail", values, True)
                    if len(p.types) > 1:
                        mixed = {d: list(v) for d, v in values.items()}
                        mixed[direction][-1] = max(p.types)
                        yield make("heterogeneous", mixed, not p.is_homogeneous)
                if p.is_homogeneous and len(p.types) > 1 and any(
                    q.is_homogeneous and q.type_str == p.type_str and (direction, position) != (d, j)
                    for d, params in formals.items() for j, q in enumerate(params)
                ):
                    changed = {d: list(v) for d, v in base.items()}
                    changed[direction][position] = max(p.types)
                    yield make("split variable", changed, False)
        if not s.domain and s.since_version <= 18 and s.since_version == defs.get_schema(s.name, 18).since_version:
            groups = []
            group_index = {}
            for i, p in enumerate(s.inputs):
                key = ("H", p.type_str) if p.is_homogeneous else ("NH", i)
                if key not in group_index:
                    group_index[key] = len(groups)
                    groups.append((key, sorted(p.types)))
            if len(groups) >= 2:
                total = math.prod(len(ts) for _, ts in groups)
                if total <= 256:
                    combos = list(product(*(ts for _, ts in groups)))
                else:
                    combos_set = []
                    seen_combos = set()
                    defaults = [ts[0] for _, ts in groups]
                    for a in range(len(groups)):
                        for b in range(a + 1, len(groups)):
                            for ta, tb in product(groups[a][1], groups[b][1]):
                                cand = list(defaults)
                                cand[a] = ta
                                cand[b] = tb
                                tup = tuple(cand)
                                if tup not in seen_combos:
                                    seen_combos.add(tup)
                                    combos_set.append(tup)
                    combos = combos_set
                for tup in combos:
                    hom_values = {
                        key[1]: val for (key, _), val in zip(groups, tup) if key[0] == "H"
                    }
                    values = {
                        "inputs": [
                            tup[group_index[("H", p.type_str) if p.is_homogeneous else ("NH", i)]]
                            for i, p in enumerate(s.inputs)
                        ],
                        "outputs": [
                            hom_values.get(q.type_str, base["outputs"][j])
                            if q.is_homogeneous
                            else base["outputs"][j]
                            for j, q in enumerate(s.outputs)
                        ],
                    }
                    case = [s.domain, s.name, s.since_version, "inputs", 0, "pair/" + "+".join(tup)]
                    args = dict(domain=s.domain, op=s.name, version=s.since_version, **values)
                    result = {"since": s.since_version}
                    for d, types in values.items():
                        result[d] = []
                        for j, t in enumerate(types):
                            slot = min(j, len(formals[d]) - 1)
                            result[d].append([j, slot, formals[d][slot].type_str, t])
                    yield case, args, result


def gaps(cases):
    """Declarations whose obligations the cases leave open.

    The obligations come from the external schema and are matched against what each case binds, not its label.
    Every formal needs each of its types, an empty slot and, if shared or variadic, a conflicting binding. Every
    current default-domain operator needs each pair of types that two of its input variables allow.
    """
    legal, illegal = {}, {}
    for key, args, result in cases:
        bound = args["inputs"], args["outputs"]
        (illegal if result is None else legal).setdefault(tuple(key[:3]), []).append(bound)
    open_ = set()
    for s in defs.get_all_schemas_with_history():
        key = s.domain, s.name, s.since_version
        good, bad = legal.get(key, []), illegal.get(key, [])
        need = not good
        ports = s.inputs, s.outputs
        for d, formals in enumerate(ports):
            for j, p in enumerate(formals):
                seen = {case[d][j] for case in good if j < len(case[d])}
                need |= not p.types <= seen
                need |= not any(case[d][j] == "" for case in (bad if p.option.name == "Single" else good))
                many = p.is_homogeneous and len(p.types) > 1
                if p.option.name == "Variadic":
                    need |= not any(len(case[d]) > len(formals) for case in good)
                    if len(p.types) > 1:
                        need |= not any(len(set(case[d][j:])) > 1 for case in (bad if many else good))
                peers = [(e, k) for e, group in enumerate(ports) for k, q in enumerate(group)
                         if q.is_homogeneous and q.type_str == p.type_str and (e, k) != (d, j)]
                if many and peers:
                    need |= not any(case[d][j] and any(case[e][k] != case[d][j] for e, k in peers) for case in bad)
        if not s.domain and s.since_version <= 18 and s.since_version == defs.get_schema(s.name, 18).since_version:
            for i, p in enumerate(s.inputs):
                for j, q in enumerate(s.inputs):
                    if i < j and not (p.is_homogeneous and q.is_homogeneous and p.type_str == q.type_str):
                        need |= not set(product(p.types, q.types)) <= {(c[0][i], c[0][j]) for c in good}
        if need:
            open_.add(key)
    return open_


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main(args):
    cases = list(population())
    names = {tuple(row[0]) for row in cases}
    if gaps(cases):
        raise AssertionError(f"formals without their types, holes or pairs: {sorted(gaps(cases))[:3]}")
    first = {tuple(row[0][:3]): row for row in reversed(cases)}
    if len(cases) != 21583 or len(first) != 659 or len(gaps(first.values())) != 659:
        raise AssertionError("a population of one case per declaration passes as complete")
    if len(names) != len(cases) or sum(k[-1].startswith("type/") for k in names) != 15798:
        raise AssertionError("missing or duplicated formal type")
    pow_pairs = sum(1 for k in names if k[:3] == ("", "Pow", 15) and k[-1].startswith("pair/"))
    gather_pairs = sum(1 for k in names if k[:3] == ("", "Gather", 13) and k[-1].startswith("pair/"))
    castlike_pairs = sum(1 for k in names if k[:3] == ("", "CastLike", 15) and k[-1].startswith("pair/"))
    if pow_pairs != 72 or gather_pairs != 32 or castlike_pairs != 196 or (
            "", "Pow", 15, "inputs", 0, "pair/tensor(double)+tensor(uint16)") not in names:
        raise AssertionError(f"incomplete cross-type tuple coverage: Pow={pow_pairs}, Gather={gather_pairs}, CastLike={castlike_pairs}")
    proc = subprocess.run([args.binder], input=json.dumps([c[1] for c in cases]).encode(),
                          capture_output=True, check=True)
    seen = json.loads(proc.stdout)
    errors = []
    counts = Counter()
    for (key, inputs, expected), actual in zip(cases, seen, strict=True):
        counts[key[-1].split("/")[0]] += 1
        if actual != expected:
            errors.append({"key": key, "expected": expected, "actual": actual, "probe": inputs})
    report = {"onnx": onnx.__version__, "cases": len(cases), "by_kind": counts, "population": digest(cases),
              "expected": digest([c[2] for c in cases]), "actual": digest(seen), "errors": errors}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        counts = Counter(r["key"][-1].split("/")[0] for r in errors)
        raise AssertionError(f"{len(errors)} mismatched bindings {dict(counts)}, first {errors[0]['key']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binder", required=True)
    parser.add_argument("--report", required=True, type=Path)
    main(parser.parse_args())
