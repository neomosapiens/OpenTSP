"""Native import of the public rank-ordered collective library."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tspc import collectives


ALGORITHMS = {"all_reduce": ("auto", "one_shot", "two_phase", "tree"),
              "reduce_scatter": ("auto", "direct", "tree"),
              "all_gather": ("auto", "direct", "tree"),
              "all_to_all": ("auto", "direct")}


def array(values):
    return "array<i64: " + ", ".join(map(str, values)) + ">"


def fixtures():
    if set(collectives.__all__) != set(ALGORITHMS):
        raise AssertionError("unclassified static collective")
    for name, algos in ALGORITHMS.items():
        reduce = name in ("all_reduce", "reduce_scatter")
        policies = list(product(("add", "max"), ("balanced", "linear"))) if reduce else [("none", "none")]
        segments = name in ("reduce_scatter", "all_gather")
        for dtype, algo, (op, tree), ranks in product(("f16", "f32"), algos, policies, ((9,), (2, 0, 1))):
            for counts in ((None, (2, 0, 3)) if segments and len(ranks) == 3 else (None,)):
                options = dict(lanes=16, dtype=dtype, algorithm=algo)
                if reduce:
                    options.update(kind=op, tree=tree)
                if counts:
                    options["counts"] = counts
                src = getattr(collectives, name)(ranks, 5, **options)
                width = len(ranks)
                groups = [i for i in range(width) for _ in range(5 * (width if name == "all_to_all" else 1))]
                parts = counts or tuple(5 // width + (rank < 5 % width) for rank in range(width))
                owned = [i for i, count in enumerate(parts) for _ in range(count)]
                fields = dict(name=f'"{name}"', ranks=array(ranks), version="1 : i64",
                              communicator="0 : i64", sequence="0 : i64", epoch='"invocation"',
                              vectors="5 : i64", algorithm=f'"{algo}"', reduction=f'"{op}"', tree=f'"{tree}"',
                              counts=array(parts if segments else [5] * width),
                              input_ranks=array(owned if name == "all_gather" else groups),
                              output_ranks=array(owned if name == "reduce_scatter" else groups))
                yield [name, dtype, algo, op, tree, list(ranks), counts], src, fields


def invoke(driver, src):
    return subprocess.run([driver, "--format=stablehlo"], input=src.encode(), capture_output=True)


def inspect(driver, case):
    key, text, expected = case
    p = invoke(driver, text)
    lines = [s for s in p.stdout.decode().splitlines() if '"tsp_source.collective"(' in s]
    missing = [k for k, v in expected.items() if len(lines) != 1 or f"{k} = {v}" not in lines[0]]
    return dict(case=key, sha256=sha256(text.encode()).hexdigest(), expected=expected,
                code=p.returncode, missing=missing, diagnostic=p.stderr.decode(errors="replace")[:200])


def _part_module(op, ranks, vectors, lanes, dtype, algo, *, kind=None, tree=None, counts=None):
    width = len(ranks)
    if op == "all_to_all" and counts is not None:
        total = sum(counts)
        in_n, out_n = total, total
        proto_vectors = total
        proto_counts = list(counts)
        in_ranks = [s for s in range(width) for d in range(width) for _ in range(counts[s * width + d])]
        out_ranks = [d for d in range(width) for s in range(width) for _ in range(counts[s * width + d])]
    else:
        proto_vectors = vectors
        parts = tuple(counts) if counts is not None else tuple(vectors // width + (r < vectors % width) for r in range(width))
        proto_counts = list(parts if op in ("reduce_scatter", "all_gather") else [vectors] * width)
        owned = [i for i, c in enumerate(parts) for _ in range(c)]
        groups = [i for i in range(width) for _ in range(vectors * (width if op == "all_to_all" else 1))]
        in_ranks = owned if op == "all_gather" else groups
        out_ranks = owned if op == "reduce_scatter" else groups
        in_n, out_n = len(in_ranks), len(out_ranks)
    vec = f"vector<{lanes}x{dtype}>"
    params = ", ".join(f"%a{i}: {vec}" for i in range(in_n))
    args_str = ", ".join(f"%a{i}" for i in range(in_n))
    rets = ", ".join(f"%r#{i}" for i in range(out_n)) if out_n > 1 else "%r"
    in_tys = ", ".join([vec] * in_n)
    out_tys = ", ".join([vec] * out_n)
    attrs = f"chips [{', '.join(map(str, ranks))}]"
    if op in ("all_reduce", "reduce_scatter"):
        attrs += f' kind "{kind}" tree "{tree}"'
    if counts is not None:
        attrs += f" counts [{', '.join(map(str, counts))}]"
    attrs += f' algo "{algo}"'
    src = (
        "module {\n"
        f"  func.func @tile({params}) -> ({out_tys}) {{\n"
        f"    %r{(':' + str(out_n)) if out_n > 1 else ''} = tsp_part.{op} {args_str} {attrs} : ({in_tys}) -> ({out_tys})\n"
        f"    return {rets} : {out_tys}\n"
        "  }\n"
        "}\n"
    )
    red_val = kind if op in ("all_reduce", "reduce_scatter") else "none"
    tree_val = tree if op in ("all_reduce", "reduce_scatter") else "none"
    fields = dict(
        name=f'"{op}"', ranks=array(ranks), version="1 : i64",
        communicator="0 : i64", sequence="0 : i64", epoch='"invocation"',
        vectors=f"{proto_vectors} : i64", algorithm=f'"{algo}"',
        reduction=f'"{red_val}"', tree=f'"{tree_val}"',
        counts=array(proto_counts), input_ranks=array(in_ranks), output_ranks=array(out_ranks),
    )
    return src, fields


def extended_fixtures():
    """Standalone extended fixtures (33 rows) covering i32 on all 4 ops, distinct signed i8 &
    unsigned ui8 on both transports, and explicit GxG all_to_all counts incl. zeros & [1,1,1,1].

    Preserves all 162 legacy fixtures() untouched.
    """
    specs = [
        # all_reduce i32 (8): all 4 algos, both reductions, both trees
        ("all_reduce", "i32", "auto", "add", "balanced", (0, 1), 1, None),
        ("all_reduce", "i32", "one_shot", "add", "linear", (0, 1), 1, None),
        ("all_reduce", "i32", "two_phase", "max", "balanced", (0, 1), 1, None),
        ("all_reduce", "i32", "tree", "max", "linear", (0, 1), 1, None),
        ("all_reduce", "i32", "auto", "max", "balanced", (0, 1), 1, None),
        ("all_reduce", "i32", "one_shot", "max", "linear", (0, 1), 1, None),
        ("all_reduce", "i32", "two_phase", "add", "balanced", (0, 1), 1, None),
        ("all_reduce", "i32", "tree", "add", "linear", (0, 1), 1, None),
        # reduce_scatter i32 (6): all 3 algos, both reductions, both trees, omitted & explicit counts
        ("reduce_scatter", "i32", "auto", "add", "balanced", (0, 1), 1, None),
        ("reduce_scatter", "i32", "direct", "add", "balanced", (0, 1), 1, (1, 0)),
        ("reduce_scatter", "i32", "direct", "max", "linear", (2, 0), 1, (0, 1)),
        ("reduce_scatter", "i32", "tree", "max", "balanced", (0, 1), 1, None),
        ("reduce_scatter", "i32", "tree", "add", "linear", (2, 0), 1, (1, 0)),
        ("reduce_scatter", "i32", "auto", "max", "linear", (0, 1), 1, (0, 1)),
        # all_gather i32 / i8 / ui8 (9): distinct signed i8 and unsigned ui8, all 3 algos, omitted & explicit
        ("all_gather", "i32", "auto", "none", "none", (0, 1), 2, None),
        ("all_gather", "i32", "direct", "none", "none", (0, 1), 2, (1, 1)),
        ("all_gather", "i32", "tree", "none", "none", (1, 0), 2, (2, 0)),
        ("all_gather", "i8", "auto", "none", "none", (0, 1), 2, None),
        ("all_gather", "i8", "direct", "none", "none", (0, 1), 2, (1, 1)),
        ("all_gather", "i8", "tree", "none", "none", (1, 0), 2, (2, 0)),
        ("all_gather", "ui8", "auto", "none", "none", (0, 1), 2, None),
        ("all_gather", "ui8", "direct", "none", "none", (0, 1), 2, (1, 1)),
        ("all_gather", "ui8", "tree", "none", "none", (1, 0), 2, (2, 0)),
        # all_to_all uniform i32 / i8 / ui8 (3)
        ("all_to_all", "i32", "auto", "none", "none", (0, 1), 1, None),
        ("all_to_all", "i8", "direct", "none", "none", (0, 1), 1, None),
        ("all_to_all", "ui8", "direct", "none", "none", (0, 1), 1, None),
        # all_to_all explicit GxG matrices incl. zeros, 3-rank perm, asymmetric, [1,1,1,1] (7)
        ("all_to_all", "i32", "direct", "none", "none", (0, 1), 2, (0, 1, 1, 0)),
        ("all_to_all", "i8", "direct", "none", "none", (0, 1), 2, (0, 1, 1, 0)),
        ("all_to_all", "ui8", "direct", "none", "none", (0, 1), 2, (0, 1, 1, 0)),
        ("all_to_all", "f32", "auto", "none", "none", (0, 1), 4, (0, 2, 2, 0)),
        ("all_to_all", "f32", "direct", "none", "none", (2, 0, 1), 4, (0, 1, 0, 0, 0, 2, 1, 0, 0)),
        ("all_to_all", "f32", "direct", "none", "none", (0, 1), 3, (0, 2, 1, 0)),
        ("all_to_all", "f16", "auto", "none", "none", (0, 1), 4, (1, 1, 1, 1)),
    ]
    for op, dt, algo, kind, tree, ranks, vectors, counts in specs:
        src, fields = _part_module(
            op, ranks, vectors, 16, dt, algo,
            kind=None if kind == "none" else kind,
            tree=None if tree == "none" else tree,
            counts=counts,
        )
        yield [op, dt, algo, kind, tree, list(ranks), counts], src, fields


def embedded():
    return """module {
      func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> (vector<16xf32>, vector<16xf32>) {
        %r:2 = tsp_part.all_reduce %a, %b chips [4, 2] kind "max" tree "linear" : (vector<16xf32>, vector<16xf32>) -> (vector<16xf32>, vector<16xf32>)
        %s = tsp_part.reduce_scatter %r#1, %r#0 chips [2, 4] kind "add" tree "balanced" counts [0, 1] : (vector<16xf32>, vector<16xf32>) -> vector<16xf32>
        %g:2 = tsp_part.all_gather %s chips [2, 4] counts [0, 1] : (vector<16xf32>) -> (vector<16xf32>, vector<16xf32>)
        %d = arith.addf %g#0, %r#0 : vector<16xf32>
        return %d, %g#1 : vector<16xf32>, vector<16xf32>
      }
    }"""


def controls(args):
    p = invoke(args.driver, embedded())
    if p.returncode:
        raise AssertionError(p.stderr.decode()[:180])
    code = subprocess.check_output([args.opt, "--emit-bytecode"], input=p.stdout)
    text = subprocess.check_output([args.opt], input=code).decode()
    lines = [s for s in text.splitlines() if '"tsp_source.collective"(' in s]
    for line, comm, seq in zip(lines, (0, 1, 1), (0, 0, 1), strict=True):
        if f"communicator = {comm} :" not in line or f"sequence = {seq} :" not in line:
            raise AssertionError(line)
    if "uses = [array<i64: 0, 1>, array<i64: 3, 2>, array<i64: 4>, array<i64: 5, 2>, array<i64: 7, 6>]" not in text:
        raise AssertionError("lost embedded dependency")
    for before, after in [
        ("sequence = 1 :", "sequence = 2 :"),
        ("communicator = 1 :", "communicator = 0 :"),
        ("output_ranks = array<i64: 1>", "output_ranks = array<i64: 0>"),
        ("counts = array<i64: 0, 1>", "counts = array<i64: 1, 0>"),
        ('tree = "linear"', 'tree = "balanced"'),
        ('epoch = "invocation"', 'epoch = "once"'),
    ]:
        altered = text.replace(before, after, 1)
        if altered == text:
            raise AssertionError(before)
        p = subprocess.run([args.opt], input=altered.encode(), capture_output=True)
        if p.returncode != 1 or b"collective" not in p.stderr:
            raise AssertionError("undetected or unrelated rejection " + before)


def legacy_controls(args):
    module = collectives.all_gather([2, 0, 1], 5, lanes=16, counts=[2, 0, 3])
    for wrong, error in [(module.replace("[2, 0, 1]", "[2, 0, 2]"), b"duplicate"),
                         (module.replace("[2, 0, 3]", "[9223372036854775807, 9223372036854775807, 7]"), b"counts")]:
        p = subprocess.run([args.opt], input=wrong.encode(), capture_output=True)
        if p.returncode != 1 or error not in p.stderr:
            raise AssertionError("legacy verifier accepted invalid " + error.decode())


def main(args):
    legacy = list(fixtures())
    ext = list(extended_fixtures())
    assert len(legacy) == 162, len(legacy)
    assert len(ext) == 33, len(ext)
    cases = legacy + ext
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda case: inspect(args.driver, case), cases))
    failed = [r for r in rows if r["code"] or r["missing"]]
    args.report.write_text(json.dumps({"rows": rows, "failed": len(failed), "legacy": 162, "extended": 33}) + "\n")
    errors = []
    if failed:
        errors.append(f"{len(failed)} unavailable of {len(cases)}, first {failed[0]['diagnostic']}")
    for check in (controls, legacy_controls):
        try:
            check(args)
        except AssertionError as e:
            errors.append(str(e))
    if errors:
        raise AssertionError(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    main(p.parse_args())
