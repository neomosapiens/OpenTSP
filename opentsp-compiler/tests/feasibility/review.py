"""Reconcile the bounded experiment receipts. Uses only the Python standard library."""

import json
import sys
from collections import Counter
from copy import deepcopy
from itertools import permutations, product
from pathlib import Path


def require(ok, name):
    if not ok:
        raise ValueError(name)


def validate(data):
    profiles = ("mini", "ref")
    compiler = data["compiler"]
    stats = compiler["planner"]
    require(
        stats["inventory"] == "8cad7e3e61ce0961b6ff6c93c3d8220ec8db2e06ca4c259012ef1c7f09795fac"
        and stats["feasible"] == 632
        and stats["infeasible_in_model"] == 984
        and stats["replay_required"] == 20,
        "planner",
    )
    require(
        set(compiler["sweep"]) == set(profiles)
        and all(r["matched"] == 632 and r["cycles"] > 0 for r in compiler["sweep"].values()),
        "witnesses",
    )
    require(
        Counter((r["profile"], r["case"], r["seed"]) for r in compiler["native"] if r["cycles"] > 0)
        == Counter(product(profiles, ("chain", "recompute", "stream", "both", "repeat"), (42, 99))),
        "templates",
    )
    for r in compiler["native"]:
        if r["case"] in ("recompute", "both"):
            ids = [v for op, v, s in r["steps"] if op == "emit"]
            require(len(ids) > len(set(ids)) and r["slots"] == 3, "replay")
    groups = data["distributed"]
    require(
        Counter((r["profile"], tuple(r["order"])) for r in groups)
        == Counter((p, o + o[:1]) for p in profiles for o in permutations(range(4))),
        "placement",
    )
    counts = Counter()
    for g in groups:
        a, b, c, d, _ = g["order"]
        sent = Counter((x, y) for op, x, y, port, t in g["events"] if op == "send")
        received = Counter((y, x) for op, x, y, port, t in g["events"] if op == "receive")
        require(
            sent == received
            and len(sent) == 5
            and set(sent.values()) == {4}
            and len(g["events"]) == 40,
            "transfers",
        )
        require(
            {(b, d), (c, d), (d, a)} <= set(sent)
            and (
                {(a, b), (a, c)} <= set(sent)
                or {(a, b), (b, c)} <= set(sent)
                or {(a, c), (c, b)} <= set(sent)
            ),
            "route",
        )
        require(
            g["rejections"]
            == {"spacing": 1, "overflow": 1, "early": 1, "peer": 40, "plane count": 40},
            "negative checks",
        )
        require(
            Counter(
                (r["seed"], r.get("link_latency"), r.get("link_jitter_seed")) for r in g["calls"]
            )
            == Counter(
                (s, latency, j)
                for s in (53, 97)
                for latency, j in ((209, None), (228, None), (None, 7))
            ),
            "clients",
        )
        require(len({r["cycles"] for r in g["calls"]}) == 1, "latency")
        for r in g["calls"]:
            require(
                len(r["per_chip"]) == 4
                and min(r["per_chip"]) > 0
                and r["cycles"] == max(r["per_chip"])
                and r["receives"] == 20
                and r["host_words"] == 20,
                "issue",
            )
            counts[r["cycles"]] += 1
    s = data["serving"]
    require(s["race"] == ["commit", "conflict", "conflict", "replay"], "race")
    require(
        s["delayed"]["before_drain"] == [7, 9, 0, 0]
        and s["delayed"]["after_drain"] == [7, 9, 6, 7],
        "drain",
    )
    cuts = {
        "grow": "moving revoked copy0 copy1 ready transaction published",
        "step": "before prepared input0 input1 partial written transaction committed delivered",
    }
    require(
        Counter((r["operation"], r["cut"]) for r in s["faults"])
        == Counter((op, c) for op in cuts for c in cuts[op].split()),
        "crash coverage",
    )
    for f in s["faults"]:
        d = f["recovered"]
        step = f["operation"] == "step"
        committed = step and f["cut"] in ("committed", "delivered")
        grown = step or f["cut"] == "published"
        state = [7, 9, 6, 7] if committed else [2, 3, 0, 0] if grown else [2, 3]
        failed = step and not committed and f["cut"] != "before"
        require(
            d["state"] == d["actual"] == state
            and d["ordinal"] == (2 if committed else 1)
            and d["phase"] == ("failed" if failed else "idle")
            and d["issued"] == 0,
            "recovery",
        )
    semantic = data["semantic"]
    require(
        semantic["ranking"]["checked"] == 40
        and semantic["ranking"]["largest_record"] < 256
        and semantic["payload"]["unique_bytes_read_per_hash"] == 2**31 + 4,
        "semantics",
    )
    rows = data["probe"]
    require(
        Counter(
            (r["form"], r["join"], r["profile"], r["mode"])
            for r in rows
            if r["test"] == "routing"
            and r["outcome"] == "matched"
            and r["results"] == r["expected"]
            and len(r["cycles"]) == 2
            and min(r["cycles"]) > 0
        )
        == Counter(
            product(
                ("join-first", "cast-first", "gather-first"),
                ("Concat", "Where"),
                profiles,
                ("auto", "functional"),
            )
        ),
        "routing",
    )
    same = [r for r in rows if r["test"] == "symbol" and r["symbols"] == ["N", "N"]]
    require(
        len(same) == 3 and same[1]["outcome"] == "refused" and same[2]["inputs"]["y"] == [3, 2],
        "symbols",
    )
    corpus = data["corpus"]
    inventory = {
        f"{dtype}/{shape}/seed-{seed}/{profile}"
        for dtype, shape, seed, profile in product(
            ("float16", "float32", "int32"), ("1x1", "2x33", "3x321"), (193, 947), profiles
        )
    } | {f"preserved-float16-3x321-seed-947/{profile}" for profile in profiles}
    require(
        corpus["complete"] is True
        and corpus["compiler"] == rows[0]["compiler"]
        and Counter(corpus["expected"]) == Counter(inventory)
        and Counter(
            r["id"]
            for r in corpus["cases"]
            if r["cycles"] > 0
            and r["chip_count"] > 0
            and r["route"] in ("tensor", "tensor_graph")
            and r["outputs"]
        )
        == Counter(inventory),
        "corpus",
    )
    digests = {r["id"]: r["source"] for r in corpus["cases"]}
    require(
        all(digests[k] == digests[k[:-4] + "ref"] for k in inventory if k.endswith("mini")),
        "cross-profile identity",
    )
    return counts


def main(root):
    data = {
        name: json.loads((root / (name + ".json")).read_text())
        for name in ("compiler", "distributed", "serving", "semantic", "corpus")
    }
    data["probe"] = [json.loads(line) for line in (root / "probe.jsonl").read_text().splitlines()]
    counts = validate(data)
    for path, reason in [
        (("compiler", "sweep", "ref", "matched"), "witnesses"),
        (("distributed", 0), "placement"),
        (("distributed", 1, "events", 0), "transfers"),
        (("distributed", 2, "calls", 1), "clients"),
        (("serving", "faults", 0), "crash coverage"),
        (("probe", 7), "routing"),
        (("corpus", "cases", 2), "corpus"),
    ]:
        other = deepcopy(data)
        cur = other
        for k in path[:-1]:
            cur = cur[k]
        if isinstance(cur, list):
            cur.pop(path[-1])
        else:
            cur[path[-1]] = 0
        try:
            validate(other)
        except ValueError as error:
            require(str(error) == reason, "incorrect rejection")
        else:
            raise ValueError("missing evidence accepted")
    print(
        "Verified feasibility receipts and seven omission controls. ISS cycle counts", dict(counts)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
