"""Check the remaining upstream ONNX records and registered-domain graphs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import compiler_upstream_execution as direct
import compiler_expanded_execution as expanded


def check(item):
    node = item[2].graph.node[0]
    if node.op_type == "FlexAttention":
        return expanded.check(item)
    return direct.check(item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + k, required=True)
    opts = parser.parse_args()
    direct.args = expanded.args = opts
    frozen = direct.inventory()
    assert len(frozen) == 4816 and direct.fingerprint(frozen) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    cases = [c for c in frozen if c[1] in {"string", "registered-domain", "training"}]
    assert len(cases) == len({c[0] for c in cases}) == 98
    assert Counter(c[2].graph.node[0].op_type for c in cases) == dict(
        FlexAttention=33, StringNormalizer=18, StringSplit=12, StringConcat=10, RegexFullMatch=6,
        Equal=4, LabelEncoder=4, Momentum=3, Adagrad=2, Adam=2, TreeEnsemble=2, ArrayFeatureExtractor=1,
        Binarizer=1)
    assert all(len(c[2].graph.node) == 1 for c in cases)
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(check, cases))
    Path(opts.report).write_text(json.dumps(rows) + "\n")
    assert [r["id"] for r in rows] == [c[0] for c in cases]
    failed = [r["id"] for r in rows if not r["matched"]]
    assert not failed, f"{len(failed)}/98 incorrect text, estimator, training or flex executions including {failed[:6]}"
