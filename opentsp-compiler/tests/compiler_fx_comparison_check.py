"""Distinguish legal upstream rounding from corrupt FX moves and decisions."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

import compiler_fx_execution as fx


class Branch(torch.nn.Module):
    def forward(self, x, limit):
        first = torch.exp(x)
        moved = first.transpose(0, 1)
        return moved > limit, moved, first, moved


def cases():
    x = torch.tensor([[1., 3.]])
    v = x.exp()
    delta = torch.nextafter(v, torch.full_like(v, torch.inf))
    assert torch.all(delta > v)
    safe, crossing = torch.zeros_like(v.T), v.T.clone()
    graph = torch.export.export(Branch(), (x, safe), strict=False)
    for limit in (safe, crossing):
        args = (x, limit)
        history = fx.History(graph)
        expected = fx.encode(history.run(*args))
        trace = history.rows
        assert len(trace) == 3 and expected[1] == expected[3] == trace[1]["results"][0]
        rounded = deepcopy(trace)
        rounded[0]["results"] = fx.encode(delta)
        rounded[1]["results"] = fx.encode(delta.T)
        returns = fx.encode((delta.T > limit, delta.T, delta, delta.T))
        if limit is crossing:
            yield "locally-false", graph, args, rounded, returns, False
            rounded[2]["results"] = fx.encode(delta.T > limit)
            yield "globally-wrong", graph, args, rounded, returns, False
            continue
        yield "baseline", graph, args, trace, expected, True
        yield "rounded-exact-copy", graph, args, rounded, returns, True
        restored = deepcopy(rounded)
        restored[1]["results"] = trace[1]["results"]
        yield "copy-restores-reference", graph, args, restored, expected, False
        yield "incorrect-return-bypass", graph, args, trace, returns, False
        yield "lost-occurrence", graph, args, trace[1:], expected, False
        yield "extra-occurrence", graph, args, trace + trace[:1], expected, False
        damaged = deepcopy(trace)
        damaged[0]["results"] = fx.encode(v + 1)
        yield "wrong-arithmetic", graph, args, damaged, expected, False
        damaged = deepcopy(trace)
        damaged[2]["op"] = "torch.ops.aten.ge.Tensor"
        yield "substituted-predicate", graph, args, damaged, expected, False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("driver", "opt", "report"):
        p.add_argument("--" + k, required=True)
    args = p.parse_args()
    rows = []
    for name, graph, feeds, trace, outputs, want in cases():
        history = fx.History(graph)
        expected = fx.encode(history.run(*feeds))
        if hasattr(fx, "verify_history"):
            errors = fx.verify_history(graph, feeds, history.rows, expected, trace, outputs)
        else:
            errors = fx.matches(history.rows, trace)
            if not fx.equal(expected, outputs, False):
                errors.append("outputs")
        rows.append(dict(id=name, expected=want, errors=errors, matched=(not errors) == want))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert not failed and len(rows) == 10, f"incorrect FX comparison verdicts {failed}"
