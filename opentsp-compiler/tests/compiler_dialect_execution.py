"""Cross-check native control in the two other public frameworks."""
import argparse
import json
from pathlib import Path
import re

from mlir import ir
from mlir.dialects import stablehlo
import numpy as np
import torch

from compiler_export_check import Conditional, Loop, archive
from compiler_ir_evaluation import binary, digest, evidence, invoke, tensor

source = """module {
  func.func @main(%x: tensor<3xf32>, %y: tensor<3xf32>, %n: tensor<i64>) -> (tensor<3xf32>, tensor<i64>) {
    %zero = stablehlo.constant dense<0> : tensor<i64>
    %one = stablehlo.constant dense<1> : tensor<i64>
    %flag = stablehlo.compare LT, %n, %zero, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
    %v = "stablehlo.if"(%flag) ({
      %a = stablehlo.subtract %x, %y : tensor<3xf32>
      stablehlo.return %a : tensor<3xf32>
    }, {
      %b = stablehlo.add %x, %y : tensor<3xf32>
      stablehlo.return %b : tensor<3xf32>
    }) : (tensor<i1>) -> tensor<3xf32>
    %r:2 = stablehlo.while(%i = %zero, %acc = %v) : tensor<i64>, tensor<3xf32>
    cond {
      %keep = stablehlo.compare LT, %i, %n, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
    } do {
      %j = stablehlo.add %i, %one : tensor<i64>
      %c = stablehlo.multiply %acc, %y : tensor<3xf32>
      stablehlo.return %j, %c : tensor<i64>, tensor<3xf32>
    }
    return %r#1, %r#0 : tensor<3xf32>, tensor<i64>
  }
}"""


def run(name, artifact, feeds, expected, trace, rules, sensitive):
    text, code = artifact
    result = invoke(args, code, feeds)
    marked = set(map(int, re.findall(r'sensitive = true, value = (\d+) : i64', text)))
    controls = [rule for rule in rules if text.count('rule = "' + rule + '"') != 1]
    reference = dict(outputs=[tensor(v) for v in expected],
                     trace=[[tensor(x) for x in values] for values in trace])
    actual = {}
    if result.returncode == 0:
        obs = json.loads(result.stdout)
        actual = dict(outputs=obs["outputs"], trace=[r["results"] for r in obs["trace"]])
    rows.append(dict(id=name, **evidence(result, code, feeds), expected=digest(reference), actual=digest(actual),
                     error=result.stderr.decode()[:210], guards=controls, missing=sorted(sensitive - marked),
                     matched=reference == actual and not controls and sensitive <= marked))


def hlo():
    artifact = binary(args, source.encode(), "stablehlo")
    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        module = ir.Module.parse(source)
        for count in (-4, 0, 1, 5):
            x, y = np.array([1, 2, -3], np.float32), np.array([4, -2, 0.5], np.float32)
            feeds = [x, y, np.array(count, np.int64)]
            expected = [np.array(a) for a in stablehlo.eval_module(module, [ir.DenseElementsAttr.get(a) for a in feeds])]
            selected = x-y if count < 0 else x+y
            trace = [[np.int64(0)], [np.int64(1)], [count < 0], [selected], [selected]]
            i = 0
            while i < count:
                i += 1
                selected = selected * y
                trace.extend([[True], [np.int64(i)], [selected]])
            trace.extend([[False], [np.int64(i), selected]])
            assert np.array_equal(expected[0], selected) and expected[1] == i
            run("hlo-" + str(count), artifact, feeds, expected, trace,
                ["select-branch", "loop-carry"], {2, 5})


def exported():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    y = torch.tensor([[2., -3., .25], [1., 0., 2.]])
    for module, example in ((Conditional(), (torch.tensor(True), x, y)), (Loop(), (x, torch.tensor(2), y))):
        ep = torch.export.export(module, example)
        artifact = binary(args, archive(ep), "export")
        oracle = ep.module()
        if isinstance(module, Conditional):
            for flag in (False, True):
                inputs = (torch.tensor(flag), x, y)
                result = oracle(*inputs)
                v = (x-y if flag else x+y).numpy()
                assert np.array_equal(result.numpy(), v)
                run(f"cond-{flag}", artifact, [a.numpy() for a in inputs], [result.numpy()],
                    [[v], [v]], ["select-branch"], {0})
        else:
            for n in (-2, 0, 1, 2, 7):
                inputs = (x, torch.tensor(n), y)
                result = [v.numpy() for v in oracle(*inputs)]
                trace = [[np.int64(0)]]
                a, i = x.numpy(), 0
                while i < n:
                    i += 1
                    product = a * y.numpy()
                    a = product + 1
                    trace.extend([[True], [np.int64(i)], [product], [a]])
                trace.extend([[False], [np.int64(i), a]])
                assert np.array_equal(result[1], a) and result[0] == i
                run(f"while-{n}", artifact, [v.numpy() for v in inputs], result, trace, ["loop-carry"], {1, 3})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = []
    hlo()
    exported()
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 11:
        raise AssertionError(f"{len(bad)} failed control observations: {bad}")
