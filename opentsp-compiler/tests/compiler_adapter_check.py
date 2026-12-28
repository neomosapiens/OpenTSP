"""Exercise syntax capture through the public adapter and native source boundary."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from onnx import TensorProto, helper
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Capture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(4, 8)

    def forward(self, x, y):
        h = torch.cat([self.projection(x), y], dim=1)
        return h, h.reshape(-1), x.shape[0] * 2 + 1, h


def digest(data):
    return sha256(data).hexdigest()


class Adapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_fx(self):
        torch.manual_seed(42)
        gm = torch.fx.symbolic_trace(Capture())
        batch = torch.export.Dim("batch", min=2, max=9)
        values = (torch.ones(3, 4), torch.full((3, 2), 5.0))
        if args.historical:
            from tspc import fx
            try:
                text = fx.module(gm, [("x", [3, 4], "f32", "runtime"), ("y", [3, 2], "f32", "runtime")], values)
            except Exception as exc:
                self.fail("FX adapter cannot retain the original capture: " + str(exc)[:200])
        else:
            from tspc import source
            with patch("torch.export.ExportedProgram.run_decompositions", side_effect=AssertionError("decomposed")):
                text = source.import_fx(gm, values, dynamic_shapes=({0: batch}, {0: batch}))
        self.assertIn("tsp.signature", text)
        self.assertIn('name = "projection.weight"', text)
        self.assertIn("torch.ops.aten.linear.default", text)
        self.assertIn("torch.ops.aten.cat.default", text)
        self.assertIn('target = "_operator.mul"', text)
        self.assertIn("axes = [array<i64: 2, 0>, array<i64: 3, 0>], max = 9 : i64, min = 2 : i64", text)
        subprocess.run([args.opt], input=text.encode(), stdout=subprocess.DEVNULL, check=True)
        observed["fx"] = digest(text.encode())

    def test_direct_inputs(self):
        if args.historical:
            from tspc import onnx as source
        else:
            from tspc import source
        node = helper.make_node("Neg", ["x"], ["y"])
        spec = lambda key: helper.make_tensor_value_info(key, TensorProto.FLOAT, [1])
        model = helper.make_model(helper.make_graph([node], "neg", [spec("x")], [spec("y")]),
                                  opset_imports=[helper.make_opsetid("", 18)])
        text = """module {
          func.func @neg(%x: tensor<1xf32>) -> tensor<1xf32> {
            %y = stablehlo.negate %x : tensor<1xf32>
            return %y : tensor<1xf32>
          }
        }"""
        program = torch.export.export(torch.nn.ReLU(), (torch.ones(3, 4),), strict=False)
        archive = io.BytesIO()
        torch.export.save(program, archive)
        for fmt, typed, raw, options in [
            ("onnx", model, model.SerializeToString(), {}),
            ("stablehlo", text, text.encode(), {"entry": "neg"}),
            ("export", program, archive.getvalue(), {}),
        ]:
            with self.subTest(fmt=fmt):
                path = self.root / ("graph." + fmt)
                path.write_bytes(raw)
                command = [args.driver, "--format=" + fmt, *(f"--{k}={v}" for k, v in options.items()), path]
                expected = subprocess.check_output(command).decode()
                read = getattr(source, "import_" + fmt, None)
                self.assertIsNotNone(read, f"missing source path for {fmt}")
                try:
                    direct = read(path, **options)
                except Exception as exc:
                    self.fail("source path rejected: " + str(exc)[:200])
                self.assertIsInstance(direct, str, "adapter omitted native IR-0")
                self.assertEqual(expected, direct)
                self.assertEqual(expected, read(raw, **options))
                value = read(typed, **options)
                if fmt == "export":
                    self.assertIn("torch.ops.aten.relu.default", value)
                    subprocess.run([args.opt], input=value.encode(), stdout=subprocess.DEVNULL, check=True)
                else:
                    self.assertEqual(value, expected)
                observed[fmt] = {"native": digest(expected.encode()), "path": digest(direct.encode())}
        if args.historical:
            return
        with self.assertRaisesRegex(source.ImportError, "missing|not found|entry"):
            source.import_stablehlo(text, entry="unknown")
        with self.assertRaisesRegex(source.ImportError, "PT2"):
            source.import_export(b"no archive")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--historical", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Adapter)
    observed = {"expected": [test.id() for test in suite]}
    result = unittest.TextTestRunner().run(suite)
    observed.update(ran=result.testsRun, failures=[t.id() for t, _ in result.failures+result.errors],
                    skipped=[t.id() for t, _ in result.skipped])
    args.report.write_text(json.dumps(observed, indent=2) + "\n")
    sys.exit(not result.wasSuccessful() or (not args.historical and bool(result.skipped)))
