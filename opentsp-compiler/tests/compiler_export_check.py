"""Ordinary PT2 archives from the pinned public exporter, including FX graphs."""
from hashlib import sha256
import argparse
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile

import torch


class Stateful(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4))
        self.register_buffer("running", torch.zeros(4))

    def forward(self, x):
        h = torch.relu(x @ self.w)
        self.running.add_(torch.sum(h, dim=0))
        values, indices = torch.max(h, dim=1)
        return values, indices, self.running, h, values


class Many(torch.nn.Module):
    def forward(self, x, y):
        z = torch.cat([x, y, x], dim=-1).transpose(0, 1)
        a, b = torch.chunk(z, 2, dim=1)
        return a, b, a, z


class Conditional(torch.nn.Module):
    def forward(self, pred, x, y):
        return torch.cond(pred, lambda a, b: a - b, lambda a, b: a + b, (x, y))


class SparseIndices(torch.nn.Module):
    def forward(self, x):
        indices = torch.nonzero(x)
        return indices, indices.shape[0]


class Lifted(torch.nn.Module):
    def forward(self, x, scale=2):
        return x + torch.tensor([3., 4., 5.]) * scale


class Loop(torch.nn.Module):
    def forward(self, x, n, scale):
        def cond(i, a):
            return i < n

        def body(i, a):
            return i + 1, a * scale + 1

        return torch.while_loop(cond, body, (torch.zeros((), dtype=torch.int64), x))


class Mixed(torch.nn.Module):
    def forward(self, x):
        return None, x + 1, 4, x + 2, False, "ok"


class SharedState(torch.nn.Module):
    def __init__(self):
        super().__init__()
        a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        self.register_buffer("a", a[1:, 1::2])
        self.register_buffer("b", a.T)
        self.register_buffer("c", a)
        self.register_buffer("d", a[0, :2].expand(4, -1))
        self.register_buffer("inc", torch.ones(2), persistent=False)

    def forward(self, x):
        return x + self.a, self.b, self.c, self.d, self.inc


def replace_member(raw, suffix, mutate):
    result = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(result, "w") as dst:
        matches = [n for n in src.namelist() if n.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"expected single record for {suffix}, got {matches}")
        for n in src.namelist():
            data = src.read(n)
            dst.writestr(n, mutate(data) if n == matches[0] else data)
    return result.getvalue()


def replace_json(raw, mutate):
    result = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(result, "w") as dst:
        for n in src.namelist():
            data = src.read(n)
            if n.endswith("/models/model.json"):
                obj = json.loads(data)
                mutate(obj)
                data = json.dumps(obj).encode()
            dst.writestr(n, data)
    return result.getvalue()


def repack_nondet(raw):
    result = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(result, "w") as dst:
        for item in reversed(src.infolist()):
            data = src.read(item.filename)
            _prefix, rel = item.filename.split("/", 1)
            if rel == ".data/serialization_id":
                data = b"9" * 40
            elif rel == "data/sample_inputs/model.pt":
                data = data + b"\x00nondet-sample"
            info = zipfile.ZipInfo("fresh_capture/" + rel, date_time=(2026, 5, 1, 12, 30, 0))
            dst.writestr(info, data)
    return result.getvalue()


def archive(program):
    f = io.BytesIO()
    torch.export.save(program, f)
    return f.getvalue()


class Export(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "graph.pt2"

    def export(self, model, inputs, *, dynamic=None, decomposed=False):
        ep = torch.export.export(model, inputs, dynamic_shapes=dynamic, strict=False)
        if decomposed:
            ep = ep.run_decompositions()
        blob = archive(ep)
        if args.historical:
            from tspc import fx
            try:
                specs = [(f"a{i}", list(x.shape), fx.DT[x.dtype], "runtime")
                         for i, x in enumerate(inputs) if isinstance(x, torch.Tensor)]
                before = fx.module(model, specs, inputs)
            except Exception as e:
                self.fail(f"historical import rejects source: {str(e)[:160]}")
            self.assertIn("tsp.signature", before)
        text = self.native(blob)
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            source = json.loads(z.read(next(n for n in z.namelist() if n.endswith("/models/model.json"))))
            for n in z.namelist():
                if "/data/weights/weight_" in n or "/data/constants/constant_" in n:
                    self.assertIn(sha256(z.read(n)).hexdigest(), text)
        for node in source["graph_module"]["graph"]["nodes"]:
            self.assertIn('target = "' + node["target"] + '"', text)
        observations["imports"].append({"test": self.id(), "sha256": sha256(blob).hexdigest(),
                         "nodes": [n["target"] for n in source["graph_module"]["graph"]["nodes"]]})
        return blob, text

    def native(self, blob, bad=None):
        self.path.write_bytes(blob)
        p = subprocess.run([args.driver, "--format=export", self.path], capture_output=True)
        self.assertEqual(p.returncode, 1 if bad else 0, p.stderr.decode(errors="replace")[:500])
        if bad:
            self.assertEqual(p.stdout, b"")
            self.assertRegex(p.stderr.decode(errors="replace"), bad)
            return
        m = re.search(rb'source = "([0-9a-f]{64})"', p.stdout)
        self.assertIsNotNone(m)
        repacked_path = self.path.with_name("repacked.pt2")
        repacked_path.write_bytes(repack_nondet(blob))
        p2 = subprocess.run([args.driver, "--format=export", repacked_path], capture_output=True)
        self.assertEqual(p2.returncode, 0, p2.stderr.decode(errors="replace")[:500])
        self.assertEqual(p2.stdout, p.stdout, "non-canonical ZIP container bytes changed imported IR-0")
        self.assertIn(b"tsp.signature", p.stdout)
        self.assertIn(b"tsp.graph", p.stdout)
        data = subprocess.check_output([args.opt, "--emit-bytecode"], input=p.stdout)
        return subprocess.check_output([args.opt], input=data).decode()

    def state(self, decomposed=False):
        return self.export(Stateful(), (torch.ones(3, 3),), decomposed=decomposed,
                           dynamic=({0: torch.export.Dim("batch", min=2, max=17)},))

    def test_stateful_original_and_functional(self):
        for functional in [False, True]:
            with self.subTest(functional=functional):
                _, text = self.state(functional)
                self.assertIn('name = "w", ordinal = 0 : i64, role = "weight"', text)
                self.assertIn('name = "running", ordinal = 1 : i64, role = "state"', text)
                self.assertIn('name = "x", ordinal = 2 : i64, role = "data"', text)
                self.assertRegex(text, r'axes = \[array<i64: 2, 0>\], max = 17 : i64, min = 2 : i64')
                self.assertIn("tensor<?x3xf32>", text)
                self.assertIn("tensor<?xi64>", text)
                self.assertIn('target = "torch.ops.aten.max.dim"', text)
                self.assertIn('default = "False", name = "keepdim"', text)
                self.assertIn('default = "1", name = "alpha"', text)
                if functional:
                    self.assertIn('kind = "buffer_mutation"', text)
                    self.assertIn('target = "torch.ops.aten.add.Tensor"', text)
                else:
                    self.assertIn("updates = array<i64: 0, 0>", text)
                    self.assertIn('target = "torch.ops.aten.add_.Tensor"', text)
                last = next(line for line in text.splitlines() if line.strip().startswith("return "))
                ports = last.split("return ")[1].split(" : ")[0].split(", ")
                self.assertEqual(len(ports), 6 if functional else 5)
                self.assertEqual(ports[int(functional)], ports[-1])

    def test_fx_variadic_lists_views_and_multiple_results(self):
        gm = torch.fx.symbolic_trace(Many())
        _, text = self.export(gm, (torch.ones(4, 3), torch.zeros(4, 3)))
        self.assertIn("uses = [array<i64: 0, 1, 0>", text)
        self.assertIn("aliases = array<i64: 0, 0>", text)
        self.assertIn("tensor<9x2xf32>", text)

    def test_control_flow_and_ragged_values(self):
        _, text = self.export(Conditional(), (torch.tensor(True), torch.ones(2, 3), torch.zeros(2, 3)))
        self.assertEqual(text.count('"tsp_source.torch_yield"('), 2)
        self.assertIn("torch.ops.aten.sub.Tensor", text)
        self.assertIn("torch.ops.aten.add.Tensor", text)
        _, text = self.export(SparseIndices(), (torch.ones(2, 3),))
        self.assertIn('target = "torch.ops.aten.nonzero.default"', text)
        self.assertIn("tensor<?x2xi64>", text)
        self.assertIn('target = "torch.ops.aten._assert_scalar.default"', text)
        self.assertIn("max = 6 : i64, min = 0 : i64", text)

    def test_lifted_tensor_and_specialized_scalar(self):
        _, text = self.export(Lifted(), (torch.ones(2, 3), 2))
        self.assertIn('kind = "constant_input"', text)
        self.assertIn('kind = "tensor_constant"', text)
        self.assertIn("lifted_tensor_0", text)

    def test_loop_with_carried_and_invariant_arguments(self):
        args_ = (torch.ones(2, 3), torch.tensor(4), torch.full((2, 3), 2.0))
        blob, text = self.export(Loop(), args_)
        self.assertEqual(text.count('"tsp_source.torch_yield"('), 2)
        self.assertIn('target = "torch.ops.aten.lt.Tensor"', text)
        self.assertIn('target = "torch.ops.higher_order.while_loop"', text)
        self.assertIn('uses = [array<i64>, array<i64: 3, 0, 1, 2>', text)
        self.assertIn('operands = array<i64: 0, 2>', text)
        self.assertIn('operands = array<i64: 2, 2>', text)
        self.assertIn('tsp_source.call_tree', text)

        def graph(obj, index):
            node = obj["graph_module"]["graph"]["nodes"][-1]
            return node["inputs"][index]["arg"]["as_graph"]["graph"]

        def wrong_predicate(obj):
            pred = graph(obj, 0)
            pred["outputs"] = [pred["inputs"][0]]

        def wrong_carry(obj):
            body = graph(obj, 1)
            body["outputs"].reverse()

        def lost_capture(obj):
            node = obj["graph_module"]["graph"]["nodes"][-1]
            node["inputs"][3]["arg"]["as_tensors"].pop()

        for change, error in [(wrong_predicate, "torch loop predicate"), (wrong_carry, "torch loop carry"),
                              (lost_capture, "torch loop region argument")]:
            with self.subTest(mutation=change.__name__):
                self.native(replace_json(blob, change), error)

    def test_specialized_results_have_positions(self):
        _, text = self.export(Mixed(), (torch.ones(2, 3),))
        self.assertEqual(text.count('"tsp_source.torch_constant"('), 4)
        self.assertIn('value = {as_none = true}', text)
        self.assertIn('value = {as_string = "ok"}', text)
        self.assertIn('tsp_source.call_tree', text)
        result = next(line for line in text.splitlines() if line.strip().startswith("return "))
        self.assertEqual(result.split(" : ")[1], 'none, tensor<2x3xf32>, i64, tensor<2x3xf32>, i1, !tsp_source.string')
        changed = text.replace('value = {as_int = 4 : i64}', 'value = {as_int = 5 : i64}', 1)
        self.assertNotEqual(changed, text)
        p = subprocess.run([args.opt], input=changed.encode(), capture_output=True)
        self.assertEqual(p.returncode, 1)
        self.assertIn(b'torch output', p.stderr)

    def test_open_and_derived_input_dimensions(self):
        inputs = (torch.ones(7, 5),)
        for dim in (torch.export.Dim("length"), torch.export.Dim.AUTO):
            with self.subTest(dim=dim):
                _, text = self.export(torch.nn.ReLU(), inputs, dynamic=({0: dim},))
                self.assertIn("axes = [array<i64: 0, 0>], max = 9223372036854775807 : i64", text)
                self.assertIn("open_max = true", text)
                self.assertIn("tensor<?x5xf32>", text)
        n = torch.export.Dim("sample", min=2, max=9)
        for dim, offset, maximum in [(2 * n + 1, 1, 19), (2 * n - 1, -1, 17), (2 * n, 0, 18), (n + 4, 4, 13)]:
            with self.subTest(dim=dim):
                blob, text = self.export(torch.nn.ReLU(), inputs if offset != 0 else (torch.ones(8, 5),),
                                         dynamic=({0: dim},))
                self.assertIn(f"axes = [array<i64: 0, 0>], max = {maximum} : i64", text)
                self.assertIn("tsp_source.axis_expressions", text)
                self.assertIn(f"offset = {offset} : i64, root =", text)
                self.assertIn(f"scale = {1 if offset == 4 else 2} : i64", text)
                changed = text.replace(f"offset = {offset} : i64, root =", "offset = 17 : i64, root =", 1)
                p = subprocess.run([args.opt], input=changed.encode(), capture_output=True)
                self.assertEqual(1, p.returncode, p.stderr)
                self.assertIn("torch axis expression", p.stderr.decode())

                def missing_root(obj):
                    bounds = obj["range_constraints"]
                    del bounds[next(name for name in bounds if name.startswith("s") and name[1:].isdigit())]
                self.native(replace_json(blob, missing_root), "missing torch range")

    def test_shared_storage_views(self):
        blob, text = self.export(SharedState(), (torch.zeros(2, 2),))
        self.assertEqual(text.count('path = "data/weights/weight_0"'), 4)
        self.assertIn('path = "data/constants/tensor_0"', text)
        self.assertIn('storage_offset = {as_int = 5 : i64}', text)
        self.assertIn('strides = [{as_int = 0 : i64}, {as_int = 1 : i64}]', text)
        for n in ("/weights/weight_0", "/constants/tensor_0"):
            with self.subTest(record=n):
                self.native(replace_member(blob, n, lambda b: b[:-1]), "PT2 storage span")

        def alter_meta(fn):
            def change(b):
                obj = json.loads(b)
                fn(obj["config"]["a"]["tensor_meta"])
                return json.dumps(obj).encode()
            return replace_member(blob, "/weights/model_weights_config.json", change)
        for mutation, reason in [
            (lambda m: m["storage_offset"].update(as_int=1 << 62), "PT2 storage span"),
            (lambda m: m["strides"][1].update(as_int=-1), "PT2 storage stride"),
            (lambda m: m.update(dtype=6), "PT2 storage metadata"),
            (lambda m: m["strides"][0].update(as_int=2), "PT2 storage metadata"),
        ]:
            with self.subTest(reason=reason):
                self.native(alter_meta(mutation), reason)

    def test_wrong_argument_and_effect_target(self):
        blob, _ = self.state(True)
        def change_argument(target, key, value):
            def update(obj):
                nodes = obj["graph_module"]["graph"]["nodes"]
                node = next(n for n in nodes if n["target"] == "torch.ops.aten." + target)
                next(a for a in node["inputs"] if a["name"] == key)["arg"] = value
            return update
        for target, key, value in [
            ("max.dim", "self", {"as_string": "x"}),
            ("max.dim", "dim", {"as_tensor": {"name": "x"}}),
            ("max.dim", "dim", {"as_sym_int": {"as_name": "x"}}),
            ("max.dim", "dim", {"as_int": "not an integer"}),
            ("max.dim", "dim", {"as_none": True}),
        ]:
            with self.subTest(argument=key, value=value):
                self.native(replace_json(blob, change_argument(target, key, value)), "torch argument.*" + key)
        def mutate(model):
            spec = model["graph_module"]["signature"]["output_specs"][0]["buffer_mutation"]
            spec["buffer_name"] = "w"
        self.native(replace_json(blob, mutate), "torch mutation target")

    def test_reparsed_contract(self):
        _, text = self.state()
        for before, after, reason in [
            ('max = 17 : i64', 'max = 19 : i64', 'torch range'),
            ('bytes = 48 : i64', 'bytes = 47 : i64', 'PT2 storage span'),
            ('role = "state"', 'role = "data"', 'torch input'),
            ('aten = 10 : i64', 'aten = 8 : i64', 'torch.export ATen opset'),
            ('arg = {as_tensor = {name = "getitem"}}', 'arg = {as_tensor = {name = "relu"}}', 'torch output'),
            ('kind = "user_output"', 'kind = "buffer_mutation"', 'torch mutation target'),
            ('result_tree = [{as_tensor = {name = "relu"}}]', 'result_tree = []', 'torch result'),
        ]:
            with self.subTest(field=before):
                changed = text.replace(before, after, 1)
                self.assertNotEqual(text, changed)
                p = subprocess.run([args.opt], input=changed.encode(), capture_output=True)
                self.assertEqual(1, p.returncode, p.stderr)
                self.assertRegex(p.stderr.decode(), reason)

    def test_wrong_overload_missing_guard_and_forged_version(self):
        blob, text = self.state()
        def modify(key, value):
            def apply(m):
                m["graph_module"]["graph"]["nodes"][0][key] = value
            return apply
        self.native(replace_json(blob, modify("target", "torch.ops.aten.matmul.unknown")), "unknown.*overload")
        self.native(replace_json(blob, lambda m: m.update(range_constraints={})), "missing.*range")
        self.native(replace_json(blob, lambda m: m["schema_version"].update(major=99)), "schema version")
        self.native(replace_json(blob, modify("inputs", [])), "(missing|required).*self")
        for changed in (text.replace('default = "1", name = "alpha"', 'default = "2", name = "alpha"'),
                        text.replace("updates = array<i64: 0, 0>", "updates = array<i64>")):
            self.assertNotEqual(changed, text)
            p = subprocess.run([args.opt], input=changed.encode(), capture_output=True)
            self.assertEqual(1, p.returncode, p.stderr)
            self.assertRegex(p.stderr.decode(), "torch.*(declaration|binding|effect)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    torch.set_num_threads(1)
    observations = {"imports": []}
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Export)
    observations["expected"] = [case.id() for case in suite]
    result = unittest.TextTestRunner().run(suite)
    observations.update(ran=result.testsRun, failures=[case.id() for case, _ in result.failures + result.errors])
    args.report.write_text(json.dumps(observations, indent=2) + "\n")
    sys.exit(not result.wasSuccessful())
