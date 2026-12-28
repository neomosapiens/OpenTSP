"""Cross the compiler/runtime boundary with independently evaluated source graphs."""

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx.reference import ReferenceEvaluator
from tspc.contracts import CompilationError, decode
from tspc.contracts import DeploymentConfig as Config
from tspc.deployment import AdmissionError, ISSDriver, load
from tspc.distribution import partition, verify_plan
from tspc.pipeline import compile_onnx, evaluate
from tspc.semantic import import_program

N = h.make_node


def v(name, shape=(2, 3), dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def model(nodes, inputs, outputs, weights=()):
    return h.make_model(
        h.make_graph(nodes, "test", inputs, outputs, weights),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )


def chain(n, shape=(2, 3)):
    nodes = [N("Add", [f"x{i}", "delta"], [f"x{i+1}"]) for i in range(n)]
    return model(nodes, [v("x0", shape), v("delta", shape)], [v(f"x{n}", shape)])


def diamond():
    return model(
        [
            N("Add", ["a", "b"], ["s"]),
            N("Mul", ["s", "a"], ["l"]),
            N("Sub", ["s", "b"], ["r"]),
            N("Sub", ["l", "r"], ["u"]),
            N("Add", ["u", "s"], ["z"]),
        ],
        [v("a"), v("b")],
        [v("z")],
    )


def samples():
    x = np.array([[3, 4, 4], [0, -1, 2]], np.float32)
    k = nh.from_array(np.array([2], np.int64), "k")
    yield (
        "ranking",
        model(
            [
                N("TopK", ["x", "k"], ["values", "ids"]),
                N("ArgMax", ["x"], ["best"], axis=1, select_last_index=1),
                N("Concat", ["ids", "best"], ["joined"], axis=1),
            ],
            [v("x")],
            [v("values", (2, 2)), v("joined", (2, 3), T.INT64)],
            [k],
        ),
        dict(x=x),
    )
    yield (
        "selection",
        model(
            [
                N("Greater", ["x", "y"], ["b"]),
                N("Where", ["b", "x", "y"], ["z"]),
                N("ReduceMean", ["z"], ["r"], keepdims=0),
            ],
            [v("x"), v("y")],
            [v("b", (2, 3), T.BOOL), v("r", ())],
        ),
        dict(x=x, y=-x),
    )
    yield (
        "gather",
        model(
            [N("Gather", ["x", "i"], ["z"], axis=1)],
            [v("x"), v("i", [2], T.INT32)],
            [v("z", [2, 2])],
        ),
        dict(x=x, i=np.array([-1, 0], np.int32)),
    )
    yield (
        "matrix",
        model(
            [N("Transpose", ["x"], ["y"]), N("MatMul", ["x", "y"], ["z"])],
            [v("x")],
            [v("z", (2, 2))],
        ),
        dict(x=x),
    )
    yield (
        "conv",
        model(
            [N("Conv", ["x", "w"], ["z"])],
            [v("x", [1, 1, 2, 3]), v("w", [1, 1, 2, 2])],
            [v("z", [1, 1, 1, 2])],
        ),
        dict(x=x.reshape(1, 1, 2, 3), w=np.arange(4, dtype="f").reshape(1, 1, 2, 2)),
    )
    yield "softmax", model([N("Softmax", ["x"], ["z"])], [v("x")], [v("z")]), dict(x=x)


class Semantic(unittest.TestCase):
    def test_reference_oracle(self):
        from feasibility.oracle import inventory, verify
        from tspc.reference import plan

        cases = inventory()
        self.assertEqual(len(cases), 1616)
        for d, s, m, expected in cases:
            steps = plan(d, s, m)
            self.assertIsNotNone(steps) if expected else self.assertIsNone(steps)
            if expected:
                verify(d, s, m, steps)

    def test_crossings(self):
        program, _ = import_program(diamond())
        c = Config(ranks=4, owners=(0, 1, 2, 3, 0))
        plan = partition(program, c)
        verify_plan(program, c, plan)
        with self.assertRaises(CompilationError):
            verify_plan(program, c, replace(plan, transfers=plan.transfers[1:]))
        with self.assertRaises(CompilationError):
            partition(program, replace(c, stages=4))

    def test_external(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.onnx"
            m = model(
                [N("Add", ["x", "w"], ["z"])],
                [v("x")],
                [v("z")],
                [nh.from_array(np.arange(6, dtype="f").reshape(2, 3), "w")],
            )
            onnx.save_model(
                m, path, save_as_external_data=True, location="weights", size_threshold=0
            )
            p, store = import_program(path)
            np.testing.assert_array_equal(np.frombuffer(store.read_slice("w", 4, 8), "<f4"), [1, 2])
            (path.parent / "weights").write_bytes(bytes(24))
            with self.assertRaises(ValueError):
                store.verify()
            self.assertNotEqual(p.revision, import_program(path)[0].revision)


@unittest.skipUnless(os.getenv("TSPC_OPT"), "native OpenTSP tools")
class Device(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = d.name

    def check(self, m, feeds, config):
        compiled = compile_onnx(m, work_dir=self.root, config=config)
        expected = ReferenceEvaluator(m).run(None, feeds)
        with load(compiled) as device:
            for _ in range(2):
                result = device.invoke(feeds)
                self.assertEqual(result.cycles, evaluate(compiled)["cycles"])
                self.assertEqual(
                    len(result.per_chip), 0 if compiled.route == "compatibility" else config.ranks
                )
                for spec, ref in zip(m.graph.output, expected, strict=True):
                    value = result.outputs[spec.name]
                    self.assertEqual(value.dtype, ref.dtype)
                    np.testing.assert_allclose(value, ref, atol=2e-5, rtol=2e-5)
        return decode(compiled.path.read_bytes())

    def test_hlo(self):
        from tspc.pipeline import compile_stablehlo

        text = """module { func.func @main(%x: tensor<2x3xf32>,%y: tensor<2x3xf32>) -> tensor<2x3xf32> {
            %s = stablehlo.add %x, %y : tensor<2x3xf32>
            return %s : tensor<2x3xf32>
        }}"""
        x = np.arange(6, dtype="f").reshape(2, 3)
        d = compile_stablehlo(
            text, output_names=("sum",), work_dir=self.root, config=Config(route="static")
        )
        with load(d) as inst:
            np.testing.assert_array_equal(
                inst.invoke(dict(input_0=x, input_1=x)).outputs["sum"], x + x
            )

    def test_native_signature(self):
        from tspc.pipeline import compile_stablehlo

        module = """module {func.func @main(
            %a:tensor<1x2xf32>{opentsp.name="x",opentsp.role="runtime"},
            %b:tensor<1x2xf32>{opentsp.name="s",opentsp.role="ROLE"}) -> tensor<1x2xf32> {
            %v=stablehlo.add %a,%b : tensor<1x2xf32>
            return %v : tensor<1x2xf32>
        }}"""
        for role, weights in (
            ("state", {}),
            ("weight", {"s": np.ones((1, 2), np.float64)}),
            ("weight", {"s": np.ones((2, 1), np.float32)}),
            ("weight", {"s": np.ones((1, 2), np.float32), "other": np.ones(2, np.float32)}),
        ):
            for config in (
                Config(),
                Config(route="kernel"),
                Config(route="linked", ranks=2, stages=2),
            ):
                with self.subTest(role=role, route=config.route), self.assertRaises(ValueError):
                    compile_stablehlo(
                        module.replace("ROLE", role),
                        weights=weights,
                        config=config,
                        work_dir=self.root,
                    )

    def test_fx(self):
        from tspc.pipeline import compile_fx

        try:
            import torch
        except ImportError:
            self.skipTest("torch.export")
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        specs = [(v, (2, 3), "f32", "runtime") for v in ("x", "y")]

        class M(torch.nn.Module):
            def forward(self, x, y):
                return (x + y) * x

        d = compile_fx(
            M(), specs, (x, x.clone()), work_dir=self.root, config=Config(route="static")
        )
        with load(d) as inst:
            a = x.numpy()
            np.testing.assert_array_equal(
                inst.invoke(dict(x=a, y=a)).outputs["output_0"], (a + a) * a
            )

    def test_large_weight(self):
        root = Path(self.root)
        count = 2**29 + 1
        weight = T(name="w", data_type=T.FLOAT, dims=[count], data_location=T.EXTERNAL)
        for k, value in dict(location="data.bin", offset=0, length=count * 4).items():
            weight.external_data.add(key=k, value=str(value))
        with (root / "data.bin").open("wb") as f:
            f.seek((count - 1) * 4)
            f.write(np.array([7], "<f4").tobytes())
        index = nh.from_array(np.array([-1], np.int64), "idx")
        m = model(
            [N("Gather", ["w", "idx"], ["picked"]), N("Add", ["picked", "x"], ["z"])],
            [v("x", (1,))],
            [v("z", (1,))],
            [weight, index],
        )
        path = root / "large.onnx"
        path.write_bytes(m.SerializeToString())
        d = compile_onnx(path, work_dir=root)
        self.assertLess(d.path.stat().st_size, 1 << 20)
        with load(d) as inst:
            np.testing.assert_array_equal(inst.invoke(dict(x=np.array([2], "f"))).outputs["z"], [9])

    def test_breadth(self):
        from onnx_breadth_cases import models

        cases = list(models())
        self.assertEqual(len(cases), 18)
        for name, m, feed, expected in cases:
            for profile in ("mini", "ref"):
                with self.subTest(name=name, profile=profile):
                    d = compile_onnx(
                        m, work_dir=self.root, config=Config(profile=profile, route="static")
                    )
                    with load(d) as handle:
                        out = handle.invoke(feed).outputs
                    self.assertEqual(expected.keys(), out.keys())
                    for k, y in expected.items():
                        if name in ("Softmax", "Sin", "Cos", "Erf", "BatchNormalization"):
                            np.testing.assert_allclose(out[k], y, atol=2e-6, rtol=2e-6, strict=True)
                        else:
                            np.testing.assert_array_equal(out[k], y, strict=True)

    def test_structured(self):
        for name, m, feed in samples():
            for profile in ("mini", "ref"):
                with self.subTest(case=name, profile=profile):
                    self.check(m, feed, Config(profile=profile))

    def test_collective(self):
        x = np.arange(6, dtype="f").reshape(2, 3)
        y = x - 4
        for op, extras, expected in (
            ("AllReduce", {}, [x * x + y + y, x * x + y + y]),
            ("AllGather", dict(vectors=2, counts=[1, 1]), [x * x, y + y, x * x, y + y]),
            ("ReduceScatter", dict(counts=[1, 0]), [x * x + y + y]),
            ("AllToAll", {}, [x * x, y + y, y + y, x * x]),
        ):
            with self.subTest(op=op):
                ins = ["xx", "yy"] if op != "AllToAll" else ["xx", "yy", "yy", "xx"]
                outs = [f"c{i}" for i in range(len(expected))]
                m = model(
                    [
                        N("Mul", ["x", "x"], ["xx"]),
                        N("Add", ["y", "y"], ["yy"]),
                        N(op, ins, outs, domain="org.opentsp", ranks=[1, 0], **extras),
                        N("Add", [outs[0], "x"], ["total"]),
                    ],
                    [v("x"), v("y")],
                    [v(name) for name in outs] + [v("total")],
                )
                m.opset_import.append(h.make_opsetid("org.opentsp", 1))
                d = compile_onnx(
                    m,
                    work_dir=self.root,
                    config=Config(ranks=2, binding=(1, 0), owners=(1, 0, 1, 1)),
                )
                with load(d) as handle:
                    result = handle.invoke(dict(x=x, y=y))
                    for key, ref in zip(outs, expected, strict=True):
                        np.testing.assert_array_equal(result.outputs[key], ref)
                    np.testing.assert_array_equal(result.outputs["total"], expected[0] + x)

    def test_generated(self):
        from onnx_generated_dags import generate

        for dtype in (np.float32, np.float16, np.int32):
            for seed in (193, 947):
                with self.subTest(dtype=dtype, seed=seed):
                    case = generate((2, 3), dtype, seed)
                    self.check(case.model, case.feeds, Config())

    def test_family(self):
        from tspc.variants import Family, compile_family

        path, key = compile_family(
            chain(1, ("N", 3)), [{"x0": (n, 3)} for n in (2, 4)], work_dir=self.root
        )
        with Family(path, expected_identity=key) as f:
            for n in (4, 2, 4):
                x = np.arange(n * 3, dtype="f").reshape(n, 3)
                np.testing.assert_array_equal(f.invoke(dict(x0=x, delta=x)).outputs["x1"], x + x)
            with self.assertRaises(AdmissionError):
                f.invoke(dict(x0=x, delta=x[:1]))

    def test_stream(self):
        for profile in ("mini", "ref"):
            x = np.arange(777, dtype="f")
            r = self.check(
                chain(5, x.shape), dict(x0=x, delta=-x), Config(profile=profile, route="reference")
            )
            self.assertGreater(r["layout"]["vectors"], 1)

    def test_distributed(self):
        x = np.arange(6, dtype="f").reshape(2, 3)
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile):
                d = self.check(
                    diamond(),
                    dict(a=x, b=x - 5),
                    Config(profile=profile, ranks=4, binding=(2, 0, 3, 1), owners=(0, 1, 2, 3, 0)),
                )
                self.assertGreater(len(d["receives"]), 0)

    def test_quantized_fx(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch.export")
        from tspc import ops
        from tspc.pipeline import compile_fx
        from tspc.quantization import QuantizationSpec

        class Graph(torch.nn.Module):
            def forward(self, x, w, s, a):
                return ops.quantized_linear(x, w, s, a, 4)

        x = np.array([[0.03125, -0.625, 5.0, -11]], np.float32)
        w = np.array([[2, -1, 3, 6], [0, -2, -7, 4]], np.int8)
        s = np.array([[0.125, 0.25]], np.float32)
        a = np.array([1 / 16, 16], np.float32)
        spec = [
            ("x", [1, 4], "f32", "runtime"),
            ("w", [2, 4], "i8", "weight"),
            ("s", [1, 2], "f32", "weight"),
            ("a", [2], "f32", "weight"),
        ]
        d = compile_fx(
            Graph(),
            spec,
            tuple(torch.from_numpy(t) for t in (x, w, s, a)),
            weights=dict(w=w, s=s, a=a),
            quantization=QuantizationSpec(group_size=4),
            work_dir=self.root,
        )
        with load(d) as inst:
            out = inst.invoke(dict(x=x)).outputs["output_0"]
            ref = np.clip(np.rint(x * 16), -127, 127).astype(np.int32) @ w.astype(np.int32).T
            np.testing.assert_array_equal(out, ref.astype("f") * s / 16, strict=True)

    def test_linked_projection_pipeline(self):
        import torch
        from tspc import ops
        from tspc.pipeline import compile_fx
        from tspc.quantization import QuantizationSpec

        class Chain(torch.nn.Module):
            def forward(self, x, *weights):
                for i in range(0, len(weights), 2):
                    x = ops.quantized_linear_dynamic(x, weights[i], weights[i + 1], 8)
                return x

        rng = np.random.default_rng(217)
        arrays = {"x": rng.standard_normal((1, 16), dtype=np.float32)}
        ref = arrays["x"]
        for i in range(16):
            w = arrays[f"w{i}"] = rng.integers(-7, 8, size=(16, 16), dtype=np.int8)
            scales = arrays[f"s{i}"] = np.full((2, 16), 1 / 16, dtype=np.float32)
            step = np.maximum(np.max(np.abs(ref)) * np.float32(1 / 127), np.float32(2**-120))
            root = np.float32(1 / np.sqrt(np.float64(step)))
            q = np.rint(ref * (root * root)).clip(-127, 127).astype(np.int32)
            parts = []
            for j in range(2):
                col = slice(8 * j, 8 * j + 8)
                dot = q[:, col] @ w[:, col].astype(np.int32).T
                parts.append(dot.astype(np.float32) * scales[j] * step)
            ref = parts[0] + parts[1]
        specs = [
            (
                k,
                list(v.shape),
                "i8" if v.dtype == np.int8 else "f32",
                "runtime" if k == "x" else "weight",
            )
            for k, v in arrays.items()
        ]
        d = compile_fx(
            Chain(),
            specs,
            tuple(map(torch.from_numpy, arrays.values())),
            weights={k: v for k, v in arrays.items() if k != "x"},
            quantization=QuantizationSpec(
                version=2,
                group_size=8,
                activation="dynamic_symmetric_per_row",
                activation_scaling="square_rsqrt_f32",
            ),
            work_dir=self.root,
            config=Config(profile="test/w15", ranks=16, stages=16),
        )
        self.assertEqual(d.route, "linked")
        with load(d) as handle:
            for _ in range(2):
                result = handle.invoke(dict(x=arrays["x"]))
                self.assertEqual(len(result.per_chip), 16)
                self.assertGreaterEqual(len(result.receives), 15)
                np.testing.assert_array_equal(result.outputs["output_0"], ref, strict=True)
        record = decode(d.path.read_bytes())
        self.assertEqual(set(record["plan"]["owners"]), set(range(16)))
        self.assertEqual(len(record["receives"]), len(result.receives))

    def test_vector_ranking(self):
        for profile, n, k in (("mini", 13, 8), ("ref", 256, 128)):
            for largest in (0, 1):
                x = np.random.default_rng(7).integers(-9, 10, size=(1, n)).astype("f")
                m = model(
                    [N("TopK", ["x", "k"], ["a", "idx"], largest=largest)],
                    [v("x", x.shape)],
                    [v("a", [1, k]), v("idx", [1, k], T.INT64)],
                    [nh.from_array(np.array([k], np.int64), "k")],
                )
                d = compile_onnx(
                    m,
                    work_dir=self.root,
                    config=Config(profile=profile, route="static", max_vectors=2048),
                )
                with load(d) as device:
                    result = device.invoke(dict(x=x))
                    ids = np.argsort(-x if largest else x, axis=1, stable=True)[:, :k]
                    np.testing.assert_array_equal(result.outputs["idx"], ids, strict=True)
                    np.testing.assert_array_equal(
                        result.outputs["a"], np.take_along_axis(x, ids, 1), strict=True
                    )

    def test_quantization_boundaries(self):
        scale = np.array([0.1, 0.3, 1.5, 3.0, 5.0, 1 / 3, 0.25], np.float32)
        zero = np.array([0, -9, 4, -127, 127, -1, 0], np.int8)
        m = model(
            [N("QuantizeLinear", ["x", "s", "z"], ["y"], axis=1)],
            [v("x", [2, 7])],
            [v("y", [2, 7], T.INT8)],
            [nh.from_array(scale, "s"), nh.from_array(zero, "z")],
        )
        d = compile_onnx(m, work_dir=self.root, config=Config(route="static"))
        with load(d) as device:
            for i in (0, 1, 2, 3, 15, 16, 23, 31, 32, 63, 64, 118, 122, 126, 127, 128, 250, 254):
                tie = np.array([[-i - 0.5], [i + 0.5]], np.float32) * scale
                for x in (tie, np.nextafter(tie, -np.inf), np.nextafter(tie, np.inf)):
                    expected = (np.rint(x / scale) + zero).clip(-128, 127).astype(np.int8)
                    np.testing.assert_array_equal(
                        device.invoke(dict(x=x)).outputs["y"], expected, strict=True
                    )

    def test_quantized_pipeline16(self):
        # Ordinary ONNX Q/DQ operators. The logical cut is inferred.
        weights = [
            nh.from_array(np.array(0.25, "f"), "as"),
            nh.from_array(np.array(0, np.int8), "az"),
            nh.from_array(np.array(0.5, "f"), "ws"),
            h.make_tensor("wz", T.INT4, [], [0]),
        ]
        nodes = []
        x = np.array([[-2.125, 3.375]], np.float32)
        ref = x
        for i in range(16):
            w = np.array([[0, 2], [-2 if i % 3 == 0 else 2, 0]], np.int8)
            weights.append(h.make_tensor(f"w{i}", T.INT4, [2, 2], w.flatten().tolist(), raw=False))
            nodes.extend(
                [
                    N("QuantizeLinear", [f"x{i}", "as", "az"], [f"q{i}"]),
                    N("DequantizeLinear", [f"q{i}", "as", "az"], [f"a{i}"]),
                    N("DequantizeLinear", [f"w{i}", "ws", "wz"], [f"b{i}"]),
                    N("MatMul", [f"a{i}", f"b{i}"], [f"x{i+1}"]),
                ]
            )
            ref = (np.rint(ref * 4).clip(-128, 127) * 0.25) @ (w.astype("f") * 0.5)
        m = model(nodes, [v("x0", x.shape)], [v("x16", x.shape)], weights)
        m.opset_import[0].version = 21
        onnx.checker.check_model(m, full_check=True)
        d = compile_onnx(
            m,
            work_dir=self.root,
            config=Config(ranks=16, stages=16, search_limit=1, route="static"),
        )
        plan = decode(d.path.read_bytes())["plan"]
        self.assertEqual(plan["stage"], [r for r in range(16) for _ in range(4)])
        with load(d) as dev:
            execution = dev.invoke(dict(x0=x))
            self.assertEqual(len(execution.per_chip), 16)
            self.assertGreaterEqual(len(execution.receives), 15)
            np.testing.assert_array_equal(execution.outputs["x16"], ref, strict=True)

    def test_pipeline16(self):
        x = np.arange(6, dtype="f").reshape(2, 3)
        self.check(chain(16), dict(x0=x, delta=x + 1), Config(ranks=16, stages=16, search_limit=1))

    def test_compatibility(self):
        w = nh.from_array(np.arange(6, dtype="f").reshape(2, 3), "w")
        m = model([N("Add", ["x", "w"], ["z"])], [v("x")], [v("z")], [w])
        self.check(m, {"x": np.ones((2, 3), "f")}, Config(policy="host-transfer"))
        with self.assertRaises(CompilationError):
            compile_onnx(m, work_dir=self.root, config=Config(route="compatibility"))

    def test_regions(self):
        x = np.arange(6, dtype="f").reshape(2, 3)
        choices = [
            h.make_graph([N(k, ["x", "x"], ["out"])], k, [], [v("out")]) for k in ("Add", "Sub")
        ]
        cond = v("cond", (), T.BOOL)
        m = model(
            [N("If", ["cond"], ["z"], then_branch=choices[0], else_branch=choices[1])],
            [cond, v("x")],
            [v("z")],
        )
        for b in (True, False):
            self.check(m, dict(x=x, cond=np.array(b)), Config(route="static"))
        body = h.make_graph(
            [N("Add", ["state", "x"], ["next"]), N("Less", ["i", "stop"], ["again"])],
            "body",
            [v("i", (), T.INT64), v("pred", (), T.BOOL), v("state")],
            [v("again", (), T.BOOL), v("next")],
        )
        for bound in (0, 4):
            m = model(
                [N("Loop", ["count", "cond", "x"], ["z"], body=body)],
                [cond, v("x")],
                [v("z")],
                [
                    nh.from_array(np.array(bound, np.int64), "count"),
                    nh.from_array(np.array(1, np.int64), "stop"),
                ],
            )
            self.check(m, dict(x=x, cond=np.array(True)), Config(route="static"))
        body = h.make_graph(
            [N("Add", ["state", "element"], ["next"]), N("Identity", ["next"], ["y"])],
            "scan",
            [v("state", (3,)), v("element", (3,))],
            [v("next", (3,)), v("y", (3,))],
        )
        m = model(
            [N("Scan", ["init", "x"], ["last", "z"], num_scan_inputs=1, body=body)],
            [v("init", (3,)), v("x")],
            [v("last", (3,)), v("z")],
        )
        self.check(m, dict(x=x, init=np.zeros(3, "f")), Config(route="static"))

    def test_integer_limits(self):
        x = np.array(
            [[-(2**31), 2**31 - 1, 2**31 - 1], [-(2**31), -(2**31), -(2**31) + 1]], np.int32
        )
        y = np.array([[1, -3, -(2**31)], [-(2**31), 7, -4]], np.int32)
        axis = nh.from_array(np.array([1], np.int64), "axes")
        m = model(
            [N("Div", ["x", "y"], ["q"]), N("ReduceMean", ["x", "axes"], ["mean"], keepdims=0)],
            [v("x", x.shape, T.INT32), v("y", y.shape, T.INT32)],
            [v("q", x.shape, T.INT32), v("mean", (2,), T.INT32)],
            [axis],
        )
        d = compile_onnx(m, work_dir=self.root, config=Config(route="static"))
        with load(d) as dev:
            result = dev.invoke(dict(x=x, y=y)).outputs
            np.testing.assert_array_equal(
                result["q"], np.trunc(x.astype(float) / y).astype(np.int32)
            )
            np.testing.assert_array_equal(result["mean"], np.mean(x, axis=1).astype(np.int32))

    def test_wide(self):
        x = np.array([[-(1 << 63) + 9, 2**32, 2**31 + 1], [2**62 - 1, -1, 0]], np.int64)
        y = np.array([[2**40, -1, 2**31], [7, -2, 1]], np.int64)
        m = model(
            [
                N("Add", ["x", "y"], ["s"]),
                N("Sub", ["x", "y"], ["d"]),
                N("Greater", ["x", "y"], ["c"]),
                N("Where", ["c", "x", "y"], ["z"]),
            ],
            [v("x", x.shape, T.INT64), v("y", y.shape, T.INT64)],
            [v(k, x.shape, T.INT64) for k in ("s", "d", "z")],
        )
        self.check(m, dict(x=x, y=y), Config(route="static"))

    def test_evidence(self):
        from tspc.evaluation import estimate, observe

        c = Config()
        m = chain(2)
        p, _ = import_program(m)
        self.assertEqual(estimate(p)["level"], "E0")
        self.assertEqual(estimate(p, c)["level"], "E1")
        d = compile_onnx(m, work_dir=self.root)
        self.assertEqual(estimate(p, c)["plan"], d.plan)
        self.assertEqual(evaluate(d)["level"], "E2")
        result = observe(
            d, dict(x0=np.zeros((2, 3), "f"), delta=np.ones((2, 3), "f")), scenario="add"
        )
        self.assertEqual(result["level"], "E3")
        self.assertEqual(result["cycles"], d.cycles)

    def test_admission(self):
        compiled = compile_onnx(chain(1), work_dir=self.root)
        with self.assertRaises(AdmissionError):
            load(replace(compiled, identity="0" * 64))
        driver = ISSDriver("mini", 1)
        with load(compiled, driver=driver) as handle:
            driver.profile = "ref"
            with self.assertRaises(AdmissionError):
                handle.invoke({"x0": np.zeros((2, 3), "f"), "delta": np.zeros((2, 3), "f")})
            with self.assertRaises(AdmissionError):
                _ = handle.capabilities
