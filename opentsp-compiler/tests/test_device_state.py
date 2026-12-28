"""State that stays on the device between the calls of a general program."""

import json
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper, numpy_helper

from tspc.contracts import CompilationError, DeploymentConfig, build_seal, canonical, decode
from tspc.deployment import ISSDriver, _validate
from tspc.faults import DeviceFault
from tspc.pipeline import compile_onnx, compile_stablehlo
from tspc.session import Session

F = np.float32
RNG = np.random.default_rng(5)


def port(name, shape, kind=T.FLOAT):
    return helper.make_tensor_value_info(name, kind, shape)


def program(nodes, inputs, outputs, **constants):
    weights = [numpy_helper.from_array(np.asarray(v), k) for k, v in constants.items()]
    graph = helper.make_graph([helper.make_node(*node, **attrs) for *node, attrs in nodes], "step", inputs, outputs, weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    return model


def recurrence(width, layers=1):
    """s' = tanh(s W + x), once for each layer, and y = s' x."""
    weight = RNG.normal(size=(width, width)).astype(F) / F(width) ** F(0.5)
    nodes, last = [], "x"
    for i in range(layers):
        nodes += [("MatMul", [f"s{i}", "W"], [f"a{i}"], {}), ("Add", [f"a{i}", last], [f"b{i}"], {}),
                  ("Tanh", [f"b{i}"], [f"n{i}"], {})]
        last = f"n{i}"
    nodes.append(("Mul", [last, "x"], ["y"], {}))
    shape = [2, width]
    model = program(nodes, [port("x", shape), *(port(f"s{i}", shape) for i in range(layers))],
                    [port("y", shape), *(port(f"n{i}", shape) for i in range(layers))], W=weight)

    def step(state, feed):
        value, new = feed["x"], {}
        for i in range(layers):
            new[f"s{i}"] = value = np.tanh(state[f"s{i}"] @ weight + value)
        return {"y": value * feed["x"]}, new

    pairs = tuple((f"s{i}", f"n{i}") for i in range(layers))
    initial = {f"s{i}": RNG.normal(size=shape).astype(F) for i in range(layers)}
    feeds = [{"x": RNG.normal(size=shape).astype(F)} for _ in range(3)]
    return model, pairs, initial, feeds, step


class DeviceState(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def run_steps(self, bundle, initial, feeds, step, exact=False):
        with open(bundle.path, "rb") as f:
            record = decode(f.read())
        self.assertIn("native_manifest", record)
        state = initial
        with Session(bundle, f"{self.folder}/{bundle.identity}", initial=initial) as session:
            cursor = session.cursor
            for feed in feeds:
                cursor, outputs = session.step(cursor, feed)
                expected, state = step(state, feed)
                self.assertEqual(set(outputs), set(expected))
                for name, value in expected.items():
                    (np.testing.assert_array_equal if exact else np.testing.assert_allclose)(
                        outputs[name], value, **({} if exact else dict(rtol=2e-5, atol=2e-5)))
                self.assertEqual(session._doc["state"], {})
        return record

    def test_recurrence(self):
        model, pairs, initial, feeds, step = recurrence(16)
        for options in (dict(profile="mini"), dict(profile="ref"), dict(profile="ref", ranks=2, stages=2),
                        dict(profile="ref", optimize=True)):
            with self.subTest(**options):
                bundle = compile_onnx(model, work_dir=self.folder, config=DeploymentConfig(state=pairs, **options))
                self.run_steps(bundle, initial, feeds, step)

    def test_image_sequence(self):
        model, pairs, initial, feeds, step = recurrence(64, layers=2)
        bundle = compile_onnx(model, work_dir=self.folder, config=DeploymentConfig(state=pairs))
        record = self.run_steps(bundle, initial, feeds, step)
        self.assertGreater(len(record["objects"]), 1)

    def cache(self):
        """A cache with one row for each position, and a counter of 64-bit integers."""
        shape = [6, 20]
        model = program(
            [("Concat", ["row"], ["rows"], dict(axis=0)), ("ScatterND", ["cache", "at", "rows"], ["cache2"], {}),
             ("ReduceSum", ["cache2", "axis"], ["y"], dict(keepdims=0)), ("Add", ["count", "one"], ["count2"], {}),
             ("Identity", ["count"], ["calls"], {})],
            [port("cache", shape), port("count", [1], T.INT64), port("row", [1, 20]), port("at", [1, 1], T.INT64)],
            [port("y", [20]), port("cache2", shape), port("count2", [1], T.INT64), port("calls", [1], T.INT64)],
            axis=np.array([0]), one=np.array([1]),
        )

        def step(state, feed):
            cache = state["cache"].copy()
            cache[feed["at"][0, 0]] = feed["row"][0]
            return {"y": cache.sum(0), "calls": state["count"]}, {"cache": cache, "count": state["count"] + 1}

        initial = {"cache": np.zeros(shape, F), "count": np.array([2**32 - 2])}
        feeds = [{"row": RNG.integers(-9, 9, (1, 20)).astype(F), "at": np.array([[i]])} for i in (0, 1, 1, 5)]
        return model, (("cache", "cache2"), ("count", "count2")), initial, feeds, step

    def test_cache(self):
        model, pairs, initial, feeds, step = self.cache()
        for profile in ("mini", "ref"):
            with self.subTest(profile):
                config = DeploymentConfig(profile=profile, state=pairs)
                self.run_steps(compile_onnx(model, work_dir=self.folder, config=config), initial, feeds, step, exact=True)

    def test_refused_request_keeps_the_state(self):
        model, pairs, initial, feeds, step = self.cache()
        bundle = compile_onnx(model, work_dir=self.folder, config=DeploymentConfig(state=pairs))
        with Session(bundle, self.folder + "/journal", initial=initial) as session:
            cursor, _ = session.step(session.cursor, feeds[0])
            with self.assertRaises(DeviceFault) as caught:
                session.step(cursor, dict(feeds[1], at=np.array([[6]])))
            self.assertEqual(caught.exception.scope, "request")
            self.assertEqual(session.cursor, cursor)
            _, state = step(initial, feeds[0])
            expected, _ = step(state, feeds[1])
            cursor, outputs = session.step(cursor, feeds[1])
            for name, value in expected.items():
                np.testing.assert_array_equal(outputs[name], value)
            # A new stream starts from its own values.
            cursor = session.reset(cursor, initial)
            expected, _ = step(initial, feeds[2])
            np.testing.assert_array_equal(session.step(cursor, feeds[2])[1]["y"], expected["y"])

    def test_stablehlo(self):
        text = """func.func @main(%s: tensor<2x5xf32>, %x: tensor<2x5xf32>) -> (tensor<2x5xf32>, tensor<2x5xf32>) {
          %0 = stablehlo.add %s, %x : tensor<2x5xf32>
          %1 = stablehlo.multiply %0, %s : tensor<2x5xf32>
          return %1, %0 : tensor<2x5xf32>, tensor<2x5xf32> }"""
        bundle = compile_stablehlo(text, output_names=("y", "next"), work_dir=self.folder,
                                   config=DeploymentConfig(state=(("input_0", "next"),)))
        feeds = [{"input_1": RNG.integers(-9, 9, (2, 5)).astype(F)} for _ in range(3)]
        self.run_steps(bundle, {"input_0": np.ones((2, 5), F)}, feeds, exact=True, step=lambda state, feed: (
            {"y": (state["input_0"] + feed["input_1"]) * state["input_0"]}, {"input_0": state["input_0"] + feed["input_1"]}))

    def test_changed_state_port(self):
        model, pairs, initial, _, _ = self.cache()
        bundle = compile_onnx(model, work_dir=self.folder, config=DeploymentConfig(state=pairs))
        with open(bundle.path, "rb") as f:
            record = json.loads(f.read())
        driver = ISSDriver("mini", 1).describe()
        _validate(record, driver)
        for change in ("role", "pair", "state"):
            with self.subTest(change):
                bad = json.loads(canonical(record))
                for abi in (bad["vector_abi"], bad["native_manifest"]["vector_abi"]):
                    if change == "role":
                        abi["input_types"][0]["role"] = "data"
                    elif change == "pair":
                        abi["output_types"][1]["role"] = "data"
                    else:
                        abi["state"].pop()
                bad["provenance"]["build"] = build_seal(bad)
                with self.assertRaisesRegex(ValueError, "state|ports"):
                    _validate(bad, driver)

    def test_unknown_port(self):
        model, *_ = recurrence(4)
        with self.assertRaisesRegex(CompilationError, "incompatible state ports"):
            compile_onnx(model, work_dir=self.folder, config=DeploymentConfig(state=(("s0", "absent"),)))

    def test_state_with_runtime_shape(self):
        model = program([("Add", ["s", "x"], ["n"], {})], [port("s", ["k"]), port("x", ["k"])], [port("n", ["k"])])
        with self.assertRaisesRegex(CompilationError, "needs a fixed shape"):
            compile_onnx(model, work_dir=self.folder, input_shapes={"s": [(1, 4)]},
                         config=DeploymentConfig(state=(("s", "n"),)))


if __name__ == "__main__":
    unittest.main()
