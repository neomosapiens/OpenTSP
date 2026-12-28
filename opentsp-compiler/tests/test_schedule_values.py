"""The value flow of schedules, checked without the scheduler.

The IR-4 verifier runs the scheduler again, so it accepts whatever the scheduler does. The ISS refuses conflicts and reads
of empty streams, but not an instruction that reads a wrong value. Here `tile_interp` evaluates the tile operations of
IR-3 one after the other, with the arithmetic of the specification, and the device has to return the same bits.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from test_cycle_limits import add, argmax, attention, divide, layer_norm, matmul, mlp, reduce_sum, softmax, transpose
from tspc import _native_abi, iss, machine, tile_interp
from tspc.contracts import DeploymentConfig, decode
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def tiles(model, profile, folder):
    """IR-3 in its generic form."""
    source = Path(folder, "source.onnx")
    onnx.save(model, source)
    text = subprocess.run([os.environ["TSPC_IMPORT"], "--format=onnx", source], check=True, capture_output=True).stdout
    passes = ["--tsp-semantics", "--tsp-structure", "--tsp-distribute", "--tsp-tile", "--mlir-print-op-generic"]
    return subprocess.run([os.environ["TSPC_OPT"], f"--tspc-machine={profile}", *passes], input=text, check=True,
                          capture_output=True).stdout.decode()


def random_graph(seed):
    """Many live values with many uses, so that streams and SRAM words are reused."""
    rng = np.random.default_rng(seed)
    names, nodes = ["x0", "x1"], []
    for i in range(24):
        op = rng.choice(["Add", "Sub", "Mul", "Max", "Neg", "Tanh", "Sigmoid", "Transpose", "Softmax", "MatMul"])
        used = [str(rng.choice(names)) for _ in range(2 if op in ("Add", "Sub", "Mul", "Max", "MatMul") else 1)]
        fields = {"perm": [1, 0]} if op == "Transpose" else {"axis": -1} if op == "Softmax" else {}
        nodes.append(h.make_node(op, used, [f"v{i}"], **fields))
        names.append(f"v{i}")
    outs = [names[-1], *(n for n in names[2:-1] if not any(n in node.input for node in nodes))]
    ports = [[h.make_tensor_value_info(n, T.FLOAT, [5, 5]) for n in group] for group in (names[:2], outs)]
    return h.make_model(h.make_graph(nodes, "g", *ports), opset_imports=[h.make_opsetid("", 21)], ir_version=10)


class ScheduleValues(unittest.TestCase):
    def check(self, model, profile, rounds=3):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as folder:
            text = tiles(model, profile, folder)
            bundle = compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile=profile))
            abi = decode(Path(bundle.path).read_bytes())["vector_abi"]
            with load(bundle) as handle:
                for _ in range(rounds):
                    feeds = {p.name: rng.normal(size=[d.dim_value for d in p.type.tensor_type.shape.dim]).astype(np.float32) * 3
                             for p in model.graph.input}
                    vectors = _native_abi.encode_inputs(abi, feeds)
                    machine.use(profile)
                    results = tile_interp.run(text, {}, [vectors[i] for i in range(len(vectors))])
                    want, _ = _native_abi.decode_outputs(abi, lambda slot, dtype: results[slot].view(dtype))
                    got = handle.invoke(feeds).outputs
                    self.assertEqual(list(got), list(want))
                    for name in got:
                        self.assertTrue(np.isfinite(want[name]).all())
                        nan = np.isnan(want[name])
                        np.testing.assert_array_equal(np.isnan(got[name]), nan)
                        self.assertEqual(got[name][~nan].tobytes(), want[name][~nan].tobytes(), name)

    def test_operators(self):
        for profile in ("mini", "ref"):
            for build, r, c in ((add, 3, 20), (argmax, 6, 9), (attention, 3, 4), (divide, 6, 9), (layer_norm, 6, 9),
                                (matmul, 6, 9), (mlp, 3, 5), (reduce_sum, 6, 9), (softmax, 9, 18), (transpose, 9, 18)):
                with self.subTest(build.__name__, profile=profile):
                    self.check(build(r, c), profile)

    def test_a_wrong_address_is_noticed(self):
        """The change passes the compiler and the ISS, because the program stays legal. Only its values are wrong."""
        assemble = iss.assemble

        def changed(text, *args):
            reads = re.findall(r"MEM\[(\d+)\]: read (0x[0-9a-f]+),", text)
            queue, first, other = next((q, a, b) for q, a in reads for p, b in reads if p == q and a != b)
            return assemble(text.replace(f"MEM[{queue}]: read {first},", f"MEM[{queue}]: read {other},", 1), *args)

        with patch.object(iss, "assemble", changed), self.assertRaisesRegex(AssertionError, "y$"):
            self.check(transpose(16, 3), "ref", rounds=1)

    def test_random_graphs(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                self.check(random_graph(seed), ("mini", "ref")[seed % 2])


if __name__ == "__main__":
    unittest.main()
