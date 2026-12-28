# SPDX-License-Identifier: Apache-2.0
"""A one-layer SSA graph with no real-model files or FPGA program generators."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import subprocess
import tempfile
import unittest

import numpy as np
import onnx

from opentsp_models.tinystories import build
from opentsp_tools import paths
from tspc import pipeline
from tspc.contracts import CompilationError, DeploymentConfig
from tspc._indexed_io import checksum
from tspc import machine
from tspc.pipeline import compile_onnx

ROOT = Path(paths.ROOT)
PROFILE = ROOT / "opentsp-fpga/config/tang138k.json"
SIM = Path(os.environ.get("TANG_SIM", ROOT / "target/release/tang-sim"))
CONFIG = DeploymentConfig(profile="tang138k", optimize=True, approximate_f32_matmul=True)


def model(vocab=4099, window=64, with_head=True, change=0):
    # The final row is a partial physical tile. A strict tie spans
    # superlanes, and the online schedule must retain the earlier index.
    def zero(*shape):
        return np.zeros(shape, dtype=np.float32)

    weights = {"wte.weight": zero(vocab, 256), "wpe.weight": zero(window, 256)}
    weights["wte.weight"][-1, 0] = 1
    weights["wte.weight"][31, 1] = 1
    weights["wte.weight"][32, 1] = 1
    weights["wpe.weight"][0, 0] = 1 + change
    weights["wpe.weight"][1, 1] = 1
    weights["wpe.weight"][-1, 0] = 1
    for prefix in ("h.0.ln_1", "h.0.ln_2", "ln_f"):
        weights[prefix + ".weight"] = np.ones(256, np.float32)
        weights[prefix + ".bias"] = zero(256)
    for n in "qkv":
        weights["h.0.attn.attention." + n + "_proj.weight"] = np.eye(256, dtype=np.float32)
    for name, r, c in (("attn.attention.out_proj", 256, 256),
                       ("mlp.c_fc", 1024, 256), ("mlp.c_proj", 256, 1024)):
        weights["h.0." + name + ".weight"] = zero(r, c)
        weights["h.0." + name + ".bias"] = zero(r)
    return build(weights, with_head, 1, vocab, window)


def renamed(source):
    fields = [*source.graph.input, *source.graph.output, *source.graph.initializer]
    names = {x.name for x in fields} | {v for n in source.graph.node for v in n.output}
    rename = {x: f"port_{j}" for j, x in enumerate(sorted(names))}
    for field in fields:
        field.name = rename[field.name]
    for n in source.graph.node:
        n.name = ""
        for edge in (n.input, n.output):
            for i, name in enumerate(edge):
                edge[i] = rename[name]
    onnx.checker.check_model(source, full_check=True)
    return source



def retrieval(op="MatMul", *, tie=False, seed=52):
    """Two counters index a pair of independent codebooks. No state, tied weights or layers."""
    from onnx import TensorProto as T, helper as h, numpy_helper

    rng = np.random.default_rng(seed)
    width, classes = 96, 119
    values = {k: rng.integers(-2, 3, size=shape).astype(np.float32) for k, shape in [
        ("a", (128, width)), ("offset", (9, width)), ("bank", (width, width)),
        ("bias", (width,)), ("prototypes", (width, classes))]}
    if tie:
        values["prototypes"].fill(0)
    nodes = [h.make_node("Gather", ["a", "row"], ["x"]),
             h.make_node("Gather", ["offset", "sample"], ["y"]),
             h.make_node("Sub", ["x", "y"], ["diff"])]
    src = "diff"
    for name, bias in [("bank", ["bias"]), ("prototypes", [])]:
        dst = name + "_res"
        nodes += [h.make_node("Cast", [src], [name+"0"], to=T.FLOAT16),
                  h.make_node("Cast", [name+"0"], [name+"1"], to=T.FLOAT),
                  h.make_node("Gemm" if bias else op, [name+"1", name, *bias], [dst])]
        src = dst
    nodes += [h.make_node("ArgMax", [src], ["peak"], axis=1, keepdims=0),
              h.make_node("Cast", ["peak"], ["answer"], to=T.INT32)]
    port = lambda name: h.make_tensor_value_info(name, T.INT32, [1])
    graph = h.make_graph(nodes, "retrieval", [port("row"), port("sample")], [port("answer")],
                         [numpy_helper.from_array(x, k) for k, x in values.items()])
    source = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(source, full_check=True)
    trace = []
    address = 93
    for i in range(4):
        row = values["a"][address] - values["offset"][i]
        point = row @ values["bank"] + values["bias"]
        address = int((point @ values["prototypes"]).argmax())
        trace.append(address)
    return source, trace


class TangTarget(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def run_image(self, path, tokens, count, expected, verify_rtl=False):
        dump, cache = self.work / "dump", self.work / "kv"
        args = [str(count), *map(str, tokens)]
        proc = subprocess.run([SIM, PROFILE, path, "--dump", dump, "--dump-kv", cache, *args],
                              capture_output=True, text=True, check=True)
        self.assertEqual(proc.stdout.splitlines()[0], "tokens " + " ".join(map(str, expected)))
        if verify_rtl and os.environ.get("TANG_CORE"):
            subprocess.run([os.environ["TANG_CORE"], path / "flat", path / "ddr.bin",
                            "--check", dump, "--gaps", "113", *args], check=True, capture_output=True)
        return cache.read_bytes()


    def test_stateless_retrieval(self):
        for method in ("MatMul", "Gemm"):
            src, ref = retrieval(method, tie=method == "Gemm")
            out = self.work / method
            result = compile_onnx(src, config=CONFIG, work_dir=out)
            meta = json.loads(result.path.read_bytes())
            self.assertEqual(meta["provenance"]["pipeline"], "native-ir0-ir4")
            self.assertEqual(meta["native_manifest"]["ports"], {})
            self.assertEqual(meta["native_manifest"]["prefill"], 0)
            self.assertIsNone(meta["cycles"])
            self.assertTrue(all("schedule_span" in a for a in meta["attempts"]))
            self.assertNotIn("kv_vectors", json.loads((out / "program.json").read_bytes()))
            dump = self.work / "trace"
            args = [str(len(ref)), "93"]
            sim = subprocess.run([SIM, PROFILE, out, "--dump", dump, *args], capture_output=True,
                                 text=True, check=True)
            self.assertEqual(sim.stdout.splitlines()[0], "tokens " + " ".join(map(str, ref)))
            if os.environ.get("TANG_CORE"):
                subprocess.run([os.environ["TANG_CORE"], out / "flat", out / "ddr.bin",
                                "--check", dump, "--gaps", "81", *args], capture_output=True, check=True)

    def test_verified_ir4_only(self):
        import shutil
        def tool(name):
            return os.environ.get(name.upper().replace("-", "_")) or shutil.which(name) or name
        source = self.work / "source.onnx"
        onnx.save(retrieval()[0], source)
        def checked(argv, data=None):
            p = subprocess.run(argv, input=data, capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr[:600])
            return p.stdout
        ir = checked([tool("tspc-import"), "--format=onnx", "--expand-estimators", source])
        emit = [tool("tspc-sched"), "--machine=tang138k", "-", "--manifest", self.work / "plan",
                "-o", self.work / "data"]
        for level, flag in enumerate(["--tsp-semantics", "--tsp-structure", "--tsp-distribute",
                                      "--tsp-tile=approximate-f32-matmul=true", "--tsp-schedule"]):
            args = [tool("tspc-opt"), "--tspc-machine=tang138k", flag, "--mlir-print-op-on-diagnostic=false"]
            ir = checked(args + (["--emit-bytecode"] if level < 4 else []), ir)
            if level in (1, 3):
                early = subprocess.run(emit, input=ir, capture_output=True)
                self.assertNotEqual(early.returncode, 0)
                self.assertIn(b"IR-4" if level == 3 else b"physical", early.stderr)
                self.assertFalse((self.work / "data").exists())
        self.assertIn(b"level = 4", ir)
        self.assertIn(b"tsp_tile.window", ir)
        checked(emit, ir)
        plan = json.loads((self.work / "plan").read_bytes())
        self.assertEqual(plan["level"], 4)
        self.assertEqual(plan["revision"], 4)  # Four passes without optional rewrites.
        self.assertTrue(plan["launches"])
        damaged = ir.replace(b"prefix = 0", b"prefix = 1", 1)
        self.assertNotEqual(ir, damaged)
        invalid = subprocess.run(emit, input=damaged, capture_output=True)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn(b"inconsistent window", invalid.stderr)
        old = subprocess.run([*emit, "--tang-stream"], input=ir, capture_output=True)
        self.assertNotEqual(old.returncode, 0)

    def test_profile(self):
        self.assertEqual(PROFILE.read_bytes(), (ROOT / "opentsp-arch-spec/config/tang138k.json").read_bytes())
        target = machine.load("tang138k")
        self.assertEqual(hashlib.sha256(PROFILE.read_bytes()).hexdigest(), target.profile_sha256)
        self.assertEqual(target.external_io, "indexed-dma-v1")
        self.assertEqual((target.vlanes, target.slices_per_hemisphere), (32, 12))

    def test_native_step(self):
        out = self.work / "board"
        artifact = pipeline.compile_onnx(renamed(model()), work_dir=out, config=CONFIG)
        self.assertEqual((artifact.route, artifact.pipeline), ("indexed-dma-v1", "native-ir0-ir4"))
        self.assertEqual(artifact.identity, hashlib.sha256(artifact.path.read_bytes()).hexdigest())
        meta = json.loads(artifact.path.read_bytes())
        schedule = meta["native_manifest"]
        self.assertEqual((schedule["symbols"], schedule["positions"], len(schedule["ports"])), (4099, 64, 2))
        self.assertLess(schedule["prefill"], schedule["decode"])
        self.assertEqual(meta["provenance"]["pipeline"], "native-ir0-ir4")
        self.assertEqual(meta["plan"]["level"], 4)
        self.assertEqual(meta["plan"]["revision"], schedule["revision"])
        self.assertTrue(meta["plan"]["optimized"])
        self.assertEqual(meta["provenance"]["ir_sha256"], schedule["ir_sha256"])
        self.assertEqual([a["optimized"] for a in meta["attempts"]], [False, True])
        self.assertLess(meta["attempts"][1]["schedule_span"], meta["attempts"][0]["schedule_span"])
        self.assertEqual(len(meta["attempts"]), 2)
        self.assertTrue(all("reason" not in attempt for attempt in meta["attempts"]))
        for name, digest in meta["artifacts"].items():
            self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
        wire = (out / "image.bin").read_bytes()
        hdr = meta["image"]
        self.assertEqual((len(wire), checksum(wire)), (32*hdr["vectors"], hdr["checksum"]))
        for start, n, check in hdr["fixed"]:
            self.assertEqual(checksum(wire[start*32:(start+n)*32]), check)
        # Cross-check the wire layout against the existing FPGA linker
        # after compilation. It receives no input graph or schedule hints.
        verify = self.work / "independent"
        verify.mkdir()
        for name in ("program.json", "ddr.bin"):
            (verify / name).write_bytes((out / name).read_bytes())
        subprocess.run([sys.executable, ROOT / "opentsp-fpga/program/image.py", verify], check=True)
        self.assertEqual((verify / "image.bin").read_bytes(), wire)
        self.assertEqual(json.loads((verify / "image.json").read_bytes()), hdr)
        head = struct.unpack_from("<8I", wire, hdr["header"]*32)
        self.assertEqual(head[3:5], (64, 65535))
        stages = json.loads((out / "program.json").read_bytes())["stages"]
        beats = sum(stage["in"][0]["transfer"]["levels"][0][0] for key, stage in stages.items()
                    if key.startswith("contract"))
        self.assertEqual(beats, 129 * 8 * 64)
        data = self.run_image(out, [0], 1, [4098], verify_rtl=True)
        self.assertEqual(len(data), 2*64*256*2)
        self.assertTrue(any(data))
        data = self.run_image(out, [0, 0], 1, [31])
        raw = np.frombuffer(data, np.uint8)
        key = raw[:len(raw)//2].reshape(8, 64, 2, 32).transpose(0, 1, 3, 2)
        value = raw[len(raw)//2:].reshape(8, 2, 32, 2, 32).transpose(0, 1, 4, 2, 3)
        self.assertTrue(np.array_equal(key, value.reshape(key.shape)))
        self.assertFalse(key[:, 2:].any())
        self.assertFalse(np.array_equal(key[:, 0], key[:, 1]))
        self.run_image(out, [0]*64, 3, [4098])
        with self.assertRaises(CompilationError):
            pipeline.compile_onnx(model(), work_dir=out, config=CONFIG)
        self.assertEqual((out / "image.bin").read_bytes(), wire)

    def test_one_tile_state(self):
        # The middle trip count of the paired matrix walk is one.
        # Dropping it must retain the wait between consecutive pairs.
        out = self.work / "single"
        compile_onnx(model(65, 32), work_dir=out, config=CONFIG)
        self.run_image(out, [0, 0], 1, [31], verify_rtl=True)

    def test_first_feasible_and_prefill(self):
        cfg = DeploymentConfig(profile="tang138k", approximate_f32_matmul=True)
        out = self.work / "unoptimized"
        compile_onnx(model(65, 128), work_dir=out, config=cfg)
        self.run_image(out, [0], 1, [64])
        self.run_image(out, [0, 0], 1, [31])

    def test_cli(self):
        src, out = self.work / "step.onnx", self.work / "compiled"
        onnx.save(renamed(model(65)), src)
        args = [sys.executable, "-m", "tspc.tang", str(src), "-o", str(out)]
        denied = subprocess.run(args, capture_output=True, text=True)
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn("approximate_f32_matmul", denied.stderr)
        self.assertFalse(out.exists())
        args.append("--mxm32")
        compiled = subprocess.run(args, capture_output=True, text=True, check=True)
        manifest = (out / "lowering.json").read_bytes()
        self.assertIn(hashlib.sha256(manifest).hexdigest(), compiled.stdout)
        self.assertEqual(json.loads(manifest)["source"], hashlib.sha256(src.read_bytes()).hexdigest())
        self.run_image(out, [0, 0], 1, [31], verify_rtl=True)

    def test_reproducible_identity(self):
        source = model(65).SerializeToString()
        left = pipeline.compile_onnx(source, work_dir=self.work / "a", config=CONFIG)
        right = pipeline.compile_onnx(source, work_dir=self.work / "longer" / "b", config=CONFIG)
        a, b = (json.loads(r.path.read_bytes()) for r in (left, right))
        self.assertEqual(a["artifacts"], b["artifacts"])
        self.assertEqual(a["provenance"]["ir_sha256"], b["provenance"]["ir_sha256"])
        self.assertEqual(left.identity, right.identity)

    def test_different_compute(self):
        out = self.work / "modified"
        graph = model(65, 64)
        op = next(node for node in graph.graph.node if node.op_type == "Tanh")
        op.op_type = "Neg"
        artifact = compile_onnx(graph, work_dir=out, config=CONFIG, stop_index=64)
        ops = json.loads(artifact.path.read_bytes())["native_manifest"]["instructions"]
        self.assertEqual(ops["neg.f32"], 1)
        self.assertNotIn("tanh.f32", ops)
        self.run_image(out, [0], 3, [64])

    def test_reject(self):
        out = self.work / "bad"
        with self.assertRaisesRegex(CompilationError, "approximate_f32_matmul"):
            pipeline.compile_onnx(model(), work_dir=out, config=DeploymentConfig(profile="tang138k"))
        with self.assertRaises(CompilationError):
            compile_onnx(model(65), stop_index=65, work_dir=out, config=CONFIG)
        with self.assertRaises(CompilationError):
            compile_onnx(model(65), work_dir=out, config=DeploymentConfig(
                profile="tang138k", approximate_f32_matmul=True, state=(("absent", "unknown"),)))
        bad = model()
        for op in bad.graph.node:
            if op.op_type == "ArgMax":
                next(v for v in op.attribute if v.name == "select_last_index").i = 1
        with self.assertRaisesRegex(CompilationError, "ArgMax"):
            pipeline.compile_onnx(bad, work_dir=out, config=CONFIG)
        bad = model()
        next(n for n in bad.graph.node if n.op_type == "LessOrEqual").op_type = "Less"
        with self.assertRaises(CompilationError):
            pipeline.compile_onnx(bad, work_dir=out, config=CONFIG)
        self.assertFalse(out.exists())
        # Log is an ISA operation absent from the physical sequencer target.
        bad = model(65, 32)
        next(n for n in bad.graph.node if n.op_type == "Tanh").op_type = "Log"
        with self.assertRaisesRegex(CompilationError, "log"):
            compile_onnx(bad, work_dir=out, config=CONFIG)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
