"""Every check of a native bundle at admission refuses the change that it is there for.

Each case changes one part of a real bundle and seals the bundle again, so that the seal does not hide the check.
"""

import copy
import inspect
import re
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from tspc import _deployment_contract
from tspc.contracts import DeploymentConfig, build_seal, decode, digest
from tspc.deployment import ISSDriver, _validate
from tspc.pipeline import compile_onnx, compile_stablehlo


def model(nodes, inputs, outputs, weights=()):
    def ports(items):
        return [h.make_tensor_value_info(name, T.FLOAT, shape) for name, shape in items.items()]

    graph = h.make_graph([h.make_node(op, i.split(), o.split(), **a) for op, i, o, a in nodes], "g", ports(inputs),
                         ports(outputs), [nh.from_array(v, k) for k, v in weights])
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)


def build(kind, folder):
    config = DeploymentConfig(ranks=2, stages=2) if kind == "system" else DeploymentConfig()
    chain = [("Add", "x x", "a", {}), ("Mul", "a x", "y", {})]
    if kind == "weights":
        text = ("func.func @main(%x: tensor<4xf32>, %w: tensor<4xf32> {opentsp.role = \"weight\", opentsp.name = \"w\"})"
                " -> tensor<4xf32> { %0 = stablehlo.add %x, %w : tensor<4xf32> return %0 : tensor<4xf32> }")
        return compile_stablehlo(text, weights={"w": np.ones(4, np.float32)}, work_dir=folder, config=config)
    if kind == "fx_state_alias":
        import torch
        from tspc.pipeline import compile_fx

        def step(x, w):
            w.add_(x)
            return w * 2.0

        return compile_fx(
            step,
            [("x", [1], "f32", "runtime"), ("a.b", [1], "f32", "weight")],
            (torch.tensor([1.0], dtype=torch.float32), torch.tensor([0.0], dtype=torch.float32)),
            weights={"a.b": np.array([5.0], np.float32)},
            work_dir=folder,
            config=config,
        )
    if kind == "state":
        config = DeploymentConfig(state=(("s", "n"),))
        graph = model([("Add", "s x", "n", {}), ("Mul", "n x", "y", {})], {"s": [4], "x": [4]}, {"y": [4], "n": [4]})
    elif kind == "state_opt":
        config = DeploymentConfig(state=(("s", "n"),))
        opt = onnx.ValueInfoProto()
        opt.name = "yo"
        tt = opt.type.optional_type.elem_type.tensor_type
        tt.elem_type = T.FLOAT
        tt.shape.dim.add().dim_value = 4
        graph = h.make_graph(
            [h.make_node("Add", ["s", "x"], ["n"]), h.make_node("Mul", ["n", "x"], ["y"]), h.make_node("Optional", ["y"], ["yo"])],
            "g",
            [h.make_tensor_value_info("s", T.FLOAT, [4]), h.make_tensor_value_info("x", T.FLOAT, [4])],
            [opt, h.make_tensor_value_info("n", T.FLOAT, [4])],
        )
        return compile_onnx(h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10), work_dir=folder, config=config)
    elif kind == "images":
        graph = model([("Softmax", "x", "y", {})], {"x": [8, 32]}, {"y": [8, 32]})
    elif kind == "stream":
        rows = 6000
        graph = model([("Add", "x z", "y", {})], {"x": [rows, 16], "z": [rows, 16]}, {"y": [rows, 16]})
    elif kind == "capped_images":
        config = DeploymentConfig(image_limit=1, sram_words=4)
        graph = h.make_graph(
            [h.make_node("Add", ["a", "b"], ["t"]), h.make_node("Sub", ["t", "c"], ["y"])],
            "g",
            [h.make_tensor_value_info(n, T.INT32, [16]) for n in ("a", "b", "c")],
            [h.make_tensor_value_info("y", T.INT32, [16])],
        )
        return compile_onnx(h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10), work_dir=folder, config=config)
    elif kind == "nested_stream":
        config = DeploymentConfig(image_limit=1, sram_words=4)
        nodes, ins, outs = [], [], []
        for j in range(5):
            nodes.extend([h.make_node("Add", [f"a{j}", f"b{j}"], [f"t{j}"]), h.make_node("Sub", [f"t{j}", f"d{j}"], [f"y{j}"])])
            ins.extend([h.make_tensor_value_info(f"{k}{j}", T.INT32, [16]) for k in ("a", "b", "d")])
            outs.append(h.make_tensor_value_info(f"y{j}", T.INT32, [16]))
        return compile_onnx(
            h.make_model(h.make_graph(nodes, "g", ins, outs), opset_imports=[h.make_opsetid("", 21)], ir_version=10),
            work_dir=folder,
            config=config,
        )
    else:
        graph = model(chain, {"x": [4]}, {"y": [4]})
    return compile_onnx(graph, work_dir=folder, config=config)


def both(change):
    """Change the vector ABI and each copy of it."""
    def apply(doc):
        change(doc["vector_abi"])
        change(doc["native_manifest"]["vector_abi"])
        if doc.get("system"):
            change(doc["system"]["vector_abi"])
    return apply


def put(*path):
    """Put the last item of `path` at the place that the others name."""
    *path, value = path

    def apply(doc):
        for key in path[:-1]:
            doc = doc[key]
        doc[path[-1]] = value(doc[path[-1]]) if callable(value) else value
    return apply


def several(*changes):
    def apply(doc):
        for change in changes:
            change(doc)
    return apply


def last_results(value):
    """The results of an image sequence are those of its last image."""
    return several(put("native_manifest", "results", value), put("native_manifest", "images", -1, "results", value))


def _drop_last_object(doc):
    import base64

    doc["objects"] = doc["objects"][:-1]
    doc["object_digests"] = doc["object_digests"][:-1]
    doc["assembly"] = doc["assembly"][:-1]
    doc["image_bytes"] = sum(len(base64.b64decode(o)) for o in doc["objects"])


def _drop_last_launch(doc):
    import base64

    removed = len(doc["native_manifest"]["launches"][-1]["images"])
    doc["native_manifest"]["launches"] = doc["native_manifest"]["launches"][:-1]
    doc["objects"] = doc["objects"][:-removed]
    doc["object_digests"] = doc["object_digests"][:-removed]
    doc["assembly"] = doc["assembly"][:-removed]
    doc["image_bytes"] = sum(len(base64.b64decode(o)) for o in doc["objects"])


# (bundle, reason of the refusal, change)
CASES = [
    ("state", "state declaration", put("outputs", 1, "shape", [5])),
    ("single", "empty deployment", put("image_bytes", 0)),
    ("single", "missing native IR-0..IR-4 provenance", put("provenance", "tools", lambda v: v[:2])),
    ("single", "missing native IR-0..IR-4 provenance", put("provenance", "compiler", "0" * 64)),
    ("single", "native manifest or vector_abi mismatch", put("native_manifest", "ir_sha256", "1" * 64)),
    ("single", "native manifest or vector_abi mismatch", put("vector_abi", "lanes", 8)),
    ("single", "native input ports differ from vector_abi", put("inputs", 0, "name", "other")),
    ("weights", "plan input_aliases without top-level input_aliases", put("plan", "input_aliases", [["x", "y"]])),
    ("weights", "invalid native input_aliases", put("input_aliases", {"x": "x"})),
    ("weights", "native input_aliases differ from authenticated plan", several(put("input_aliases", {"x": "y"}), put("plan", "input_aliases", []))),
    ("weights", "native input_aliases may only rename non-state data inputs", several(put("input_aliases", {"missing_src": "z"}), put("plan", "input_aliases", [["missing_src", "z"]]))),
    ("weights", "plan state_aliases without top-level state_aliases", put("plan", "state_aliases", [["__tspc_weight_1", "a.b"]])),
    ("fx_state_alias", "plan state_aliases without top-level state_aliases", lambda doc: doc.pop("state_aliases")),
    ("fx_state_alias", "invalid native state_aliases", put("state_aliases", {"__tspc_weight_1": "__tspc_weight_1"})),
    ("fx_state_alias", "invalid native state_aliases", put("state_aliases", {})),
    ("fx_state_alias", "invalid native state_aliases", put("state_aliases", {"__tspc_weight_1": ""})),
    ("fx_state_alias", "native state_aliases differ from authenticated plan", put("plan", "state_aliases", [])),
    ("fx_state_alias", "native state_aliases differ from authenticated plan", lambda doc: doc["plan"].pop("state_aliases")),
    ("fx_state_alias", "native state_aliases may only rename declared mutated weight state inputs", several(put("state_aliases", {"x": "a.b"}), put("plan", "state_aliases", [["x", "a.b"]]))),
    ("fx_state_alias", "native state_aliases may only rename declared mutated weight state inputs", several(put("state_aliases", {"missing_src": "z"}), put("plan", "state_aliases", [["missing_src", "z"]]))),
    ("fx_state_alias", "native state_aliases require sealed initial defaults", several(lambda doc: doc.pop("defaults"), lambda doc: doc["plan"].pop("defaults_digest"))),
    ("fx_state_alias", "native state_aliases require sealed initial defaults", lambda doc: doc["plan"].pop("defaults_digest")),
    ("single", "native output arity differs from vector_abi", put("outputs", lambda v: [*v, dict(v[0], name="z")])),
    ("single", "native output ports differ from vector_abi", put("outputs", 0, "dtype", "int32")),
    ("state", "state ports differ from vector_abi", both(put("input_types", 0, "role", "data"))),
    ("state", "state ports differ from vector_abi", both(put("output_types", 1, "role", "data"))),
    ("state_opt", "state role on nested output slot", both(put("output_types", 1, "role", "state"))),
    ("state", "state without a fixed home", both(put("state", []))),
    ("weights", "native plan mismatch", put("plan", "stages", 2)),
    ("nested_stream", "plan image_limit differs from config", put("plan", "image_limit", 2)),
    ("nested_stream", "plan sram_words differs from config", put("plan", "sram_words", 8)),
    ("capped_images", "image-sequence image_limit differs from config", put("native_manifest", "image_limit", 2)),
    ("nested_stream", "stream image_limit differs from config", put("native_manifest", "image_limit", 2)),
    ("single", "lane mismatch", put("layout", "width", 8)),
    ("single", "lane mismatch", put("layout", "packed", False)),
    ("single", "object size", put("image_bytes", lambda n: n + 1)),
    ("single", "missing or mismatched object digests", put("object_digests", lambda v: ["1" * 64 for _ in v])),
    ("single", "invalid assembly digests", put("assembly", lambda v: v[1:])),
    ("system", "system rank or abi mismatch", put("system", "vector_abi", "version", 9)),
    ("system", "native transfers mismatch", put("system", "plane_hops", lambda n: n + 1)),
    ("system", "source port", put("system", "chip", 0, "args", 0, "index", 99)),
    ("system", "native system result arity", put("system", "results", lambda v: v[1:])),
    ("system", "result chip", put("system", "results", 0, "chip", 2)),
    ("system", "receive endpoint", put("cycles", 1)),
    ("system", "fifo bound", several(put("system", "link_dispatch", None), put("peak_fifo", 10**6))),
    ("images", "unexpected single-chip receives", put("receives", [[0, 1, 0]])),
    ("images", "image-sequence result arity", last_results(lambda v: v[1:])),
    ("stream", "invalid stream-sequence manifest", put("native_manifest", "machine", "sha256", "1" * 64)),
    ("nested_stream", "invalid stream-sequence image_limit", put("native_manifest", "image_limit", 0)),
    ("nested_stream", "invalid stream launch metadata", put("native_manifest", "launches", 0, "ordinal", 9)),
    ("stream", "stream arg index", put("native_manifest", "launches", 0, "arg_indices", 0, -1)),
    ("stream", "stream result index", put("native_manifest", "launches", 0, "result_indices", 0, 10**6)),
    ("nested_stream", "duplicate stream result index", put("native_manifest", "launches", 1, "result_indices", [0])),
    ("nested_stream", "invalid nested stream image-sequence", several(lambda doc: doc["config"].pop("image_limit"), lambda doc: doc["plan"].pop("image_limit"), lambda doc: doc["native_manifest"].pop("image_limit"))),
    ("nested_stream", "invalid nested stream image-sequence", put("native_manifest", "launches", 0, "image_limit", 2)),
    ("nested_stream", "invalid nested stream image-sequence", put("native_manifest", "launches", 0, "demand_args", True)),
    ("nested_stream", "invalid nested stream image-sequence", put("native_manifest", "launches", 0, "vector_abi", "lanes", 8)),
    ("nested_stream", "nested stream image exceeds cap", several(put("config", "image_limit", 2), put("plan", "image_limit", 2), put("native_manifest", "image_limit", 2), put("native_manifest", "launches", 0, "image_limit", 2), put("native_manifest", "launches", 1, "image_limit", 2), put("native_manifest", "launches", 2, "image_limit", 2), put("native_manifest", "launches", 3, "image_limit", 2), put("native_manifest", "launches", 4, "image_limit", 2), put("native_manifest", "launches", 0, "op_indices", [0]))),
    ("nested_stream", "stream launch exceeds image_limit", put("native_manifest", "launches", 0, "format", "single")),
    ("nested_stream", "stream frame object count mismatch", _drop_last_object),
    ("nested_stream", "incomplete stream result coverage", _drop_last_launch),
    ("single", "single-chip native image mismatch", put("receives", [[0, 1, 0]])),
    ("single", "native arg arity", put("native_manifest", "args", lambda v: v[1:])),
    ("single", "native arg index order", put("native_manifest", "args", 0, "index", 1)),
    ("single", "native result arity", put("native_manifest", "results", lambda v: v[1:])),
    ("single", "invalid device home", put("native_manifest", "results", 0, "slices", 0, 10**4)),
    ("images", "image endpoint mismatch", put("native_manifest", "results", lambda v: v[1:])),
    ("images", "invalid device home", last_results(lambda v: [dict(v[0], addr=10**6), *v[1:]])),
    ("stream", "invalid device home", put("native_manifest", "launches", 0, "args", 0, "home", "addr", -1)),
    ("system", "invalid device home", put("system", "results", 0, "home", "addr", 10**6)),
    ("single", "port homes differ from the compiled ports", put("native_manifest", "results", 0, "addr", lambda n: n ^ 1)),
    ("nested_stream", "plan image_limit differs from config", put("plan", "image_limit", True)),
    ("nested_stream", "plan image_limit differs from config", put("plan", "image_limit", 1.0)),
    ("nested_stream", "plan sram_words differs from config", put("plan", "sram_words", True)),
    ("capped_images", "image-sequence image_limit differs from config", put("native_manifest", "machine", "sha256", "0" * 64)),
    ("capped_images", "image-sequence image_limit differs from config", put("native_manifest", "images", -1, "end_op", 3)),
    ("nested_stream", "invalid nested stream image-sequence", put("native_manifest", "launches", 0, "image_limit", True)),
    ("nested_stream", "invalid stream launch metadata", put("native_manifest", "launches", 0, "op_indices", [-1, -1])),
    ("stream", "duplicate stream result index", several(put("native_manifest", "launches", 0, "result_indices", lambda v: [v[0], v[0]]), put("native_manifest", "launches", 0, "results", lambda v: [v[0], dict(v[0])]))),
    ("stream", "stream arg index", put("native_manifest", "launches", 0, "args", 0, "index", 1)),
    ("stream", "stream launch exceeds image_limit", put("native_manifest", "launches", 0, "format", "bogus")),
]


class NativeAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = {}
        with tempfile.TemporaryDirectory() as folder:
            for kind in dict.fromkeys(kind for kind, _, _ in CASES):
                with open(build(kind, folder).path, "rb") as f:
                    cls.records[kind] = decode(f.read())

    def admit(self, record):
        config = record["config"]
        record["plan"]["config"] = digest(config)
        record["provenance"]["build"] = build_seal(record)
        _validate(record, ISSDriver(config["profile"], config["ranks"]).describe())

    def test_unchanged_bundles(self):
        formats = {kind: (r["native_manifest"].get("format"), len(r["objects"]) > 1) for kind, r in self.records.items()}
        self.assertEqual(formats["images"], ("opentsp.image-sequence.v1", True))
        self.assertEqual(formats["stream"], ("opentsp.stream-sequence.v1", True))
        self.assertEqual(formats["system"], ("opentsp.system.v1", True))
        for record in self.records.values():
            self.admit(copy.deepcopy(record))

    def test_each_change_is_refused(self):
        for kind, reason, change in CASES:
            with self.subTest(kind, reason=reason):
                record = copy.deepcopy(self.records[kind])
                change(record)
                with self.assertRaises(ValueError) as caught:
                    self.admit(record)
                self.assertEqual(str(caught.exception), reason)

    def test_every_check_has_a_case(self):
        source = inspect.getsource(_deployment_contract._validate_native)
        calls = source.count("require(")
        reasons = re.findall(r'"([^"]+)"\s*,?\s*\)\n', source)
        reasons = [r for r in reasons if " " in r]
        self.assertEqual(len(reasons), calls)
        self.assertEqual(set(reasons) - {reason for _, reason, _ in CASES}, set())


class ImageTransfersAndAdmissionOfflineTests(unittest.TestCase):
    """Pure-CPU tests for `iss.image_transfers` and `_validate_native` checks (no native tools/ELFs)."""

    def _mini_image_seq(self, *, end_op=1, machine_sha=None, arg_kind="arg", omit_arg=False,
                        arg_home_none=False, addr=128, ordinal=0, image_limit=1, demand_args=False):
        from tspc import machine

        target = machine.load("mini")
        vl = target.vlanes
        zero_hex = "00" * vl
        home_in = None if arg_home_none else {"slices": [0, 1], "addr": addr, "dtype": "i32"}
        home_out = {"slices": [0, 1], "addr": min(addr + 1, target.words - 1), "dtype": "i32"}
        arg_entry = {"index": 0, "home": None if home_in is None else dict(home_in)}
        preload = []
        if home_in is not None and not omit_arg:
            if arg_kind == "arg":
                preload.append({"kind": "arg", "index": 0, "home": dict(home_in)})
            elif arg_kind == "dup_arg":
                preload.append({"kind": "arg", "index": 0, "home": dict(home_in)})
                preload.append({"kind": "arg", "index": 0, "home": dict(home_in)})
            else:
                preload.append({"kind": "bytes", "home": dict(home_in), "planes": [zero_hex, zero_hex]})
        return target, {
            "format": "opentsp.image-sequence.v1",
            "demand_args": demand_args,
            "image_limit": image_limit,
            "machine": {"profile": "mini", "sha256": machine_sha or target.sha256},
            "vector_abi": {"lanes": vl},
            "args": [] if demand_args else [dict(arg_entry)],
            "results": [dict(home_out)],
            "images": [
                {
                    "ordinal": ordinal,
                    "begin_op": 0,
                    "end_op": end_op,
                    "live_in": [],
                    "live_out": [],
                    "args": [dict(arg_entry)],
                    "results": [dict(home_out)],
                    "text_words": [],
                    "preload": preload,
                }
            ],
        }

    def test_image_transfers_accepts_valid_and_unused_none_arg(self):
        from tspc import iss

        for kw in ({}, {"demand_args": True}, {"arg_home_none": True}):
            with self.subTest(kw=kw):
                target, man = self._mini_image_seq(**kw)
                self.assertEqual(len(iss.image_transfers(man, "mini", 1, max_words=target.words)), 1)

    def test_image_transfers_rejects_arg_clobber_omission_bool_and_sram_overflow(self):
        from tspc import iss

        for label, kw in (
            ("arg_replaced_by_bytes", {"arg_kind": "bytes"}),
            ("arg_preload_omitted", {"omit_arg": True}),
            ("dup_arg_preload", {"arg_kind": "dup_arg"}),
            ("bool_ordinal", {"ordinal": False}),
            ("addr_overflow", {"addr": 10**6}),
        ):
            with self.subTest(case=label):
                target, man = self._mini_image_seq(**kw)
                with self.assertRaises(ValueError):
                    iss.image_transfers(man, "mini", 1, max_words=target.words)

    def test_validate_native_stream_and_plan_type_guards(self):
        import base64
        from hashlib import sha256
        from tspc import machine

        target = machine.load("mini")
        vl = target.vlanes
        raw = b"\x00"
        obj_b64 = base64.b64encode(raw).decode()
        obj_sha = sha256(raw).hexdigest()
        home_in = {"slices": [0, 1], "addr": 128, "dtype": "i32"}
        home_out = {"slices": [0, 1], "addr": 129, "dtype": "i32"}
        abi = {
            "version": 1,
            "rank": 0,
            "lanes": vl,
            "inputs": [[0, 0, vl]],
            "outputs": [[0, 0, vl]],
            "input_types": [{"name": "x", "dtype": "i32", "shape": [vl], "role": "data"}],
            "output_types": [{"name": "y", "dtype": "i32", "shape": [vl], "role": "data"}],
        }
        cfg = DeploymentConfig(profile="mini", image_limit=1, sram_words=4)
        base = {
            "version": 2,
            "route": "static",
            "source": "a" * 64,
            "profile": "mini",
            "machine": target.sha256,
            "inputs": [{"name": "x", "dtype": "int32", "shape": [vl]}],
            "outputs": [{"name": "y", "dtype": "int32", "shape": [vl]}],
            "layout": {"width": vl, "packed": True},
            "objects": [obj_b64],
            "image_bytes": len(raw),
            "object_digests": [obj_sha],
            "assembly": ["b" * 64],
            "receives": [],
            "cycles": 10,
            "provenance": {
                "pipeline": "native-ir0-ir4",
                "ir_sha256": "c" * 64,
                "tools": ["d" * 64] * 4,
                "compiler": "e" * 64,
                "build": "f" * 64,
            },
            "plan": {
                "kind": "native-ir0-ir4",
                "source": "a" * 64,
                "config": digest(cfg),
                "ranks": 1,
                "stages": 1,
                "image_limit": 1,
                "sram_words": 4,
            },
            "vector_abi": copy.deepcopy(abi),
            "native_manifest": {
                "format": "opentsp.stream-sequence.v1",
                "ir_sha256": "c" * 64,
                "image_limit": 1,
                "machine": {"profile": "mini", "sha256": target.sha256},
                "vector_abi": copy.deepcopy(abi),
                "launches": [
                    {
                        "ordinal": 0,
                        "arg_indices": [0],
                        "op_indices": [0],
                        "result_indices": [0],
                        "args": [{"index": 0, "home": dict(home_in)}],
                        "results": [dict(home_out)],
                    }
                ],
            },
        }
        # Note: _validate_native checks port_binding at the end, so valid structural cases advance to that check.
        # Mutating each guarded field must fail with its exact expected reason instead.
        negatives = (
            ("plan image_limit differs from config", put("plan", "image_limit", True)),
            ("plan image_limit differs from config", put("plan", "image_limit", 1.0)),
            ("plan sram_words differs from config", put("plan", "sram_words", True)),
            ("invalid stream launch metadata", put("native_manifest", "launches", 0, "ordinal", False)),
            ("invalid stream launch metadata", put("native_manifest", "launches", 0, "op_indices", [-1, -1])),
            ("stream arg index", put("native_manifest", "launches", 0, "args", 0, "index", 1)),
            ("duplicate stream result index", several(put("native_manifest", "launches", 0, "result_indices", [0, 0]), put("native_manifest", "launches", 0, "results", [dict(home_out), dict(home_out)]))),
            ("stream launch exceeds image_limit", put("native_manifest", "launches", 0, "format", "bogus")),
        )
        for reason, mutate in negatives:
            with self.subTest(reason=reason):
                doc = copy.deepcopy(base)
                mutate(doc)
                with self.assertRaises(ValueError) as caught:
                    _deployment_contract._validate_native(doc, cfg, target)
                self.assertEqual(str(caught.exception), reason)

        # Positive control: absent format on flat launch passes all stream guards (reaches port_binding).
        from tspc import _native_abi
        valid = copy.deepcopy(base)
        valid["port_binding"] = _native_abi.bind_ports(
            abi, valid["native_manifest"], valid["inputs"], valid["outputs"]
        )
        _deployment_contract._validate_native(valid, cfg, target)


if __name__ == "__main__":
    unittest.main()
