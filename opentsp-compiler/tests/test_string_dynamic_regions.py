"""Positive E2E tests for native string Scan/Loop."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _stext(values):
    return np.asarray(values, dtype=object)


def _port(name, dims, elem=T.STRING):
    return h.make_tensor_value_info(name, elem, dims)


def _make_model(nodes, name, inputs, outputs, initializers=None, opset=18):
    graph = h.make_graph(nodes, name, inputs, outputs, initializers or [])
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=10)
    onnx.checker.check_model(m, full_check=True)
    return m


def _assert_str_exact(test, got, want, label):
    test.assertEqual(set(got.keys()), set(want.keys()), f"{label}: key mismatch")
    for k in want:
        a, w = got[k], want[k]
        test.assertEqual(a.shape, w.shape, f"{label}/{k}: shape mismatch {a.shape} != {w.shape}")
        if w.dtype == object:
            a_bytes = [x if isinstance(x, (bytes, bytearray)) else str(x).encode("utf-8") for x in a.flat]
            w_bytes = [x if isinstance(x, (bytes, bytearray)) else str(x).encode("utf-8") for x in w.flat]
            test.assertEqual(a_bytes, w_bytes, f"{label}/{k}: string bytes mismatch {a_bytes!r} != {w_bytes!r}")
        else:
            test.assertEqual((a.dtype, a.tobytes()), (w.dtype, w.tobytes()), f"{label}/{k}: bytes mismatch")


def _check_attempts(test, job, profile):
    bundle = json.loads(Path(job.path).read_text())
    atts = bundle.get("attempts", [])
    test.assertGreaterEqual(len(atts), 2, f"expected >=2 attempts ({profile}): {atts}")
    for att in atts:
        if isinstance(att, dict) and (att.get("verdict") or att.get("reason") or att.get("error")):
            test.fail(f"optimizer failure/fallback ({profile}): {att}")
    plans = [a.get("plan") for a in atts if isinstance(a, dict)]
    test.assertGreaterEqual(len(set(plans)), 2, f"expected distinct plan digests ({profile}): {plans}")
    winners = [a for a in atts if isinstance(a, dict) and a.get("plan") == job.plan]
    test.assertEqual(len(winners), 1, f"expected unique winner matching {job.plan} in {atts}")
    test.assertEqual(winners[0].get("binding"), bundle.get("binding"), f"winner binding mismatch: {winners[0]}")
    test.assertEqual(winners[0].get("cycles"), bundle.get("cycles"), f"winner cycles mismatch: {winners[0]}")


class StringRegionsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(str(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [], f"unraisables detected: {self._unraisables}")

    def _run(self, model, profile, optimize, input_shapes, feeds, oracle_fn, string_capacity=12, sequence_capacity=None):
        with tempfile.TemporaryDirectory() as td:
            kw = {"input_shapes": input_shapes, "string_capacity": string_capacity}
            if sequence_capacity is not None:
                kw["sequence_capacity"] = sequence_capacity
            job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=optimize), **kw)
            if optimize:
                _check_attempts(self, job, profile)
            with load(job) as handle:
                for idx, fd in enumerate(feeds):
                    got = handle.invoke(fd).outputs
                    want = oracle_fn(fd)
                    _assert_str_exact(self, got, want, f"{model.graph.name}/{profile}/opt={optimize}/#{idx}")

    def test_scan_string_static_reverse_edge_bytes(self):
        body = h.make_graph(
            [h.make_node("Identity", ["item"], ["sample"])],
            "body_s",
            [_port("item", (2,))],
            [_port("sample", (2,))],
        )
        model = _make_model(
            [h.make_node("Scan", ["x"], ["y"], num_scan_inputs=1, scan_output_directions=[1], body=body)],
            "scan_str_static_rev",
            [_port("x", (3, 2))],
            [_port("y", (3, 2))],
        )
        feeds = [
            {"x": _stext([["", "a\x00b"], ["caf\u00e9", "hi"], ["\u03bb", "z"]])},
        ]
        oracle = lambda fd: {"y": fd["x"][::-1].copy()}
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._run(model, profile, opt, {}, feeds, oracle, string_capacity=12)

    def test_scan_string_dynamic_leading_and_zero_trip(self):
        body = h.make_graph(
            [h.make_node("Identity", ["item"], ["sample"])],
            "body_sd",
            [_port("item", (1,))],
            [_port("sample", (1,))],
        )
        model = _make_model(
            [h.make_node("Scan", ["x"], ["y"], num_scan_inputs=1, body=body)],
            "scan_str_dyn_lead",
            [_port("x", ("n", 1))],
            [_port("y", ("n", 1))],
        )
        feeds = [
            {"x": np.empty((0, 1), dtype=object)},
            {"x": _stext([[""]])},
            {"x": _stext([["a\x00b"], ["\u00e9"]])},
            {"x": _stext([["hi"], [""], ["a\x00\u03bb"]])},
        ]
        oracle = lambda fd: {"y": fd["x"].copy()}
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._run(model, profile, opt, {"x": [(0, 3), 1]}, feeds, oracle, string_capacity=12)

    def test_scan_string_dynamic_non_leading_reverse_io(self):
        body = h.make_graph(
            [h.make_node("Identity", ["item"], ["sample"])],
            "body_snr",
            [_port("item", ("m",))],
            [_port("sample", ("m",))],
        )
        model = _make_model(
            [
                h.make_node(
                    "Scan", ["x"], ["y"],
                    num_scan_inputs=1,
                    scan_input_axes=[1],
                    scan_output_axes=[1],
                    scan_input_directions=[1],
                    scan_output_directions=[1],
                    body=body,
                )
            ],
            "scan_str_dyn_nonlead_rev",
            [_port("x", ("m", "n"))],
            [_port("y", ("m", "n"))],
        )
        feeds = [
            {"x": np.empty((2, 0), dtype=object)},
            {"x": np.empty((0, 2), dtype=object)},
            {"x": _stext([["a", "", "caf\u00e9"], ["x\x00y", "z", "\u03bb"]])},
        ]
        oracle = lambda fd: {"y": fd["x"].copy()}
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._run(model, profile, opt, {"x": [(0, 2), (0, 3)]}, feeds, oracle, string_capacity=12)

    def test_scan_string_carry_and_concat_varying_stride(self):
        body = h.make_graph(
            [
                h.make_node("StringConcat", ["carry", "item"], ["nc"]),
                h.make_node("Identity", ["nc"], ["sample"]),
            ],
            "body_scat",
            [_port("carry", (1,)), _port("item", (1,))],
            [_port("nc", (1,)), _port("sample", (1,))],
        )
        model = _make_model(
            [h.make_node("Scan", ["s", "x"], ["s2", "y"], num_scan_inputs=1, body=body)],
            "scan_str_concat_dyn",
            [_port("s", (1,)), _port("x", ("n", 1))],
            [_port("s2", (1,)), _port("y", ("n", 1))],
            opset=20,
        )
        feeds = [
            {"s": _stext(["p:"]), "x": np.empty((0, 1), dtype=object)},
            {"s": _stext(["k"]), "x": _stext([[""]])},
            {"s": _stext([""]), "x": _stext([["a"], ["\x00b"], ["\u00e9"]])},
        ]

        def oracle(fd):
            c = fd["s"][0]
            ys = []
            for i in range(fd["x"].shape[0]):
                c = c + fd["x"][i, 0]
                ys.append([c])
            y = _stext(ys) if ys else np.empty((0, 1), dtype=object)
            return {"s2": _stext([c]), "y": y}

        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._run(model, profile, opt, {"x": [(0, 3), 1]}, feeds, oracle, string_capacity=12)

    def test_loop_string_sample_and_zero_trip(self):
        body = h.make_graph(
            [
                h.make_node("Identity", ["c"], ["again"]),
                h.make_node("Identity", ["carry"], ["new"]),
                h.make_node("Identity", ["carry"], ["sample"]),
            ],
            "body_ls",
            [_port("idx", (), T.INT64), _port("c", (), T.BOOL), _port("carry", (2,))],
            [_port("again", (), T.BOOL), _port("new", (2,)), _port("sample", (2,))],
        )
        model = _make_model(
            [h.make_node("Loop", ["M", "flag", "s"], ["s2", "y"], body=body)],
            "loop_str_sample",
            [_port("M", (), T.INT64), _port("flag", (), T.BOOL), _port("s", (2,))],
            [_port("s2", (2,)), _port("y", ("t", 2))],
        )
        feeds = [
            {"M": np.array(0, np.int64), "flag": np.array(True), "s": _stext(["", "a\x00b"])},
            {"M": np.array(2, np.int64), "flag": np.array(False), "s": _stext(["caf\u00e9", "x"])},
            {"M": np.array(2, np.int64), "flag": np.array(True), "s": _stext(["a\x00b", "\u03bb"])},
        ]

        def oracle(fd):
            t = int(fd["M"]) if bool(fd["flag"]) else 0
            s = fd["s"]
            y = np.stack([s.copy() for _ in range(t)], axis=0) if t else np.empty((0, 2), dtype=object)
            return {"s2": s.copy(), "y": y}

        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    self._run(model, profile, opt, {}, feeds, oracle, string_capacity=12, sequence_capacity=2)


if __name__ == "__main__":
    unittest.main()
