"""Regression tests for canonical collective reduction/tree defaults and strict proof rejection."""

import copy
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from tspc import machine
from tspc._collective_proof import verify_collective_participation
from tspc.contracts import CompilationError, build_seal, canonical, decode, digest
from tspc.contracts import DeploymentConfig as Config
from tspc.deployment import AdmissionError, load
from tspc.pipeline import compile_onnx


def _v(name, shape=(2, 3), dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, list(shape))


def _collective_model(op, ins, outs, extra_attrs, out_names, *, ranks=(1, 0), shape=(2, 3)):
    nodes = [
        h.make_node("Mul", ["x", "x"], ["xx"]),
        h.make_node("Add", ["y", "y"], ["yy"]),
        h.make_node(op, ins, outs, domain="org.opentsp", ranks=list(ranks), **extra_attrs),
        h.make_node("Add", [outs[0], "x"], ["total"]),
    ]
    return h.make_model(
        h.make_graph(
            nodes,
            "coll",
            [_v("x", shape), _v("y", shape)],
            [_v(name, shape) for name in out_names],
        ),
        opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
    )


def _refresh_collective_mirrors(doc):
    out = copy.deepcopy(doc)
    sm = out.get("system") or {}
    if "collective_participation" in sm and sm["collective_participation"] is not None:
        new_dig = digest(sm["collective_participation"])
        for container_key in ("native_manifest", "plan"):
            container = out.get(container_key)
            if isinstance(container, dict) and "collective_digest" in container:
                container["collective_digest"] = new_dig
                if "collective_ops" in sm:
                    container["collective_ops"] = sm["collective_ops"]
    return out


def _resealed_dep(dep_like, doc, out_path):
    resealed = _refresh_collective_mirrors(doc)
    resealed["provenance"]["build"] = build_seal(resealed)
    payload = canonical(resealed)
    out_path.write_bytes(payload)
    return replace(dep_like, path=out_path, identity=sha256(payload).hexdigest())


def _raw_tampered_dep(dep_like, doc, out_path):
    payload = canonical(doc)
    out_path.write_bytes(payload)
    return replace(dep_like, path=out_path)


class CollectiveDefaultsAndProofTests(unittest.TestCase):
    def _assert_bytes(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def _assert_comp_err(self, fn, *, verdict, phase, reason):
        with self.assertRaises(CompilationError) as ctx:
            fn()
        exc = ctx.exception
        self.assertEqual(exc.verdict, verdict)
        self.assertEqual(exc.phase, phase)
        self.assertEqual(exc.reason, reason)

    def _verify_pristine_and_receives(self, doc, res, target, expected_ranks):
        self.assertIsInstance(doc["receives"], list)
        self.assertEqual(
            Counter(tuple(r) for r in doc["receives"]),
            Counter(tuple(r) for r in res.receives),
        )
        vlanes = target.vlanes
        skew = int(target.c2c.get("send_skew", 0))
        productive = verify_collective_participation(
            doc["system"],
            len(doc["binding"]),
            doc["receives"],
            doc=doc,
            vlanes=vlanes,
            send_skew=skew,
        )
        self.assertEqual(productive, expected_ranks)
        return vlanes, skew

    def test_defaults_explicit_equivalence_and_field_specific_rejections(self):
        # Non-accidental inputs where operand order and values distinguish arithmetic operations.
        x = np.array([[1.25, -2.5, 3.75], [0.5, -1.125, 4.0]], dtype=np.float32)
        y = np.array([[-3.25, 1.5, -0.75], [2.25, 0.125, -5.5]], dtype=np.float32)
        xx = x * x
        yy = y + y
        sum_xy = xx + yy
        max_xy = np.maximum(xx, yy)

        for profile in ("mini", "ref"):
            target = machine.load(profile)
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cases = (
                    ("AllReduce", {}, ["xx", "yy"], ["c0", "c1"], [sum_xy, sum_xy], "add", "balanced"),
                    ("AllReduce", {"kind": "add", "tree": "balanced"}, ["xx", "yy"], ["c0", "c1"], [sum_xy, sum_xy], "add", "balanced"),
                    ("AllReduce", {"tree": "linear"}, ["xx", "yy"], ["c0", "c1"], [sum_xy, sum_xy], "add", "linear"),
                    ("AllReduce", {"kind": "max"}, ["xx", "yy"], ["c0", "c1"], [max_xy, max_xy], "max", "balanced"),
                    ("AllReduce", {"kind": "max", "tree": "linear"}, ["xx", "yy"], ["c0", "c1"], [max_xy, max_xy], "max", "linear"),
                    ("ReduceScatter", {"counts": [1, 0]}, ["xx", "yy"], ["c0"], [sum_xy], "add", "balanced"),
                    ("ReduceScatter", {"counts": [1, 0], "kind": "max", "tree": "linear"}, ["xx", "yy"], ["c0"], [max_xy], "max", "linear"),
                    ("AllGather", {"vectors": 2, "counts": [1, 1]}, ["xx", "yy"], ["c0", "c1", "c2", "c3"], [xx, yy, xx, yy], None, None),
                    ("AllToAll", {}, ["xx", "yy", "yy", "xx"], ["c0", "c1", "c2", "c3"], [xx, yy, yy, xx], None, None),
                )
                omitted_ar_bytes = None
                explicit_ar_bytes = None
                for idx, (op, extras, ins, outs, expected, exp_red, exp_tree) in enumerate(cases):
                    with self.subTest(profile=profile, op=op, extras=tuple(sorted(extras.items()))):
                        m = _collective_model(op, ins, outs, extras, outs + ["total"])
                        dep = compile_onnx(
                            m,
                            work_dir=root / f"{profile}_{idx}_{op}",
                            config=Config(profile=profile, ranks=2, binding=(1, 0), owners=(1, 0, 1, 1)),
                        )
                        doc = decode(dep.path.read_bytes())
                        with load(dep) as handle:
                            res = handle.invoke({"x": x, "y": y})
                            for name, ref in zip(outs, expected, strict=True):
                                self._assert_bytes(res.outputs[name], ref)
                            self._assert_bytes(res.outputs["total"], expected[0] + x)

                        vlanes, skew = self._verify_pristine_and_receives(doc, res, target, {0, 1})
                        cp = doc["system"]["collective_participation"]
                        self.assertEqual(len(cp), 1)

                        if op == "AllReduce" and extras == {}:
                            omitted_ar_bytes = {name: res.outputs[name].tobytes() for name in outs + ["total"]}
                        if op == "AllReduce" and extras == {"kind": "add", "tree": "balanced"}:
                            explicit_ar_bytes = {name: res.outputs[name].tobytes() for name in outs + ["total"]}

                        if op in ("AllReduce", "ReduceScatter"):
                            self.assertEqual(cp[0]["reduction"], exp_red)
                            self.assertEqual(cp[0]["tree"], exp_tree)

                            bad_red = "max" if exp_red == "add" else "add"
                            bad_tree = "linear" if exp_tree == "balanced" else "balanced"

                            # Semantic verifier rejects with refreshed collective digest mirrors.
                            for field, bad_val, exp_val in (
                                ("reduction", bad_red, exp_red),
                                ("tree", bad_tree, exp_tree),
                            ):
                                bad = copy.deepcopy(doc)
                                bad["system"]["collective_participation"][0][field] = bad_val
                                bad = _refresh_collective_mirrors(bad)
                                self._assert_comp_err(
                                    lambda b=bad: verify_collective_participation(
                                        b["system"], 2, b["receives"], doc=b, vlanes=vlanes, send_skew=skew
                                    ),
                                    verdict="InvariantViolation",
                                    phase="collective",
                                    reason=f"collective 0 {field} {bad_val!r} != program {exp_val!r}",
                                )

                            # Explicit kind=None or tree=None in program must fail closed (never default).
                            for attr_key, cp_field, cp_val in (
                                ("kind", "reduction", exp_red),
                                ("tree", "tree", exp_tree),
                            ):
                                if attr_key in extras:
                                    continue
                                bad_prog = copy.deepcopy(doc)
                                for node in bad_prog["program"]["nodes"]:
                                    if node["kind"] in ("all_reduce", "reduce_scatter"):
                                        node["attrs"] = list(node["attrs"]) + [[attr_key, None]]
                                self._assert_comp_err(
                                    lambda b=bad_prog: verify_collective_participation(
                                        b["system"], 2, b["receives"], doc=b, vlanes=vlanes, send_skew=skew
                                    ),
                                    verdict="InvariantViolation",
                                    phase="collective",
                                    reason=f"collective 0 {cp_field} {cp_val!r} != program None",
                                )

                            # Public load() negative controls (separate original-seal vs resealed).
                            if op == "AllReduce" and extras == {}:
                                raw_bad = copy.deepcopy(doc)
                                raw_bad["system"]["collective_participation"][0]["reduction"] = "max"
                                orig_dep = _raw_tampered_dep(dep, raw_bad, root / f"{profile}_orig_seal_bad.json")
                                with self.assertRaises(AdmissionError) as orig_ctx:
                                    load(orig_dep)
                                self.assertIn("identity", str(orig_ctx.exception).lower())

                                resealed_dep = _resealed_dep(dep, raw_bad, root / f"{profile}_resealed_bad.json")
                                with self.assertRaises(AdmissionError) as rs_ctx:
                                    load(resealed_dep)
                                self.assertEqual(
                                    str(rs_ctx.exception),
                                    "collective: InvariantViolation: collective 0 reduction 'max' != program 'add'",
                                )
                        else:
                            self.assertNotIn("reduction", cp[0])
                            self.assertNotIn("tree", cp[0])
                            for bad_field, bad_val in (("reduction", "add"), ("tree", "balanced")):
                                bad = copy.deepcopy(doc)
                                bad["system"]["collective_participation"][0][bad_field] = bad_val
                                bad = _refresh_collective_mirrors(bad)
                                self._assert_comp_err(
                                    lambda b=bad: verify_collective_participation(
                                        b["system"], 2, b["receives"], doc=b, vlanes=vlanes, send_skew=skew
                                    ),
                                    verdict="InvariantViolation",
                                    phase="collective",
                                    reason=f"collective entry has unexpected fields: ['{bad_field}']",
                                )

                self.assertEqual(omitted_ar_bytes, explicit_ar_bytes)

                # Source-level forbidden reduction attribute on transport collective must be rejected.
                for bad_op, bad_ins, bad_outs in (
                    ("AllGather", ["xx", "yy"], ["c0", "c1", "c2", "c3"]),
                    ("AllToAll", ["xx", "yy", "yy", "xx"], ["c0", "c1", "c2", "c3"]),
                ):
                    with self.subTest(profile=profile, source_reject=bad_op):
                        bad_m = _collective_model(
                            bad_op, bad_ins, bad_outs, {"kind": "add"}, bad_outs + ["total"]
                        )
                        with self.assertRaises(CompilationError) as ctx:
                            compile_onnx(
                                bad_m,
                                work_dir=root / f"{profile}_reject_{bad_op}",
                                config=Config(profile=profile, ranks=2, binding=(1, 0), owners=(1, 0, 1, 1)),
                            )
                        self.assertIn("transport collective cannot reduce", ctx.exception.reason)

    def test_4rank_all_reduce_tree_order_sensitive_bytes(self):
        # Balanced: ((1 + 1) + (1e8 + (-1e8))) = 2.0
        # Linear:   (((1 + 1) + 1e8) + (-1e8)) = 0.0
        target = machine.load("mini")
        L = target.vlanes
        vals = [
            np.full((L,), 1.0, dtype=np.float32),
            np.full((L,), 1.0, dtype=np.float32),
            np.full((L,), 1.0e8, dtype=np.float32),
            np.full((L,), -1.0e8, dtype=np.float32),
        ]
        feed = {f"x{i}": vals[i] for i in range(4)}
        bal_expected = (vals[0] + vals[1]) + (vals[2] + vals[3])
        lin_expected = ((vals[0] + vals[1]) + vals[2]) + vals[3]
        self.assertNotEqual(bal_expected.tobytes(), lin_expected.tobytes())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for label, extra, expected in (
                ("omitted", {}, bal_expected),
                ("explicit_balanced", {"tree": "balanced"}, bal_expected),
                ("explicit_linear", {"tree": "linear"}, lin_expected),
            ):
                with self.subTest(tree=label):
                    ins = [f"x{i}" for i in range(4)]
                    outs = [f"y{i}" for i in range(4)]
                    m = h.make_model(
                        h.make_graph(
                            [h.make_node("AllReduce", ins, outs, domain="org.opentsp", ranks=[0, 1, 2, 3], **extra)],
                            "ar_tree",
                            [_v(n, (L,)) for n in ins],
                            [_v(n, (L,)) for n in outs],
                        ),
                        opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
                    )
                    dep = compile_onnx(
                        m,
                        work_dir=root / label,
                        config=Config(profile="mini", ranks=4),
                    )
                    doc = decode(dep.path.read_bytes())
                    with load(dep) as handle:
                        res = handle.invoke(feed)
                        for name in outs:
                            self._assert_bytes(res.outputs[name], expected)
                    self._verify_pristine_and_receives(doc, res, target, {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
