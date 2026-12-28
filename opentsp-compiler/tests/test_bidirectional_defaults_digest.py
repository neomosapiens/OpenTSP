"""Bidirectional defaults_digest, zero-sized defaults, and bijective manifest input tests."""

import base64
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc import _native_abi, pipeline as tspc_pipeline
from tspc.contracts import CompilationError, DeploymentConfig, build_seal, canonical, decode
from tspc.deployment import ISSDriver, _validate, admit, load
from tspc.faults import AdmissionError
from tspc.pipeline import compile_onnx


def _reseal_dep(dep, rec, out_path):
    rec = copy.deepcopy(rec)
    rec["provenance"]["build"] = build_seal(rec)
    raw = canonical(rec)
    out_path.write_bytes(raw)
    return replace(dep, path=out_path, identity=sha256(raw).hexdigest()), rec


def _no_default_numeric(dynamic=False):
    if dynamic:
        g = h.make_graph(
            [h.make_node("Add", ["x", "x"], ["y"])],
            "nd_num",
            [h.make_tensor_value_info("x", T.FLOAT, ["n"])],
            [h.make_tensor_value_info("y", T.FLOAT, ["n"])],
        )
        return h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    # Use a static If subgraph so compilation takes the native-ir0-ir4 route (no static extractor).
    then_g = h.make_graph([h.make_node("Identity", ["x"], ["yt"])], "then_g", [], [h.make_tensor_value_info("yt", T.FLOAT, [1])])
    else_g = h.make_graph([h.make_node("Identity", ["x"], ["ye"])], "else_g", [], [h.make_tensor_value_info("ye", T.FLOAT, [1])])
    g = h.make_graph(
        [h.make_node("If", ["cond"], ["y"], then_branch=then_g, else_branch=else_g)],
        "nd_num_static",
        [h.make_tensor_value_info("x", T.FLOAT, [1])],
        [h.make_tensor_value_info("y", T.FLOAT, [1])],
        [nh.from_array(np.array(True), "cond")],
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


def _extracted_static_no_default():
    g = h.make_graph(
        [h.make_node("Add", ["x", "x"], ["y"])],
        "ext_nd",
        [h.make_tensor_value_info("x", T.FLOAT, [1])],
        [h.make_tensor_value_info("y", T.FLOAT, [1])],
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


def _no_default_string():
    g = h.make_graph(
        [h.make_node("Identity", ["s"], ["ys"])],
        "nd_str",
        [h.make_tensor_value_info("s", T.STRING, [1])],
        [h.make_tensor_value_info("ys", T.STRING, [1])],
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


def _defaulted_numeric(dynamic=False):
    sh = ["n"] if dynamic else [1]
    g = h.make_graph(
        [h.make_node("Add", ["x", "w"], ["y"])],
        "def_num",
        [h.make_tensor_value_info("x", T.FLOAT, sh), h.make_tensor_value_info("w", T.FLOAT, [1])],
        [h.make_tensor_value_info("y", T.FLOAT, sh)],
        [nh.from_array(np.array([4.0], np.float32), "w")],
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


def _defaulted_string():
    g = h.make_graph(
        [h.make_node("Identity", ["s"], ["ys"])],
        "def_str",
        [h.make_tensor_value_info("s", T.STRING, [1])],
        [h.make_tensor_value_info("ys", T.STRING, [1])],
        [h.make_tensor("s", T.STRING, [1], vals=[b"hi"])],
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


class BidirectionalDefaultsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_reverse_forged_defaults_and_null_empty_digest_on_no_default_models(self):
        cases = [
            ("static_num", _no_default_numeric(False), None, "x", {"shape": [1], "dtype": "float32", "data": base64.b64encode(np.array([7.0], np.float32).tobytes()).decode()}, None),
            ("dyn_num", _no_default_numeric(True), {"x": [(1, 2)]}, "x", {"shape": [1], "dtype": "float32", "data": base64.b64encode(np.array([7.0], np.float32).tobytes()).decode()}, None),
            ("static_str", _no_default_string(), None, "s", {"shape": [1], "dtype": "string", "strings": ["forged"]}, 8),
        ]
        for label, model, shapes, port, forged_item, str_cap in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                p = Path(td)
                kwargs = dict(work_dir=td, config=DeploymentConfig(profile="mini"))
                if shapes is not None:
                    kwargs["input_shapes"] = shapes
                if str_cap is not None:
                    kwargs["string_capacity"] = str_cap
                dep = compile_onnx(model, **kwargs)
                rec = decode(dep.path.read_bytes())
                self.assertEqual(rec["plan"]["kind"], "native-ir0-ir4")
                self.assertNotIn("defaults", rec)
                self.assertNotIn("defaults_digest", rec["plan"])

                # Clean model still refuses missing required input!
                with load(dep) as hnd:
                    with self.assertRaises((ValueError, KeyError, Exception)):
                        hnd.invoke({})

                # 1. Forged NONEMPTY default on genuine no-default model, resealed with unchanged plan & source.
                forged = copy.deepcopy(rec)
                forged["defaults"] = {port: forged_item}
                forged_dep, forged_rec = _reseal_dep(dep, forged, p / f"forged_{label}.bundle")
                with self.assertRaisesRegex(ValueError, "defaults_digest"):
                    _native_abi.decode_defaults(forged_rec)
                with self.assertRaisesRegex(ValueError, "defaults_digest"):
                    _validate(forged_rec, ISSDriver("mini", 1).describe())
                with self.assertRaises(AdmissionError):
                    load(forged_dep)

                # 2. Null / empty / invalid defaults_digest values (both with and without defaults).
                for bad_digest in (None, "", "0" * 10, "A" * 64, 123, True):
                    with self.subTest(bad_digest=repr(bad_digest)):
                        bd_no = copy.deepcopy(rec)
                        bd_no["plan"]["defaults_digest"] = bad_digest
                        with self.assertRaisesRegex(ValueError, "invalid plan defaults_digest"):
                            _native_abi.decode_defaults(bd_no)
                        bd_yes = copy.deepcopy(forged)
                        bd_yes["plan"]["defaults_digest"] = bad_digest
                        with self.assertRaisesRegex(ValueError, "invalid plan defaults_digest"):
                            _native_abi.decode_defaults(bd_yes)

                # 3. Empty dict defaults={} on no-default model rejected.
                emp = copy.deepcopy(rec)
                emp["defaults"] = {}
                with self.assertRaisesRegex(ValueError, "invalid input defaults"):
                    _native_abi.decode_defaults(emp)

                # 4. Invalid role on vector_abi rejected.
                bad_role = copy.deepcopy(forged)
                bad_role["plan"]["defaults_digest"] = _native_abi.defaults_value_digest(bad_role["defaults"])
                bad_role["vector_abi"]["input_types"][0]["role"] = "weight"
                with self.assertRaisesRegex(ValueError, "weight port"):
                    _native_abi.decode_defaults(bad_role)

    def test_drop_both_plan_digest_and_defaults_rejected_with_expected_plan(self):
        for label, model, shapes, str_cap in [
            ("dyn_num", _defaulted_numeric(True), {"x": [(1, 2)]}, None),
            ("static_str", _defaulted_string(), None, 8),
        ]:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                p = Path(td)
                kwargs = dict(work_dir=td, config=DeploymentConfig(profile="mini"))
                if shapes is not None:
                    kwargs["input_shapes"] = shapes
                if str_cap is not None:
                    kwargs["string_capacity"] = str_cap
                dep = compile_onnx(model, **kwargs)
                rec = decode(dep.path.read_bytes())
                self.assertIn("defaults", rec)
                self.assertIn("defaults_digest", rec["plan"])

                stripped = copy.deepcopy(rec)
                del stripped["defaults"]
                del stripped["plan"]["defaults_digest"]
                stripped_dep, _ = _reseal_dep(dep, stripped, p / f"stripped_{label}.bundle")
                # Retaining trusted original dep.plan / dep.source MUST reject.
                with self.assertRaises(AdmissionError):
                    admit(
                        stripped_dep.path,
                        expected_identity=stripped_dep.identity,
                        expected_source=dep.source,
                        expected_plan=dep.plan,
                        driver=ISSDriver("mini", 1),
                    )

    def test_zero_sized_tensor_defaults_and_legacy_non_native_compatibility(self):
        # Genuine zero-sized numeric and string defaults are valid when bound by defaults_digest.
        num_item = {"shape": [0], "dtype": "float32", "data": ""}
        rec_num = {
            "inputs": [{"name": "z", "dtype": "float32", "shape": [0]}],
            "defaults": {"z": num_item},
            "plan": {"kind": "native-ir0-ir4", "defaults_digest": _native_abi.defaults_value_digest({"z": num_item})},
        }
        got_num = _native_abi.decode_defaults(rec_num)
        self.assertEqual(got_num["z"].shape, (0,))
        self.assertEqual(got_num["z"].dtype, np.float32)

        str_item = {"shape": [0], "dtype": "string", "strings": []}
        rec_str = {
            "inputs": [{"name": "zs", "dtype": "string", "shape": [0]}],
            "defaults": {"zs": str_item},
            "plan": {"kind": "native-ir0-ir4", "defaults_digest": _native_abi.defaults_value_digest({"zs": str_item})},
        }
        got_str = _native_abi.decode_defaults(rec_str)
        self.assertEqual(got_str["zs"].shape, (0,))

        # Dropping defaults_digest on zero-sized native default must reject.
        del rec_num["plan"]["defaults_digest"]
        with self.assertRaisesRegex(ValueError, "defaults_digest"):
            _native_abi.decode_defaults(rec_num)

        # Non-native-ir0-ir4 extracted static program bundle (Add[1] -> no plan.kind, covered by build_seal).
        with tempfile.TemporaryDirectory() as td:
            dep_ext = compile_onnx(_extracted_static_no_default(), work_dir=td, config=DeploymentConfig(profile="mini"))
            rec_ext = decode(dep_ext.path.read_bytes())
            self.assertIn("program", rec_ext)
            self.assertNotIn("kind", rec_ext["plan"])
            self.assertNotIn("defaults", rec_ext)
            with load(dep_ext) as hnd:
                with self.assertRaises((ValueError, KeyError, Exception)):
                    hnd.invoke({})
            # Tampering defaults without updating build_seal is rejected by admit().
            bad_ext = copy.deepcopy(rec_ext)
            bad_ext["defaults"] = {"x": {"shape": [1], "dtype": "float32", "data": base64.b64encode(np.array([7.0], np.float32).tobytes()).decode()}}
            raw_ext = canonical(bad_ext)
            bp = Path(td) / "bad_ext.bundle"
            bp.write_bytes(raw_ext)
            with self.assertRaises(AdmissionError):
                admit(bp, expected_identity=sha256(raw_ext).hexdigest(), expected_source=dep_ext.source, expected_plan=dep_ext.plan, driver=ISSDriver("mini", 1))

        # Non-native-ir0-ir4 legacy record with defaults sealed by build_seal stays compatible.
        rec_legacy = {
            "inputs": [{"name": "w", "dtype": "float32", "shape": [1]}],
            "defaults": {"w": {"shape": [1], "dtype": "float32", "data": base64.b64encode(np.array([2.0], np.float32).tobytes()).decode()}},
            "plan": {"kind": "tensor"},
        }
        got_leg = _native_abi.decode_defaults(rec_legacy)
        np.testing.assert_array_equal(got_leg["w"], np.array([2.0], np.float32))

    def test_bijective_input_inventory_and_in_memory_model_sha_check(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            m = _defaulted_numeric(False)
            mp = p / "m.onnx"
            mj = p / "m.json"
            onnx.save_model(m, mp)
            model_sha = sha256(mp.read_bytes()).hexdigest()
            subprocess.check_call(
                [os.environ["TSPC_IMPORT"], "--format=onnx", f"--defaults-manifest={mj}", str(mp)],
                stdout=subprocess.DEVNULL,
            )
            orig = json.loads(mj.read_text())

            # Clean check with full independent expectations succeeds.
            defs, _ = tspc_pipeline._load_defaults_manifest_full(
                mj,
                expected_model_sha256=model_sha,
                expected_input_names=["x", "w"],
                expected_default_ordinals=[1],
            )
            self.assertIn("w", defs)

            # Wrong expected_model_sha256 rejected.
            with self.assertRaises(CompilationError):
                tspc_pipeline._load_defaults_manifest_full(mj, expected_model_sha256="f" * 64)

            muts = [
                ("sparse_ord", lambda d: d["inputs"][1].__setitem__("ordinal", 2) or d["defaults"][0].__setitem__("ordinal", 2) or d.__setitem__("default_ordinals", [2])),
                ("neg_ord", lambda d: d["inputs"][0].__setitem__("ordinal", -1)),
                ("bool_ord", lambda d: d["inputs"][0].__setitem__("ordinal", False)),
                ("dup_name", lambda d: d["inputs"][0].__setitem__("name", "w")),
                ("empty_name", lambda d: d["inputs"][0].__setitem__("name", "")),
                ("empty_type", lambda d: d["inputs"][0].__setitem__("type", "")),
                ("swapped_table", lambda d: (d["inputs"][0].__setitem__("name", "w"), d["inputs"][1].__setitem__("name", "x"), d["defaults"][0].__setitem__("name", "x"))),
                ("null_input", lambda d: d["inputs"].__setitem__(0, None)),
                ("null_inputs", lambda d: d.__setitem__("inputs", None)),
                ("extra_nondefault", lambda d: d["inputs"].append({"ordinal": 2, "name": "extra", "role": "data", "type": "tensor<1xf32>"})),
                ("missing_nondefault", lambda d: d["inputs"].pop(0)),
                ("bad_default_ord_list", lambda d: d.__setitem__("default_ordinals", [True])),
                ("neg_default_ord", lambda d: d.__setitem__("default_ordinals", [-1])),
            ]
            for tag, fn in muts:
                bad = copy.deepcopy(orig)
                fn(bad)
                bp = p / f"bad_{tag}.json"
                bp.write_text(json.dumps(bad))
                with self.subTest(tag=tag), self.assertRaises(CompilationError):
                    tspc_pipeline._load_defaults_manifest_full(
                        bp,
                        expected_model_sha256=model_sha,
                        expected_input_names=["x", "w"],
                        expected_default_ordinals=[1],
                    )

            # In-memory compile_onnx path still compiles, loads, and executes accurately.
            dep_mem = compile_onnx(m, work_dir=td + "/mem", config=DeploymentConfig(profile="mini"))
            with load(dep_mem) as hnd:
                out = hnd.invoke({"x": np.array([3.0], np.float32)}).outputs["y"]
                self.assertEqual(out.tobytes(), np.array([7.0], np.float32).tobytes())


if __name__ == "__main__":
    unittest.main()
