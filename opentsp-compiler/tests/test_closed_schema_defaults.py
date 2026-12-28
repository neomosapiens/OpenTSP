"""Closed-schema, ordinal coverage, string default, and defaults_digest binding tests."""

import base64
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc import _native_abi, pipeline as tspc_pipeline
from tspc.contracts import CompilationError, DeploymentConfig, build_seal, decode
from tspc.deployment import ISSDriver, _validate, load
from tspc.pipeline import compile_onnx


class ClosedSchemaDefaultsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_closed_manifest_schema_and_ordinal_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            g = h.make_graph(
                [h.make_node("Add", ["x", "w"], ["y"])],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [1]), h.make_tensor_value_info("w", T.FLOAT, [1])],
                [h.make_tensor_value_info("y", T.FLOAT, [1])],
                [nh.from_array(np.array([4.0], np.float32), "w")],
            )
            mp = p / "m.onnx"
            mj = p / "m.json"
            onnx.save_model(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mp)
            subprocess.check_call(
                [os.environ["TSPC_IMPORT"], "--format=onnx", f"--defaults-manifest={mj}", str(mp)],
                stdout=subprocess.DEVNULL,
            )
            orig = json.loads(mj.read_text())
            self.assertEqual(orig["default_ordinals"], [1])
            self.assertEqual(len(orig["defaults_digest"]), 64)

            muts = [
                ("extra_top", lambda d: d.__setitem__("extra", 1)),
                ("missing_default_ords", lambda d: d.pop("default_ordinals")),
                ("missing_digest", lambda d: d.pop("defaults_digest")),
                ("bad_digest", lambda d: d.__setitem__("defaults_digest", "0" * 64)),
                ("missing_ord_coverage", lambda d: d.__setitem__("default_ordinals", [0, 1])),
                ("bad_role", lambda d: d["defaults"][0].__setitem__("role", "weight")),
                ("nonbool_sparse", lambda d: d["defaults"][0].__setitem__("sparse", "false")),
                ("bad_proto_sha", lambda d: d["defaults"][0].__setitem__("proto_sha256", "BAD")),
                ("extra_entry_key", lambda d: d["defaults"][0].__setitem__("extra", 1)),
                ("extra_input_key", lambda d: d["inputs"][0].__setitem__("extra", 1)),
                ("extra_skipped", lambda d: d["skipped"].append({"ordinal": 0, "name": "x", "reason": "bad", "extra": 1})),
            ]
            for tag, fn in muts:
                bad = json.loads(json.dumps(orig))
                fn(bad)
                bp = p / f"bad_{tag}.json"
                bp.write_text(json.dumps(bad))
                with self.subTest(tag=tag), self.assertRaises(CompilationError):
                    tspc_pipeline._load_defaults_manifest_full(bp)

            # _filter_input_defaults must reject unclaimed defaults and skipped live ports!
            defs, _ = tspc_pipeline._load_defaults_manifest_full(mj)
            with self.assertRaisesRegex(CompilationError, "unclaimed"):
                tspc_pipeline._filter_input_defaults(defs, [{"name": "x", "dtype": "float32", "shape": [1]}])
            with self.assertRaisesRegex(CompilationError, "was skipped"):
                tspc_pipeline._filter_input_defaults(
                    {},
                    [{"name": "x", "dtype": "float32", "shape": [1]}],
                    skipped_defaults={"x": {"ordinal": 0, "name": "x", "reason": "unsupported"}},
                )

    def test_string_default_native_manifest_and_execution(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            gs = h.make_graph(
                [h.make_node("Identity", ["s"], ["ys"])],
                "gs",
                [h.make_tensor_value_info("s", T.STRING, [1])],
                [h.make_tensor_value_info("ys", T.STRING, [1])],
                [h.make_tensor("s", T.STRING, [1], vals=[b"hi"])],
            )
            ms = p / "s.onnx"
            mjs = p / "s.json"
            onnx.save_model(h.make_model(gs, opset_imports=[h.make_opsetid("", 18)], ir_version=10), ms)
            subprocess.check_call(
                [os.environ["TSPC_IMPORT"], "--format=onnx", f"--defaults-manifest={mjs}", str(ms)],
                stdout=subprocess.DEVNULL,
            )
            defs, skipped = tspc_pipeline._load_defaults_manifest_full(mjs)
            self.assertEqual(skipped, {})
            self.assertEqual(defs["s"]["dtype"], "string")
            self.assertEqual(defs["s"]["strings"], ["hi"])

            job = compile_onnx(ms, work_dir=td, config=DeploymentConfig(profile="mini"), string_capacity=8)
            with load(job) as hnd:
                np.testing.assert_array_equal(hnd.invoke({}).outputs["ys"], np.array(["hi"], dtype=object))
                np.testing.assert_array_equal(
                    hnd.invoke({"s": np.array(["yo"], dtype=object)}).outputs["ys"],
                    np.array(["yo"], dtype=object),
                )

    def test_resealed_same_size_mutation_removal_and_empty_dict_rejected(self):
        """For native-ir0-ir4 records, plan.defaults_digest rejects same-size value swaps
        and removed defaults even when build_seal is recomputed."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            g = h.make_graph(
                [h.make_node("Add", ["x", "w"], ["y"])],
                "g_dyn",
                [h.make_tensor_value_info("x", T.FLOAT, ["n"]), h.make_tensor_value_info("w", T.FLOAT, [1])],
                [h.make_tensor_value_info("y", T.FLOAT, ["n"])],
                [nh.from_array(np.array([4.0], np.float32), "w")],
            )
            mp = p / "dyn.onnx"
            onnx.save_model(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mp)
            job = compile_onnx(
                mp,
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
                input_shapes={"x": [(1, 2)]},
            )
            rec = decode(job.path.read_bytes())
            self.assertIn("defaults_digest", rec["plan"])

            # 1. Same-width, same-size single-value swap (4.0 -> 999.0), resealed
            bad_swap = decode(job.path.read_bytes())
            bad_swap["defaults"]["w"]["data"] = base64.b64encode(np.array([999.0], np.float32).tobytes()).decode()
            bad_swap["provenance"]["build"] = build_seal(bad_swap)
            with self.assertRaisesRegex(ValueError, "defaults_digest"):
                _validate(bad_swap, ISSDriver("mini", 1).describe())

            # 2. Removing defaults key entirely, resealed
            bad_rm = decode(job.path.read_bytes())
            del bad_rm["defaults"]
            bad_rm["provenance"]["build"] = build_seal(bad_rm)
            with self.assertRaisesRegex(ValueError, "missing defaults"):
                _validate(bad_rm, ISSDriver("mini", 1).describe())

            # 3. Extra field in default item, resealed
            bad_extra = decode(job.path.read_bytes())
            bad_extra["defaults"]["w"]["extra"] = 1
            bad_extra["provenance"]["build"] = build_seal(bad_extra)
            with self.assertRaisesRegex(ValueError, "invalid input default fields"):
                _validate(bad_extra, ISSDriver("mini", 1).describe())

            # 4. Empty defaults dict {}, resealed
            bad_empty = decode(job.path.read_bytes())
            bad_empty["defaults"] = {}
            bad_empty["provenance"]["build"] = build_seal(bad_empty)
            with self.assertRaisesRegex(ValueError, "invalid input defaults"):
                _validate(bad_empty, ISSDriver("mini", 1).describe())

            # 5. Genuine no-defaults deployment still passes with {}
            g_nd = h.make_graph(
                [h.make_node("Add", ["x", "x"], ["y"])],
                "g_nd",
                [h.make_tensor_value_info("x", T.FLOAT, [1])],
                [h.make_tensor_value_info("y", T.FLOAT, [1])],
            )
            j_nd = compile_onnx(
                h.make_model(g_nd, opset_imports=[h.make_opsetid("", 18)], ir_version=10),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            rec_nd = decode(j_nd.path.read_bytes())
            self.assertNotIn("defaults", rec_nd)
            self.assertNotIn("defaults_digest", rec_nd["plan"])
            self.assertEqual(_native_abi.decode_defaults(rec_nd), {})


if __name__ == "__main__":
    unittest.main()
