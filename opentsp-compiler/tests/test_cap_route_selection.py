"""Offline CPU regression tests for capped native ONNX placement retention and plan cap admission."""
import base64
import copy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import _deployment_contract, _native_abi, machine  # noqa: E402
from tspc.contracts import CompilationError, DeploymentConfig, digest  # noqa: E402
from tspc.distribution import candidates, partition, verify_plan  # noqa: E402
from tspc.pipeline import _build_candidate_plan_doc, _select_native_onnx_program  # noqa: E402


def _shape32_model(profile, order="ABC"):
    L = machine.load(profile).vlanes
    k = (np.arange(L, dtype=np.int32) % 17) + 1
    ops = {
        "A": h.make_node("Add", ["x", "k"], ["a"]),
        "B": h.make_node("Sub", ["y", "z"], ["b"]),
        "C": h.make_node("Add", ["a", "k"], ["c"]),
    }
    return h.make_model(
        h.make_graph(
            [ops[ch] for ch in order],
            "g",
            [
                h.make_tensor_value_info("x", T.INT32, [L]),
                h.make_tensor_value_info("y", T.INT32, [2 * L]),
                h.make_tensor_value_info("z", T.INT32, [2 * L]),
            ],
            [
                h.make_tensor_value_info("a", T.INT32, [L]),
                h.make_tensor_value_info("b", T.INT32, [2 * L]),
                h.make_tensor_value_info("c", T.INT32, [L]),
            ],
            [nh.from_array(k, "k")],
        ),
        opset_imports=[h.make_opsetid("", 21)],
        ir_version=10,
    )


def _single_neg_model(profile):
    L = machine.load(profile).vlanes
    return h.make_model(
        h.make_graph(
            [h.make_node("Neg", ["x"], ["y"])],
            "g",
            [h.make_tensor_value_info("x", T.INT32, [L])],
            [h.make_tensor_value_info("y", T.INT32, [L])],
        ),
        opset_imports=[h.make_opsetid("", 21)],
        ir_version=10,
    )


class CapRouteSelectionTests(unittest.TestCase):
    def test_capped_static_onnx_retains_program_and_shape32_witness(self):
        for profile in ("mini", "ref"):
            target = machine.load(profile)
            cfg = DeploymentConfig(profile=profile, ranks=2, binding=(0, 1), stages=1, sram_words=2)
            for order, witness in (("ABC", (0, 1, 0)), ("ACB", (0, 0, 1)), ("BAC", (1, 0, 0))):
                with self.subTest(profile=profile, order=order):
                    model = _shape32_model(profile, order)
                    prog = _select_native_onnx_program(
                        model, input_shapes=None, config=cfg, target=target, extents=False, state=False
                    )
                    self.assertIsNotNone(prog)
                    cands = [cand.owners for cand, _ in candidates(prog, cfg)]
                    self.assertIn(witness, cands)

    def test_malformed_pin_still_rejected_with_nonbinding_cap_and_deferrals_preserved(self):
        target = machine.load("mini")
        model = _single_neg_model("mini")

        # Malformed explicit pin (2 owners for 1 op) cannot bypass partition/verify_plan via nonbinding cap.
        cfg_bad_pin = DeploymentConfig(profile="mini", ranks=2, owners=(0, 0), image_limit=1000)
        prog = _select_native_onnx_program(
            model, input_shapes=None, config=cfg_bad_pin, target=target, extents=False, state=False
        )
        self.assertIsNotNone(prog)
        with self.assertRaises(CompilationError):
            verify_plan(prog, cfg_bad_pin, partition(prog, cfg_bad_pin))

        # Over-SRAM cap still raises UnsupportedSignature.
        with self.assertRaises(CompilationError) as caught:
            _select_native_onnx_program(
                model,
                input_shapes=None,
                config=DeploymentConfig(profile="mini", sram_words=target.words + 1),
                target=target,
                extents=False,
                state=False,
            )
        self.assertEqual(caught.exception.verdict, "UnsupportedSignature")

        # Dynamic (extents), state, and inferred TP (< ranks nodes) still defer to native (return None).
        self.assertIsNone(
            _select_native_onnx_program(
                model, input_shapes=None, config=DeploymentConfig(profile="mini"), target=target, extents=True, state=False
            )
        )
        self.assertIsNone(
            _select_native_onnx_program(
                model, input_shapes=None, config=DeploymentConfig(profile="mini"), target=target, extents=False, state=True
            )
        )
        self.assertIsNone(
            _select_native_onnx_program(
                model,
                input_shapes=None,
                config=DeploymentConfig(profile="mini", ranks=2, stages=1, image_limit=1),
                target=target,
                extents=False,
                state=False,
            )
        )

    def test_build_candidate_plan_doc_preserves_legacy_digest_and_binds_caps_and_defaults(self):
        target = machine.load("mini")
        model = _single_neg_model("mini")
        cfg_uncapped = DeploymentConfig(profile="mini")
        prog = _select_native_onnx_program(
            model, input_shapes=None, config=cfg_uncapped, target=target, extents=False, state=False
        )
        cand = next(iter(candidates(prog, cfg_uncapped)))[0]
        raw_plan = asdict(cand)

        # Uncapped with no defaults stays byte-identical to legacy asdict(candidate).
        uncapped_doc = _build_candidate_plan_doc(cand, cfg_uncapped, {})
        self.assertEqual(digest(uncapped_doc), digest(raw_plan))
        self.assertNotIn("image_limit", uncapped_doc)
        self.assertNotIn("sram_words", uncapped_doc)

        # Capped + defaults binds both ceilings and defaults_digest without mutating candidate or cand_defs.
        cfg_capped = DeploymentConfig(profile="mini", image_limit=1, sram_words=4)
        sample_defaults = {"x": {"dtype": "int32", "shape": [target.vlanes], "data": base64.b64encode(b"\x00" * (4 * target.vlanes)).decode()}}
        cand_defs = {"defaults": sample_defaults}
        cand_defs_before = copy.deepcopy(cand_defs)
        capped_doc = _build_candidate_plan_doc(cand, cfg_capped, cand_defs)
        self.assertEqual(capped_doc["image_limit"], 1)
        self.assertEqual(capped_doc["sram_words"], 4)
        self.assertEqual(capped_doc["defaults_digest"], _native_abi.defaults_value_digest(sample_defaults))
        self.assertEqual(cand_defs, cand_defs_before)
        self.assertEqual(asdict(cand), raw_plan)

    def test_validate_native_enforces_plan_caps_even_when_program_is_present(self):
        target = machine.load("mini")
        vl = target.vlanes
        raw = b"\x00"
        abi = {
            "version": 1,
            "rank": 0,
            "lanes": vl,
            "inputs": [[0, 0, vl]],
            "outputs": [[0, 0, vl]],
            "input_types": [{"name": "x", "dtype": "i32", "shape": [vl], "role": "data"}],
            "output_types": [{"name": "y", "dtype": "i32", "shape": [vl], "role": "data"}],
        }
        model = _single_neg_model("mini")
        cfg = DeploymentConfig(profile="mini", image_limit=1, sram_words=4)
        prog = _select_native_onnx_program(
            model, input_shapes=None, config=cfg, target=target, extents=False, state=False
        )
        cand = next(iter(candidates(prog, cfg)))[0]
        prog_dict = json.loads(json.dumps(asdict(prog)))
        plan_dict = json.loads(json.dumps(_build_candidate_plan_doc(cand, cfg, {})))
        doc = {
            "version": 2,
            "route": "static",
            "source": prog.revision,
            "semantics": digest(prog),
            "program": prog_dict,
            "plan": plan_dict,
            "profile": "mini",
            "machine": target.sha256,
            "inputs": prog_dict["inputs"],
            "outputs": prog_dict["outputs"],
            "layout": {"width": vl, "packed": True},
            "objects": [base64.b64encode(raw).decode()],
            "image_bytes": len(raw),
            "object_digests": [sha256(raw).hexdigest()],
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
                        "args": [{"index": 0, "home": {"slices": [0, 1], "addr": 128, "dtype": "i32"}}],
                        "results": [{"slices": [0, 1], "addr": 129, "dtype": "i32"}],
                    }
                ],
            },
        }
        doc["port_binding"] = _native_abi.bind_ports(abi, doc["native_manifest"], doc["inputs"], doc["outputs"])

        # Positive control: both caps present and matching passes _validate_native completely.
        _deployment_contract._validate_native(copy.deepcopy(doc), cfg, target)

        for key, bad_val, reason in (
            ("image_limit", None, "plan image_limit differs from config"),
            ("image_limit", 2, "plan image_limit differs from config"),
            ("image_limit", True, "plan image_limit differs from config"),
            ("sram_words", None, "plan sram_words differs from config"),
            ("sram_words", 8, "plan sram_words differs from config"),
            ("sram_words", True, "plan sram_words differs from config"),
        ):
            with self.subTest(key=key, bad_val=bad_val):
                bad = copy.deepcopy(doc)
                if bad_val is None:
                    bad["plan"].pop(key)
                else:
                    bad["plan"][key] = bad_val
                with self.assertRaises(ValueError) as caught:
                    _deployment_contract._validate_native(bad, cfg, target)
                self.assertEqual(str(caught.exception), reason)


if __name__ == "__main__":
    unittest.main()
