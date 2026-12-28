"""Targeted offline CPU tests for ONNX repeated-output state/result planning in `tspc.pipeline`."""
import dataclasses
import json
import sys
import unittest

import numpy as np
from onnx import TensorProto, checker, helper, reference, shape_inference

from tspc import _deployment_contract, _native_abi, contracts, distribution, pipeline


def _checked_model(nodes, name, inputs, outputs, opset=18):
    graph = helper.make_graph(nodes, name, inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 10
    checker.check_model(model, full_check=True)
    return shape_inference.infer_shapes(model, strict_mode=True)


def _import_cpp_omit_dup_names(raw_outputs, dtypes, shapes):
    """Mirror `Import.cpp:54-65` rule: keep only the first occurrence's `name`."""
    seen = set()
    ports = []
    for name, dt, sh in zip(raw_outputs, dtypes, shapes, strict=True):
        entry = {"dtype": dt, "shape": list(sh)}
        if name not in seen:
            seen.add(name)
            entry["name"] = name
        ports.append(entry)
    return ports


class OnnxRepeatedStatePortsTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_onnx_state_projection_collision_chains_and_direct_keys(self):
        f32_2 = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [2])
        cases = [
            (
                "repeat_x_with_explicit_output_1",
                _checked_model(
                    [
                        helper.make_node("Add", ["x", "x"], ["a"]),
                        helper.make_node("Sub", ["a", "z"], ["output_1"]),
                    ],
                    "repeat_x_out1",
                    [f32_2("x"), f32_2("z")],
                    [f32_2("x"), f32_2("x"), f32_2("output_1"), f32_2("x")],
                ),
                ["x", "output_1_1", "output_1", "output_3"],
                "x",
                0,
            ),
            (
                "repeat_input_twice",
                _checked_model(
                    [helper.make_node("Add", ["x", "x"], ["tmp"])],
                    "repeat_x_twice",
                    [f32_2("x")],
                    [f32_2("x"), f32_2("x")],
                ),
                ["x", "output_1"],
                "x",
                0,
            ),
            (
                "dependent_y_collision_cascade",
                _checked_model(
                    [
                        helper.make_node("Add", ["x", "x"], ["y"]),
                        helper.make_node("Sub", ["y", "z"], ["output_1"]),
                        helper.make_node("Neg", ["output_1"], ["output_1_1"]),
                    ],
                    "repeat_y_cascade",
                    [f32_2("x"), f32_2("z")],
                    [f32_2("y"), f32_2("y"), f32_2("output_1"), f32_2("output_1_1")],
                ),
                ["y", "output_1_2", "output_1", "output_1_1"],
                "x",
                0,
            ),
            (
                "repeat_output_0_with_explicit_output_0_1",
                _checked_model(
                    [
                        helper.make_node("Add", ["x", "x"], ["output_0"]),
                        helper.make_node("Neg", ["output_0"], ["output_0_1"]),
                    ],
                    "repeat_out0",
                    [f32_2("x")],
                    [f32_2("output_0"), f32_2("output_0"), f32_2("output_0_1")],
                ),
                ["output_0", "output_1", "output_0_1"],
                "x",
                0,
            ),
        ]

        for label, model, expected_proj, src_name, src_idx in cases:
            with self.subTest(case=label):
                raw_in = [v.name for v in model.graph.input]
                raw_out = [v.name for v in model.graph.output]
                projected = pipeline._project_onnx_output_names(raw_out)
                self.assertEqual(projected, expected_proj)

                # Parity with `_native_abi.public_ports` using `Import.cpp:54-65` omitted names.
                abi = {
                    "version": 1,
                    "rank": 0,
                    "lanes": 16,
                    "input_types": [
                        {"name": n, "dtype": "f32", "shape": [2], "role": "data"}
                        for n in raw_in
                    ],
                    "inputs": [[i, 0, 2] for i in range(len(raw_in))],
                    "output_types": _import_cpp_omit_dup_names(
                        raw_out, ["f32"] * len(raw_out), [[2]] * len(raw_out)
                    ),
                    "outputs": [[i, 0, 2] for i in range(len(raw_out))],
                }
                pub_names = [p["name"] for p in _native_abi.public_ports(abi, "outputs")]
                self.assertEqual(pub_names, expected_proj)

                # Every projected public output ordinal must be directly selectable.
                for out_idx, dst in enumerate(expected_proj):
                    cfg = contracts.DeploymentConfig(
                        profile="mini", policy="device-resident", state=((src_name, dst),)
                    )
                    self.assertEqual(
                        pipeline._onnx_state_options(cfg, raw_in, raw_out),
                        [f"--state={src_idx}:{out_idx}"],
                    )
                    in_sig = _native_abi.public_ports(abi, "inputs", include_weights=False)
                    out_sig = _native_abi.public_ports(abi, "outputs")
                    pipeline._check_state_ports(in_sig, out_sig, cfg)

                # Unprojected fallback key must be refused.
                bad_cfg = contracts.DeploymentConfig(
                    profile="mini", policy="device-resident", state=((src_name, "output_99"),)
                )
                with self.assertRaises(contracts.CompilationError):
                    pipeline._onnx_state_options(bad_cfg, raw_in, raw_out)

    def test_stablehlo_state_options_semantics_unchanged(self):
        # Mirror retcheck45 item 4: StableHLO `_validate_stablehlo_ir0` may emit
        # `["output_0", "output_0"]` for `[anonymous, explicit output_0]`.
        # `_state_options` must NOT be silently changed to ONNX projection semantics.
        hlo_outputs = ["output_0", "output_0"]
        cfg_proj = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("x", "output_1"),)
        )
        with self.assertRaises(contracts.CompilationError):
            pipeline._state_options(cfg_proj, ["x"], hlo_outputs)

        cfg_raw = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("x", "output_0"),)
        )
        self.assertEqual(pipeline._state_options(cfg_raw, ["x"], hlo_outputs), ["--state=0:0"])

        # Host-transfer and empty state remain no-ops in `_onnx_state_options`.
        cfg_host = contracts.DeploymentConfig(profile="mini", policy="host-transfer")
        cfg_empty = contracts.DeploymentConfig(profile="mini", policy="device-resident", state=())
        self.assertEqual(pipeline._onnx_state_options(cfg_host, ["x"], ["x", "x"]), [])
        self.assertEqual(pipeline._onnx_state_options(cfg_empty, ["x"], ["x", "x"]), [])

    def test_malformed_callers_and_duplicate_definitions_rejected(self):
        for bad in ("xy", b"xy", bytearray(b"xy"), 123, [""], ["", ""], [None], ["a", 1], ["a", True]):
            with self.subTest(bad_outputs=bad):
                with self.assertRaises(ValueError):
                    pipeline._project_onnx_output_names(bad)

        cfg = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("x", "y"),)
        )
        for bad_inputs in (["x", "x"], ["", "x"], [1], "x"):
            with self.subTest(bad_inputs=bad_inputs):
                with self.assertRaises(contracts.CompilationError):
                    pipeline._onnx_state_options(cfg, bad_inputs, ["y"])

        # Same-node duplicate output definition (`Split(x) -> (a, a)` with `num_outputs=2`)
        # passes ONNX `infer_shapes` but violates SSA; static extraction must refuse it.
        x4 = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])
        a2 = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2])
        split_dup_graph = helper.make_graph(
            [helper.make_node("Split", ["x"], ["a", "a"], num_outputs=2)],
            "split_dup",
            [x4],
            [a2],
        )
        split_dup_model = helper.make_model(
            split_dup_graph, opset_imports=[helper.make_opsetid("", 18)]
        )
        split_dup_model.ir_version = 10
        with self.assertRaises(checker.ValidationError):
            checker.check_model(split_dup_model, full_check=True)
        # Confirm `infer_shapes` alone accepts it, yet `_try_extract_static_program` refuses it.
        shape_inference.infer_shapes(split_dup_model, strict_mode=True)
        self.assertIsNone(pipeline._try_extract_static_program(split_dup_model))

        # Duplicate graph.input `[x, x]` must also be refused by static extraction.
        x2 = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
        y2 = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
        dup_in_graph = helper.make_graph(
            [helper.make_node("Add", ["x", "x"], ["y"])],
            "dup_in",
            [x2, x2],
            [y2],
        )
        dup_in_model = helper.make_model(dup_in_graph, opset_imports=[helper.make_opsetid("", 18)])
        dup_in_model.ir_version = 10
        self.assertIsNone(pipeline._try_extract_static_program(dup_in_model))

    def test_shared_source_aliases_dependent_ops_dynamic_zero_and_reordered_mini_ref(self):
        f32_16 = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [16])
        m_aba = _checked_model(
            [
                helper.make_node("Add", ["x", "x"], ["a"]),
                helper.make_node("Sub", ["a", "z"], ["b"]),
            ],
            "aba_dep",
            [f32_16("x"), f32_16("z")],
            [f32_16("a"), f32_16("b"), f32_16("a")],
        )
        m_abb = _checked_model(
            [
                helper.make_node("Add", ["x", "x"], ["a"]),
                helper.make_node("Sub", ["a", "z"], ["b"]),
            ],
            "abb_dep",
            [f32_16("x"), f32_16("z")],
            [f32_16("a"), f32_16("b"), f32_16("b")],
        )
        prog_aba = pipeline._try_extract_static_program(m_aba)
        prog_abb = pipeline._try_extract_static_program(m_abb)
        self.assertIsNotNone(prog_aba)
        self.assertIsNotNone(prog_abb)
        # Raw program.outputs MUST remain unchanged in order and name.
        self.assertEqual([t.name for t in prog_aba.outputs], ["a", "b", "a"])
        self.assertEqual([t.name for t in prog_abb.outputs], ["a", "b", "b"])
        self.assertEqual(pipeline._project_onnx_output_names([t.name for t in prog_aba.outputs]), ["a", "b", "output_2"])

        x_val = np.arange(16, dtype=np.float32)
        z_val = np.full(16, 3.0, dtype=np.float32)
        ref_aba = reference.ReferenceEvaluator(m_aba).run(None, {"x": x_val, "z": z_val})
        ref_abb = reference.ReferenceEvaluator(m_abb).run(None, {"x": x_val, "z": z_val})
        self.assertEqual(ref_aba[0].tobytes(), ref_aba[2].tobytes())
        self.assertEqual(ref_abb[1].tobytes(), ref_abb[2].tobytes())
        self.assertNotEqual(ref_aba[2].tobytes(), ref_abb[2].tobytes())

        for profile in ("mini", "ref"):
            for ranks, stages in ((1, 1), (2, 2)):
                cfg = contracts.DeploymentConfig(profile=profile, ranks=ranks, stages=stages)
                plan_aba = distribution.partition(prog_aba, cfg)
                plan_abb = distribution.partition(prog_abb, cfg)
                self.assertEqual(plan_aba.source, prog_aba.revision)
                self.assertEqual(plan_abb.source, prog_abb.revision)
                distribution.verify_plan(prog_aba, cfg, plan_aba)
                distribution.verify_plan(prog_abb, cfg, plan_abb)

                # No speculative `_plan` relaxation before native `repeat_of` provenance:
                # projected public name `output_2` must still fail strict `_plan` equality.
                if ranks == 2 and stages == 2:
                    doc = json.loads(
                        json.dumps(
                            {
                                "program": dataclasses.asdict(prog_aba),
                                "semantics": contracts.digest(prog_aba),
                                "source": prog_aba.revision,
                                "inputs": [dataclasses.asdict(v) for v in prog_aba.inputs],
                                "outputs": [
                                    {"name": "a", "shape": [16], "dtype": "float32"},
                                    {"name": "b", "shape": [16], "dtype": "float32"},
                                    {"name": "output_2", "shape": [16], "dtype": "float32"},
                                ],
                                "plan": dataclasses.asdict(plan_aba),
                            }
                        )
                    )
                    with self.assertRaisesRegex(ValueError, "semantic record"):
                        _deployment_contract._plan(doc, cfg)

        # Distinct reordered outputs on dependent stages (`[c, a, b]`): order preserved.
        m_reorder = _checked_model(
            [
                helper.make_node("Add", ["x", "x"], ["a"]),
                helper.make_node("Sub", ["a", "z"], ["b"]),
                helper.make_node("Neg", ["b"], ["c"]),
            ],
            "reordered_distinct",
            [f32_16("x"), f32_16("z")],
            [f32_16("c"), f32_16("a"), f32_16("b")],
        )
        prog_re = pipeline._try_extract_static_program(m_reorder)
        self.assertEqual([t.name for t in prog_re.outputs], ["c", "a", "b"])
        ref_re = reference.ReferenceEvaluator(m_reorder).run(None, {"x": x_val, "z": z_val})
        self.assertEqual(ref_re[0].tobytes(), (-(x_val + x_val - z_val)).tobytes())
        self.assertEqual(ref_re[1].tobytes(), (x_val + x_val).tobytes())
        self.assertEqual(ref_re[2].tobytes(), (x_val + x_val - z_val).tobytes())
        for profile in ("mini", "ref"):
            cfg = contracts.DeploymentConfig(profile=profile, ranks=2, stages=2)
            plan_re = distribution.partition(prog_re, cfg)
            distribution.verify_plan(prog_re, cfg, plan_re)

        # Zero-extent repeated tensor `[0, 2]`: static extractor & planner keep raw order.
        z0 = helper.make_tensor_value_info("x", TensorProto.FLOAT, [0, 2])
        zy = helper.make_tensor_value_info("y", TensorProto.FLOAT, [0, 2])
        m_zero = _checked_model(
            [helper.make_node("Abs", ["x"], ["y"])],
            "zero_repeat",
            [z0],
            [zy, zy],
        )
        prog_zero = pipeline._try_extract_static_program(m_zero)
        self.assertIsNotNone(prog_zero)
        self.assertEqual(
            [(t.name, t.shape, t.dtype) for t in prog_zero.outputs],
            [("y", (0, 2), "float32"), ("y", (0, 2), "float32")],
        )
        zero_in = np.empty((0, 2), dtype=np.float32)
        ref_zero = reference.ReferenceEvaluator(m_zero).run(None, {"x": zero_in})
        self.assertEqual([a.shape for a in ref_zero], [(0, 2), (0, 2)])
        for profile in ("mini", "ref"):
            cfg_z = contracts.DeploymentConfig(profile=profile, ranks=1, stages=1)
            plan_z = distribution.partition(prog_zero, cfg_z)
            distribution.verify_plan(prog_zero, cfg_z, plan_z)
        cfg_zstate = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("x", "output_1"),)
        )
        self.assertEqual(
            pipeline._onnx_state_options(cfg_zstate, ["x"], [v.name for v in m_zero.graph.output]),
            ["--state=0:1"],
        )

        # Dynamic repeated tensor `[N, 2]`: static extraction defers to native (`None`),
        # ordinal projection works, and `_check_state_ports` still refuses dynamic resident state.
        dx = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 2])
        dy = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 2])
        m_dyn = _checked_model(
            [helper.make_node("Abs", ["x"], ["y"])],
            "dyn_repeat",
            [dx],
            [dy, dy],
        )
        self.assertIsNone(pipeline._try_extract_static_program(m_dyn))
        self.assertEqual(
            pipeline._project_onnx_output_names([v.name for v in m_dyn.graph.output]),
            ["y", "output_1"],
        )
        with self.assertRaises(contracts.CompilationError):
            pipeline._check_state_ports(
                [{"name": "x", "dtype": "float32", "shape": [2], "dynamic": True}],
                [
                    {"name": "y", "dtype": "float32", "shape": [2], "dynamic": True},
                    {"name": "output_1", "dtype": "float32", "shape": [2], "dynamic": True},
                ],
                contracts.DeploymentConfig(
                    profile="mini", policy="device-resident", state=(("x", "output_1"),)
                ),
            )

        # Mixed dynamic + concrete annotations on same repeated name (`retcheck45` item 1):
        # static extractor must defer (`None`).
        fx = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
        y_unk = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None])
        y_two = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
        m_mix = _checked_model(
            [helper.make_node("Abs", ["x"], ["y"])],
            "dyn_mix",
            [fx],
            [y_unk, y_two],
        )
        self.assertIsNone(pipeline._try_extract_static_program(m_mix))

    def test_public_namespace_and_old_keys_preserved(self):
        # Distinct names (including adversarial spellings) keep exact legacy names.
        unique = ["@region/0", "y/0:1", "café", "output_-1", "input_0"]
        self.assertEqual(pipeline._project_onnx_output_names(unique), unique)

        # Separate input/output namespaces: input named `output_0` does not reserve output `output_0`.
        cfg = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("output_0", "output_0"),)
        )
        self.assertEqual(pipeline._onnx_state_options(cfg, ["output_0"], ["output_0", "output_0"]), ["--state=0:0"])
        cfg_second = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("output_0", "output_1"),)
        )
        self.assertEqual(
            pipeline._onnx_state_options(cfg_second, ["output_0"], ["output_0", "output_0"]),
            ["--state=0:1"],
        )
        # No torch imported in pure CPU test path.
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
