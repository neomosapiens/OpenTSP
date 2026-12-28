"""CPU tests for StableHLO positional output/input name projection in pipeline._validate_stablehlo_ir0."""

import sys
import unittest

import numpy as np
from mlir import ir
from mlir.dialects import stablehlo

from tspc import _native_abi, contracts, pipeline


def _verify_stablehlo_source(src):
    with ir.Context() as ctx:
        if ctx.allow_unregistered_dialects:
            raise AssertionError("source StableHLO verification must forbid unregistered dialects")
        stablehlo.register_dialect(ctx)
        mod = ir.Module.parse(src, context=ctx)
        if not mod.operation.verify():
            raise AssertionError("source StableHLO module failed verify()")


def _format_port(port):
    parts = [
        f"ordinal = {port['ordinal']} : i64",
        f"type = {port['type']}",
        f'role = "{port["role"]}"',
    ]
    if "name_raw" in port:
        parts.append(f'name = {port["name_raw"]}')
    elif "name" in port:
        parts.append(f'name = "{port["name"]}"')
    return "{" + ", ".join(parts) + "}"


def _make_ir0(in_ports, out_ports, ret_types, *, arg_attrs=None, ret_operands=None):
    ins = ", ".join(_format_port(p) for p in in_ports)
    outs = ", ".join(_format_port(p) for p in out_ports)
    arg_strs = []
    for i, p in enumerate(in_ports):
        if arg_attrs and i < len(arg_attrs) and arg_attrs[i]:
            arg_strs.append(f"%a{i}: {p['type']} {arg_attrs[i]}")
        else:
            arg_strs.append(f"%a{i}: {p['type']}")
    args = ", ".join(arg_strs)
    rt = ", ".join(ret_types)
    rv = ", ".join(ret_operands if ret_operands is not None else ["%a0" for _ in ret_types])
    return (
        f"module attributes {{tsp.program = {{entry = @main}}}} {{\n"
        f"  func.func @main({args}) -> ({rt}) "
        f"attributes {{tsp.signature = {{inputs = [{ins}], outputs = [{outs}]}}}} {{\n"
        f"    return {rv} : {rt}\n"
        f"  }}\n"
        f"}}\n"
    )


def _port_types(ports):
    return [{"name": p["name"]} if "name" in p else {} for p in ports]


def _abi_names(ports, direction):
    pt = _port_types(ports)
    return _native_abi._resolve_root_names(_native_abi.parse_tree(None, pt), pt, direction)


class StableHloOutputNameProjectionTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])
        self.assertNotIn("torch", sys.modules)

    def test_partial_anonymous_outputs_match_native_abi_and_state_ordinals(self):
        cases = [
            (
                "anon_then_output_0",
                """
module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x"}) -> (tensor<2xf32>, tensor<2xf32> {opentsp.name = "output_0"}) {
    return %x, %x : tensor<2xf32>, tensor<2xf32>
  }
}
""",
                [
                    {"ordinal": 0, "type": "tensor<2xf32>", "role": "data"},
                    {"ordinal": 1, "type": "tensor<2xf32>", "role": "data", "name": "output_0"},
                ],
                ["output_0_1", "output_0"],
            ),
            (
                "output_1_anon_output_1_1",
                """
module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x"}) -> (tensor<2xf32> {opentsp.name = "output_1"}, tensor<2xf32>, tensor<2xf32> {opentsp.name = "output_1_1"}) {
    return %x, %x, %x : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
  }
}
""",
                [
                    {"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name": "output_1"},
                    {"ordinal": 1, "type": "tensor<2xf32>", "role": "data"},
                    {"ordinal": 2, "type": "tensor<2xf32>", "role": "data", "name": "output_1_1"},
                ],
                ["output_1", "output_1_2", "output_1_1"],
            ),
            (
                "anon_output_0_output_0_1",
                """
module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x"}) -> (tensor<2xf32>, tensor<2xf32> {opentsp.name = "output_0"}, tensor<2xf32> {opentsp.name = "output_0_1"}) {
    return %x, %x, %x : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
  }
}
""",
                [
                    {"ordinal": 0, "type": "tensor<2xf32>", "role": "data"},
                    {"ordinal": 1, "type": "tensor<2xf32>", "role": "data", "name": "output_0"},
                    {"ordinal": 2, "type": "tensor<2xf32>", "role": "data", "name": "output_0_1"},
                ],
                ["output_0_2", "output_0", "output_0_1"],
            ),
            (
                "chain_x_anon_output_1_anon_output_1_1",
                """
module {
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x"}) -> (tensor<2xf32> {opentsp.name = "x"}, tensor<2xf32>, tensor<2xf32> {opentsp.name = "output_1"}, tensor<2xf32>, tensor<2xf32> {opentsp.name = "output_1_1"}) {
    return %x, %x, %x, %x, %x : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
  }
}
""",
                [
                    {"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name": "x"},
                    {"ordinal": 1, "type": "tensor<2xf32>", "role": "data"},
                    {"ordinal": 2, "type": "tensor<2xf32>", "role": "data", "name": "output_1"},
                    {"ordinal": 3, "type": "tensor<2xf32>", "role": "data"},
                    {"ordinal": 4, "type": "tensor<2xf32>", "role": "data", "name": "output_1_1"},
                ],
                ["x", "output_1_2", "output_1", "output_3", "output_1_1"],
            ),
        ]
        in_ports = [{"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name": "x"}]
        for label, src, out_ports, expected_outs in cases:
            with self.subTest(case=label):
                _verify_stablehlo_source(src)
                ir0 = _make_ir0(in_ports, out_ports, ["tensor<2xf32>"] * len(out_ports))
                names = pipeline._validate_stablehlo_ir0(ir0, {}, None)
                self.assertEqual(names[0], ["x"])
                self.assertEqual(names[1], expected_outs)
                self.assertEqual(names[1], _abi_names(out_ports, "outputs"))

                # Every resolved public name must select its exact ordinal.
                for idx, pub_name in enumerate(expected_outs):
                    cfg = contracts.DeploymentConfig(
                        profile="mini",
                        policy="device-resident",
                        state=(("x", pub_name),),
                    )
                    self.assertEqual(pipeline._state_options(cfg, *names), [f"--state=0:{idx}"])

                # Nonexistent name must still be rejected.
                bad_cfg = contracts.DeploymentConfig(
                    profile="mini",
                    policy="device-resident",
                    state=(("x", "missing_port"),),
                )
                with self.assertRaises(contracts.CompilationError):
                    pipeline._state_options(bad_cfg, *names)

    def test_explicit_output_names_override_and_validation(self):
        in_ports = [{"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name": "x"}]
        out_ports = [
            {"ordinal": 0, "type": "tensor<2xf32>", "role": "data"},
            {"ordinal": 1, "type": "tensor<2xf32>", "role": "data", "name": "output_0"},
        ]
        ir0 = _make_ir0(in_ports, out_ports, ["tensor<2xf32>", "tensor<2xf32>"])

        # Valid override preserves exact caller order and binds state accurately.
        names = pipeline._validate_stablehlo_ir0(ir0, {}, ("second", "first"))
        self.assertEqual(names, (["x"], ["second", "first"]))
        cfg = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("x", "first"),)
        )
        self.assertEqual(pipeline._state_options(cfg, *names), ["--state=0:1"])

        # Invalid overrides rejected before state lookup.
        for bad in ("ab", b"ab", bytearray(b"ab"), ["only_one"], ["a", "b", "c"], ["dup", "dup"], ["", "ok"], [1, "ok"]):
            with self.subTest(override=bad):
                with self.assertRaises(ValueError):
                    pipeline._validate_stablehlo_ir0(ir0, {}, bad)

    def test_malformed_ir0_explicit_names_rejected(self):
        in_ports = [{"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name": "x"}]
        dup_outs = [
            {"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name": "y"},
            {"ordinal": 1, "type": "tensor<2xf32>", "role": "data", "name": "y"},
        ]
        ir0_dup_out = _make_ir0(in_ports, dup_outs, ["tensor<2xf32>", "tensor<2xf32>"])
        with self.assertRaises(ValueError):
            pipeline._validate_stablehlo_ir0(ir0_dup_out, {}, None)
        # Even with caller output_names override, duplicate explicit IR-0 names are rejected (matches _native_abi).
        with self.assertRaises(ValueError):
            pipeline._validate_stablehlo_ir0(ir0_dup_out, {}, ["a", "b"])

        empty_out = [{"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name": ""}]
        with self.assertRaises(ValueError):
            pipeline._validate_stablehlo_ir0(_make_ir0(in_ports, empty_out, ["tensor<2xf32>"]), {}, None)

        non_str_out = [{"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name_raw": "0 : i64"}]
        with self.assertRaises(ValueError):
            pipeline._validate_stablehlo_ir0(_make_ir0(in_ports, non_str_out, ["tensor<2xf32>"]), {}, None)

        dup_ins = [
            {"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name": "x"},
            {"ordinal": 1, "type": "tensor<2xf32>", "role": "data", "name": "x"},
        ]
        out_one = [{"ordinal": 0, "type": "tensor<2xf32>", "role": "data", "name": "y"}]
        with self.assertRaises(ValueError):
            pipeline._validate_stablehlo_ir0(_make_ir0(dup_ins, out_one, ["tensor<2xf32>"]), {}, None)

    def test_input_collision_and_weight_binding_match_native_abi(self):
        src = """
module {
  func.func @main(%x: tensor<2xf32>, %w: tensor<2xf32> {opentsp.name = "input_0", opentsp.role = "weight"}) -> (tensor<2xf32>, tensor<2xf32> {opentsp.name = "output_0"}) {
    %0 = stablehlo.add %x, %w : tensor<2xf32>
    return %0, %0 : tensor<2xf32>, tensor<2xf32>
  }
}
"""
        _verify_stablehlo_source(src)
        in_ports = [
            {"ordinal": 0, "type": "tensor<2xf32>", "role": "data"},
            {"ordinal": 1, "type": "tensor<2xf32>", "role": "weight", "name": "input_0"},
        ]
        out_ports = [
            {"ordinal": 0, "type": "tensor<2xf32>", "role": "data"},
            {"ordinal": 1, "type": "tensor<2xf32>", "role": "data", "name": "output_0"},
        ]
        ir0 = _make_ir0(in_ports, out_ports, ["tensor<2xf32>", "tensor<2xf32>"])
        w = np.array([1.0, 2.0], dtype=np.float32)
        names = pipeline._validate_stablehlo_ir0(ir0, {"input_0": w}, None)
        self.assertEqual(names[0], ["input_0_1", "input_0"])
        self.assertEqual(names[0], _abi_names(in_ports, "inputs"))
        self.assertEqual(names[1], ["output_0_1", "output_0"])
        self.assertEqual(names[1], _abi_names(out_ports, "outputs"))

        cfg = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("input_0_1", "output_0"),)
        )
        self.assertEqual(pipeline._state_options(cfg, *names), ["--state=0:1"])

        # Missing or wrong weight key fails cleanly.
        with self.assertRaises(ValueError):
            pipeline._validate_stablehlo_ir0(ir0, {}, None)
        with self.assertRaises(ValueError):
            pipeline._validate_stablehlo_ir0(ir0, {"input_0": w.astype(np.float16)}, None)

    def test_unsigned_bool_dynamic_and_required_attributes(self):
        # Unsigned + bool source verified under strict allow_unregistered_dialects=False.
        src_types = """
module {
  func.func @main(%u: tensor<3xui8> {opentsp.name = "u"}, %b: tensor<3xi1> {opentsp.name = "b"}) -> (tensor<3xui8>, tensor<3xi1> {opentsp.name = "output_0"}) {
    return %u, %b : tensor<3xui8>, tensor<3xi1>
  }
}
"""
        _verify_stablehlo_source(src_types)
        in_ports = [
            {"ordinal": 0, "type": "tensor<3xui8>", "role": "weight", "name": "u"},
            {"ordinal": 1, "type": "tensor<3xi1>", "role": "weight", "name": "b"},
        ]
        out_ports = [
            {"ordinal": 0, "type": "tensor<3xui8>", "role": "data"},
            {"ordinal": 1, "type": "tensor<3xi1>", "role": "data", "name": "output_0"},
        ]
        ir0 = _make_ir0(in_ports, out_ports, ["tensor<3xui8>", "tensor<3xi1>"], ret_operands=["%a0", "%a1"])
        names = pipeline._validate_stablehlo_ir0(
            ir0,
            {"u": np.array([1, 2, 255], np.uint8), "b": np.array([True, False, True], np.bool_)},
            None,
        )
        self.assertEqual(names, (["u", "b"], ["output_0_1", "output_0"]))

        # Unbound dynamic tensor with partial anonymous result names.
        src_dyn = """
module {
  func.func @main(%x: tensor<?x4xf32> {opentsp.name = "x"}) -> (tensor<?x4xf32>, tensor<?x4xf32> {opentsp.name = "output_0"}) {
    return %x, %x : tensor<?x4xf32>, tensor<?x4xf32>
  }
}
"""
        _verify_stablehlo_source(src_dyn)
        ir0_dyn = _make_ir0(
            [{"ordinal": 0, "type": "tensor<?x4xf32>", "role": "data", "name": "x"}],
            [
                {"ordinal": 0, "type": "tensor<?x4xf32>", "role": "data"},
                {"ordinal": 1, "type": "tensor<?x4xf32>", "role": "data", "name": "output_0"},
            ],
            ["tensor<?x4xf32>", "tensor<?x4xf32>"],
        )
        self.assertEqual(pipeline._validate_stablehlo_ir0(ir0_dyn, {}, None), (["x"], ["output_0_1", "output_0"]))

        # Missing required attributes fail closed.
        missing_sig = """
module attributes {tsp.program = {entry = @main}} {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    return %x : tensor<2xf32>
  }
}
"""
        with self.assertRaises(KeyError):
            pipeline._validate_stablehlo_ir0(missing_sig, {}, None)

    def test_onnx_and_state_options_preserved(self):
        cfg = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("x", "output_1_1"), ("z", "output_3"))
        )
        self.assertEqual(
            pipeline._onnx_state_options(cfg, ["x", "z"], ["x", "x", "output_1", "x"]),
            ["--state=0:1", "--state=1:3"],
        )
        # Raw _state_options itself stays unchanged.
        cfg_raw = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("x", "output_0"),)
        )
        self.assertEqual(pipeline._state_options(cfg_raw, ["x"], ["output_0", "output_0"]), ["--state=0:0"])


if __name__ == "__main__":
    unittest.main()
