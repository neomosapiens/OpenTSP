"""Focused offline CPU tests for `_graph_contract.verify_wiring` and `graph` storage dtype (zero mocks)."""
import sys
import unittest

from mlir import ir
from mlir.dialects import stablehlo

from tspc import _graph_contract, graph
from tspc.faults import AdmissionError


def _strict_parse_verify(text):
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = False
        stablehlo.register_dialect(ctx)
        mod = ir.Module.parse(text, context=ctx)
        if not mod.operation.verify():
            raise AssertionError("strict MLIR verify failed")


class GraphContractAndDtypeTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_verify_wiring_strict_mlir_and_tamper_controls(self):
        m_ok = """module {
  func.func private @decomp(%a: tensor<2xf32>, %b: tensor<2xf32>) -> tensor<2xf32> {
    %s = stablehlo.add %a, %b : tensor<2xf32>
    return %s : tensor<2xf32>
  }
  func.func @main(%x: tensor<2xf32> {opentsp.name = "x", opentsp.role = "runtime"},
                  %w: tensor<2xf32> {opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = "e4m3"})
                  -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) {
    %c = stablehlo.constant dense<1.0> : tensor<2xf32>
    %a = stablehlo.add %x, %x : tensor<2xf32>
    %b = stablehlo.composite "opentsp.quantized_linear" %a, %w {decomposition = @decomp} : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    return %b, %b, %c, %x : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
  }
}"""
        _strict_parse_verify(m_ok)
        g_ok = {
            "source_sha256": "s",
            "normalized_sha256": "n",
            "arguments": [
                {"name": "x", "role": "runtime"},
                {"name": "w", "role": "weight", "storage_dtype": "e4m3"},
            ],
            "output_names": ["o0", "o1", "o2", "o3"],
            "output_specs": [{"shape": [2], "dtype": "f32"}] * 4,
            "nodes": [
                {"op": "stablehlo.add", "inputs": ["arg:0"], "outputs": ["node:0:0"], "source": "k0", "deployment": "d0"},
                {"op": "stablehlo.composite", "semantic_name": "opentsp.quantized_linear", "inputs": ["node:0:0", "arg:1"], "outputs": ["node:1:0"], "source": "k1", "deployment": "d1"},
                {"op": "stablehlo.constant", "inputs": [], "outputs": ["node:2:0"], "source": "k2", "deployment": "d2"},
            ],
            "outputs": ["node:1:0", "node:1:0", "node:2:0", "arg:0"],
            "index_outputs": [],
            "artifacts": {"k0": "h0", "d0": "hd0", "k1": "h1", "d1": "hd1", "k2": "h2", "d2": "hd2"},
        }
        _graph_contract.verify_wiring(m_ok, g_ok)

        # execution_record binds ABI digest tightly.
        rec1 = _graph_contract.execution_record(g_ok)
        g_tamper_dt = {
            **g_ok,
            "arguments": [g_ok["arguments"][0], {"name": "w", "role": "weight", "storage_dtype": "f16"}],
        }
        rec2 = _graph_contract.execution_record(g_tamper_dt)
        self.assertNotEqual(rec1["abi"], rec2["abi"])

        # Zero-size tensor passes strict parse + verify_wiring.
        m_zero = """module {
  func.func @main(%x: tensor<0x2xf32> {opentsp.name = "x", opentsp.role = "runtime"}) -> tensor<0x2xf32> {
    return %x : tensor<0x2xf32>
  }
}"""
        _strict_parse_verify(m_zero)
        _graph_contract.verify_wiring(
            m_zero,
            {"arguments": [{"name": "x", "role": "runtime"}], "nodes": [], "outputs": ["arg:0"]},
        )

        # Real fxset38 `fxlit_f64_add_eps` emitted function embedded verbatim
        # (296 bytes, SHA-256 f6a4ba296c6eef30b116b1dd53084302381bc4a6c4ae05bca11cc42bea696bb3).
        fx_mlir = (
            "module @opentsp_step {\n"
            '  func.func public @main(%x: tensor<2xf64> {opentsp.role = "runtime", opentsp.name = "x"}) -> (tensor<2xf64>) {\n'
            "    %v0 = stablehlo.constant dense<1.00000000000000022e+00> : tensor<2xf64>\n"
            "    %v1 = stablehlo.add %x, %v0 : tensor<2xf64>\n"
            "    return %v1 : tensor<2xf64>\n"
            "  }\n"
            "}\n"
        )
        _strict_parse_verify(fx_mlir)
        _graph_contract.verify_wiring(
            fx_mlir,
            {
                "arguments": [{"name": "x", "role": "runtime"}],
                "nodes": [{"op": "stablehlo.add", "inputs": ["arg:0"], "outputs": ["node:0:0"]}],
                "outputs": ["node:0:0"],
            },
        )

        # Tamper controls must raise AdmissionError.
        bad_cases = [
            ("dual_prefix", m_ok.replace('opentsp.name = "x"', 'opentsp.name = "x", porbeagle.name = "z"'), g_ok),
            ("porbeagle_dtype", m_ok.replace('opentsp.dtype = "e4m3"', 'porbeagle.dtype = "e4m3"'), g_ok),
            ("dropped_storage_dtype", m_ok.replace(', opentsp.dtype = "e4m3"', ""), g_ok),
            ("changed_storage_dtype", m_ok.replace('opentsp.dtype = "e4m3"', 'opentsp.dtype = "f16"'), g_ok),
            ("unexpected_storage_dtype", m_ok, {**g_ok, "arguments": [g_ok["arguments"][0], {"name": "w", "role": "weight"}]}),
            ("swapped_operands", m_ok, {**g_ok, "nodes": [g_ok["nodes"][0], {**g_ok["nodes"][1], "inputs": ["arg:1", "node:0:0"]}, g_ok["nodes"][2]]}),
            ("reordered_return", m_ok, {**g_ok, "outputs": ["node:2:0", "node:1:0", "node:1:0", "arg:0"]}),
            ("wrong_semantic_name", m_ok, {**g_ok, "nodes": [g_ok["nodes"][0], {**g_ok["nodes"][1], "semantic_name": "opentsp.other"}, g_ok["nodes"][2]]}),
            ("role_tamper", m_ok, {**g_ok, "arguments": [{"name": "x", "role": "weight"}, g_ok["arguments"][1]]}),
        ]
        for label, bm, bg in bad_cases:
            with self.subTest(tamper=label):
                with self.assertRaises(AdmissionError):
                    _graph_contract.verify_wiring(bm, bg)

    def test_direct_graph_outlining_preserves_storage_dtype_and_requires_native_opt(self):
        # Invoke real private production helpers directly on strictly verified MLIR (zero mocks).
        m_e4m3 = """module {
  func.func @main(%x: tensor<1x2xf32> {opentsp.name = "x", opentsp.role = "runtime"},
                  %w: tensor<1x2xf32> {opentsp.name = "w", opentsp.role = "weight", opentsp.dtype = "e4m3"})
                  -> tensor<1x2xf32> {
    %r = stablehlo.add %x, %w : tensor<1x2xf32>
    return %r : tensor<1x2xf32>
  }
}"""
        _strict_parse_verify(m_e4m3)
        args = graph._parse_graph_arguments(m_e4m3)
        out_g = graph._outline_normalized_graph(m_e4m3, m_e4m3, args, profile="mini")
        self.assertNotIn("storage_dtype", out_g["arguments"][0])
        self.assertEqual(out_g["arguments"][1]["storage_dtype"], "e4m3")
        self.assertEqual(out_g["nodes"][0]["input_specs"][1]["storage_dtype"], "e4m3")
        ksrc = out_g["nodes"][0]["source"]
        self.assertIn('opentsp.dtype = "e4m3"', ksrc)
        _strict_parse_verify(ksrc)
        _graph_contract.verify_wiring(out_g["normalized_ir"], out_g)

        # Invalid storage dtype metadata refused cleanly at real argument parsing.
        for label, bad_src in [
            ("porbeagle_dtype", m_e4m3.replace("opentsp.dtype", "porbeagle.dtype")),
            ("empty_dtype", m_e4m3.replace('opentsp.dtype = "e4m3"', 'opentsp.dtype = ""')),
            ("non_str_dtype", m_e4m3.replace('opentsp.dtype = "e4m3"', "opentsp.dtype = 1 : i32")),
            ("rt_dtype", m_e4m3.replace('opentsp.role = "runtime"', 'opentsp.role = "runtime", opentsp.dtype = "e4m3"')),
            ("bogus_dtype", m_e4m3.replace('opentsp.dtype = "e4m3"', 'opentsp.dtype = "bf16"')),
        ]:
            with self.subTest(bad=label):
                _strict_parse_verify(bad_src)
                with self.assertRaises(ValueError):
                    graph._parse_graph_arguments(bad_src)

        # Zero-size tensor rejected by positive static shape contract.
        m_zero = """module {
  func.func @main(%x: tensor<0x2xf32> {opentsp.name = "x", opentsp.role = "runtime"}) -> tensor<0x2xf32> {
    return %x : tensor<0x2xf32>
  }
}"""
        _strict_parse_verify(m_zero)
        with self.assertRaisesRegex(ValueError, "positive static"):
            graph._parse_graph_arguments(m_zero)

        # Public `outline_tensor_graph` still strictly requires true native `tspc-opt`.
        with self.assertRaises(FileNotFoundError):
            graph.outline_tensor_graph(m_e4m3, "/nonexistent/tspc-opt", profile="mini")


if __name__ == "__main__":
    unittest.main()
