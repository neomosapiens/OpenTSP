"""Parsing failures must not silently switch to a different contract parser."""
import builtins
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tspc import staged


SOURCE = '''module { func.func @main(%x: tensor<1x4xf32>
 {opentsp.name="x", opentsp.role="runtime"}, %w: tensor<4x4xf32>
 {opentsp.name="w", opentsp.role="weight", opentsp.dtype="e4m3"})
 -> tensor<1x4xf32> { return %x : tensor<1x4xf32> } }'''


class StagedParser(unittest.TestCase):
    def test_native_failure_preserves_stage_identity_and_missing_tool_type(self):
        from tspc.compilation import NativeCompilationError, StageCompilationError, stage_key
        stage = {'mesh': 'm', 'mode': 'cutter'}
        plan = {'stages': [stage], 'meshes': [{'name': 'm', 'axes': [{'name': 'tp', 'size': 1}]}]}
        result = SimpleNamespace(returncode=81, stdout='', stderr='intentional SRAM overflow')
        with patch.object(staged.subprocess, 'run', return_value=result):
            with self.assertRaises(StageCompilationError) as error:
                staged._run_stage_checked(['scheduler'], plan, stage, 2)
        self.assertEqual(error.exception.stage_id, 0)
        self.assertEqual(error.exception.signature, stage_key(first_layer=0, end_layer=2,
                         mode='cutter', shared_head=True))
        self.assertIsInstance(error.exception.cause, NativeCompilationError)
        self.assertEqual(error.exception.cause.returncode, 81)
        with patch.object(staged.subprocess, 'run', side_effect=FileNotFoundError('missing tool')):
            with self.assertRaises(FileNotFoundError):
                staged._run_stage_checked(['scheduler'], plan, stage, 2)

    def test_absent_bindings_use_explicit_lightweight_parser(self):
        original = builtins.__import__
        def missing(name, *args, **kwargs):
            if name == 'mlir' or name.startswith('mlir.'):
                raise ModuleNotFoundError('missing optional mlir', name='mlir')
            return original(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=missing):
            args, outs, _ = staged._parse_func_specs(SOURCE)
            self.assertEqual(args[1], ('w', [4, 4], 'f8E4M3FN', 'weight'))
            self.assertEqual(outs, [([1, 4], 'f32')])
            self.assertEqual(staged._discover_stage_ids('tsp_part.stage = 2 tsp_part.stage = 7'), [2, 7])

    def test_available_parser_failure_is_not_hidden(self):
        original = builtins.__import__
        class Context:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
        def fail(text):
            raise ValueError('invalid MLIR at source location')
        ir = SimpleNamespace(Context=Context, Module=SimpleNamespace(parse=fail))
        hlo = SimpleNamespace(register_dialect=lambda _: None)
        def mocked(name, *args, **kwargs):
            if name == 'mlir':
                return SimpleNamespace(ir=ir)
            if name == 'mlir.dialects':
                return SimpleNamespace(stablehlo=hlo)
            return original(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=mocked), patch.object(
                staged, '_parse_func_specs_regex', side_effect=AssertionError('fallback must not run')):
            for parse in (staged._parse_func_specs, staged._discover_stage_ids):
                with self.subTest(parse=parse.__name__), self.assertRaisesRegex(ValueError, 'invalid MLIR'):
                    parse(SOURCE)


if __name__ == '__main__':
    unittest.main()
