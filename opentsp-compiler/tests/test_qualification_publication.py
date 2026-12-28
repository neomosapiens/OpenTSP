"""Preflight failures cannot retain a successful result from an earlier run."""
import argparse
import ast
import json
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


class QualificationPublication(unittest.TestCase):
    def test_every_early_bootstrap_entrypoint_supplies_its_actual_parser(self):
        discovered = []
        for path in Path(__file__).parent.glob('*.py'):
            module = ast.parse(path.read_text())
            for node in module.body:
                if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Name) and node.value.func.id == 'early_begin'):
                    continue
                options = {item.arg: item.value for item in node.value.keywords}
                self.assertIn('parser_factory', options, path.name)
                self.assertTrue(any(isinstance(item, ast.FunctionDef) and item.name == '_argument_parser'
                                    for item in module.body), path.name)
                discovered.append(path.name)
        self.assertGreaterEqual(len(discovered), 7, 'early-bootstrap entrypoints disappeared from discovery')

    def test_early_bootstrap_leaves_imports_help_and_noncampaign_arguments_untouched(self):
        from qualification_report import early_begin
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory)/'report.json'
            original = '{"passed": true, "earlier_run": true}\n'
            report.write_text(original)
            for options in (
                dict(enabled=False, argv=['--out', str(report)]),
                dict(enabled=True, argv=['--out', str(report), '--help']),
                dict(enabled=True, argv=['--out', str(report)], required_flag='--full'),
                dict(enabled=True, argv=['--', '--out', str(report)]),
                dict(enabled=True, argv=['--output', str(report)]),
            ):
                with self.subTest(options=options):
                    early_begin(output_flag='--out', tier='control', **options)
                    self.assertEqual(report.read_text(), original)

    def test_early_bootstrap_uses_the_last_exact_output_option_and_directory_suffix(self):
        from qualification_report import early_begin
        with tempfile.TemporaryDirectory() as directory:
            first, last = [Path(directory)/name for name in ('first.json', 'last.json')]
            for path in (first, last): path.write_text('{"passed": true}\n')
            early_begin(enabled=True, output_flag='--out', tier='control',
                        argv=['--out='+str(first), '--out', str(last)])
            self.assertIs(json.loads(first.read_text())['passed'], True)
            self.assertIs(json.loads(last.read_text())['passed'], False)
            work = Path(directory)/'new-work'
            early_begin(enabled=True, output_flag='--work', suffix='qualification.json',
                        tier='control', required_flag='--full', argv=['--full', '--work='+str(work)])
            self.assertIs(json.loads((work/'qualification.json').read_text())['passed'], False)

    def test_dependency_import_failure_cannot_retain_previous_success(self):
        here = Path(__file__).resolve().parent
        cases = (
            ('opentsp_contract_check.py', ['--full', '--work', '{root}'], 'qualification.json'),
            ('profile_matrix_check.py', ['--work', '{root}', '--out', '{out}'], 'report.json'),
            ('scaleout_check.py', ['--work', '{root}', '--out', '{out}'], 'report.json'),
            ('vllm_bundle_check.py', ['--bundle', 'unused', '--model', 'unused', '--out', '{out}'], 'report.json'),
            ('qwen35_final_reference.py', ['--base', 'unused', '--checkpoint', 'unused', '--policy', 'unused', '--out', '{root}'], 'quality.json'),
            ('qwen35_fidelity_validation.py', ['--bundle', 'unused', '--model', 'unused', '--policy', 'unused',
                '--state-policy', 'unused', '--reference', 'unused', '--out', '{root}'], 'report.json'),
            ('qwen35_pp16_realization.py', ['--base', 'unused', '--checkpoint', 'unused', '--work', '{root}'], 'report.json'),
        )
        for script, arguments, name in cases:
            with self.subTest(script=script), tempfile.TemporaryDirectory() as directory:
                report = Path(directory)/name
                report.write_text(json.dumps({'passed': True, 'stale': True}))
                argv = [sys.executable, '-S', str(here/script),
                        *[value.format(root=directory, out=report) for value in arguments]]
                env = dict(os.environ, PYTHONPATH=str(here.parent)+os.pathsep+str(here))
                result = subprocess.run(argv, cwd=directory, env=env, text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue('numpy' in result.stderr or 'torch' in result.stderr, result.stderr)
                current = json.loads(report.read_text())
                self.assertIs(current['passed'], False)
                self.assertNotIn('stale', current)

    def test_dash_and_negative_number_output_paths_invalidate_previous_success(self):
        here = Path(__file__).resolve().parent
        cases = (
            ('profile_matrix_check.py', ['--work', 'unused'], False),
            ('qwen35_fidelity_validation.py', ['--bundle', 'unused', '--model', 'unused',
                '--policy', 'unused', '--state-policy', 'unused', '--reference', 'unused'], True),
        )
        for spelling in ('-', '-1', '-.5'):
            parser = argparse.ArgumentParser()
            parser.add_argument('--out', type=Path)
            self.assertEqual(parser.parse_args(['--out', spelling]).out, Path(spelling))
            for script, arguments, directory_output in cases:
                with self.subTest(path=spelling, script=script), tempfile.TemporaryDirectory() as work:
                    output = Path(work)/spelling
                    if directory_output:
                        output.mkdir()
                    report = output/'report.json' if directory_output else output
                    report.write_text('{"passed":true,"stale":true}\n')
                    result = subprocess.run([sys.executable, '-S', str(here/script),
                        *arguments, '--out', spelling], cwd=work,
                        env=dict(os.environ, PYTHONPATH=str(here.parent)+os.pathsep+str(here)),
                        text=True, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('numpy', result.stderr)
                    current = json.loads(report.read_text())
                    self.assertIs(current['passed'], False)
                    self.assertNotIn('stale', current)

    def test_actual_cli_aliases_and_post_separator_help_data_invalidate_success(self):
        here = Path(__file__).resolve().parent
        cases = (
            ('qwen35_fidelity_validation.py', ['--bundle', 'unused', '--model', 'unused',
                '--policy', 'unused', '--state-policy', 'unused', '--reference', 'unused',
                '--ou', '{root}'], 'report.json'),
            ('opentsp_contract_check.py', ['--fu', '--wo', '{root}'], 'qualification.json'),
            ('vllm_bundle_check.py', ['--bundle', 'unused', '--model', 'unused', '--out', '{out}',
                '--', '--help'], 'report.json'),
        )
        for script, arguments, filename in cases:
            with self.subTest(script=script), tempfile.TemporaryDirectory() as work:
                report = Path(work)/filename
                report.write_text('{"passed":true,"stale":true}\n')
                result = subprocess.run([sys.executable, '-S', str(here/script),
                    *[a.format(root=work, out=report) for a in arguments]], cwd=work,
                    env=dict(os.environ, PYTHONPATH=str(here.parent)+os.pathsep+str(here)),
                    text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('numpy', result.stderr)
                current = json.loads(report.read_text())
                self.assertIs(current['passed'], False)
                self.assertNotIn('stale', current)

    def test_shared_cli_grammar_preserves_help_and_cannot_clobber_ambiguous_paths(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from qualification_report import early_begin
        def factory():
            parser = argparse.ArgumentParser()
            parser.add_argument('--out')
            parser.add_argument('--other')
            parser.add_argument('--count', type=int, choices=(1, 2), required=True)
            return parser
        with tempfile.TemporaryDirectory() as work:
            unrelated = Path(work)/'unrelated.bin'
            original = b'input bytes must survive ambiguous --o'
            unrelated.write_bytes(original)
            with redirect_stderr(StringIO()):
                early_begin(enabled=True, output_flag='--out', tier='control',
                    parser_factory=factory, argv=['--o', str(unrelated)])
            self.assertEqual(unrelated.read_bytes(), original)
            report = Path(work)/'report.json'
            report.write_text('{"passed":true}\n')
            with redirect_stdout(StringIO()), self.assertRaises(SystemExit) as stopped:
                early_begin(enabled=True, output_flag='--out', tier='control',
                    parser_factory=factory, argv=['--he', '--out', str(report)])
            self.assertEqual(stopped.exception.code, 0)
            self.assertIs(json.loads(report.read_text())['passed'], True)
            early_begin(enabled=True, output_flag='--out', tier='control',
                parser_factory=factory, argv=['--count', 'not-an-integer', '--ou', str(report)])
            self.assertIs(json.loads(report.read_text())['passed'], False)
            # Bootstrap relaxes only its fresh parser; the real parser still
            # owns all required/type/choice validation.
            action = next(a for a in factory()._actions if '--count' in a.option_strings)
            self.assertIs(action.type, int)
            self.assertTrue(action.required)
            self.assertEqual(action.choices, (1, 2))

    def test_every_campaign_invalidates_success_before_preflight(self):
        here = Path(__file__).resolve().parent
        cases = (
            ('opentsp_contract_check.py', ['--full', '--work', '{root}'], 'qualification.json', False),
            ('extended_check.py', ['--work', '{root}', '--out', '{out}'], 'report.json', False),
            ('model_quality_check.py', ['--model', '{root}', '--work', '{root}'], 'qualification.json', False),
            ('profile_matrix_check.py', ['--work', '{root}', '--out', '{out}'], 'report.json', False),
            ('scaleout_check.py', ['--work', '{root}', '--out', '{out}'], 'report.json', False),
            ('full_deployment_check.py', ['--bundle', 'unused', '--asm', 'unused', '--work', '{root}', '--out', '{out}'], 'report.json', True),
            ('vllm_bundle_check.py', ['--bundle', 'unused', '--model', 'unused', '--out', '{out}', 'filtered-test'], 'report.json', False),
            ('fast_check.py', ['--out', '{out}'], 'report.json', True),
            ('../tspc/driver_conformance.py', ['--work', '{root}', '--out', '{out}'], 'report.json', True),
        )
        for script, arguments, name, optimized in cases:
            with self.subTest(script=script), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)/name
                output.write_text(json.dumps({'passed': True, 'stale': True}))
                source = (Path(find_spec("tspc.driver_conformance").origin)
                          if script == "../tspc/driver_conformance.py" else here/script)
                module = ast.parse(source.read_text())
                if script == 'vllm_bundle_check.py':
                    body = next(n.body for n in module.body if isinstance(n, ast.If)
                                and '__main__' in ast.unparse(n.test))
                else:
                    body = [next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'main')]
                body = [n for n in module.body if isinstance(n, ast.FunctionDef)
                        and n.name == '_argument_parser'] + body
                namespace = dict(__name__='qualification_control', __file__=str(source),
                    argparse=argparse, json=json, os=os, Path=Path, shutil=shutil, sys=sys,
                    TSPC_ROOT=str(here.parent))
                if script == 'scaleout_check.py':
                    from types import SimpleNamespace
                    namespace['search'] = SimpleNamespace(DEFAULT_CACHE_DIR='unused')
                entry = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
                argv = [script, *[a.format(root=directory, out=output) for a in arguments]]
                env = dict.fromkeys(('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM', 'TSP_ISS'), '')
                with patch.object(sys, 'argv', argv), patch.dict(os.environ, env):
                    with self.assertRaises(SystemExit):
                        exec(compile(entry, str(source), 'exec', optimize=int(optimized)), namespace)
                        if script != 'vllm_bundle_check.py': namespace['main']()
                current = json.loads(output.read_text())
                self.assertFalse(current['passed'])
                self.assertNotIn('stale', current)


if __name__ == '__main__': unittest.main()
