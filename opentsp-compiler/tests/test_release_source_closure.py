"""Build source and SDK extension omissions must fail before qualification."""
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest



class SourceDistributionClosure(unittest.TestCase):
    def archive(self, destination, *, source=True, runner=True):
        files = {'pyproject.toml': '', 'tools/release.sh': '',
                 'compiler/CMakeLists.txt': 'add_llvm_executable(check test/regression.cpp)\n'
                     'add_test(NAME ir COMMAND "${PROJECT_SOURCE_DIR}/../tests/compiler_ir_check.py")\n'}
        if source: files['compiler/test/regression.cpp'] = 'int main() { return 0; }'
        if runner: files['tests/compiler_ir_check.py'] = 'pass'
        with tarfile.open(destination, 'w:gz') as archive:
            for name, value in files.items():
                payload = value.encode()
                info = tarfile.TarInfo('component/'+name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

    def test_cpp_regression_and_python_ctest_runner_must_ship(self):
        from tspc._release import verify_sdist as verify
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/'source.tar.gz'
            self.archive(archive)
            report = verify(archive)
            self.assertTrue(report['passed'])
            self.assertIn('compiler/test/regression.cpp', report['source_dependencies'])
            for missing in ('source', 'runner'):
                self.archive(archive, **{missing: False})
                with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, 'missing'):
                    verify(archive)


class SdkExtensionClosure(unittest.TestCase):
    def test_overlapping_extension_contexts_remain_verifiable_after_complete_application(self):
        from tspc import _release as module
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); tree, docs = root/'sdk', root/'docs'
            tree.mkdir(); docs.mkdir()
            subprocess.run(['git', 'init', '-q', str(tree)], check=True)
            target = tree/'shared.txt'; target.write_text('header\nold\nfooter\n')
            states = [('old\n', 'kv\n'), ('kv\n', 'kv\ncompiled\n'),
                      ('kv\ncompiled\n', 'kv\ncompiled\nreprogram\n')]
            for name, (before, after) in zip(module.SDK_EXTENSIONS, states, strict=True):
                import difflib
                patch = ''.join(difflib.unified_diff(('header\n'+before+'footer\n').splitlines(True),
                    ('header\n'+after+'footer\n').splitlines(True), fromfile='a/shared.txt', tofile='b/shared.txt'))
                (docs/name).write_text(patch)
            module.apply_sdk_extensions(tree, docs)
            expected = target.read_bytes()
            again = module.apply_sdk_extensions(tree, docs)
            self.assertTrue(all(item['already_present'] for item in again['extensions']))
            self.assertEqual(target.read_bytes(), expected)
            last = docs/module.SDK_EXTENSIONS[-1]
            subprocess.run(['git', '-C', str(tree), 'apply', '--reverse', str(last)], check=True)
            partial = module.apply_sdk_extensions(tree, docs)
            self.assertEqual([item['already_present'] for item in partial['extensions']], [True, True, False])
            self.assertEqual(target.read_bytes(), expected)

    def fixture(self, root):
        from tspc import _release as module
        tree, docs = root/'sdk', root/'docs'
        tree.mkdir(); docs.mkdir()
        subprocess.run(['git', 'init', '-q', str(tree)], check=True)
        for index, name in enumerate(module.SDK_EXTENSIONS):
            (tree/f'file{index}.txt').write_text('old\n')
            (docs/name).write_text(f'--- a/file{index}.txt\n+++ b/file{index}.txt\n@@ -1 +1 @@\n-old\n+new\n')
        return module, tree, docs

    def test_complete_extensions_apply_and_can_be_verified_when_partly_present(self):
        with tempfile.TemporaryDirectory() as directory:
            module, tree, docs = self.fixture(Path(directory))
            first = module.apply_sdk_extensions(tree, docs)
            self.assertEqual(len(first['extensions']), 3)
            self.assertFalse(any(item['already_present'] for item in first['extensions']))
            again = module.apply_sdk_extensions(tree, docs)
            self.assertTrue(all(item['already_present'] for item in again['extensions']))
            (tree/'file2.txt').write_text('old\n')
            partial = module.apply_sdk_extensions(tree, docs)
            self.assertEqual([item['already_present'] for item in partial['extensions']], [True, True, False])

    def test_missing_or_incompatible_extension_refuses(self):
        for mutation in ('missing', 'incompatible'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                module, tree, docs = self.fixture(Path(directory))
                if mutation == 'missing': (docs/module.SDK_EXTENSIONS[-1]).unlink()
                else: (tree/'file2.txt').write_text('unexpected SDK version\n')
                before = {path.name: path.read_bytes() for path in tree.glob('*.txt')}
                with self.assertRaises((FileNotFoundError, subprocess.CalledProcessError)):
                    module.apply_sdk_extensions(tree, docs)
                self.assertEqual({path.name: path.read_bytes() for path in tree.glob('*.txt')}, before,
                                 'incompatible closure must be rejected before modifying earlier files')


if __name__ == '__main__': unittest.main()
