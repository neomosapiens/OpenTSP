"""Cache provenance includes the Python compiler that shapes native input."""
from pathlib import Path
import tempfile
import unittest


class CompilationIdentity(unittest.TestCase):
    def test_native_diagnostic_files_preserve_success_and_failure_capture(self):
        import os
        import sys
        from unittest.mock import patch
        from tspc.compilation import NativeCompilationError
        from tspc.staged import _run_checked
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, TSPC_NATIVE_LOG_DIR=root):
            for code in (0, 7):
                command = [sys.executable, '-c',
                    f'import sys; print(sys.stdin.read()); print("native diagnostic", file=sys.stderr); sys.exit({code})']
                if code:
                    with self.assertRaises(NativeCompilationError) as failure:
                        _run_checked(command, 'source program')
                    result = failure.exception
                else:
                    result = _run_checked(command, 'source program')
                self.assertEqual(result.stdout, 'source program\n')
                self.assertEqual(result.stderr, 'native diagnostic\n')
            logs = list(Path(root).glob('*.stderr.log'))
            self.assertEqual(len(logs), 2)
            self.assertTrue(all(path.read_text() == 'native diagnostic\n' for path in logs))

    def test_python_identity_is_path_independent_and_tracks_sources(self):
        from tspc.compilation import python_identity
        with tempfile.TemporaryDirectory() as root:
            left,right=(Path(root)/name for name in ('left','right'))
            for directory in (left,right):
                (directory/'nested').mkdir(parents=True)
                (directory/'a.py').write_text('a=1\n')
                (directory/'nested'/'b.py').write_text('b=2\n')
            digest=python_identity(left)
            self.assertEqual(len(digest),64)
            self.assertEqual(digest,python_identity(right))
            (right/'notes.md').write_text('irrelevant')
            self.assertEqual(digest,python_identity(right))
            (right/'nested'/'b.py').write_text('b=3\n')
            self.assertNotEqual(digest,python_identity(right))
            (right/'nested'/'b.py').write_text('b=2\n')
            (right/'c.py').write_text('c=4\n')
            self.assertNotEqual(digest,python_identity(right))


    def test_long_native_diagnostics_retain_the_root_error_and_full_stderr(self):
        from tspc.compilation import NativeCompilationError
        diagnostic='model.mlir:1:1: error: invalid logical mesh\n'+'module operation dump\n'*1000+'final note'
        error=NativeCompilationError(['opt'],1,'',diagnostic)
        self.assertIn('error: invalid logical mesh',str(error))
        self.assertIn('final note',str(error))
        self.assertLess(len(str(error)),6000)
        self.assertEqual(error.stderr,diagnostic)


if __name__=='__main__':unittest.main()
