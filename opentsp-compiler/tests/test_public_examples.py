"""Execute documented examples from the installed component resource tree."""
from importlib.resources import files
import os
import subprocess
import sys
import unittest


@unittest.skipUnless(all(os.environ.get(key) for key in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM")),
                     "requires native compiler, matching StableHLO and ISS release environment")
class PublicExamples(unittest.TestCase):
    def test_all_packaged_compile_run_examples(self):
        for name in ("stateless", "recurrent", "decoder", "onnx_qdq"):
            with self.subTest(example=name):
                path = files("tspc") / "docs" / "examples" / f"{name}.py"
                result = subprocess.run([sys.executable, str(path)], text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue(result.stdout.strip(), "example emitted no execution result")


if __name__ == "__main__":
    unittest.main()
