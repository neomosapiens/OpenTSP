"""Execute the exported native build recipe against an independent CMake project."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires the native qualification environment')
class IntegrationBuildRecipe(unittest.TestCase):
    def run_recipe(self, regression_status):
        from tspc import __file__ as package_file
        patch = (Path(package_file).parent/'docs'/'opentsp-project-integration.patch').read_text()
        section = patch.split('+++ b/tools/just/compiler.just\n', 1)[1].split('\ndiff --git ', 1)[0]
        recipe = '\n'.join(line[1:] for line in section.splitlines() if line.startswith('+'))
        body = recipe.split('compiler-build build_dir toolchain:\n', 1)[1].split('\n\n', 1)[0]
        self.assertTrue(body.strip(), 'empty native build recipe')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'opentsp-compiler'/'compiler'
            source.mkdir(parents=True)
            (source/'tool.cpp').write_text('int main() { return 0; }\n')
            (source/'regression.cpp').write_text(f'int main() {{ return {regression_status}; }}\n')
            (source/'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.16)
project(IntegrationBuildControl LANGUAGES CXX)
enable_testing()
add_executable(tspc-opt tool.cpp)
add_executable(tspc-sched tool.cpp)
add_executable(required-regression regression.cpp)
add_test(NAME required-regression COMMAND required-regression)
''')
            command = body.replace('{{build_dir}}', str(root/'build')).replace('{{toolchain}}', str(root/'dependency'))
            return subprocess.run(['bash', '-eu', '-c', command], cwd=root, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)

    def test_exported_recipe_builds_and_runs_ctest_dependencies(self):
        result = self.run_recipe(0)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('100% tests passed', result.stdout)

    def test_exported_recipe_propagates_a_real_native_regression_failure(self):
        result = self.run_recipe(1)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('required-regression', result.stdout)
        self.assertIn('***Failed', result.stdout, 'the adverse control must execute, not merely be missing')


if __name__ == '__main__': unittest.main()
