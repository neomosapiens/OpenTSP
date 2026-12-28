"""Regression tests confirming `tspc.tile_ref` defers `opentsp_tools.programs.numerics` until needed."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path and (ROOT / "tspc").is_dir():
    sys.path.insert(0, str(ROOT))

from tspc import machine, tile_ref  # noqa: E402


class TileRefLazyImportsTests(unittest.TestCase):
    def test_control_plane_imports_do_not_load_opentsp_tools(self):
        tspc_root = str(Path(machine.__file__).resolve().parents[1])
        env = dict(os.environ)
        env.pop("PYTHONOPTIMIZE", None)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{tspc_root}{os.pathsep}{existing}" if existing else tspc_root
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import sys\n"
            "if not __debug__:\n"
            "    raise SystemExit('PYTHONOPTIMIZE must be disabled')\n"
            "import tspc.tile_ref, tspc.runtime, tspc.handoff, tspc.executor, tspc.staged\n"
            "import opentsp_adapters.compiled_chip\n"
            "loaded = [k for k in sys.modules if k == 'opentsp_tools' or k.startswith('opentsp_tools.')]\n"
            "if loaded:\n"
            "    raise SystemExit(f'unexpected eager opentsp_tools import: {loaded}')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-u", "-B", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")

    def test_pure_layout_and_integer_helpers_work_without_numerics_import(self):
        machine.use("ref")
        vl = tile_ref.VL
        v = tile_ref.vec([1.0, 2.0, 3.0], tile_ref.F32)
        self.assertEqual(v.shape, (vl,))
        self.assertEqual(v.dtype, np.float32)
        self.assertEqual(tile_ref.shift(v, 1)[1], 1.0)
        self.assertEqual(tile_ref.shift(v, 1)[0], 0.0)
        e4 = tile_ref.to_e4m3(np.array([0.0, 1.0, 448.0, 1e9, np.nan], np.float32))
        self.assertEqual(e4[4], 0x7F)
        w = np.eye(4, dtype=np.int8)
        x = np.zeros(vl, dtype=np.int8)
        x[:4] = [3, -2, 5, 7]
        out = tile_ref.matvec(w, x)
        self.assertEqual(out.dtype, np.int32)
        self.assertEqual(out[:4].tolist(), [3, -2, 5, 7])
        self.assertEqual(tile_ref.convert(tile_ref.E4M3, tile_ref.E4M3, e4).tolist(), e4.tolist())

    def test_numerics_operations_fail_loudly_when_opentsp_tools_is_absent(self):
        # Always verify all 7 missing-dependency paths in a clean -I -S child rooted
        # only in genuine tspc and numpy package directories (no fake modules or hooks).
        tspc_root = str(Path(machine.__file__).resolve().parents[1])
        np_parent = str(Path(np.__file__).resolve().parent.parent)
        self.assertFalse(
            (Path(np_parent) / "opentsp_tools").exists(),
            f"numpy site directory unexpectedly contains opentsp_tools: {np_parent}",
        )
        child_env = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        code = (
            "import importlib.util, json, sys\n"
            "if not __debug__:\n"
            "    raise SystemExit('PYTHONOPTIMIZE must be disabled')\n"
            f"sys.path.extend([{tspc_root!r}, {np_parent!r}])\n"
            "spec = importlib.util.find_spec('opentsp_tools')\n"
            "pre_clean = 'opentsp_tools' not in sys.modules\n"
            "import numpy as np\n"
            "from tspc import machine, tile_ref\n"
            "post_import_clean = 'opentsp_tools' not in sys.modules\n"
            "machine.use('ref')\n"
            "a = np.zeros(tile_ref.VL, np.float32)\n"
            "results = {}\n"
            "for label, fn in (\n"
            "    ('N', lambda: tile_ref.N),\n"
            "    ('add', lambda: tile_ref.add(a, a)),\n"
            "    ('exp', lambda: tile_ref.exp(a)),\n"
            "    ('from_e4m3', lambda: tile_ref.from_e4m3(np.zeros(4, np.uint8))),\n"
            "    ('select', lambda: tile_ref.select(np.ones(4, np.float32), a[:4], a[:4])),\n"
            "    ('matvec_f16', lambda: tile_ref.matvec(np.zeros((4, 4), np.float16), np.zeros(tile_ref.VL, np.float16))),\n"
            "    ('reduce', lambda: tile_ref.reduce('add', a)),\n"
            "):\n"
            "    try:\n"
            "        fn()\n"
            "        results[label] = {'raised': False}\n"
            "    except BaseException as exc:\n"
            "        results[label] = {'raised': True, 'type': type(exc).__name__, 'name': getattr(exc, 'name', None), 'msg': str(exc)}\n"
            "print(json.dumps({'find_spec_none': spec is None, 'pre_clean': pre_clean, 'post_import_clean': post_import_clean, 'results': results}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-u", "-B", "-I", "-S", "-c", code],
            env=child_env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["find_spec_none"], payload)
        self.assertTrue(payload["pre_clean"], payload)
        self.assertTrue(payload["post_import_clean"], payload)
        for label in ("N", "add", "exp", "from_e4m3", "select", "matvec_f16", "reduce"):
            with self.subTest(op=label):
                entry = payload["results"][label]
                self.assertTrue(entry.get("raised"), f"{label} did not raise: {entry}")
                self.assertEqual(entry.get("type"), "ModuleNotFoundError", entry)
                self.assertEqual(entry.get("name"), "opentsp_tools", entry)

        # When opentsp_tools IS genuinely installed in the parent environment, also
        # verify its real origin and exercise every operation with exact known controls.
        spec = importlib.util.find_spec("opentsp_tools")
        if spec is not None:
            self.assertIsNotNone(spec.origin)
            self.assertTrue(hasattr(tile_ref.N, "binary"))
            machine.use("ref")
            z = tile_ref.zeros(tile_ref.F32)
            a = tile_ref.vec([1.5, -2.0], tile_ref.F32)
            b = tile_ref.vec([2.5, 5.0], tile_ref.F32)
            self.assertEqual(tile_ref.add(a, b)[:2].tolist(), [4.0, 3.0])
            self.assertEqual(tile_ref.exp(z)[:1].tobytes(), np.float32(1.0).tobytes())
            fe = tile_ref.from_e4m3(np.array([0x00, 0x38, 0x7E, 0x7F], np.uint8))
            self.assertEqual(fe[:3].tolist(), [0.0, 1.0, 448.0])
            self.assertTrue(np.isnan(fe[3]))
            self.assertEqual(
                tile_ref.select(np.array([1.0, 0.0], np.float32), a[:2], b[:2]).tolist(),
                [1.5, 5.0],
            )
            w = np.zeros((2, 2), np.float16)
            w[0, 0] = 2.0
            w[1, 1] = -3.0
            x = tile_ref.zeros(tile_ref.F16)
            x[:2] = [4.0, 5.0]
            self.assertEqual(tile_ref.matvec(w, x)[:2].tolist(), [8.0, -15.0])
            r = tile_ref.zeros(tile_ref.F32)
            r[:16] = 1.0
            self.assertEqual(tile_ref.reduce("add", r)[0].item(), 16.0)


if __name__ == "__main__":
    unittest.main()
