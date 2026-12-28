"""Descriptive CPU regression tests for machine/profile portability, context isolation, and tile_ref/packing.

Uses pinned opentsp_tools/opentsp_reference CPU SDK modules via locator.env. No torch, no native compiler, no ISS.
"""
import contextvars
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest

import numpy as np

from tspc import machine, packing, tile_ref
from tspc.contracts import CompilationError


class _Wire:
    def __init__(self, name, dtype):
        self.name = name
        self.dtype = dtype


class _PackBuilder:
    def __init__(self, width, limit=16):
        self.width = width
        self.limit = limit
        self.args, self.ports, self.lines, self.origins, self.types, self.constants = [], [], [], [], {}, {}
        self.index, self.owner, self._n = 0, 0, 0

    def _nm(self):
        self._n += 1
        return f"%v{self._n}"

    def port(self, dt, lanes=None):
        nm = self._nm()
        p = {"dtype": dt} if lanes is None else {"dtype": dt, "lanes": lanes}
        w = _Wire(nm, dt)
        self.args.append(w)
        self.ports.append(p)
        return w

    def constant(self, vals, dt):
        nm = self._nm()
        self.constants[nm] = (list(vals), dt)
        return _Wire(nm, dt)

    def ty(self, dt):
        return f"vector<{self.width}x{dt}>"

    def emit(self, op, vals, dt, sig):
        nm = self._nm()
        self.lines.append((nm, op, ", ".join(v.name for v in vals), self.owner, sig))
        self.origins.append(self.index)
        self.types[nm] = dt
        return _Wire(nm, dt)

    def binary(self, op, a, b):
        return self.emit(f"tsp_tile.{op}", [a, b], a.dtype, a.dtype)

    def select(self, cond, a, b):
        return self.emit("tsp_tile.select", [cond, a, b], a.dtype, a.dtype)

    def fold(self, kind, vals):
        cur = vals[0]
        for v in vals[1:]:
            cur = self.binary(kind, cur, v)
        return cur


class MachinePortabilityTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(machine.use, "ref")

    def test_path_descriptor_label_alias_and_inplace_edit(self):
        base = json.loads(Path(machine.path_of("mini")).read_bytes())
        builtin_before = machine.use("mini")
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "custom_mini.json"
            cp.write_text(json.dumps(dict(base, vlanes=32, superlanes=2)), encoding="utf-8")
            # Accepts pathlib.Path and str.
            m_path = machine.use(cp)
            self.assertEqual(m_path.vlanes, 32)
            # Switching back to built-in "mini" must NOT return custom_mini.json.
            builtin_after = machine.use("mini")
            self.assertEqual(builtin_after.vlanes, 16)
            self.assertEqual(builtin_after.sha256, builtin_before.sha256)
            self.assertEqual(builtin_after.source_path, builtin_before.source_path)

            # In-place edit on a .json path descriptor is re-read instead of returning stale cache.
            m1 = machine.use(str(cp))
            self.assertEqual(m1.vlanes, 32)
            cp.write_text(json.dumps(dict(base, vlanes=64, superlanes=4)), encoding="utf-8")
            m2 = machine.use(str(cp))
            self.assertEqual(m2.vlanes, 64)
            self.assertNotEqual(m1.sha256, m2.sha256)

            # Two distinct files sharing the same profile label never collide.
            p_a = Path(td) / "a.json"
            p_b = Path(td) / "b.json"
            p_a.write_text(json.dumps(dict(base, profile="shared", vlanes=16, superlanes=1)), encoding="utf-8")
            p_b.write_text(json.dumps(dict(base, profile="shared", vlanes=48, superlanes=3)), encoding="utf-8")
            self.assertEqual(machine.use(str(p_a)).vlanes, 16)
            self.assertEqual(machine.use(str(p_b)).vlanes, 48)

    def test_manual_activate_override_preserved_and_builtin_use_switches_back(self):
        base = machine.use("mini")
        custom = types.SimpleNamespace(
            profile="mini", vlanes=32, f16_rows=16, mxm_rows=32, planes_per_hemisphere=1, raw={}
        )
        machine.activate(custom)
        self.assertIs(machine.get(), custom)
        self.assertEqual(tile_ref.VL, 32)
        restored = machine.use("mini")
        self.assertEqual(restored.vlanes, 16)
        self.assertEqual(restored.sha256, base.sha256)
        self.assertEqual(tile_ref.VL, 16)

    def test_load_rejects_inaccurate_descriptor_claims_and_accepts_all_shipped(self):
        base = json.loads(Path(machine.path_of("mini")).read_bytes())
        with tempfile.TemporaryDirectory() as td:
            bad_cases = (
                ("neg_vl", dict(base, vlanes=-16)),
                ("bool_vl", dict(base, vlanes=True)),
                ("vl_sl_mismatch", dict(base, vlanes=32, superlanes=1)),
                ("empty_profile", dict(base, profile="")),
                ("missing_c2c", {k: v for k, v in base.items() if k != "c2c"}),
                ("non_dict", [1, 2, 3]),
            )
            for tag, doc in bad_cases:
                with self.subTest(bad=tag):
                    p = Path(td) / f"{tag}.json"
                    p.write_text(json.dumps(doc), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        machine.load(str(p))

        shipped = sorted(Path(machine.MACHINES).glob("*.json"))
        self.assertGreaterEqual(len(shipped), 29)
        for p in shipped:
            m = machine.load(p)
            self.assertEqual(m.vlanes, m.raw["superlanes"] * 16)
            self.assertIn("receive_skew", m.c2c)

    def test_contextvar_and_thread_isolation_across_profiles(self):
        machine.use("ref")
        seen = {}

        def _worker(name, prof):
            m = machine.use(prof)
            seen[name] = (m.profile, m.vlanes, tile_ref.VL)

        threads = [
            threading.Thread(target=_worker, args=(p, p))
            for p in ("mini", "ref", "test/sl8", "test/sl32", "test/ref_slow")
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(seen["mini"], ("mini", 16, 16))
        self.assertEqual(seen["ref"], ("ref", 320, 320))
        self.assertEqual(seen["test/sl8"], ("test/sl8", 128, 128))
        self.assertEqual(seen["test/sl32"], ("test/sl32", 512, 512))
        self.assertEqual(seen["test/ref_slow"], ("test/ref_slow", 320, 320))
        self.assertEqual((machine.get().profile, machine.get().vlanes), ("ref", 320))

        ctx = contextvars.copy_context()
        inner = ctx.run(lambda: (machine.use("mini").profile, tile_ref.VL))
        self.assertEqual(inner, ("mini", 16))
        self.assertEqual((machine.get().profile, tile_ref.VL), ("ref", 320))

    def test_tile_ref_shift_bounds_reduce_bcast_and_nonaligned_tails(self):
        machine.use("mini")
        v = tile_ref.vec(np.arange(1, 17, dtype=np.float32), "f32")
        for sh in (16, 17, 100, -16, -17, -100):
            with self.subTest(shift=sh):
                out = tile_ref.shift(v, sh)
                self.assertEqual(out.shape, (16,))
                self.assertTrue((out == 0).all())

        # Invalid vlanes < SL fails loudly with ValueError.
        m8 = types.SimpleNamespace(profile="syn8", vlanes=8, f16_rows=4, mxm_rows=8, planes_per_hemisphere=1, raw={})
        machine.activate(m8)
        with self.assertRaises(ValueError):
            tile_ref.reduce_bcast("add", np.ones(8, dtype=np.float32), "f32")

        for prof in ("mini", "ref", "test/sl8", "test/sl32", "test/ref_slow"):
            m = machine.use(prof)
            vl = m.vlanes
            with self.subTest(profile=prof):
                arr = np.arange(1, vl + 1, dtype=np.float32)
                rb = tile_ref.reduce_bcast("add", arr, "f32")
                self.assertEqual(float(rb[0]), float(arr.sum()))
                self.assertTrue((rb == rb[0]).all())

                arr16 = np.array([-3.0, -1.0, -2.0] + [-4.0] * (vl - 3), dtype=np.float16)
                rb_mx = tile_ref.reduce_bcast("maxx", arr16, "f16")
                self.assertEqual(rb_mx[0], np.float16(-1.0))

                # Nonaligned tail matvec: f16, e4m3, i8.
                b_f16 = np.ones((3, 5), dtype=np.float16)
                x_f16 = np.zeros(vl, dtype=np.float16)
                x_f16[:5] = [1, 2, 3, 4, 5]
                mv16 = tile_ref.matvec(b_f16, x_f16)
                self.assertEqual(mv16[:3].tolist(), [15.0, 15.0, 15.0])
                self.assertTrue((mv16[3:] == 0).all())

                b8 = np.full((3, 5), tile_ref.to_e4m3([1.0], "f32")[0], dtype=np.uint8)
                x8 = np.zeros(vl, dtype=np.uint8)
                x8[:5] = tile_ref.to_e4m3([1.0, 2.0, 3.0, 4.0, 5.0], "f32")
                mv8 = tile_ref.matvec(b8, x8)
                self.assertEqual(mv8[:3].tolist(), [15.0, 15.0, 15.0])
                self.assertTrue((mv8[3:] == 0).all())

                bi8 = np.ones((3, 5), dtype=np.int8)
                xi8 = np.zeros(vl, dtype=np.int8)
                xi8[:5] = [1, 2, 3, 4, 5]
                mvi8 = tile_ref.matvec(bi8, xi8)
                self.assertEqual(mvi8[:3].tolist(), [15, 15, 15])
                self.assertTrue((mvi8[3:] == 0).all())

    def test_packing_nonaligned_tails_and_empty_and_overbudget(self):
        for prof in ("mini", "ref"):
            vl = machine.use(prof).vlanes
            for tail in (1, 3, 5, vl - 1):
                with self.subTest(profile=prof, tail=tail):
                    b = _PackBuilder(vl, limit=8)
                    xs = [b.port("f32") for _ in range(tail)]
                    sr = b.emit("sum_row", xs, "f32", "f32")
                    rets, lens = packing.pack(b, [[sr]])
                    self.assertEqual(lens, [[1]])
                    self.assertEqual(len(rets), 1)
            b0 = _PackBuilder(vl, limit=8)
            self.assertEqual(packing.pack(b0, [[]]), ([], [[]]))
            bo = _PackBuilder(vl, limit=1)
            with self.assertRaises(CompilationError):
                packing.pack(bo, [[bo.port("f32") for _ in range(vl + 3)]])

    def test_tile_ref_lazy_import_preserved(self):
        proc = subprocess.run(
            [
                sys.executable, "-u", "-B", "-c",
                "import sys, tspc.tile_ref; assert 'opentsp_tools' not in sys.modules and 'torch' not in sys.modules; print('LAZY_OK')",
            ],
            capture_output=True, text=True, timeout=15, check=True,
        )
        self.assertEqual(proc.stdout.strip(), "LAZY_OK")


if __name__ == "__main__":
    unittest.main()
