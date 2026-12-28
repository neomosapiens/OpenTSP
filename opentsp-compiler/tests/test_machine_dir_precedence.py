"""Focused CPU tests for machine.py TSPC_MACHINES_DIR precedence matching Machine.cpp.

Uses real spawned subprocesses with scoped os.environ (no mocking of os.environ).
Pure CPU test requiring no torch, native tools, or ISS simulation.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tspc import machine


def _run_sub(code, env_override, cwd=None, args=()):
    env = dict(os.environ)
    env.pop("TSPC_MACHINES_DIR", None)
    if env_override is not None:
        env["TSPC_MACHINES_DIR"] = env_override
    out = subprocess.check_output(
        [sys.executable, "-u", "-B", "-c", code, *args],
        env=env, cwd=cwd, text=True, timeout=15,
    )
    return json.loads(out)


class MachinePrecedenceTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(machine.use, "ref")
        self.base_mini = json.loads(Path(machine.MACHINES, "mini.json").read_bytes())

    def test_unset_empty_and_present_env_match_cpp_default_machine_path(self):
        with tempfile.TemporaryDirectory() as td:
            ovr = Path(td) / "ovr"
            ovr.mkdir()
            (ovr / "mini.json").write_text(json.dumps(dict(self.base_mini, vlanes=32, superlanes=2)), encoding="utf-8")
            (ovr / "test_ovr1.json").write_text(
                json.dumps(dict(self.base_mini, profile="test/ovr1", vlanes=48, superlanes=3)), encoding="utf-8"
            )
            (ovr / "ref.json").write_text(
                json.dumps(dict(self.base_mini, profile="mini", vlanes=16, superlanes=1)), encoding="utf-8"
            )
            cwd_empty = Path(td) / "cwd_empty"
            cwd_empty.mkdir()
            (cwd_empty / "mini.json").write_text(
                json.dumps(dict(self.base_mini, vlanes=64, superlanes=4)), encoding="utf-8"
            )
            abs_mini = str(Path(machine.MACHINES, "mini.json").resolve())
            code = """
import json, sys
from tspc import machine
res = {
    "path_mini": machine.path_of("mini"),
    "path_ovr1": machine.path_of("test/ovr1"),
    "path_abs": machine.path_of(sys.argv[1]),
    "mini_vl": machine.use("mini").vlanes,
    "abs_vl": machine.load(sys.argv[1]).vlanes,
}
try:
    res["ovr1_vl"] = machine.load("test/ovr1").vlanes
except FileNotFoundError:
    res["ovr1_vl"] = "MISSING"
try:
    machine.load("ref")
    res["impersonation"] = "ACCEPTED"
except ValueError:
    res["impersonation"] = "REJECTED"
except FileNotFoundError:
    res["impersonation"] = "MISSING"
print(json.dumps(res))
"""
            # 1. Unset -> built-in default directory
            r_unset = _run_sub(code, None, args=(abs_mini,))
            self.assertEqual(r_unset["path_mini"], abs_mini)
            self.assertEqual(r_unset["mini_vl"], 16)
            self.assertEqual(r_unset["ovr1_vl"], "MISSING")
            self.assertEqual(r_unset["abs_vl"], 16)

            # 2. Present override dir -> overrides named lookups, never falls back, absolute .json unaffected, rejects impersonation
            r_ovr = _run_sub(code, str(ovr), args=(abs_mini,))
            self.assertEqual(r_ovr["path_mini"], str(ovr / "mini.json"))
            self.assertEqual(r_ovr["mini_vl"], 32)
            self.assertEqual(r_ovr["ovr1_vl"], 48)
            self.assertEqual(r_ovr["path_abs"], abs_mini)
            self.assertEqual(r_ovr["abs_vl"], 16)
            self.assertEqual(r_ovr["impersonation"], "REJECTED")

            # 3. Present & empty "" -> matches C++ std::getenv != nullptr (resolves relative to CWD, not built-in MACHINES)
            r_empty = _run_sub(code, "", cwd=str(cwd_empty), args=(abs_mini,))
            self.assertEqual(r_empty["path_mini"], "mini.json")
            self.assertEqual(r_empty["mini_vl"], 64)
            self.assertEqual(r_empty["abs_vl"], 16)

            # 4. Present override dir missing requested profile -> FileNotFoundError (no silent fallback to built-in)
            empty_dir = Path(td) / "empty_dir"
            empty_dir.mkdir()
            r_miss = _run_sub(
                "import json; from tspc import machine\n"
                "try:\n machine.load('mini'); print(json.dumps('OK'))\n"
                "except FileNotFoundError:\n print(json.dumps('MISSING'))\n",
                str(empty_dir),
            )
            self.assertEqual(r_miss, "MISSING")

    def test_rewrite_under_override_dir_not_stale_and_manual_activate_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            ovr = Path(td) / "ovr"
            ovr.mkdir()
            p = ovr / "mini.json"
            p.write_text(json.dumps(dict(self.base_mini, vlanes=32, superlanes=2)), encoding="utf-8")
            code = """
import json, pathlib, sys, types
from tspc import machine
p = pathlib.Path(sys.argv[1])
base = json.loads(p.read_text())
m1 = machine.use("mini")
p.write_text(json.dumps(dict(base, vlanes=64, superlanes=4)))
m2 = machine.use("mini")
custom = types.SimpleNamespace(profile="mini", vlanes=80, f16_rows=16, mxm_rows=32, planes_per_hemisphere=1, raw={})
machine.activate(custom)
act_vl = machine.get().vlanes
m3 = machine.use("mini")
print(json.dumps({"m1": m1.vlanes, "m2": m2.vlanes, "sha_diff": m1.sha256 != m2.sha256, "act": act_vl, "m3": m3.vlanes}))
"""
            res = _run_sub(code, str(ovr), args=(str(p),))
            self.assertEqual(res, {"m1": 32, "m2": 64, "sha_diff": True, "act": 80, "m3": 64})

    def test_flattened_and_slashed_names_accepted_for_shipped_test_profile(self):
        m_slash = machine.load("test/ref_slow")
        m_flat = machine.load("test_ref_slow")
        self.assertEqual(m_slash.sha256, m_flat.sha256)
        self.assertEqual(m_slash.profile, "test/ref_slow")


if __name__ == "__main__":
    unittest.main()
