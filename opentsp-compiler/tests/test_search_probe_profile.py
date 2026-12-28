"""Focused CPU tests verifying search._probe_profile delegates to machine.load / path_of.

Uses real spawned subprocesses with scoped os.environ and valid project descriptors.
Pure CPU test requiring no torch, native tools, or ISS simulation.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tspc import machine, search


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


class SearchProbeProfileTests(unittest.TestCase):
    def setUp(self):
        self.base_mini_bytes = Path(machine.MACHINES, "mini.json").read_bytes()
        self.base_mini = json.loads(self.base_mini_bytes)
        self.builtin_mini_sha = hashlib.sha256(self.base_mini_bytes).hexdigest()

    def test_probe_profile_matches_machine_load_across_env_modes_and_rejects_impersonation(self):
        with tempfile.TemporaryDirectory() as td:
            ovr = Path(td) / "ovr"
            ovr.mkdir()
            cwd_empty = Path(td) / "cwd_empty"
            cwd_empty.mkdir()

            ovr_mini = json.dumps(dict(self.base_mini, vlanes=32, superlanes=2)).encode("utf-8")
            (ovr / "mini.json").write_bytes(ovr_mini)
            ovr_mini_sha = hashlib.sha256(ovr_mini).hexdigest()

            ovr_slash = json.dumps(dict(self.base_mini, profile="test/ovr1", vlanes=48, superlanes=3)).encode("utf-8")
            (ovr / "test_ovr1.json").write_bytes(ovr_slash)
            ovr_slash_sha = hashlib.sha256(ovr_slash).hexdigest()

            # Impersonation: ref.json claiming profile="mini" must be rejected on named lookup.
            (ovr / "ref.json").write_bytes(json.dumps(dict(self.base_mini, profile="mini", vlanes=16, superlanes=1)).encode("utf-8"))

            emp_mini = json.dumps(dict(self.base_mini, vlanes=64, superlanes=4)).encode("utf-8")
            (cwd_empty / "mini.json").write_bytes(emp_mini)
            emp_mini_sha = hashlib.sha256(emp_mini).hexdigest()

            abs_mini = str(Path(machine.MACHINES, "mini.json").resolve())
            code = """
import json, sys
from pathlib import Path
from tspc import machine, search
out = {}
for k, arg in (
    ("mini", "mini"),
    ("slash", "test/ovr1"),
    ("flat", "test_ovr1"),
    ("ref_imp", "ref"),
    ("path_obj", Path(sys.argv[1])),
    ("abs_str", sys.argv[1]),
):
    try:
        out["s_" + k] = search._probe_profile(arg)
    except Exception as e:
        out["s_" + k] = f"ERR:{type(e).__name__}"
    try:
        out["m_" + k] = machine.load(arg).sha256
    except Exception as e:
        out["m_" + k] = f"ERR:{type(e).__name__}"
print(json.dumps(out))
"""
            # 1. Unset -> built-in default directory
            r_unset = _run_sub(code, None, args=(abs_mini,))
            self.assertEqual(r_unset["s_mini"], self.builtin_mini_sha)
            self.assertEqual(r_unset["s_mini"], r_unset["m_mini"])
            self.assertEqual(r_unset["s_slash"], "ERR:FileNotFoundError")
            self.assertEqual(r_unset["s_path_obj"], self.builtin_mini_sha)
            self.assertEqual(r_unset["s_abs_str"], self.builtin_mini_sha)

            # 2. Empty "" -> CWD-relative matching Machine.cpp std::getenv != nullptr
            r_empty = _run_sub(code, "", cwd=str(cwd_empty), args=(abs_mini,))
            self.assertEqual(r_empty["s_mini"], emp_mini_sha)
            self.assertEqual(r_empty["s_mini"], r_empty["m_mini"])
            self.assertEqual(r_empty["s_ref_imp"], "ERR:FileNotFoundError")
            self.assertEqual(r_empty["s_abs_str"], self.builtin_mini_sha)

            # 3. Override dir -> overrides named/slashed/flattened, accepts Path, rejects impersonation
            r_ovr = _run_sub(code, str(ovr), args=(abs_mini,))
            self.assertEqual(r_ovr["s_mini"], ovr_mini_sha)
            self.assertEqual(r_ovr["s_slash"], ovr_slash_sha)
            self.assertEqual(r_ovr["s_flat"], ovr_slash_sha)
            self.assertEqual(r_ovr["s_ref_imp"], "ERR:ValueError")
            self.assertEqual(r_ovr["s_path_obj"], self.builtin_mini_sha)
            self.assertEqual(r_ovr["s_abs_str"], self.builtin_mini_sha)
            for k in ("mini", "slash", "flat", "ref_imp", "path_obj", "abs_str"):
                self.assertEqual(r_ovr["s_" + k], r_ovr["m_" + k])

            # 4. Present override dir missing profile -> FileNotFoundError (no silent fallback)
            empty_dir = Path(td) / "empty_dir"
            empty_dir.mkdir()
            r_miss = _run_sub(
                "import json; from tspc import search\n"
                "try:\n print(json.dumps(search._probe_profile('mini')))\n"
                "except FileNotFoundError:\n print(json.dumps('MISSING'))\n",
                str(empty_dir),
            )
            self.assertEqual(r_miss, "MISSING")

    def test_installed_fallback_dir_parity_and_rewrite(self):
        # Exercise fallback when machine.MACHINES points at an alternate installed-spec directory.
        with tempfile.TemporaryDirectory() as td:
            alt = Path(td) / "opentsp_machine_specs"
            alt.mkdir()
            orig_machines = machine.MACHINES
            try:
                machine.MACHINES = str(alt)
                p = alt / "mini.json"
                b1 = json.dumps(dict(self.base_mini, vlanes=16, superlanes=1)).encode("utf-8")
                p.write_bytes(b1)
                self.assertEqual(search._probe_profile("mini"), hashlib.sha256(b1).hexdigest())
                b2 = json.dumps(dict(self.base_mini, vlanes=32, superlanes=2)).encode("utf-8")
                p.write_bytes(b2)
                self.assertEqual(search._probe_profile("mini"), hashlib.sha256(b2).hexdigest())
            finally:
                machine.MACHINES = orig_machines


if __name__ == "__main__":
    unittest.main()
