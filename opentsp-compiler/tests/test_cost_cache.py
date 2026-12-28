"""A compiler replacement or machine spec update must invalidate cached placement probes."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tspc import machine, search


class ProbeIdentityTest(unittest.TestCase):
    def test_same_size_rebuilt_compiler_with_same_mtime(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / "tspc-sched"
            binary.write_bytes(b"old")
            previous = search._bin_sig(binary)
            times = binary.stat()
            binary.write_bytes(b"new")
            os.utime(binary, ns=(times.st_atime_ns, times.st_mtime_ns))
            self.assertNotEqual(previous, search._bin_sig(binary))

    def test_same_name_machine_override_gets_new_cache_key(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / "tspc-sched"
            binary.write_bytes(b"tool")
            model = type("Model", (), {"arch_sig": "tiny", "get_head_l0": lambda *a, **kw: ""})()
            profile = root / "ref.json"
            profile.write_bytes(Path(machine.path_of("ref")).read_bytes())
            with patch.dict(os.environ, {"TSPC_MACHINES_DIR": temp}), patch.object(
                search, "_run_cost_probe", return_value={"feasible": False, "reason": "test probe"}
            ) as probe:
                cache = search.CostCache(binary, binary, root / "cache")
                cache.price_head(model, 0, 1, "ref", 1, 1, 1, False)
                spec = json.loads(profile.read_text())
                spec["c2c"]["link_latency_max"] += 1
                profile.write_text(json.dumps(spec))
                cache.price_head(model, 0, 1, "ref", 1, 1, 1, False)
                self.assertEqual(probe.call_count, 2)


if __name__ == "__main__":
    unittest.main()
