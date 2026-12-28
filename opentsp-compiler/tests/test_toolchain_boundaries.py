"""Native compiler boundary diagnostics and cleanup."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tspc import machine


IDENTITY = """
module {
  func.func @main(%x: tensor<1x4xf32> {opentsp.name = "x", opentsp.role = "runtime"}) -> tensor<1x4xf32> {
    return %x : tensor<1x4xf32>
  }
}
"""


@unittest.skipUnless(all(os.environ.get(key) for key in ("TSPC_OPT", "TSPC_SCHED")),
                     "requires installed tspc-opt and tspc-sched")
class NativeBoundaryTest(unittest.TestCase):
    def lower(self):
        return subprocess.run([os.environ["TSPC_OPT"], "--tspc-lower-general=machine=ref"],
                              input=IDENTITY, capture_output=True, text=True, check=True).stdout

    def test_scheduler_rejects_same_profile_name_with_different_machine_bytes(self):
        text = self.lower()
        cmd = [os.environ["TSPC_SCHED"], "--system", "--cost-only", "-"]
        subprocess.run(cmd, input=text, capture_output=True, text=True, check=True)
        with tempfile.TemporaryDirectory() as temp:
            modified = Path(temp) / "ref.json"
            spec = json.loads(Path(machine.path_of("ref")).read_bytes())
            spec["c2c"]["link_latency_max"] += 1
            modified.write_text(json.dumps(spec))
            failed = subprocess.run([*cmd, f"--machine={modified}"], input=text, capture_output=True, text=True)
        self.assertGreater(failed.returncode, 0)
        self.assertIn("machine description digest mismatch", failed.stderr)

    def test_failed_assembler_does_not_leave_paging_scratch(self):
        text = self.lower()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scratch = root / "scratch"
            scratch.mkdir()
            cmd = [os.environ["TSPC_SCHED"], "--system", "-", "-o", str(root / "stage"),
                   "--manifest", str(root / "stage.json"), "--ots-asm", "/bin/false"]
            failed = subprocess.run(cmd, input=text, capture_output=True, text=True,
                                    env={**os.environ, "TMPDIR": str(scratch)})
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("ots-asm asm --input failed", failed.stderr)
            self.assertEqual(list(scratch.iterdir()), [])

    @unittest.skipUnless(os.environ.get("OTS_ASM"), "requires ots-asm")
    def test_recompile_preserves_previous_admitted_artifacts(self):
        from tspc.loader import DeploymentManifest, admit_cluster
        from tspc.staged import compile_deployment

        plan = {"version": 1, "profile": "ref", "slots": 0,
                "meshes": [{"name": "m", "axes": [{"name": "tp", "size": 1}], "chips": [0]}],
                "stages": [{"id": 0, "mesh": "m", "mode": "explicit"}]}
        with tempfile.TemporaryDirectory() as temp:
            def compile_graph(text):
                path = compile_deployment(text, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"],
                                          os.environ["OTS_ASM"], work_dir=temp, model_id="test",
                                          vocab_size=4, layers=1)
                return DeploymentManifest.read(path)

            graph = IDENTITY.replace("return %x :", "%y = stablehlo.add %x, %x : tensor<1x4xf32>\n"
                                     "    return %y :")
            first = compile_graph(graph)
            old_paths = set(first.data["artifacts"])
            second = compile_graph(graph.replace("stablehlo.add", "stablehlo.multiply"))
            self.assertTrue(old_paths.isdisjoint(second.data["artifacts"]))
            admit_cluster(first, [0], first.topology())
            admit_cluster(second, [0], second.topology())


if __name__ == "__main__":
    unittest.main()
