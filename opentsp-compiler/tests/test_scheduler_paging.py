"""Scheduler choices and paging regression tests."""
import gzip
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_CONFIGURATOR_DIR = HERE.parent / "tools" / "opentsp-configurator"
if _CONFIGURATOR_DIR.is_dir() and str(_CONFIGURATOR_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIGURATOR_DIR))

import optimization_history_check as history
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

SCHED = os.environ.get("TSPC_SCHED", "tspc-sched")
CASES = HERE / "fixtures" / "three-chip-dag"


class SchedulerRepairTests(unittest.TestCase):
    def _three_chips(self, name, *flags):
        """Schedule and page one captured stage of a generated 3x321 graph on at most three `mini` chips."""
        with TemporaryDirectory(prefix="tspc-dag-") as td:
            source, manifest = Path(td) / "stage.mlir", Path(td) / "stage.json"
            source.write_bytes(gzip.decompress((CASES / f"{name}.mlir.gz").read_bytes()))
            run = subprocess.run(
                [SCHED, "--system", str(source), "-o", f"{td}/stage", "--manifest", str(manifest),
                 f"--ots-asm={os.environ['OTS_ASM']}", "--machine=mini", "--weight-banks=1", "--groups=1",
                 f"--topology={CASES / 'topology.json'}", *flags],
                capture_output=True, text=True, timeout=120,
            )
            return run, json.loads(manifest.read_text()) if run.returncode == 0 else None

    def test_generated_dags_need_no_second_heuristic(self):
        # The bounds leave 5% above the measured lengths (8,216 and 5,032 cycles).
        for name, bound in (("float32-max", 8627), ("float32-min", 8627), ("float16", 5284)):
            with self.subTest(name=name):
                run, manifest = self._three_chips(name)
                self.assertEqual(run.returncode, 0, run.stderr[-2000:])
                self.assertNotIn("retrying", run.stderr)
                self.assertLessEqual(manifest["chips"], 3)
                self.assertLessEqual(max(c["end"]["dispatch"] for c in manifest["chip"]), bound)

    def test_shares_that_need_a_fourth_chip_are_undone(self):
        """With the narrow window the text needs more room than smaller shares can give on three chips."""
        run, manifest = self._three_chips("float16", "--search-window=512")
        self.assertIn("keeping the previous shares", run.stderr)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        self.assertLessEqual(manifest["chips"], 3)

    def test_reorder_is_kept_only_when_it_shortens_the_schedule(self):
        def end(*flags):
            run = subprocess.run(
                [SCHED, "--system", "--cost-only", "-", "--machine=mini", "--pipeline-stages=4", *flags],
                input=history._PIPELINE_TILE, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(run.returncode, 0, run.stderr[-2000:])
            return json.loads(run.stdout)["schedule_end"]

        chosen, reordered, written = end(), end("--precut-reorder=true"), end("--precut-reorder=false")
        self.assertEqual(chosen, min(reordered, written))
        self.assertLessEqual(chosen, 971)

    def test_thread_count_changes_nothing(self):
        """The two orders run on two threads. Both must use the requested machine and give the serial result."""
        def artifacts(threads):
            with TemporaryDirectory(prefix="tspc-threads-") as td:
                subprocess.run(
                    [SCHED, "--system", "-", "--machine=mini", "--pipeline-stages=4", "-o", f"{td}/p",
                     "--manifest", f"{td}/m.json", f"--ots-asm={os.environ['OTS_ASM']}"],
                    input=history._PIPELINE_TILE, capture_output=True, text=True, timeout=120, check=True,
                    env=dict(os.environ, TSPC_THREADS=str(threads)),
                )
                programs = [Path(chip["ots"]).read_bytes() for chip in json.loads(Path(td, "m.json").read_text())["chip"]]
            return programs

        serial = artifacts(1)
        self.assertEqual(len(serial), 4)
        self.assertEqual(artifacts(2), serial)
        self.assertEqual(artifacts(8), serial)

    def test_small_program_reuses_the_nearest_words(self):
        import validate_contracts

        x = np.arange(47, dtype=np.float32)
        for profile, bound in (("mini", 288), ("ref", 240)):
            with self.subTest(profile=profile), TemporaryDirectory(prefix="tspc-half-") as td:
                compiled = compile_onnx(validate_contracts._build_half_stage_graph("a", 47),
                                        config=DeploymentConfig(profile=profile, ranks=1, route="static"), work_dir=td)
                with load(compiled) as handle:
                    self.assertLessEqual(int(handle.invoke({"x": x, "y": x}).cycles), bound)


if __name__ == "__main__":
    unittest.main()
