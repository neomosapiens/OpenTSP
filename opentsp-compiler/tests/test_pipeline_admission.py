"""Controls must fail before any device is constructed."""

import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_pipeline import (
    AdmissionError,
    Config,
    ISSDriver,
    chain,
    compile_onnx,
    diamond,
    load,
)
from tspc.contracts import CompilationError, canonical, decode
from tspc.deployment import admit


class Cold(unittest.TestCase):
    def test_runtime_import(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
import tspc.deployment, tspc.session, tspc.variants
for forbidden in ('onnx','mlir','torch','tspc.pipeline','tspc.graph','tspc.frontend','tspc.search','opentsp_configurator'):
    if forbidden in sys.modules:
        raise AssertionError(forbidden)
""",
            ],
            check=True,
        )


@unittest.skipUnless(os.getenv("TSPC_OPT"), "native tools")
class Admission(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_mutations(self):
        config = Config(ranks=4, binding=(1, 3, 0, 2), owners=(0, 1, 2, 3, 0))
        bundle = compile_onnx(diamond(), work_dir=self.root, config=config)
        driver = ISSDriver(config.profile, 4)
        for change in (
            lambda r: r.update(version=3),
            lambda r: r["program"]["nodes"][1]["operands"].reverse(),
            lambda r: r["plan"]["transfers"].pop(),
            lambda r: r["plan"]["result_ranks"][0].__setitem__(0, 1),
            lambda r: r["envelope"].update(max_inflight=True),
            lambda r: r["binding"].reverse(),
            lambda r: r["system"]["timing_table"].update(schedule_end=1),
            lambda r: r["receives"].pop(),
            lambda r: r["system"]["link_dispatch"].pop(),
            lambda r: r["system"]["link_dispatch"][0].__setitem__(1, 1 << 35),
            lambda r: r["receives"][0].__setitem__(0, 9),
            lambda r: r["layout"]["ports"][0].update(start=-1),
            lambda r: r["layout"]["ports"][1].update(count=17),
            lambda r: r["layout"]["ports"][0].update(dtype="f16"),
            lambda r: r["layout"]["ports"][0].update(input="stale"),
            lambda r: r["system"]["results"][0]["home"].update(addr=-1),
            lambda r: r["system"]["results"][0].update(chip=17),
            lambda r: r["requires"].remove("observe-c2c"),
            lambda r: r["outputs"][0].update(dtype="int32"),
        ):
            record = decode(bundle.path.read_bytes())
            change(record)
            payload = canonical(record)
            path = self.root / "mutation"
            path.write_bytes(payload)
            with (
                self.subTest(mutation=change.__code__.co_firstlineno),
                patch.object(driver, "create", side_effect=AssertionError),
            ):
                with self.assertRaises(AdmissionError):
                    admit(path, expected_identity=sha256(payload).hexdigest(), driver=driver)

    def test_reference_outputs_and_schedule(self):
        from test_pipeline import N, model, v

        x = np.linspace(-5, 4, 779, dtype=np.float32)
        graph = model(
            [N("Add", ["a", "b"], ["s"]), N("Sub", ["s", "a"], ["r"]), N("Mul", ["r", "s"], ["u"])],
            [v(name, x.shape) for name in ("a", "b")],
            [v(name, x.shape) for name in ("r", "u", "s")],
        )
        for profile in ("mini", "ref"):
            config = Config(profile=profile, route="reference")
            artifact = compile_onnx(
                graph, config=config, work_dir=self.root, tools=(None, None, os.environ["OTS_ASM"])
            )
            with load(artifact) as handle:
                for b in (x[::-1], x * 2):
                    outputs = handle.invoke(dict(a=x, b=b)).outputs
                    s = x + b
                    self.assertEqual(list(outputs), ["r", "u", "s"])
                    for name, expected in (("r", s - x), ("u", (s - x) * s), ("s", s)):
                        np.testing.assert_array_equal(outputs[name], expected, strict=True)
            for change in (
                lambda layout: layout["steps"].reverse(),
                lambda layout: layout["steps"][1].pop(0),
                lambda layout: layout["steps"][0][0].__setitem__(2, 9),
                lambda layout: layout["steps"][2][0].__setitem__(0, "drop"),
                lambda layout: layout.update(slots=1),
                lambda layout: layout.update(vectors=1),
            ):
                record = decode(artifact.path.read_bytes())
                change(record["layout"])
                payload = canonical(record)
                path = self.root / "mutation"
                path.write_bytes(payload)
                with self.assertRaises(AdmissionError):
                    admit(
                        path,
                        expected_identity=sha256(payload).hexdigest(),
                        driver=ISSDriver(profile, 1),
                    )

    def test_independent_recompute(self):
        from test_pipeline import N, model, v

        nodes = [
            N("Add", ["a", "b"], ["s"]),
            N("Sub", ["s", "b"], ["x"]),
            N("Add", ["s", "x"], ["l"]),
            N("Sub", ["s", "l"], ["r"]),
            N("Mul", ["x", "r"], ["out"]),
        ]
        m = model(nodes, [v("a"), v("b")], [v("out")])
        a = np.arange(6, dtype="f").reshape(2, 3)
        c = Config(route="reference", scratch_slots=3)
        for profile in ("mini", "ref"):
            with (
                patch.dict(os.environ, {"OTS_ASM": os.environ["OTS_ASM"]}, clear=False),
                patch("tspc.pipeline.compile_group", side_effect=AssertionError),
            ):
                d = compile_onnx(
                    m,
                    work_dir=self.root,
                    config=replace(c, profile=profile),
                    tools=(None, None, os.environ["OTS_ASM"]),
                )
            steps = decode(d.path.read_bytes())["layout"]["steps"][0]
            self.assertGreater(sum(op == "emit" for op, _, _ in steps), 5)
            with load(d) as handle:
                np.testing.assert_array_equal(
                    handle.invoke(dict(a=a, b=a - 1)).outputs["out"], -a * a
                )
        with self.assertRaises(CompilationError) as error:
            compile_onnx(m, work_dir=self.root, config=replace(c, scratch_slots=2))
        self.assertEqual(error.exception.verdict, "PlanningUnresolved")

    def test_cold_build_and_concurrent_calls(self):
        from concurrent.futures import ThreadPoolExecutor

        config = Config(ranks=2, stages=2, binding=(1, 0))

        def compile_one(_):
            return compile_onnx(chain(4), work_dir=self.root, config=config)

        with ThreadPoolExecutor(max_workers=4) as pool:
            builds = list(pool.map(compile_one, range(4)))
            self.assertEqual(len({d.identity for d in builds}), 1)
            with load(builds[0]) as dev:

                def run(i):
                    x = np.full((2, 3), i, "f")
                    out = dev.invoke(dict(x0=x, delta=x)).outputs["x4"]
                    np.testing.assert_array_equal(out, 5 * x)

                list(pool.map(run, range(20)))

    def test_retry_and_pin(self):
        from tspc.pipeline import compile_group

        calls = []

        def reject_one(*args):
            calls.append(args[0])
            if len(calls) == 1:
                raise CompilationError("PlanningUnresolved", "native", "force cut retry")
            return compile_group(*args)

        c = Config(ranks=2, stages=2, search_limit=2)
        with patch("tspc.pipeline.compile_group", side_effect=reject_one):
            d = compile_onnx(chain(4), work_dir=self.root, config=c)
        attempts = decode(d.path.read_bytes())["attempts"]
        self.assertNotEqual(attempts[0]["plan"], attempts[1]["plan"])
        self.assertEqual(d.plan, attempts[1]["plan"])
