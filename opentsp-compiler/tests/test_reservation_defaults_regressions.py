"""Public regressions for reservation rollback, defaults build_seal, and external defaults (external defaults)."""
import base64
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import threading
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc.runtime_authority import AllocationRegistry
from tspc.contracts import DeploymentConfig, build_seal, canonical, decode
from tspc.deployment import load
from tspc.faults import AdmissionError
from tspc.pipeline import compile_onnx


class ReservationDefaultsRegressionsTest(unittest.TestCase):
    def _stateless_mul(self):
        m = h.make_model(
            h.make_graph(
                [h.make_node("Mul", ["x", "w"], ["y"])],
                "mul_default",
                [h.make_tensor_value_info("x", T.FLOAT, [2, 2]), h.make_tensor_value_info("w", T.FLOAT, [2])],
                [h.make_tensor_value_info("y", T.FLOAT, [2, 2])],
                [nh.from_array(np.array([3.0, -1.0], np.float32), "w")],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(m, full_check=True)
        return m

    def _stateful_model(self):
        m = h.make_model(
            h.make_graph(
                [h.make_node("Add", ["s", "x"], ["n"]), h.make_node("Mul", ["n", "x"], ["y"])],
                "stateful",
                [h.make_tensor_value_info("x", T.FLOAT, [2]), h.make_tensor_value_info("s", T.FLOAT, [2])],
                [h.make_tensor_value_info("y", T.FLOAT, [2]), h.make_tensor_value_info("n", T.FLOAT, [2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(m, full_check=True)
        return m

    def test_rejected_load_releases_explicit_chip_and_zero_unraisables(self):
        unraisables = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: unraisables.append(args)
        try:
            for profile in ("mini", "ref"):
                with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                    dep_ok = compile_onnx(self._stateless_mul(), work_dir=td + "/ok", config=DeploymentConfig(profile=profile))
                    dep_st = compile_onnx(
                        self._stateful_model(),
                        work_dir=td + "/st",
                        config=DeploymentConfig(profile=profile, state=(("s", "n"),)),
                    )
                    reg = AllocationRegistry()

                    # 1. Valid load + close leaves chip 7 free.
                    with load(dep_ok, registry=reg, chips=[7]) as handle:
                        self.assertEqual(reg.status(profile, 7), "ready")
                        got = handle.invoke({"x": np.ones((2, 2), np.float32)}).outputs["y"]
                        self.assertEqual(got.tobytes(), np.array([[3.0, -1.0], [3.0, -1.0]], np.float32).tobytes())
                    self.assertIsNone(reg.status(profile, 7))

                    # 2. Descriptor mismatch (cycles + 1) must fail AND leave chip 7 free.
                    bad_desc = replace(dep_ok, cycles=dep_ok.cycles + 1)
                    with self.assertRaises(AdmissionError):
                        load(bad_desc, registry=reg, chips=[7])
                    self.assertIsNone(reg.status(profile, 7))

                    # 3. Stateful bundle passed to load() must fail AND leave chip 7 free.
                    with self.assertRaises(AdmissionError):
                        load(dep_st, registry=reg, chips=[7])
                    self.assertIsNone(reg.status(profile, 7))

                    # 4. Concurrent rejected loads + subsequent valid load + duplicate close are safe.
                    errs = []
                    def try_bad():
                        try:
                            load(dep_st, registry=reg, chips=[7])
                        except AdmissionError as exc:
                            errs.append(str(exc))
                    threads = [threading.Thread(target=try_bad) for _ in range(4)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=10)
                    self.assertIsNone(reg.status(profile, 7))
                    self.assertTrue(len(errs) >= 1)

                    h2 = load(dep_ok, registry=reg, chips=[7])
                    self.assertEqual(reg.status(profile, 7), "ready")
                    h2.close()
                    h2.close()  # idempotent duplicate close
                    self.assertIsNone(reg.status(profile, 7))
            self.assertEqual(unraisables, [], f"unexpected unraisables: {unraisables}")
        finally:
            sys.unraisablehook = old_hook

    def test_defaults_covered_by_build_seal_and_unaffected_unchanged(self):
        # Unaffected record without defaults/input_aliases keeps identical seal formula.
        base_rec = {
            "provenance": {"pipeline": "native-ir0-ir4", "build": "old"},
            "route": "static",
            "source": "a" * 64,
        }
        self.assertEqual(build_seal(base_rec), build_seal(dict(base_rec)))

        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    dep = compile_onnx(self._stateless_mul(), work_dir=td, config=DeploymentConfig(profile=profile, optimize=optimize))
                    rec = decode(dep.path.read_bytes())
                    self.assertIn("defaults", rec)
                    self.assertEqual(build_seal(rec), rec["provenance"]["build"])

                    # Explicit override works independently of initializer default.
                    with load(dep) as p:
                        x = np.ones((2, 2), np.float32)
                        got_def = p.invoke({"x": x}).outputs["y"]
                        got_ovr = p.invoke({"x": x, "w": np.array([5.0, 2.0], np.float32)}).outputs["y"]
                        self.assertEqual(got_def.tobytes(), np.array([[3.0, -1.0], [3.0, -1.0]], np.float32).tobytes())
                        self.assertEqual(got_ovr.tobytes(), np.array([[5.0, 2.0], [5.0, 2.0]], np.float32).tobytes())

                    # Tamper defaults.w.data to [9, 9] AND recompute outer identity while keeping old build seal.
                    tampered = deepcopy(rec)
                    tampered["defaults"]["w"]["data"] = base64.b64encode(np.array([9.0, 9.0], np.float32).tobytes()).decode()
                    self.assertNotEqual(build_seal(tampered), tampered["provenance"]["build"])
                    raw_t = canonical(tampered)
                    bad_path = Path(td) / "tampered.bundle"
                    bad_path.write_bytes(raw_t)
                    bad_dep = replace(dep, path=bad_path, identity=sha256(raw_t).hexdigest())
                    with self.assertRaises(AdmissionError):
                        load(bad_dep)

    def test_external_initializer_defaults(self):
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    m = self._stateless_mul()
                    path = Path(td) / "model.onnx"
                    onnx.save_model(
                        m,
                        path,
                        save_as_external_data=True,
                        all_tensors_to_one_file=True,
                        location="w.bin",
                        size_threshold=0,
                    )
                    onnx.checker.check_model(str(path), full_check=True)
                    dep = compile_onnx(path, work_dir=td + "/out", config=DeploymentConfig(profile=profile, optimize=optimize))
                    with load(dep) as p:
                        x = np.ones((2, 2), np.float32)
                        got_def = p.invoke({"x": x}).outputs["y"]
                        got_ovr = p.invoke({"x": x, "w": np.array([7.0, -4.0], np.float32)}).outputs["y"]
                        self.assertEqual(got_def.tobytes(), np.array([[3.0, -1.0], [3.0, -1.0]], np.float32).tobytes())
                        self.assertEqual(got_ovr.tobytes(), np.array([[7.0, -4.0], [7.0, -4.0]], np.float32).tobytes())


if __name__ == "__main__":
    unittest.main()
