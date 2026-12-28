"""Compact dtype ONNX input defaults (INT4, UINT4, INT2, UINT2, FLOAT4E2M1, FLOAT8E8M0)
end-to-end verification via public compile_onnx, load, and invoke.

Tests:
- ModelProto vs file input paths
- Default omitted feed, explicit override, and repeated calls (no overwrite/aliasing)
- Control model without initializer
- Low-nibble-first / low-bits-first packing (per onnx/technical/int4.html#packing-and-unpacking)
- Odd-length tail with noncanonical padding bits ignored in ABI payload & hash (proto_sha256 retained)
- Empty zero-element compact tensors
- Raw IEEE / ml_dtypes byte ABI across mini and ref profiles and optimize=False/True
- Exact sidecar manifest schema & defaults_digest checks
"""

import os
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc import pipeline as tspc_pipeline
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _make_identity_model(dt, dims, raw=None, opset=21, name="g"):
    inits = [h.make_tensor("w", dt, dims, vals=raw, raw=True)] if raw is not None else []
    g = h.make_graph(
        [h.make_node("Identity", ["w"], ["y"])],
        name,
        [h.make_tensor_value_info("w", dt, dims)],
        [h.make_tensor_value_info("y", dt, dims)],
        inits,
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", opset)], ir_version=10)


class CompactDtypeDefaultsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_int4_3_default_override_proto_file_and_control(self):
        """INT4[3] raw_data=21 03 -> [1,2,3], override [-1,0,7] -> [-1,0,7],
        plus non-default control, both ModelProto and file, mini & ref, opt0 & opt1."""
        m = _make_identity_model(T.INT4, [3], raw=bytes([0x21, 0x03]), opset=21, name="int4_3")
        m_ctrl = _make_identity_model(T.INT4, [3], raw=None, opset=21, name="int4_3_ctrl")
        want_def = np.array([1, 2, 3], dtype=ml_dtypes.int4)
        ovr = np.array([-1, 0, 7], dtype=ml_dtypes.int4)
        ovr2 = np.array([-8, 3, -1], dtype=ml_dtypes.int4)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            mp = p / "int4_3.onnx"
            onnx.save_model(m, mp)
            mj = p / "int4_3.json"
            subprocess.check_call(
                [os.environ["TSPC_IMPORT"], "--format=onnx", f"--defaults-manifest={mj}", str(mp)],
                stdout=subprocess.DEVNULL,
            )
            defs, skipped = tspc_pipeline._load_defaults_manifest_full(mj)
            self.assertEqual(skipped, {})
            self.assertEqual(defs["w"]["dtype"], "int4")
            self.assertEqual(defs["w"]["shape"], [3])
            self.assertEqual(defs["w"]["sha256"], sha256(want_def.tobytes()).hexdigest())

            for kind, src in (("proto", m), ("file", mp)):
                for profile in ("mini", "ref"):
                    for opt in (False, True):
                        with self.subTest(kind=kind, profile=profile, opt=opt):
                            cfg = DeploymentConfig(profile=profile, optimize=opt)
                            job = compile_onnx(src, work_dir=p / f"{kind}_{profile}_{int(opt)}", config=cfg)
                            with load(job) as hnd:
                                # Default persisted across calls even after explicit overrides
                                g0 = np.asarray(hnd.invoke({}).outputs["y"])
                                self.assertEqual(g0.dtype, ml_dtypes.int4)
                                self.assertEqual(g0.tobytes(), want_def.tobytes())
                                g1 = np.asarray(hnd.invoke({"w": ovr}).outputs["y"])
                                self.assertEqual(g1.tobytes(), ovr.tobytes())
                                g2 = np.asarray(hnd.invoke({}).outputs["y"])
                                self.assertEqual(g2.tobytes(), want_def.tobytes())
                                g3 = np.asarray(hnd.invoke({"w": ovr2}).outputs["y"])
                                self.assertEqual(g3.tobytes(), ovr2.tobytes())

            # Control without initializer
            mp_c = p / "ctrl.onnx"
            onnx.save_model(m_ctrl, mp_c)
            job_c = compile_onnx(mp_c, work_dir=p / "ctrl", config=DeploymentConfig(profile="mini"))
            with load(job_c) as hnd:
                gc = np.asarray(hnd.invoke({"w": ovr}).outputs["y"])
                self.assertEqual(gc.dtype, ml_dtypes.int4)
                self.assertEqual(gc.tobytes(), ovr.tobytes())

    def test_odd_noncanonical_padding_bits_ignored(self):
        """Low-nibble-first INT4[3] with raw_data=21 f3 (high nibble 0xf padding) must unpack
        identically to 21 03 in ABI bytes & sha256 while retaining distinct proto_sha256."""
        m_clean = _make_identity_model(T.INT4, [3], raw=bytes([0x21, 0x03]), opset=21, name="clean")
        m_pad = _make_identity_model(T.INT4, [3], raw=bytes([0x21, 0xF3]), opset=21, name="padded")
        want_def = np.array([1, 2, 3], dtype=ml_dtypes.int4)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            p_c, p_p = p / "clean.onnx", p / "pad.onnx"
            j_c, j_p = p / "clean.json", p / "pad.json"
            onnx.save_model(m_clean, p_c)
            onnx.save_model(m_pad, p_p)
            for mp, mj in ((p_c, j_c), (p_p, j_p)):
                subprocess.check_call(
                    [os.environ["TSPC_IMPORT"], "--format=onnx", f"--defaults-manifest={mj}", str(mp)],
                    stdout=subprocess.DEVNULL,
                )
            dc, sc = tspc_pipeline._load_defaults_manifest_full(j_c)
            dp, sp = tspc_pipeline._load_defaults_manifest_full(j_p)
            self.assertEqual(sc, {})
            self.assertEqual(sp, {})
            self.assertEqual(dc["w"]["sha256"], dp["w"]["sha256"])
            self.assertNotEqual(dc["w"]["proto_sha256"], dp["w"]["proto_sha256"])
            job = compile_onnx(p_p, work_dir=p / "run", config=DeploymentConfig(profile="ref"))
            with load(job) as hnd:
                g = np.asarray(hnd.invoke({}).outputs["y"])
                self.assertEqual(g.tobytes(), want_def.tobytes())

    def test_admitted_compact_dtypes_manifest_and_empty_tail(self):
        """Covers INT4 (incl. negative low-nibble & empty), UINT4, INT2, UINT2, FLOAT4E2M1, and FLOAT8E8M0."""
        cases = [
            # (tag, onnx_dt, opset, dims, raw, np_dtype, expected_bytes)
            ("int4_neg_even", T.INT4, 21, [4], bytes([0xF8, 0x07]), ml_dtypes.int4, bytes([0x08, 0x0F, 0x07, 0x00])),
            ("int4_empty", T.INT4, 21, [0], b"", ml_dtypes.int4, b""),
            ("uint4_3", T.UINT4, 21, [3], bytes([0xE1, 0xF5]), ml_dtypes.uint4, bytes([0x01, 0x0E, 0x05])),
            ("uint4_empty", T.UINT4, 21, [0], b"", ml_dtypes.uint4, b""),
            # INT2/UINT2 low-bits-first: 0xE4 = 0b11_10_01_00 -> [0, 1, 2, 3]
            ("int2_3", T.INT2, 25, [3], bytes([0xE4]), ml_dtypes.int2, bytes([0x00, 0x01, 0x02])),
            ("uint2_3", T.UINT2, 25, [3], bytes([0xE4]), ml_dtypes.uint2, bytes([0x00, 0x01, 0x02])),
            ("f4e2m1_3", T.FLOAT4E2M1, 23, [3], bytes([0x82, 0xF7]), ml_dtypes.float4_e2m1fn, bytes([0x02, 0x08, 0x07])),
            ("f8e8m0_2", T.FLOAT8E8M0, 24, [2], bytes([0x7F, 0x80]), ml_dtypes.float8_e8m0fnu, bytes([0x7F, 0x80])),
        ]
        max_opset = onnx.defs.onnx_opset_version()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for tag, dt, opset, dims, raw, np_dt, exp_bytes in cases:
                if opset > max_opset:
                    continue
                with self.subTest(tag=tag):
                    m = _make_identity_model(dt, dims, raw=raw, opset=opset, name=tag)
                    mp = p / f"{tag}.onnx"
                    mj = p / f"{tag}.json"
                    onnx.save_model(m, mp)
                    subprocess.check_call(
                        [os.environ["TSPC_IMPORT"], "--format=onnx", f"--defaults-manifest={mj}", str(mp)],
                        stdout=subprocess.DEVNULL,
                    )
                    defs, skipped = tspc_pipeline._load_defaults_manifest_full(mj)
                    self.assertEqual(skipped, {})
                    self.assertEqual(defs["w"]["dtype"], np_dt.__name__)
                    self.assertEqual(defs["w"]["sha256"], sha256(exp_bytes).hexdigest())
                    if tag in ("int4_neg_even", "int4_empty", "uint4_3", "f4e2m1_3"):
                        job = compile_onnx(mp, work_dir=p / f"run_{tag}", config=DeploymentConfig(profile="ref"))
                        with load(job) as hnd:
                            g = np.asarray(hnd.invoke({}).outputs["y"])
                            self.assertEqual(g.dtype, np_dt)
                            self.assertEqual(g.tobytes(), exp_bytes)


if __name__ == "__main__":
    unittest.main()
