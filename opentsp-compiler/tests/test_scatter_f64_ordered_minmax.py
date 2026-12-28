"""Focused regression tests for FP64 ScatterND / ScatterElements min/max
ordered comparison lowering in DeviceIndices.cpp.

Verifies raw IEEE-754 .tobytes() bit-for-bit equality against the production
ordered less-than (OLT, keep-data on false/equal/NaN) contract across:
- positive/negative/swapped ScatterND and ScatterElements on mini & ref (opt0/opt1)
- +/-0.0 sign preservation and tie handling
- quiet and signaling NaNs (both signs, non-zero payloads) in data and updates
- +/-inf, subnormals, equal ties, negative high/low word boundaries
- repeated/nested duplicate scatter destinations in lexical order

Note: Does not assert equality against onnx.reference on +/-0.0 ties or
updates=NaN where the external reference (np.maximum/np.minimum for ScatterND,
Python max/min for ScatterElements) differs from the current OLT keep-data
production predicate; those discrepancies are tracked separately.
"""
import struct
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as oh

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _olt_bits(ux: int, uy: int) -> bool:
    ax_hi = (ux >> 32) & 0x7FFFFFFF
    ax_lo = ux & 0xFFFFFFFF
    ay_hi = (uy >> 32) & 0x7FFFFFFF
    ay_lo = uy & 0xFFFFFFFF
    if (ax_hi > 0x7FF00000) or (ax_hi == 0x7FF00000 and ax_lo != 0):
        return False
    if (ay_hi > 0x7FF00000) or (ay_hi == 0x7FF00000 and ay_lo != 0):
        return False
    fx = struct.unpack("<d", struct.pack("<Q", ux))[0]
    fy = struct.unpack("<d", struct.pack("<Q", uy))[0]
    return fx < fy


def _expected_bytes(op: str, red: str, data_u64, indices, upd_u64) -> bytes:
    out = list(data_u64)
    for q, u in enumerate(upd_u64):
        idx = indices[q][0] if op == "ScatterND" else indices[q]
        cur = out[idx]
        take = _olt_bits(cur, u) if red == "max" else _olt_bits(u, cur)
        if take:
            out[idx] = u
    return struct.pack(f"<{len(out)}Q", *out)


def _run_case(op: str, red: str, data_u64, indices, upd_u64, profile: str, optimize: bool):
    n_data = len(data_u64)
    n_upd = len(upd_u64)
    data = np.frombuffer(struct.pack(f"<{n_data}Q", *data_u64), dtype=np.float64).copy()
    upd = np.frombuffer(struct.pack(f"<{n_upd}Q", *upd_u64), dtype=np.float64).copy()
    idx_arr = np.array(indices, dtype=np.int64)
    idx_shape = [n_upd, 1] if op == "ScatterND" else [n_upd]

    node = oh.make_node(op, ["data", "indices", "updates"], ["y"], reduction=red)
    model = oh.make_model(
        oh.make_graph(
            [node],
            f"{op}_{red}_{profile}_{int(optimize)}",
            [
                oh.make_tensor_value_info("data", T.DOUBLE, [n_data]),
                oh.make_tensor_value_info("indices", T.INT64, idx_shape),
                oh.make_tensor_value_info("updates", T.DOUBLE, [n_upd]),
            ],
            [oh.make_tensor_value_info("y", T.DOUBLE, [n_data])],
        ),
        opset_imports=[oh.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    want = _expected_bytes(op, red, data_u64, indices, upd_u64)
    cfg = DeploymentConfig(profile=profile, optimize=optimize)
    with tempfile.TemporaryDirectory() as td:
        bundle = compile_onnx(model, work_dir=td, config=cfg)
        with load(bundle) as h:
            res = h.invoke({"data": data, "indices": idx_arr, "updates": upd})
            return res.outputs["y"].tobytes(), want, bundle.cycles, res.cycles


def _f2u(v: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", v))[0]


class TestScatterF64OrderedMinMax(unittest.TestCase):
    def test_signed_pos_neg_swap_both_profiles(self):
        cases = [
            ("pos", _f2u(2.0), _f2u(1.0)),
            ("neg", _f2u(-2.0), _f2u(-1.0)),
            ("swap", _f2u(-1.0), _f2u(-2.0)),
            ("neg_lo", 0xBFF0000000000001, 0xBFF0000000000002),
        ]
        for op, idx in (("ScatterND", [[0]]), ("ScatterElements", [0])):
            for red in ("max", "min"):
                for tag, dv, uv in cases:
                    for profile in ("mini", "ref"):
                        for optimize in (False, True):
                            got, want, bcyc, icyc = _run_case(op, red, [dv], idx, [uv], profile, optimize)
                            self.assertEqual(got, want, f"{op} {red} {tag} {profile} opt={optimize}")
                            self.assertEqual(bcyc, icyc)

    def test_ieee_zeros_infinities_subnormals_and_nans(self):
        pz = 0x0000000000000000
        nz = 0x8000000000000000
        psub = 0x0000000000000001
        nsub = 0x8000000000000001
        pinf = 0x7FF0000000000000
        ninf = 0xFFF0000000000000
        psnan = 0x7FF0000000000001
        nsnan = 0xFFF0000000000001
        pqnan_p = 0x7FF800000000002A
        nqnan_p = 0xFFF800000000002A
        one = _f2u(1.0)
        pairs = [
            ("pz_nz", pz, nz), ("nz_pz", nz, pz), ("pz_pz", pz, pz), ("nz_nz", nz, nz),
            ("psub_pz", psub, pz), ("nsub_nz", nsub, nz), ("nsub_psub", nsub, psub),
            ("pinf_one", pinf, one), ("ninf_one", ninf, one), ("pinf_ninf", pinf, ninf),
            ("psnan_one", psnan, one), ("one_psnan", one, psnan),
            ("nsnan_one", nsnan, one), ("one_nsnan", one, nsnan),
            ("pqnan_p_one", pqnan_p, one), ("one_nqnan_p", one, nqnan_p),
            ("pinf_psnan", pinf, psnan), ("ninf_nsnan", ninf, nsnan),
        ]
        for red in ("max", "min"):
            for tag, dv, uv in pairs:
                for profile in ("mini", "ref"):
                    got, want, bcyc, icyc = _run_case("ScatterND", red, [dv], [[0]], [uv], profile, False)
                    self.assertEqual(got, want, f"{red} {tag} {profile}")
                    self.assertEqual(bcyc, icyc)

    def test_nested_duplicate_updates_lexical_order(self):
        mone = _f2u(-1.0)
        mtwo = _f2u(-2.0)
        nz = 0x8000000000000000
        pz = 0x0000000000000000
        ninf = 0xFFF0000000000000
        pqnan_p = 0x7FF800000000002A
        one = _f2u(1.0)
        for red in ("max", "min"):
            for profile in ("mini", "ref"):
                got, want, _, _ = _run_case(
                    "ScatterND", red, [mone, pz, mtwo],
                    [[0], [0], [2], [0], [2]],
                    [mtwo, _f2u(1.5), nz, pz, ninf],
                    profile, True,
                )
                self.assertEqual(got, want, f"dup {red} {profile}")
                got2, want2, _, _ = _run_case(
                    "ScatterND", red, [one, pqnan_p],
                    [[0], [0], [1], [1]],
                    [pqnan_p, _f2u(-5.0), one, _f2u(-5.0)],
                    profile, False,
                )
                self.assertEqual(got2, want2, f"dup_nan {red} {profile}")


if __name__ == "__main__":
    unittest.main()
