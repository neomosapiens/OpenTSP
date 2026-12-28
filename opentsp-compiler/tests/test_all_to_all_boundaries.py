"""Dedicated regressions for AllToAll logical per-peer boundary preservation.

Covers implicit (no counts) and explicit (counts=...) AllToAll with:
- heterogeneous static lengths ([L, 3L, 2L, 2L] and [L, 2L, L, L], L = vlanes)
- tail (non-lane-aligned) lengths and mixed dtypes (f32, f16, i32 with high bits, i8)
- K=2 implicit vectors per peer pair with heterogeneous lengths
- zero-count edges (unidirectional + uneven bidirectional)
- mixed/permuted ranks and 3-rank AllToAll
- negative malformed counts and idle / self-only refusals
"""
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc import machine
from tspc.contracts import CompilationError, DeploymentConfig, decode
from tspc.deployment import load
from tspc.pipeline import compile_onnx


N = h.make_node


def _port(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def _check_exact(got, want):
    if list(got) != list(want):
        raise AssertionError(f"output order {list(got)} != {list(want)}")
    for k, ref in want.items():
        actual = got[k]
        if (actual.shape, actual.dtype, actual.tobytes()) != (ref.shape, ref.dtype, ref.tobytes()):
            raise AssertionError(
                f"{k}: got ({actual.shape}, {actual.dtype}, {actual.tobytes()[:32].hex()}) "
                f"!= want ({ref.shape}, {ref.dtype}, {ref.tobytes()[:32].hex()})"
            )


def _build_a2a(name, ranks, in_specs, out_order, counts=None, vectors=None):
    inputs = [_port(nm, list(arr.shape), dt) for nm, arr, dt in in_specs]
    outputs = [_port(f"o_{in_specs[i][0]}", list(in_specs[i][1].shape), in_specs[i][2]) for i in out_order]
    attrs = {"ranks": list(ranks)}
    if counts is not None:
        attrs["counts"] = list(counts)
    elif vectors is not None:
        attrs["vectors"] = int(vectors)
    model = h.make_model(
        h.make_graph(
            [N("AllToAll", [v.name for v in inputs], [v.name for v in outputs], domain="org.opentsp", **attrs)],
            name,
            inputs,
            outputs,
        ),
        opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    feed = {nm: arr for nm, arr, _ in in_specs}
    want = {f"o_{in_specs[i][0]}": in_specs[i][1] for i in out_order}
    return model, feed, want


class AllToAllBoundariesTest(unittest.TestCase):
    def _run_exact(self, label, model, feed, want, profile, ranks, optimize, expected_counts=None):
        with self.subTest(case=label, profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(
                model,
                work_dir=td,
                config=DeploymentConfig(profile=profile, ranks=ranks, optimize=optimize),
            )
            rec = decode(dep.path.read_bytes())
            cp = rec["system"].get("collective_participation")
            self.assertIsInstance(cp, list)
            self.assertEqual(len(cp), 1)
            self.assertEqual(cp[0]["op"], "all_to_all")
            if expected_counts is not None:
                self.assertEqual(cp[0].get("counts"), list(expected_counts))
            with load(dep) as prog:
                res = prog.invoke(feed)
                _check_exact(res.outputs, want)
                self.assertTrue(len(res.receives) > 0, "expected actual C2C traffic")

    def test_heterogeneous_implicit_vs_explicit_l322_and_l211(self):
        for profile in ("mini", "ref"):
            L = machine.load(profile).vlanes
            for tag, lens in (("1322", [1, 3, 2, 2]), ("1211", [1, 2, 1, 1])):
                specs = [
                    ("A", np.full(lens[0] * L, 1.0, np.float32), T.FLOAT),
                    ("B", np.full(lens[1] * L, 2.0, np.float32), T.FLOAT),
                    ("C", np.full(lens[2] * L, 3.0, np.float32), T.FLOAT),
                    ("D", np.full(lens[3] * L, 4.0, np.float32), T.FLOAT),
                ]
                out_order = [0, 2, 1, 3]
                for mode, counts, vectors in (("impl", None, 1), ("expl", [1, 1, 1, 1], None)):
                    model, feed, want = _build_a2a(f"a2a_{tag}_{mode}", [0, 1], specs, out_order, counts=counts, vectors=vectors)
                    for optimize in (False, True):
                        self._run_exact(f"{tag}_{mode}", model, feed, want, profile, 2, optimize, expected_counts=lens)

    def test_tail_high_bits_mixed_dtypes_and_k2_implicit(self):
        for profile in ("mini", "ref"):
            L = machine.load(profile).vlanes
            # Non-lane-aligned tails + i32 high-word bit patterns + distinct lengths.
            tail_specs = [
                ("A", np.arange(1, L + 2, dtype=np.float32), T.FLOAT),  # 2 vecs (tail 1)
                ("B", np.arange(2 * L + 3, dtype=np.int32) | np.int32(0x41000000), T.INT32),  # 3 vecs (tail 3)
                ("C", np.full(1, -0.0, dtype=np.float32), T.FLOAT),  # 1 vec (tail 1, -0.0 bits)
                ("D", np.arange(L + 5, dtype=np.float16), T.FLOAT16),  # 2 vecs (tail 5)
            ]
            # physical vector counts per pair: [2, 3, 1, 2]
            for mode, counts, vectors in (("tail_impl", None, 1), ("tail_expl", [1, 1, 1, 1], None)):
                model, feed, want = _build_a2a(mode, [0, 1], tail_specs, [0, 2, 1, 3], counts=counts, vectors=vectors)
                for optimize in (False, True):
                    self._run_exact(mode, model, feed, want, profile, 2, optimize, expected_counts=[2, 3, 1, 2])

            # Implicit K=2 (2 logical tensors per (src, dst) pair) with heterogeneous physical lengths.
            k2_specs = [
                ("a0", np.full(L, 10.0, np.float32), T.FLOAT),       # (0,0) vec=1
                ("a1", np.full(2 * L, 11.0, np.float32), T.FLOAT),   # (0,0) vec=2 -> sum 3
                ("b0", np.full(L + 1, 20.0, np.float32), T.FLOAT),   # (0,1) vec=2
                ("b1", np.full(1, 21.0, np.float32), T.FLOAT),       # (0,1) vec=1 -> sum 3
                ("c0", np.full(3 * L, 30.0, np.float32), T.FLOAT),   # (1,0) vec=3
                ("c1", np.full(L, 31.0, np.float32), T.FLOAT),       # (1,0) vec=1 -> sum 4
                ("d0", np.full(1, 40.0, np.float32), T.FLOAT),       # (1,1) vec=1
                ("d1", np.full(1, 41.0, np.float32), T.FLOAT),       # (1,1) vec=1 -> sum 2
            ]
            # out order: (0,0)=[0,1], (1,0)=[4,5], (0,1)=[2,3], (1,1)=[6,7]
            model, feed, want = _build_a2a("k2_impl", [0, 1], k2_specs, [0, 1, 4, 5, 2, 3, 6, 7], vectors=2)
            for optimize in (False, True):
                self._run_exact("k2_impl", model, feed, want, profile, 2, optimize, expected_counts=[3, 3, 4, 2])

    def test_mixed_ranks_unidirectional_and_3rank_heterogeneous(self):
        L = machine.load("mini").vlanes
        # Permuted ranks=[1, 0] implicit heterogeneous.
        specs_perm = [
            ("A", np.full(L, 1.0, np.float32), T.FLOAT),
            ("B", np.full(3 * L, 2.0, np.float32), T.FLOAT),
            ("C", np.full(2 * L, 3.0, np.float32), T.FLOAT),
            ("D", np.full(L + 1, 4.0, np.float32), T.FLOAT),
        ]
        model, feed, want = _build_a2a("perm_impl", [1, 0], specs_perm, [0, 2, 1, 3], vectors=1)
        self._run_exact("perm_impl", model, feed, want, "mini", 2, False, expected_counts=[1, 3, 2, 2])

        # Explicit unidirectional + heterogeneous lengths (zero-count edges preserved).
        # counts=[1, 2, 0, 1]: (0,0):[L], (0,1):[2L, L], (1,0):[], (1,1):[L] -> phys [1, 3, 0, 1]
        uni_specs = [
            ("s0", np.full(L, 5.0, np.float32), T.FLOAT),
            ("s1", np.full(2 * L, 6.0, np.float32), T.FLOAT),
            ("s2", np.full(L + 2, 7.0, np.float32), T.FLOAT),
            ("s3", np.full(L, 8.0, np.float32), T.FLOAT),
        ]
        model, feed, want = _build_a2a("uni_het", [0, 1], uni_specs, [0, 1, 2, 3], counts=[1, 2, 0, 1])
        self._run_exact("uni_het", model, feed, want, "mini", 2, False, expected_counts=[1, 4, 0, 1])

        # 3-rank implicit heterogeneous with permuted ranks=[2, 0, 1] (9 pairs).
        r3_lens = [1, 2, 1, 3, 1, 1, 1, 2, 1]
        r3_specs = [(f"x{i}", np.full(ln * L, float(i + 1), np.float32), T.FLOAT) for i, ln in enumerate(r3_lens)]
        r3_out = [dst + src * 3 for dst in range(3) for src in range(3)]
        model, feed, want = _build_a2a("r3_perm_impl", [2, 0, 1], r3_specs, r3_out, vectors=1)
        self._run_exact("r3_perm_impl", model, feed, want, "mini", 3, False, expected_counts=r3_lens)

    def test_negative_malformed_and_unproductive_refusals(self):
        L = machine.load("mini").vlanes
        base_specs = [
            ("x0", np.full(L, 1.0, np.float32), T.FLOAT),
            ("x1", np.full(L, 2.0, np.float32), T.FLOAT),
        ]
        # Malformed counts lengths / negative / sum mismatch.
        for tag, bad_counts in (
            ("short", [1, 1, 0]),
            ("long", [1, 1, 0, 0, 0]),
            ("neg", [-1, 2, 1, 0]),
            ("sum_mismatch", [1, 1, 1, 0]),
            ("zero_r1", [1, 0, 0, 0]),
            ("self_only", [1, 0, 0, 1]),
        ):
            n_io = 2 if tag in ("short", "long", "neg", "sum_mismatch", "self_only") else 1
            specs = base_specs[:n_io]
            out_order = list(range(n_io))
            model, _, _ = _build_a2a(f"bad_{tag}", [0, 1], specs, out_order, counts=bad_counts)
            with self.subTest(bad=tag), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(CompilationError):
                    compile_onnx(model, work_dir=td, config=DeploymentConfig(profile="mini", ranks=2))


if __name__ == "__main__":
    unittest.main()
