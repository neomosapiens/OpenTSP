"""Tests for _native_abi absent descendant slot handling and nested container zeroing.

Fixtures follow real Physical.cpp / tspc-sched.cpp v4 split-ABI layout:
  - `version: 4`, `rank: 0`, global word-0 quadruples on all ordinary inputs and outputs.
  - Scalar `i64` (`shape: []`) container headers with paired low/high word bindings.
  - Anonymous non-root descendants (`role: "data"`, no `name`).
  - `role: "state"` on resident state `s` (root 1), paired with matching state output.
  - Extent ordinals placed strictly starting at `len(abi["inputs"])`.
"""

import sys
import unittest
import numpy as np

from tspc import _native_abi, machine


def _nested_container_abi(vl=4, *, with_state_output=True):
    # Root 0: optional(sequence(leaf(f32[2]))) -> flat 0 (tag), 1 (count), 2 (leaf)
    # Root 1: state leaf (f32[2])              -> flat 3
    # Physical inputs: 0/1 tag (i64 lo/hi), 2/3 count (i64 lo/hi), 4 leaf (word 0), 5 state (word 0).
    out_types = [{"name": "y", "dtype": "f32", "shape": [2], "role": "data"}]
    outputs = [[0, 0, 2, 0]]
    extra = {}
    if with_state_output:
        out_types.append({"name": "s", "dtype": "f32", "shape": [2], "role": "state"})
        outputs.append([1, 0, 2, 0])
        extra["state"] = [[1, 1]]
    return {
        "version": 4,
        "rank": 0,
        "lanes": vl,
        "input_types": [
            {"name": "req", "dtype": "i64", "shape": [], "role": "data"},
            {"dtype": "i64", "shape": [], "role": "data"},
            {"dtype": "f32", "shape": [2], "role": "data"},
            {"name": "s", "dtype": "f32", "shape": [2], "role": "state"},
        ],
        "input_tree": [
            [2, 0, 1],
            [1, 1, 1],
            [0, 2, 0],
            [0, 3, 0],
        ],
        "inputs": [
            [0, 0, 1, 0],
            [0, 0, 1, 1],
            [1, 0, 1, 0],
            [1, 0, 1, 1],
            [2, 0, 2, 0],
            [3, 0, 2, 0],
        ],
        "output_types": out_types,
        "outputs": outputs,
        **extra,
    }


def _nested_string_abi(vl=4, *, capacity=2, string_capacity=4, include_sentinel=False):
    # Root 0: optional(string[-1], capacity, string_capacity)
    # Root 1: state leaf (f32[2]) (+ optional root 2 adjacent sentinel f32[2])
    total_bytes = capacity * string_capacity
    inputs = [
        [0, 0, 1, 0],
        [0, 0, 1, 1],
    ]
    for start in range(0, total_bytes, vl):
        inputs.append([1, start, min(vl, total_bytes - start), 0])
    for start in range(0, capacity, vl):
        inputs.append([1, start, min(vl, capacity - start), 1])
    state_idx = len(inputs)
    inputs.append([2, 0, 2, 0])
    in_types = [
        {"name": "opt_s", "dtype": "i64", "shape": [], "role": "data"},
        {
            "dtype": "string",
            "shape": [-1],
            "capacity": capacity,
            "string_capacity": string_capacity,
            "role": "data",
        },
        {"name": "s", "dtype": "f32", "shape": [2], "role": "state"},
    ]
    in_tree = [[2, 0, 1], [0, 1, 0], [0, 2, 0]]
    sentinel_idx = None
    if include_sentinel:
        sentinel_idx = len(inputs)
        in_types.append({"name": "adj", "dtype": "f32", "shape": [2], "role": "data"})
        in_tree.append([0, 3, 0])
        inputs.append([3, 0, 2, 0])
    ext_lo = len(inputs)
    ext_hi = ext_lo + 1
    in_types[1]["extents"] = [[0, ext_lo, ext_hi]]
    abi = {
        "version": 4,
        "rank": 0,
        "lanes": vl,
        "input_types": in_types,
        "input_tree": in_tree,
        "inputs": inputs,
        "output_types": [
            {"name": "y", "dtype": "f32", "shape": [2], "role": "data"},
            {"name": "s", "dtype": "f32", "shape": [2], "role": "state"},
        ],
        "outputs": [[0, 0, 2, 0], [1, 0, 2, 0]],
        "state": [[1, 1]],
    }
    return abi, state_idx, ext_lo, ext_hi, sentinel_idx


def _assert_vec_bytes(actual, expected):
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.tobytes() == expected.tobytes(), (actual.tobytes(), expected.tobytes())


class NativeAbiAbsentDescendantsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_absent_nested_container_skips_all_descendants(self):
        for vl in (4, machine.load("mini").vlanes, machine.load("ref").vlanes):
            with self.subTest(vl=vl):
                abi = _nested_container_abi(vl)
                self.assertEqual(len(_native_abi._slot_uses(abi, "inputs")), 6)
                self.assertEqual(len(_native_abi._slot_uses(abi, "outputs")), 2)

                z_i32 = np.zeros(vl, np.int32)
                one_i32 = np.zeros(vl, np.int32)
                one_i32[0] = 1
                z_f32 = np.zeros(vl, np.float32)

                # initialize=True: only resident {"s"} encoded; container slots 0..4 absent.
                s_init = np.array([5.0, 6.0], np.float32)
                exp_s = np.zeros(vl, np.float32)
                exp_s[:2] = s_init
                vecs_init = _native_abi.encode_inputs(abi, {"s": s_init}, resident={"s"}, initialize=True)
                self.assertEqual(list(vecs_init), [5])
                _assert_vec_bytes(vecs_init[5], exp_s)

                # zeros_feeds(hidden={"s"}) yields req=None.
                self.assertEqual(_native_abi.zeros_feeds(abi, hidden={"s"}), {"req": None})
                # Missing visible key rejected by validate_feeds.
                with self.assertRaises(ValueError):
                    _native_abi.validate_feeds(abi, {}, hidden={"s"})

                # initialize=False with req=None: slot 5 absent, 0..4 canonical zeros.
                vecs_none = _native_abi.encode_inputs(abi, {"req": None}, resident={"s"}, initialize=False)
                self.assertEqual(list(vecs_none), [0, 1, 2, 3, 4])
                for idx in (0, 1, 2, 3):
                    _assert_vec_bytes(vecs_none[idx], z_i32)
                _assert_vec_bytes(vecs_none[4], z_f32)

                # initialize=False with req=[] (present optional, empty sequence): (1, 0, 0, 0).
                vecs_empty = _native_abi.encode_inputs(abi, {"req": []}, resident={"s"}, initialize=False)
                self.assertEqual(list(vecs_empty), [0, 1, 2, 3, 4])
                _assert_vec_bytes(vecs_empty[0], one_i32)
                _assert_vec_bytes(vecs_empty[1], z_i32)
                _assert_vec_bytes(vecs_empty[2], z_i32)
                _assert_vec_bytes(vecs_empty[3], z_i32)
                _assert_vec_bytes(vecs_empty[4], z_f32)

                # initialize=False with req=[np.array([1.0, 2.0], float32)]: (1, 0, 1, 0).
                exp_leaf = np.zeros(vl, np.float32)
                exp_leaf[:2] = np.array([1.0, 2.0], np.float32)
                vecs_val = _native_abi.encode_inputs(
                    abi, {"req": [np.array([1.0, 2.0], np.float32)]}, resident={"s"}, initialize=False
                )
                self.assertEqual(list(vecs_val), [0, 1, 2, 3, 4])
                _assert_vec_bytes(vecs_val[0], one_i32)
                _assert_vec_bytes(vecs_val[1], z_i32)
                _assert_vec_bytes(vecs_val[2], one_i32)
                _assert_vec_bytes(vecs_val[3], z_i32)
                _assert_vec_bytes(vecs_val[4], exp_leaf)

                # Reverse low-level filter: resident nested container omits physical slots 0..4.
                s_rev = np.array([7.0, 8.0], np.float32)
                exp_rev = np.zeros(vl, np.float32)
                exp_rev[:2] = s_rev
                vecs_res_c = _native_abi.encode_inputs(abi, {"s": s_rev}, resident={"req"}, initialize=False)
                self.assertEqual(list(vecs_res_c), [5])
                _assert_vec_bytes(vecs_res_c[5], exp_rev)

        # Negative controls: exact original malformed Fixture 1 (missing i64 high words + v4 triples).
        bad_old = {
            "lanes": 4,
            "input_types": [
                {"name": "req", "dtype": "i64", "shape": [1], "role": "data"},
                {"name": "req_seq", "dtype": "i64", "shape": [1], "role": "data"},
                {"name": "req_leaf", "dtype": "f32", "shape": [2], "role": "data"},
                {"name": "s", "dtype": "f32", "shape": [2], "role": "data"},
            ],
            "input_tree": [[2, 0, 1], [1, 1, 1], [0, 2, 0], [0, 3, 0]],
            "inputs": [[0, 0, 1, 0], [1, 0, 1, 0], [2, 0, 2], [3, 0, 2]],
            "output_types": [{"name": "y", "dtype": "f32", "shape": [2]}],
            "outputs": [[0, 0, 2]],
        }
        with self.assertRaisesRegex(ValueError, "do not cover port"):
            _native_abi.encode_inputs(
                bad_old, {"s": np.array([5.0, 6.0], np.float32)}, resident={"s"}, initialize=True
            )

        # Isolated v4 negative: ordinary leaf missing word=0 quadruple on input / output.
        bad_in3 = _nested_container_abi(4)
        bad_in3["inputs"][4] = [2, 0, 2]
        with self.assertRaisesRegex(ValueError, "word does not match port dtype"):
            _native_abi.encode_inputs(bad_in3, {"req": None}, resident={"s"}, initialize=False)
        bad_out3 = _nested_container_abi(4)
        bad_out3["outputs"][0] = [0, 0, 2]
        with self.assertRaisesRegex(ValueError, "word does not match port dtype"):
            _native_abi.decode_outputs(bad_out3, lambda i, dt: np.zeros(4, dt))

    def test_absent_nested_string_and_extents(self):
        # VL=4 codec microcase: 2 byte windows (2,3), len (4), state (5), extent (6,7), adjacent sentinel (8).
        abi, s_idx, ext_lo, ext_hi, adj_idx = _nested_string_abi(4, capacity=2, string_capacity=4, include_sentinel=True)
        self.assertEqual((s_idx, ext_lo, ext_hi, adj_idx), (5, 7, 8, 6))
        self.assertEqual(len(_native_abi._slot_uses(abi, "inputs")), 9)

        s_val = np.array([1.0, 2.0], np.float32)
        adj_val = np.array([9.0, -3.0], np.float32)
        vecs_init = _native_abi.encode_inputs(abi, {"s": s_val}, resident={"s"}, initialize=True)
        self.assertEqual(list(vecs_init), [5])
        _assert_vec_bytes(vecs_init[5], np.array([1.0, 2.0, 0.0, 0.0], np.float32))

        # Full multibyte string ("é" = 2 UTF-8 bytes) followed by short nonempty & present-empty.
        vecs_mb = _native_abi.encode_inputs(
            abi, {"opt_s": np.array(["éx", "z"], dtype=object), "adj": adj_val}, resident={"s"}, initialize=False
        )
        self.assertEqual(sorted(vecs_mb), [0, 1, 2, 3, 4, 6, 7, 8])
        _assert_vec_bytes(vecs_mb[0], np.array([1, 0, 0, 0], np.int32))
        _assert_vec_bytes(vecs_mb[1], np.array([0, 0, 0, 0], np.int32))
        _assert_vec_bytes(vecs_mb[2], np.array([0xC3, 0xA9, ord("x"), 0], np.int32))
        _assert_vec_bytes(vecs_mb[3], np.array([ord("z"), 0, 0, 0], np.int32))
        _assert_vec_bytes(vecs_mb[4], np.array([3, 1, 0, 0], np.int32))
        _assert_vec_bytes(vecs_mb[6], np.array([9.0, -3.0, 0.0, 0.0], np.float32))
        _assert_vec_bytes(vecs_mb[7], np.array([2, 0, 0, 0], np.int32))
        _assert_vec_bytes(vecs_mb[8], np.array([0, 0, 0, 0], np.int32))

        vecs_short = _native_abi.encode_inputs(
            abi, {"opt_s": np.array(["a"], dtype=object), "adj": adj_val}, resident={"s"}, initialize=False
        )
        _assert_vec_bytes(vecs_short[2], np.array([ord("a"), 0, 0, 0], np.int32))
        _assert_vec_bytes(vecs_short[3], np.zeros(4, np.int32))
        _assert_vec_bytes(vecs_short[4], np.array([1, 0, 0, 0], np.int32))
        _assert_vec_bytes(vecs_short[7], np.array([1, 0, 0, 0], np.int32))

        vecs_empty = _native_abi.encode_inputs(
            abi, {"opt_s": np.array([], dtype=object), "adj": adj_val}, resident={"s"}, initialize=False
        )
        _assert_vec_bytes(vecs_empty[0], np.array([1, 0, 0, 0], np.int32))
        for idx in (1, 2, 3, 4, 7, 8):
            _assert_vec_bytes(vecs_empty[idx], np.zeros(4, np.int32))
        _assert_vec_bytes(vecs_empty[6], np.array([9.0, -3.0, 0.0, 0.0], np.float32))

        vecs_none = _native_abi.encode_inputs(
            abi, {"opt_s": None, "adj": adj_val}, resident={"s"}, initialize=False
        )
        for idx in (0, 1, 2, 3, 4, 7, 8):
            _assert_vec_bytes(vecs_none[idx], np.zeros(4, np.int32))

        # Real profile VL=16 (mini) and VL=320 (ref): single-window (cap=2, sc=4) and multi-window (cap=2, sc=VL).
        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes
            abi_1w, s1, e1l, e1h, _ = _nested_string_abi(vl, capacity=2, string_capacity=4)
            self.assertEqual((s1, e1l, e1h), (4, 5, 6))
            self.assertEqual(len(_native_abi._slot_uses(abi_1w, "inputs")), 7)
            got1 = _native_abi.encode_inputs(abi_1w, {"s": s_val}, resident={"s"}, initialize=True)
            self.assertEqual(list(got1), [4])

            abi_2w, s2, e2l, e2h, _ = _nested_string_abi(vl, capacity=2, string_capacity=vl)
            self.assertEqual((s2, e2l, e2h), (5, 6, 7))
            self.assertEqual(len(_native_abi._slot_uses(abi_2w, "inputs")), 8)
            got2 = _native_abi.encode_inputs(
                abi_2w, {"opt_s": np.array(["hi", "z"], dtype=object)}, resident={"s"}, initialize=False
            )
            self.assertEqual(sorted(got2), [0, 1, 2, 3, 4, 6, 7])
            self.assertEqual(int(got2[2][0]), ord("h"))
            self.assertEqual(int(got2[3][0]), ord("z"))
            self.assertEqual(int(got2[4][0]), 2)
            self.assertEqual(int(got2[4][1]), 1)

        # Negative controls: exact original malformed Fixture 2.
        bad_old2 = {
            "lanes": 4,
            "input_types": [
                {"name": "opt_s", "dtype": "i64", "shape": [1], "role": "data"},
                {
                    "name": "txt",
                    "dtype": "string",
                    "shape": [-1],
                    "capacity": 2,
                    "string_capacity": 4,
                    "extents": [[0, 3, 4]],
                    "role": "data",
                },
                {"name": "s", "dtype": "f32", "shape": [2], "role": "data"},
            ],
            "input_tree": [[2, 0, 1], [0, 1, 0], [0, 2, 0]],
            "inputs": [[0, 0, 1], [1, 0, 4, 0], [1, 0, 2, 1], [2, 0, 2]],
            "output_types": [{"name": "y", "dtype": "f32", "shape": [2]}],
            "outputs": [[0, 0, 2]],
        }
        with self.assertRaisesRegex(ValueError, "word does not match port dtype"):
            _native_abi.encode_inputs(bad_old2, {"s": s_val}, resident={"s"}, initialize=True)

        # Isolated short-byte negative with recomputed extent ordinals (no extent hole).
        bad_short, _, _, _, _ = _nested_string_abi(4, capacity=2, string_capacity=4)
        bad_short["inputs"].pop(3)  # drop [1, 4, 4, 0]
        bad_short["input_types"][1]["extents"] = [[0, 5, 6]]
        with self.assertRaisesRegex(ValueError, "do not cover port"):
            _native_abi.encode_inputs(bad_short, {"s": s_val}, resident={"s"}, initialize=True)

        # Isolated extent, seed, and status index collisions detected by _slot_uses.
        bad_ext, _, _, _, _ = _nested_string_abi(4, capacity=2, string_capacity=4)
        bad_ext["input_types"][1]["extents"] = [[0, 5, 6]]
        with self.assertRaisesRegex(ValueError, "names one vector twice"):
            _native_abi._slot_uses(bad_ext, "inputs")

        bad_seed, _, _, _, _ = _nested_string_abi(4, capacity=2, string_capacity=4)
        bad_seed["random_seed"] = {"arg": 5, "lane": 0}
        with self.assertRaisesRegex(ValueError, "names one vector twice"):
            _native_abi._slot_uses(bad_seed, "inputs")

        bad_stat, _, _, _, _ = _nested_string_abi(4, capacity=2, string_capacity=4)
        bad_stat["status"] = {"result": 0, "lane": 0}
        with self.assertRaisesRegex(ValueError, "names one vector twice"):
            _native_abi._slot_uses(bad_stat, "outputs")


if __name__ == "__main__":
    unittest.main()
