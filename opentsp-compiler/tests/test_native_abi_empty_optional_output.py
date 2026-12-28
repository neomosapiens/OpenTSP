"""Offline CPU tests for header-only (zero-child) Optional outputs (abislot45 item 2)."""

import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc import _native_abi as na, machine, session
from tspc.faults import DeviceFault


def _i64_reader(slot_words, vl):
    """Build a read_slot_fn from a list of `(dtype, values)` vectors."""
    vecs = []
    for dt, vals in slot_words:
        arr = np.zeros(vl, dtype=dt)
        arr[: len(vals)] = vals
        vecs.append(arr)

    def _read(idx, dt):
        return vecs[idx].view(dt) if vecs[idx].dtype != np.dtype(dt) else vecs[idx]

    return _read


def _empty_opt_abi(vl, *, name="opt_out", role="data", with_status=False):
    abi = {
        "version": 4,
        "lanes": vl,
        "inputs": [],
        "input_types": [],
        "output_tree": [[2, 0, 0]],
        "outputs": [[0, 0, 1, 0], [0, 0, 1, 1]],
        "output_types": [{"name": name, "role": role, "shape": [], "dtype": "i64"}],
    }
    if with_status:
        abi["status"] = {"result": 2, "lane": 0, "codes": {"OOB": 1}}
    return abi


class EmptyOptionalOutputTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig = sys.unraisablehook
        sys.unraisablehook = lambda a: self._unraisables.append(repr(a.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig
        self.assertEqual(self._unraisables, [])
        self.assertNotIn("torch", sys.modules)

    def test_onnx_checker_accepts_empty_optional_return(self):
        m = h.make_model(
            h.make_graph(
                [h.make_node("Optional", [], ["opt_out"], type=h.make_tensor_type_proto(T.FLOAT, [2]))],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [2])],
                [h.make_value_info("opt_out", h.make_optional_type_proto(h.make_tensor_type_proto(T.FLOAT, [2])))],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(m, full_check=True)

    def test_header_only_optional_output_mini_and_ref_and_tag_errors(self):
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile):
                vl = machine.load(profile).vlanes
                abi = _empty_opt_abi(vl, with_status=True)
                self.assertEqual(
                    na.public_ports(abi, "outputs"),
                    [{"name": "opt_out", "shape": [], "dtype": "optional", "container": "optional"}],
                )
                # Tag 0 -> None.
                self.assertEqual(
                    na.decode_outputs(
                        abi,
                        _i64_reader([(np.uint32, [0]), (np.int32, [0]), (np.int32, [0])], vl),
                    ),
                    ({"opt_out": None}, 0),
                )
                # Tag 1 with zero allocated children MUST fail cleanly (RuntimeError, not IndexError).
                with self.assertRaisesRegex(RuntimeError, "tag 1 with zero allocated children"):
                    na.decode_outputs(
                        abi,
                        _i64_reader([(np.uint32, [1]), (np.int32, [0]), (np.int32, [0])], vl),
                    )
                # Out-of-bounds tags (-1, 2) rejected.
                for bad_lo, bad_hi in ((2, 0), (0xFFFFFFFF, -1)):
                    with self.assertRaisesRegex(RuntimeError, "out of bounds"):
                        na.decode_outputs(
                            abi,
                            _i64_reader([(np.uint32, [bad_lo]), (np.int32, [bad_hi]), (np.int32, [0])], vl),
                        )
                # Status != 0 reads ONLY status slot (index 2).
                reads = []
                base = _i64_reader([(np.uint32, [1]), (np.int32, [0]), (np.int32, [1])], vl)

                def _track(idx, dt):
                    reads.append(idx)
                    return base(idx, dt)

                with self.assertRaises(DeviceFault) as cm:
                    na.decode_outputs(abi, _track)
                self.assertTrue(cm.exception.pre_side_effect)
                self.assertEqual(reads, [2])
                reads.clear()
                self.assertEqual(na.decode_outputs(abi, _track, check_status=False), ({}, 1))
                self.assertEqual(reads, [2])

    def test_repeated_empty_optional_outputs_independent_headers(self):
        vl = machine.load("mini").vlanes
        abi = {
            "version": 4,
            "lanes": vl,
            "inputs": [],
            "input_types": [],
            "output_tree": [[2, 0, 0], [2, 1, 0]],
            "outputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0], [1, 0, 1, 1]],
            "output_types": [
                {"name": "opt_out", "role": "data", "shape": [], "dtype": "i64"},
                {"role": "data", "shape": [], "dtype": "i64"},
            ],
        }
        self.assertEqual([p["name"] for p in na.public_ports(abi, "outputs")], ["opt_out", "output_1"])
        self.assertEqual(
            na.decode_outputs(
                abi,
                _i64_reader([(np.uint32, [0]), (np.int32, [0]), (np.uint32, [0]), (np.int32, [0])], vl),
            ),
            ({"opt_out": None, "output_1": None}, 0),
        )

    def test_input_optional_and_default_parse_tree_stay_strict(self):
        with self.assertRaisesRegex(ValueError, "one child"):
            na.parse_tree([[2, 0, 0]], [{"dtype": "i64", "shape": []}])
        with self.assertRaisesRegex(ValueError, "zero or one child"):
            na.parse_tree(
                [[2, 0, 2], [0, 1, 0], [0, 2, 0]],
                [{"dtype": "i64", "shape": []}, {"dtype": "f32", "shape": [2]}, {"dtype": "f32", "shape": [2]}],
                allow_empty_optional=True,
            )
        vl = machine.load("mini").vlanes
        in_abi = {
            "version": 4,
            "lanes": vl,
            "input_tree": [[2, 0, 0]],
            "inputs": [[0, 0, 1, 0], [0, 0, 1, 1]],
            "input_types": [{"name": "opt_in", "role": "data", "shape": [], "dtype": "i64"}],
            "outputs": [],
            "output_types": [],
        }
        with self.assertRaisesRegex(ValueError, "one child"):
            na.public_ports(in_abi, "inputs")
        with self.assertRaisesRegex(ValueError, "one child"):
            na.encode_inputs(in_abi, {"opt_in": None})

    def test_nested_distinctions_empty_tensor_strings_and_inactive_child(self):
        vl = machine.load("mini").vlanes

        # 1. Empty sequence [1,0,0] vs absent optional [2,0,0] vs none leaf [0,0,0]
        abi_seq0 = {
            "version": 4, "lanes": vl, "inputs": [], "input_types": [],
            "output_tree": [[1, 0, 0]],
            "outputs": [[0, 0, 1, 0], [0, 0, 1, 1]],
            "output_types": [{"name": "s", "role": "data", "shape": [], "dtype": "i64"}],
        }
        self.assertEqual(na.decode_outputs(abi_seq0, _i64_reader([(np.uint32, [0]), (np.int32, [0])], vl)), ({"s": []}, 0))
        self.assertEqual(na.decode_outputs(_empty_opt_abi(vl), _i64_reader([(np.uint32, [0]), (np.int32, [0])], vl)), ({"opt_out": None}, 0))

        # 2. Optional(empty sequence) [2,0,1],[1,1,0]
        abi_opt_seq0 = {
            "version": 4, "lanes": vl, "inputs": [], "input_types": [],
            "output_tree": [[2, 0, 1], [1, 1, 0]],
            "outputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0], [1, 0, 1, 1]],
            "output_types": [
                {"name": "os", "role": "data", "shape": [], "dtype": "i64"},
                {"role": "data", "shape": [], "dtype": "i64"},
            ],
        }
        self.assertEqual(
            na.decode_outputs(abi_opt_seq0, _i64_reader([(np.uint32, [1]), (np.int32, [0]), (np.uint32, [0]), (np.int32, [0])], vl)),
            ({"os": []}, 0),
        )
        self.assertEqual(
            na.decode_outputs(abi_opt_seq0, _i64_reader([(np.uint32, [0]), (np.int32, [0]), (np.uint32, [0]), (np.int32, [0])], vl)),
            ({"os": None}, 0),
        )

        # 3. Present optional(empty tensor [0, 2] f32) -> empty ndarray (0, 2)
        abi_opt_empty_t = {
            "version": 4, "lanes": vl, "inputs": [], "input_types": [],
            "output_tree": [[2, 0, 1], [0, 1, 0]],
            "outputs": [[0, 0, 1, 0], [0, 0, 1, 1]],
            "output_types": [
                {"name": "ot", "role": "data", "shape": [], "dtype": "i64"},
                {"role": "data", "shape": [0, 2], "dtype": "f32"},
            ],
        }
        out_et = na.decode_outputs(abi_opt_empty_t, _i64_reader([(np.uint32, [1]), (np.int32, [0])], vl))[0]["ot"]
        self.assertEqual(out_et.shape, (0, 2))
        self.assertEqual(out_et.dtype, np.float32)

        # 4. Nested sequence of absent optionals; inactive child 1 with tag 1 is ignored.
        abi_nested = {
            "version": 4, "lanes": vl, "inputs": [], "input_types": [],
            "output_tree": [[1, 0, 2], [2, 1, 0], [2, 2, 0]],
            "outputs": [
                [0, 0, 1, 0], [0, 0, 1, 1],
                [1, 0, 1, 0], [1, 0, 1, 1],
                [2, 0, 1, 0], [2, 0, 1, 1],
            ],
            "output_types": [
                {"name": "ns", "role": "data", "shape": [], "dtype": "i64"},
                {"role": "data", "shape": [], "dtype": "i64"},
                {"role": "data", "shape": [], "dtype": "i64"},
            ],
        }
        self.assertEqual(
            na.decode_outputs(
                abi_nested,
                _i64_reader(
                    [
                        (np.uint32, [1]), (np.int32, [0]),
                        (np.uint32, [0]), (np.int32, [0]),
                        (np.uint32, [1]), (np.int32, [0]),  # inactive child 1 ignored!
                    ],
                    vl,
                ),
            ),
            ({"ns": [None]}, 0),
        )

        # 5. Present optional(string[1], string_capacity=4)
        abi_str = {
            "version": 4, "lanes": vl, "inputs": [], "input_types": [],
            "output_tree": [[2, 0, 1], [0, 1, 0]],
            "outputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 4, 0], [1, 0, 1, 1]],
            "output_types": [
                {"name": "os", "role": "data", "shape": [], "dtype": "i64"},
                {"role": "data", "shape": [1], "dtype": "string", "string_capacity": 4},
            ],
        }
        out_s = na.decode_outputs(
            abi_str,
            _i64_reader([(np.uint32, [1]), (np.int32, [0]), (np.int32, [104, 105, 0, 0]), (np.int32, [2])], vl),
        )[0]["os"]
        self.assertEqual(out_s.tolist(), ["hi"])

    def test_session_unpack_and_resident_nested_check(self):
        self.assertIsNone(session._unpack_value(None, tree_node=("optional", 0, ()), port_types=[{"dtype": "i64"}]))
        vl = machine.load("mini").vlanes
        abi = _empty_opt_abi(vl, role="state")
        roots = na.parse_tree(abi["output_tree"], abi["output_types"], allow_empty_optional=True)
        self.assertEqual(roots, [("optional", 0, ())])


if __name__ == "__main__":
    unittest.main()
