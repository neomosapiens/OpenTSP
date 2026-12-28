"""Offline CPU regression tests for collision-free root port naming in `_native_abi`."""
import base64
from hashlib import sha256
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import _deployment_contract, _native_abi, machine  # noqa: E402
from tspc.faults import DeviceFault  # noqa: E402


def _flat_output_abi(names, version, vl, shape=(2,), dtype="f32"):
    split = version in (2, 3, 4)
    output_types = [
        ({} if name is None else {"name": name}) | {"dtype": dtype, "shape": list(shape)}
        for name in names
    ]
    n_elems = 1
    for d in shape:
        n_elems *= d
    outputs = []
    for slot in range(len(names)):
        offset = 0
        while offset < n_elems:
            count = min(vl, n_elems - offset)
            outputs.append([slot, offset, count, 0] if split else [slot, offset, count])
            offset += count
    return {
        "version": version,
        "rank": 0,
        "lanes": vl,
        "input_types": [],
        "inputs": [],
        "output_types": output_types,
        "outputs": outputs,
    }


def _flat_reader(values_per_slot, vl):
    vecs = []
    for arr in values_per_slot:
        flat = np.asarray(arr, np.float32).reshape(-1)
        if flat.size == 0:
            continue
        offset = 0
        while offset < flat.size:
            part = flat[offset : offset + vl]
            vec = np.zeros(vl, np.float32)
            vec[: part.size] = part
            vecs.append(vec)
            offset += part.size

    def _read(idx, dt):
        return vecs[idx].view(dt)

    return _read


class NativeAbiPortNamesTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])
        self.assertNotIn("torch", sys.modules)

    def test_output_collision_chains_order_and_raw_bytes_across_profiles_and_versions(self):
        nan_bits = np.frombuffer(np.uint32(0x7FC00041).tobytes(), dtype=np.float32)[0]
        subnormal = np.frombuffer(np.uint32(0x00000001).tobytes(), dtype=np.float32)[0]
        cases = [
            ("legacy_single", [None], ["output_0"]),
            ("legacy_two_absent", [None, None], ["output_0", "output_1"]),
            ("legacy_y_absent", ["y", None], ["y", "output_1"]),
            ("explicit_after_absent", ["y", None, "output_1"], ["y", "output_1_1", "output_1"]),
            ("explicit_before_absent", ["output_1", None], ["output_1", "output_1_1"]),
            ("chain_absent_first", [None, "output_0", "output_0_1"], ["output_0_2", "output_0", "output_0_1"]),
            ("repeat_with_output_1", ["x", None, "output_1", None], ["x", "output_1_1", "output_1", "output_3"]),
            (
                "repeat_with_output_1_1_chain",
                ["x", None, "output_1", None, "output_1_1"],
                ["x", "output_1_2", "output_1", "output_3", "output_1_1"],
            ),
            (
                "adversarial_valid_names",
                ["@region/0", "y/0:1", " output_0", "output_0 ", "café", "__proto__", "a.b", "output_-1", None],
                ["@region/0", "y/0:1", " output_0", "output_0 ", "café", "__proto__", "a.b", "output_-1", "output_8"],
            ),
        ]
        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes
            for version in (1, 2, 4):
                for label, raw_names, expected_names in cases:
                    with self.subTest(profile=profile, version=version, case=label):
                        abi = _flat_output_abi(raw_names, version, vl, shape=(2,))
                        distinct_vals = [
                            np.array([float(i) + 0.25, -float(i) - 0.5], np.float32)
                            for i in range(len(raw_names))
                        ]
                        if len(distinct_vals) >= 2:
                            distinct_vals[0] = np.array([-0.0, nan_bits], np.float32)
                            distinct_vals[1] = np.array([+0.0, subnormal], np.float32)

                        pub = _native_abi.public_ports(abi, "outputs")
                        self.assertEqual([p["name"] for p in pub], expected_names)
                        # Resolved public ports pass normal admission uniqueness checks.
                        admitted = _deployment_contract.ports(pub, native=True)
                        self.assertEqual(list(admitted), expected_names)

                        # Distinct raw values preserved in exact order and bits.
                        decoded, status = _native_abi.decode_outputs(abi, _flat_reader(distinct_vals, vl))
                        self.assertEqual(status, 0)
                        self.assertEqual(list(decoded), expected_names)
                        for name, want in zip(expected_names, distinct_vals, strict=True):
                            self.assertEqual(decoded[name].tobytes(), want.tobytes())

                        # Identical shared raw bytes still produce distinct independent entries.
                        shared = np.array([-0.0, float(np.inf)], np.float32)
                        shared_decoded, _ = _native_abi.decode_outputs(
                            abi, _flat_reader([shared] * len(raw_names), vl)
                        )
                        self.assertEqual(list(shared_decoded), expected_names)
                        for name in expected_names:
                            self.assertEqual(shared_decoded[name].tobytes(), shared.tobytes())
                        if len(expected_names) >= 2:
                            shared_decoded[expected_names[0]][0] = 99.0
                            self.assertEqual(
                                shared_decoded[expected_names[1]].tobytes(), shared.tobytes()
                            )

    def test_v1_and_v2_v4_per_version_binding_constraints_preserved(self):
        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes
            bad_v1 = _flat_output_abi(["y", None, "output_1"], 1, vl)
            bad_v1["outputs"][0] = [0, 0, 2, 0]
            with self.assertRaisesRegex(ValueError, "word does not match"):
                _native_abi.decode_outputs(bad_v1, _flat_reader([np.ones(2, np.float32)] * 3, vl))

            for version in (2, 4):
                bad_split = _flat_output_abi(["y", None, "output_1"], version, vl)
                bad_split["outputs"][0] = [0, 0, 2]
                with self.assertRaisesRegex(ValueError, "word does not match"):
                    _native_abi.decode_outputs(bad_split, _flat_reader([np.ones(2, np.float32)] * 3, vl))

    def test_v4_nested_repeated_roots_children_ordinals_and_bind_ports_state(self):
        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes
            # Roots (ordinals 0..4):
            #   0: optional "o" (flat slots 0, 1)
            #   1: optional None -> collides with root 3 "output_1" -> "output_1_1" (flat slots 2, 3)
            #   2: sequence None -> "output_2" (flat slots 4, 5)
            #   3: leaf "output_1" (flat slot 6)
            #   4: state leaf "s" (flat slot 7)
            abi = {
                "version": 4,
                "rank": 0,
                "lanes": vl,
                "input_types": [
                    {"name": "req", "dtype": "f32", "shape": [2], "role": "data"},
                    {"name": "s", "dtype": "f32", "shape": [2], "role": "state"},
                ],
                "inputs": [[0, 0, 2, 0], [1, 0, 2, 0]],
                "output_types": [
                    {"name": "o", "dtype": "i64", "shape": []},
                    {"dtype": "f32", "shape": [2]},  # anonymous child slot 1
                    {"dtype": "i64", "shape": []},  # unnamed root 1
                    {"dtype": "f32", "shape": [2]},  # anonymous child slot 3
                    {"dtype": "i64", "shape": []},  # unnamed root 2 (seq len)
                    {"dtype": "f32", "shape": [2]},  # anonymous child slot 5
                    {"name": "output_1", "dtype": "f32", "shape": [2]},  # root 3
                    {"name": "s", "dtype": "f32", "shape": [2], "role": "state"},  # root 4
                ],
                "output_tree": [
                    [2, 0, 1], [0, 1, 0],
                    [2, 2, 1], [0, 3, 0],
                    [1, 4, 1], [0, 5, 0],
                    [0, 6, 0],
                    [0, 7, 0],
                ],
                "outputs": [
                    [0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 2, 0],
                    [2, 0, 1, 0], [2, 0, 1, 1], [3, 0, 2, 0],
                    [4, 0, 1, 0], [4, 0, 1, 1], [5, 0, 2, 0],
                    [6, 0, 2, 0],
                    [7, 0, 2, 0],
                ],
                "state": [[1, 4]],
            }
            p_o = np.array([1.0, 2.0], np.float32)
            p_rep = np.array([3.0, 4.0], np.float32)
            p_seq = np.array([5.0, 6.0], np.float32)
            p_out1 = np.array([-9.0, -8.0], np.float32)
            p_state = np.array([7.5, -0.0], np.float32)

            def _read(idx, dt, _vl=vl):
                u = np.zeros(_vl, np.uint32)
                if idx in (0, 3, 6):
                    u[0] = 1
                    return u.view(dt)
                if idx in (1, 4, 7):
                    return u.view(dt)
                data = {2: p_o, 5: p_rep, 8: p_seq, 9: p_out1, 10: p_state}[idx]
                out = np.zeros(_vl, np.float32)
                out[:2] = data
                return out.view(dt)

            pub_out = _native_abi.public_ports(abi, "outputs")
            expected = ["o", "output_1_1", "output_2", "output_1", "s"]
            self.assertEqual([p["name"] for p in pub_out], expected)
            self.assertEqual(list(_deployment_contract.ports(pub_out, native=True)), expected)

            decoded, st = _native_abi.decode_outputs(abi, _read)
            self.assertEqual(st, 0)
            self.assertEqual(list(decoded), expected)
            self.assertEqual(decoded["o"].tobytes(), p_o.tobytes())
            self.assertEqual(decoded["output_1_1"].tobytes(), p_rep.tobytes())
            self.assertEqual(len(decoded["output_2"]), 1)
            self.assertEqual(decoded["output_2"][0].tobytes(), p_seq.tobytes())
            self.assertEqual(decoded["output_1"].tobytes(), p_out1.tobytes())
            self.assertEqual(decoded["s"].tobytes(), p_state.tobytes())

            # Legal aliased output home preserved through bind_ports with word=[0].
            pub_in = _native_abi.public_ports(abi, "inputs")
            manifest = {
                "args": [
                    {"index": 0, "addr": 0, "slices": [0], "dtype": "f32"},
                    {"index": 1, "addr": 1, "slices": [0], "dtype": "f32"},
                ],
                "results": [
                    {"addr": 10 + i, "slices": [0], "dtype": "i32" if i in (0, 1, 3, 4, 6, 7) else "f32"}
                    for i in range(len(abi["outputs"]))
                ],
            }
            manifest["results"][5]["addr"] = manifest["results"][2]["addr"]
            bound = _native_abi.bind_ports(abi, manifest, pub_in, pub_out)
            self.assertEqual([p["name"] for p in bound["outputs"]], expected)
            self.assertEqual(bound["outputs_vectors"][2]["word"], [0])
            self.assertEqual(bound["outputs_vectors"][5]["homes"], bound["outputs_vectors"][2]["homes"])

            # Resident state filtering leaves public request input intact.
            req = np.array([1.25, -2.5], np.float32)
            encoded = _native_abi.encode_inputs(abi, {"req": req}, resident={"s"}, initialize=False)
            self.assertEqual(list(encoded), [0])
            self.assertEqual(encoded[0][:2].tobytes(), req.tobytes())

    def test_explicit_output_names_override_and_pre_io_validation_with_status_first(self):
        abi = _flat_output_abi(["y", None, "output_1"], 4, 4)
        abi["status"] = {"result": 3, "lane": 0, "codes": {"bad_idx": 7}}
        vals = [
            np.array([1.0, 2.0], np.float32),
            np.array([3.0, 4.0], np.float32),
            np.array([5.0, 6.0], np.float32),
        ]
        reads = []

        def _make_reader(status_val=0):
            def _read(idx, dt):
                reads.append(idx)
                if idx == 3:
                    v = np.zeros(4, np.int32)
                    v[0] = status_val
                    return v.view(dt)
                v = np.zeros(4, np.float32)
                v[:2] = vals[idx]
                return v.view(dt)

            return _read

        # Valid explicit override takes precedence in exact order, including reusing source names.
        override = ("output_1", "y", "extra")
        pub_ovr = _native_abi.public_ports(abi, "outputs", names=override)
        self.assertEqual([p["name"] for p in pub_ovr], list(override))
        decoded, st = _native_abi.decode_outputs(abi, _make_reader(0), output_names=override)
        self.assertEqual(st, 0)
        self.assertEqual(list(decoded), list(override))
        for name, want in zip(override, vals, strict=True):
            self.assertEqual(decoded[name].tobytes(), want.tobytes())

        # Invalid caller overrides rejected with ZERO read_slot_fn calls (before status read).
        bad_overrides = [
            ("dup", ["z", "z", "w"], "duplicate"),
            ("empty", ["a", "", "c"], "invalid"),
            ("nonstr", ["a", 123, "c"], "invalid"),
            ("bool", ["a", True, "c"], "invalid"),
            ("str", "abc", "invalid"),
            ("bytes", b"abc", "invalid"),
            ("noniter", 42, "invalid"),
            ("short", ["a", "b"], "output name count 2 != 3"),
            ("long", ["a", "b", "c", "d"], "output name count 4 != 3"),
        ]
        for label, bad_names, pattern in bad_overrides:
            with self.subTest(bad_override=label):
                reads.clear()
                with self.assertRaisesRegex(ValueError, pattern):
                    _native_abi.decode_outputs(abi, _make_reader(7), output_names=bad_names)
                self.assertEqual(reads, [])
                with self.assertRaises(ValueError):
                    _native_abi.public_ports(abi, "outputs", names=bad_names)

        # Valid override with status != 0 still reads ONLY status slot and raises DeviceFault.
        reads.clear()
        with self.assertRaises(DeviceFault):
            _native_abi.decode_outputs(abi, _make_reader(7), output_names=override)
        self.assertEqual(reads, [3])

        reads.clear()
        out_st, st = _native_abi.decode_outputs(
            abi, _make_reader(7), output_names=override, check_status=False
        )
        self.assertEqual((out_st, st, reads), ({}, 7, [3]))

    def test_malformed_explicit_abi_names_never_auto_renamed(self):
        bad_cases = [
            ("dup_explicit", ["y", "y"], "duplicate"),
            ("dup_after_other", ["y", "a", "y"], "duplicate"),
            ("empty_explicit", ["y", ""], "invalid"),
            ("int_explicit", ["y", 5], "invalid"),
            ("bool_explicit", ["y", False], "invalid"),
        ]
        for label, raw_names, pattern in bad_cases:
            with self.subTest(case=label):
                abi = _flat_output_abi(raw_names, 4, 4)
                abi["status"] = {"result": len(raw_names), "lane": 0, "codes": {}}
                reads = []

                def _read(idx, dt, _reads=reads):
                    _reads.append(idx)
                    return np.zeros(4, np.int32).view(dt)

                with self.assertRaisesRegex(ValueError, pattern):
                    _native_abi.public_ports(abi, "outputs")
                # Even with explicit caller override, malformed duplicate/invalid ABI names are rejected.
                with self.assertRaisesRegex(ValueError, pattern):
                    _native_abi.public_ports(
                        abi, "outputs", names=[f"o{i}" for i in range(len(raw_names))]
                    )
                with self.assertRaisesRegex(ValueError, pattern):
                    _native_abi.decode_outputs(abi, _read)
                self.assertEqual(reads, [])

    def test_input_namespaces_defaults_weights_and_hidden_collision_resolution(self):
        # Input collision [nil, input_0, input_0_1] across public_ports, validate_feeds, zeros_feeds, encode_inputs, decode_defaults.
        abi = {
            "version": 1,
            "rank": 0,
            "lanes": 4,
            "input_types": [
                {"dtype": "f32", "shape": [2], "role": "data"},
                {"name": "input_0", "dtype": "i32", "shape": [2], "role": "data"},
                {"name": "input_0_1", "dtype": "f32", "shape": [2], "role": "data"},
            ],
            "inputs": [[0, 0, 2], [1, 0, 2], [2, 0, 2]],
            "output_types": [
                {"name": "input_0", "dtype": "f32", "shape": [2]},
                {"dtype": "f32", "shape": [2]},
            ],
            "outputs": [[0, 0, 2], [1, 0, 2]],
        }
        self.assertEqual(
            [p["name"] for p in _native_abi.public_ports(abi, "inputs")],
            ["input_0_2", "input_0", "input_0_1"],
        )
        # Output namespace is independent from input namespace.
        self.assertEqual(
            [p["name"] for p in _native_abi.public_ports(abi, "outputs")],
            ["input_0", "output_1"],
        )

        zf = _native_abi.zeros_feeds(abi)
        self.assertEqual(list(zf), ["input_0_2", "input_0", "input_0_1"])
        self.assertEqual(zf["input_0_2"].dtype, np.float32)
        self.assertEqual(zf["input_0"].dtype, np.int32)
        self.assertEqual(zf["input_0_1"].dtype, np.float32)

        feed = {
            "input_0_2": np.array([1.25, -0.0], np.float32),
            "input_0": np.array([7, -8], np.int32),
            "input_0_1": np.array([3.5, 4.5], np.float32),
        }
        checked = _native_abi.validate_feeds(abi, feed)
        self.assertEqual(list(checked), ["input_0_2", "input_0", "input_0_1"])
        enc = _native_abi.encode_inputs(abi, checked)
        self.assertEqual(enc[0][:2].tobytes(), feed["input_0_2"].tobytes())
        self.assertEqual(enc[1][:2].tobytes(), feed["input_0"].tobytes())
        self.assertEqual(enc[2][:2].tobytes(), feed["input_0_1"].tobytes())

        rec = {
            "inputs": _native_abi.public_ports(abi, "inputs"),
            "vector_abi": abi,
            "defaults": {
                "input_0_2": {
                    "shape": [2],
                    "dtype": "float32",
                    "data": base64.b64encode(feed["input_0_2"].tobytes()).decode("ascii"),
                },
                "input_0": {
                    "shape": [2],
                    "dtype": "int32",
                    "data": base64.b64encode(feed["input_0"].tobytes()).decode("ascii"),
                },
            },
        }
        defs = _native_abi.decode_defaults(rec)
        self.assertEqual(defs["input_0_2"].tobytes(), feed["input_0_2"].tobytes())
        self.assertEqual(defs["input_0"].tobytes(), feed["input_0"].tobytes())

        # Unnamed data root 0 skips explicit weight "input_0" and hidden "input_0_1" -> "input_0_2".
        w_val = np.array([9.0, 10.0], np.float32)
        w_raw = w_val.tobytes()
        abi_w = {
            "version": 4,
            "rank": 0,
            "lanes": 4,
            "input_types": [
                {"dtype": "f32", "shape": [2], "role": "data"},  # root 0 -> input_0_2
                {"dtype": "i64", "shape": [], "role": "data"},  # root 1 opt
                {"dtype": "f32", "shape": [2], "role": "data"},  # anon child slot 2
                {"name": "input_0", "dtype": "f32", "shape": [2], "role": "weight"},  # root 2
                {"name": "input_0_1", "dtype": "f32", "shape": [2], "role": "data"},  # root 3 (hidden)
                {"dtype": "f32", "shape": [2], "role": "weight"},  # root 4 -> input_4 (not input_5)
            ],
            "input_tree": [[0, 0, 0], [2, 1, 1], [0, 2, 0], [0, 3, 0], [0, 4, 0], [0, 5, 0]],
            "inputs": [
                [0, 0, 2, 0],
                [1, 0, 1, 0], [1, 0, 1, 1], [2, 0, 2, 0],
                [3, 0, 2, 0],
                [4, 0, 2, 0],
                [5, 0, 2, 0],
            ],
            "output_types": [],
            "outputs": [],
        }
        pub_vis = _native_abi.public_ports(abi_w, "inputs", include_weights=False, hidden={"input_0_1"})
        self.assertEqual([p["name"] for p in pub_vis], ["input_0_2", "input_1"])
        enc_w = _native_abi.encode_inputs(
            abi_w,
            {"input_0_2": feed["input_0_2"], "input_1": None},
            embedded_weights={"input_0": w_val, "input_4": w_val},
            hidden_values={"input_0_1": feed["input_0_1"]},
        )
        self.assertEqual(enc_w[0][:2].tobytes(), feed["input_0_2"].tobytes())
        self.assertEqual(enc_w[4][:2].tobytes(), w_raw)
        self.assertEqual(enc_w[5][:2].tobytes(), feed["input_0_1"].tobytes())
        self.assertEqual(enc_w[6][:2].tobytes(), w_raw)

        # verify_embedded_weights uses root ordinals (input_4, not flat slot input_5).
        w_enc, w_dig = _native_abi.encode_embedded_weights({"input_0": w_val, "input_4": w_val})
        self.assertEqual(w_dig["input_0"], sha256(w_raw).hexdigest())
        _native_abi.verify_embedded_weights({"weights": w_enc, "weight_digests": w_dig}, abi_w)

        # Duplicate explicit input name rejected across input helpers.
        abi_dup_in = {
            "version": 1,
            "rank": 0,
            "lanes": 4,
            "input_types": [
                {"name": "x", "dtype": "f32", "shape": [2], "role": "data"},
                {"name": "x", "dtype": "f32", "shape": [2], "role": "data"},
            ],
            "inputs": [[0, 0, 2], [1, 0, 2]],
            "output_types": [],
            "outputs": [],
        }
        with self.assertRaisesRegex(ValueError, "duplicate inputs port name"):
            _native_abi.public_ports(abi_dup_in, "inputs")
        with self.assertRaisesRegex(ValueError, "duplicate inputs port name"):
            _native_abi.validate_feeds(abi_dup_in, {"x": np.zeros(2, np.float32)})
        with self.assertRaisesRegex(ValueError, "duplicate inputs port name"):
            _native_abi.zeros_feeds(abi_dup_in)
        with self.assertRaisesRegex(ValueError, "duplicate inputs port name"):
            _native_abi.encode_inputs(abi_dup_in, {"x": np.zeros(2, np.float32)})
        with self.assertRaisesRegex(ValueError, "duplicate inputs port name"):
            _native_abi.verify_embedded_weights({}, abi_dup_in)


if __name__ == "__main__":
    unittest.main()
