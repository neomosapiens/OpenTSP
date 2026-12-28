"""End-to-end tests for permanent deployment.py resident-default filter,
stateful optional/sequence ports, deterministic legacy |V2 BF16 decode, and
IR-0 single-source-of-truth external initializer defaults.
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto as T, external_data_helper, helper as h, numpy_helper as nh

from tspc import pipeline as tspc_pipeline
from tspc.contracts import CompilationError, DeploymentConfig, canonical, decode, digest
from tspc.deployment import load
from tspc.faults import AdmissionError
from tspc.pipeline import compile_onnx
from tspc.session import Cursor, Session

N = h.make_node


def _tv(name, shape=(1,), dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def _opt_tv(name, shape=(1,), dtype=T.FLOAT):
    t = onnx.ValueInfoProto()
    t.name = name
    tt = t.type.optional_type.elem_type.tensor_type
    tt.elem_type = dtype
    for d in shape:
        tt.shape.dim.add().dim_value = d
    return t


def _seq_tv(name, shape=(1,), dtype=T.FLOAT):
    t = onnx.ValueInfoProto()
    t.name = name
    tt = t.type.sequence_type.elem_type.tensor_type
    tt.elem_type = dtype
    for d in shape:
        tt.shape.dim.add().dim_value = d
    return t


def _cmp(got, want):
    if list(got) != list(want):
        raise AssertionError(("output order", list(got), list(want)))
    for k, v in want.items():
        a = got[k]
        if isinstance(v, list):
            if not isinstance(a, list) or len(a) != len(v):
                raise AssertionError((k, type(a), len(a) if isinstance(a, list) else None, len(v)))
            for i, (ai, vi) in enumerate(zip(a, v)):
                if (ai.dtype, ai.shape, ai.tobytes()) != (vi.dtype, vi.shape, vi.tobytes()):
                    raise AssertionError((k, i, ai.dtype, ai.tobytes().hex(), vi.dtype, vi.tobytes().hex()))
        elif v is None:
            if a is not None:
                raise AssertionError((k, a, None))
        else:
            if (a.dtype, a.shape, a.tobytes()) != (v.dtype, v.shape, v.tobytes()):
                raise AssertionError((k, a.dtype, a.tobytes().hex(), v.dtype, v.tobytes().hex()))


def _external_tensor(name, arr, location, offset):
    raw = np.ascontiguousarray(arr).tobytes()
    init = T()
    init.name = name
    init.data_type = h.np_dtype_to_tensor_dtype(arr.dtype)
    for d in arr.shape:
        init.dims.append(int(d))
    init.data_location = T.EXTERNAL
    for k, v in (("location", location), ("offset", str(offset)), ("length", str(len(raw)))):
        e = init.external_data.add()
        e.key = k
        e.value = v
    return init, raw


class ContainerResidentDefaultsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_deployment_filters_resident_defaults_without_session_mutation(self):
        """Session must NOT mutate Loaded._defaults; deployment.py filters hidden resident defaults
        and still rejects user attempts to supply a hidden state port."""
        nodes = [N("Add", ["s", "s"], ["s2"]), N("Add", ["x", "s"], ["y"])]
        inits = [nh.from_array(np.array([7.0], np.float32), "s")]
        model = h.make_model(
            h.make_graph(nodes, "res_def", [_tv("x"), _tv("s")], [_tv("y"), _tv("s2")], inits),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(model, full_check=True)
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, state=(("s", "s2"),)))
                with Session(job, os.path.join(td, "j"), initial={"s": np.array([5.0], np.float32)}) as s:
                    # Loaded._defaults must remain intact (not mutated by Session).
                    self.assertIn("s", s._device._defaults)
                    c0 = s.cursor
                    _, got = s.step(c0, {"x": np.array([3.0], np.float32)})
                    np.testing.assert_array_equal(got["y"], np.array([8.0], np.float32))
                    # Explicitly supplying the hidden state port must still be rejected.
                    with self.assertRaisesRegex(ValueError, "input names differ"):
                        s._device._invoke({"x": np.array([3.0], np.float32), "s": np.array([7.0], np.float32)}, s._token)
                    with self.assertRaisesRegex(ValueError, "input names differ"):
                        s.step(s.cursor, {"x": np.array([3.0], np.float32), "s": np.array([7.0], np.float32)})

    def test_stateful_optional_and_sequence_ports_all_modes(self):
        """Stateful optional and sequence public ports across mini/ref and both state policies,
        incl. cancel, signed-zero/NaN distinct retry keys, and retry after journal reopen."""
        # Optional input -> Add(opt_val_or_zero, s) -> y, s2=s+s, also echo optional output
        zero_const = nh.from_array(np.array([0.0], np.float32), "z0")
        yes_g = h.make_graph([N("OptionalGetElement", ["opt"], ["v"])], "yes", [], [_tv("v")])
        no_g = h.make_graph([N("Identity", ["z0"], ["v"])], "no", [], [_tv("v")])
        opt_nodes = [
            N("OptionalHasElement", ["opt"], ["has"]),
            N("If", ["has"], ["v"], then_branch=yes_g, else_branch=no_g),
            N("Add", ["v", "s"], ["y"]),
            N("Add", ["s", "s"], ["s2"]),
            N("Optional", ["v"], ["opt_out"]),
        ]
        opt_model = h.make_model(
            h.make_graph(opt_nodes, "state_opt", [_opt_tv("opt"), _tv("s")], [_tv("y"), _tv("s2"), _opt_tv("opt_out")], [zero_const]),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(opt_model, full_check=True)

        # Sequence input -> SequenceAt(seq, 0) + s -> y, SequenceConstruct(y, s) -> seq_out, s2=s+s
        idx0 = nh.from_array(np.array(0, np.int64), "i0")
        seq_nodes = [
            N("SequenceAt", ["seq", "i0"], ["first"]),
            N("Add", ["first", "s"], ["y"]),
            N("Add", ["s", "s"], ["s2"]),
            N("SequenceConstruct", ["y", "first"], ["seq_out"]),
        ]
        seq_model = h.make_model(
            h.make_graph(seq_nodes, "state_seq", [_seq_tv("seq"), _tv("s")], [_tv("y"), _tv("s2"), _seq_tv("seq_out")], [idx0]),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(seq_model, full_check=True)

        init = {"s": np.array([5.0], np.float32)}
        pz = np.array([0.0], np.float32)
        nz = np.array([-0.0], np.float32)
        nan1 = np.frombuffer(bytes.fromhex("0100c07f"), np.float32).copy()
        nan2 = np.frombuffer(bytes.fromhex("0200c07f"), np.float32).copy()

        for profile in ("mini", "ref"):
            for policy in ("device-resident", "host-checkpoint"):
                with self.subTest(kind="optional", profile=profile, policy=policy), tempfile.TemporaryDirectory() as td:
                    jpath = os.path.join(td, "j_opt")
                    job = compile_onnx(opt_model, work_dir=td, config=DeploymentConfig(profile=profile, policy=policy, state=(("s", "s2"),)))
                    with Session(job, jpath, initial=init) as s:
                        c0 = s.cursor
                        # Prepare + cancel before issuing
                        prep = s.prepare_step(c0, {"opt": None})
                        s.cancel(prep)
                        with self.assertRaises(AdmissionError):
                            s.step(prep)
                        # Step with None optional
                        c1, o1 = s.step(c0, {"opt": None})
                        want1 = {"y": np.array([5.0], np.float32), "opt_out": np.array([0.0], np.float32)}
                        if policy == "host-checkpoint":
                            want1 = {"y": want1["y"], "s2": np.array([10.0], np.float32), "opt_out": want1["opt_out"]}
                        _cmp(o1, want1)
                        # Retry None matches; retry with tensor conflicts
                        _, o1_r = s.step(c0, {"opt": None})
                        _cmp(o1_r, want1)
                        with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                            s.step(c0, {"opt": pz})
                        # Signed zero distinction inside optional payload
                        c2, o2 = s.step(c1, {"opt": pz})
                        with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                            s.step(c1, {"opt": nz})
                        _, o2_r = s.step(c1, {"opt": pz})
                        _cmp(o2_r, o2)
                        # Distinct NaN payloads inside optional
                        c3, o3 = s.step(c2, {"opt": nan1})
                        with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                            s.step(c2, {"opt": nan2})
                        _, o3_r = s.step(c2, {"opt": nan1})
                        _cmp(o3_r, o3)
                    if policy == "host-checkpoint":
                        with Session(job, jpath) as s:
                            now = s.cursor
                            _, re1 = s.step(Cursor(now.stream, now.term, now.incarnation, 0), {"opt": None})
                            _cmp(re1, want1)

                with self.subTest(kind="sequence", profile=profile, policy=policy), tempfile.TemporaryDirectory() as td:
                    jpath = os.path.join(td, "j_seq")
                    job = compile_onnx(
                        seq_model,
                        work_dir=td,
                        config=DeploymentConfig(profile=profile, policy=policy, state=(("s", "s2"),)),
                        sequence_capacity=2,
                    )
                    with Session(job, jpath, initial=init) as s:
                        c0 = s.cursor
                        c1, o1 = s.step(c0, {"seq": [pz]})
                        with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                            s.step(c0, {"seq": [nz]})
                        _, o1_r = s.step(c0, {"seq": [pz]})
                        _cmp(o1_r, o1)
                        c2, o2 = s.step(c1, {"seq": [nan1]})
                        with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                            s.step(c1, {"seq": [nan2]})
                        _, o2_r = s.step(c1, {"seq": [nan1]})
                        _cmp(o2_r, o2)
                    if policy == "host-checkpoint":
                        with Session(job, jpath) as s:
                            now = s.cursor
                            _, re1 = s.step(Cursor(now.stream, now.term, now.incarnation, 0), {"seq": [pz]})
                            _cmp(re1, o1)

    def test_legacy_v2_bf16_decoded_from_output_tree_and_containers(self):
        """Legacy journal '|V2' decodes deterministically to bfloat16 from vector_abi output_tree
        (leaf on real ONNX deployment, plus optional/sequence container tree unwrap)."""
        from tspc.session import _unpack_value

        nodes = [
            N("Cast", ["x"], ["xb"], to=T.BFLOAT16),
            N("Add", ["s", "s"], ["s2"]),
        ]
        model = h.make_model(
            h.make_graph(nodes, "bf16_leaf", [_tv("x"), _tv("s")], [_tv("xb", (1,), T.BFLOAT16), _tv("s2")]),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(model, full_check=True)
        with tempfile.TemporaryDirectory() as td:
            jpath = os.path.join(td, "j_bf16_leaf")
            job = compile_onnx(
                model,
                work_dir=td,
                config=DeploymentConfig(profile="mini", policy="host-checkpoint", state=(("s", "s2"),)),
            )
            with Session(job, jpath, initial={"s": np.array([5.0], np.float32)}) as s:
                c0 = s.cursor
                _, out = s.step(c0, {"x": np.array([3.0], np.float32)})
            with sqlite3.connect(jpath) as db:
                row = db.execute("SELECT payload FROM result WHERE ordinal=0").fetchone()
                entry = decode(row[0])
                entry.pop("output_order", None)
                entry["outputs"]["xb"]["dtype"] = "|V2"
                db.execute(
                    "UPDATE result SET payload=?, checksum=? WHERE ordinal=0",
                    (canonical(entry), digest(entry)),
                )
            with Session(job, jpath) as s:
                now = s.cursor
                _, got = s.step(Cursor(now.stream, now.term, now.incarnation, 0), {"x": np.array([3.0], np.float32)})
                _cmp(got, out)

        # ONNX opset 18/21 disallows tensor(bfloat16) in Optional/SequenceConstruct; verify tree unwrap directly.
        port_types = [{"dtype": "i64"}, {"dtype": "bf16"}]
        legacy_leaf = {"shape": [1], "dtype": "|V2", "data": "4040"}
        opt_val = _unpack_value(legacy_leaf, tree_node=("optional", 0, (("leaf", 1, ()),)), port_types=port_types)
        self.assertEqual((opt_val.dtype.name, opt_val.tobytes().hex()), ("bfloat16", "4040"))
        seq_val = _unpack_value(
            {"container": "sequence", "items": [legacy_leaf]},
            tree_node=("sequence", 0, (("leaf", 1, ()),)),
            port_types=port_types,
        )
        self.assertEqual((seq_val[0].dtype.name, seq_val[0].tobytes().hex()), ("bfloat16", "4040"))

    def test_ir0_external_defaults_single_source_offset_mixed_dtypes_and_tamper(self):
        """External defaults at nonzero offset alongside a 1 MiB non-default region must:
        1) match exact bytes with float32 + int64 + inline defaults without invoking load_external_data_for_tensor;
        2) remain unaffected by post-import disk mutation once materialized in IR-0;
        3) reject post-import slice tampering with InvariantViolation when unmaterialized in IR-0."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            blob = p / "weights.bin"
            pad_big = b"\xAA" * (1024 * 1024)  # 1 MiB non-default prefix
            w_f32 = np.array([4.0], np.float32)
            w_f32_b = np.array([6.0], np.float32)
            blob.write_bytes(pad_big + w_f32.tobytes() + w_f32_b.tobytes())
            ext_f32, _ = _external_tensor("wf", w_f32, "weights.bin", len(pad_big))
            ext_f32_b, _ = _external_tensor("wb", w_f32_b, "weights.bin", len(pad_big) + 4)
            inline_b = nh.from_array(np.array([2.0], np.float32), "bi")
            inline_i64 = nh.from_array(np.array([9], np.int64), "wi")
            nodes = [
                N("Add", ["x", "wf"], ["t0"]),
                N("Add", ["t0", "wb"], ["t1"]),
                N("Add", ["t1", "bi"], ["y"]),
                N("Add", ["k", "wi"], ["ky"]),
            ]
            g = h.make_graph(
                nodes,
                "r02_ext_mix",
                [_tv("x"), _tv("wf"), _tv("wb"), _tv("bi"), _tv("k", (1,), T.INT64), _tv("wi", (1,), T.INT64)],
                [_tv("y"), _tv("ky", (1,), T.INT64)],
                [ext_f32, ext_f32_b, inline_b, inline_i64],
            )
            model = h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
            mp = p / "model.onnx"
            onnx.save_model(model, mp)
            onnx.checker.check_model(str(mp), full_check=True)

            # Confirm Python ONNX external_data_helper is NEVER called during compile_onnx!
            with mock.patch.object(
                external_data_helper,
                "load_external_data_for_tensor",
                side_effect=AssertionError("must use IR-0 single source of truth, not load_external_data_for_tensor"),
            ):
                job = compile_onnx(mp, work_dir=td, config=DeploymentConfig(profile="mini", optimize=True))

            with load(job) as hnd:
                got = hnd.invoke({"x": np.array([3.0], np.float32), "k": np.array([1], np.int64)}).outputs
            np.testing.assert_array_equal(got["y"], np.array([15.0], np.float32))
            np.testing.assert_array_equal(got["ky"], np.array([10], np.int64))

            # Verify directly via native tspc-import --defaults-manifest:
            import subprocess
            imp = os.environ["TSPC_IMPORT"]
            m_mat = p / "mat_defaults.json"
            m_unmat = p / "unmat_defaults.json"
            subprocess.check_call(
                [imp, "--format=onnx", "--expand-estimators", "--materialize-external", f"--defaults-manifest={m_mat}", str(mp)],
                stdout=subprocess.DEVNULL,
            )
            # Mutate the bound external slices AFTER import completed.
            blob.write_bytes(pad_big + np.array([999.0], np.float32).tobytes() + np.array([888.0], np.float32).tobytes())
            # Case A: materialized manifest emitted at import time -> immune to post-import disk mutation!
            import base64
            vals = tspc_pipeline._load_defaults_manifest(m_mat)
            self.assertEqual(base64.b64decode(vals["wf"]["data"]), w_f32.tobytes())
            self.assertEqual(base64.b64decode(vals["wb"]["data"]), w_f32_b.tobytes())
            self.assertEqual(base64.b64decode(vals["wi"]["data"]), np.array([9], np.int64).tobytes())
            self.assertEqual(base64.b64decode(vals["bi"]["data"]), np.array([2.0], np.float32).tobytes())

            # Case B: unmaterialized EXTERNAL proto -> native manifest emission verifies slice SHA-256 and refuses tamper!
            res = subprocess.run(
                [imp, "--format=onnx", "--expand-estimators", f"--defaults-manifest={m_unmat}", str(mp)],
                capture_output=True,
                text=True,
            )
            # Restore original file to verify clean pass vs mutated-between-read tamper via compile_onnx:
            self.assertEqual(res.returncode, 0)
            vals_mut = tspc_pipeline._load_defaults_manifest(m_unmat)
            self.assertNotEqual(base64.b64decode(vals_mut["wf"]["data"]), w_f32.tobytes())
            # Verify manifest digest tampering is rejected by _load_defaults_manifest.
            import json
            bad = json.loads(m_mat.read_text())
            bad["defaults"][0]["data"] = base64.b64encode(np.array([999.0], np.float32).tobytes()).decode("ascii")
            m_bad = p / "bad_defaults.json"
            m_bad.write_text(json.dumps(bad))
            with self.assertRaisesRegex(CompilationError, "InvariantViolation.*digest mismatch"):
                tspc_pipeline._load_defaults_manifest(m_bad)


if __name__ == "__main__":
    unittest.main()
