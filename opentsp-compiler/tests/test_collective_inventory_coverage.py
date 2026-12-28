"""Independent collective inventory coverage & discriminator tests (pure CPU, portable)."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(HERE))

import compiler_collective_execution as cce
import compiler_collective_source_check as ccsc
import compiler_source_inventory as csi
from tspc import collectives as py_collectives
from tspc.contracts import CompilationError, DeploymentConfig
if __package__:
    from .tspc_layout import native_source_root
else:
    from tspc_layout import native_source_root
from tspc.distribution import partition
from tspc import machine, pipeline


def _canon_sha(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class CollectiveInventoryCoverageTest(unittest.TestCase):
    def test_01_legacy_162_and_167_preserved_bit_for_bit(self):
        legacy = list(ccsc.fixtures())
        self.assertEqual(len(legacy), 162)
        self.assertEqual(
            _canon_sha(sorted(_canon_sha(r[0]) for r in legacy)),
            "895f6d759f2ad626b901153342986e502243543a1422d42e1322090bb21068d1",
        )
        self.assertEqual(
            _canon_sha([sha256(r[1].encode("utf-8")).hexdigest() for r in legacy]),
            "821ca76240705be0d21c2fdfc564d9012a9fb6270bdf2692a077e287e4d3e5c6",
        )
        base_samples = list(cce.samples())
        ext_samples = list(cce.extended_samples())
        self.assertEqual(len(base_samples), 167)
        self.assertEqual(len(ext_samples), 33)
        full = base_samples + ext_samples
        self.assertEqual(len({_canon_sha(r[0]) for r in full}), 200)

    def test_02_authority_generated_and_ledger_reconcile_without_masking(self):
        auth = csi.collective_authority()
        cases = list(ccsc.fixtures()) + list(ccsc.extended_fixtures())
        gen = csi.collective_generated_from(cases)
        ledger = csi.collective_signature_ledger(cases)
        self.assertEqual(csi.compare({"collectives": auth}, {"collectives": gen}, {"collectives": auth}), [])

        for op in ("all_reduce", "reduce_scatter"):
            self.assertEqual(auth[op]["types"], ["f16", "f32", "i32"])
            self.assertEqual(ledger[op]["types"], ["f16", "f32", "i32"])
        for op in ("all_gather", "all_to_all"):
            self.assertEqual(auth[op]["types"], ["f16", "f32", "i32", "i8", "ui8"])
            self.assertEqual(ledger[op]["types"], ["f16", "f32", "i32", "i8", "ui8"])
        for op in ("reduce_scatter", "all_gather", "all_to_all"):
            self.assertTrue(ledger[op]["explicit_counts_seen"])
            self.assertTrue(ledger[op]["omitted_counts_seen"])
        self.assertFalse(ledger["all_reduce"]["explicit_counts_seen"])
        self.assertTrue(ledger["all_reduce"]["omitted_counts_seen"])

        # Legacy-only fixtures must NOT satisfy extended authority (proves zero silent masking).
        legacy_gen = csi.collective_generated_from(list(ccsc.fixtures()))
        self.assertEqual(csi.compare({"collectives": auth}, {"collectives": legacy_gen}, {"collectives": auth}), ["collectives"])

        # Negative discriminators: dropped i8 alone, dropped ui8 alone, dropped i32, fake counts, swapped algo.
        for mutate in (
            lambda g: g["all_gather"]["types"].remove("i8"),
            lambda g: g["all_to_all"]["types"].remove("ui8"),
            lambda g: g["all_reduce"]["types"].remove("i32"),
            lambda g: g["all_to_all"].__setitem__("counts", False),
            lambda g: g["all_reduce"]["algorithms"].remove("two_phase"),
            lambda g: g["all_to_all"]["algorithms"].__setitem__(1, "tree"),
        ):
            bad = deepcopy(gen)
            mutate(bad)
            self.assertEqual(csi.compare({"collectives": auth}, {"collectives": bad}, {"collectives": auth}), ["collectives"])

        # Standalone wrapper restrictions stay strictly distinct from native census.
        with self.assertRaises(ValueError):
            py_collectives.all_gather((0, 1), 1, lanes=16, dtype="i32")
        with self.assertRaises(ValueError):
            py_collectives.describe("all_to_all", (0, 1), 1, 16, "f32", counts=(0, 1, 1, 0))

    def test_03_extended_exact_tobytes_oracles_and_matrix_counts(self):
        ext = {tuple(map(lambda x: tuple(x) if isinstance(x, list) else x, k[1:])): (inputs, out) for k, _src, inputs, _ints, out, _ord in cce.extended_samples()}
        # i32 modular wrap + signed max
        ar_add_in, ar_add_out = ext[("all_reduce", "i32", "auto", "add", "balanced", (0, 1), None)]
        self.assertEqual(ar_add_out.dtype, np.int32)
        with np.errstate(over="ignore"):
            self.assertEqual(ar_add_out[0].tobytes(), (ar_add_in[0] + ar_add_in[1]).astype(np.int32).tobytes())
        # Signed i8 vs unsigned ui8 distinct dtypes on identical raw bit patterns
        a2a_i8_in, a2a_i8_out = ext[("all_to_all", "i8", "direct", "none", "none", (0, 1), (0, 1, 1, 0))]
        a2a_u8_in, a2a_u8_out = ext[("all_to_all", "ui8", "direct", "none", "none", (0, 1), (0, 1, 1, 0))]
        self.assertEqual(a2a_i8_out.dtype, np.int8)
        self.assertEqual(a2a_u8_out.dtype, np.uint8)
        self.assertEqual(a2a_i8_out[0].tobytes(), a2a_i8_in[1].tobytes())
        self.assertEqual(a2a_i8_out[1].tobytes(), a2a_i8_in[0].tobytes())
        self.assertEqual(a2a_u8_out[0].tobytes(), a2a_u8_in[1].tobytes())
        # Explicit GxG permutations: 3-rank [2,0,1] and asymmetric [0,2,1,0]
        r3_in, r3_out = ext[("all_to_all", "f32", "direct", "none", "none", (2, 0, 1), (0, 1, 0, 0, 0, 2, 1, 0, 0))]
        for got, want_idx in zip(r3_out, (3, 0, 1, 2), strict=True):
            self.assertEqual(got.tobytes(), r3_in[want_idx].tobytes())
        asym_in, asym_out = ext[("all_to_all", "f32", "direct", "none", "none", (0, 1), (0, 2, 1, 0))]
        for got, want_idx in zip(asym_out, (2, 0, 1), strict=True):
            self.assertEqual(got.tobytes(), asym_in[want_idx].tobytes())

    def test_04_wire97_matrix_vectors_precedence_and_source_decl(self):
        from onnx import TensorProto as T, helper as h

        cfg = DeploymentConfig(profile="mini", ranks=2, stages=1)
        target = machine.load("mini")
        w = target.vlanes

        def _make_prog(in_n, attrs):
            tv = lambda name: h.make_tensor_value_info(name, T.FLOAT, [w])
            ins = [f"x{i}" for i in range(in_n)]
            outs = [f"y{i}" for i in range(in_n)]
            m = h.make_model(
                h.make_graph(
                    [h.make_node("AllToAll", ins, outs, domain="org.opentsp", **attrs)],
                    "a2a", [tv(n) for n in ins], [tv(n) for n in outs],
                ),
                opset_imports=[h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)],
                ir_version=10,
            )
            return pipeline._select_native_onnx_program(m, input_shapes=None, config=cfg, target=target, extents=[], state=[])

        # Matrix counts [0,1,1,0] accept positive vectors=None/1/2/99; reject 0/-2/True/"1"
        for vec in (None, 1, 2, 99):
            attrs = {"ranks": [0, 1], "counts": [0, 1, 1, 0]}
            if vec is not None:
                attrs["vectors"] = vec
            prog = _make_prog(2, attrs)
            plan = partition(prog, cfg)
            self.assertEqual(plan.operand_ranks[0], (0, 1))
            self.assertEqual(plan.result_ranks[0], (0, 1))
        for bad_vec in (0, -2, "1"):
            prog = _make_prog(2, {"ranks": [0, 1], "counts": [0, 1, 1, 0], "vectors": bad_vec})
            with self.assertRaises(CompilationError):
                partition(prog, cfg)
        # Note: ONNX protobuf encodes bool True as AttributeProto.INT(1), so verify Python bool rejection
        # directly on the Program node (mirrors test_alltoall_contracts.py).
        from dataclasses import replace as dc_replace
        prog_base = _make_prog(2, {"ranks": [0, 1], "counts": [0, 1, 1, 0], "vectors": 1})
        node0 = prog_base.nodes[0]
        bad_attrs = dict(node0.attrs, vectors=True)
        prog_bool = dc_replace(prog_base, nodes=(dc_replace(node0, attrs=bad_attrs),) + prog_base.nodes[1:])
        with self.assertRaises(CompilationError):
            partition(prog_bool, cfg)
        # Uniform AllToAll with conflicting positive vectors must reject
        unif_prog = _make_prog(4, {"ranks": [0, 1], "vectors": 2})
        with self.assertRaises(CompilationError):
            partition(unif_prog, cfg)

        # Static source declaration check (NOT native compile credit)
        cc_header = (native_source_root(HERE) / "compiler" / "lib" / "Source" / "Collective.cpp").read_text(encoding="utf-8").split("namespace {")[0]
        self.assertIn('types.push_back("i8");', cc_header)
        self.assertIn('types.push_back("ui8");', cc_header)
        self.assertIn('partition || name == "all_to_all"', cc_header)


if __name__ == "__main__":
    unittest.main()
