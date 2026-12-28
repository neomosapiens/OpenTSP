"""Regression tests for semantic domain invariants."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

import ml_dtypes
_ = ml_dtypes
import numpy as np
import onnx
import onnx.numpy_helper
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parents[1]
for path_entry in (HERE, BASE):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from compiler_export_check import Stateful, archive, repack_nondet, replace_json, replace_member
from compiler_external_source_check import external
from compiler_memory_gate import build_ld_preload
from compiler_ir_evaluation import tensor as pack
from compiler_onnx_import_check import model, tensor
from compiler_shape_check import get_shapes

torch.set_num_threads(1)


def _tool(env_name, name):
    if env_name in os.environ:
        return Path(os.environ[env_name])
    for root in (REPO / "build" / "bin", BASE / "build" / "bin"):
        cand = root / name
        if cand.exists():
            return cand
    return REPO / "build" / "bin" / name


def _parse_args():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--driver", type=Path, default=_tool("TSPC_IMPORT", "tspc-import"))
    p.add_argument("--opt", type=Path, default=_tool("TSPC_OPT", "tspc-opt"))
    p.add_argument("--evaluator", type=Path, default=_tool("TSPC_IR_CHECK", "tspc-ir-check"))
    p.add_argument("--binder", type=Path, default=_tool("TSPC_BINDINGS_CHECK", "tspc-bindings-check"))
    p.add_argument("--storage", type=Path, default=_tool("TSPC_STORAGE_CHECK", "tspc-storage-check"))
    p.add_argument("--domain-check", type=Path, default=_tool("TSPC_DOMAIN_CHECK", "tspc-domain-check"))
    known, rest = p.parse_known_args()
    return known, [sys.argv[0], *rest]


ARGS, UNITTEST_ARGV = _parse_args()


def _precision_map(ir_text):
    return {
        int(i): (mode, sens == "true")
        for mode, sens, i in re.findall(
            r'\{mode = "(strict|exact)", sensitive = (true|false), value = (\d+) : i64\}',
            ir_text,
        )
    }


def _import_eval(onnx_model, feeds, tmp_dir, *, bind=None, also_ir1=True):
    blob = onnx_model.SerializeToString(deterministic=True)
    ir0 = subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=blob)
    opt_cmd = [str(ARGS.opt), "--tsp-semantics" + (f"=bind={bind}" if bind else ""), "--emit-bytecode"]
    bc0 = subprocess.check_output(opt_cmd, input=ir0)
    ir0_txt = subprocess.check_output([str(ARGS.opt)], input=bc0).decode()
    fpath = Path(tmp_dir) / "feeds.json"
    fpath.write_text(json.dumps([pack(v) for v in feeds]))
    out0 = json.loads(subprocess.check_output([str(ARGS.evaluator), str(fpath), "."], input=bc0))
    if also_ir1:
        bc1 = subprocess.check_output([str(ARGS.opt), "--tsp-structure", "--emit-bytecode"], input=bc0)
        out1 = json.loads(subprocess.check_output([str(ARGS.evaluator), str(fpath), "."], input=bc1))
        if out0["outputs"] != out1["outputs"]:
            raise AssertionError(f"IR-0 vs IR-1 outputs diverged: {out0['outputs']} != {out1['outputs']}")
    return ir0_txt, out0


class SemanticDomainRegressionTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="tspc-sem-dom-")
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)

    def test_01_source_inventory_independent_generator(self):
        src_text = (HERE / "compiler_source_inventory.py").read_text(encoding="utf-8")
        self.assertNotIn("generated = deepcopy(actual)", src_text)
        report = self.tmp / "source-inv.json"
        res = subprocess.run(
            [sys.executable, str(HERE / "compiler_source_inventory.py"),
             "--driver", str(ARGS.driver), "--report", str(report)],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr[-1000:])
        data = json.loads(report.read_text())
        self.assertEqual(data["discrepancies"], [])
        import compiler_source_inventory as si
        auth = si.external()
        actual = json.loads(subprocess.check_output([str(ARGS.driver), "--source-inventory"]))
        altered_gen = si.deepcopy(actual)
        del altered_gen["collectives"]["all_reduce"]
        self.assertEqual(si.compare(auth, altered_gen, actual), ["collectives"])

    def test_02_formal_check_cross_types_and_pow_double_uint16(self):
        report = self.tmp / "formal.json"
        res = subprocess.run(
            [sys.executable, str(HERE / "compiler_formal_check.py"),
             "--binder", str(ARGS.binder), "--report", str(report)],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr[-1000:])
        data = json.loads(report.read_text())
        self.assertEqual(data["errors"], [])
        self.assertGreaterEqual(data["by_kind"].get("pair", 0), 72 + 32 + 196)

        # Concrete opset-18 Pow(DOUBLE [2.0], UINT16 [3]) -> DOUBLE [1] == [8.0].
        x = np.array([2.0], dtype=np.float64)
        e = np.array([3], dtype=np.uint16)
        g = model(
            [h.make_node("Pow", ["x", "e"], ["z"])],
            [tensor("x", [1], T.DOUBLE), tensor("e", [1], T.UINT16)],
            [tensor("z", [1], T.DOUBLE)],
            version=18,
        )
        onnx.checker.check_model(g, full_check=True)
        ref = ReferenceEvaluator(g).run(None, {"x": x, "e": e})
        self.assertEqual(pack(ref[0]), pack(np.array([8.0], dtype=np.float64)))
        _, obs = _import_eval(g, [x, e], self.tmp, also_ir1=True)
        self.assertEqual(obs["outputs"], [pack(ref[0])])

    def test_03_lowering_inventory_complete_accounting(self):
        routes = json.loads(subprocess.check_output([str(ARGS.driver), "--structured-inventory"]))
        self.assertIn("accounting", routes, "tspc-import --structured-inventory missing 100% accounting classification")
        report = self.tmp / "lower-inv.json"
        res = subprocess.run(
            [sys.executable, str(HERE / "compiler_lowering_inventory.py"),
             "--driver", str(ARGS.driver), "--opt", str(ARGS.opt), "--report", str(report)],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr[-1000:])
        data = json.loads(report.read_text())
        self.assertEqual(data["unaccounted"], [])
        self.assertEqual(data["accounting_failures"], [])
        hlo_acc = routes["accounting"]["stablehlo"]
        self.assertEqual(len(hlo_acc), 121)
        self.assertEqual(hlo_acc["stablehlo.custom_call"]["status"], "excluded")

    def test_04_pt2_canonical_determinism_and_nondet_ordering_reject(self):
        ep = torch.export.export(
            Stateful(), (torch.ones(3, 3),),
            dynamic_shapes=({0: torch.export.Dim("batch", min=2, max=17)},), strict=False,
        )
        raw = archive(ep)
        pt2_a = self.tmp / "a.pt2"
        pt2_b = self.tmp / "b.pt2"
        pt2_a.write_bytes(raw)
        pt2_b.write_bytes(repack_nondet(raw))
        out_a = subprocess.check_output([str(ARGS.driver), "--format=export", str(pt2_a)])
        out_b = subprocess.check_output([str(ARGS.driver), "--format=export", str(pt2_b)])
        self.assertEqual(out_a, out_b, "PT2 archive ZIP container/sample_inputs variance changed IR-0!")
        m_a = re.search(rb'source = "([0-9a-f]{64})"', out_a)
        self.assertIsNotNone(m_a)

        # Mutating 1 byte of weight data must change canonical source identity.
        pt2_mut = self.tmp / "mut.pt2"
        pt2_mut.write_bytes(replace_member(raw, "/weights/weight_0", lambda b: bytes([b[0] ^ 0xFF]) + b[1:]))
        out_mut = subprocess.check_output([str(ARGS.driver), "--format=export", str(pt2_mut)])
        m_mut = re.search(rb'source = "([0-9a-f]{64})"', out_mut)
        self.assertIsNotNone(m_mut)
        self.assertNotEqual(m_a.group(1), m_mut.group(1))

        # Non-deterministic import ordering injection control on IR-0 must be rejected cleanly.
        g = model(
            [h.make_node("Add", ["x", "y"], ["s"]), h.make_node("Mul", ["s", "x"], ["z"])],
            [tensor("x", [2]), tensor("y", [2])],
            [tensor("z", [2])],
            version=18,
        )
        ir0_txt = subprocess.check_output(
            [str(ARGS.driver), "--format=onnx"], input=g.SerializeToString(deterministic=True)
        ).decode()
        perm = ir0_txt.replace("array<i64: 0, 1>", "array<i64: 1, 0>", 1)
        self.assertNotEqual(perm, ir0_txt)
        bad = subprocess.run([str(ARGS.opt), "--tsp-semantics"], input=perm, text=True, capture_output=True)
        self.assertNotEqual(bad.returncode, 0, "permuted IR-0 graph ordering was silently accepted")

    def test_05_export_shapes_general_sympy_and_invocation_eval(self):
        # Part A: genuinely exported dynamic CatFloorDiv archive must resolve FloorDiv result shape cleanly.
        s0 = torch.export.Dim("s0", min=4, max=10)
        s1 = torch.export.Dim("s1", min=4, max=10)

        class CatFloorDiv(torch.nn.Module):
            def forward(self, x, y):
                c = torch.cat([x, y], dim=0)
                h_t = torch.zeros(x.shape[0] // 2, 4)
                return c, h_t

        ep = torch.export.export(
            CatFloorDiv(), (torch.ones(6, 4), torch.ones(5, 4)),
            dynamic_shapes=({0: s0}, {0: s1}), strict=False,
        )
        base_raw = archive(ep)
        pt2 = self.tmp / "cat_floordiv.pt2"
        pt2.write_bytes(base_raw)
        ir0 = subprocess.check_output([str(ARGS.driver), "--format=export", str(pt2)])
        sem = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics=bind=0:6x4;1:5x4"], input=ir0
        ).decode()
        self.assertNotIn("export-extent", sem, f"residual export-extent guard remained for FloorDiv:\n{sem}")
        shapes = get_shapes(sem)
        self.assertIn([11, 4], shapes.values())
        self.assertIn([3, 4], shapes.values())

        # Part B: general SymPy axis expressions in ExportShapes.cpp & result expressions in Invocation.cpp.
        single_ep = torch.export.export(
            torch.nn.ReLU(), (torch.ones(6, 5),),
            dynamic_shapes=({0: torch.export.Dim("n", min=2, max=12)},), strict=False,
        )
        single_raw = archive(single_ep)
        variants = [
            ("Add(Integer(4), Symbol('s0'))", "s0 + 4", 6, 16, 7, 3),
            ("Mul(Symbol('s0'), Integer(2))", "2*s0", 4, 24, 8, 4),
            ("Add(Integer(10), Mul(Integer(-1), Symbol('s0')))", "10 - s0", -2, 8, 7, 3),
        ]
        for expr_str, range_key, rlo, rhi, bind_d0, _expected_s0 in variants:
            def _mut_single(m, e=expr_str, rk=range_key, lo=rlo, hi=rhi):
                m["range_constraints"] = {
                    "s0": {"min_val": 2, "max_val": 12},
                    rk: {"min_val": lo, "max_val": hi},
                }
                in_name = m["graph_module"]["graph"]["inputs"][0]["as_tensor"]["name"]
                tv = m["graph_module"]["graph"]["tensor_values"][in_name]
                tv["sizes"][0] = {"as_expr": {"expr_str": e, "hint": {"as_int": bind_d0}}}
            mut_pt2 = self.tmp / f"single_{abs(hash(expr_str))}.pt2"
            mut_pt2.write_bytes(replace_json(single_raw, _mut_single))
            p_imp = subprocess.run([str(ARGS.driver), "--format=export", str(mut_pt2)], capture_output=True, text=True)
            self.assertEqual(p_imp.returncode, 0, f"failed to import {expr_str}: {p_imp.stderr}")
            p_sem = subprocess.run(
                [str(ARGS.opt), f"--tsp-semantics=bind=0:{bind_d0}x5"],
                input=p_imp.stdout, capture_output=True, text=True,
            )
            self.assertEqual(p_sem.returncode, 0, f"semantic solve failed for {expr_str}: {p_sem.stderr}")
            self.assertEqual(get_shapes(p_sem.stdout)[0], [bind_d0, 5])

        # Two-symbol input sum (s0 + s1), negative scale / Mod / Max / Min on result exprs.
        class TwoOut(torch.nn.Module):
            def forward(self, x, y):
                return torch.cat([x, y], dim=0), torch.sin(x), torch.cos(y)

        d0 = torch.export.Dim("d0", min=2, max=10)
        d1 = torch.export.Dim("d1", min=2, max=10)
        ep2 = torch.export.export(
            TwoOut(), (torch.ones(7, 4), torch.ones(3, 4)),
            dynamic_shapes=({0: d0}, {0: d1}), strict=False,
        )
        raw2 = archive(ep2)

        # x dim0 = s0 + s1 and y dim0 = s0, so binding 7 and 3 gives s0 = 3 and s1 = 4.
        def state(cat, sin, cos):
            def mutate(m):
                gm = m["graph_module"]["graph"]
                tv = gm["tensor_values"]
                m["range_constraints"] = {
                    "s0": {"min_val": 2, "max_val": 10},
                    "s1": {"min_val": 2, "max_val": 10},
                    "s0 + s1": {"min_val": 4, "max_val": 20},
                }
                names = [n["outputs"][0]["as_tensor"]["name"] for n in gm["nodes"]]
                for name, expr, hint in zip(
                        ["x", "y", *names], ["Add(Symbol('s0'), Symbol('s1'))", "Symbol('s0')", cat, sin, cos],
                        [7, 3, 10, 7, 3], strict=True):
                    tv[name]["sizes"][0] = {"as_expr": {"expr_str": expr, "hint": {"as_int": hint}}}
            path = self.tmp / "multi_expr.pt2"
            path.write_bytes(replace_json(raw2, mutate))
            done = subprocess.run([str(ARGS.driver), "--format=export", str(path)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            return done.stdout

        def solve(source, binding="0:7x4;1:3x4"):
            return subprocess.run([str(ARGS.opt), f"--tsp-semantics=bind={binding}"], input=source, capture_output=True,
                                  text=True)

        # Statements that agree with the operators, although they need Mod, Max and Min.
        true = ("Add(Mul(Integer(2), Symbol('s0')), Symbol('s1'))", "Max(Symbol('s0'), Add(Symbol('s0'), Symbol('s1')))",
                "Min(Mod(Symbol('s0'), Integer(11)), Add(Symbol('s0'), Symbol('s1')))")
        source = state(*true)
        solved = solve(source)
        self.assertEqual(solved.returncode, 0, solved.stderr)
        self.assertNotIn("export-extent", solved.stdout)
        shapes = get_shapes(solved.stdout).values()
        for expected in ([10, 4], [7, 4], [3, 4]):
            self.assertIn(expected, shapes)
        self.assertNotEqual(solve(source, "0:4x4;1:6x4").returncode, 0, "out-of-range s1 = 4 - 6 = -2 must fail")

        # A statement that contradicts its operator is refused, for each result alone.
        for slot, forged in ((0, "Mod(Symbol('s1'), Integer(3))"), (1, "Max(Symbol('s0'), Symbol('s1'))"),
                             (2, "Min(Symbol('s1'), Integer(2))"), (0, "Add(Symbol('s0'), Symbol('s1'))")):
            with self.subTest(slot=slot, forged=forged):
                stated = list(true)
                stated[slot] = forged
                refused = solve(state(*stated))
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn("contradicts semantic transfer", refused.stderr)

    def test_06_onnx_toctou_free_pt2_weight_verify_and_subbyte_uint64_literals(self):
        # Part A: ONNX external-data single-read check via POSIX FIFO (blocks/times out if double-read TOCTOU exists).
        ext_bin = self.tmp / "table.bin"
        ext_bin.write_bytes(struct.pack("<ff", 3.0, 7.0))
        g_ext = model(
            [h.make_node("Identity", ["w"], ["y"])],
            [], [tensor("y", [2])], [external("w", "table.bin", 0, 2)], version=18,
        )
        fifo = self.tmp / "stream.onnx"
        os.mkfifo(fifo)
        payload = g_ext.SerializeToString()

        def _feed_once():
            try:
                with open(fifo, "wb") as f:
                    f.write(payload)
            except OSError:
                pass

        t = threading.Thread(target=_feed_once, daemon=True)
        t.start()
        try:
            res = subprocess.run(
                [str(ARGS.driver), "--format=onnx", str(fifo)],
                capture_output=True, timeout=4,
            )
        except subprocess.TimeoutExpired:
            # Drain FIFO cleanly before failing so child does not linger.
            self.fail("TOCTOU double-read: tspc-import hung trying to re-open external-data ONNX FIFO")
        t.join(timeout=2)
        self.assertEqual(res.returncode, 0, res.stderr.decode(errors="replace")[:400])

        # Sub-byte external INT4 tensor [3] (0x21, 0x03 => [1, 2, 3]).
        int4_bin = self.tmp / "weights_int4.bin"
        int4_bin.write_bytes(b"\x21\x03")
        ext_i4 = external("w4", "weights_int4.bin", 0, 3, length=2)
        ext_i4.data_type = T.INT4
        g_i4 = model([h.make_node("Identity", ["w4"], ["y"])], [], [tensor("y", [3], T.INT4)], [ext_i4], version=21)
        i4_onnx = self.tmp / "ext_int4.onnx"
        i4_onnx.write_bytes(g_i4.SerializeToString())
        ir0_i4 = subprocess.check_output([str(ARGS.driver), "--format=onnx", str(i4_onnx)])
        bc0_i4 = subprocess.check_output([str(ARGS.opt), "--tsp-semantics", "--emit-bytecode"], input=ir0_i4)
        feeds_empty = self.tmp / "empty.json"
        feeds_empty.write_text("[]")
        ev_i4 = subprocess.run(
            [str(ARGS.evaluator), str(feeds_empty), str(self.tmp)],
            input=bc0_i4, capture_output=True,
        )
        self.assertEqual(ev_i4.returncode, 0, f"external INT4 observer failed: {ev_i4.stderr.decode(errors='replace')}")
        obs_i4 = json.loads(ev_i4.stdout)
        self.assertEqual(obs_i4["outputs"], [{"dtype": "int4", "shape": [3], "bytes": "010203"}])

        # Mutate external INT4 bytes and verify hash check failure.
        int4_bin.write_bytes(b"\x21\x04")
        ev_bad = subprocess.run(
            [str(ARGS.evaluator), str(feeds_empty), str(self.tmp)],
            input=bc0_i4, capture_output=True,
        )
        self.assertNotEqual(ev_bad.returncode, 0)
        self.assertIn(b"external content changed", ev_bad.stderr)

        # Inline non-raw uint64_data (UINT64 & UINT32) and inline packed INT4 raw_data.
        c_u64 = T(name="c64", data_type=T.UINT64, dims=[2], uint64_data=[2**63 + 7, 42])
        c_u32 = T(name="c32", data_type=T.UINT32, dims=[1], uint64_data=[3000000000])
        c_i4_raw = T(name="ci4", data_type=T.INT4, dims=[3], raw_data=b"\x21\x03")
        g_lit = model(
            [h.make_node("Identity", ["c64"], ["y64"]),
             h.make_node("Identity", ["c32"], ["y32"]),
             h.make_node("Identity", ["ci4"], ["yi4"])],
            [],
            [tensor("y64", [2], T.UINT64), tensor("y32", [1], T.UINT32), tensor("yi4", [3], T.INT4)],
            [c_u64, c_u32, c_i4_raw],
            version=21,
        )
        onnx.checker.check_model(g_lit, full_check=True)
        _, obs_lit = _import_eval(g_lit, [], self.tmp, also_ir1=True)
        self.assertEqual(
            obs_lit["outputs"],
            [
                pack(np.array([2**63 + 7, 42], dtype=np.uint64)),
                pack(np.array([3000000000], dtype=np.uint32)),
                {"dtype": "int4", "shape": [3], "bytes": "010203"},
            ],
        )

        # Part C1: Post-import PT2 weight verification via tspc-storage-check --pt2.
        mod = Stateful()
        ep_s = torch.export.export(mod, (torch.ones(3, 3),), strict=False)
        raw_s = archive(ep_s)
        pt2_s = self.tmp / "stateful.pt2"
        pt2_s.write_bytes(raw_s)
        ir0_s = subprocess.check_output([str(ARGS.driver), "--format=export", str(pt2_s)])
        st_ok = subprocess.run(
            [str(ARGS.storage), "--pt2", str(pt2_s), "weights", "w"],
            input=ir0_s, capture_output=True,
        )
        self.assertEqual(st_ok.returncode, 0, f"PT2 post-import weight verification failed: {st_ok.stderr.decode(errors='replace')}")
        self.assertEqual(st_ok.stdout, mod.w.detach().contiguous().numpy().tobytes())
        pt2_s_bad = self.tmp / "stateful_bad.pt2"
        pt2_s_bad.write_bytes(replace_member(raw_s, "/weights/weight_0", lambda b: bytes([b[0] ^ 1]) + b[1:]))
        st_bad = subprocess.run(
            [str(ARGS.storage), "--pt2", str(pt2_s_bad), "weights", "w"],
            input=ir0_s, capture_output=True,
        )
        self.assertNotEqual(st_bad.returncode, 0, "mutated PT2 weight file escaped post-import verification")

        # Part C2: External storage verification must hold on IR-1 too (not only IR-0).
        ext_dir = self.tmp / "ext_ir1"
        ext_dir.mkdir()
        (ext_dir / "table.bin").write_bytes(struct.pack("<ff", 3.0, 7.0))
        onnx_path = ext_dir / "m.onnx"
        onnx_path.write_bytes(g_ext.SerializeToString())
        ir0_e = subprocess.check_output([str(ARGS.driver), "--format=onnx", str(onnx_path)])
        ir1_e = subprocess.check_output([str(ARGS.opt), "--tsp-semantics", "--tsp-structure"], input=ir0_e).decode()
        self.assertIn("tsp_source.storage", ir1_e)
        m_sha = re.search(r'(sha256 = ")([0-9a-f]{64})(")', ir1_e)
        self.assertIsNotNone(m_sha)
        flipped = ("0" if m_sha.group(2)[0] != "0" else "1") + m_sha.group(2)[1:]
        tampered_ir1 = ir1_e[:m_sha.start(2)] + flipped + ir1_e[m_sha.end(2):]
        bad_ir1 = subprocess.run([str(ARGS.opt), "--verify-roundtrip"], input=tampered_ir1, text=True, capture_output=True)
        self.assertNotEqual(bad_ir1.returncode, 0, "tampered tsp_source.storage escaped IR-1 verification")

    def test_06b_external_bytes_match_the_identity_at_every_read(self):
        # The import hashes the weights, then reads them again to embed them. The shim changes what the second
        # read of an offset returns, as a concurrent writer would.
        shim = self.tmp / "shim.c"
        shim.write_text("""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
static int reads;
ssize_t pread64(int fd, void *data, size_t size, off_t at) {
  static ssize_t (*real)(int, void *, size_t, off_t);
  if (!real) real = dlsym(RTLD_NEXT, "pread64");
  ssize_t count = real(fd, data, size, at);
  if (at == 0 && count > 0 && ++reads == 2) ((unsigned char *)data)[FLIP] ^= 1;
  return count;
}
ssize_t pread(int fd, void *data, size_t size, off_t at) { return pread64(fd, data, size, at); }
""")
        weights = np.arange(12, dtype=np.float32).reshape(4, 3)
        (self.tmp / "table.bin").write_bytes(weights.tobytes())
        table = T(name="w", data_type=T.FLOAT, dims=[4, 3], data_location=T.EXTERNAL)
        for key, value in dict(location="table.bin", offset=0, length=48).items():
            table.external_data.add(key=key, value=str(value))
        whole = model([h.make_node("Add", ["x", "w"], ["y"])], [tensor("x", [4, 3])], [tensor("y", [4, 3])], [table],
                      version=18)
        rows = onnx.numpy_helper.from_array(np.array([2, 0]), "rows")
        picked = model([h.make_node("Gather", ["w", "rows"], ["r"]), h.make_node("Add", ["x", "r"], ["y"])],
                       [tensor("x", [2, 3])], [tensor("y", [2, 3])], [table, rows], version=18)
        for name, graph in (("whole", whole), ("picked", picked)):
            path = self.tmp / f"{name}.onnx"
            path.write_bytes(graph.SerializeToString())
            command = [str(ARGS.driver), "--format=onnx", "--materialize-external", str(path)]
            self.assertIn(b"tsp_source.model", subprocess.check_output(command))
            # Byte 3 is in a row that Gather selects, byte 13 is in one that it does not.
            for flip in (3, 13):
                with self.subTest(name, flip=flip):
                    library = self.tmp / f"shim{flip}.so"
                    subprocess.run(["cc", "-shared", "-fPIC", f"-DFLIP={flip}", "-o", library, shim, "-ldl"], check=True)
                    preload_env = build_ld_preload(command[0], library, os.environ)
                    done = subprocess.run(command, capture_output=True, text=True, env=preload_env)
                    self.assertNotEqual(done.returncode, 0)
                    self.assertIn("changed during the import", done.stderr)

    def test_07_maxpool_indices_and_decision_sensitivity_roots(self):
        # Part A: Opset-18 MaxPool(kernel=2, f32[1,1,2]) with optional Indices output.
        g_mp2 = model(
            [h.make_node("MaxPool", ["x"], ["y", "idx"], kernel_shape=[2])],
            [tensor("x", [1, 1, 2])],
            [tensor("y", [1, 1, 1]), tensor("idx", [1, 1, 1], T.INT64)],
            version=18,
        )
        onnx.checker.check_model(g_mp2, full_check=True)
        x_eq = np.array([[[1.0, 1.0]]], dtype=np.float32)
        x_hi = np.array([[[1.0, np.nextafter(np.float32(1.0), np.float32(2.0))]]], dtype=np.float32)
        for feed in (x_eq, x_hi):
            ref = ReferenceEvaluator(g_mp2).run(None, {"x": feed})
            ir0_mp, obs_mp = _import_eval(g_mp2, [feed], self.tmp, also_ir1=True)
            self.assertEqual(obs_mp["outputs"], [pack(v) for v in ref])
        pm = _precision_map(ir0_mp)
        self.assertEqual(pm[0], ("strict", True), f"MaxPool(Indices) input x must be sensitive: {pm}")
        self.assertEqual(pm[2], ("exact", True), f"MaxPool(Indices) index output must be sensitive: {pm}")

        # Negative control: single-output MaxPool (no Indices) leaves float input non-sensitive.
        g_mp1 = model(
            [h.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2])],
            [tensor("x", [1, 1, 2])], [tensor("y", [1, 1, 1])], version=18,
        )
        ir0_mp1 = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics"],
            input=subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=g_mp1.SerializeToString()),
        ).decode()
        self.assertEqual(_precision_map(ir0_mp1)[0], ("strict", False))

        # Optimizer preservation of sensitive producer chain feeding MaxPool(Y, Indices).
        g_chain = model(
            [h.make_node("Add", ["x", "b"], ["t1"]),
             h.make_node("Mul", ["t1", "c"], ["t2"]),
             h.make_node("MaxPool", ["t2"], ["y", "idx"], kernel_shape=[2])],
            [tensor("x", [1, 1, 2]), tensor("b", [1, 1, 2]), tensor("c", [1, 1, 2])],
            [tensor("y", [1, 1, 1]), tensor("idx", [1, 1, 1], T.INT64)],
            version=18,
        )
        ir_chain_in = subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=g_chain.SerializeToString())
        ir_opt = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=fuse"],
            input=ir_chain_in,
        ).decode()
        self.assertEqual(_precision_map(ir_opt)[0], ("strict", True))
        self.assertEqual(_precision_map(ir_opt)[1], ("strict", True))

        # Missing ONNX sensitivity roots.
        onnx_cases = [
            ("Hardmax", [h.make_node("Hardmax", ["x"], ["y"], axis=1)],
             [tensor("x", [1, 3])], [tensor("y", [1, 3])], [0, 1]),
            ("Round", [h.make_node("Round", ["x"], ["y"])],
             [tensor("x", [3])], [tensor("y", [3])], [0, 1]),
            ("Floor", [h.make_node("Floor", ["x"], ["y"])],
             [tensor("x", [3])], [tensor("y", [3])], [0, 1]),
            ("Ceil", [h.make_node("Ceil", ["x"], ["y"])],
             [tensor("x", [3])], [tensor("y", [3])], [0, 1]),
            ("Sign", [h.make_node("Sign", ["x"], ["y"])],
             [tensor("x", [3])], [tensor("y", [3])], [0, 1]),
            ("IsNaN", [h.make_node("IsNaN", ["x"], ["y"])],
             [tensor("x", [3])], [tensor("y", [3], T.BOOL)], [0, 1]),
            ("IsInf", [h.make_node("IsInf", ["x"], ["y"])],
             [tensor("x", [3])], [tensor("y", [3], T.BOOL)], [0, 1]),
            ("Compress", [h.make_node("Compress", ["x", "cond"], ["y"], axis=0)],
             [tensor("x", [3]), tensor("cond", [3], T.BOOL)], [tensor("y", [None])], [1]),
            ("OneHot", [h.make_node("OneHot", ["idx", "depth", "vals"], ["y"])],
             [tensor("idx", [2]), tensor("depth", [], T.INT64), tensor("vals", [2])],
             [tensor("y", [2, None])], [0, 1]),
            ("Unique", [h.make_node("Unique", ["x"], ["y"])],
             [tensor("x", [3])], [tensor("y", [None])], [0, 1]),
            ("Slice", [h.make_node("Slice", ["x", "s", "e"], ["y"])],
             [tensor("x", [4]), tensor("s", [1], T.INT64), tensor("e", [1], T.INT64)],
             [tensor("y", [None])], [1, 2]),
            ("Reshape", [h.make_node("Reshape", ["x", "sh"], ["y"])],
             [tensor("x", [2, 2]), tensor("sh", [1], T.INT64)],
             [tensor("y", [None])], [1]),
            ("Expand", [h.make_node("Expand", ["x", "sh"], ["y"])],
             [tensor("x", [1, 2]), tensor("sh", [2], T.INT64)],
             [tensor("y", [None, None])], [1]),
            ("Range", [h.make_node("Range", ["s", "l", "d"], ["y"])],
             [tensor("s", []), tensor("l", []), tensor("d", [])],
             [tensor("y", [None])], [0, 1, 2]),
        ]
        for label, nodes, ins, outs, want_ids in onnx_cases:
            with self.subTest(onnx_root=label):
                gm = model(nodes, ins, outs, version=18)
                txt = subprocess.check_output(
                    [str(ARGS.opt), "--tsp-semantics"],
                    input=subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=gm.SerializeToString()),
                ).decode()
                pm_c = _precision_map(txt)
                for vid in want_ids:
                    self.assertTrue(pm_c[vid][1], f"{label} expected value {vid} sensitive=true, got {pm_c}")

        # Torch decision roots (argmax, topk, nonzero, gather, round).
        class TorchDecisions(torch.nn.Module):
            def forward(self, x, idx):
                a = torch.argmax(x, dim=-1)
                tv, ti = torch.topk(x, 2, dim=-1)
                nz = torch.nonzero(x > 0)
                gt = torch.gather(x, 1, idx)
                rd = torch.round(x)
                return a, tv, ti, nz, gt, rd

        ep_td = torch.export.export(
            TorchDecisions(),
            (torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([[0, 2]], dtype=torch.int64)),
            strict=False,
        )
        td_pt2 = self.tmp / "torch_decisions.pt2"
        td_pt2.write_bytes(archive(ep_td))
        td_sem = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics"],
            input=subprocess.check_output([str(ARGS.driver), "--format=export", str(td_pt2)]),
        ).decode()
        td_pm = _precision_map(td_sem)
        self.assertTrue(td_pm[0][1], f"Torch argmax/topk/round float input x must be sensitive: {td_pm}")
        self.assertTrue(td_pm[1][1], f"Torch gather idx input must be sensitive: {td_pm}")

        # Part B3: StableHLO decision roots (floor, round_nearest_even, select, dynamic_slice, gather, sort).
        hlo_roots = """module {
  func.func @main(%x: tensor<4xf32>, %p: tensor<4xi1>, %start: tensor<i32>, %idx: tensor<2x1xi32>)
      -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<4xf32>) {
    %f = stablehlo.floor %x : tensor<4xf32>
    %r = stablehlo.round_nearest_even %x : tensor<4xf32>
    %s = stablehlo.select %p, %x, %x : tensor<4xi1>, tensor<4xf32>
    %ds = stablehlo.dynamic_slice %x, %start, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
    %g = "stablehlo.gather"(%x, %idx) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
      slice_sizes = array<i64: 1>
    }> : (tensor<4xf32>, tensor<2x1xi32>) -> tensor<2xf32>
    %so = "stablehlo.sort"(%x) <{dimension = 0 : i64, is_stable = true}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %cmp = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %cmp : tensor<i1>
    }) : (tensor<4xf32>) -> tensor<4xf32>
    return %f, %r, %s, %ds, %g, %so : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<4xf32>
  }
}"""
        hlo_sem = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics"],
            input=subprocess.check_output([str(ARGS.driver), "--format=stablehlo"], input=hlo_roots.encode()),
        ).decode()
        hlo_pm = _precision_map(hlo_sem)
        for vid in (0, 1, 2, 3):
            self.assertTrue(hlo_pm[vid][1], f"StableHLO decision operand {vid} must be sensitive: {hlo_pm}")

    def test_08_transfer_domain_isolation(self):
        res = subprocess.run([str(ARGS.domain_check)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"domain isolation failed: {res.stderr}\n{res.stdout}")
        data = json.loads(res.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["decisions"], 0)
        self.assertEqual(data["sensitive"], 0)

    def test_09_effects_aliases_across_calls_regions_and_multi_alias(self):
        # Part A1: PyTorch buffer views passed into torch.cond after buffer mutation.
        class CondStateRead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf_a", torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
                self.register_buffer("buf_b", torch.tensor([[5.0, 6.0], [7.0, 8.0]]))

            def forward(self, pred, x):
                va = self.buf_a.view(4)
                vb = self.buf_b.view(4)
                self.buf_a.add_(x)
                r = torch.cond(pred, lambda a, b: a + 1.0, lambda a, b: b + 2.0, (va, vb))
                return r, self.buf_a

        ep_c = torch.export.export(CondStateRead(), (torch.tensor(True), torch.ones(2, 2)), strict=False)
        pt2_c = self.tmp / "cond_state.pt2"
        pt2_c.write_bytes(archive(ep_c))
        ir_c = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics"],
            input=subprocess.check_output([str(ARGS.driver), "--format=export", str(pt2_c)]),
        ).decode()
        m_acc = re.search(r"state_accesses = \[(.*?)\]", ir_c)
        self.assertIsNotNone(m_acc)
        accesses = [list(map(int, row.split(", "))) for row in re.findall(r"array<i64: (.*?)>", m_acc.group(1))]
        ret_node = max(a[0] for a in accesses)
        self.assertTrue(
            any(3 < a[0] < ret_node and a[2] == 0 and a[3] == 1 for a in accesses) and
            any(3 < a[0] < ret_node and a[2] == 1 and a[3] == 0 for a in accesses),
            f"cond body read of buf_a/buf_b views lost alias tracking: {accesses}",
        )

        # Part A2: Multi-alias resources across stablehlo.if + func.call + state_write.
        hlo_multi = """module {
  func.func private @write_helper(%pool: tensor<2x2xf32>, %idx: tensor<1xi64>, %val: tensor<1x2xf32>) -> tensor<2x2xf32> {
    %w = "stablehlo.composite"(%pool, %idx, %val) {
      decomposition = @write_body,
      name = "opentsp.state_write",
      version = 1 : i32
    } : (tensor<2x2xf32>, tensor<1xi64>, tensor<1x2xf32>) -> tensor<2x2xf32>
    return %w : tensor<2x2xf32>
  }
  func.func private @write_body(%pool: tensor<2x2xf32>, %idx: tensor<1xi64>, %val: tensor<1x2xf32>) -> tensor<2x2xf32> {
    return %pool : tensor<2x2xf32>
  }
  func.func @main(%a: tensor<2x2xf32> {opentsp.name = "a", opentsp.role = "state"},
                  %b: tensor<2x2xf32> {opentsp.name = "b", opentsp.role = "state"},
                  %cond: tensor<i1>, %idx: tensor<1xi64>, %val: tensor<1x2xf32>) -> tensor<2x2xf32> {
    %picked = "stablehlo.if"(%cond) ({
      stablehlo.return %a : tensor<2x2xf32>
    }, {
      stablehlo.return %b : tensor<2x2xf32>
    }) : (tensor<i1>) -> tensor<2x2xf32>
    %updated = func.call @write_helper(%picked, %idx, %val)
      : (tensor<2x2xf32>, tensor<1xi64>, tensor<1x2xf32>) -> tensor<2x2xf32>
    return %updated : tensor<2x2xf32>
  }
}"""
        ir_multi = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics"],
            input=subprocess.check_output([str(ARGS.driver), "--format=stablehlo"], input=hlo_multi.encode()),
        ).decode()
        m_multi = re.search(r"state_accesses = \[(.*?)\]", ir_multi)
        self.assertIsNotNone(m_multi)
        multi_acc = [list(map(int, row.split(", "))) for row in re.findall(r"array<i64: (.*?)>", m_multi.group(1))]
        # A write via func.call to %picked = if(cond, %a, %b) MUST update BOTH resource 0 (%a) and resource 1 (%b)!
        updated_resources = {a[2] for a in multi_acc if a[3] != a[4]}
        self.assertEqual(updated_resources, {0, 1}, f"multi-alias / call / region dropped resource write: {multi_acc}")

        # Part B: Behavioral write-reordering negative control.
        rep_state = self.tmp / "state.json"
        res = subprocess.run(
            [sys.executable, str(HERE / "compiler_state_check.py"),
             "--driver", str(ARGS.driver), "--opt", str(ARGS.opt),
             "--evaluator", str(ARGS.evaluator), "--report", str(rep_state)],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr[-1000:])

    def test_10_semantic_propagation_topk_functions_regions(self):
        # Part A: Computed TopK k from Shape -> Slice -> Sub (6 - 2 = 4) resolves output [2, 4] with no topk-length guard.
        g_topk = model(
            [
                h.make_node("Shape", ["x"], ["sx"], start=1, end=2),
                h.make_node("Constant", [], ["two"], value_ints=[2]),
                h.make_node("Sub", ["sx", "two"], ["k"]),
                h.make_node("TopK", ["x", "k"], ["vals", "idx"], axis=1),
            ],
            [tensor("x", [2, 6])],
            [tensor("vals", [2, None]), tensor("idx", [2, None], T.INT64)],
            version=18,
        )
        sem_tk = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics"],
            input=subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=g_topk.SerializeToString()),
        ).decode()
        self.assertNotIn("topk-length", sem_tk, f"computed k failed to resolve TopK length:\n{sem_tk}")
        shapes_tk = get_shapes(sem_tk)
        self.assertEqual(list(shapes_tk.values())[-2:], [[2, 4], [2, 4]])

        # Part B: Dynamic ONNX Scan propagating bound input shapes into scan slice body arg & output.
        scan_body = h.make_graph(
            [h.make_node("Add", ["acc_in", "elem"], ["acc_out"]),
             h.make_node("Identity", ["acc_out"], ["y_elem"])],
            "scan_body",
            [tensor("acc_in", [None]), tensor("elem", [None])],
            [tensor("acc_out", [None]), tensor("y_elem", [None])],
        )
        g_scan = model(
            [h.make_node("Scan", ["init", "seq"], ["final_acc", "seq_out"], num_scan_inputs=1, body=scan_body)],
            [tensor("init", ["D"]), tensor("seq", ["T", "D"])],
            [tensor("final_acc", [None]), tensor("seq_out", [None, None])],
            version=18,
        )
        sem_scan = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics=bind=0:4;1:5x4"],
            input=subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=g_scan.SerializeToString()),
        ).decode()
        scan_shapes = get_shapes(sem_scan)
        # GraphIndex numbers: 0=init[4], 1=seq[5,4], 2=final_acc[4], 3=seq_out[5,4],
        #                     4=acc_in[4], 5=elem[4], 6=acc_out[4], 7=y_elem[4].
        self.assertEqual(scan_shapes[2], [4], f"Scan final_acc shape not resolved: {scan_shapes}")
        self.assertEqual(scan_shapes[3], [5, 4], f"Scan seq_out shape not propagated: {scan_shapes}")
        self.assertEqual(scan_shapes[4], [4], f"Scan carried block arg shape not propagated: {scan_shapes}")
        self.assertEqual(scan_shapes[5], [4], f"Scan slice block arg shape not propagated: {scan_shapes}")

        # Part C: Dynamic torch.cond + torch.while_loop invariant shape propagation.
        class DynCondWhile(torch.nn.Module):
            def forward(self, pred, x, scale):
                c = torch.cond(pred, lambda a, s: a * s, lambda a, s: a + s, (x, scale))

                def cond_fn(i, acc):
                    return i < 2

                def body_fn(i, acc):
                    return i + 1, acc + scale

                _i, w = torch.while_loop(cond_fn, body_fn, (torch.tensor(0), x))
                return c, w

        b_dim = torch.export.Dim("b", min=2, max=8)
        ep_dcw = torch.export.export(
            DynCondWhile(), (torch.tensor(True), torch.ones(4, 3), torch.full((4, 3), 2.0)),
            dynamic_shapes=(None, {0: b_dim}, {0: b_dim}), strict=False,
        )
        pt2_dcw = self.tmp / "dyn_cond_while.pt2"
        pt2_dcw.write_bytes(archive(ep_dcw))
        sem_dcw = subprocess.check_output(
            [str(ARGS.opt), "--tsp-semantics=bind=2:4x3;3:4x3"],
            input=subprocess.check_output([str(ARGS.driver), "--format=export", str(pt2_dcw)]),
        ).decode()
        dcw_shapes = get_shapes(sem_dcw)
        # No value of shape rank-2 should keep -1 once inputs x and scale are bound to 4x3!
        rank2_with_unknown = {vid: sh for vid, sh in dcw_shapes.items() if len(sh) == 2 and -1 in sh}
        self.assertEqual(rank2_with_unknown, {}, f"region block arguments/results still had unknown dims: {dcw_shapes}")

        # Part D: Two calls to a shared local helper function containing FlexAttention with distinct shapes.
        score_body = h.make_graph(
            [h.make_node("Add", ["s", "s"], ["s_out"])],
            "score_mod",
            [tensor("s", [1, 2, None, None])],
            [tensor("s_out", [1, 2, None, None])],
        )
        fn_proto = h.make_function(
            "test.local", "flex_helper", ["q", "k", "v"], ["y"],
            [h.make_node("FlexAttention", ["q", "k", "v"], ["y"],
                         domain="ai.onnx.preview", score_mod=score_body)],
            [h.make_opsetid("", 18), h.make_opsetid("ai.onnx.preview", 1)],
        )
        g_fn = model(
            [h.make_node("flex_helper", ["q1", "k1", "v1"], ["y1"], domain="test.local"),
             h.make_node("flex_helper", ["q2", "k2", "v2"], ["y2"], domain="test.local")],
            [tensor("q1", [1, 2, None, 8]), tensor("k1", [1, 2, None, 8]), tensor("v1", [1, 2, None, 8]),
             tensor("q2", [1, 2, None, 8]), tensor("k2", [1, 2, None, 8]), tensor("v2", [1, 2, None, 8])],
            [tensor("y1", [1, 2, "dyn_t", 8]), tensor("y2", [1, 2, "dyn_t", 8])],
            version=18,
        )
        g_fn.functions.extend([fn_proto])
        g_fn.opset_import.extend([h.make_opsetid("ai.onnx.preview", 1), h.make_opsetid("test.local", 1)])
        ir0_fn = subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=g_fn.SerializeToString()).decode()
        self.assertEqual(ir0_fn.count("call @local_0"), 2, ir0_fn)
        p_fn = subprocess.run(
            [str(ARGS.opt), "--tsp-semantics=bind=0:1x2x4x8;1:1x2x4x8;2:1x2x4x8;3:1x2x6x8;4:1x2x6x8;5:1x2x6x8"],
            input=ir0_fn, capture_output=True, text=True,
        )
        self.assertEqual(p_fn.returncode, 0, f"multi-call FlexAttention helper leaked region shape: {p_fn.stderr}")
        fn_shapes = get_shapes(p_fn.stdout)
        # Main outputs y1 (id 6) and y2 (id 7) must be [1,2,4,8] and [1,2,6,8].
        self.assertEqual(fn_shapes[6], [1, 2, 4, 8], fn_shapes)
        self.assertEqual(fn_shapes[7], [1, 2, 6, 8], fn_shapes)

    def test_11_quantization_non_pow2_dtypes_and_1ulp_boundary(self):
        rep_prec = self.tmp / "prec.json"
        res = subprocess.run(
            [sys.executable, str(HERE / "compiler_precision_check.py"),
             "--driver", str(ARGS.driver), "--opt", str(ARGS.opt),
             "--evaluator", str(ARGS.evaluator), "--report", str(rep_prec)],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr[-1200:])


if __name__ == "__main__":
    unittest.main(argv=UNITTEST_ARGV)
