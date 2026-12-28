"""Primary-source SDK feasibility proof for coupled multi-image-per-chip continuation.

Verifies on the real OpenTSP SDK `System` (no mocks, no patched assembly, no production schema changes):
1. Coupled 2-rank 6-op chain under image-limit=1/2/10/20 fails with PlanningUnresolved
   ("coupled image-limit=... infeasible for single-image-per-chip schedule").
2. SDK `System::replace_objects([elf0, elf1])` (sdk/opentsp-vllm/native/tsp_iss_py/src/system.rs:292-342):
   - Runs a real compiled Phase 0 (2-chip C2C, 4 plane hops) to quiescence (`done`).
   - Records Phase 0 `drain_link_receives` (exact 4 hops, zero in-flight at cut) and chip 1's live output `t1`.
   - Verifies Phase 1's `text_words` and non-arg `preload` do NOT overlap chip 1's retained `t1` cell.
   - Verifies negative controls: `replace_objects` rejects wrong object count and wrong profile without mutating SRAM.
   - Calls `sys.replace_objects([p1_elf0, p1_elf1])`, proving:
     * `sys.cycle() == 0`
     * links drained cleanly (both chips' `drain_link_receives` empty)
     * chip 1's `t1` SRAM word is retained byte-for-byte across `replace_objects`!
   - Executes real compiled Phase 1 (2-chip C2C, 4 fresh plane hops) across `mini`/`ref` and `mandatory`/`selected`
     with exact raw IEEE `.tobytes()` parity vs `onnx.reference.ReferenceEvaluator`.
3. Explicitly measures why compiler-side cross-phase `Retained` home pinning (`SystemImageWalk`) is still required:
   independently compiled Phase 1 places `arg 0` at a different `(addr, slices)` home than Phase 0's `result 0`.
"""

import argparse
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compiler_device_distributed as dist

sys.path.insert(0, str(HERE.parent))
from tspc import iss

ARGS = argparse.Namespace(
    driver=Path(os.environ["TSPC_IMPORT"]),
    opt=Path(os.environ["TSPC_OPT"]),
    sched=Path(os.environ["TSPC_SCHED"]),
)


def _phase0_model(lanes):
    return h.make_model(
        h.make_graph(
            [
                h.make_node("Add", ["x", "y"], ["t0"]),
                h.make_node("Mul", ["t0", "t0"], ["t1"]),
            ],
            "p0",
            [
                h.make_tensor_value_info("x", T.FLOAT, [1, lanes]),
                h.make_tensor_value_info("y", T.FLOAT, [1, lanes]),
            ],
            [h.make_tensor_value_info("t1", T.FLOAT, [1, lanes])],
        ),
        opset_imports=[h.make_opsetid("", 21)],
        ir_version=10,
    )


def _phase1_model(lanes):
    return h.make_model(
        h.make_graph(
            [
                h.make_node("Neg", ["t1"], ["t2"]),
                h.make_node("Add", ["t2", "t2"], ["out"]),
            ],
            "p1",
            [h.make_tensor_value_info("t1", T.FLOAT, [1, lanes])],
            [h.make_tensor_value_info("out", T.FLOAT, [1, lanes])],
        ),
        opset_imports=[h.make_opsetid("", 21)],
        ir_version=10,
    )


def _write_vec(sys_dev, chip, home, vec):
    raw = np.ascontiguousarray(vec).view(np.uint8).reshape(vec.size, vec.dtype.itemsize)
    for k, sl in enumerate(home["slices"]):
        sys_dev.write_words(chip, sl, home["addr"], bytes(raw[:, k]))


def _read_vec(sys_dev, chip, home, dtype):
    dt = np.dtype(dtype)
    planes = [sys_dev.read_words(chip, sl, home["addr"], 1) for sl in home["slices"]]
    return iss.from_planes(planes, dt)


def _preload_chip(sys_dev, chip, meta, lanes):
    for w in meta["text_words"]:
        sys_dev.write_words(chip, w["slice"], w["addr"], bytes.fromhex(w["hex"]))
    for p in meta["preload"]:
        hi = p["home"]
        if p["kind"] == "const":
            data = bytes.fromhex(p["hex"])
            stride = len(hi["slices"])
            assert len(data) == lanes * stride
            for k, sl in enumerate(hi["slices"]):
                sys_dev.write_words(chip, sl, hi["addr"], data[k::stride])
        elif p["kind"] == "bytes":
            for sl, hx in zip(hi["slices"], p["planes"], strict=True):
                sys_dev.write_words(chip, sl, hi["addr"], bytes.fromhex(hx))


def _occupied_cells(meta, lanes):
    cells = set()
    for w in meta["text_words"]:
        nwords = len(bytes.fromhex(w["hex"])) // lanes
        for off in range(nwords):
            cells.add((w["slice"], w["addr"] + off))
    for p in meta["preload"]:
        if p["kind"] in ("const", "bytes"):
            hi = p["home"]
            for sl in hi["slices"]:
                cells.add((sl, hi["addr"]))
    return cells


class TestCoupledMultiImageSDK(unittest.TestCase):
    def test_01_native_coupled_single_image_red(self):
        lanes = dist.d.PROFILES["mini"]
        cg = dist.chain_onnx(6, lanes).SerializeToString(deterministic=True)
        for lim in (1, 2, 10, 20):
            with self.subTest(image_limit=lim):
                with self.assertRaises(AssertionError) as caught:
                    dist.compile_dist_program(
                        ARGS, "mini", "mandatory", cg,
                        dist_opts="mode=automatic auto-ranks=2 stages=2",
                        schedule_opts=f"image-limit={lim}",
                    )
                msg = str(caught.exception)
                self.assertIn(f"coupled image-limit={lim} infeasible for single-image-per-chip schedule", msg)
                self.assertIn("42 ops across 2 chips", msg)

    def test_02_sdk_system_replace_objects_retains_sram_and_drains_links(self):
        binding = iss.load_binding()
        asm = os.environ["OTS_ASM"]
        rng = np.random.default_rng(22)
        for profile in ("mini", "ref"):
            lanes = dist.d.PROFILES[profile]
            p0_m = _phase0_model(lanes)
            p1_m = _phase1_model(lanes)
            other_profile = "ref" if profile == "mini" else "mini"
            other_lanes = dist.d.PROFILES[other_profile]
            x = rng.integers(-5, 6, size=(1, lanes)).astype(np.float32)
            y = rng.integers(-5, 6, size=(1, lanes)).astype(np.float32)
            ref_t1 = ReferenceEvaluator(p0_m).run(None, {"x": x, "y": y})[0]
            ref_out = ReferenceEvaluator(p1_m).run(None, {"t1": ref_t1})[0]
            # Compile one wrong-profile ELF to verify atomic validation on replace_objects.
            _, wrong_m = dist.compile_dist_program(
                ARGS, other_profile, "mandatory", _phase1_model(other_lanes).SerializeToString(deterministic=True),
                dist_opts="mode=explicit ranks=0,1 inputs=1 placement=1,0 outputs=0",
            )
            wrong_elf = iss.assemble(wrong_m["chip"][0]["assembly"], asm)

            for mode in ("mandatory", "selected"):
                with self.subTest(profile=profile, mode=mode):
                    _, m0 = dist.compile_dist_program(
                        ARGS, profile, mode, p0_m.SerializeToString(deterministic=True),
                        dist_opts="mode=explicit ranks=0,1 inputs=0,0 placement=0,1 outputs=1",
                    )
                    _, m1 = dist.compile_dist_program(
                        ARGS, profile, mode, p1_m.SerializeToString(deterministic=True),
                        dist_opts="mode=explicit ranks=0,1 inputs=1 placement=1,0 outputs=0",
                    )
                    self.assertEqual(m0["plane_hops"], 4)
                    self.assertEqual(m1["plane_hops"], 4)
                    p0_elves = [iss.assemble(c["assembly"], asm) for c in m0["chip"]]
                    p1_elves = [iss.assemble(c["assembly"], asm) for c in m1["chip"]]

                    # Verify Phase 1 text/constants do not overlap Phase 0's retained t1 cells on chip 1.
                    r0 = m0["results"][0]
                    self.assertEqual(r0["chip"], 1)
                    t1_cells = {(sl, r0["home"]["addr"]) for sl in r0["home"]["slices"]}
                    p1_c1_occ = _occupied_cells(m1["chip"][1], lanes)
                    self.assertTrue(t1_cells.isdisjoint(p1_c1_occ), (t1_cells & p1_c1_occ))

                    # Measure compiler cross-phase home gap: independently compiled Phase 1 picks a different arg home.
                    a1 = m1["chip"][1]["args"][0]
                    self.assertNotEqual(
                        (r0["home"]["addr"], r0["home"]["slices"]),
                        (a1["home"]["addr"], a1["home"]["slices"]),
                    )

                    sys_dev = binding.System(profile, 2)
                    try:
                        for c, elf in enumerate(p0_elves):
                            sys_dev.load_object(c, elf)
                            _preload_chip(sys_dev, c, m0["chip"][c], lanes)
                        _write_vec(sys_dev, 0, m0["chip"][0]["args"][0]["home"], x)
                        _write_vec(sys_dev, 0, m0["chip"][0]["args"][1]["home"], y)
                        sys_dev.observe_link_receives()
                        end0 = sys_dev.run(max_cycles=50_000_000)
                        self.assertEqual(end0["reason"], "done")
                        recvs0 = [e for c in range(2) for e in sys_dev.drain_link_receives(c)]
                        self.assertEqual(len(recvs0), m0["plane_hops"])
                        t1_before = _read_vec(sys_dev, 1, r0["home"], np.float32)
                        self.assertEqual(t1_before.tobytes(), ref_t1.tobytes())

                        # Negative controls: wrong count & wrong profile must fail without losing SRAM.
                        with self.assertRaises(Exception):
                            sys_dev.replace_objects([p1_elves[0]])
                        with self.assertRaises(Exception):
                            sys_dev.replace_objects([wrong_elf, p1_elves[1]])
                        self.assertEqual(_read_vec(sys_dev, 1, r0["home"], np.float32).tobytes(), ref_t1.tobytes())

                        # Synchronized multi-chip replacement: cycle resets to 0, links drained, SRAM preserved.
                        sys_dev.replace_objects(p1_elves)
                        self.assertEqual(sys_dev.cycle, 0)
                        for c in range(2):
                            self.assertEqual(sys_dev.drain_link_receives(c), [])
                        t1_after_replace = _read_vec(sys_dev, 1, r0["home"], np.float32)
                        self.assertEqual(t1_after_replace.tobytes(), t1_before.tobytes())

                        # Run real Phase 1 with fresh preloads + arg placement (explicitly modeling the home mismatch).
                        for c in range(2):
                            _preload_chip(sys_dev, c, m1["chip"][c], lanes)
                        _write_vec(sys_dev, 1, a1["home"], t1_after_replace)
                        sys_dev.observe_link_receives()
                        end1 = sys_dev.run(max_cycles=50_000_000)
                        self.assertEqual(end1["reason"], "done")
                        recvs1 = [e for c in range(2) for e in sys_dev.drain_link_receives(c)]
                        self.assertEqual(len(recvs1), m1["plane_hops"])
                        r1 = m1["results"][0]
                        self.assertEqual(r1["chip"], 0)
                        got_out = _read_vec(sys_dev, 0, r1["home"], np.float32)
                        self.assertEqual(got_out.tobytes(), ref_out.tobytes())
                    finally:
                        if hasattr(sys_dev, "close"):
                            sys_dev.close()


if __name__ == "__main__":
    unittest.main()
