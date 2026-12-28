"""CLI-only independent_groups stream-sequence, nested-continuation, and checked i64 cap regressions."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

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


def _indep_stream_model(lanes):
    nodes, ins, outs = [], [], []
    for j in range(5):
        nodes.append(h.make_node("Add", [f"a{j}", f"b{j}"], [f"t{j}"]))
        nodes.append(h.make_node("Sub", [f"t{j}", f"d{j}"], [f"y{j}"]))
        ins.extend([h.make_tensor_value_info(f"{k}{j}", T.INT32, [lanes]) for k in ("a", "b", "d")])
        outs.append(h.make_tensor_value_info(f"y{j}", T.INT32, [lanes]))
    nodes.append(h.make_node("Add", ["y0", "y1"], ["z"]))
    final_outs = outs[2:] + [h.make_tensor_value_info("z", T.INT32, [lanes])]
    return h.make_model(h.make_graph(nodes, "indep_stream", ins, final_outs), opset_imports=[h.make_opsetid("", 21)], ir_version=10)


def _run_group_stream_iss(profile, man, vecs, expected_refs, *, expect_image_limit=None):
    """Execute opentsp.independent-groups.v1 containing single, image-sequence, and stream-sequence groups on real ISS."""
    asm = os.environ["OTS_ASM"]
    assert man["format"] == "opentsp.independent-groups.v1", man.get("format")
    captured = {}
    saw = {"single": 0, "image_seq": 0, "stream_seq": 0, "nested_launch": 0}
    total_cycles = 0
    for grp in man["groups"]:
        ch = grp["chip"][0]
        fmt = ch.get("format")
        if fmt == "opentsp.stream-sequence.v1":
            saw["stream_seq"] += 1
            assert ch.get("machine", {}).get("profile") == profile
            assert ch.get("vector_abi", {}).get("lanes") == dist.d.PROFILES[profile]
            if expect_image_limit is not None:
                assert ch.get("image_limit") == expect_image_limit
            prod_by_launch = {}
            for p in grp.get("produces", []):
                prod_by_launch.setdefault(p["launch_ordinal"], []).append(p)
            for l_idx, launch in enumerate(ch["launches"]):
                assert launch["ordinal"] == l_idx
                chip_dev = iss.Machine(profile)
                if launch.get("format") == "opentsp.image-sequence.v1":
                    saw["nested_launch"] += 1
                    transfers = iss.image_transfers(launch, profile, len(launch["images"]))
                    if expect_image_limit is not None:
                        assert launch.get("image_limit") == expect_image_limit
                    for a in launch["args"]:
                        gidx = a["global_index"]
                        v = captured[gidx] if gidx in captured else vecs[gidx]
                        chip_dev.write_vec(a["home"]["slices"], a["home"]["addr"], v)
                    for img, uploads in zip(launch["images"], transfers, strict=True):
                        if expect_image_limit is not None:
                            assert img["end_op"] - img["begin_op"] <= expect_image_limit
                        for slot, addr, payload in uploads:
                            chip_dev.write_words(slot, addr, payload)
                        elf = iss.assemble(img["assembly"], asm)
                        res = chip_dev.run(elf)
                        assert not (isinstance(res, tuple) and len(res) > 2 and res[2]), res
                        total_cycles += int(res[1] if isinstance(res, tuple) else res)
                else:
                    if expect_image_limit is not None:
                        assert len(launch["op_indices"]) <= expect_image_limit
                    for w in launch["text_words"]:
                        chip_dev.write_words(w["slice"], w["addr"], bytes.fromhex(w["hex"]))
                    for p in launch["preload"]:
                        hi = p["home"]
                        if p["kind"] == "const":
                            vec = np.frombuffer(bytes.fromhex(p["hex"]), dist.d.DTYPES[hi["dtype"]])
                            chip_dev.write_vec(hi["slices"], hi["addr"], vec)
                    for a in launch["args"]:
                        gidx = a["global_index"]
                        v = captured[gidx] if gidx in captured else vecs[gidx]
                        chip_dev.write_vec(a["home"]["slices"], a["home"]["addr"], v)
                    elf = iss.assemble(launch["assembly"], asm)
                    res = chip_dev.run(elf)
                    assert not (isinstance(res, tuple) and len(res) > 2 and res[2]), res
                    total_cycles += int(res[1] if isinstance(res, tuple) else res)
                for p in prod_by_launch.get(l_idx, ()):
                    rh = p["home"]
                    captured[p["global_value"]] = chip_dev.read_vec(rh["slices"], rh["addr"], dist.d.DTYPES[rh["dtype"]])
        elif fmt == "opentsp.image-sequence.v1":
            saw["image_seq"] += 1
            transfers = iss.image_transfers(ch, profile, len(ch["images"]))
            if expect_image_limit is not None:
                assert ch.get("image_limit") == expect_image_limit
            chip_dev = iss.Machine(profile)
            for img, uploads in zip(ch["images"], transfers, strict=True):
                if expect_image_limit is not None:
                    assert img["end_op"] - img["begin_op"] <= expect_image_limit
                for slot, addr, payload in uploads:
                    chip_dev.write_words(slot, addr, payload)
                for a in img["args"]:
                    gidx = a["global_index"]
                    v = captured[gidx] if gidx in captured else vecs[gidx]
                    chip_dev.write_vec(a["home"]["slices"], a["home"]["addr"], v)
                elf = iss.assemble(img["assembly"], asm)
                res = chip_dev.run(elf)
                assert not (isinstance(res, tuple) and len(res) > 2 and res[2]), res
                total_cycles += int(res[1] if isinstance(res, tuple) else res)
            for p in grp.get("produces", []):
                rh = p["home"]
                captured[p["global_value"]] = chip_dev.read_vec(rh["slices"], rh["addr"], dist.d.DTYPES[rh["dtype"]])
        else:
            saw["single"] += 1
            chip_dev = iss.Machine(profile)
            for w in ch["text_words"]:
                chip_dev.write_words(w["slice"], w["addr"], bytes.fromhex(w["hex"]))
            for p in ch["preload"]:
                hi = p["home"]
                if p["kind"] == "const":
                    vec = np.frombuffer(bytes.fromhex(p["hex"]), dist.d.DTYPES[hi["dtype"]])
                    chip_dev.write_vec(hi["slices"], hi["addr"], vec)
            for a in ch["args"]:
                gidx = a["global_index"]
                v = captured[gidx] if gidx in captured else vecs[gidx]
                chip_dev.write_vec(a["home"]["slices"], a["home"]["addr"], v)
            elf = iss.assemble(ch["assembly"], asm)
            res = chip_dev.run(elf)
            assert not (isinstance(res, tuple) and len(res) > 2 and res[2]), res
            total_cycles += int(res[1] if isinstance(res, tuple) else res)
            for p in grp.get("produces", []):
                rh = p["home"]
                captured[p["global_value"]] = chip_dev.read_vec(rh["slices"], rh["addr"], dist.d.DTYPES[rh["dtype"]])

    for out_idx, (fid, ref) in enumerate(zip(man["final_result_ids"], expected_refs, strict=True)):
        got = captured[fid].reshape(ref.shape)
        assert got.tobytes() == ref.tobytes(), (out_idx, got.tobytes().hex(), ref.tobytes().hex())
    assert total_cycles > 0
    return saw, total_cycles


class TestIndepStreamAndCaps(unittest.TestCase):
    def test_01_stream_sequence_inside_independent_groups_both_profiles_and_modes(self):
        for profile in ("mini", "ref"):
            lanes = dist.d.PROFILES[profile]
            m = _indep_stream_model(lanes)
            raw = m.SerializeToString(deterministic=True)
            feeds = {}
            ys = []
            for j in range(5):
                a = np.arange(lanes, dtype=np.int32) * (j + 1) + 7
                b = np.arange(lanes, dtype=np.int32) * 3 - (j * 5 + 1)
                dd = np.arange(lanes, dtype=np.int32) * 2 + j
                feeds[f"a{j}"], feeds[f"b{j}"], feeds[f"d{j}"] = a, b, dd
                ys.append((a + b) - dd)
            refs = [ys[2], ys[3], ys[4], ys[0] + ys[1]]
            refs_dict = {"y2": refs[0], "y3": refs[1], "y4": refs[2], "z": refs[3]}
            for mode in ("mandatory", "selected"):
                with self.subTest(profile=profile, mode=mode):
                    phys, man = dist.compile_dist_program(
                        ARGS, profile, mode, raw,
                        dist_opts="mode=explicit ranks=0,1 timing=independent placement=0,0,0,0,0,0,0,0,0,0,1 outputs=0,0,0,1",
                        schedule_opts="sram-words=4 image-limit=1",
                    )
                    self.assertIn('format = "independent_groups"', phys)
                    _, vecs = dist.encode_abi_vectors(man, feeds, refs_dict, lanes)
                    saw, cycles = _run_group_stream_iss(profile, man, vecs, refs, expect_image_limit=1)
                    self.assertEqual(saw["stream_seq"], 1)
                    self.assertEqual(saw["nested_launch"], 5)
                    self.assertEqual(saw["single"], 1)
                    self.assertGreater(cycles, 0)

    def test_02_embedded_image_sequence_passes_iss_image_transfers(self):
        lanes = dist.d.PROFILES["mini"]
        cg6 = dist.chain_onnx(6, lanes).SerializeToString(deterministic=True)
        _, man = dist.compile_dist_program(
            ARGS, "mini", "mandatory", cg6,
            dist_opts="mode=automatic auto-ranks=2 stages=2 timing=independent",
            schedule_opts="image-limit=1",
        )
        ch0 = man["groups"][0]["chip"][0]
        self.assertEqual(ch0["format"], "opentsp.image-sequence.v1")
        self.assertEqual(ch0["machine"]["profile"], "mini")
        self.assertEqual(ch0["vector_abi"]["lanes"], lanes)
        plans = iss.image_transfers(ch0, "mini", len(ch0["images"]))
        self.assertEqual(len(plans), len(ch0["images"]))

    def test_03_system_i64_sram_words_truncation_rejected(self):
        lanes = dist.d.PROFILES["mini"]
        cg = dist.chain_onnx(2, lanes).SerializeToString(deterministic=True)
        phys, _ = dist.compile_dist_program(
            ARGS, "mini", "mandatory", cg,
            dist_opts="mode=automatic auto-ranks=2 stages=2",
            schedule_opts="sram-words=6",
        )
        for bad in ("4294967302", "2147483648", "0"):
            with self.subTest(bad=bad):
                mut = re.sub(r"sram_words = 6 : i64", f"sram_words = {bad} : i64", phys, count=1)
                self.assertNotEqual(mut, phys)
                rt = subprocess.run(
                    [str(ARGS.opt), "--tspc-machine=mini", "--verify-roundtrip"],
                    input=mut, text=True, capture_output=True, timeout=15,
                )
                self.assertNotEqual(rt.returncode, 0, f"roundtrip accepted sram_words={bad}")
                with tempfile.TemporaryDirectory(prefix="tspc-sram-neg-") as td:
                    sc = subprocess.run(
                        [str(ARGS.sched), "-", "--machine=mini", "-o", str(Path(td) / "neg.ots"),
                         "--ots-asm", os.environ["OTS_ASM"], "--manifest", str(Path(td) / "neg.json")],
                        input=mut, text=True, capture_output=True, timeout=15,
                    )
                self.assertNotEqual(sc.returncode, 0, f"tspc-sched accepted sram_words={bad}")

    def test_04_indep_group_tamper_rejected(self):
        lanes = dist.d.PROFILES["mini"]
        raw = _indep_stream_model(lanes).SerializeToString(deterministic=True)
        phys, _ = dist.compile_dist_program(
            ARGS, "mini", "mandatory", raw,
            dist_opts="mode=explicit ranks=0,1 timing=independent placement=0,0,0,0,0,0,0,0,0,0,1 outputs=0,0,0,1",
            schedule_opts="sram-words=4 image-limit=1",
        )
        mut_lim = phys.replace("image_limit = 1 : i64", "image_limit = 2 : i64", 1)
        self.assertNotEqual(mut_lim, phys)
        rt = subprocess.run(
            [str(ARGS.opt), "--tspc-machine=mini", "--verify-roundtrip"],
            input=mut_lim, text=True, capture_output=True, timeout=15,
        )
        self.assertNotEqual(rt.returncode, 0, "roundtrip accepted mismatched group image_limit")


if __name__ == "__main__":
    unittest.main()
