"""Mandatory negative controls and static device execution checks."""
import argparse
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import compiler_device_execution as d
import compiler_device_image as img
from compiler_device_paging import paging_case
from compiler_device_segments import chain as segment_chain
from compiler_onnx_import_check import model, tensor
from tspc_layout import native_source_root


def lane_graph():
    return model(
        [
            h.make_node("Slice", ["x", "starts", "ends", "axes"], ["sl"]),
            h.make_node("Add", ["sl", "y"], ["out"]),
        ],
        [tensor("x", [19]), tensor("y", [15])],
        [tensor("out", [15])],
        [
            nh.from_array(np.array([1], np.int64), "starts"),
            nh.from_array(np.array([16], np.int64), "ends"),
            nh.from_array(np.array([0], np.int64), "axes"),
        ],
    )


def chain_graph():
    return model(
        [
            h.make_node("Add", ["x", "y"], ["t"]),
            h.make_node("Mul", ["t", "x"], ["z"]),
        ],
        [tensor("x", [19]), tensor("y", [19])],
        [tensor("z", [19])],
    )


def static_control_graph():
    def arm(kind):
        return h.make_graph([h.make_node(kind, ["carry", "delta"], ["next_carry"])], kind, [], [tensor("next_carry", [4])])

    body = h.make_graph(
        [
            h.make_node("If", ["positive"], ["next"], then_branch=arm("Add"), else_branch=arm("Sub")),
            h.make_node("Identity", ["cond"], ["next_cond"]),
        ],
        "loop_body",
        [tensor("iter", [], T.INT64), tensor("cond", [], T.BOOL), tensor("carry", [4])],
        [tensor("next_cond", [], T.BOOL), tensor("next", [4])],
    )
    then_g = h.make_graph([h.make_node("Mul", ["loop_y", "x"], ["t_out"])], "then_g", [], [tensor("t_out", [4])])
    else_g = h.make_graph([h.make_node("Sub", ["loop_y", "delta"], ["e_out"])], "else_g", [], [tensor("e_out", [4])])
    return model(
        [
            h.make_node("Loop", ["trips", "start", "x"], ["loop_y"], body=body),
            h.make_node("If", ["take"], ["out"], then_branch=then_g, else_branch=else_g),
        ],
        [
            tensor("take", [], T.BOOL),
            tensor("trips", [], T.INT64),
            tensor("start", [], T.BOOL),
            tensor("x", [4]),
            tensor("delta", [4]),
            tensor("positive", [], T.BOOL),
        ],
        [tensor("out", [4])],
    )


def compile_with_artifacts(args, profile, mode, raw, shapes=(), *, image_limit=0, sequence_capacity=None):
    captured = {}
    orig = d.verify_image
    orig_imgs = d.verify_images

    def capture_single(physical, listing, machine, elf, manifest, *, rows=None, folder=None):
        captured["physical"] = physical
        captured["listing"] = listing
        captured["machine"] = machine
        captured["elf"] = elf
        captured["manifest"] = copy.deepcopy(manifest)
        return orig(physical, listing, machine, elf, manifest, rows=rows, folder=folder)

    def capture_multi(physical, listing, machine, binaries, manifest):
        captured["physical"] = physical
        captured["listing"] = listing
        captured["machine"] = machine
        captured["binaries"] = list(binaries)
        captured["manifest"] = copy.deepcopy(manifest)
        return orig_imgs(physical, listing, machine, binaries, manifest)

    with patch.object(d, "verify_image", side_effect=capture_single), \
         patch.object(d, "verify_images", side_effect=capture_multi):
        elf, manifest, info = d.compile_program(
            args, profile, mode, raw, shapes, image_limit=image_limit, sequence_capacity=sequence_capacity
        )
    return elf, manifest, info, captured


def mutate_schedule_and_listing(physical, listing, cycle, queue_num, queue_name, old_text, new_text):
    needle = f'{{cycle = {cycle} : i64, queue = {queue_num} : i64, text = "{old_text}"}}'
    repl = f'{{cycle = {cycle} : i64, queue = {queue_num} : i64, text = "{new_text}"}}'
    assert needle in physical, (cycle, queue_num, old_text)
    header = f"bundle @cycle={cycle} {{\n"
    start = listing.find(header)
    assert start >= 0, (cycle, queue_name)
    end = listing.find("\n}\n", start)
    assert end >= 0
    bundle = listing[start:end]
    old_line = f"  {queue_name}: {old_text}"
    assert old_line in bundle, (cycle, queue_name, old_text)
    new_bundle = bundle.replace(old_line, f"  {queue_name}: {new_text}", 1)
    return physical.replace(needle, repl, 1), listing[:start] + new_bundle + listing[end:]


def check_wrong_lane(args, profile, mode, machine, asm):
    graph = lane_graph()
    raw = graph.SerializeToString(deterministic=True)
    elf, manifest, info, cap = compile_with_artifacts(args, profile, mode, raw)
    x = (np.arange(19, dtype=np.float32) * 1.125 + 0.375).astype(np.float32)
    y = np.arange(15, dtype=np.float32) * 2.0 + 1.0
    feeds = {"x": x, "y": y}
    ref = dict(zip([o.name for o in graph.graph.output], d.ReferenceEvaluator(graph).run(None, feeds), strict=True))
    res = d.execute(profile, elf, manifest, feeds, ref)
    assert res["observed"] == [d.digest(ref["out"].tobytes())]

    # 1a. IR-3/IR-4 tsp_tile.shift lane offset tamper rejected by tspc-opt.
    mut_ir, count = re.subn(r"(tsp_tile\.shift %[^\s]+ by )-1\b", r"\g<1>-2", cap["physical"], count=1)
    assert count == 1, "expected tsp_tile.shift in IR-4"
    rej = subprocess.run([args.opt, "--tspc-machine=" + profile], input=mut_ir.encode(), capture_output=True)
    assert rej.returncode == 1 and b"inconsistent physical operation binding" in rej.stderr, rej.stderr.decode()[:300]

    # 1b. ABI lane geometry tamper rejected by d.execute.
    for key in ("lanes", "window"):
        bad_manifest = copy.deepcopy(manifest)
        if key == "lanes":
            bad_manifest["vector_abi"]["lanes"] += 1
        else:
            bad_manifest["vector_abi"]["inputs"][0][2] -= 1
        try:
            d.execute(profile, elf, bad_manifest, feeds, ref)
        except AssertionError:
            pass
        else:
            raise AssertionError(("accepted corrupted lane ABI", key))

    # 1c. Assembly SXM shift lane offset tamper: caught by verify_image and corrupts raw ISS output.
    phys = cap["physical"]
    listing = cap["listing"]
    bad_listing, shift_cnt = re.subn(r"(?m)^(  [^:]+: shift [^,]+, [^,]+,) 0x[0-9a-fA-F]+,", r"\g<1> 0x2,", listing)
    assert shift_cnt >= 1, "expected SXM shift instruction in listing"
    bad_elf = d.iss.assemble(bad_listing, asm)
    try:
        img.verify_image(phys, bad_listing, machine, bad_elf, manifest)
    except AssertionError:
        pass
    else:
        raise AssertionError("verify_image accepted wrong-lane SXM shift assembly")

    # Execute tampered ELF directly on ISS to verify lane shift bug reaches hardware output.
    lanes = machine["vlanes"]
    chip = d.iss.Machine(profile)
    for item in manifest["preload"]:
        home = item["home"]
        if item["kind"] == "const":
            vec = np.frombuffer(bytes.fromhex(item["hex"]), d.DTYPES[home["dtype"]])
            chip.write_vec(home["slices"], home["addr"], vec)
        elif item["kind"] == "bytes":
            for s, data in zip(home["slices"], item["planes"], strict=True):
                chip.write_words(s, home["addr"], bytes.fromhex(data))
    for idx, arg in enumerate(manifest["args"]):
        slot, start, valid = manifest["vector_abi"]["inputs"][idx][:3]
        val = (x, y)[slot]
        buf = np.full(lanes, -999.0, dtype=np.float32)
        buf[:valid] = val[start:start + valid]
        chip.write_vec(arg["home"]["slices"], arg["home"]["addr"], buf)
    chip.run(bad_elf)
    out_home = manifest["results"][0]
    actual = chip.read_vec(out_home["slices"], out_home["addr"], np.float32)[:15]
    assert not np.array_equal(actual.view(np.uint32), ref["out"].view(np.uint32)), "tampered lane shift had no effect"
    return ["ir-shift-amount", "abi-lanes", "abi-window", "asm-shift-verify", "iss-lane-divergence"]


def check_live_overwrite(args, profile, mode, machine, asm):
    assert hasattr(img, "verify_memory_safety"), "missing compiler_device_image.verify_memory_safety"
    graph = chain_graph()
    raw = graph.SerializeToString(deterministic=True)
    elf, manifest, _, cap = compile_with_artifacts(args, profile, mode, raw)
    phys = cap["physical"]
    listing = cap["listing"]
    rows = img.recorded(phys, machine)

    # 2a. Intra-image overwrite of immutable preloaded arg cell caught by verify_memory_safety & verify_image.
    arg_cells = [(s, p["home"]["addr"]) for p in manifest["preload"] if p["kind"] == "arg" for s in p["home"]["slices"]]
    assert arg_cells
    target_sl, target_addr = arg_cells[0]
    bad_rows = rows + [(rows[-1][0] + 5, f"MEM[{target_sl}]", f"write {target_addr:#x}, E:0, 0x0")]
    try:
        img.verify_memory_safety(bad_rows, {}, manifest, machine)
    except AssertionError as exc:
        assert "live-buffer overwrite" in str(exc), str(exc)
    else:
        raise AssertionError("verify_memory_safety accepted intra-image arg overwrite")

    # Coherent IR-4 + listing + ELF overwrite mutation caught through full verify_image.
    q_by_name = {name: num for num, name, *_ in machine["queues"]}
    arg_by_slice = {}
    for s, addr in arg_cells:
        arg_by_slice.setdefault(s, addr)
    m_wr = None
    for cyc, qn, op in rows:
        if qn.startswith("MEM[") and op.startswith("write "):
            sl = int(qn[4:-1])
            if sl in arg_by_slice:
                addr = arg_by_slice[sl]
                m_wr = (cyc, sl, re.sub(r"^write (0x[0-9a-fA-F]+|[0-9]+),", f"write {addr:#x},", op), op)
                break
    assert m_wr is not None, "expected MEM write on an argument slice"
    cyc_w, sl_w, new_wr, old_wr = m_wr
    mut_phys, mut_list = mutate_schedule_and_listing(
        phys, listing, cyc_w, q_by_name[f"MEM[{sl_w}]"], f"MEM[{sl_w}]", old_wr, new_wr
    )
    mut_elf = d.iss.assemble(mut_list, asm)
    try:
        img.verify_image(mut_phys, mut_list, machine, mut_elf, manifest)
    except AssertionError as exc:
        assert "live-buffer overwrite" in str(exc), str(exc)
    else:
        raise AssertionError("verify_image accepted coherent intra-image arg overwrite")

    # 2b. Inter-image live-in overwrite caught by verify_images.
    seg_graph = segment_chain(41, 17)
    seg_raw = seg_graph.SerializeToString(deterministic=True)
    _, seg_manifest, _, seg_cap = compile_with_artifacts(args, profile, mode, seg_raw, image_limit=5)
    assert len(seg_manifest["images"]) > 1
    _, live_addr, *live_slices = seg_manifest["images"][1]["live_in"][0]
    inject_write = f'{{cycle = 1 : i64, queue = {q_by_name[f"MEM[{live_slices[0]}]"]} : i64, text = "write {live_addr:#x}, E:0, 0x0"}}'
    seg_phys = seg_cap["physical"]
    sched_pos = seg_phys.rfind("tsp.schedule = ")
    b1_pos = seg_phys.find(f"begin_op = {seg_manifest['images'][1]['begin_op']} : i64", sched_pos)
    assert b1_pos >= 0
    pos = seg_phys.find("instructions = [", b1_pos)
    assert pos >= 0
    bracket = pos + len("instructions = [")
    bad_seg_phys = seg_phys[:bracket] + inject_write + ", " + seg_phys[bracket:]
    try:
        img.verify_images(bad_seg_phys, seg_cap["listing"], machine, seg_cap["binaries"], seg_manifest)
    except AssertionError as exc:
        assert "clobbers live word" in str(exc), str(exc)
    else:
        raise AssertionError("verify_images accepted inter-image live-buffer overwrite")
    return ["intra-arg-overwrite", "coherent-verify-image-overwrite", "inter-image-clobber"]


def check_paging_and_early_reads(args, profile, mode, machine, asm):
    _, p_graph, shapes = paging_case()
    p_raw = p_graph.SerializeToString(deterministic=True)
    _, p_manifest, _, p_cap = compile_with_artifacts(args, profile, mode, p_raw, shapes)
    p_phys = p_cap["physical"]
    p_list = p_cap["listing"]
    p_elf = p_cap["elf"]
    p_rows = img.recorded(p_phys, machine)
    pages, symbols = img.page_table(p_phys, machine, p_manifest)
    assert pages and p_manifest["text_words"], "expected paged graph"

    # 3a. Instruction text clobber caught by verify_memory_safety.
    txt_entry = p_manifest["text_words"][0]
    bad_txt_rows = p_rows + [(p_rows[-1][0] + 5, f"MEM[{txt_entry['slice']}]", f"write {txt_entry['addr']:#x}, E:0, 0x0")]
    try:
        img.verify_memory_safety(bad_txt_rows, symbols, p_manifest, machine)
    except AssertionError as exc:
        assert "write clobbers instruction text" in str(exc), str(exc)
    else:
        raise AssertionError("verify_memory_safety accepted text write clobber")

    # 3b. Missing page load caught by verify_image and IR-4 page_fragments check.
    bad_manifest = copy.deepcopy(p_manifest)
    bad_manifest["text_words"].pop()
    try:
        img.verify_image(p_phys, p_list, machine, p_elf, bad_manifest)
    except AssertionError as exc:
        assert "missing page load" in str(exc), str(exc)
    else:
        raise AssertionError("verify_image accepted missing page load")

    # 4a. Early instruction read caught by delivery() and IR-4 tsp-schedule check.
    names = {number: name for number, name, *_ in machine["queues"]}
    full = img.full_listing(machine, p_rows, symbols)
    with tempfile.TemporaryDirectory() as tmp:
        expected_units = img.image_units(asm, Path(tmp) / "full.ots", full)
        p_elf_path = Path(tmp) / "p.elf"
        p_elf_path.write_bytes(p_elf)
        decoded = img.invoke([asm, "dis", p_elf_path]).decode()
        actual_units = img.image_units(asm, Path(tmp) / "act.ots", decoded)
    q_num, blk_num, t_orig = min(pages.keys(), key=lambda k: k[2])
    tail = [(t_orig + 5000 if k[2] == t_orig else k[2], b"".join(raw for _, raw in entries))
            for k, entries in sorted(pages.items()) if k[0] == q_num]
    try:
        img.delivery(machine, p_rows, names[q_num], actual_units[q_num], expected_units[q_num], tail)
    except AssertionError as exc:
        assert "early instruction read" in str(exc), str(exc)
    else:
        raise AssertionError("delivery() accepted early instruction read")

    mut_frag, cnt = re.subn(rf"\{{\s*load = array<i64: {q_num}, {blk_num}, {t_orig},",
                            f"{{load = array<i64: {q_num}, {blk_num}, {t_orig + 5},", p_phys, count=1)
    assert cnt == 1
    rej_frag = subprocess.run([args.opt, "--tspc-machine=" + profile], input=mut_frag.encode(), capture_output=True)
    assert rej_frag.returncode == 1 and b"inconsistent schedule" in rej_frag.stderr, rej_frag.stderr.decode()[:300]

    # 4b. Early data read (RAW hazard and uninitialized address) + 6b uninitialized returned binding.
    c_raw = chain_graph().SerializeToString(deterministic=True)
    _, c_manifest, _, c_cap = compile_with_artifacts(args, profile, mode, c_raw)
    c_phys = c_cap["physical"]
    c_list = c_cap["listing"]
    c_rows = img.recorded(c_phys, machine)
    q_by_name = {name: num for num, name, *_ in machine["queues"]}

    # Find an intermediate bank-1 address written at w and read at r > w.
    written_addr = {}
    raw_pair = None
    for cyc, qn, op in c_rows:
        if not qn.startswith("MEM["):
            continue
        m = re.match(r"(write|read) (0x[0-9a-fA-F]+|[0-9]+),", op)
        if not m:
            continue
        cell = (int(qn[4:-1]), int(m.group(2), 0))
        if m.group(1) == "write":
            written_addr[cell] = cyc
        elif cell in written_addr:
            raw_pair = (cell, written_addr[cell], cyc, op)
            break
    assert raw_pair is not None, "expected intra-image RAW dependency in Add->Mul"
    (r_sl, r_addr), w_cyc, r_cyc, r_op = raw_pair
    assert r_cyc > w_cyc
    early_rows = [(w_cyc if (cyc == r_cyc and qn == f"MEM[{r_sl}]" and op == r_op) else cyc, qn, op)
                  for cyc, qn, op in c_rows]
    try:
        img.verify_memory_safety(early_rows, {}, c_manifest, machine)
    except AssertionError as exc:
        assert "early data read" in str(exc), str(exc)
    else:
        raise AssertionError("verify_memory_safety accepted early RAW data read")

    # Coherent uninitialized data read through verify_image.
    unused_addr = 0xF0
    new_r_op = re.sub(r"^read (0x[0-9a-fA-F]+|[0-9]+),", f"read {unused_addr:#x},", r_op)
    mut_c_phys, mut_c_list = mutate_schedule_and_listing(
        c_phys, c_list, r_cyc, q_by_name[f"MEM[{r_sl}]"], f"MEM[{r_sl}]", r_op, new_r_op
    )
    mut_c_elf = d.iss.assemble(mut_c_list, asm)
    try:
        img.verify_image(mut_c_phys, mut_c_list, machine, mut_c_elf, c_manifest)
    except AssertionError as exc:
        assert "early data read" in str(exc), str(exc)
    else:
        raise AssertionError("verify_image accepted uninitialized data read")

    # 6. Incorrect returned binding: manifest mismatch + uninitialized result home + IR-4 mismatch.
    bad_res_manifest = copy.deepcopy(c_manifest)
    bad_res_manifest["results"][0]["addr"] += 1
    try:
        img.verify_homes(c_phys, bad_res_manifest)
    except AssertionError as exc:
        assert "physical binding mismatch" in str(exc), str(exc)
    else:
        raise AssertionError("verify_homes accepted mismatched result binding")

    bad_res_phys = re.sub(r"(results = \[array<i64: 0, )\d+", rf"\g<1>{unused_addr}", c_phys, count=1)
    assert bad_res_phys != c_phys, "expected tsp.schedule results binding in IR-4"
    bad_res_manifest2 = copy.deepcopy(c_manifest)
    bad_res_manifest2["results"][0]["addr"] = unused_addr
    try:
        img.verify_image(bad_res_phys, c_list, machine, c_cap["elf"], bad_res_manifest2)
    except AssertionError as exc:
        assert "uninitialized physical binding" in str(exc), str(exc)
    else:
        raise AssertionError("verify_image accepted uninitialized returned binding")

    rej_res = subprocess.run([args.opt, "--tspc-machine=" + profile], input=bad_res_phys.encode(), capture_output=True)
    assert rej_res.returncode == 1 and b"inconsistent schedule results" in rej_res.stderr, rej_res.stderr.decode()[:300]
    return [
        "text-write-clobber",
        "missing-page-load",
        "early-instruction-read",
        "page-fragment-delay",
        "early-data-read-raw",
        "uninitialized-data-read",
        "result-binding-mismatch",
        "uninitialized-result-binding",
        "ir-result-tamper",
    ]


def check_host_decision(args, profile, mode, machine):
    assert hasattr(img, "verify_static_dispatch"), "missing compiler_device_image.verify_static_dispatch"
    graph = static_control_graph()
    raw = graph.SerializeToString(deterministic=True)
    elf, manifest, info, cap = compile_with_artifacts(args, profile, mode, raw, sequence_capacity=4)

    runs = []
    trial_inputs = [
        dict(take=np.array(True), trips=np.array(0, np.int64), start=np.array(True),
             x=np.array([2, -3, 4, 5], np.float32), delta=np.array([1, 2, -1, 3], np.float32), positive=np.array(True)),
        dict(take=np.array(False), trips=np.array(2, np.int64), start=np.array(True),
             x=np.array([-1, 4, 0, 2], np.float32), delta=np.array([3, -2, 5, 1], np.float32), positive=np.array(False)),
        dict(take=np.array(True), trips=np.array(3, np.int64), start=np.array(True),
             x=np.array([1, 2, 3, 4], np.float32), delta=np.array([0.5, -1, 2, -0.5], np.float32), positive=np.array(True)),
    ]
    orig_machine = d.iss.Machine
    codes = {"success": 0, "capacity_exceeded": 3}
    for feeds in trial_inputs:
        events = []

        class Audited(orig_machine):
            def run(self, *a, **kw):
                events.append("run")
                return super().run(*a, **kw)

            def read_vec(self, *a, **kw):
                events.append("read")
                return super().read_vec(*a, **kw)

        ref = dict(zip([o.name for o in graph.graph.output], d.ReferenceEvaluator(graph).run(None, feeds), strict=True))
        with patch.object(d.iss, "Machine", Audited):
            out = d.execute(profile, elf, manifest, feeds, ref, 0, codes)
        assert events[0] == "run" and "run" not in events[1:] and all(e == "read" for e in events[1:]), events
        runs.append({"elf": info["elf"], "host_reads_before_run": 0, "cycles": out["cycles"], "observed": out["observed"]})

    # Positive static dispatch check passes.
    img.verify_static_dispatch(runs)

    # 5a. Swapping ELF across calls rejects host decision / dynamic recompilation on model data.
    mut_runs = copy.deepcopy(runs)
    mut_runs[1]["elf"] = d.digest(b"different-branch-elf")
    try:
        img.verify_static_dispatch(mut_runs)
    except AssertionError as exc:
        assert "host decision on model data" in str(exc), str(exc)
    else:
        raise AssertionError("verify_static_dispatch accepted per-input ELF switch")

    # 5b. Forbidden logical op / attr injected into IR-4 rejected by tspc-opt.
    bad_ir = cap["physical"].replace("tsp.layout = {", "tsp.facts = {}, tsp.layout = {", 1)
    rej = subprocess.run([args.opt, "--tspc-machine=" + profile], input=bad_ir.encode(), capture_output=True)
    assert rej.returncode == 1 and b"logical attribute on physical program" in rej.stderr, rej.stderr.decode()[:300]

    # 5c. Substituting another program's ELF rejected by verify_image.
    alt_elf, _, _, _ = compile_with_artifacts(args, profile, mode, chain_graph().SerializeToString(deterministic=True))
    try:
        img.verify_image(cap["physical"], cap["listing"], machine, alt_elf, manifest)
    except AssertionError:
        pass
    else:
        raise AssertionError("verify_image accepted substituted ELF")
    return ["static-elf-if-loop-replay", "elf-switch-reject", "ir4-logical-attr-reject", "substituted-elf-reject"]


def main():
    p = argparse.ArgumentParser()
    for key in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    asm = os.environ["OTS_ASM"]
    rows = []
    machines = native_source_root(Path(__file__).resolve().parent) / "compiler/machines"
    for profile in ("ref", "mini"):
        machine = json.loads((machines / f"{profile}.json").read_text())
        for mode in ("mandatory", "selected"):
            row = dict(id=f"reject/{profile}/{mode}")
            try:
                checks = {
                    "wrong_lane": check_wrong_lane(args, profile, mode, machine, asm),
                    "live_buffer_overwrite": check_live_overwrite(args, profile, mode, machine, asm),
                    "paging_and_early_reads": check_paging_and_early_reads(args, profile, mode, machine, asm),
                    "host_decision_on_model_data": check_host_decision(args, profile, mode, machine),
                }
                row["controls"] = checks
            except (AssertionError, KeyError, RuntimeError, ValueError) as exc:
                row["failure"] = f"{type(exc).__name__}: {exc}"[:700]
            rows.append(row)
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    failed = [r for r in rows if "failure" in r]
    assert len(rows) == 4 and not failed, (len(failed), failed[0]["id"], failed[0]["failure"])


if __name__ == "__main__":
    main()
