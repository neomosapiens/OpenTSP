"""End-to-end IR-3->IR-4->ISS feasibility recovery and reject controls."""
import argparse
import io
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator
import torch

import compiler_device_execution as d
from compiler_device_paging import paging_case
from compiler_device_segments import chain as segment_chain
from compiler_onnx_import_check import model, tensor
from compiler_state_check import Counter


def adverse_reorder_graph(lanes):
    # Naive source order keeps (t0, t1, t2) live simultaneously before b consumes (t0, t1),
    # needing 4 Bank-1 words; native min-peak ordering schedules b right after (t0, t1)
    # so only 3 Bank-1 words are ever needed, without recomputation.
    return model(
        [
            h.make_node("Add", ["x0", "x1"], ["t0"]),
            h.make_node("Sub", ["x1", "x2"], ["t1"]),
            h.make_node("Mul", ["x0", "x2"], ["t2"]),
            h.make_node("Add", ["t0", "t1"], ["b"]),
            h.make_node("Mul", ["t2", "x0"], ["d"]),
            h.make_node("Add", ["b", "d"], ["z"]),
        ],
        [tensor("x0", [1, lanes], T.INT32), tensor("x1", [1, lanes], T.INT32), tensor("x2", [1, lanes], T.INT32)],
        [tensor("z", [1, lanes], T.INT32)],
    )


def diamond_onnx_graph(lanes):
    return model(
        [
            h.make_node("Add", ["a", "b"], ["t0"]),
            h.make_node("Sub", ["t0", "b"], ["t1"]),
            h.make_node("Add", ["t0", "t1"], ["t2"]),
            h.make_node("Sub", ["t0", "t2"], ["t3"]),
            h.make_node("Mul", ["t1", "t3"], ["t4"]),
        ],
        [tensor("a", [1, lanes], T.INT32), tensor("b", [1, lanes], T.INT32)],
        [tensor("t4", [1, lanes], T.INT32)],
    )


def diamond_stablehlo(lanes):
    return (
        f"module @diamond {{\n"
        f"  func.func @main(%arg0: tensor<1x{lanes}xf32>, %arg1: tensor<1x{lanes}xf32>) -> tensor<1x{lanes}xf32> {{\n"
        f"    %0 = stablehlo.add %arg0, %arg1 : tensor<1x{lanes}xf32>\n"
        f"    %1 = stablehlo.subtract %0, %arg1 : tensor<1x{lanes}xf32>\n"
        f"    %2 = stablehlo.add %0, %1 : tensor<1x{lanes}xf32>\n"
        f"    %3 = stablehlo.subtract %0, %2 : tensor<1x{lanes}xf32>\n"
        f"    %4 = stablehlo.multiply %1, %3 : tensor<1x{lanes}xf32>\n"
        f"    return %4 : tensor<1x{lanes}xf32>\n"
        f"  }}\n"
        f"}}\n"
    ).encode()


def compile_ir4(args, profile, mode, raw, *, format_name="onnx", schedule_opts=None, sequence_capacity=None):
    root = d.invoke(args.driver, ["--format=" + format_name], raw)
    flags = ["--tspc-machine=" + profile, "--tsp-semantics", "--tsp-structure"]
    if mode == "selected":
        flags.append("--tsp-merge")
    tile = "--tsp-tile" + (f"=sequence-capacity={sequence_capacity}" if sequence_capacity is not None else "")
    sched = "--tsp-schedule" + ("=" + schedule_opts if schedule_opts else "")
    return d.invoke(args.opt, flags + ["--tsp-distribute", tile, sched], root).decode()


def run_opt_expect_fail(args, profile, mode, raw, *, schedule_opts=None, expected_substr=""):
    root = d.invoke(args.driver, ["--format=onnx"], raw)
    flags = ["--tspc-machine=" + profile, "--tsp-semantics", "--tsp-structure"]
    if mode == "selected":
        flags.append("--tsp-merge")
    sched = "--tsp-schedule" + ("=" + schedule_opts if schedule_opts else "")
    proc = subprocess.run([args.opt] + flags + ["--tsp-distribute", "--tsp-tile", sched], input=root, capture_output=True)
    err = proc.stderr.decode(errors="replace")
    assert proc.returncode != 0, f"expected failure with {expected_substr!r}, succeeded unexpectedly"
    assert expected_substr in err, f"expected {expected_substr!r} in stderr, got: {err[:500]}"
    return err


def check_alternate_order_recovery(args):
    out = []
    for profile in d.PROFILES:
        lanes = d.PROFILES[profile]
        g = adverse_reorder_graph(lanes)
        raw = g.SerializeToString(deterministic=True)
        for mode in ("mandatory", "selected"):
            ir4 = compile_ir4(args, profile, mode, raw, schedule_opts="sram-words=3")
            assert "execution_plan = " in ir4, (profile, mode, ir4[-400:])
            elf, manifest, info = d.compile_program(args, profile, mode, raw, schedule_opts="sram-words=3")
            rng = np.random.default_rng(7)
            feeds = {
                k: rng.integers(1, 7, (1, lanes), dtype=np.int32)
                for k in ("x0", "x1", "x2")
            }
            ref = {"z": ReferenceEvaluator(g).run(None, feeds)[0]}
            res = d.execute(profile, elf, manifest, feeds, ref)
            out.append({"id": f"reorder/{profile}/{mode}", "cycles": res["cycles"], **info})
    return out


def check_pure_recompute_recovery(args):
    out = []
    for profile in d.PROFILES:
        lanes = d.PROFILES[profile]
        g = diamond_onnx_graph(lanes)
        raw = g.SerializeToString(deterministic=True)
        rng = np.random.default_rng(13)
        feeds_i32 = {k: rng.integers(1, 7, (1, lanes), dtype=np.int32) for k in ("a", "b")}
        ref_i32 = {"t4": ReferenceEvaluator(g).run(None, feeds_i32)[0]}

        for mode in ("mandatory", "selected"):
            ir4 = compile_ir4(args, profile, mode, raw, schedule_opts="sram-words=3")
            m = re.search(r"execution_plan = array<i64: ([^>]+)>", ir4)
            assert m, (profile, mode, "expected rematerialization execution_plan")
            plan = [int(x.strip()) for x in m.group(1).split(",")]
            assert any(x < 0 for x in plan), ("expected drop step in remat plan", plan)
            assert sum(1 for x in plan if x == 1) >= 2, ("expected pure recomputation of t1", plan)

            elf, manifest, info = d.compile_program(args, profile, mode, raw, schedule_opts="sram-words=3")
            res = d.execute(profile, elf, manifest, feeds_i32, ref_i32)
            out.append({"id": f"remat-i32/{profile}/{mode}", "cycles": res["cycles"], "plan_len": len(plan)})

            # Mandatory route still succeeds even when optional heuristics are disabled.
            ir4_mand = compile_ir4(args, profile, mode, raw, schedule_opts="sram-words=3 mandatory-only=true")
            assert "execution_plan = " in ir4_mand

        # Negative bounds: 2 words is physically impossible; exhausted budget yields PlanningUnresolved.
        run_opt_expect_fail(args, profile, "selected", raw, schedule_opts="sram-words=2",
                            expected_substr="PhysicalImpossibility")
        err_budget = run_opt_expect_fail(args, profile, "selected", raw, schedule_opts="sram-words=3 search-budget=1",
                                         expected_substr="PlanningUnresolved")
        assert "PhysicalImpossibility" not in err_budget, err_budget

        # Also verify StableHLO f32 5-op diamond rematerialization and ISS execution.
        shlo = diamond_stablehlo(lanes)
        elf, manifest, _ = d.compile_program(args, profile, "selected", shlo, format_name="stablehlo",
                                             schedule_opts="sram-words=3")
        a = rng.integers(1, 7, (1, lanes)).astype(np.float32)
        b = rng.integers(1, 7, (1, lanes)).astype(np.float32)
        feeds_unnamed = {0: a, 1: b}
        t0 = a + b
        t1 = t0 - b
        t2 = t0 + t1
        t3 = t0 - t2
        d.execute(profile, elf, manifest, feeds_unnamed, {0: t1 * t3})
        out.append({"id": f"remat-shlo-f32/{profile}", "verified": True})
    return out


def check_layout_and_reschedule_recovery(args):
    out = []
    # Wide-bank layout recovery on mini: 1200 i32 vectors x 2 inputs (2400 > 18*128 = 2304 MapQuad Bank 0),
    # recovered cleanly across all 22 quads (2816 Bank 0 slots) in 1 image via layout_policy = "wide_banks".
    lanes_mini = d.PROFILES["mini"]
    big_vec = model(
        [h.make_node("Add", ["x", "y"], ["z"])],
        [tensor("x", [1200, lanes_mini], T.INT32), tensor("y", [1200, lanes_mini], T.INT32)],
        [tensor("z", [1200, lanes_mini], T.INT32)],
    )
    raw_big = big_vec.SerializeToString(deterministic=True)
    for mode in ("mandatory", "selected"):
        ir4 = compile_ir4(args, "mini", mode, raw_big)
        assert 'layout_policy = "wide_banks"' in ir4, (mode, ir4[-500:])
        elf, manifest, info = d.compile_program(args, "mini", mode, raw_big)
        rng = np.random.default_rng(19)
        feeds = {k: rng.integers(-50, 50, (1200, lanes_mini), dtype=np.int32) for k in ("x", "y")}
        ref = {"z": ReferenceEvaluator(big_vec).run(None, feeds)[0]}
        res = d.execute("mini", elf, manifest, feeds, ref)
        out.append({"id": f"wide_banks/mini/{mode}", "cycles": res["cycles"], **info})

    # Rescheduling recovery (fetch_density + reuse): paging_case across profiles and modes.
    _, p_graph, shapes = paging_case()
    p_raw = p_graph.SerializeToString(deterministic=True)
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            elf, manifest, info = d.compile_program(args, profile, mode, p_raw, shapes)
            x = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
            ref = {"y": ReferenceEvaluator(p_graph).run(None, {"x": x})[0]}
            res = d.execute(profile, elf, manifest, {"x": x}, ref, 0, {"success": 0, "invalid_shape": 2})
            # Smaller SRAMs split this computation across multiple images.
            pages = sum(image["text_blocks"] for image in manifest.get("images", [manifest]))
            assert pages > 0 and pages == info["dispatch"]["verified_blocks"]
            out.append({"id": f"reschedule/{profile}/{mode}", "cycles": res["cycles"], "text_blocks": pages})
    return out


def check_image_replacement_recovery(args):
    out = []
    g = segment_chain(41, 17)
    raw = g.SerializeToString(deterministic=True)
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            elf, manifest, info = d.compile_program(args, profile, mode, raw, image_limit=6)
            assert manifest["format"] == "opentsp.image-sequence.v1" and len(manifest["images"]) > 1
            feeds = {
                "x": (np.arange(41) % 11 - 4).astype(np.float32),
                "y": (np.arange(41) % 7 - 2).astype(np.float32),
            }
            ys = ReferenceEvaluator(g).run(None, feeds)
            ref = {o.name: v for o, v in zip(g.graph.output, ys, strict=True)}
            res = d.execute(profile, elf, manifest, feeds, ref)
            out.append({"id": f"image-replace/{profile}/{mode}", "images": len(manifest["images"]),
                        "cycles": res["cycles"]})
    return out


def check_streaming_and_transpose(args):
    out = []
    # 5a. Oversized broadcast pointwise (> mini physical SRAM 360,448 bytes).
    ov_shape = [6400, 16]  # 102,400 f32 = 409,600 bytes > 360,448 bytes
    ov_graph = model(
        [h.make_node("Add", ["x", "y"], ["z"])],
        [tensor("x", [1], T.FLOAT), tensor("y", ov_shape, T.FLOAT)],
        [tensor("z", ov_shape, T.FLOAT)],
    )
    ov_raw = ov_graph.SerializeToString(deterministic=True)
    for mode in ("mandatory", "selected"):
        elf, manifest, info = d.compile_program(args, "mini", mode, ov_raw)
        assert manifest["format"] == "opentsp.stream-sequence.v1" and len(manifest["launches"]) > 1, manifest.keys()
        y = ((np.arange(6400 * 16).reshape(ov_shape) % 23) - 11).astype(np.float32)
        feeds = {"x": np.array([3.5], dtype=np.float32), "y": y}
        ref = {"z": feeds["x"] + y}
        res = d.execute("mini", elf, manifest, feeds, ref)
        out.append({"id": f"stream-add/mini/{mode}", "launches": len(manifest["launches"]), "cycles": res["cycles"]})

    # 5b. Oversized 3D MaxPool with exact 1x3x32x32x32xf32 input (393,216 > 360,448 bytes mini SRAM).
    mp_graph = model(
        [h.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2, 2], strides=[4, 4, 4])],
        [tensor("x", [1, 3, 32, 32, 32], T.FLOAT)],
        [tensor("y", [1, 3, 8, 8, 8], T.FLOAT)],
    )
    mp_raw = mp_graph.SerializeToString(deterministic=True)
    for mode in ("mandatory", "selected"):
        elf, manifest, info = d.compile_program(args, "mini", mode, mp_raw)
        assert manifest["format"] == "opentsp.stream-sequence.v1" and len(manifest["launches"]) >= 2
        x = ((np.arange(1 * 3 * 32 * 32 * 32).reshape(1, 3, 32, 32, 32) % 97) - 48).astype(np.float32)
        ref = {"y": ReferenceEvaluator(mp_graph).run(None, {"x": x})[0]}
        res = d.execute("mini", elf, manifest, {"x": x}, ref)
        out.append({"id": f"stream-maxpool3d/mini/{mode}", "launches": len(manifest["launches"]), "cycles": res["cycles"]})

    # 5c. [3, 129] Transpose traffic regression check on mini: must compile as 1 resident image
    # with logical host input bytes == 3 * 129 * 4 == 1,548 (far below legacy 49,500 bytes).
    tr_graph = model(
        [h.make_node("Transpose", ["x"], ["y"], perm=[1, 0])],
        [tensor("x", [3, 129], T.FLOAT)],
        [tensor("y", [129, 3], T.FLOAT)],
    )
    tr_raw = tr_graph.SerializeToString(deterministic=True)
    for mode in ("mandatory", "selected"):
        elf, manifest, _ = d.compile_program(args, "mini", mode, tr_raw)
        assert "launches" not in manifest and "images" not in manifest, "transpose [3,129] unexpectedly split"
        x = np.arange(3 * 129, dtype=np.float32).reshape(3, 129)
        ref = {"y": x.T.copy()}
        res = d.execute("mini", elf, manifest, {"x": x}, ref)
        assert res["host_input_bytes"] == 1548 and res["host_input_bytes"] < 49500, res
        out.append({"id": f"transpose-3x129/mini/{mode}", "host_input_bytes": res["host_input_bytes"],
                    "cycles": res["cycles"]})
    return out


def check_dynamic_and_negative_controls(args):
    out = []
    # Reject 4: Dynamic shape legal range preserved under recovery; execute min/mid/max extents on ISS.
    for profile in d.PROFILES:
        lanes = d.PROFILES[profile]
        cap = lanes + 2
        dyn_g = model(
            [
                h.make_node("Range", ["start", "stop", "delta"], ["r"]),
                h.make_node("Sub", ["r", "start"], ["d"]),
                h.make_node("Shape", ["r"], ["s"]),
            ],
            [tensor(n, [], T.FLOAT) for n in ("start", "stop", "delta")],
            [tensor("s", [1], T.INT64), tensor("d", [None], T.FLOAT), tensor("r", [None], T.FLOAT)],
            version=18,
        )
        dyn_raw = dyn_g.SerializeToString(deterministic=True)
        ir4 = compile_ir4(args, profile, "selected", dyn_raw, sequence_capacity=cap)
        assert f"sequence_capacity = {cap} : i64" in ir4, ir4[:400]
        # Verify recovery (continuation partitioning at image_limit=8) + ISS execution at min/mid/max extents
        # and boundary/invalid-step fault codes.
        elf, manifest, _ = d.compile_program(args, profile, "selected", dyn_raw, sequence_capacity=cap,
                                             image_limit=8)
        assert "images" in manifest and len(manifest["images"]) >= 2, manifest.get("format")
        codes = {"success": 0, "invalid_shape": 2, "capacity_exceeded": 3}
        dyn_spec = {1: ([-1], cap), 2: ([-1], cap)}
        for n in (1, lanes // 2, cap):
            feeds = {"start": np.float32(42.0), "stop": np.float32(42 - n), "delta": np.float32(-1.0)}
            r = np.arange(42, 42 - n, -1, dtype=np.float32)
            ref = {"s": np.array([n], dtype=np.int64), "d": r - np.float32(42.0), "r": r}
            d.execute(profile, elf, manifest, feeds, ref, 0, codes, dynamic=dyn_spec)
        # Over-capacity extent -> status 3; zero-step -> status 2.
        dummy_ref = {"s": np.array([0], dtype=np.int64), "d": np.zeros(0, dtype=np.float32),
                     "r": np.zeros(0, dtype=np.float32)}
        d.execute(profile, elf, manifest,
                  {"start": np.float32(42.0), "stop": np.float32(42 - (cap + 1)), "delta": np.float32(-1.0)},
                  dummy_ref, 3, codes, dynamic=dyn_spec)
        d.execute(profile, elf, manifest,
                  {"start": np.float32(1.0), "stop": np.float32(2.0), "delta": np.float32(0.0)},
                  dummy_ref, 2, codes, dynamic=dyn_spec)
        # Tampering dynamic capacity in tsp.layout must be rejected by tspc-opt --verify-roundtrip.
        bad_ir, cnt = re.subn(rf"sequence_capacity = {cap} : i64", f"sequence_capacity = {cap - 1} : i64", ir4, count=1)
        assert cnt == 1
        rej = subprocess.run([args.opt, "--tspc-machine=" + profile, "--verify-roundtrip"], input=bad_ir.encode(),
                             capture_output=True)
        assert rej.returncode != 0, "silently narrowed dynamic capacity was accepted"
        out.append({"id": f"dynamic-range/{profile}", "capacity": cap, "images": len(manifest["images"])})

    # Reject 2 on real IR-4: cannot replay or omit an effectful operation (tsp_tile.commit).
    values = torch.arange(2, dtype=torch.float32)
    prog = torch.export.export(Counter(), (values,))
    blob = io.BytesIO()
    torch.export.save(prog, blob)
    root_state = d.invoke(args.driver, ["--format=export"], blob.getvalue())
    state_ir4 = d.invoke(args.opt, ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure",
                                    "--tsp-distribute", "--tsp-tile", "--tsp-schedule"], root_state).decode()
    tile_body = state_ir4.split("func.func @tile", 1)[1].split("}\n", 1)[0]
    nops = sum(1 for ln in tile_body.splitlines() if ln.startswith("    %") or ln.lstrip().startswith("tsp_tile.commit "))
    commit_idx = nops - 1
    replay_plan = list(range(nops)) + [commit_idx]
    plan_str = ", ".join(map(str, replay_plan))
    # The last cycle closes the instruction attribute; the plan joins the schedule after it.
    bad_state = re.sub(r"last = \d+ : i64>", lambda m: f"{m.group(0)}, execution_plan = array<i64: {plan_str}>",
                       state_ir4, count=1)
    assert "execution_plan = " in bad_state
    rej_eff = subprocess.run([args.opt, "--tspc-machine=mini", "--verify-roundtrip"], input=bad_state.encode(),
                             capture_output=True)
    assert rej_eff.returncode != 0 and b"cannot replay effectful operation" in rej_eff.stderr, rej_eff.stderr.decode()[:300]

    # Reject 3 on real IR-4 stream: future/out-of-range arg_indices & missing result coverage rejected.
    ov_graph = model(
        [h.make_node("Add", ["x", "y"], ["z"])],
        [tensor("x", [1], T.FLOAT), tensor("y", [6400, 16], T.FLOAT)],
        [tensor("z", [6400, 16], T.FLOAT)],
    )
    ov_ir4 = compile_ir4(args, "mini", "selected", ov_graph.SerializeToString(deterministic=True))
    bad_stream, cnt = re.subn(r"arg_indices = array<i64: ([^>]+)>",
                              lambda m: f"arg_indices = array<i64: {m.group(1)}, 999999>",
                              ov_ir4, count=1)
    assert cnt == 1
    rej_stream = subprocess.run([args.opt, "--tspc-machine=mini", "--verify-roundtrip"], input=bad_stream.encode(),
                                capture_output=True)
    assert rej_stream.returncode != 0, "accepted corrupted stream arg_indices"

    # Reject 5 / Stream oversized single-output reduction + sound necessary_byte_bound on pinned persistent state.
    red_big = model(
        [h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0)],
        [tensor("x", [100000], T.FLOAT)],
        [tensor("y", [], T.FLOAT)],
        [h.make_tensor("axes", T.INT64, [1], [0])],
    )
    red_elf, red_manifest, _ = d.compile_program(args, "mini", "selected", red_big.SerializeToString(deterministic=True))
    assert red_manifest.get("format") == "opentsp.image-sequence.v1" and red_manifest.get("demand_args") is True, (
        red_manifest.get("format"),
        red_manifest.get("demand_args"),
    )
    assert len(red_manifest["images"]) >= 2, len(red_manifest["images"])
    x_big = ((np.arange(100000) % 7) - 3).astype(np.float32)
    y_big = np.asarray(ReferenceEvaluator(red_big).run(None, {"x": x_big})[0], dtype=np.float32)
    d.execute("mini", red_elf, red_manifest, {"x": x_big}, {"y": y_big})

    class OversizedState(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.zeros(96000, dtype=torch.float32))

        def forward(self, x):
            self.state.add_(x)
            return self.state.clone()

    state_prog = torch.export.export(OversizedState(), (torch.ones(1, dtype=torch.float32),))
    state_blob = io.BytesIO()
    torch.export.save(state_prog, state_blob)
    state_root = d.invoke(args.driver, ["--format=export"], state_blob.getvalue())
    rej_state = subprocess.run(
        [args.opt, "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-distribute",
         "--tsp-tile", "--tsp-schedule"],
        input=state_root,
        capture_output=True,
    )
    err_state = rej_state.stderr.decode(errors="replace")
    assert rej_state.returncode != 0, "expected PhysicalImpossibility on 384,000 B pinned state, succeeded unexpectedly"
    for needle in ("PhysicalImpossibility", "necessary_byte_bound", "384000", "360448"):
        assert needle in err_state, (needle, err_state[:500])

    out.append({"id": "controls/real-ir4", "effect_replay_rejected": True, "stream_tamper_rejected": True,
                "necessary_bound_verified": True, "oversized_reduction_streamed": True})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    report = {
        "alternate_order": check_alternate_order_recovery(args),
        "pure_recompute": check_pure_recompute_recovery(args),
        "layout_and_reschedule": check_layout_and_reschedule_recovery(args),
        "image_replacement": check_image_replacement_recovery(args),
        "streaming_and_transpose": check_streaming_and_transpose(args),
        "dynamic_and_controls": check_dynamic_and_negative_controls(args),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True))
