"""Execute ordinary ONNX graphs through the native IR-0 to IR-4 pipeline and the ISS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from ml_dtypes import bfloat16
from onnx import TensorProto as T, helper
from onnx.reference import ReferenceEvaluator
from tspc import iss

from compiler_execution_check import PROFILES, digest
if __package__:
    from .tspc_layout import native_source_root
else:
    from tspc_layout import native_source_root
from compiler_device_image import verify_image, verify_images, verify_stream
from compiler_onnx_import_check import model, tensor


# Exercise both mandatory and selected lowering on each standard machine.
VARIANTS_PER_CASE = 2 * len(PROFILES)


def cases():
    # Reuse a non-final value, reverse one operand, return an input and
    # observe both an intermediate and its copy through different ports.
    for ty, dtype in ((T.FLOAT, np.float32), (T.FLOAT16, np.float16), (T.INT32, np.int32)):
        for shape in ([], [3, 107]):
            names = ["magnitude", "x", "difference", "twice", "product", "inverted", "copy"]
            graph = model([
                helper.make_node("Add", ["x", "x"], ["twice"]),
                helper.make_node("Mul", ["y", "twice"], ["product"]),
                helper.make_node("Sub", ["twice", "product"], ["difference"]),
                helper.make_node("Neg", ["difference"], ["inverted"]),
                helper.make_node("Abs", ["inverted"], ["magnitude"]),
                helper.make_node("Identity", ["difference"], ["copy"]),
            ], [tensor(k, shape, ty) for k in ("x", "y")], [tensor(k, shape, ty) for k in names])
            i = np.arange(int(np.prod(shape))).reshape(shape)
            feeds = {"x": np.asarray((i % 67) - 37, dtype), "y": np.asarray((i % 9) - 3, dtype)}
            yield f"fanout/{dtype.__name__}/{i.size}", graph, feeds


def invoke(tool, flags, data):
    result = subprocess.run([tool, *flags], input=data, capture_output=True)
    if result.returncode:
        raise AssertionError((Path(tool).name, result.returncode, result.stderr.decode(errors="replace")[:580]))
    return result.stdout


DTYPES = {"bf16": bfloat16, "f32": np.float32, "f16": np.float16, "f64": np.float64, "i32": np.int32, "i64": np.int64, "i1": np.bool_,
          "i8": np.int8, "i16": np.int16, "u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "u64": np.uint64}
COMPACT = {"i2": ("int2", 2), "u2": ("uint2", 2), "i4": ("int4", 4), "u4": ("uint4", 4),
           "f4E2M1FN": ("float4_e2m1fn", 4), "f8E4M3FN": ("float8_e4m3fn", 8),
           "f8E4M3FNUZ": ("float8_e4m3fnuz", 8), "f8E5M2": ("float8_e5m2", 8),
           "f8E5M2FNUZ": ("float8_e5m2fnuz", 8), "f8E8M0FNU": ("float8_e8m0fnu", 8)}
DTYPES.update({name: np.dtype(dtype) for name, (dtype, _) in COMPACT.items()})
WIDTH = {dtype: bits for dtype, bits in COMPACT.values()}
SMALL = (np.int8, np.uint8, np.int16, np.uint16, np.bool_)
WIDE = (np.int64, np.uint64, np.float64)


def signature(inputs, outputs, lanes, dynamic=None, *, input_dynamic=None, input_tree=None, output_tree=None,
              input_strings=None, output_strings=None, input_roles=None, output_roles=None, state=None):
    def types(values, str_map=None, roles=None):
        result = []
        for slot, (key, value) in enumerate(values.items()):
            role = roles[slot] if (roles and slot < len(roles)) else "data"
            if value is None:
                result.append({"shape": [], "role": role, **({"name": key} if isinstance(key, str) else {}),
                               "dtype": "none"})
                continue
            if str_map and slot in str_map:
                dtype = "string"
            else:
                dtype = next(k for k, v in DTYPES.items() if v == value.dtype)
            item = {"shape": list(value.shape), "role": role, **({"name": key} if isinstance(key, str) else {}),
                    "dtype": dtype}
            if str_map and slot in str_map:
                item["string_capacity"] = str_map[slot]
            result.append(item)
        return result

    split = (bool(dynamic) or bool(input_dynamic) or bool(input_tree) or bool(output_tree)
             or bool(input_strings) or bool(output_strings)
             or any(x is not None and (x.dtype.name in WIDTH or x.dtype in (*SMALL, *WIDE, np.uint32, bfloat16))
                    for x in (*inputs.values(), *outputs.values())))

    def windows(values, dyn_map=None, str_map=None):
        if split:
            res = []
            for slot, value in enumerate(values.values()):
                if value is None:
                    continue
                cap = dyn_map[slot][1] if (dyn_map and slot in dyn_map) else value.size
                if str_map and slot in str_map:
                    str_cap = str_map[slot]
                    for start in range(0, cap * str_cap, lanes):
                        res.append([slot, start, min(lanes, cap * str_cap - start), 0])
                    for start in range(0, cap, lanes):
                        res.append([slot, start, min(lanes, cap - start), 1])
                else:
                    for start in range(0, cap, lanes):
                        for word in range(2 if value.dtype in WIDE else 1):
                            res.append([slot, start, min(lanes, cap - start), word])
            return res
        return [[slot, start, min(lanes, value.size - start)] for slot, value in enumerate(values.values())
                if value is not None for start in range(0, value.size, lanes)]

    def apply_extents(port_types, dyn_map, ordinal):
        for slot, (shape_spec, count) in sorted((dyn_map or {}).items()):
            extents = []
            if isinstance(shape_spec, tuple) and len(shape_spec) == 2 and shape_spec[0] == "unranked":
                max_rank = shape_spec[1]
                extents.append([-1, ordinal, ordinal + 1])
                ordinal += 2
                for axis in range(max_rank):
                    extents.append([axis, ordinal, ordinal + 1])
                    ordinal += 2
                port_types[slot].update(shape=[], capacity=count, extents=extents)
            else:
                for axis, size in enumerate(shape_spec):
                    if size == -1:
                        extents.append([axis, ordinal, ordinal + 1])
                        ordinal += 2
                port_types[slot].update(shape=list(shape_spec), capacity=count, extents=extents)

    in_payloads = windows(inputs, input_dynamic, input_strings)
    input_types = types(inputs, input_strings, input_roles)
    apply_extents(input_types, input_dynamic, len(in_payloads))

    out_payloads = windows(outputs, dynamic, output_strings)
    output_types = types(outputs, output_strings, output_roles)
    apply_extents(output_types, dynamic, len(out_payloads))

    version = 4 if (input_tree is not None or output_tree is not None) else 3 if (dynamic or input_dynamic) else 2 if split else 1
    result = dict(version=version, rank=0, lanes=lanes, input_types=input_types, output_types=output_types,
                  inputs=in_payloads, outputs=out_payloads)
    if input_tree is not None:
        result["input_tree"] = input_tree
    if output_tree is not None:
        result["output_tree"] = output_tree
    if state is not None:
        result["state"] = state
    return result


def compile_program(args, profile, mode, source, shapes=(), *, image_limit=0, sequence_capacity=None,
                    element_capacity=None, string_capacity=None, format_name="onnx", entry=None,
                    schedule_opts=None, opt_arg=None):
    import_flags = ["--format=" + format_name] + ([f"--entry={entry}"] if entry else [])
    root = invoke(args.driver, import_flags, source)
    target = "--tspc-machine=" + profile
    semantic = "--tsp-semantics"
    if shapes:
        semantic += "=bind=" + ";".join(f"{i}:" + "x".join(map(str, dims)) for i, dims in enumerate(shapes))
    flags = [target, semantic, "--tsp-structure"]
    if opt_arg is not None:
        flags.append(f"--tsp-optimize={opt_arg}")
    if mode == "selected":
        flags.append("--tsp-merge")
    sched_parts = []
    if mode == "mandatory" and (not schedule_opts or "mandatory-only=" not in schedule_opts):
        sched_parts.append("mandatory-only=true")
    if image_limit:
        sched_parts.append(f"image-limit={image_limit}")
    if schedule_opts:
        sched_parts.extend(schedule_opts.split())
    schedule = "--tsp-schedule" + ("=" + " ".join(sched_parts) if sched_parts else "")
    tile_opts = []
    if sequence_capacity is not None:
        tile_opts.append(f"sequence-capacity={sequence_capacity}")
    if element_capacity is not None:
        tile_opts.append(f"element-capacity={element_capacity}")
    if string_capacity is not None:
        tile_opts.append(f"string-capacity={string_capacity}")
    tile = "--tsp-tile" + ("=" + " ".join(tile_opts) if tile_opts else "")
    bc = invoke(args.opt, flags + ["--tsp-distribute", tile, schedule, "--emit-bytecode"], root)
    machine = json.loads((native_source_root(Path(__file__).resolve().parent) / "compiler/machines" / f"{profile}.json").read_text())
    asm = os.environ["OTS_ASM"]

    def run_sched():
        with tempfile.TemporaryDirectory(dir=iss.fast_temp_root(4 * 1024 * 1024 * 1024)) as work:
            text, meta = Path(work) / "run.ots", Path(work) / "run.json"
            invoke(args.sched, ["-", "--machine=" + profile, "-o", text, "--ots-asm", asm, "--manifest", meta], bc)
            return text.read_text(), json.loads(meta.read_text())

    def assemble_list(entries):
        if len(entries) <= 8:
            with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as folder:
                return [iss.assemble(entry["assembly"], asm, folder) for entry in entries]
        asm_workers = 2 if multiprocessing.current_process().name != "MainProcess" else 8
        chunk = (len(entries) + asm_workers - 1) // asm_workers
        batches = [entries[i:i + chunk] for i in range(0, len(entries), chunk)]

        def assemble_batch(batch):
            with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as folder:
                return [iss.assemble(entry["assembly"], asm, folder) for entry in batch]

        with ThreadPoolExecutor(max_workers=len(batches)) as pool:
            return [elf for group in pool.map(assemble_batch, batches) for elf in group]

    def assemble_artifact(assembly, manifest):
        if "launches" in manifest:
            return [
                assemble_list(launch["images"])
                if launch.get("format") == "opentsp.image-sequence.v1"
                else assemble_list([launch])[0]
                for launch in manifest["launches"]
            ]
        if "images" in manifest:
            return assemble_list(manifest["images"])
        return iss.assemble(assembly, asm)

    # A pool already uses every CPU. Two tools at once would only double the memory of a worker.
    if len(bc) > 262144 and multiprocessing.current_process().name == "MainProcess":
        with ThreadPoolExecutor(max_workers=1) as rt_pool:
            rt_future = rt_pool.submit(invoke, args.opt, [target, "--verify-roundtrip"], bc)
            assembly, manifest = run_sched()
            artifact = assemble_artifact(assembly, manifest)
            raw_physical = rt_future.result()
        del rt_future
        physical = raw_physical.decode()
        del raw_physical
    else:
        physical = invoke(args.opt, [target, "--verify-roundtrip"], bc).decode()
        assembly, manifest = run_sched()
        artifact = assemble_artifact(assembly, manifest)

    if "launches" in manifest:
        launches = manifest["launches"]
        dispatch = verify_stream(physical, assembly, machine, artifact, manifest)
        texts = [
            digest("".join(img["assembly"] for img in launch["images"]).encode())
            if launch.get("format") == "opentsp.image-sequence.v1"
            else digest(launch["assembly"].encode())
            for launch in launches
        ]
        elf_digests = [
            digest("".join(map(digest, item)).encode()) if isinstance(item, list) else digest(item)
            for item in artifact
        ]
        return artifact, manifest, dict(physical=digest(bc), dispatch=dispatch,
                                        launches=len(launches),
                                        assembly=digest("".join(texts).encode()),
                                        elf=digest("".join(elf_digests).encode()))
    if "images" in manifest:
        images = manifest["images"]
        dispatch = verify_images(physical, assembly, machine, artifact, manifest)
        texts = [digest(image["assembly"].encode()) for image in images]
        return artifact, manifest, dict(physical=digest(bc), dispatch=dispatch,
                                        assembly=digest("".join(texts).encode()),
                                        elf=digest("".join(map(digest, artifact)).encode()))
    dispatch = verify_image(physical, assembly, machine, artifact, manifest)
    return artifact, manifest, dict(physical=digest(bc), dispatch=dispatch,
                                    assembly=digest(assembly.encode()), elf=digest(artifact))


def execute(profile, elf, manifest, inputs, reference, required_status=None, codes=None, dynamic=None, *, comparator=None,
            output_tree=None, random_seed=None, input_tree=None, input_dynamic=None,
            input_extent_overrides=None, inactive_outputs=(), input_strings=None, output_strings=None,
            input_string_length_overrides=None, input_roles=None, output_roles=None, state=None, state_reads=None):
    lanes = PROFILES[profile]
    abi = signature(inputs, reference, lanes, dynamic,
                    input_dynamic=input_dynamic, input_tree=input_tree, output_tree=output_tree,
                    input_strings=input_strings, output_strings=output_strings,
                    input_roles=input_roles, output_roles=output_roles, state=state)
    in_extra = sum(2 * len(port.get("extents", [])) for port in abi["input_types"])
    extra = sum(2 * len(port.get("extents", [])) for port in abi["output_types"])
    if required_status is not None:
        abi["status"] = dict(result=len(abi["outputs"]) + extra, lane=0, dtype="i32",
                             codes=codes or {"success": 0, "index_out_of_range": 1})
    if random_seed is not None:
        abi["random_seed"] = dict(arg=len(abi["inputs"]) + in_extra, lane=0, dtype="i32")
    assert manifest["vector_abi"] == abi, (manifest["vector_abi"], abi)
    streamed = "launches" in manifest
    segmented = "images" in manifest
    in_vals = list(inputs.values())
    def to_utf8_bytes(s):
        return bytes(s) if isinstance(s, (bytes, bytearray, np.bytes_)) else str(s).encode("utf-8")

    str_in_bufs = {}
    for slot, str_cap in (input_strings or {}).items():
        arr = np.asarray(in_vals[slot], dtype=object)
        cap = input_dynamic[slot][1] if (input_dynamic and slot in input_dynamic) else arr.size
        byte_buf = np.zeros(cap * str_cap, dtype=np.int32)
        len_buf = np.zeros(cap, dtype=np.int32)
        ovr = (input_string_length_overrides or {}).get(slot)
        for idx, item in enumerate(arr.reshape(-1)):
            raw = to_utf8_bytes(item)
            n = min(len(raw), str_cap)
            if ovr is None:
                assert len(raw) <= str_cap, (slot, idx, len(raw), str_cap)
            if n:
                byte_buf[idx * str_cap : idx * str_cap + n] = np.frombuffer(raw[:n], dtype=np.uint8)
            len_buf[idx] = ovr[idx] if ovr is not None else len(raw)
        if ovr is not None:
            for idx in range(arr.size, len(ovr)):
                len_buf[idx] = ovr[idx]
        str_in_bufs[slot] = (byte_buf, len_buf)

    expected_args = len(abi["inputs"]) + in_extra + (1 if random_seed is not None else 0)
    arg_vectors = {}
    arg_logical_bytes = {}
    for i, binding in enumerate(abi["inputs"]):
        slot, start, valid = binding[:3]
        if slot in str_in_bufs:
            value = str_in_bufs[slot][binding[3]]
        else:
            value = in_vals[slot]
            if value.dtype.name in WIDTH:
                value = value.astype(np.int32) if value.dtype.name.startswith("int") else value.view(np.uint8)
            if value.dtype == bfloat16:
                value = value.view(np.uint16)
            if value.dtype in SMALL:
                value = value.astype(np.int32)
            elif value.dtype == np.uint32:
                value = value.view(np.int32)
            elif value.dtype in WIDE:
                value = np.ascontiguousarray(value).reshape(-1).view(np.int32).reshape(-1, 2)[:, binding[3]]
        data = np.full(lanes, -1000 - i, dtype=value.dtype)
        flat = np.ascontiguousarray(value).reshape(-1)
        if start < flat.size:
            part = flat[start:start + valid]
            data[:part.size] = part
            if part.size < valid:
                data[part.size:valid] = 0
        else:
            data[:valid] = 0
        arg_vectors[i] = data
        arg_logical_bytes[i] = int(valid * np.asarray(in_vals[slot]).dtype.itemsize) if slot not in str_in_bufs else int(valid * 4)

    overrides = input_extent_overrides or {}
    for slot, port in enumerate(abi["input_types"]):
        if not port.get("extents"):
            continue
        if slot in overrides:
            actual_rank, actual_dims = overrides[slot]
        else:
            arr = in_vals[slot]
            actual_rank, actual_dims = len(arr.shape), arr.shape
        for axis, lo_idx, hi_idx in port["extents"]:
            val = actual_rank if axis == -1 else (actual_dims[axis] if 0 <= axis < len(actual_dims) else 0)
            u64 = int(val) & 0xFFFFFFFFFFFFFFFF
            for word_idx, w_val in ((lo_idx, u64 & 0xFFFFFFFF), (hi_idx, u64 >> 32)):
                vec = np.full(lanes, -999, dtype=np.int32)
                vec[0] = np.uint32(w_val).view(np.int32)
                arg_vectors[word_idx] = vec
                arg_logical_bytes[word_idx] = 8
    if random_seed is not None:
        seed_idx = abi["random_seed"]["arg"]
        data = np.full(lanes, -999, dtype=np.int32)
        data[0] = np.uint32(random_seed).view(np.int32)
        arg_vectors[seed_idx] = data
        arg_logical_bytes[seed_idx] = 4

    total_res_slots = len(abi["outputs"]) + extra + (1 if required_status is not None else 0)
    if streamed:
        assert not state_reads, "streamed execution does not support mutable state reads"
        durations = []
        host_input_bytes = 0
        captured_results = [None] * total_res_slots
        captured_homes = [None] * total_res_slots
        for launch, launch_elf in zip(manifest["launches"], elf, strict=True):
            chip = iss.Machine(profile)
            arg_indices = launch["arg_indices"]
            if launch.get("demand_args"):
                assert launch.get("format") == "opentsp.image-sequence.v1" and launch["args"] == []
                local = [arg_vectors[g] for g in arg_indices]
                loaded = [arg for frame in launch["images"] for arg in frame["args"]]
                assert sorted(a["index"] for a in loaded) == list(range(len(local)))
                assert all(len(a["home"]["slices"]) == local[a["index"]].itemsize for a in loaded)
                host_input_bytes += sum(arg_logical_bytes[g] for g in arg_indices)
                outcomes = chip.run_images(launch_elf, launch, arg_vectors=local)
                assert all(int(o[1] if isinstance(o, tuple) else o) > 0 for o in outcomes)
                durations.append(sum(int(o[1] if isinstance(o, tuple) else o) for o in outcomes))
            elif launch.get("format") == "opentsp.image-sequence.v1":
                transfers = iss.image_transfers(launch, profile, len(launch_elf))
                for local_i, (global_i, l_arg) in enumerate(zip(arg_indices, launch["args"], strict=True)):
                    home = l_arg["home"]
                    data = arg_vectors[global_i]
                    assert l_arg["index"] == local_i and len(home["slices"]) == data.itemsize
                    chip.write_vec(home["slices"], home["addr"], data)
                    host_input_bytes += arg_logical_bytes[global_i]
                launch_cycles = 0
                for frame_elf, uploads in zip(launch_elf, transfers, strict=True):
                    for slot, addr, payload in uploads:
                        chip.write_words(slot, addr, payload)
                    outcome = chip.run(frame_elf)
                    if isinstance(outcome, tuple) and len(outcome) > 2:
                        assert not outcome[2], outcome
                    launch_cycles += int(outcome[1] if isinstance(outcome, tuple) else outcome)
                durations.append(launch_cycles)
            else:
                for entry in launch["text_words"]:
                    chip.write_words(entry["slice"], entry["addr"], bytes.fromhex(entry["hex"]))
                for item in launch["preload"]:
                    home = item["home"]
                    if item["kind"] == "const":
                        vector = np.frombuffer(bytes.fromhex(item["hex"]), DTYPES[home["dtype"]])
                        assert len(vector) == lanes
                        chip.write_vec(home["slices"], home["addr"], vector)
                    elif item["kind"] == "bytes":
                        for s, b_data in zip(home["slices"], item["planes"], strict=True):
                            chip.write_words(s, home["addr"], bytes.fromhex(b_data))
                    else:
                        assert item["kind"] == "arg", item
                for local_i, (global_i, l_arg) in enumerate(zip(arg_indices, launch["args"], strict=True)):
                    home = l_arg["home"]
                    data = arg_vectors[global_i]
                    assert l_arg["index"] == local_i and len(home["slices"]) == data.itemsize
                    chip.write_vec(home["slices"], home["addr"], data)
                    host_input_bytes += arg_logical_bytes[global_i]
                outcome = chip.run(launch_elf)
                if isinstance(outcome, tuple) and len(outcome) > 2:
                    assert not outcome[2], outcome
                durations.append(int(outcome[1] if isinstance(outcome, tuple) else outcome))
            for local_r, global_r in enumerate(launch["result_indices"]):
                r_home = launch["results"][local_r]
                raw_dtype = np.int32 if len(r_home["slices"]) == 4 else (np.uint16 if len(r_home["slices"]) == 2 else np.uint8)
                captured_results[global_r] = chip.read_vec(r_home["slices"], r_home["addr"], raw_dtype).tobytes()
                captured_homes[global_r] = r_home
        assert all(v is not None for v in captured_results)
        assert all(n > 0 for n in durations)
        cycles = sum(durations)
        results = captured_homes
    else:
        chip = iss.Machine(profile)
        demand_args = bool(segmented and manifest.get("demand_args"))
        if segmented:
            iss.image_transfers(manifest, profile, len(elf))
        for entry in (() if segmented else manifest["text_words"]):
            chip.write_words(entry["slice"], entry["addr"], bytes.fromhex(entry["hex"]))
        for item in (() if segmented else manifest["preload"]):
            home = item["home"]
            if item["kind"] == "const":
                vector = np.frombuffer(bytes.fromhex(item["hex"]), DTYPES[home["dtype"]])
                assert len(vector) == lanes
                chip.write_vec(home["slices"], home["addr"], vector)
            elif item["kind"] == "bytes":
                for s, data in zip(home["slices"], item["planes"], strict=True):
                    chip.write_words(s, home["addr"], bytes.fromhex(data))
            else:
                assert item["kind"] == "arg" and manifest["args"][item["index"]]["home"] == home, item
        if demand_args:
            assert not state_reads, "demand-loaded image sequence does not support mutable state reads"
            assert not manifest["args"], "demand-loaded image sequence should not pre-place all args at entry"
            host_input_bytes = sum(x.nbytes for x in inputs.values() if x is not None)
            outcomes = chip.run_images(elf, manifest, arg_vectors=arg_vectors)
        else:
            assert len(manifest["args"]) == expected_args, (len(manifest["args"]), expected_args)
            for i, arg in enumerate(manifest["args"]):
                home = arg["home"]
                data = arg_vectors[i]
                assert arg["index"] == i and len(home["slices"]) == data.itemsize
                chip.write_vec(home["slices"], home["addr"], data)
            host_input_bytes = sum(x.nbytes for x in inputs.values() if x is not None)
            outcomes = chip.run_images(elf, manifest) if segmented else [chip.run(elf)]
        durations = []
        for outcome in outcomes:
            if isinstance(outcome, tuple) and len(outcome) > 2:
                assert not outcome[2], outcome
            durations.append(int(outcome[1] if isinstance(outcome, tuple) else outcome))
        assert all(n > 0 for n in durations)
        cycles = sum(durations)
        results = manifest["results"]

    def read_result_slot(slot_idx, dtype):
        home = results[slot_idx]
        assert len(home["slices"]) == np.dtype(dtype).itemsize
        if streamed:
            return np.frombuffer(captured_results[slot_idx], dtype=dtype).copy()
        return chip.read_vec(home["slices"], home["addr"], dtype)

    status = None
    def verify_state_reads():
        for state_slot, expected_arr in (state_reads or {}).items():
            cap = input_dynamic[state_slot][1] if (input_dynamic and state_slot in input_dynamic) else expected_arr.size
            buf = np.empty(cap, expected_arr.dtype)
            for arg_idx, binding in enumerate(abi["inputs"]):
                if binding[0] != state_slot:
                    continue
                home = manifest["args"][arg_idx]["home"]
                start, valid = binding[1], binding[2]
                target = buf[start:start + valid]
                if target.dtype == bfloat16:
                    target = target.view(np.uint16)
                if target.dtype == np.uint32:
                    target = target.view(np.int32)
                elif target.dtype in WIDE:
                    target = target.view(np.int32).reshape(-1, 2)[:, binding[3]]
                dtype = np.int32 if target.dtype in SMALL else target.dtype
                assert len(home["slices"]) == np.dtype(dtype).itemsize
                target[:] = chip.read_vec(home["slices"], home["addr"], dtype)[:valid]
            actual_arr = buf[:expected_arr.size].reshape(expected_arr.shape)
            np.testing.assert_array_equal(actual_arr.reshape(-1).view(np.uint8),
                                          np.ascontiguousarray(expected_arr).reshape(-1).view(np.uint8),
                                          err_msg=f"committed state mismatch at slot {state_slot}")

    if required_status is not None:
        assert len(results) == len(abi["outputs"]) + extra + 1
        home = results[-1]
        assert home["dtype"] == "i32" and len(home["slices"]) == 4
        status = int(read_result_slot(len(results) - 1, np.int32)[0])
        assert status == required_status, ("terminal status", status, required_status)
        if status:
            verify_state_reads()
            return dict(status=status, cycles=cycles)
        results = results[:-1]
    verify_state_reads()
    inactive = set(inactive_outputs)
    ref_vals = list(reference.values())
    dimensions = []
    for slot, port in enumerate(abi["output_types"]):
        ext_list = port.get("extents", [])
        def read_word(i):
            h = results[i]
            assert h["dtype"] == "i32"
            return int(read_result_slot(i, np.uint32)[0])
        if any(axis == -1 for axis, _, _ in ext_list):
            rank_pair = next((lo, hi) for axis, lo, hi in ext_list if axis == -1)
            raw_rank = read_word(rank_pair[0]) + (read_word(rank_pair[1]) << 32)
            out_rank = raw_rank - (1 << 64) if raw_rank >= (1 << 63) else raw_rank
            dim_map = {axis: (lo, hi) for axis, lo, hi in ext_list if axis >= 0}
            sizes = []
            for axis in range(out_rank):
                lo, hi = dim_map[axis]
                raw_d = read_word(lo) + (read_word(hi) << 32)
                sizes.append(raw_d - (1 << 64) if raw_d >= (1 << 63) else raw_d)
        else:
            sizes = list(port["shape"])
            for axis, low, high in ext_list:
                sizes[axis] = read_word(low) + (read_word(high) << 32)
        if slot not in inactive:
            if ref_vals[slot] is None:
                assert port["dtype"] == "none" and sizes == [], ("none output shape", slot, port, sizes)
            else:
                assert tuple(sizes) == ref_vals[slot].shape, ("result shape", slot, sizes)
        dimensions.append(sizes)
    results = results[:len(abi["outputs"])]
    str_out_map = output_strings or {}
    actual = []
    for slot, (port, x) in enumerate(zip(abi["output_types"], reference.values(), strict=True)):
        if port["dtype"] == "none" or x is None:
            actual.append(None)
            continue
        cap = port.get("capacity", x.size)
        if slot in str_out_map:
            str_cap = str_out_map[slot]
            actual.append((np.empty(cap * str_cap, dtype=np.int32), np.empty(cap, dtype=np.int32)))
        else:
            actual.append(np.empty(cap, x.dtype))
    for out_idx, (binding, home) in enumerate(zip(abi["outputs"], results, strict=True)):
        slot, start, valid = binding[:3]
        if slot in str_out_map:
            assert len(home["slices"]) == 4
            data = read_result_slot(out_idx, np.int32)[:valid]
            actual[slot][binding[3]][start:start + valid] = data
            continue
        target = actual[slot][start:start + valid]
        if target.dtype.name in WIDTH:
            width = WIDTH[target.dtype.name]
            lo = -(1 << (width - 1)) if target.dtype.name.startswith("int") else 0
            assert len(home["slices"]) == 4
            data = read_result_slot(out_idx, np.int32)[:valid]
            assert np.all((data >= lo) & (data < lo + (1 << width))), "noncanonical compact word"
            target.view(np.uint8)[:] = data & ((1 << width) - 1)
            continue
        if target.dtype == bfloat16:
            target = target.view(np.uint16)
        if target.dtype == np.uint32:
            target = target.view(np.int32)
        elif target.dtype in WIDE:
            target = target.view(np.int32).reshape(-1, 2)[:, binding[3]]
        dtype = np.int32 if target.dtype in SMALL else target.dtype
        assert len(home["slices"]) == np.dtype(dtype).itemsize
        data = read_result_slot(out_idx, dtype)[:valid]
        if target.dtype == np.bool_:
            assert np.all((data == 0) | (data == 1)), data
        if target.dtype in SMALL:
            np.testing.assert_array_equal(data, data.astype(target.dtype).astype(np.int32),
                                          err_msg="noncanonical narrow word")
        target[:] = data
    observed = []
    for i, ((name, expected), data, required) in enumerate(zip(reference.items(), actual, ref_vals, strict=True)):
        if abi["output_types"][i]["dtype"] == "none":
            assert data is None and expected is None, (name, data, expected)
            observed.append(digest(b"none"))
            continue
        if i in str_out_map:
            str_cap = str_out_map[i]
            byte_buf, len_buf = data
            if i in inactive:
                assert not byte_buf.any() and not len_buf.any(), ("leaked inactive string slot", i)
                observed.append(digest(b""))
                continue
            exp_arr = np.asarray(expected, dtype=object)
            elem_count = exp_arr.size
            assert len_buf.size >= elem_count
            if len_buf.size > elem_count:
                assert not byte_buf[elem_count * str_cap:].any() and not len_buf[elem_count:].any(), "leaked inactive string payload"
            decoded = []
            for idx in range(elem_count):
                length = int(len_buf[idx])
                assert 0 <= length <= str_cap, ("string length out of bounds", i, idx, length, str_cap)
                row = byte_buf[idx * str_cap : (idx + 1) * str_cap]
                assert np.all((row >= 0) & (row <= 255)), ("noncanonical string byte", i, idx, row)
                if str_cap > length:
                    assert not np.any(row[length:]), ("leaked string tail bytes", i, idx, row[length:])
                decoded.append(bytes(row[:length].astype(np.uint8)))
            exp_bytes = [to_utf8_bytes(item) for item in exp_arr.reshape(-1)]
            if comparator is None:
                assert decoded == exp_bytes, (name, decoded, exp_bytes)
            else:
                comparator(name, np.asarray(decoded, dtype=object).reshape(exp_arr.shape), np.asarray(exp_bytes, dtype=object).reshape(exp_arr.shape))
            observed.append(digest(b"".join(len(b).to_bytes(4, "little") + b for b in decoded)))
            continue
        if i in inactive:
            assert not data.view(np.uint8).any(), ("leaked inactive slot", i)
            observed.append(digest(data[:0].tobytes()))
            continue
        assert data.size >= required.size
        if data.size > required.size:
            assert not data[required.size:].view(np.uint8).any(), "leaked inactive payload"
        trimmed = data[:required.size]
        if comparator is None:
            np.testing.assert_array_equal(trimmed.view(np.uint8), np.frombuffer(expected.tobytes(order='C'), np.uint8), err_msg=name)
        else:
            comparator(name, trimmed.reshape(expected.shape), expected)
        observed.append(digest(trimmed.tobytes()))
    return dict(abi=abi, dimensions=dimensions, status=status, image_cycles=durations,
                args=manifest.get("args", manifest["launches"][0]["args"] if streamed else []),
                results=manifest.get("results", manifest["launches"][-1]["results"] if streamed else []),
                cycles=cycles, host_input_bytes=host_input_bytes, observed=observed)


def run(population, expected_ids, challenges=None, *, bind=False, codes=None, varying=None, sequence_capacity=None):
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    def compare(case):
        name, graph, feeds = case
        runs = []
        source = graph.SerializeToString(deterministic=True)
        outputs = ReferenceEvaluator(graph).run(None, feeds)
        expected = {v.name: np.asarray(y) for v, y in zip(graph.graph.output, outputs, strict=True)}
        for profile in PROFILES:
            for mode in ("mandatory", "selected"):
                row = dict(id=f"{name}/{profile}/{mode}", source=digest(source),
                           feeds=[digest(x.tobytes()) for x in feeds.values()],
                           expected=[digest(x.tobytes()) for x in expected.values()])
                try:
                    shapes = [value.shape for value in feeds.values()] if bind else []
                    bound = sequence_capacity(name) if sequence_capacity else None
                    elf, manifest, compilation = compile_program(args, profile, mode, source, shapes, sequence_capacity=bound)
                    row.update(compilation)
                    status = 0 if challenges is not None else None
                    dynamic = varying(name, feeds) if varying else None
                    table = codes(name) if callable(codes) else codes
                    row.update(execute(profile, elf, manifest, feeds, expected, status, table, dynamic))
                    if challenges is not None:
                        row["replays"] = []
                        for label, alt, code in challenges(name, graph, feeds):
                            wanted = expected
                            if code == 0:
                                values = ReferenceEvaluator(graph).run(None, alt)
                                wanted = dict(zip(expected, map(np.asarray, values), strict=True))
                            replay = execute(profile, elf, manifest, alt, wanted, code, table, dynamic)
                            row["replays"].append(dict(label=label, required=code, status=replay["status"],
                                                       feeds=[digest(x.tobytes()) for x in alt.values()],
                                                       outputs=replay.get("observed"), dimensions=replay.get("dimensions"), cycles=replay["cycles"]))
                    assert row["expected"] == row["observed"]
                except (AssertionError, RuntimeError) as e:
                    row["failure"] = str(e)[:700]
                runs.append(row)
        return runs

    with ThreadPoolExecutor(max_workers=6) as pool:
        runs = [row for rows in pool.map(compare, population) for row in rows]
    failed = [row for row in runs if "failure" in row]
    tools = [args.driver, args.opt, args.sched, Path(os.environ["OTS_ASM"]), Path(iss.load_binding().__file__)]
    report = dict(runs=runs, tools={path.name: digest(path.read_bytes()) for path in tools})
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    ids = {f"{name}/{p}/{m}" for name in expected_ids for p in PROFILES for m in ("mandatory", "selected")}
    assert len(runs) == len(ids) and {r["id"] for r in runs} == ids
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])


if __name__ == "__main__":
    run(cases(), {f"fanout/{dtype}/{n}" for dtype in ("float16", "float32", "int32") for n in (1, 321)})
