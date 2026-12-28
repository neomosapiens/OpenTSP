"""Version 2 serial execution. This module has no frontend or compiler dependency."""

import base64
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import _native_abi, iss
from .driver import run_cycles, validate_cycle_limit
from .faults import DeviceFault


@dataclass(frozen=True)
class Execution:
    outputs: dict
    cycles: int
    per_chip: tuple
    receives: tuple
    # Program images that this call wrote into the device. `cycles` has only the time in which the chips run.
    image_loads: int = 0
    image_load_bytes: int = 0


def resident_state(record):
    """The (input, output) pairs whose values stay on the device between calls."""
    config = record.get("config") or {}
    return tuple(map(tuple, config.get("state", ()))) if config.get("policy") == "device-resident" else ()


def prepare(signature, feed, *, vector_abi=None, hidden=None, input_aliases=None):
    if vector_abi is not None:
        if input_aliases:
            if not isinstance(feed, dict):
                raise ValueError("inputs must be a dictionary")
            src_to_pub = dict(input_aliases)
            pub_to_src = {v: k for k, v in src_to_pub.items()}
            if len(pub_to_src) != len(src_to_pub):
                raise ValueError("non-bijective input_aliases")
            remapped = {}
            for k, v in feed.items():
                if k in pub_to_src:
                    remapped[pub_to_src[k]] = v
                elif k in src_to_pub:
                    raise ValueError(f"input {k!r} must use its public alias {src_to_pub[k]!r}")
                else:
                    remapped[k] = v
            feed = remapped
        return _native_abi.validate_feeds(vector_abi, feed, hidden=hidden)
    if set(feed) != {v["name"] for v in signature}:
        raise ValueError("input names differ from deployment")
    args = {}
    for item in signature:
        v = feed[item["name"]]
        if (
            not isinstance(v, np.ndarray)
            or v.shape != tuple(item["shape"])
            or v.dtype != np.dtype(item["dtype"])
        ):
            raise ValueError(f"invalid input {item['name']}")
        args[item["name"]] = v.copy(order="C").reshape(-1)
    return args


def _lane(p, inputs, dt):
    if "input" not in p:
        return np.frombuffer(bytes.fromhex(p["literal"]), dt)[0]
    data = inputs[p["input"]]
    if "word" in p:
        return data.view("<i4")[2 * p["start"] + p["word"]]
    return data[p["start"]]


def _pack(block, width, dtype, repeat):
    values = np.asarray(block, dtype=dtype)
    if repeat:
        return np.full(width, values.item(), dtype)
    if values.size == width:
        return values
    row = np.zeros(width, dtype)
    row[: len(values)] = values
    return row


class Static:
    def __init__(self, record, device, *, load_hook=None):
        from .runtime import Runtime

        self.record = record
        self.device = device
        self.width = record["layout"]["width"]
        self._is_native = "vector_abi" in record and record["route"] == "static"
        self.started = False
        if self._is_native:
            self.manifest = (
                record["system"] if record.get("system") is not None else record["native_manifest"]
            )
            self.abi = record["vector_abi"]
            self.embedded_weights = (
                _native_abi.decode_embedded_weights(record) if record.get("weights") else {}
            )
            self.output_names = [v["name"] for v in record["outputs"]]
            self.resident = resident_state(record)
            self.images = tuple(base64.b64decode(x, validate=True) for x in record["objects"])
            self._current_image = 0
            if "chips" in self.manifest:
                self._native_mode = "system"
                for c, (img, chip_meta) in enumerate(
                    zip(self.images, self.manifest["chip"], strict=True)
                ):
                    device.load_object(c, img)
                    if load_hook is not None:
                        load_hook(f"load_chip{c}")
                    self._preload_items(c, chip_meta["text_words"], chip_meta["preload"])
            elif self.manifest.get("format") == "opentsp.image-sequence.v1":
                self._native_mode = "image_sequence"
                self._transfers = iss.image_transfers(
                    self.manifest, record["profile"], len(self.images)
                )
                device.load_object(0, self.images[0])
                if load_hook is not None:
                    load_hook("load_chip0")
            elif (
                self.manifest.get("format") == "opentsp.stream-sequence.v1"
                or "launches" in self.manifest
            ):
                self._native_mode = "stream_sequence"
                self._stream_transfers = []
                obj_cursor = 0
                for launch in self.manifest["launches"]:
                    if launch.get("format") == "opentsp.image-sequence.v1":
                        n_frames = len(launch["images"])
                        transfers = iss.image_transfers(launch, record["profile"], n_frames)
                        self._stream_transfers.append(
                            (self.images[obj_cursor : obj_cursor + n_frames], transfers)
                        )
                        obj_cursor += n_frames
                    else:
                        self._stream_transfers.append(((self.images[obj_cursor],), None))
                        obj_cursor += 1
                if obj_cursor != len(self.images):
                    raise ValueError("stream frame object count mismatch")
                self._current_image = (0, 0)
                device.load_object(0, self.images[0])
                if load_hook is not None:
                    load_hook("load_chip0")
            else:
                self._native_mode = "single"
                device.load_object(0, self.images[0])
                if load_hook is not None:
                    load_hook("load_chip0")
                self._preload_items(0, self.manifest["text_words"], self.manifest["preload"])
            return
        if "launches" in record:
            self.frames = {}
            return
        self.images = tuple(base64.b64decode(x, validate=True) for x in record["objects"])
        if record["route"] == "reference":
            for c, img in enumerate(self.images):
                device.load_object(c, img)
                if load_hook is not None:
                    load_hook(f"load_chip{c}")
        else:
            self.program = Runtime(record["system"], {}, None, objects=self.images, device=device, load_hook=load_hook)

    def _preload_items(self, chip, text_words, preload):
        for entry in text_words:
            self.device.write_words(chip, entry["slice"], entry["addr"], bytes.fromhex(entry["hex"]))
        for item in preload:
            home = item["home"]
            slices = home["slices"]
            addr = home["addr"]
            if item["kind"] == "const":
                data = bytes.fromhex(item["hex"])
                stride = len(slices)
                if len(data) != self.width * stride:
                    raise ValueError(f"invalid preload const size {len(data)}")
                for k, s in enumerate(slices):
                    self.device.write_words(chip, s, addr, data[k::stride])
            elif item["kind"] == "bytes":
                for s, plane_hex in zip(slices, item["planes"], strict=True):
                    self.device.write_words(chip, s, addr, bytes.fromhex(plane_hex))
            elif item["kind"] == "arg":
                continue
            else:
                raise ValueError(f"unsupported preload item kind {item['kind']!r}")

    def _write_vec(self, chip, home, vec):
        raw = np.ascontiguousarray(vec).view(np.uint8)
        slices = home["slices"]
        n_slices = len(slices)
        if raw.nbytes != self.width * n_slices:
            raise ValueError(f"argument vector size {raw.nbytes} != {self.width * n_slices}")
        mat = raw.reshape(self.width, n_slices)
        for k, s in enumerate(slices):
            self.device.write_words(chip, s, home["addr"], bytes(mat[:, k]))

    def _read_vec(self, chip, home, dtype):
        dt = np.dtype(dtype)
        slices = home["slices"]
        if len(slices) != dt.itemsize:
            raise RuntimeError(f"result slice width {len(slices)} != {dt.itemsize}")
        return iss.from_planes([self.device.read_words(chip, s, home["addr"], 1) for s in slices], dt)

    def _default_cycle_limit(self):
        table = self.manifest.get("timing_table", {}) if "chips" in self.manifest else self.manifest
        ends = [table.get("schedule_end"), table.get("run_cycles"), table.get("last")]
        for chip in self.manifest.get("chip", []):
            ends.append(chip.get("last"))
        return max(
            [50_000_000]
            + [
                2 * validate_cycle_limit(e) + 1024
                for e in ends
                if isinstance(e, int) and not isinstance(e, bool)
            ]
        )

    def _invoke_native(self, inputs, *, step_hook=None, max_cycles=None, check_status=True):
        arg_vectors = _native_abi.encode_inputs(
            self.abi, inputs, embedded_weights=self.embedded_weights, resident={src for src, _ in self.resident}
        )

        def write_args(chip, entries):
            for arg in entries:
                if arg["index"] in arg_vectors:  # state is already in place
                    self._write_vec(chip, arg["home"], arg_vectors[arg["index"]])

        limit = self._default_cycle_limit() if max_cycles is None else validate_cycle_limit(max_cycles)
        device = self.device
        observed = ()
        loads = load_bytes = 0
        if self._native_mode == "system":
            if self.started:
                device.restart()
            self.started = True
            for c, chip_meta in enumerate(self.manifest["chip"]):
                write_args(c, chip_meta.get("args", []))
                if step_hook is not None:
                    step_hook(f"input{c}")
            count = len(self.manifest["chip"])
            if count > 1:
                device.observe_link_receives()
            end = device.run(max_cycles=limit)
            if end.get("reason") != "done":
                if step_hook is not None:
                    step_hook("partial")
                raise RuntimeError(f"native system stopped: {end}")
            if count > 1:
                observed = tuple(
                    (c, t, p) for c in range(count) for t, p in device.drain_link_receives(c)
                )
                if Counter(map(tuple, self.record["receives"])) != Counter(observed):
                    raise RuntimeError("C2C receive mismatch")
            per_chip = tuple(device.cycles(c) for c in range(count))
            cycles = run_cycles(device, count)
            if min(per_chip) <= 0 or cycles < self.manifest["timing_table"]["schedule_end"]:
                raise RuntimeError("incomplete device execution")
            if step_hook is not None:
                step_hook("written")

            def read_slot(slot_idx, dtype):
                entry = self.manifest["results"][slot_idx]
                chip = entry["chip"] if "home" in entry else 0
                home = entry["home"] if "home" in entry else entry
                return self._read_vec(chip, home, dtype)

        elif self._native_mode == "image_sequence":
            demand_args = bool(self.manifest.get("demand_args", False))
            if self.started:
                device.restart()
                device.replace_objects([self.images[0]])
                self._current_image = 0
                loads, load_bytes = 1, len(self.images[0])
            if not demand_args:
                write_args(0, self.manifest["args"])
            cycles = 0
            for idx, (img, uploads, frame) in enumerate(
                zip(self.images, self._transfers, self.manifest["images"], strict=True)
            ):
                if idx > 0 or self._current_image != idx:
                    device.replace_objects([img])
                    self._current_image = idx
                    loads, load_bytes = loads + 1, load_bytes + len(img)
                for slot, addr, payload in uploads:
                    device.write_words(0, slot, addr, payload)
                    load_bytes += len(payload)
                if demand_args:
                    for arg in frame["args"]:
                        self._write_vec(0, arg["home"], arg_vectors[arg["index"]])
                if idx == 0 and step_hook is not None:
                    step_hook("input0")
                end = device.run(max_cycles=limit)
                self.started = True
                if end.get("reason") != "done":
                    if step_hook is not None:
                        step_hook("partial")
                    raise RuntimeError(f"native image {idx} stopped: {end}")
                cycles += run_cycles(device, 1)
            per_chip = (cycles,)
            if step_hook is not None:
                step_hook("written")

            def read_slot(slot_idx, dtype):
                home = self.manifest["results"][slot_idx]
                return self._read_vec(0, home, dtype)

        elif self._native_mode == "stream_sequence":
            launches = self.manifest["launches"]
            total_res_slots = (
                len(self.abi["outputs"])
                + sum(2 * len(p.get("extents", [])) for p in self.abi["output_types"])
                + (1 if "status" in self.abi else 0)
            )
            captured = [None] * total_res_slots
            cycles = 0
            for idx, (launch, (launch_imgs, transfers)) in enumerate(
                zip(launches, self._stream_transfers, strict=True)
            ):
                if transfers is not None:
                    if self.started:
                        device.restart()
                    if self.started or self._current_image != (idx, 0):
                        device.replace_objects([launch_imgs[0]])
                        self._current_image = (idx, 0)
                        loads, load_bytes = loads + 1, load_bytes + len(launch_imgs[0])
                    if not launch.get("demand_args"):
                        for local_i, (global_i, l_arg) in enumerate(
                            zip(launch["arg_indices"], launch["args"], strict=True)
                        ):
                            if l_arg["index"] != local_i:
                                raise RuntimeError("launch arg index mismatch")
                            self._write_vec(0, l_arg["home"], arg_vectors[global_i])
                    for f_idx, (frame_img, uploads, frame) in enumerate(
                        zip(launch_imgs, transfers, launch["images"], strict=True)
                    ):
                        if f_idx > 0:
                            device.replace_objects([frame_img])
                            self._current_image = (idx, f_idx)
                            loads, load_bytes = loads + 1, load_bytes + len(frame_img)
                        for slot, addr, payload in uploads:
                            device.write_words(0, slot, addr, payload)
                            load_bytes += len(payload)
                        if launch.get("demand_args"):
                            for arg in frame["args"]:
                                source = launch["arg_indices"][arg["index"]]
                                self._write_vec(0, arg["home"], arg_vectors[source])
                        if idx == 0 and f_idx == 0 and step_hook is not None:
                            step_hook("input0")
                        end = device.run(max_cycles=limit)
                        self.started = True
                        if end.get("reason") != "done":
                            if step_hook is not None:
                                step_hook("partial")
                            raise RuntimeError(f"native launch {idx} image {f_idx} stopped: {end}")
                        cycles += run_cycles(device, 1)
                else:
                    img = launch_imgs[0]
                    if self.started:
                        device.restart()
                    if self.started or self._current_image != (idx, 0):
                        device.replace_objects([img])
                        self._current_image = (idx, 0)
                        loads, load_bytes = loads + 1, load_bytes + len(img)
                    self._preload_items(0, launch["text_words"], launch["preload"])
                    load_bytes += sum(
                        len(item.get("hex", "")) // 2
                        for item in (*launch["text_words"], *launch["preload"])
                    )
                    for local_i, (global_i, l_arg) in enumerate(
                        zip(launch["arg_indices"], launch["args"], strict=True)
                    ):
                        if l_arg["index"] != local_i:
                            raise RuntimeError("launch arg index mismatch")
                        self._write_vec(0, l_arg["home"], arg_vectors[global_i])
                    if idx == 0 and step_hook is not None:
                        step_hook("input0")
                    end = device.run(max_cycles=limit)
                    self.started = True
                    if end.get("reason") != "done":
                        if step_hook is not None:
                            step_hook("partial")
                        raise RuntimeError(f"native launch {idx} stopped: {end}")
                    cycles += run_cycles(device, 1)
                for local_r, global_r in enumerate(launch["result_indices"]):
                    r_home = launch["results"][local_r]
                    raw_dt = (
                        np.int32
                        if len(r_home["slices"]) == 4
                        else (np.uint16 if len(r_home["slices"]) == 2 else np.uint8)
                    )
                    captured[global_r] = self._read_vec(0, r_home, raw_dt).tobytes()
            per_chip = (cycles,)
            if step_hook is not None:
                step_hook("written")

            def read_slot(slot_idx, dtype):
                return np.frombuffer(captured[slot_idx], dtype=dtype).copy()

        else:
            if self.started:
                device.restart()
            self.started = True
            write_args(0, self.manifest["args"])
            if step_hook is not None:
                step_hook("input0")
            end = device.run(max_cycles=limit)
            if end.get("reason") != "done":
                if step_hook is not None:
                    step_hook("partial")
                raise RuntimeError(f"native execution stopped: {end}")
            cycles = run_cycles(device, 1)
            per_chip = (cycles,)
            if step_hook is not None:
                step_hook("written")

            def read_slot(slot_idx, dtype):
                home = self.manifest["results"][slot_idx]
                return self._read_vec(0, home, dtype)

        if check_status and self.record.get("cycles") not in (None, cycles):
            raise RuntimeError("calibrated cycle mismatch")
        outputs, _ = _native_abi.decode_outputs(
            self.abi, read_slot, output_names=self.output_names, check_status=check_status,
        )
        for _, name in self.resident:
            outputs.pop(name, None)
        return Execution(outputs, cycles, per_chip, observed, loads, load_bytes)

    def close(self):
        frames = getattr(self, "frames", None)
        if frames:
            for frame in frames.values():
                frame.close()
            frames.clear()
        program = getattr(self, "program", None)
        if program is not None:
            program.sys = None
            self.program = None
        dev, self.device = self.device, None
        close = getattr(dev, "close", None)
        if close is not None:
            close()

    def rebind_device(self, device):
        """Point subsequent runtime issuing through a freshly armed fenced view."""
        self.device = device
        if hasattr(self, "program") and self.program is not None:
            self.program.sys = device
        if hasattr(self, "frames"):
            for frame in self.frames.values():
                frame.device.actual = device

    def initialize(self, values, *, load_hook=None):
        if self._is_native:
            vectors = _native_abi.encode_inputs(
                self.abi, values, resident={src for src, _ in self.resident}, initialize=True
            )
            chips = self.manifest["chip"] if self._native_mode == "system" else [self.manifest]
            for c, chip in enumerate(chips):
                for arg in chip.get("args", []):
                    if arg["index"] in vectors:
                        self._write_vec(c, arg["home"], vectors[arg["index"]])
            if load_hook is not None:
                load_hook("initialized")
            return
        layout = self.record["layout"]
        data = values[layout["resident"]].reshape(-1)
        self._write_rows(layout["state_quad"], data)
        if load_hook is not None:
            load_hook("initialized")

    def _write_rows(self, q, data):
        for i in range(self.record["layout"]["vectors"]):
            block = _pack(
                data[i * self.width : (i + 1) * self.width], self.width, np.float32, False
            )
            for j, plane in enumerate(iss.planes(block)):
                self.device.write_words(0, 4 * q + j, 4 + i, plane)

    def _resident(self, inputs, *, step_hook=None, max_cycles=None):
        if self.started:
            self.device.restart()
        self.started = True
        r = self.record
        for q, port in enumerate(r["inputs"]):
            if port["name"] in inputs:
                self._write_rows(q, inputs[port["name"]])
        if step_hook is not None:
            step_hook("input0")
        limit = 50000000 if max_cycles is None else max_cycles
        end = self.device.run(max_cycles=limit)
        if end["reason"] != "done":
            if step_hook is not None:
                step_hook("partial")
            raise RuntimeError(f"resident stopped: {end}")
        cycles = run_cycles(self.device, 1)

        n = r["layout"]["vectors"]
        outputs = {}
        for j, spec in enumerate(r["outputs"][:-1]):
            rows = [self._row(4 + j * n + i) for i in range(n)]
            outputs[spec["name"]] = np.concatenate(rows)[: math.prod(spec["shape"])].reshape(
                spec["shape"]
            )
        if step_hook is not None:
            step_hook("written")
        return Execution(outputs, cycles, (cycles,), ())

    def _row(self, address):
        quad = len(self.record["inputs"])
        return iss.from_planes(
            [self.device.read_words(0, 4 * quad + j, address, 1) for j in range(4)], np.float32
        )

    def reference(self, inputs):
        if "resident" in self.record["layout"]:
            return self._resident(inputs)
        device = self.device
        r = self.record
        outputs = {spec["name"]: np.empty(spec["shape"], np.float32) for spec in r["outputs"]}
        cycles = 0
        for i in range(r["layout"]["vectors"]):
            if self.started:
                device.restart()
            self.started = True
            start = i * self.width
            for q, port in enumerate(r["inputs"]):
                v = inputs[port["name"]][start : start + self.width]
                for j, block in enumerate(iss.planes(_pack(v, self.width, np.float32, False))):
                    device.write_words(0, 4 * q + j, 4, block)
            end = device.run(max_cycles=50000000)
            if end["reason"] != "done":
                raise RuntimeError(f"reference stopped: {end}")
            cycles += run_cycles(device, 1)
            for j, result in enumerate(outputs.values()):
                result.reshape(-1)[start : start + self.width] = self._row(4 + j)[
                    : result.size - start
                ]
        return Execution(outputs, cycles, (cycles,), ())

    def _stream(self, inputs):
        from ._graph_runtime import _ImageDevice

        r = self.record
        outputs = {v["name"]: np.empty(math.prod(v["shape"]), v["dtype"]) for v in r["outputs"]}
        for k, a in outputs.items():
            if a.dtype == np.int64:
                outputs[k] = a.view("<i4")
        consumed = dict.fromkeys(outputs, 0)
        cycles = 0
        for op in r["launches"]:
            name, key = op["output"], op["image"]
            lengths = op["lengths"]
            start = op["offset"]
            if start != consumed[name] or min(lengths) <= 0 or max(lengths) > self.width:
                raise RuntimeError("inconsistent output interval")
            spec = dict(name=name, dtype=outputs[name].dtype.name, shape=[sum(lengths)])
            layout = dict(
                lengths=[lengths],
                counts=[len(lengths)],
                packed=True,
                width=self.width,
                ports=op["ports"],
            )
            if key not in self.frames:
                image = r["objects"][0][key]
                view = _ImageDevice(self.device)
                frame = Static(
                    dict(image, layout=layout, outputs=[spec], route="static", receives=[]), view
                )
                view.freeze(1)
                self.frames[key] = frame
            frame = self.frames[key]
            frame.device.activate()
            frame.program.started = False
            frame.record.update(layout=layout, outputs=[spec])
            result = frame.invoke(inputs)
            if result.cycles != frame.record["cycles"]:
                raise RuntimeError("unexpected frame duration")
            cycles += result.cycles
            consumed[name] += sum(lengths)
            outputs[name][start : consumed[name]] = result.outputs[name]
        if any(consumed[k] != v.size for k, v in outputs.items()):
            raise RuntimeError("missing output interval")
        return Execution(
            {
                v["name"]: outputs[v["name"]].view(v["dtype"]).reshape(v["shape"])
                for v in r["outputs"]
            },
            cycles,
            (cycles,),
            (),
        )

    def invoke(self, inputs, *, step_hook=None, max_cycles=None, check_status=True):
        if self._is_native:
            return self._invoke_native(
                inputs, step_hook=step_hook, max_cycles=max_cycles, check_status=check_status
            )
        if "launches" in self.record:
            return self._stream(inputs)
        if self.record["route"] == "reference":
            return self.reference(inputs) if "resident" not in self.record["layout"] else self._resident(
                inputs, step_hook=step_hook, max_cycles=max_cycles
            )
        layout = self.record["layout"]
        device = self.device
        args = []
        for port in layout["ports"]:
            dt = {"i32": np.int32, "f32": np.float32, "f16": np.float16}[port["dtype"]]
            if "lanes" in port:
                values = np.array([_lane(p, inputs, dt) for p in port["lanes"]], dtype=dt)
            elif "input" in port:
                start = port["start"]
                values = inputs[port["input"]][start : start + port["count"]]
            else:
                values = np.frombuffer(bytes.fromhex(port["literal"]), dt)
            args.append(_pack(values, self.width, dt, not layout["packed"]))
        # Runtime.step normally calls restart. Observe receives only after
        # restart since the ISS clears the capture on that transition.
        if self.program.started:
            device.restart()
            self.program.started = False
        count = len(self.images)
        if count > 1:
            device.observe_link_receives()
        values, cycles = self.program.step(args, [None], max_cycles=max_cycles, step_hook=step_hook)
        observed = (
            tuple((c, t, p) for c in range(count) for t, p in device.drain_link_receives(c))
            if count > 1
            else ()
        )
        expected = Counter(map(tuple, self.record["receives"]))
        if expected != Counter(observed):
            raise RuntimeError("C2C receive mismatch")
        per_chip = tuple(device.cycles(c) for c in range(count))
        if min(per_chip) <= 0 or cycles < self.record["system"]["timing_table"]["schedule_end"]:
            raise RuntimeError("incomplete device execution")
        outputs = {}
        cursor = 0
        for spec, n in zip(self.record["outputs"], layout["counts"], strict=True):
            parts = values[cursor : cursor + n]
            cursor += n
            if layout.get("lengths") is not None:
                sizes = layout["lengths"][len(outputs)]
                parts = [p[:size] for p, size in zip(parts, sizes, strict=True)]
            flat = np.concatenate(parts)
            if spec["dtype"] == "int64" and "selection_bound" in layout:
                if np.any(flat < 0) or np.any(flat >= layout["selection_bound"]):
                    raise RuntimeError("selection out of range")
            elif spec["dtype"] == "int64":
                flat = flat.astype("<i4", copy=False).view("<i8")
            raw = flat[: math.prod(spec["shape"])]
            if spec["dtype"] == "bool" and not np.all((raw == 0) | (raw == 1)):
                raise RuntimeError("invalid Boolean encoding")
            outputs[spec["name"]] = raw.astype(spec["dtype"], copy=False).reshape(spec["shape"])
        if cursor != len(values):
            raise RuntimeError("result count")
        return Execution(outputs, cycles, per_chip, observed)


def zeros(record):
    if "vector_abi" in record:
        return _native_abi.zeros_feeds(
            record["vector_abi"], hidden={src for src, _ in resident_state(record)}
        )
    return {v["name"]: np.zeros(v["shape"], v["dtype"]) for v in record["inputs"]}


def zero_call(engine):
    """Prepare a call with zeros, which measures the cycles of the program. State on the device gets zeros too."""
    record = engine.record
    abi, pairs = record.get("vector_abi"), resident_state(record)
    if abi is not None and pairs:
        engine.initialize(_native_abi.zeros_feeds(abi))
    return prepare(record["inputs"], zeros(record), vector_abi=abi, hidden={src for src, _ in pairs})


def checked_run(engine, prepared, *, step_hook=None, max_cycles=None, check_status=True):
    try:
        kwargs = {}
        if step_hook is not None:
            kwargs["step_hook"] = step_hook
        if max_cycles is not None:
            kwargs["max_cycles"] = max_cycles
        if getattr(engine, "_is_native", False):
            kwargs["check_status"] = check_status
        result = engine.invoke(prepared, **kwargs)
        if result.cycles != engine.record["cycles"]:
            raise RuntimeError("calibrated cycle mismatch")
        return result
    except DeviceFault:
        raise
    except Exception as exc:
        raise DeviceFault(
            "EXECUTION_FAILED",
            str(exc),
            scope="allocation",
            recoverable=False,
            pre_side_effect=False,
        ) from exc
