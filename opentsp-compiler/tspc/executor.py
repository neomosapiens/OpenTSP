"""Persistent execution of engine-neutral physical step batches."""

from collections.abc import Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from uuid import uuid4

import numpy as np

from tspc import handoff, machine, runtime, step_args
from tspc.runtime_authority import PageLeaseTable
from tspc.faults import DeviceFault, TimingMismatchFault


@dataclass(frozen=True)
class StepBatch:
    inputs: dict[str, np.ndarray]
    slot_mapping: np.ndarray
    page_table: np.ndarray
    visible_lens: np.ndarray
    cu_seqlens_q: np.ndarray
    state_slot_ids: np.ndarray
    logits_rows: np.ndarray
    extra_args: dict[str, np.ndarray] = field(default_factory=dict)
    row_placement: np.ndarray | None = None


@dataclass(frozen=True)
class StepResult:
    outputs: np.ndarray | tuple[np.ndarray, np.ndarray]
    cycles: int
    variant: str


@dataclass(frozen=True)
class TensorResult:
    outputs: dict[str, np.ndarray]
    cycles: int


@dataclass(frozen=True)
class StateKindSpec:
    stage_id: int
    tensor_name: str
    granularity: str
    shape: tuple[int, ...]
    dtype: str
    tokens_per_entry: int


@dataclass(frozen=True)
class RuntimeCapabilities:
    contract_version: tuple[int, int]
    profile: str
    model_name: str
    vocab_size: int
    layers: int
    executes: tuple[str, ...]
    input_mode: str
    output_mode: str
    top_k: int
    dp_replicas: int
    page_size: int
    total_pages: int
    max_context: int
    state_slots: int
    state_specs: tuple[StateKindSpec, ...]
    shape_grid: dict
    timing_table: dict
    fault_classes: tuple[str, ...]
    features: frozenset[str]


def _index(value):
    """Physical selectors are integer scalars. Python bool aliases 0 and 1."""
    return type(value) is int or isinstance(value, np.integer)


def _request_fault(code, message):
    return DeviceFault(code, message, scope="request", recoverable=True, pre_side_effect=True)


def _validate(condition, message, code="INVALID_STEP_BATCH"):
    if not condition:
        raise _request_fault(code, message)


def _array(value, ndim):
    return isinstance(value, np.ndarray) and value.ndim == ndim and value.dtype == np.int32


class StagedExecutor:
    """Run preloaded stages in host-mediated order without reassembling their binaries."""

    def __init__(self, data, stages):
        self.data = data
        self.stages = sorted(stages, key=lambda item: item.stage["stage_id"])
        rank = self.stages[0].stage["dp_rank"]
        self.boundaries = {}
        for edge in data["boundaries"]:
            if edge["dp_rank"] == rank:
                key = (edge["dst_stage"], edge["in_key"])
                self.boundaries[key] = (edge["src_stage"], edge["out_key"])
        self.rows = data["rows"]
        self.run_cycles = sum(stage.run_cycles for stage in self.stages)
        self.failed = False

    def prepare_wave(self, args, visible, slots):
        """Resolve host arguments before any launch. Boundary inputs get shape-correct placeholders."""
        prepared = []
        for loaded in self.stages:
            stage = loaded.stage
            sid = stage["stage_id"]
            vl = loaded.runtime.machine.vlanes
            values = {}
            forwarded = {}
            used = {desc[0] for desc in loaded.arg_listing}
            for key, (name, shape, dtype, role) in zip(stage["stage_io"]["in_keys"], loaded.template.arg_specs):
                if role != "runtime" or name not in used:
                    continue
                edge = self.boundaries.get((sid, key))
                if edge is not None:
                    values[name] = np.zeros(shape, dtype=_IO_TYPES[dtype])
                    forwarded[name] = edge
                    continue
                original = stage["sym_remap"].get(name, name)
                _validate(original in args, f"stage {sid}: missing runtime input {original}")
                value = args[original]
                _validate(tuple(value.shape) == tuple(shape) and value.dtype == _IO_TYPES[dtype],
                          f"stage {sid}: wrong shape or dtype for {original}")
                values[name] = value
            if "causal_len" in args:
                values["causal_len"] = args["causal_len"]
            try:
                l1_args = step_args.l1_args(loaded.arg_listing, values, vl, visible.__getitem__)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise _request_fault("INVALID_STEP_BATCH", f"stage {sid}: {exc}") from exc
            for index, limit in loaded.address_limits.items():
                code = "STATE_SLOT_OUT_OF_RANGE" if loaded.arg_listing[index][0] == "sslots" else "PAGE_OUT_OF_RANGE"
                _validate(0 <= int(l1_args[index]) < limit,
                          f"stage {sid}: physical argument {loaded.arg_listing[index][0]} is out of range", code)
            prepared.append((loaded, values, forwarded, l1_args))
        return prepared, visible, slots

    def run_wave(self, wave):
        prepared, visible, slots = wave
        tensors, returns = {}, {}
        measured = 0
        wrote = False
        for loaded, values, forwarded, l1_args in prepared:
            stage = loaded.stage
            sid = stage["stage_id"]
            rt = loaded.runtime
            vl = rt.machine.vlanes
            try:
                if forwarded:
                    values.update({name: tensors[key] for name, key in forwarded.items()})
                    l1_args = step_args.l1_args(loaded.arg_listing, values, vl, visible.__getitem__)
                raw, cycles = rt.step(l1_args, slots)
                wrote = True
                if cycles != loaded.run_cycles:
                    raise TimingMismatchFault(sid, loaded.run_cycles, cycles, stage["phys_chips"])
                measured += cycles
                self._outputs(loaded, raw, tensors, returns)
            except DeviceFault as fault:
                self.failed = wrote or not fault.pre_side_effect or not fault.recoverable
                if wrote and fault.pre_side_effect:
                    raise fault.after_side_effects(scope="replica") from fault
                raise
            except Exception as exc:
                self.failed = True
                is_link = isinstance(exc, runtime.RunStopped) and "link" in str(exc.result).lower()
                code = "C2C_LINK_ERROR" if is_link else "CHIP_EXECUTION_ERROR"
                raise DeviceFault(code, f"stage {sid}: {exc}", scope="replica", recoverable=False,
                                  pre_side_effect=False, failing_chips=stage["phys_chips"]) from exc
        if 0 not in returns:
            self.failed = True
            raise DeviceFault("CHIP_EXECUTION_ERROR", "deployment did not produce its final output", scope="replica",
                              recoverable=False, pre_side_effect=False)
        return (returns if self.data.get("execution_kind") == "tensor" else returns[0]), measured

    def _outputs(self, loaded, raw, tensors, returns):
        stage = loaded.stage
        io = stage["stage_io"]
        vl = loaded.runtime.machine.vlanes
        offset = 0
        outgoing = {key[1] for key in self.boundaries.values() if key[0] == stage["stage_id"]}
        for key, ret, (shape, dtype) in zip(io["out_keys"], io["out_returns"], loaded.template.out_specs):
            if key.startswith("state:"):
                continue
            if not shape or shape[0] != self.rows:
                continue
            width = int(np.prod(shape[1:]))
            chunks = (width + vl - 1) // vl
            stop = offset + self.rows * chunks
            if stop > len(raw):
                if key not in outgoing and ret < 0:
                    continue
                raise RuntimeError(f"missing device result {key}")
            value = step_args.logits_of(raw[offset:stop], self.rows, width, vl).reshape(shape).astype(_IO_TYPES[dtype])
            offset = stop
            if key in outgoing:
                tensors[(stage["stage_id"], key)] = value
            if ret >= 0:
                returns[ret] = value


_IO_TYPES = {"f16": np.dtype("float16"), "f32": np.dtype("float32"), "i32": np.dtype("int32")}


class ReplicaExecutor:
    def __init__(self, data, stages):
        self.data = data
        self.program = StagedExecutor(data, stages)
        self.dp_rank = self.program.stages[0].stage["dp_rank"]
        self.rows = data["rows"]
        self.variant = f"R{self.rows}"
        self.page_size = data["page_size"]
        self.total_pages = data["slots"] // self.page_size
        self.max_context = int(data.get("capacity", {}).get("context", data["slots"]))
        if data.get("window"):
            self.max_context = min(self.max_context, data["window"] * self.page_size)
        self.state_slots = data["state_slots"]
        self.max_seqs = max(1, self.state_slots or data["slots"])
        self.max_tokens = max(self.rows, data["slots"])
        self.mode = data["output_mode"]
        self.vocab = data["vocab_size"]
        self.top_k = data.get("top_k", 0)
        self._layout = {}
        self._state_kinds = {}
        for loaded in self.program.stages:
            stage = loaded.stage
            for tensor in loaded.runtime.state_layout["tensors"]:
                origin = tensor["origin"]
                logical = stage["sym_remap"].get(origin, origin)
                key = (stage["stage_id"], logical)
                self._layout[key] = (loaded.runtime, tensor)
                if tensor["placements"]:
                    granularity, group = handoff.tensor_addressing(data, stage, tensor)
                    placement = tensor["placements"][0]
                    self._state_kinds[key] = StateKindSpec(
                        *key, granularity, tuple(tensor["logical_shape"][1:]),
                        placement.get("dtype", "f16"), group,
                    )

    def classify(self, batch, prev_variant=None):
        waves = self._prepare(batch)
        return self.variant, len(waves) * self.program.run_cycles

    @property
    def page_leases(self):
        leases = getattr(self, "_page_leases", None)
        if leases is None:
            leases = PageLeaseTable(getattr(self, "total_pages", 0))
            self._page_leases = leases
        return leases

    @property
    def state_leases(self):
        """Entry 0 is the whole replica, entry 1 + s is sequence state slot s."""
        leases = getattr(self, "_state_leases", None)
        if leases is None:
            leases = PageLeaseTable(1 + getattr(self, "state_slots", 0),
                                    name=lambda i: f"state slot {i - 1}" if i else "replica state")
            self._state_leases = leases
        return leases

    @contextmanager
    def _hold(self, kind, *, exclusive=False, write_slots=(), read_slots=()):
        """Hold this replica's chips and state for one step or state write.

        Steps and page or slot writes share the replica. A write to all of its state is exclusive.
        """
        holder = f"{kind}:{uuid4().hex}"
        table, reservation = self.state_leases, getattr(self, "_reservation", None)
        writes = [0] if exclusive else sorted({1 + int(s) for s in write_slots})
        reads = ([] if exclusive else [0]) + sorted({1 + int(s) for s in read_slots})
        table.acquire_write(holder, writes)
        try:
            table.acquire_read(holder, reads)
            if reservation is not None:
                reservation.begin_invocation(holder)
            yield holder
        finally:
            if reservation is not None:
                reservation.end_invocation(holder)
            table.release_read(holder, reads)
            table.release_write(holder, writes)

    @contextmanager
    def _writing_pages(self, holder, pages):
        self.page_leases.acquire_write(holder, pages)
        try:
            yield
            if pages:
                self.page_leases.advance_version(pages)
        finally:
            self.page_leases.release_write(holder, pages)

    @property
    def busy(self):
        return self.state_leases.held(0)

    def switch_cost(self, prev_variant, next_variant):
        return 0

    def _ring_prefill(self):
        return any(desc[0] == "mask_ring" for stage in self.program.stages for desc in stage.arg_listing)

    @property
    def capabilities(self):
        data = self.data
        ring = self._ring_prefill()
        max_seqs = 1 if ring else self.max_seqs
        max_tokens = min(self.rows, self.max_tokens) if ring else self.max_tokens
        max_context = min(self.rows, self.max_context) if ring else self.max_context
        specs = tuple(kind for kind in self._state_kinds.values() if kind.granularity != "explicit")
        table = {
            self.variant: {
                "run_cycles": self.program.run_cycles,
                "schedule_end": sum(x.runtime.m["timing_table"]["schedule_end"] for x in self.program.stages),
                "chip_end": [end for x in self.program.stages
                             for end in x.runtime.m["timing_table"].get("chip_end", [])],
            },
        }
        features = set() if ring else {"prefix_cache", "chunked_prefill"}
        if self.state_slots:
            features.add("sessions")
        if self.mode == "greedy_id":
            features.add("greedy")
        return RuntimeCapabilities(
            tuple(map(int, data['contract_version'].split('.'))), data["profile"], data["model_id"], self.vocab, data["layers"],
            tuple(data["executes"]), data["input_mode"], self.mode, self.top_k, data["dp_replicas"],
            self.page_size, self.total_pages, max_context, self.state_slots, specs,
            {"max_seqs": max_seqs, "max_tokens": max_tokens,
             "max_context": max_context, "preferred_seqs": min(self.rows, max_seqs)}, table,
            ("ADMISSION_REJECTED", "INVALID_STEP_BATCH", "CONTEXT_OVERFLOW", "PAGE_OUT_OF_RANGE",
             "STATE_SLOT_OUT_OF_RANGE", "C2C_LINK_ERROR", "TIMING_MISMATCH", "CHIP_EXECUTION_ERROR",
             "UNSUPPORTED_FEATURE"), frozenset(features),
        )

    def _batch_pages(self, batch):
        if not isinstance(batch, StepBatch) or not hasattr(batch, "page_table"):
            return (), ()
        b = len(batch.visible_lens)
        read_set = set()
        for index in range(b):
            length = int(batch.visible_lens[index])
            span = (length + self.page_size - 1) // self.page_size
            for page in batch.page_table[index, :span]:
                p = int(page)
                _validate(0 <= p < self.total_pages, "visible page is out of range", "PAGE_OUT_OF_RANGE")
                read_set.add(p)
        write_pages = sorted({int(s) // self.page_size for s in batch.slot_mapping if s >= 0})
        return sorted(read_set), write_pages

    def _prepare(self, batch):
        self._check_health()
        _validate(isinstance(batch, StepBatch), "expected a StepBatch")
        fields = ((batch.slot_mapping, 1), (batch.page_table, 2), (batch.visible_lens, 1),
                  (batch.cu_seqlens_q, 1), (batch.state_slot_ids, 1), (batch.logits_rows, 1))
        _validate(all(_array(array, ndim) for array, ndim in fields), "invalid physical addressing array")
        n = len(batch.slot_mapping)
        b, p = batch.page_table.shape
        _validate(b <= self.max_seqs and n <= self.max_tokens, "step exceeds batch shape grid")
        cu, lens = batch.cu_seqlens_q, batch.visible_lens
        _validate(len(cu) == b + 1 and cu[0] == 0 and cu[-1] == n and np.all(cu[1:] > cu[:-1]) and
                  len(lens) == b and len(batch.state_slot_ids) == b, "invalid sequence boundaries")
        _validate(np.all(lens >= np.diff(cu)), "visible length smaller than the submitted query")
        _validate(np.all(lens <= self.max_context) and np.all(lens <= p * self.page_size),
                  "visible context exceeds capacity", "CONTEXT_OVERFLOW")
        _validate(np.all((batch.slot_mapping >= -1) & (batch.slot_mapping < self.data["slots"])),
                  "KV write slot is out of range", "PAGE_OUT_OF_RANGE")
        read_pages = sorted(
            {
                int(page)
                for index in range(b)
                for page in batch.page_table[index, : (int(lens[index]) + self.page_size - 1) // self.page_size]
            }
        )
        _validate(
            all(0 <= page < self.total_pages for page in read_pages),
            "visible page is out of range",
            "PAGE_OUT_OF_RANGE",
        )
        if read_pages:
            self.page_leases.check_readable_pages(read_pages)
        write_pages = sorted({int(s) // self.page_size for s in batch.slot_mapping if s >= 0})
        if write_pages:
            self.page_leases.check_mutable_pages(write_pages)
        _validate(np.all((batch.logits_rows >= 0) & (batch.logits_rows < n)), "invalid logits row")
        _validate(np.all((batch.state_slot_ids >= 0) & (batch.state_slot_ids < max(1, self.state_slots))),
                  "state slot out of range", "STATE_SLOT_OUT_OF_RANGE")
        _validate(isinstance(batch.inputs, Mapping) and isinstance(batch.extra_args, Mapping),
                  "batch inputs and extra_args must be mappings")
        _validate(not batch.inputs.keys() & batch.extra_args.keys(), "duplicate batch input")
        host = {**batch.inputs, **batch.extra_args}
        reserved = {"slots", "sslots", "lens", "tables"}
        _validate(not host.keys() & reserved, "physical addressing cannot be overridden")
        causal_len = host.pop("causal_len", None)
        prefill_ring = self._ring_prefill()
        if prefill_ring:
            _validate(not n or b == 1 and n <= self.rows and lens[0] == n, "ring prefill needs one fresh wave")
            if causal_len is None:
                causal_len = np.asarray(n, dtype=np.int32)
        _validate(all(isinstance(value, np.ndarray) and value.ndim and len(value) == n for value in host.values()),
                  "inputs must have one entry per query row")
        _validate(causal_len is None or _array(causal_len, 0) and 0 <= causal_len <= self.rows and b <= 1,
                  "invalid causal_len for ring prefill")
        _validate(not prefill_ring or causal_len is not None and int(causal_len) == n,
                  "ring prefill causal_len must equal the real wave length")
        row_placement = batch.row_placement
        if row_placement is not None:
            _validate(not prefill_ring, "explicit row placement is incompatible with ring prefill")
            _validate(_array(row_placement, 1) and len(row_placement) == n and n <= self.rows,
                      "invalid row placement shape or dtype")
            _validate(np.all((row_placement >= 0) & (row_placement < self.rows)) and
                      len(set(int(r) for r in row_placement)) == n,
                      "row placement must map live rows to distinct device rows")

        visible = []
        tables = np.zeros((n, p), np.int32)
        per_row_len = np.zeros(n, np.int32)
        state = np.zeros(n, np.int32)
        for index in range(b):
            length = int(lens[index])
            span = (length + self.page_size - 1) // self.page_size
            pages = batch.page_table[index, :span]
            _validate(np.all((pages >= 0) & (pages < self.total_pages)),
                      "visible page is out of range", "PAGE_OUT_OF_RANGE")
            lo, hi = int(cu[index]), int(cu[index + 1])
            for row in range(lo, hi):
                row_length = length - hi + row + 1
                visible.append([int(pages[j // self.page_size]) * self.page_size + j % self.page_size
                                for j in range(row_length)])
                per_row_len[row] = row_length
                tables[row, :span] = pages
                state[row] = batch.state_slot_ids[index]
        host.update(slots=np.maximum(batch.slot_mapping, 0), sslots=state, lens=per_row_len, tables=tables)
        host.setdefault("pos", per_row_len - 1)
        if "token_ids" in host:
            host.setdefault("tokens", host["token_ids"])

        waves = []
        if row_placement is not None:
            target = row_placement
            idle = np.ones(self.rows, dtype=bool)
            idle[target] = False
            args = {}
            for name, array in host.items():
                data = np.zeros((self.rows, *array.shape[1:]), dtype=array.dtype)
                data[target] = array
                if name == "sslots":
                    data[idle] = self.state_slots
                args[name] = data
            for loaded in self.program.stages:
                for name, sink in loaded.padding_slots.items():
                    original = loaded.stage["sym_remap"].get(name, name)
                    if original in args:
                        args[original][idle] = sink
            writes = [None] * self.rows
            masks = [[0]] * self.rows
            for pos in range(n):
                row = int(target[pos])
                slot = int(batch.slot_mapping[pos])
                writes[row] = slot if slot >= 0 else None
                masks[row] = visible[pos]
            if causal_len is not None:
                args["causal_len"] = causal_len
            waves.append(self.program.prepare_wave(args, masks, writes))
            return waves
        for start in range(0, n, self.rows):
            end = min(start + self.rows, n)
            live = end - start
            args = {}
            for name, array in host.items():
                data = np.zeros((self.rows, *array.shape[1:]), dtype=array.dtype)
                data[:live] = array[start:end]
                if name == "sslots":
                    data[live:] = self.state_slots
                args[name] = data
            for loaded in self.program.stages:
                for name, sink in loaded.padding_slots.items():
                    original = loaded.stage["sym_remap"].get(name, name)
                    if original in args:
                        args[original][live:] = sink
            writes = [int(slot) if slot >= 0 else None for slot in batch.slot_mapping[start:end]]
            writes.extend([None] * (self.rows - live))
            masks = visible[start:end] + [[0]] * (self.rows - live)
            if causal_len is not None:
                args["causal_len"] = causal_len
            waves.append(self.program.prepare_wave(args, masks, writes))
        return waves

    def _execute(self, batch, prepared):
        slots = batch.state_slot_ids if getattr(self, "state_slots", 0) else ()
        with self._hold("step", write_slots=slots) as inv_id:
            return self._execute_held(batch, prepared, inv_id)

    def _execute_held(self, batch, prepared, inv_id):
        read_pages, write_pages = self._batch_pages(batch)
        all_pages = sorted(set(read_pages) | set(write_pages))
        if write_pages:
            self.page_leases.acquire_write(inv_id, write_pages)
        try:
            if read_pages:
                self.page_leases.acquire_read(inv_id, read_pages)
            if all_pages:
                self.page_leases.pin_invocation(inv_id, all_pages)
            measured = 0
            waves = []
            for wave in prepared:
                try:
                    output, cycles = self.program.run_wave(wave)
                except DeviceFault as fault:
                    if waves and fault.pre_side_effect:
                        self.program.failed = True
                        raise fault.after_side_effects(scope="replica") from fault
                    raise
                waves.append(output)
                measured += cycles
            if write_pages and waves:
                self.page_leases.advance_version(write_pages)
        finally:
            if all_pages:
                self.page_leases.unpin_invocation(inv_id, all_pages)
            if read_pages:
                self.page_leases.release_read(inv_id, read_pages)
            if write_pages:
                self.page_leases.release_write(inv_id, write_pages)
        width = 2 if self.mode == "greedy_id" else self.vocab
        logit_rows = batch.logits_rows if batch.row_placement is None else batch.row_placement[batch.logits_rows]
        outputs = (np.concatenate(waves, axis=0)[logit_rows] if waves
                   else np.empty((0, width), dtype=np.float32))
        if self.mode == "greedy_id":
            outputs = outputs[:, 1].astype(np.int32)
        elif self.mode == "top_k":
            ids = np.argsort(-outputs, axis=-1, kind="stable")[:, :self.top_k]
            outputs = (np.take_along_axis(outputs, ids, axis=-1), ids.astype(np.int32))
        return StepResult(outputs, measured, self.variant)

    def step(self, batch):
        return self._execute(batch, self._prepare(batch))

    def _check_health(self):
        if self.program.failed:
            raise DeviceFault("CHIP_EXECUTION_ERROR", "replica requires recovery", scope="replica",
                              recoverable=False, pre_side_effect=True)

    @contextmanager
    def _state_io(self, *, write=False):
        self._check_health()
        try:
            yield
        except DeviceFault as fault:
            if write or not fault.pre_side_effect or not fault.recoverable:
                self.program.failed = True
            if write and fault.pre_side_effect:
                raise fault.after_side_effects(scope="replica") from fault
            raise
        except Exception as exc:
            self.program.failed = True
            raise DeviceFault("CHIP_EXECUTION_ERROR", f"state access failed: {exc}", scope="replica",
                              recoverable=False, pre_side_effect=not write) from exc

    @property
    def state_tensors(self):
        """Logical state tensor selectors and their shapes for the bound replica."""
        return {(sid, name): tuple(tensor["logical_shape"]) for (sid, name), (_, tensor) in self._layout.items()}

    def reset_state(self):
        """Clear every resident pool, including padding sinks."""
        pages = range(getattr(self, "total_pages", 0))
        with self._hold("reset", exclusive=True) as holder, self._writing_pages(holder, pages), \
                self._state_io(write=True):
            for loaded in self.program.stages:
                rt = loaded.runtime
                machine.activate(rt.machine)
                for chip, view in enumerate(rt.views):
                    for pool in view.pools.values():
                        rt.write_pool(chip, pool, np.zeros((pool["rows"], pool["cols"]), np.float16))
                    for spool in view.spools.values():
                        rt.write_spool(chip, spool, np.zeros((spool["rows"], spool["cols"]), runtime.DT[spool["dtype"]]))

    def _select_tensor(self, stage_id, dp_rank, name, slot_span, *, dp_shard=None):
        _validate(_index(dp_rank) and _index(stage_id) and dp_rank == self.dp_rank and (stage_id, name) in self._layout, "unknown state tensor")
        rt, tensor = self._layout[(stage_id, name)]
        placements = tensor["placements"]
        shard_sizes = {int(p.get("dp_size", 1)) for p in placements}
        shard_ranks = {int(p.get("dp_rank", 0)) for p in placements}
        if dp_shard is None:
            if any(d > 1 for d in shard_sizes) or any(r != 0 for r in shard_ranks):
                raise _request_fault("UNSUPPORTED_FEATURE", "state handoff requires an unambiguous in-stage replica")
            selected_shard = 0
        else:
            _validate(_index(dp_shard) and int(dp_shard) >= 0, "invalid in-stage DP shard")
            selected_shard = int(dp_shard)
            _validate(len(shard_sizes) == 1 and selected_shard < next(iter(shard_sizes)) and selected_shard in shard_ranks,
                      "unknown in-stage DP shard for state tensor")
        _validate(isinstance(slot_span, (tuple, list)) and len(slot_span) == 2, "invalid state slot span")
        start, count = slot_span
        _validate(_index(start) and _index(count) and start >= 0 and count >= 0 and
                  int(start) + int(count) <= tensor["logical_shape"][0], "state span out of range", "STATE_SLOT_OUT_OF_RANGE")
        layout = dict(rt.state_layout, tensors=[tensor])
        return rt, tensor, layout, slice(int(start), int(start) + int(count)), selected_shard

    def export_state(self, stage_id, dp_rank, tensor_name, slot_span, verify_replicas=False, *, dp_shard=None):
        rt, tensor, layout, span, selected_shard = self._select_tensor(
            stage_id, dp_rank, tensor_name, slot_span, dp_shard=dp_shard)
        machine.activate(rt.machine)
        with self._state_io():
            values = handoff.unpack_from_lpu(layout, rt.sys, dp_rank=selected_shard, verify_replicas=verify_replicas)
        return values[tensor["origin"]][span].copy()

    def import_state(self, stage_id, dp_rank, tensor_name, slot_span, buf, *, dp_shard=None):
        rt, tensor, layout, span, selected_shard = self._select_tensor(
            stage_id, dp_rank, tensor_name, slot_span, dp_shard=dp_shard)
        placement = next(p for p in tensor["placements"] if int(p.get("dp_rank", 0)) == selected_shard)
        dtype = np.float16 if placement["storage"] == "kv_pool" else _IO_TYPES[placement["dtype"]]
        expected = (span.stop - span.start, *tensor["logical_shape"][1:])
        _validate(isinstance(buf, np.ndarray) and buf.shape == expected and buf.dtype == dtype,
                  "invalid state buffer shape or dtype")
        origin = tensor["origin"]
        pages = ()
        if placement["storage"] == "kv_pool":  # The loader admits page addressing for no other storage.
            stage = next(item.stage for item in self.program.stages if item.stage["stage_id"] == stage_id)
            kind, group = handoff.tensor_addressing(self.data, stage, tensor)
            if kind in ("token", "group"):
                pages = sorted({entry * group // self.page_size for entry in range(span.start, span.stop)}
                               & set(range(self.total_pages)))
        # The span is merged into the whole packed tensor, so nothing else may run or write meanwhile.
        with self._hold("import", exclusive=True) as holder, self._writing_pages(holder, pages):
            machine.activate(rt.machine)
            with self._state_io():
                value = handoff.unpack_from_lpu(layout, rt.sys, dp_rank=selected_shard)[origin]
            value[span] = buf
            with self._state_io(write=True):
                handoff.pack_to_lpu(layout, {origin: value}, rt.sys, dp_rank=selected_shard)

    def _paged_kinds(self):
        """The paged state kinds. A request's state is these pages plus one sequence-state slot."""
        _validate(all(kind.granularity in ("token", "group", "sequence") for kind in self._state_kinds.values()),
                  "this deployment holds state that belongs to no single request", "UNSUPPORTED_FEATURE")
        return [kind for kind in self._state_kinds.values() if kind.granularity != "sequence"]

    def _request_spans(self, kind, pages, length):
        """(start entry, entry count) of `kind` for each page that holds some of the first `length` tokens."""
        for index in range(-(-length // self.page_size)):
            tokens = min(self.page_size, length - index * self.page_size)
            yield pages[index] * self.page_size // kind.tokens_per_entry, -(-tokens // kind.tokens_per_entry)

    def _request_pages(self, pages, length, state_slot):
        pages = tuple(pages)
        _validate(_index(length) and length > 0, "invalid request length")
        _validate(all(_index(page) and 0 <= page < self.total_pages for page in pages) and
                  len(set(pages)) == len(pages) and len(pages) * self.page_size >= length,
                  "request pages do not cover its length", "PAGE_OUT_OF_RANGE")
        if any(True for _ in self._spools()):
            self._validate_slot(state_slot)
        return tuple(int(page) for page in pages)

    def export_request(self, pages, length, state_slot=None, *, dp_shard=None):
        """Copy the state of one request: the first `length` tokens of its pages and its sequence state."""
        pages = self._request_pages(pages, length, state_slot)
        kinds = self._paged_kinds()
        return {
            "length": int(length),
            **({} if dp_shard is None else {"dp_shard": int(dp_shard)}),
            "pages": {(kind.stage_id, kind.tensor_name): [
                self.export_state(kind.stage_id, self.dp_rank, kind.tensor_name, span,
                                  verify_replicas=True, dp_shard=dp_shard)
                for span in self._request_spans(kind, pages, length)] for kind in kinds},
            "sequence": self.read_state_slot(state_slot) if any(True for _ in self._spools()) else {},
        }

    def import_request(self, state, pages, state_slot=None, *, dp_shard=None):
        """Place one request's exported state in free pages and a free slot; no other page or slot changes."""
        length = state["length"]
        pages = self._request_pages(pages, length, state_slot)
        kinds = {(kind.stage_id, kind.tensor_name): kind for kind in self._paged_kinds()}
        sequence = any(True for _ in self._spools())
        _validate(set(state["pages"]) == set(kinds) and bool(state["sequence"]) == sequence,
                  "request state does not match this deployment")
        if dp_shard is not None and "dp_shard" in state:
            _validate(_index(state["dp_shard"]) and int(state["dp_shard"]) == int(dp_shard),
                      "request state belongs to a different in-stage DP shard")
        writes = []
        for key, kind in kinds.items():
            spans = list(self._request_spans(kind, pages, length))
            _validate(len(spans) == len(state["pages"][key]) and
                      all(len(value) == count for (_, count), value in zip(spans, state["pages"][key])),
                      "request state does not match its length")
            writes += [(key, span, value) for span, value in zip(spans, state["pages"][key])]
        for (stage_id, name), span, value in writes:
            self.import_state(stage_id, self.dp_rank, name, span, value, dp_shard=dp_shard)
        if sequence:
            self.write_state_slot(state_slot, state["sequence"])

    def _pages(self, pages):
        pages = tuple(pages)
        _validate(all(_index(page) and 0 <= page < self.total_pages for page in pages),
                  "page out of range", "PAGE_OUT_OF_RANGE")
        return (np.asarray(pages, np.intp)[:, None] * self.page_size + np.arange(self.page_size)).ravel()

    def _modify_pages(self, dst, src=None):
        if not len(dst):
            return
        pending = []
        for loaded in self.program.stages:
            rt = loaded.runtime
            stage = loaded.stage
            for tensor in rt.state_layout["tensors"]:
                if not tensor["placements"]:
                    continue
                kind, group = handoff.tensor_addressing(self.data, stage, tensor)
                if kind not in ("token", "group"):
                    continue
                rank_ids = sorted({p.get("dp_rank", 0) for p in tensor["placements"]})
                # Page size is a multiple of the state group size. One write per group is enough.
                targets = dst[::group] // group
                for rank in rank_ids:
                    with self._state_io():
                        values = None if src is None else handoff.read_kv_slots(
                            tensor, src[::group] // group, rt.sys, rt.machine, dp_rank=rank)
                    pending.append((rt, tensor, targets, values, rank))
        with self._state_io(write=True):
            for rt, tensor, targets, values, rank in pending:
                handoff.write_kv_slots(tensor, targets, values, rt.sys, rt.machine, dp_rank=rank)

    def zero_pages(self, pages):
        pts = sorted({int(page) for page in pages})
        with self._hold("zero") as holder, self._writing_pages(holder, pts):
            self._modify_pages(self._pages(pages))

    def copy_pages(self, src_pages, dst_pages):
        src_pts = sorted({int(page) for page in src_pages})
        dst_pts = sorted({int(page) for page in dst_pages})
        with self._hold("copy") as holder, self._writing_pages(holder, dst_pts):
            self.page_leases.acquire_read(holder, src_pts)
            try:
                src, dst = self._pages(src_pages), self._pages(dst_pages)
                _validate(len(src) == len(dst), "page copy spans have different lengths")
                self._modify_pages(dst, src)
            finally:
                self.page_leases.release_read(holder, src_pts)

    def _spools(self):
        for item in self.program.stages:
            rt = item.runtime
            stage = item.stage
            sequence_placements = {(p["chip"], p["sym"]) for tensor in rt.state_layout["tensors"]
                                   if tensor["placements"] and
                                   handoff.tensor_addressing(self.data, stage, tensor)[0] == "sequence"
                                   for p in tensor["placements"]}
            for chip, view in enumerate(rt.views):
                for sym, spool in view.spools.items():
                    if (chip, sym) in sequence_placements:
                        yield (stage["stage_id"], chip, sym), rt, chip, spool

    def _validate_slot(self, slot):
        _validate(_index(slot) and 0 <= slot < self.state_slots,
                  "state slot out of range", "STATE_SLOT_OUT_OF_RANGE")

    def read_state_slot(self, slot_id):
        self._validate_slot(slot_id)
        values = {}
        with self._state_io():
            for key, rt, chip, spool in self._spools():
                machine.activate(rt.machine)
                values[key] = rt.read_spool_slot(chip, spool, slot_id)
        return values

    def write_state_slot(self, slot_id, snapshot):
        self._validate_slot(slot_id)
        with self._hold("slot", write_slots=(slot_id,)):
            self._write_state_slot(slot_id, snapshot)

    def _write_state_slot(self, slot_id, snapshot):
        spools = list(self._spools())
        _validate(set(snapshot) == {key for key, *_ in spools}, "snapshot does not match deployment")
        for key, _, _, spool in spools:
            value = snapshot[key]
            _validate(isinstance(value, np.ndarray) and value.shape == (spool["stride"], spool["cols"]) and
                      value.dtype == runtime.DT[spool["dtype"]], "invalid snapshot tensor")
        with self._state_io(write=True):
            for key, rt, chip, spool in spools:
                machine.activate(rt.machine)
                rt.write_spool_slot(chip, spool, slot_id, snapshot[key])

    def copy_state_slot(self, src_slot, dst_slot):
        self._validate_slot(dst_slot)
        self._validate_slot(src_slot)
        with self._hold("slot", write_slots=(dst_slot,), read_slots=(src_slot,)):
            self._write_state_slot(dst_slot, self.read_state_slot(src_slot))


class TensorExecutor(ReplicaExecutor):
    """Invoke a statically shaped named-tensor graph without decoder batch metadata."""

    def _prepare(self, batch):
        raise _request_fault("UNSUPPORTED_FEATURE", "tensor programs require invoke(inputs), not StepBatch")

    def step(self, batch):
        return self._prepare(batch)

    def classify(self, batch, prev_variant=None):
        return self._prepare(batch)

    @property
    def capabilities(self):
        from copy import deepcopy

        return {"execution_kind": "tensor", "contract_version": (0, 2), "profile": self.data["profile"],
                "signature": deepcopy(self.data["tensor_signature"]), "run_cycles": self.program.run_cycles}

    def invoke(self, inputs):
        self._check_health()
        signature = self.data["tensor_signature"]
        _validate(isinstance(inputs, Mapping) and set(inputs) == {s["name"] for s in signature["inputs"]},
                  "tensor invocation requires exactly the declared input names")
        args = {}
        for spec in signature["inputs"]:
            value = inputs[spec["name"]]
            _validate(isinstance(value, np.ndarray) and value.dtype == _IO_TYPES[spec['dtype']] and
                      list(value.shape) == spec["shape"], f"wrong shape or dtype for {spec['name']}")
            args[spec["name"]] = value.reshape(1, -1)
        wave = self.program.prepare_wave(args, [[]], [None])
        with self._hold("step"):
            outputs, cycles = self.program.run_wave(wave)
        return TensorResult({spec["name"]: outputs[index].reshape(spec["shape"])
                             for index, spec in enumerate(signature["outputs"])}, cycles)


class ClusterExecutor:
    def __init__(self, data, stages, *, reservation=None, claim=(), fenced_devices=()):
        self.deployment = data
        self._reservation = reservation
        self._claim = tuple(claim)
        self._fenced_devices = tuple(fenced_devices)
        by_rank = {}
        for stage in stages:
            by_rank.setdefault(stage.stage["dp_rank"], []).append(stage)
        executor = TensorExecutor if data.get("execution_kind") == "tensor" else ReplicaExecutor
        self.replicas = {rank: executor(data, instances) for rank, instances in sorted(by_rank.items())}
        for replica in self.replicas.values():
            replica._reservation = reservation

    @property
    def capabilities(self):
        return next(iter(self.replicas.values())).capabilities

    def close(self):
        if any(getattr(replica, "busy", False) for replica in self.replicas.values()):
            raise DeviceFault("UNDRAINED_DEVICE", "cannot close a cluster with an active invocation", scope="cluster",
                              recoverable=False, pre_side_effect=True)
        replicas, self.replicas = self.replicas, {}
        fenced_devices, self._fenced_devices = getattr(self, "_fenced_devices", ()), ()
        reservation, self._reservation = getattr(self, "_reservation", None), None
        for replica in replicas.values():
            replica.program.failed = True
        first_error = None
        closed = set()
        for replica in replicas.values():
            for loaded in reversed(replica.program.stages):
                device, loaded.runtime.sys = loaded.runtime.sys, None
                if id(device) in closed:
                    continue
                closed.add(id(device))
                try:
                    close = getattr(device, "close", None)
                    if close:
                        close()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
        for fenced in reversed(fenced_devices):
            try:
                fenced.close()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if reservation is not None:
            with suppress(ValueError, DeviceFault):
                reservation.unclaim(self._claim)
        if first_error is not None:
            raise first_error

    def invoke_replica(self, dp_rank, inputs):
        _validate(_index(dp_rank) and dp_rank in self.replicas, "invalid DP rank")
        invoke = getattr(self.replicas[dp_rank], "invoke", None)
        _validate(callable(invoke), "replica does not support named tensor invocation", "UNSUPPORTED_FEATURE")
        return invoke(inputs)

    def step_replica(self, dp_rank, batch):
        _validate(_index(dp_rank) and dp_rank in self.replicas, "invalid DP rank")
        return self.replicas[dp_rank].step(batch)

    def step(self, batches_per_replica):
        _validate(getattr(self, "deployment", {}).get("execution_kind") != "tensor",
                  "tensor programs require invoke_replica(rank, inputs)", "UNSUPPORTED_FEATURE")
        _validate(len(batches_per_replica) == len(self.replicas), "expected one batch per bound replica")
        prepared = [(replica, batch, replica._prepare(batch)) for replica, batch in
                    zip(self.replicas.values(), batches_per_replica) if batch is not None]
        result = {}
        committed = False
        for replica, batch, waves in prepared:
            try:
                result[replica.dp_rank] = replica._execute(batch, waves)
                committed |= bool(waves)
            except DeviceFault as fault:
                if committed and (fault.pre_side_effect or fault.scope == "replica"):
                    scope = "cluster" if fault.scope == "cluster" else "step"
                    raise fault.after_side_effects(scope=scope) from fault
                raise
        return [result.get(rank) for rank in self.replicas]
