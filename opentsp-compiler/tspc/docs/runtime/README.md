# Runtime, state, faults and drivers

`DeploymentManifest.read(path)` reads an index. `admit_cluster(manifest,
allocated_chips, topology, profile=None)` validates a snapshot before provisioning
and returns an `Admission`. `BundleLoader(ots_asm, **system_options).load(admission,
weight_provider, device_driver=None, dp_rank=None, record_timing=None)` assembles
each template once, obtains resident weights by logical name, zeros mutable state,
creates stage systems and calibrates missing static run timing. Calibration writes
padding/state sinks; the loader restores initial pools before returning.

`Runtime.step(..., max_cycles=None)` derives a finite watchdog from the static
schedule and calibrated run time, retaining the legacy 50-million-cycle minimum.
Long paged programs can exceed that minimum. An explicit `max_cycles` value takes
precedence; a stopped or exhausted run remains a failure.

`cluster.invoke_replica(rank, inputs)` (or `cluster.replicas[rank].invoke(inputs)`)
invokes a named tensor bundle and returns
`TensorResult(outputs, cycles)`; [tutorials](../tutorials/README.md) show the complete path.
`cluster.step_replica(rank, StepBatch(...))` invokes a decoder bundle. A ring-prefill batch must describe one fresh wave; any explicit `causal_len`
must equal its real query count. Its capability grid advertises one fresh wave,
with no prefix-cache or chunked-continuation feature. A `StepBatch`
contains runtime tensor `inputs`, i32 `slot_mapping`, `page_table`, `visible_lens`,
`cu_seqlens_q`, `state_slot_ids`, `logits_rows`, and optional `extra_args`. These are
physical assignments, not a request for the backend to allocate KV pages. The
caller owns request/page/sequence placement, embedding and sampling as applicable.
Sequence IDs must be in `[0, state_slots)`; the sink at `state_slots` is reserved
for padded rows. A stateless bundle accepts only the zero placeholder ID.
`StepResult` contains `outputs`, device `cycles` and the classified `variant`.
Named tensor executors reject decoder `step`/`classify` calls with
`UNSUPPORTED_FEATURE` before device effects. The cluster
`invoke_replica` helper likewise rejects decoder replicas.

A replica remains loaded across steps; restart preserves SRAM. Stages forward
through host memory and execute serially; the cluster drains replicas serially.
`classify(batch)` returns the static variant/cycle estimate after validation;
`switch_cost(previous, next)` describes the supported variant behavior. The loader
rejects sealed variants requiring a variant-aware loader.

## Native tensor row ABI

The compiler checks the physical inputs and ordered result positions against
the public tensor signature before publication. Admission repeats this check.
Two public outputs may refer to the same value after optimization. Extraction
keeps a separate port for each return position and one SSA key for any
inter-stage transfer. Return positions are integers starting at zero. A value
of `-1` means the port has no public return. If the direct ABI drops an unused
public runtime input, auto compilation can preserve it through the graph ABI.


The low-level `tsp_tile.args` listing describes each runtime input after selecting
its wave row. Lane chunks are derived from that row's shape: `[R,1]` requires one
scalar-bearing vector per row, independent of `R`. Public single-column results
likewise return one padded vector per row. Returning an argument, a view, or a
mixture of direct and computed outputs preserves declared F16/F32/I32 payload
bits. Lazy materialization retains the plan's mesh, chip and stage context; stage
identifiers need not start at zero. Named tensor programs restore their declared
logical shapes around this compiled ABI.

## Resident state

Decoder replicas expose `zero_pages(pages)`, `copy_pages(src, dst)`,
`copy_state_slot(src, dst)`, `export_state(stage_id, dp_rank, tensor_name, slot_span,
verify_replicas=False)` and matching `import_state(..., buf)`. A span is
`(start, count)` in the tensor's declared addressing granularity. State descriptors
come from compiled layouts, not caller guesses. Page zero/copy operates on physical
KV pages; sequence-state slots are separate. Exported buffers are host-owned copies.
Calls validate indices/shapes and preflight supported operations before writes.
Host feedback in the generic recurrent tutorial is explicit input/output data;
it does not allocate or mutate a device-resident recurrent slot.

## Fault semantics and fencing

`DeviceFault` exposes string `code`, `message`, `scope` (`request`, `replica`, or
`cluster`), `recoverable`, `pre_side_effect`, and `failing_chips`. Codes include
`ADMISSION_REJECTED`, `INVALID_STEP_BATCH`, `PAGE_OUT_OF_RANGE`,
`CONTEXT_OVERFLOW`, `STATE_SLOT_OUT_OF_RANGE`, `UNSUPPORTED_FEATURE`,
`TIMING_MISMATCH`, `C2C_LINK_ERROR` and `CHIP_EXECUTION_ERROR`; inspect capabilities
for the current runtime list. This string API is authoritative over historical
proposal examples of Python fault enums.

Admission errors and request validation faults can be recoverable before side
effects. See [the runtime authority guide](../runtime-authority/README.md) for `FencedDevice`
writer-term enforcement, `AllocationRegistry`, `PageLeaseTable` early-reuse
protection, physical `drain()`, and 16-crash-cut `Session` recovery.
After any device write/earlier-stage commit, failures cannot be treated
as a clean retry: the wrapper widens/fences the replica and reports
`pre_side_effect=False`, `recoverable=False` where required. A failed replica
rejects further execution. Discard/reload it and restore externally preserved
state before resuming affected work. There is no transparent replay or guaranteed
rollback. A timing mismatch is a replica failure even if numerical output exists.

## Driver factory protocol

`tspc.driver.DeviceSystem` is the structural Python protocol; `DEVICE_PROTOCOL`
is its versioned reference descriptor. The [descriptor schema](../schemas/driver-capabilities-v1.schema.json) describes that constant, not device-reported negotiation or hardware identity.
The loader checks required callable methods before loading objects or resident
memory. The optional factory is called as:

```python
device_driver(profile_name, physical_chip_ids, local_topology, **system_options)
```

`physical_chip_ids` is an ordered tuple. All methods on the returned object use
zero-based **local** chip indices in that order. The factory owns the translation
to physical IDs and configures the supplied compiled topology. The default ISS
supports only its matching default topology; a custom topology requires a
suitable driver. `**system_options` includes reference link-latency/jitter settings
when supplied, not a universally negotiated physical-device option namespace.
An imported topology belongs to the complete local system, including nodes that
have no arithmetic work or collective rank. Its chip count must fit
`--max-chips`; rank count alone is not an allocation bound.

| Method | Synchronous completion/lifetime contract |
| --- | --- |
| `load_object(chip, elf_bytes)` | Consume/copy the ELF before returning; later caller buffer changes cannot alter loaded text |
| `write_words(chip, slice, address, bytes)` | Copy complete lane words to SRAM before return; addresses/counts are in words, data in bytes |
| `read_words(chip, slice, address, count)` | Return owned bytes for exactly `count` complete lane words; observes prior writes/completed run |
| `restart()` | Reset execution to the loaded program entry while preserving SRAM, resident weights/state and paged text |
| `run(max_cycles=...)` | Block until completion or stop; return mapping with `reason == "done"` on successful completion; no in-flight work after return |
| `cycles(chip)` | Return cycles for the last run, consistent with reference restart/run accounting |
| `close()` (optional) | Release owned resources; no further calls after cluster shutdown |

The runtime may load text, preload all resident memory, patch paged text, write
arguments/maps, restart, run, read results, and read/write state. Buffer borrowing
or asynchronous enqueueing is incompatible with this synchronous protocol unless
the driver completes/copies internally. A run stopping for a limit/link error
must not claim `done`. The runtime uses the maximum per-chip cycles for a stage.

`ClusterExecutor.close()` drops the replica map and attempts every unique stage
system close. It re-raises the first close error after attempting the remaining
devices; repeated close is a no-op. Retained replica references are fenced before device cleanup.
Provisioning failures close already-created devices in reverse order. Callers
must ensure exclusive ownership and serialize calls through a cluster; concurrent
invocations, cancellation, forced reset, hot replacement, power loss and device
identity attestation have no qualified generic protocol. Do not implement them
by assuming `restart()` clears SRAM. Qualify those physical-driver facilities
separately before serving on hardware.

A driver conformance run must verify copy/ownership, word I/O roundtrip, SRAM
persistence over restart, object/result execution, cycle reporting, stopped runs,
cleanup on partial provisioning, and post-fault fencing. The reference ISS suite
provides integration evidence for that binding, not for an arbitrary driver.

## Timing domains

`cycles` and calibrated `run_cycles` measure device simulation cycles. They exclude
host boundary forwarding, compilation, assembly, loading and request orchestration.
`timing_summary.handoff_cycles` is currently zero in written deployments because
handoffs are host-mediated; it does not mean host transfer has zero latency.
Search estimates may include modeled C2C handoff costs, so compare those domains
explicitly. Report host overhead, end-to-end latency and throughput separately
using wall-clock measurements, including workload and warmup policy.

## Driver conformance campaign

Run the reusable campaign against the ISS, with the native tools on the declared
release environment:

```bash
python -m tspc.driver_conformance --work /path/to/tspc-driver-work \
  --out /path/to/tspc-driver-report.json
```

For a physical adapter add `--driver package.module:factory --target 'target identity'`.
The factory receives the same arguments as bundle loading. Give the campaign an
exclusive allocation: it writes a compiled workspace, restarts, forces a bounded
run to stop, closes and reprovisions. It tests typed execution, owned result/read
buffers, exact word lengths, immediate writes, restart persistence, repeatable
cycles, timeout fencing and cleanup. Reports identify the compiler/SDK/tool
hashes. A failed or interrupted CLI campaign leaves `passed: false`.

Run limits and per-chip cycle counts are exact Python integers from 0 through
`2**64-2`; the collective API requires a positive limit. Each chip's report is
validated before taking the maximum. The conformance campaign is a basic driver
qualification, not device identity attestation, physical performance qualification
or testing of reset, power loss, cancellation and concurrent access.

## Functional tensor graphs

`compile_tensor_program(..., compilation_mode="functional")` outlines a stateless
static StableHLO DAG into precompiled native tensor kernels. The default `"auto"`
mode tries the whole-graph route first and preserves its native diagnostic if it
uses the graph route; `"optimized"` selects only whole-graph compilation.

A [`tensor_graph` index](../schemas/tensor-graph-v1.schema.json) seals its source, typed edges, ordered result names, machine
hash, complete allocation topology and each child tensor deployment. Admission
checks every child and required graph capabilities before provisioning. Unknown
required behavior rejects even when other metadata is intact. The loader assembles all objects, copies
immutable resident bindings and prepares program/resident byte images before
invocation. A graph owns one device system and switches those images on the same
allocation. Every phase initializes every allocated chip, including idle chips.
Root input/output copies and typed transport packing run on the host; graph
numerical operations execute in native programs. No online source interpreter or
CPU numerical fallback is used.

This route additionally requires synchronous `replace_objects(objects)` on the
driver. It consumes one ELF byte buffer per local chip, replaces the complete
program set, resets queues, execution/host/link state and cycles, and preserves
the same SRAM allocation. Queues absent from a new program must be cleared. The
ISS extension in [the program replacement patch](../opentsp-device-reprogram.patch)
validates object count, profile and format before reset. Its ordinary
`load_object` and `restart` behavior remains unchanged. An adapter without this
capability cannot execute functional graph artifacts. Physical drivers must
independently qualify program replacement.

Graph runtime ports encode f32/i32 directly, predicates and signed bytes through
i32, and f16 directly through native two-plane ports; device kernels perform predicate
and byte conversions. Native f16 ports require the `f16_tensor_io` capability. Typed
buffer packing is distinct from numerical graph execution. This transport alone
does not implement unsupported f16 arithmetic, i64, empty tensors, dynamic
shapes/control flow or mutable effects. Kernel compilation failures remain
compiler gaps and retain the failing phase's native diagnostic.

Repeated stateless calls reuse the allocation. Mid-graph faults fence it and
release it once; there is no retry after partial device execution. Report graph
cycles as the sum of child device run cycles, excluding host copies, object
replacement, provisioning and calibration. End-to-end performance requires a
separate wall-clock measurement.

## State selectors and graph measurements

Runtime page, slot, span, stage and replica selectors accept integer scalars including
NumPy integers. Boolean and floating aliases fail before device writes. Manifest
indices require JSON integers. In the synchronous SDK, one consumed prefix owns
the current sequence. A plan records the state generation. Successful steps,
reset and state mutations invalidate outstanding plans. A continuation must
supply the same consumed tokens and pages with the expected content. Reassign a
live page only after an explicit successful copy. Restart at position zero for
a new sequence, even when reusing its request ID.

After a functional invocation, `last_metrics` reports kernel count, cycles,
logical runtime edge bytes, program and resident bytes replayed and peak live
logical bytes. Peak logical bytes count named values. They exclude Python
allocator overhead, temporary conversion copies and device SRAM.
