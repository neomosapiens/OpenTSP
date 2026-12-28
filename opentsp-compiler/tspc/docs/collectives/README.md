# Compiled collective programs

`CollectiveLibrary` compiles and caches fixed collective specializations, then
loads synchronous communicators on the shared OpenTSP runtime. It supports
all-reduce, reduce-scatter, all-gather and all-to-all with f16/f32 rank buffers.
This interface is separate from decoder/tensor deployment versions 0.1/0.2.

```python
import numpy as np
from tspc.collective_runtime import CollectiveLibrary, CollectiveSpec

library = CollectiveLibrary(
    "/path/to/collective-cache",
    tspc_opt="tspc-opt", tspc_sched="tspc-sched", ots_asm="ots-asm",
    max_specializations=8, max_vectors=16,
)
spec = CollectiveSpec("all_reduce", chips=[1, 0], vectors=2,
                      profile="mini", dtype="f32", kind="add", tree="linear")
communicator = library.load(library.compile(spec))
try:
    buffers = [np.ones(shape, np.float32) for shape in spec.input_shapes]
    result = communicator.invoke(buffers)
    assert all(np.array_equal(value, np.full(shape, 2, np.float32))
               for value, shape in zip(result.outputs, spec.output_shapes))
    print(result.cycles)
finally:
    communicator.close()
```

Chip order is rank order. Each rank supplies one ndarray of the exact declared
dtype and shape. All-reduce inputs/outputs have shape `[vectors, VL]`.
Reduce-scatter outputs and all-gather inputs use `[counts[rank], VL]`; the opposite
side uses `[vectors, VL]`. Counts sum to vectors and may include zero owners.
Omitted counts divide the total evenly, giving the first ranks any remainder.
All-to-all buffers have shape `[ranks, vectors, VL]`: input segments select the
destination rank; output segments select the source rank. Results own their
storage. Input buffers are snapshotted before device writes.

A specialization fixes the operation, rank order, count, dtype, profile,
reduction policy, algorithm and complete local topology. Changing any of these
requires another specialization. The default library bounds are 32 entries and
256 vectors per specialization; expanded I/O is also bounded to 65,536 vectors.
The cache uses validated atomic publication and revalidates every hit. Corruption
refuses reuse. Compiler binaries, Python compiler sources, machine tables, SDK profile, reference assembler
and encoding identities contribute to the key. Cache entries contain
`collective.json`, indexed artifacts, native L1, system manifest and stage plan.
These hashes detect changes; they do not authenticate an untrusted publisher.

A communicator exclusively owns its loaded workspace. The caller must allocate
nonoverlapping physical devices across simultaneously loaded communicators.
Calls on one communicator must be serialized. A stopped run, invalid readback or
cycle mismatch fences it until close/reload. Invalid buffers fail before writes
and leave it usable. Close is idempotent; cleanup exceptions are reported.
Calibration and invocations use the same device boundary. Reported cycles are
ISS/device cycles, not wall latency or physical throughput.

`compile(spec, topology=graph)` accepts an explicit static local topology.
All topology nodes, including idle/relay nodes, belong to the allocation.
`load(artifact, allocated_chips=ids, topology=physical_graph,
device_driver=factory)` uses the same synchronous DeviceSystem protocol as
[ordinary bundles](../runtime/README.md). Nonidentity allocations require a matching
physical topology. Custom local graphs require a topology-aware factory; the
default ISS supports its default graph for the compiled chip count.

Selected qualification covers all four operations on mini/ref with f16/f32,
permuted ranks, uneven/zero owners, repeated calls and independent oracles.
Gather/all-to-all preserve transport bits, including signed zero and quiet NaN
payloads. Linear reduction folds left in rank order. Balanced reduction pairs
adjacent ranks at each level and carries an odd tail to the next level. Each
combine rounds to the declared f16/f32 dtype; algorithms preserve this order.
Cancellation, overflow, subnormal, signed-zero and NaN controls supplement the
ordinary finite fixtures on mini/ref. Arithmetic
NaN behavior follows [numerical policy](../numerics/README.md). This does not qualify every
profile/count/topology combination or a physical collective transport.
