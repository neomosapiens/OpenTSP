# Version 2 deployment compiler

This opt-in path targets the synchronous OpenTSP ISS. Existing tensor, decoder,
collective and serving SDK APIs retain their original formats. Keep the old
bundle and drain any active invocation before switching readers.

Use the [installed example](../examples/pipeline.py) with the environment from
[installation](../installation/README.md). Set `TSPC_OPT`, `TSPC_SCHED` and `OTS_ASM` to
the installed executables. A multichip run requires an ISS binding that can
observe and drain receive records. Image replacement needs `replace_objects`.

```sh
python -m tspc.docs.examples.pipeline
```

## Compile and invoke

```python
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

job = DeploymentConfig(profile="mini", ranks=1)
artifact = compile_onnx("model.onnx", work_dir="objects", config=job)
with load(artifact) as handle:
    execution = handle.invoke(feeds)
```

Supply `feeds` as a dictionary keyed by source input name with exact NumPy
shapes and dtypes. Results are named arrays. `cycles` counts device cycles
only. Read `per_chip` and `receives` when the route exposes those observations.
An empty tuple on a legacy image means unavailable. Keep the returned
descriptor and its SHA-256 identity in a trusted location. Reopening a file
requires the original expected identity. The filename alone supplies no trust.

`compile_onnx` accepts a path or ModelProto. Use a path when tensors are external.
`input_shapes` maps names to fixed dimensions. Repeated names bind globally.
`tspc.variants.compile_family` accepts an iterable of such mappings and returns
a path and digest for `Family(path, expected_identity=digest)`. A family drains
and reloads when the exact stateless input signature changes. An unknown shape
fails before invoking a program.

`compile_stablehlo(text, weights=..., output_names=..., work_dir=...)` takes
a typed `@main`.

`compile_export(program, work_dir=...)` takes a `torch.export.ExportedProgram`,
or the bytes or path of a PT2 archive. The native importer reads it. Parameters,
constants and buffers that the program only reads become part of the bundle. A
buffer that the program updates is an input and an output. An operator without a
native form is replaced by PyTorch's own definition of it.

`compile_fx(module, arg_specs, examples, work_dir=...)` exports a module and
takes the same path. Each argument specification supplies name, shape, dtype and
role. Steps with the serving operators of `tspc.ops`, with a decoder, weights or
quantization, or on a kernel route use the StableHLO emitter in `tspc/fx.py`.

## Requests and planning

| Field | Meaning |
| --- | --- |
| `ranks`, `stages` | Logical participants and ordered pipeline stages. Set both to 16 for a 16-stage pipeline. |
| `owners` | Optional tuple of logical rank IDs, one per semantic operation after specialization. Inspect `tspc.semantic.import_program` to obtain that order. |
| `binding` | Optional permutation mapping logical ranks to allocated chip IDs. |
| `search_limit` | Budget on proposed cuts and concrete bindings. No optimality guarantee. |
| `objective` | `first-feasible` stops physical search at success. `cycles` compares the attempted legal placements. |
| `optimize` | Compile an optimized form too, and publish the one with fewer cycles. Off by default. Doubles the compilation work. |
| `max_vectors`, `max_states` | Bound vector expansion and the reference allocator's search. |
| `scratch_slots` | Restrict the direct reference allocator to one through four scratch vectors. |
| `state` | Ordered input and feedback output name pairs for `Session`. |

`optimize=True` removes repeated and dead operations, folds constants, cancels
transposes and fuses elementwise operations. It helps a program with redundant
operations. Most programs without them keep their cycle count. The bundle lists
the cycles of both forms under `attempts`. It needs the native pipeline, and
cannot be combined with `owners`, which name source operations.

The default `device-resident` policy permits source inputs, constants and public
outputs to cross the host boundary. Static packing may duplicate original
input lanes and unpack result fragments. The ISS performs all runtime
arithmetic. Compile-time shape expressions and fixed data slices may be folded.

| Route | Construction and limits |
| --- | --- |
| `reference` | Independent assembler path for same-shape nonempty F32 Add, Sub and Mul on the supported profiles. Each input and scratch slot uses four memory slices. Multiple computed returns get dedicated result words. Streams rows and can recompute values. Only `OTS_ASM` and the ISS are needed. |
| `static` | Typed device SSA, SIMD grouping, native scheduling and link checks. Large pure single-chip output sets can use a sequence of closed recomputations on one allocation. |
| `linked` | Stateless FX or StableHLO tensor, one chip per stage. The compiler uses propagated operator origins to place the live operations in order. One static system executes all stages with native link transfers. Requires unpinned ranks and equal `stages` and `ranks` above one. |
| `kernel` | Existing whole-tensor compiler for a single stage on one chip. A v1 manifest and preassembled objects are embedded. |
| `compatibility` | Requires `host-transfer`. The original graph executor can transfer intermediate data through host memory. Pins, state and multiple stages are excluded. |
| `auto` | The native pipeline from IR-0 to IR-4. It does not choose `kernel` or `linked` for speed: some of their results are not exactly rounded. The exceptions are below. |

`auto` uses the native IR-0 to IR-4 pipeline, with three exceptions that the
caller chooses: `policy="host-transfer"` runs on the graph executor, and
`scratch_slots` configures the reference allocator. A StableHLO module that
needs an adapter can also leave it. `CompiledDeployment.pipeline` names what compiled the bundle, and
`departure` gives the reason if `auto` left the native pipeline. Both are part
of the record's provenance, and admission refuses a record where they disagree
with its configuration.

The native profile floor is two matrix planes and sixteen slices per
hemisphere. `UnsupportedSignature` reports an absent lowering or target
signature. `ConflictingConstraints` indicates incompatible pins, ports or
policy. `PlanningUnresolved` preserves failed attempts and resource limits.
An `InvariantViolation` stops publication. The compiler reports `Emitted`.
The loader checks the pinned record, source-use ledger, target, native schedule
dimensions and capabilities before provisioning. It rechecks the driver
snapshot at launch. A failed device call fences the allocation. One case does
not: a program whose inputs are outside their valid range, such as an index past
the end, reports a `DeviceFault` with scope `request`. The deployment stays ready
and a stream stays at its cursor. The program writes new device-resident state
only if the request was valid.

`InvariantViolation` also reports a compiler tool that crashed. One tool run may
take one hour. `TSPC_TOOL_SECONDS` changes that limit, and 0 removes it.

`cycles` is the time in which the chips run. A program that needs a sequence of
images loads them again on every call. `Execution.image_loads` and
`Execution.image_load_bytes` count that traffic, and `evaluate(...)` gives
`reloaded_bytes`. The ISS has no model of the host link, so no time is given.

## Source scope

The ONNX vector rules target opset 18. An extent can be fixed, bounded, or
computed by the program. State the bounds of an input axis as a pair, for
example `input_shapes={"x": ((1, 8), 4)}`. Axes with one ONNX symbol are one
extent. One program then serves each size within the bounds. An input with
another size is a fault of that call.
A tensor with runtime extents is stored densely. Most reindexing and
elementwise rules walk it directly. An operator that treats the first axis as
independent rows runs once, at the bound. Each other operator runs once for
each value that its extents can take, and the live result is selected, so its
cost grows with the bound. The compiler refuses more than 4,096 combinations.
A size that the operator does not accept, such as a window wider than the
data, is reported as `invalid_shape` when it occurs.
A `Loop` whose number of trips depends on the data needs `sequence_capacity`,
the most trips that it can take.
A StableHLO program with `?` axes, such as one that JAX exports with a symbolic
axis, needs one static shape for each argument:
`compile_stablehlo(text, input_shapes=[(5, 4), None], ...)`. `None` keeps the
declared type. StableHLO's own rules carry the shapes through the program and
check its shape assertions. For several sizes compile one program for each.
Nodes of earlier versions are read as the first version with the same operands.
The table estimators of `ai.onnx.ml` (linear, support vector and tree models,
and the feature transforms on tensors) are imported as general operators.
`PROBIT`, coupled SVM probabilities, `OneHotEncoder` with `zeros=0` and the
operators on maps are refused. A call can leave out an input that has an
initializer.
A narrower opset 21 path covers projection graphs with signed INT4 constant
weights, INT8 quantization, dequantization, MatMul and selected pointwise
operations. Dequantized products follow the source floating-point graph.
For the native grouped integer composite, supply a `QuantizationSpec` and
named `weights` to `compile_fx` or `compile_stablehlo` with the `kernel` or
`linked` route. Use the matching native tools from this distribution. For
paged programs, the scheduler emits `link_dispatch` with chip, cycle and raw
instruction before paging. The compiler compares the remaining visible
instructions with that record. Admission replays the stored link events and
each invocation checks the observed receive multiset. The embedded v1 tensor
record has one launch group. Its launch count is independent of the ordered
logical stages in the v2 plan.
The two arithmetic contracts differ. The opset 18 rules
cover pointwise joins, typed casts, movement, gathers, ranking, reductions,
matrix products and explicit 2-D convolutions. The [older ONNX inventory](../onnx-opset18.json)
remains specific to that importer. A passing operator fixture does not give
a closure proof for every composition. Source indices and floating-to-integer
casts must be in their defined domains. Selection expects finite ordered keys.
Last-axis F32 TopK can use a bitonic sorting network with stable index ties
when a padded row fits one vector. Other selections use ordered comparisons.
Wide I64 movement, comparison, addition, subtraction and joins use paired
I32 words with explicit carry. F16 elementwise results round after each
operation. Static half sums and means use F32 accumulation and a final
conversion. Terminal packed F32 sums use lane accumulation followed by the
target vector fold. Numerical comparisons must account for these choices.

Predicated If requires equal result signatures. Loop needs a constant upper
bound and invariant carries without scans. Scan supports one forward leading
axis. Speculated bodies admit a small, pure list of total operations. Calls,
effects, unsafe loads and nested control in these bodies are rejected. Model
predicates stay on the device.

The `org.opentsp` ONNX extension at version 1 accepts `AllReduce`,
`ReduceScatter`, `AllGather` and `AllToAll` on uniform F16 or F32 data.
Set `ranks` in logical order and `vectors` per the [collective rules](../collectives/README.md).
Each tensor contributes one vector per row of the flattened chunks. Declare
typed results and explicit rank counts for gather and scatter. Each participant
must belong to the same stage. The group shares scheduling and memory with
surrounding arithmetic.

## Stateful decoder pipelines

Pass a `DecoderSpec` to `compile_fx` or `compile_stablehlo` for a single uncut
step with mutable KV and sequence state. The explicit signature selects the
native decoder path. The caller supplies a `QuantizedCheckpoint` as `weights`.
The example assumes a token-input step, matching example arguments and two
offline rotary tables supplied by the model adapter.

```python
from tspc.contracts import DeploymentConfig
from tspc.decoder import DecoderSpec
from tspc.pipeline import compile_fx

spec = DecoderSpec(
    layers=24, vocab_size=248320, slots=64, sequence_slots=3, context=32,
    derived_weights=("rope_cos_table", "rope_sin_table"),
)
index = compile_fx(
    step, step.specs, examples, decoder=spec, weights=checkpoint,
    config=DeploymentConfig(profile="test/w15", ranks=16, stages=16),
    work_dir=empty_directory,
)
```

`index` is a path to a portable decoder deployment. The first result of
the step must be the F32 greedy encoding of shape `[rows, 2]` or, with
`output_mode="full_logits"`, scores of shape `[rows, vocab_size]`. Return one
updated tensor per state argument in argument order. State remains in chip
SRAM across steps. The host supplies token IDs and control data including
positions, visible slots and page assignments. Reserve a null page and a
padding page within `slots`, and one padding sink within `sequence_slots`.
The [serving adapter](../serving/README.md) binds model semantics separately.

The supported configuration has one replica, one chip per ordered partition,
a static input signature and the first-feasible objective. Request equal
`ranks` and `stages`. Optional `binding` permutes physical chips. The native
placer estimates SRAM, keeps conflicting state accesses together and splits
large regions at legal Tile boundaries to reach the requested width.
`--pipeline-stages` selects this behavior in `tspc-sched --system`.
`--max-chips` alone only caps the allocation. A cut can be inside a layer.
Requiring a new chip for every layer would exclude embedding and head splits.

The index requires `synchronous_decoder_pipeline_v2`. The
`decoder_pipeline.trace.ranks` entries describe the half-open Tile intervals
and their physical chips, weights and pool accesses. The stage list has
one synchronized launch for the whole pipeline. The boundary list is empty.
The ISS driver must support `observe_link_receives` and `drain_link_receives`.
Admission replays link traffic and state ownership. Each invocation compares
the observed chip, cycle and port multiset with that replay, including after
a restart. The compiler does not prove every possible cut infeasible when
this search fails. This path uses the decoder slot protocol independently
of the tensor session journal below.

## State and evidence

Use `tspc.session.Session(artifact, journal, initial=state)` for a new stream.
Only the owning process holds the file lock and launches work. Pass
`cursor = session.cursor` and then `cursor, outputs = session.step(cursor, feeds)`.
A retry of the last predecessor with identical bytes returns the committed
response. A conflicting request fails. Every reopening advances the ownership
term. Keep each journal on a local filesystem with working file locks and
durable SQLite commits. Do not replace, copy or rename a live journal.

With `host-checkpoint`, state and output bytes commit together. Reopen without
`initial` to recover. Use `session.migrate(cursor, new_artifact)` for the same
semantic graph and checkpoint signature on a new profile or placement.
An interrupted intent requires reset. A fenced device requires reopening first.

With `device-resident`, any number of pairs stay in SRAM. The compiler gives
each state input fixed words for the whole program, also across the images of a
sequence and on several chips. The last step writes the new values over them, so
the program needs no copy through the host. State needs a fixed shape. It is not
available for a program whose inputs do not fit in SRAM together. The explicit
`route="reference"` supports one pair, listed last. Only public results return to the host. The journal contains no state
tensor. Allocation loss requires `session.reset(session.cursor, initial)`.
Direct migration, shared hardware allocations and cross-host consensus are
outside this implementation.

Use `tspc.evaluation.estimate(program)` for E0 counts, supply a configuration
for E1 logical payloads, use `evaluate(artifact)` for E2 plans with ISS
calibration, and `observe(artifact, feeds, scenario=name)` for an isolated E3
execution. `evaluate` and `observe` emit canonical deployment metadata (`profile`,
`requires`, `input_signatures`, `plane_hops`, and `evidence_domain="ISS"`)
sealed by `measurement`. `runtime_capabilities_record(source, ...)` serializes a
canonical capability snapshot from `ISSDriver`, a driver descriptor, or a live
`Loaded.capabilities` handle while rejecting unproved `overlap=True` flags when
`max_inflight < 2` or `buffer_versions < 2`. E3 observations include input,
output, and deployment identities and exclude host delays, traffic, network
contention, and cold installation. The separately installed configurator consumes
these observations offline; the compiler, loader, and direct `DeploymentConfig`
path never require or import `opentsp_configurator`.
