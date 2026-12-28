# Inspect structured computation

Run `--tsp-structure` on a checked [semantic program](../native-semantics/README.md)
to obtain IR-1. The native pass works on a copy. It publishes the copy
only after verifying all results, including those unused by the caller.
The operations describe logical iterations. [Physical placement and
scheduling](../native-program/README.md) require additional passes.

## Follow a computed table

This example adds two tables, selects rows with runtime indices, and
normalizes each selected row. The caller also returns the intermediate
table. Both the row count and the number of queries are dynamic.
Run in a writable directory with ONNX and the [native tools](../installation/README.md).

```bash
set -euo pipefail
python - <<'PY'
import onnx
from onnx import TensorProto as T, helper as h

def port(name, dims, kind=T.FLOAT):
    return h.make_tensor_value_info(name, kind, dims)

nodes = [
    h.make_node("Add", ["x", "delta"], ["table"]),
    h.make_node("Gather", ["table", "indices"], ["rows"], axis=0),
    h.make_node("Softmax", ["rows"], ["p"], axis=1),
]
inputs = [port("x", ["n", 8]), port("delta", ["n", 8]), port("indices", ["q"], T.INT64)]
outputs = [port("p", ["q", 8]), port("table", ["n", 8])]
model = h.make_model(h.make_graph(nodes, "query", inputs, outputs),
                     opset_imports=[h.make_opsetid("", 21)])
onnx.checker.check_model(model, full_check=True)
onnx.save(model, "query.onnx")
PY
"$TSPC_IMPORT" --format=onnx query.onnx > semantic.mlir
"$TSPC_OPT" semantic.mlir --tsp-semantics --tsp-structure --emit-bytecode -o structured.mlirbc
"$TSPC_OPT" structured.mlirbc --verify-roundtrip -o verified.mlir
"$TSPC_IMPORT" --structured-inventory > routes.json
grep -F '"tsp_struct.' verified.mlir | grep -E '^ +%'
```

The graph assigns IDs 0 through 2 to the inputs. The add reads 0 and 1
and defines 3. The indexed traversal reads 3 and 2 and defines 4. The
fold reads 4 and defines 5. The return reads **5, 3**, in that order.
The indexed operation keeps 64-bit logical indices, including when the
table fits a narrower device addressing mode.

## Read the program

| Record | Interpretation |
| --- | --- |
| `tsp.graph` | Ordered definitions, operand lists, lexical captures and source positions in the active revision |
| `tsp.slots` | Source position to compact SSA position for inputs and results. A hole has value −1. |
| `program` on a structured operation | Iteration domain, guard, typed parameters and computation. A scalar map also records the projection used for broadcasting. |
| `tsp.rules` | One rule per graph node, with result origins, arithmetic policy, strategy and effects |
| `tsp.lowering.contract` | Shape constraints, exact decisions, invocation obligations and ordered effects retained from IR-0 |
| `tsp.lowering.closure` | Typed helper signatures, region alternatives, immediate members and expansion height before any optional producer merge |
| `tsp.transform` | Correspondence from pre-merge operations and values to the merged graph |

Helper numbers are local to an operation. Inputs come first. Each step
appends its results to the list. For the fold above, value 0 is the
selected tensor. The maximum produces 1, the shifted exponential reads
0 and 1 and produces 2, the sum reads 2 and produces 3, and the division
reads 2 and 3 and produces 4. The maximum and sum keep the reduced axis.
The verifier rejects forward references, missing signatures and changes
to the ordered edges. Local functions can share a specialization.
Expansion heights decrease on entry to a child. A loop executes the same
body repeatedly and carries its values explicitly.

An imported state access contributes an operand position, resource ID,
incoming version and outgoing version to the owning rule's `tokens`.
A communicator access contributes its ID and two versions. A random
operation carries its one-element stream key. A merge may renumber the
owner but must preserve each resource and every version. Verification checks the original lowering
against the retained predecessor bytecode, then checks each use against
the transformation map.

## Check execution and effects

Use the test build to compare structured programs under both dispatch
policies. The numerical suites run the mandatory path with a trap for
optional provider requests and compare it to the selected path.

From the build directory, run
`ctest -R '^tspc-source-(numericnodes|expandedsteps|expansioncompare|halfexp|randomsteps|stablerandom)$' --output-on-failure --no-tests=error`.

For expanded functions, the first comparison checks every source result,
including calls inside the selected branch or each loop iteration. A second
source replay consumes the observed producer values. It checks data movement
byte for byte even after an allowed arithmetic difference. A copy that
silently restores the ideal value fails the second comparison. The two
checks both require exact shapes, decisions and integer results.

For `FlexAttention`, read `region_arguments` in execution order. Each
entry gives the modifier name, the number of completed source operations
on entry and the input tensor. The checker runs the source twice. It
checks the scores or probabilities against the independent calculation
and supplies the validated bytes to a local replay of each modifier.
This catches a changed mask or an inexact copy even when the public
attention result stays within tolerance.

Use `ctest -R '^tspc-source-(registeredsteps|estimators|modifiers|modcompare|recordcodec|textedges)$' --output-on-failure --no-tests=error`
to exercise registered domains, string operations and comparison controls.
Text tensors use `"dtype": "string"`, a shape and a `strings` array of
hexadecimal byte strings in row-major order. The array holds one record
per element, including an empty record for an empty string. A zero-sized
tensor has no records. This representation preserves embedded NULs
and never serializes object addresses.

The reference tests account for two properties of the pinned host tools.
ONNX 1.23.2 stacks scalar loop items as columns. The trace reconstructs a new
scan axis from the actual items. For half-precision exponentials, the tests
check rounding against scalar and extended-precision evaluation across all
finite nonpositive binary16 inputs. The original fixture outputs remain
part of the comparison.

### Replay a random stream

`tspc-ir-check` chooses a fresh invocation seed unless the test sets
`TSPC_CHECK_SEED` to an unsigned 32-bit integer. An explicit operator seed
takes precedence. Otherwise the replay adds the original stream key to
the invocation seed modulo 2³². This test policy uses a separate MT19937
generator per site. It records `[stream, seed, before, after]` in each
stream event. The cursor counts logical samples. Inactive branches produce
no events. Inference Dropout leaves its cursor unchanged. A second loop
iteration advances the same generator.

StableHLO `rng` uses one implicit stream per site for uniform and normal
samples. The explicit `rng_bit_generator` has ordinary SSA edges for
the key, counter and updated state. The observer uses Threefry2x32-20
or Philox4x32-10 and selects Philox for `DEFAULT`. The first 64-bit
state word is the key. The next word and optional third word hold the
low and high counter bits. Output uses the low bits of each block first.
The counter advances once per block, including a partial final block.
An empty output preserves the counter. The input state remains usable
by other consumers.

The direct Bernoulli operator emits a one with probability `p`. The
upstream expanded test graph contains `Greater(random, p)`. That graph
computes a different distribution. Its test follows the serialized operand
order. Keep it separate from the direct operator and never substitute this
expansion for Bernoulli.

These are logical replay checks. They do not qualify a physical random
generator or establish an execution path on the ISS.

### Check direct StableHLO

Use the pinned source checkout and its built `stablehlo-opt` and
`stablehlo-translate` tools. Run
`ctest -R '^tspc-source-(hlofixtures|hlocases|hlodecomp|hloquant|hlonested)$' --output-on-failure --no-tests=error`.
The fixture reader verifies the digest of 102 upstream files. It converts
the operands of each upstream check into ordered return positions and
runs the computation through import, semantics and structured lowering.
The comparison reconstructs typed constants from the observed results
and applies the original check operations, including their tolerances.

The inventory contains 560 sections. Of these, 502 have embedded checks
that can run without an external interpreter environment. They contain
513 expectations. The report lists the other 58 sections with their
required observations separately. Checks on a caller with an ordinary
decomposition also follow the invoked function, its arguments and
its returned values.

Only the test executable links the StableHLO reference library. It binds
direct leaf operations to live SSA values. The observer invokes each
map, reduction, window, sort and scatter body on its actual arguments
and lexical captures. The `region_arguments` records identify the start
of each body in the trace. The composed examples check duplicate updates,
out-of-bounds targets and stable ties independently. Its
observations establish logical values. Device execution requires
a separate trace of decoded instructions and the ISS.

### Follow exported tensor lists

Run `ctest -R '^tspc-source-(fxsteps|fxcompare|fxlists|routeinventory)$' --output-on-failure --no-tests=error`.
PT2 represents a projected item from a list result as a direct reference
to its position. The `list-broadcast` traversal associates each position
with its input range, the corresponding scalar or tensor and an independent
output shape. A shared scalar tensor has one binding for the whole list.
The `List` overload pairs inputs by position. A repeated tensor still
contributes one use per position.

The FX comparison executes the exported program end to end, then replays
each operation on the observed inputs. A movement must preserve the actual
bytes it received even if its producer used a permitted rounding. Output
positions bind exactly to the corresponding live values. Both executions
must agree on decisions.

### Inspect dynamic results and mutation

Run `ctest -R '^tspc-source-(fxgraphs|fxsymbol|fxrepro|fxout)$' --output-on-failure --no-tests=error`.
These tests use the public PT2 archive. They bind lifted tensors,
parameters and buffers in signature order. Compare an in-place buffer
write with the functionalized version that returns an updated buffer.
Each observation includes the buffer value and its version. For explicit
`out=` operands, the observer reads the dispatcher's writable aliases,
computes all results before committing them and writes through the original
view. Tests compare repeated writes, noncontiguous destinations and
separate value and index buffers.

For a nonzero query, the live row count flows through dimension reads,
predicates and assertions. A scalar converted to a rank-zero tensor
keeps its runtime value. Python floor division and remainder use the
sign of the divisor. Exported hints cannot supply these results. Other
examples compare empty split outputs, extrema with tied indices,
tuple projections and constant return positions, including `None`.

## Interpret coverage

`--source-inventory` enumerates source declarations. The separate
`--structured-inventory` query lists the direct StableHLO and export
traversal classes. A null entry has no such rule. A named entry still
depends on the exact operator contract, types and bindings. An opaque
custom call requires an explicit semantic implementation.

For ONNX, run the `tspc-source-portclosure`, `tspc-source-helperedges`
and `tspc-source-structuredpopulation` CTests. The first two connect
typed ports and check helper signatures in isolation. The third
reconstructs the lexical use lists of actual graphs from source bytes.
These checks establish different properties. They leave numerical
execution, device feasibility and service qualification to their own
comparisons.

For StableHLO, `tspc-source-hologrids` builds an IR-1 entry per
logical rank. It preserves the order of the upstream launch operands.
The test observer reads the first serialized program on standard input,
then the remaining programs in replica-major order from the directory
of the test case. It checks every module before starting the ranks. All
ranks participate in one process grid. Each returns a separate dispatch
history, trace and output list, including any outfeed payloads. The
StableHLO interpreter and this runner are test dependencies only.
Physical placement, progress and transport need separate ISS evidence.

The test observer reports a serving stage immediately after its value
is available. In the dispatch list, a positive step selects a one-based
position in the operation's stage list. Step zero records the completed
operation. Repeated steps correspond to successive rows, heads, groups
or experts. The trace keeps the final SSA result. For example, a grouped
linear invocation records the integer decisions, dot products,
weight-scaled values and running activation-scaled sums. The
`tspc-source-servingstages` test reconstructs these histories from eager
inputs. It compares decisions and copies exactly and checks the numerical
tolerance of attention and expert intermediates.

The ROI and global norm regression requires the CPU operators from
TorchVision matching Torch (tested with 0.28.0 and 2.13.0). ROI checks
cover scaled endpoints, clipping, empty bins and zero regions. The
logical norm observer evaluates the final power with a binary64 sum
operand and a binary64 reciprocal exponent. The independent check uses
TorchVision pooling followed by the vector norm in Torch.

For registered ONNX ML data, the test runner represents a map with a
`map` field containing a pair of typed vectors, keys first. Equal vector
lengths and unique keys are required. A sequence of maps uses the normal
sequence representation. Dictionary lookup follows vocabulary order,
dense conversion uses sorted integer keys and a sparse conversion uses
those keys as output positions. The predictor tests compare class labels
exactly, including the vote decision before probability calibration.
Raw pair scores and calibrated class probabilities have different
arities for four or more classes.

The structured inventory also enumerates the preview training
`Gradient` declaration. Its traversal name does not supply an executable
automatic differentiation rule. The logical training comparisons cover
the Adam, Adagrad and Momentum update operators. Preserve unexecuted
declarations in the breadth inventory separately from tested inference
graphs.

## Native device lowering

Run `tspc-import --format=onnx` and send its result through `tspc-opt`
with `--tspc-machine=mini --tsp-semantics --tsp-structure --tsp-distribute
--tsp-tile --tsp-schedule --emit-bytecode`. Use the same machine with
`tspc-sched - --machine=mini -o run.ots --manifest run.json --ots-asm
"$OTS_ASM"`. Set `OTS_ASM` to the assembler binary and use the matching
specification directory and Python ISS bindings for device tests.
Repeat with `ref` to exercise the 320-lane target.

The physical pass walks the scalar program of each structured map.
It projects operands into vector windows and emits an SSA value for
each scalar step. The argument order, rounding points and public
output ordinals survive lowering, including repeated uses and aliases.
The first device regression covers aligned static windows of f32, f16
and i32 with addition, subtraction, multiplication, negation, absolute
value and copy. Its second path enables the merge pass. The test loads
the manifest preloads and supplied inputs, runs the assembled ELF, and
checks live output bytes against the independent ONNX reference. The
full set of required device strategies remains under qualification.

For a broadcast, convert each output lane to its coordinate, apply the
input strides with zero stride on singleton axes and resolve the flat
source offset to a window and lane. `DeviceLanes` first gathers one copy
of each distinct element with shifts and masks. Each subsequent round
copies only the initialized lanes of the previous round and doubles
their multiplicity up to the requested count. With L lanes, at most
ceil(log2 L) rounds follow the initial gathers. This preserves payload
bits and keeps shifts within the vector width. Full splats may be shared
inside a single block. No operation consumes unassigned tail lanes as
valid data. The native `--tsp-compile` driver and the explicit pass
sequence use the same dialect dependency closure.

### Vector bindings and integer precision

The manifest uses vector ABI version 2 when a public logical port is a
predicate or a 64-bit integer. In this version each physical binding
is `[logical ordinal, element offset, valid lane count, word ordinal]`.
All ordinary words have ordinal 0. Each i64 window uses two i32 vectors,
low word first. Logical Boolean values occupy one i32 word with values
0 or 1. Read the type table even for empty tensors. Earlier f16, f32 and
i32 interfaces keep the three-field version 1 binding. Physical port
order matches manifest home order, including aliased public results.

The mandatory device arithmetic uses unsigned low-word carries and
borrows with signed high-word ordering. Product high words combine
four unsigned 16-bit partial products and the two cross terms. The
integer-to-float path in the half-word extractor first clears all low
16 bits. Each remaining signed value and its power-of-two rescaling
are exactly representable as f32. The final mask removes signed
extension. The encoding keeps the original 64-bit two's complement
value throughout. `tspc-source-devicewords` compares all eight mixes
of initialized and runtime inputs for each of four types in both
opsets. Additional boundary values use raw and typed initializers.

### Checked device lookups

The mandatory Gather implementation normalizes negative indices against
the selected logical axis and checks the original full-width value in
the interval `[-extent, extent)`. It scans valid static candidates from
the computed table and selects by device comparison. This costs one
candidate pass per axis element, with no table placement or initializer
requirement. Empty queries leave the status clear. Padding never
participates in the check.

When `vector_abi.status` is present, its `result` indexes an extra
physical result home after all public payloads. Read the i32 at `lane`
after device completion. Zero indicates success. Code 1 indicates an
index outside its axis. Discard payloads and withhold state commits on
failure. The device computes this terminal status. The controller
receives no intermediate predicate or index to evaluate. The
`tspc-source-devicegather` test reuses identical images for changed
inputs and for invalid indices whose low words would be legal.

### Shape specialization and model data

The `--tsp-semantics=bind=0:2x3;1:3` option binds two argument shapes.
Quote the option in a shell. Repeated symbol, rank and interval checks
apply before the resulting facts are used for placement. The native
planner resolves current SSA identities through the verified merge map.

A runtime Reshape can change rank, with the shape vector length known
from invocation metadata. Data storage retains its original volume.
For a positive volume, the device starts with that volume as the only
possible remaining product. Each supplied dimension consumes one
factor. An inferred dimension consumes no factor and takes the final
remainder. At most one dimension can be inferred. A zero volume requires
a zero product or a uniquely inferred zero. This construction checks
the full request without multiplying arbitrary input words. Shape and
Size observe the resulting dimensions and volume. Code 2 in the
terminal status table indicates an invalid shape. The table names
only checks emitted for the image.

### Instruction paging

IR-4 includes the queue fetches, stream reads and `page_fragments`.
Each fragment identifies its symbol, queue, block, fetch cycle, slice,
address and word count. The assembler emits an initial instruction
queue and the remaining text is supplied by the manifest. Load all
`text_words` before executing. An initial queue alone cannot reproduce
a paged program.

The ISS regression disassembles the ELF, combines the per-queue prefix
with the actual instruction words in SRAM order and disassembles the
recovered program. It verifies the decoded operation, queue and cycle,
the full encoded words and final page padding, the fetch arrival
deadlines and occupied memory slots. Corruption checks delete a load,
alias two text locations, flip a page bit and omit a fetch. The test
also exercises both mini and ref with the same model data and with
changed shape requests on the original image.

### Runtime dimensions and page placement

The vector ABI uses version 3 when a public result has a variable
extent. Its descriptor includes the element capacity, the logical
shape with each unresolved axis set to `-1`, and triples of axis,
low-word result ordinal and high-word result ordinal. Return homes
are ordered by payload, then extent pairs in public port and axis
order, then terminal status when present. Read status before using a
payload. Check the signed extents and their product against capacity.
The initial coordinate compactor counts active elements by exclusive
prefix and writes each coordinate at `axis * count + prefix`. The device
returns the actual count. Unwritten capacity remains zero.

Version 4 retains these payload, extent and status bindings and adds
`output_tree` for container results. Each preorder entry has three
fields, the kind (0 tensor, 1 sequence, 2 optional), flat port ordinal
and number of direct child slots. A tensor has no children. A container
owns one scalar i64 port with its runtime length, followed by its child
subtrees. Only roots carry original output names. Use the length to
distinguish a present empty tensor from an absent slot. Reject a length
outside the allocated slots or an optional length above one.

For a variable split, IR-3 tests the full signed width or each prefix
against the remaining axis length on the device. It packs live elements
in row-major order, zeros inactive capacity and returns the live axis
for each slot. Nonpositive scalar widths, negative vector entries and
incorrect totals produce status 2. An implicit unit split has a fixed
number of children and can remove the split axis.

The scheduled record includes the per-queue fetch reservations in
`fetch_density`. If a dispatch or text allocation fails, the scheduler
can reserve more fetch cycles, place blocks earlier subject to queue
capacity and use unallocated bank-1 space above all data allocations.
Each retry starts from a fresh resource ledger. Assembly restores the
verified reservations. When reducing the initial image, capacities
with identical complete-parcel boundaries at every iteration share
one trial. Exhausting these local alternatives still leaves the
joint feasibility problem open.

### Projection and storage

For static reindexing a live result position identifies an operand
slot and a checked row-major element offset. This applies across tile
boundaries and across all results of a partition. The compiler reads
indexing metadata using the source slot table, including absent
optional inputs. A literal and a computed constant can both establish
an index. The semantic analysis records exact integer results of shape
queries, slices, lossless casts and arithmetic when the operands and
result are representable. The lowering remaps each fact through the SSA
merge table, checks its length and rejects disagreements. Reading a
later storage generation discards the earlier payload fact. An unknown
operand keeps its runtime value. Data and runtime fill values stay in device
homes. Equal projections of immutable operands in one block may share
a vector only when every input word and lane matches.

A scheduled program records `reuse_values`. With reuse, a temporary
becomes available after its final scheduled read. Arguments and public
results remain pinned. Assembly uses the recorded policy. The ISS
checker compares every ordered argument and result location, including
aliases, with the IR-4 bindings before loading. An instruction-free
return must reference input or constant storage for every nonempty
result and have no decoded work. Strided source views are compared in
logical element order, down to the sign bit of zero.

### Spatial windows

A convolution output selects its group, input channels and spatial
taps. A transposed convolution inverts each step and skips positions
between input coordinates. For each tap the compiler builds a mask
for cells inside the source. The device forms products and accumulates
only valid cells. Integer filters subtract input and weight zero points
before multiplication. A quantized result applies scales, rounds to
nearest even and saturates after adding the output zero point.

Pooling uses the same projections. Explicit padding participates in
the mean divisor only when requested. A maximum tracks its first
winning position, including when every value equals the lowest
representable value. Column-major ordering changes the spatial
part of the index while keeping the batch and channel prefix.
Run the upstream and independent checks with
`ctest -R '^tspc-source-(deviceupconv|devicepoolnd)$' --output-on-failure --no-tests=error`.

### Products and reductions

For Softmax before revision 13, the specified axis starts a flattened
suffix. Starting at revision 13, each reduction spans only that axis.
Subtract the row maximum before exponentiation. LogSoftmax subtracts
the log of the shifted sum from the centered value. The device keeps
intermediate rounding boundaries of a decomposed Softmax.
`deviceupprob` covers the upstream cases and `devicesoftmax` distinguishes
the two axis rules and tests large offsets.

The static product path assigns labels to operand axes. Matrix rank
promotion, transpose flags and explicit or implicit Einstein notation
produce the same iteration space. Free labels select the destination.
Contracted labels advance in a fixed order. Repeated labels add their
strides and broadcast axes contribute zero. A zero-length contraction
initializes each result without reading a nonexistent operand. The
affine path applies alpha and a projected, beta-scaled bias after the
sum.

The fold path resolves axes through parameter slots, checks the result
shape and advances each reduction in row-major order. An extremum can
carry a full-width index or its winning position mask. A scan includes
each update according to the output coordinate, direction and exclusive
flag. These paths use FP32 accumulators for half inputs and explicit
integer word arithmetic. Their tests exercise exact output bytes for
the covered inputs. Broader precision, dynamic axes and joint placement
remain separate obligations.

### Integer storage and conversion

The logical type in `vector_abi` distinguishes signed and unsigned
integers. A value narrower than 32 bits occupies a sign-extended or
zero-extended I32 vector. The one-bit Boolean representation is 0 or 1.
Unsigned 32-bit words keep all bits. For both signed and unsigned 64-bit
values the low word precedes the high word. A logical integer other
than signed I32 selects the word-aware ABI.

After narrow arithmetic the compiler discards excess bits and restores
the canonical extension. An unsigned comparison rotates the high-order
bit before signed comparison. Conversion to Boolean tests both words
when present. The float-to-signed-integer path adjusts a nearest-even
device conversion when the rounded value moved away from zero.
`CastLike` obtains the target type from the second operand. That operand
need not be broadcastable to the value and may have zero elements.

### Static instruction images

A straight-line tile program may span several instruction images on
one chip. The scheduler cuts at operation boundaries when a single
image cannot fit the text or when the program exceeds the automatic
size threshold. A positive `--tsp-schedule=image-limit=N` also caps
the operations per image. A failed placement can retry with smaller
intervals. Exhaustion of these retries leaves feasibility unresolved.

Each IR-4 image covers a half-open range of operations. A live entry
records the global SSA number (arguments first, then results in order),
SRAM address and slices. The next image pins that storage. Its text,
new constants and temporaries cannot displace the inherited value.
The last use of an externally returned value includes the terminator.
The verifier reconstructs the ranges, dispatches and bindings.

For a sequence, `tspc-sched` emits `opentsp.image-sequence.v1` with
ordered assembly, preload records and live tables. Only the first
image accepts public inputs. Only the final image exposes outputs.
`Machine.run_images` checks the sequence and plans static uploads
before the first launch. It keeps the same ISS chip across launches,
without reading model values or choosing an image from model data.

### Ranked results and dynamic maps

The pair-ranking operation carries values, comparison keys and original
axis positions through a bitonic sorting network. A comparator uses the
original position for ties, including equal zeros and pairs of NaNs.
Floating keys place NaNs above infinity. A power-of-two row can span
several vectors. Non-power-of-two rows add sentinel positions after all
real positions in the ordering, even when their keys tie. The original
words supply the payload. Runtime K is checked as a signed 64-bit value
and determines the packed output offsets and both extent descriptors.
Invalid lengths return shape status 2.

A compact tensor's capacity describes storage. Its runtime dimensions
determine the result of `Size` and the live part of each subsequent
operation. A pointwise operation joins the operand dimensions on chip.
Equal extents and singleton expansion are valid, including expansion
from one to zero. The compiled program checks other pairs before
publishing success. Device indexing uses the actual row strides of
each operand. Every inactive output word is zero. The current bounded
broadcast implementation uses 32-bit lane addresses.

### Quotients and integral rounding

VXM has no binary32 division instruction. The mandatory quotient
implementation normalizes significands, then obtains quotient bits
by comparing and subtracting a doubled integer remainder. It stops at
the least representable result bit and uses the remaining fraction to
round ties to even. A rounded carry can cross a binade, including
the subnormal boundary. Signed zero, nonfinite operands and division
by zero have explicit device selections. The half path widens the
operands and narrows the result. It preserves a selected NaN and
restores the negative invalid-operation NaN after VXM conversion.

For floor and ceiling, the program adjusts the nearest integral result
on just the lanes where it lies on the wrong side. Inputs beyond the
last fractional binade bypass integer conversion. A zero result retains
the sign of the input.

### Wide integer shifts and casts

A lane-specific shift selects from fixed shifts by powers of two. For
two words, each stage transfers the crossing bits before discarding the
shifted word. The guard reads the entire unsigned shift count. Bits
discarded by a logical right shift are cleared before scaling. The
compiler splits large integers into exactly representable parts before
using VXM power-of-two floating-point scaling.

The full-width integer to binary32 path normalizes the magnitude and
retains every discarded bit until it decides how to round. A nonzero
low word can move the magnitude above a midpoint. Conversion back to
an integer shifts the significand according to the exponent and
applies the sign after truncation.

### Double-width floating data

Binary64 inputs, literals and results occupy the same two-word vector
layout as 64-bit integers. The ABI distinguishes the logical type as
`f64`. Add and subtract compare magnitudes, align the smaller operand
with a sticky low bit and preserve three rounding positions in the
intermediate sum. Cancellation normalizes up to the least normal
exponent. A final ties-to-even step produces the two result words.
Ordered comparisons handle opposite zeros and exclude unordered pairs.
Binary32 conversions account for the changed exponent bias and the
precision available in subnormal lanes. These operations use ordinary
target instructions for each lane.

### Runtime sequence capacity and Range

`CompileOptions::sequenceCapacity` requests a storage bound for a
sequence whose size depends on model data. The equivalent pass options
are `--tsp-compile=sequence-capacity=N` and
`--tsp-tile=sequence-capacity=N`. The bound is part of the checked
physical layout. Zero permits an empty sequence. The default of −1
leaves the bound unspecified. An unresolved storage request remains a
compilation gap. Supplying a bound does not change the source operation.

For `ConstantOfShape` with dynamic axes, the bound is the element
capacity of the flat generated sequence. Validate all signed i64 axes,
including fixed dimensions, before accepting a payload. A negative
extent or fixed-axis conflict produces status 2. A nonzero volume
outside capacity produces status 3. A zero axis cancels the product
even when the preceding dimensions would have overflowed it. All
inactive elements are zero. With a fixed output shape the device still
checks the incoming extents and uses the known allocation.

For `Range`, the compiler subtracts limit and start in the declared
type. It converts the distance and step to binary32, divides and rounds
toward positive infinity, then clamps the length at zero. The carry
uses a single addition in the declared type at each position across
all vector and image boundaries. A dynamic result includes a full-width
length and zeroed inactive elements. Nonfinite counts, unrepresentable
counts or a mismatch with a statically declared length report status 2.
Exceeding the requested capacity reports status 3. Neither failure
publishes a successful result.

### Lexical regions on one device

Each invocation of a region binds its arguments to the current device
values. Captures resolve in the enclosing scope. The compiler uses
the resolved dimensions for strides at that invocation, including
calls with the same rank and different extents.

An `If` evaluates both pure arms under complementary predicates.
The enclosing predicate also guards each arm's errors. Each result
slot selects its payload and runtime dimensions together. A short
arm has zero padding up to the join's storage capacity.

A bounded `Loop` uses the literal trip count, the sequence capacity,
or the smaller of both. Each iteration checks the full trip count
and continuation predicate on the device. The next body sees the
preceding body's output shapes. A separate selection preserves the
last live carry, including the initial value for zero iterations.
The scan length counts only live iterations. A live continuation
beyond the bound reports status 3.

For `Scan`, each input selects its own axis and traversal direction.
The compiler checks equal traversal lengths, passes the current
slices and carries to the body and stacks each output along its
declared axis in its requested direction. This path needs resolved
input dimensions and uniform output slices.

### Persistent arguments

The physical compiler follows the checked storage access records.
It resolves each read by resource and generation. A functional return
can publish a new generation. An in-place operation can publish a
generation even if its SSA result is unused. A clone retains the
value at its own read. The optional merge map translates the access
sites into the current operation numbering.

The vector ABI's optional `state` array records pairs of logical input
ordinal and final generation. This includes caller-owned inputs that
the program mutates. Initialize their argument homes once at the start
of a history. Each successful invocation writes its successor into
those same homes. The next invocation only needs new ordinary inputs.

A single `tsp_tile.commit` immediately precedes the return. Each
operand pair binds one persistent entry vector to its successor. The
scheduler copies any old value needed as a returned snapshot or as
another destination's source before the first write. All destination
addresses are distinct. When the program has device error checks,
lane zero of the final status selects either the whole new state or
the unchanged argument vectors. The caller may read snapshots and
state for validation without feeding observations into the next call.

For a permutation the device lowering composes the logical index
order with the source view's element addresses. A complete writable
permutation has an inverse. It scatters a new generation into backing
order before subsequent aliases read it. A clone or an allocating
reshape starts a new cell. The same rules span vector boundaries
and partial final vectors.

### Indexed serving operations

A module may retain private StableHLO decompositions alongside its
public entry. On one chip all private block arguments belong to the
same rank. Public argument ordinals and lexical SSA numbers are
distinct and the layout binds them explicitly.

`read_rows` and `state_read` share the leading-axis gather lowering.
`state_write` and `kv_write` normalize the full signed index and
apply row updates in source order. The final occurrence of a repeated
slot wins. A lookup outside the table reports status 1. A returned
functional update owns its successor independently of its parent.
Two writes from the same input can produce different successors and
a later read can still observe the input. Only actual mutations publish
persistent argument updates.

### Selection, rotation and grouped integer projection

The paired sorting network also drives vocabulary selection and
top-k masks. It keeps source indices through every comparison, then
interleaves the winning value and index or tests membership in the
selected positions. A rotary operation computes each partner position
within the head, including partial prefixes and interleaved tails.
Each lane forms the two products before adding.

The mandatory grouped linear implementation assigns one output
element to each live lane. The device accepts signed codes and
per-group scales. A fixed activation scale uses the supplied scale
and reciprocal. Dynamic policies find an absolute maximum per row or
per group, multiply by the binary32 value of 1/127, clamp to at least
2⁻¹²⁰ and square the binary32 reciprocal square root. Each activation
then multiplies by its reciprocal and rounds to nearest even with
limits of −127 and 127. Each group accumulates integer products modulo
2³². The signed result converts to binary32, multiplies first by the
weight scale and then by the activation scale and adds in ascending
group order. These vector operations accept runtime weights. They do
not require a specialized matrix kernel.

### Attention and expert mixtures

The vector path assigns each lane to a batch element and query head.
Grouped queries share a key and value head. For paged attention each
logical token selects its page on the device. The compiler generates
only valid physical offsets. A live position with no matching page
reports status 1. A negative length or a length larger than the table
reports status 2. Inactive page numbers cannot generate an error.
An additive mask of negative infinity excludes the position and zeros
its value before the value product, even if the pool contains a NaN.
Sink variants include the sink in the maximum and denominator only.
The dual-pool variant traverses both pools in order. Division packs
several score vectors together and rounds each normalized probability
before accumulation.

The expert mixture computes paired gate and up products, applies the
specified clamps and activation, then accumulates the down projection.
It reads routing weights at execution. The pre-scale flag puts each
routing multiply before activation rounding or after projection.
The half-rounding policy rounds the input and hidden values separately.
All experts contribute in source order.
