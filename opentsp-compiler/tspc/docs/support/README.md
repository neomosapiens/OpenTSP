# Supported subset and limitations

Support has three boundaries: the frontend must emit the operation, native
lowering must accept its exact dtype/layout/shape, and an execution fixture must
qualify that combination. Frontend acceptance alone is not a support guarantee.
The [inventory](../support.json) records these boundaries and source test entry points.
A case passing on one profile or model does not qualify every accepted graph.

| Surface | Current supported route | Boundary |
| --- | --- | --- |
| Named tensors | Static named f16/f32/i32 inputs and outputs via `tspc.tensor`; host feedback for recurrent graphs | One stage with a bounded cutter chip budget (default one); fixed positive shapes; no dynamic rank/control flow |
| Decoder adapter | `StepBatch`, fixed wave rows, explicit physical KV slots/page tables, optional sequence-state slots | Inputs must match compiled runtime arguments; outputs follow decoder modes |
| Dense decoders | Dense/GQA attention, RMSNorm/LayerNorm, RoPE, MLP and vocabulary projection fixtures | Reference model declarations and supported static layouts; embedding/sampling may remain on host |
| Recurrent/MoE decoders | Selected Qwen3.5, Kimi-linear and MoE fixtures | Specific composites, state layouts, router forms and meshes; not all such models |
| Elementwise | Selected add/subtract/multiply, comparisons, select and math decompositions | Device rounding and source-domain policy in [numerics](../numerics/README.md); no blanket IEEE library claim |
| Tensor movement | Reshape, broadcast, positive-stride slice, concatenate, static pad/reverse and selected transpose | Pad supports negative edges and interior gaps; reverse supports multiple axes; positive static local shapes and resource limits apply |
| Dot/reduction | Resident-weight matvecs, computed contractions with outputs chunked beyond VL, bounded general contraction normalization, add/max/min reductions | DEFAULT dot precision; normalized static layouts including unit/multiple/no contracting axes and nonleading batches; typed canonical reductions use static axes and a scalar literal/runtime initializer |
| Static windows | Bounded 1D/2D/3D convolution and canonical add/max/min pooling | f32 source arithmetic; DEFAULT convolution precision, feature groups, strides, padding/dilations/reversal; batch groups must equal one; no spatial sharding qualification |
| Static indexing | Constant-index StableHLO gather via bounded slices and layout restoration | f16/f32/i32 data, literal i32/i64 indices; starts clamp to fit the entire slice; operand batching dimensions and runtime indices reject |
| Collectives | Static `tsp_part` all-reduce, reduce-scatter, all-gather, all-to-all | Rank-one f16/f32 vectors; add/max reduction; fixed rank order/counts/topology |
| Partitioning | Transformer-like layer/residual spines and explicit stage plans | TP/CP power-of-two constraints; prefill CP with internal DP or explicit attention masks rejects; arbitrary DAG partitioning unqualified |
| Profiles | Machine JSON supplies lanes, SRAM, timing and link resources | Hardware floor: at least 2 planes and 16 slices per hemisphere; profile acceptance is narrower than arbitrary architecture support |

VL is the active profile's vector lane count, not always 320. Nonuniform f16/f32/i32
constants require a single-chip stage; transposes require compatible local shard
shapes. Positive static slice strides use the bit-preserving reindexer. Other layouts
need their own legalization and execution fixture. To bind a large or shared fixed
tensor externally, make it a function argument with `opentsp.role = "weight"` and an `opentsp.name`, and supply
it through the resident weight provider. This is a representation route; dtype,
layout and memory constraints still apply. Transposes folded into a resident linear contraction by FX and selected local
transpose fixtures do not establish every distributed transpose layout.

Static padding is legalized before partitioning into slices, scalar broadcasts and
concatenations. Reversal shares the native permutation reindexer with transpose.
Direct lowering of these operators requires replicated local tensor shapes;
nonreplicated layouts need separate qualification. Source legalization limits
expansion per source operation when an explicit budget is supplied, and rejects
dynamic/nonpositive geometry. The default has no arbitrary graph-size budget. The mini/ref native tests check negative/interior padding, fully cropped
inputs, multi-axis reversal, signed zero and NaN payloads in both lowering routes.
These limits bound compiler expansion; they do not guarantee a feasible schedule.

Convolution supports declared input/kernel/output dimension orders, including
channels-last layouts. Kernel weights above rank three are flattened into the
existing two-dimensional resident ABI by `compile_tensor_program` and reshaped
back before legalization. F32 operands retain f32 product/reduction semantics,
including the pointwise case; explicitly rounded operands can use native MXM. Non-default source precision requests reject.
Pooling supports one input and a canonical binary add/maximum/minimum body; it
includes the initializer once and uses that initializer for padded positions.
Base and window dilation remain distinct. These are bounded static kernel paths,
with fixtures identified in the inventory; whole vision/audio/diffusion models
and arbitrary spatial partitioning still require qualification.

The PyTorch importer emits these source operators for ordinary convolution with
optional bias, constant padding, flip and selected average/max pooling exports.
Average pooling preserves `count_include_pad` and divisor override; excluding
padding uses static valid-element counts. Pool indices, `ceil_mode` and transposed
convolution reject with explicit diagnostics. A composed convolution/ReLU/
average-pool/projection fixture runs through export, compilation, admission and
invocation against PyTorch. It is a small vision block, not a whole-model quality
or arbitrary-export qualification.

Small composed audio, diffusion-style residual and embedding kernels also have
independent source oracles. Audio combines depthwise/dilated convolution, pointwise
projection, residual activation, pooling and a final projection. Its current mini
schedule needs a three-chip budget; ref and `convert_src` use one. The diffusion
fixture composes grouped normalization, conditioning, SiLU, pointwise convolution
with explicit f16 operands, and a residual add on mini/ref. The embedding fixture
uses resident f32 weights, constant-index clamping and projection in both lowering
routes. These are selected kernels, with fixed inputs and declared numerical
thresholds, not whole-model quality or an efficiency guarantee.

`compile_tensor_program(..., chip_budget=N)` bounds native cutter allocation to
1–512 chips and defaults to one. Provision the actual allocation recorded in the
deployment, which may use a prefix of that budget. Compilation refuses a program
that cannot fit the budget; it cannot silently publish a larger allocation.

General f32 contractions use VXM products/reductions unless operands are proven
explicitly rounded to the MXM format. F16/FP8 storage uses resident matrix
instructions directly. Both paths preserve inactive rows and block assembly.
Independent mini/ref tests preserve f32 range through resident and runtime
identity contractions; explicit-f16 controls retain MXM behavior. Reduction order
and the cost of f32 fallback remain target dependent.

Tile MXM primitives enforce their own canonical zero output tails in scheduling,
including dynamic, resident, indexed and mutable-pool matrices. Source contraction
lowering also masks unused logical input lanes before multiplication. Direct
primitive tests qualify resident/dynamic/pool/indexed cases on mini/ref. The tiny
indexed install on mini exercises the pager's eager-prefetch fallback. These
fixtures do not establish feasibility for arbitrary indexed matrices.

General dot normalization groups batch/free/contracting axes with transposes and
reshapes before the native lane-oriented path. It preserves the existing resident
fast path. Normalization is structural; target SRAM/text limits still apply. DEFAULT precision uses
the documented MXM operand conversions and block accumulation; HIGH/HIGHEST and
explicit dot algorithms reject. An f16 source result rounds after accumulation.
Independent binary-fraction cases cover six geometries on mini/ref in plain and
explicit routes. Arbitrary-shaped runtime tensors use the named-tensor packing
wrapper; direct decoder inputs follow their shared leading wave-row contract.

Tile state reads honor their declared column/lane range, including KV reads
crossing vector chunks, and fill other result lanes with canonical zero.
Sequence state uses f16/f32 rows fitting VL and a consistent positive stride;
partial stores preserve the remaining logical lanes. KV storage uses f16 and
requires full, aligned write chunks. Indexed expert matrices require immutable
weight storage. Invalid state geometry, mixed storage layouts and mismatched
access types reject during verification. Pre-mutation reads retain their values
through later aliasing stores; grouped scheduling respects the same effects.

Source sequence-state composites preserve f16/f32 storage, singleton slot arrays
and scalar or multi-chunk values. Supported old functional `state_read` uses
can move before the update when their dependencies permit it. Divergent writable
versions, returning an older state handle and other unsupported post-update uses
reject; use separate resident arguments when independent versions are required.
The source tests compare repeated native steps with PyTorch and exercise an
admitted two-stage pipeline with imported/exported state and host forwarding.
Read-only sequence state retains its logical shape and explicit kind through
stage extraction. Lowering declares `tsp_tile.sequence_stride` on the resident,
so static loads do not change its storage into KV memory. Declared sequence
residents reject KV accesses and mismatched access strides. Admission checks
semantic storage kinds and local sequence geometry before loading artifacts.
The runtime roundtrip tests cover f16/f32 scalar-chunk and multi-chunk state, including
names ending in `_pool`; explicit sequence declarations take precedence.

Constant gather preserves declared offset and batch dimension order, including
index vectors before batch axes and implicit one-element index vectors. Negative
indices clamp under StableHLO semantics; they do not wrap as Python indices do.
The source tests retain reused index constants until their last gather and compare
signed-zero/NaN payload bits. Runtime row lookup has separate f16/f32/i32 computed-table and f16/f32/i8 resident-table
paths through `opentsp.read_rows`, with i32 indices. ONNX Gather normalizes valid
negative indices before the lookup. Native mini/ref tests cover repeated indices,
integer precision, signed zero and NaN payloads. General sparse access remains open.

## Dtypes by role

The component deliberately exposes a narrower ABI than the frontend's type map.

| Role | Public representations | Notes |
| --- | --- | --- |
| Decoder runtime vectors | f32 NumPy arrays | Actual argument specifications determine accepted dtype; no implicit invocation cast |
| Decoder physical indices | i32 NumPy arrays | Page tables, slots, lengths and selectors; these are address/control arguments |
| Named tensor inputs/outputs | f16/f32/i32 NumPy arrays | Preserve declared logical shapes; output names must be unique |
| Resident weights | f16/f32; E4M3FN weights where compiled | E4M3FN is `f8E4M3FN` in tensor specs, uint8 bytes at the provider boundary |
| Resident mutable state | f16/f32 where the compiled layout supports it | Export/import uses the logical state tensor layout |
| Inter-stage boundaries | Declared f32/i32 tensor data | Host-mediated forwarding; dtype and shape must agree at both ends |

BF16/i64/bool appearing in FX's type dictionary is not evidence of an executable
public ABI for that type. FP8 is a weight precision route, not a general host I/O
or mutable-state dtype. Unsupported combinations must reject at admission.

The [shape-family interface](../specialization/README.md) selects bounded, declared static
f32 specializations, with no resident state or data-dependent control flow.

## Excluded release claims

Unbounded/dynamic windows, arbitrary gather/scatter/sparse access, CNN/vision/
audio/diffusion whole-model support, arbitrary dynamic loops/conditionals/shapes, training,
autograd, optimizers and distributed training have no qualified public path.
The [compiled collective runtime](../collectives/README.md) supports bounded synchronous
communicators. Asynchronous collectives and a relocatable kernel-linking ABI
remain unsupported. Engine-neutral adapter stand-ins do not qualify an engine.
The [compiled SDK factory](../serving/README.md) has a bounded actual-vLLM campaign; its
report identifies the precise engine/SDK source combination. SGLang and other
serving configurations remain unqualified.

Physical-device ownership, reset/recovery and device identity attestation require
a separately qualified driver. The shipped path is an ISS path. Search costs and
simulator cycle projections are not measured physical throughput, and heuristic
search does not prove global optimality. See [testing](../testing/README.md) for exact levels.

## Checkpoint configuration admission

The dense Hugging Face mapper accepts the represented GPT-2/Llama/Qwen2/Qwen3/
Mistral-family configurations, with positive dimensions, divisible query/KV
heads, finite normalization/rotary parameters and even rotary head width.
GPT-2 requires tied embeddings, `gelu_new` and ordinary scaled attention; cross
attention, inverse-layer scaling and reordered/upcast attention reject.
Rotary families require SiLU, full default rotary embeddings, the family's
implemented bias policy and no active checkpoint sliding window. Ordinary
`rope_parameters` theta is normalized; scaled/extended rotary schemes and
conflicting declarations reject. Active Mistral sliding-window checkpoints
therefore need additional implementation before compilation. Configuration
validation remains active under optimized Python. Direct `ModelSpec` users are
responsible for the explicit source semantics they select.

The Qwen3.5 text-source mapper binds SiLU, bias-free projections, gated full
attention, f32 recurrent state, explicit layer ordering and default partial RoPE.
Unrepresented activation/bias/rotary variants refuse before source construction.
Embedding tying defaults to the HF text configuration's untied policy; conflicting
outer/text flags reject. Canonical configuration retains the positional sections
and these numerical policies for serving admission. Head-only outlined sources
may have zero layers. These adapter constraints do not restrict the general ONNX
compiler. Image/video inputs require their own source declaration.

Named I32 tensor results require `integer_tensor_results` in the deployment's
required capabilities. Their raw device words reach I32 arrays without floating
conversion. Selected wrapping arithmetic, signed/unsigned comparison, exact
constants, layout movement and I32-to-f32 conversion compose on mini/ref. Signed I32 division, typed reductions and I32 contractions have functional
baselines with independent native tests. I64 runtime data and other typed
combinations remain implementation gaps; this is not a complete integer ONNX domain.


## General ONNX and functional graph compilation

`tspc.onnx.import_onnx` imports ordinary static ONNX DAGs, inlines local functions,
folds compile-time metadata, preserves initializer overrides and records source,
opset and shape specialization identities. It does not recognize a decoder spine
or model family. Selected arithmetic, comparisons/Where, runtime Gather, Conv and
pooling, shape/layout operations and Cast lower through general StableHLO.
At each result the importer checks available ONNX type and shape information
against the emitted value. Compile-time evaluation precedes runtime decomposition
and tracks each result separately. For example, both pieces of a fixed Split can
supply exponents to different Pow nodes. Overridable graph inputs stay dynamic.
The importer validates attributes and reports the node and opset on refusal.
This is an implemented subset, not complete ONNX operator/type coverage.

ONNX 1.23.2 or later supplies standard schema-function expansion. A normalization
or activation function can compile through its primitive body without adding a
model-family rule or a separate kernel. Native mini/ref fixtures cover
LayerNormalization, GroupNormalization, RMSNormalization, tanh-approximate Gelu,
Swish, Mish, HardSigmoid, HardSwish, Softplus, LogSoftmax, LeakyRelu, Selu, Celu
and ThresholdedRelu. Each expanded primitive retains its ordinary dtype, shape
and attribute contract; these fixtures use f32 and do not qualify every schema
variant. `ConstantOfShape`, `Range` and `Ceil` currently require compile-time
inputs. `Pow` requires a uniform compile-time integer-valued exponent. Its f16
lowering rounds at the result, preserving the single source operation boundary.

Both ONNX and tensor compilation accept `topology_path`. Functional kernels
preserve that complete topology within `chip_budget`; a custom fabric requires
a topology-aware device driver at load time. A supplied topology no longer
disables automatic functional fallback.

The [functional runtime](../runtime/README.md#functional-tensor-graphs) executes a fixed
sequence of precompiled kernels when whole-graph compilation fails, and can be
selected explicitly. A balanced concatenate tree bounds phase arity. Native
branch/predicate tests qualify repeated execution and one shared allocation on
mini/ref; the preserved Conv/Relu/MaxPool/AveragePool/Less/Where/Add graph runs on
mini through this route and ref through the optimized route. These fixtures do
not establish arbitrary-shape tiling, i64/empty/control-flow support or full-model
qualification. Individual kernel resource/semantic failures remain compiler gaps.


Static permutations on the functional route use bounded native gather phases and
balanced joins. Exact reshape chains from the tensor ABI compose before layout
assignment, while retaining the result anchor required by stage extraction.
Concatenation flattens its operands before native layout assignment. For
nonleading axes, bounded device gathers restore row-major output order from the
joined operands. Pure Boolean/I8 movement preserves the canonical I32 transport
encoding without adding per-element decode/re-encode arithmetic. These are
device kernels; host transport does not perform tensor indexing or model math.
The preserved 3-by-321 half-precision mini-profile DAG regression executes and
matches all five ONNX outputs, including its integer and predicate results.
This closes that concrete placement failure; it does not establish every
shape/profile combination. The fallback's many phases incur substantial compile
and execution overhead, independently of whether a computation can compile.

## ONNX opset 18 signatures

The [opset 18 inventory](../onnx-opset18.json) records ONNX schema slots,
presence, implemented attributes, compile-time operand positions and data
examples. Slot numbers start at zero. Schema type variables describe the source.
The examples identify the data paths under test. They cannot be combined freely
with every optional operand, result, shape or attribute. Use
`tspc.onnx_contract.signatures(opset)` to inspect schema names and attributes
at another revision. The additional decompositions require opset 18 or later.
Later revisions need separate qualification.

Run the [stock ONNX example](../examples/onnx_qdq.py) in the installed environment.

```sh
python "$(python -c 'import importlib.resources as r; print(r.files("tspc")/"docs/examples/onnx_qdq.py")')"
```

It compares both the signed QDQ output and the residual branch with NumPy.
Use positive static extents and finite F32 data for the following decompositions.

| Operator | Implemented signature |
| --- | --- |
| Split, CumSum | Positive partition from fixed widths or num_outputs. Scan uses a fixed axis, including exclusive and reverse scans. |
| Sin, Cos, Erf | F32 polynomial approximations. Angle reduction targets moderate magnitudes. See [numerics](../numerics/README.md). |
| Einsum | Two explicit terms with distinct labels in each term, matching shared sizes and paired reductions. |
| ArgMax, TopK | Stable index ordering. ArgMax supports select_last_index. TopK requires fixed K and emits both results in sorted order. |
| GatherElements, ScatterElements | Fixed I32 or I64 indices with negative indexing. Scatter requires distinct destinations and no reduction. |
| QuantizeLinear, DequantizeLinear | Fixed positive finite F32 scalar or channel scales and matching explicit signed I8 zero points. Unsigned or blocked quantization is outside this path. |
| GlobalAveragePool, BatchNormalization | Spatial reduction, or inference with a single requested output and channel parameters. |
| Resize | Constant scales, nearest, half_pixel, round_prefer_floor. |
| ConvTranspose | Unit group, dilation and stride with explicit or zero pads and no output padding. |

Specializing a named ONNX input dimension binds every occurrence in the graph's
tensor inputs, intermediate declarations and outputs. Conflicting values for
the same name fail before broadcast inference.

Index selection uses device I32 with axis extent below 2^31. The functional
result adapter widens these exact indices to ONNX I64. Gather and simple views
can consume bounded indices directly. Gathering from an index tensor retains
I64 output semantics. Concat and Where preserve the same representation when
each data operand is a bounded index or a fixed I64 tensor within signed I32
range. Gathering from F32 data with those indices returns F32.
Folded I64 outputs fitting signed I32 use the same exact transport.
Cast before general arithmetic. Arbitrary
runtime I64 data requires a separate arithmetic and transport implementation.
