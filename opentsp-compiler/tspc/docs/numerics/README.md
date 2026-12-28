# Numerical policy

There are three different comparisons: source semantics versus lowered L1,
L1 versus native device execution, and model output versus a chosen quality
reference. Passing one comparison does not replace either of the others.

## Device arithmetic

`tspc.tile_ref` defines the executable L1 twin using the pinned OpenTSP numerical
routines. f16/f32 lane arithmetic uses round-to-nearest-even, preserves subnormals
and canonicalizes NaNs. Device max/min use maxNum/minNum behavior. Transcendental
instructions follow the OpenTSP numerical reference. The compiler may compose
several such instructions to implement one source operation; the composition
need not be correctly rounded as that source operation.

MXM f16 dot products sum exact products and round once to f32 for a hardware
block. Larger dot products combine block results in the emitted order, with
rounding at those boundaries. Inputs may be explicitly converted to the compiled
weight precision before multiplication. Reduction order is part of L1 semantics:
superlane folds and whole-vector folds use the fixed sequence in `tile_ref`.
Collective add uses the declared linear/balanced tree and chip ordering. Changing
blocking, profile, partitioning or reduction tree can change floating-point bits.
There is no cross-profile bitwise-reproducibility promise.

Generic F32 reductions distinguish lane and leading axes. A lane-axis sum first
folds vector chunks lane by lane, then uses the profile's superlane/vector fold.
A leading-axis sum combines adjacent vectors in a balanced binary tree, carries
an unpaired vector to the next level, and folds the source initializer once.
The Qwen DeltaNet source expresses its four-tap convolution as products followed
by this leading-axis reduction. The third nonzero history item can distinguish
that tree from a sequential window fold. This differs from the separate static
convolution legalizer's window-order expansion. Independent references must
follow the arithmetic of the actual source operations and lowering route.

The native route (`tspc-opt`, `--tsp-tile`) uses one tree for the members of a cell in every reduction, Softmax
sum, normalization statistic and contraction: neighbors are combined, and a value without a neighbor goes to the
next level. The order of the members is their row-major order. How the members lie in vectors does not change the
tree. Two sums differ: a prefix sum adds in order, and a sum of a whole F32 tensor of at least eight vectors adds
the vectors first. `tests/test_fold_routes.py` compares the bits.

Plain paged attention packs KV features in `[KV head, feature]` order across
physical vector columns. A head crossing a VL boundary combines separately
rounded QK block results (`add(sv, part)`). Queries and softmax probabilities
stay F32 under the F32 reduction policy
queries, F16 KV pools, and F32 softmax (and `Source/Composite.cpp:157` /
`ServingABI.h:63` enforce F32 queries on paged attention).

In current native lowering (`LowerGeneral.cpp` `scoreResidentPool` and
`prefillRingCP`), F32 queries are evaluated via exact 1-row-at-a-time streaming
VXM `LoadOp` + F32 dot products masked strictly to `[active0, active1)`. This
preserves full 24-bit IEEE F32 per-lane precision across mixed-magnitude queries
(e.g. `q=[2^60, 1, 0, 0]`, `k1=[0, 4, 0, 0]` giving `0.880797`) and 24-bit
cancellations (e.g. `Q=[8392705, 8392704, 0, 0]`, `k1=[1, -1, 0, 0]` giving
`0.622459`), and prevents `0 * NaN` / `0 * inf` leakage from inactive sibling KV
heads. Full-active `f16` query slices (`active0 == 0 && active1 == cols`) keep
direct `tile::MatvecOp`, while slices with inactive sibling/padding lanes use
the masked streaming path.

The legacy two-half F16 query helper (`split_half` in
`tests/reference_numerics.py:157`, documented with
`2^(14 - e)` scaling) keeps only ~22 bits relative to the largest lane in the
vector and drops smaller mixed-magnitude lanes and 24-bit cancellation residuals.
That helper remains separately assessed for existing offline tests without
altering the helper or old policy. For the probability broadcast of the
per-KV-head lowering and weighted-V MXM products, F32 probabilities in `[0, 1]`
still split into two F16 parts, `hi = f16(x)` and `lo = f16((x - hi) * 2^11)`
(22 bits down to `2^-14`, second product scaled by `2^-11` before F32 addition).
Elsewhere the F32 probability multiplies the F16 value on the vector unit, and
the probability/value products go through a balanced F32 tree over slots.
Rounding the query and probabilities to F16 moved a greedy token. `tests/test_attention_precision.py` holds every lowering within `4e-6`
of an F64 evaluation: plain, windowed, per KV head, context-parallel, sink,
dual-pool sink, ring prefill, mixed-magnitude queries, and large-S 24-bit
cancellation with sibling non-finite isolation. Partitioned, windowed, and sink
variants require their own grouping and numerical controls.
`tests/test_reference_numerics.py` includes native `mini`/`ref` cancellation
cases that distinguish packed QK chunk boundaries, balanced PV sums, and
leading-axis reductions.

Tile MXM scheduling masks unused matrix output rows to positive zero before
exposing the primitive result. Otherwise a nonfinite valid input can create `Inf * 0` NaNs in
unused rows and contaminate a later reduction. Concatenation, reshaping, padding
and permutation assemble disjoint lanes with selection rather than addition,
preserving signed zero and NaN payload bits where the source operation only moves
data. `tests/test_static_tensor_ops.py` checks these cases against independent
source arrays on mini/ref and both lowering routes.
Source contractions separately clear unused logical contracting lanes. An
elementwise operation such as division can leave NaN in those lanes even when all
logical values are finite; multiplying that padding by zero would poison valid
dot outputs. Direct handwritten L1 follows the complete vector/block semantics
of `tile_ref`, so source tensor-tail normalization belongs to source lowering.
In particular, a splatted negative zero is not a clean positive-zero tail.
Scalar literal caches distinguish declared-type bit patterns, including NaN
payloads and signed zeros. Bit-preserving movement of distinct NaN literals and
literal/runtime negative-zero contractions have native regression controls.

General source dot accepts DEFAULT precision; explicit algorithms and
HIGH/HIGHEST precision requests reject. Bounded geometry normalization preserves
the batch and free-axis output order and the declared contracting-axis order.
Normalized unit/empty contractions use broadcast products and a positive-zero
F32 accumulation boundary, preserving the former zero-padded contraction's
rounding and zero-sign policy without a full vector reduction per output scalar.
An f16 result rounds once more after the f32 block accumulation. Constant-factor F32 source operands go to the matrix
unit as split F16 parts (with the scaling of "Contractions on the matrix unit" below) only when
`approximate_f32_matmul = True` is explicitly opted in and the rule conditions hold; under the strict default
`approximate_f32_matmul = False` (and for runtime-only or non-qualifying contractions), they run on the vector unit
with F32 arithmetic. Reduction bits can depend on the profile and emitted grouping.

Static convolution currently accepts DEFAULT precision only. It preserves f32 source
products/reductions, including pointwise kernels. Explicit source conversions to
f16 retain their rounding and may enable MXM. A source oracle must apply reduced-precision rounding only when the graph
declares it.
Static add/max/min pooling folds the initializer once, then each window element
in source window order; positions outside the dilated input contribute the
initializer. Its tests cover nonidentity initializers, padding, both dilations,
NaNs and signed zeros. Different blocking/fold orders may change rounded sums.
The PyTorch average-pool route uses source division for normalization. Selected
nonuniform valid-count cases permit four f32 ULP, with exact zero signs and
NaN/infinity classification checks; this is the existing division regression
policy, not a correctly rounded pooling promise. The composed dyadic vision block
compares bitwise with PyTorch.

Resident f32 matrix storage does not imply an f16 operand conversion. Under the strict default
`approximate_f32_matmul = False`, constant-factor F32 contractions keep F32 vector-unit arithmetic (see below); only
when `approximate_f32_matmul = True` is explicitly opted in do qualifying constant-factor contractions keep about 22 bits
of each f32 source value (below), unless the source explicitly narrows them.

### Contractions on the matrix unit

On the native route (`--tsp-tile`), floating contractions with one compile-time constant factor W behave by element type:

- **F16** factors always run on the matrix unit (`tile.matvec_const`): each block of `vlanes` contraction terms is the
  exact dot of the F16 values, rounded once to F32 (the matrix-unit rule above).
- **F32** factors **default to strict vector-unit arithmetic** (`DeploymentConfig.approximate_f32_matmul = False`,
  `--tsp-tile=approximate-f32-matmul=false`, unaffected by `optimize=True/False`). This preserves exact F32 semantics
  across wide dynamic ranges, `inf * tiny` weights, and exact integer cancellations such as `2049^2 - 2048 * 2050 = 1`.
  Small constant F32 contractions are also faster on the vector unit (`ref 2x2x2`: 150 vs 719 cycles, `mini 2x2x2`:
  150 vs 459 cycles), while large constant F32 matmuls are slower (`ref 32x320x320`: 27,611 vs 1,047 cycles).
- **Explicit opt-in approximate F32** (`DeploymentConfig.approximate_f32_matmul = True`,
  `--tsp-tile=approximate-f32-matmul=true`) re-enables the split-F16 matrix-unit lowering for constant F32 contractions
  (see the `tsp.layout` record below). The chosen flag is recorded in `config`, `tsp.layout` (when `true`),
  and deployment identity so strict and approximate artifacts never share the same identity.

When a contraction runs on the matrix unit, output elements that read the same X elements form a group; the W rows of a
group are installed as matrices of at most `mxm.f16_rows` rows, one per block of `vlanes` contraction terms (the last
block padded with +0), and each matrix serves every group that uses it. Each matrix is a `tile.matvec_const` block,
written by the host in the matrix unit's install layout (byte preloads) and installed by the scheduler like a resident
weight block. Groups go in batches whose live vectors fit an eighth of the value words; a matrix is installed once per
batch.

- Approximate F32 opt-in rule: X is scaled per group by `2^(14 - e)`, e the exponent of its largest finite magnitude
  (at least -106); each W row (one output element) by `2^(14 - e_w)`, e_w the exponent of its largest magnitude. Both
  are split as `hi = f16(s)` and `lo = f16((s - hi) * 2^11)`; lo is zero where s is not finite, and a nonzero W element
  whose hi rounds to zero takes the least F16 subnormal with its sign. A block gives
  `2^11 * dot(W_hi, X_hi) + (dot(W_hi, X_lo) + dot(W_lo, X_hi'))`, where `X_hi'` is X_hi with its non-finite lanes
  zero and each dot is the matrix unit's exact dot rounded once to F32.
- The block results of an element are summed with the balanced fold of the vector unit; an F32 sum is then
  multiplied by `2^(e_w - 25)` and by `2^(e - 14)`, and every sum starts from +0 (an exact zero result is +0), as on
  the vector unit. `Gemm` alpha, beta and bias follow as before.
- The approximate F32 rule applies only when `approximate_f32_matmul = True`, every W element is finite, and the
  largest magnitude of each W row is zero or within `[2^-90, 2^90]`; other contractions (and bf16, f64 and integer
  ones, and those without a constant factor) use the vector-unit products and fold.

Known limitations of `approximate_f32_matmul = True` (why it is never enabled by default): it keeps about 22 bits of
each value within `2^-28` of its row's largest (dropping smaller nonzero lanes to `0.0`), scales `W` in F32 before the
nonzero subnormal guard (so tiny nonzero weights beside large weights can underflow and turn `inf * tiny` into `NaN`),
and omits the `lo * lo` term and bits below 22 (turning exact cancellations such as `2049^2 - 2048 * 2050 = 1` into
`0` and flipping downstream comparisons). `tests/test_matrix_unit_contraction.py` tests strict default contraction semantics
alongside explicit opt-in bit parity for the approximate split-F16 rule on `mini` and `ref`. Convolutions (window
operations) stay on the vector unit.
Resident f16/FP8 and dynamic matrix paths mask inactive output rows before a
reduction or disjoint block assembly. The resident tests cover infinity with
partial blocks and widths crossing VL, in plain and sharded routes.
`tests/test_mxm_primitive_semantics.py` bypasses L0 lowering and checks the zero-tail
promise at the primitive boundary, including mutable pools and indexed matrices.

E4M3FN uses eight-bit storage, round-to-nearest-even conversion, signed zero and
canonical NaN byte `0x7f`; overflow and infinities saturate to signed 448. Weights
supplied as uint8 bytes are already encoded E4M3FN, not uint8 integer values to
cast numerically. FP8 activation conversion and block accumulation follow the
compiled L1 program. FP8 is not lossless relative to FP16 or FP32.

Attention excludes slots whose physical visibility or explicit additive mask is
negative infinity. Excluded scores are selected to negative infinity before
softmax reduction; excluded values are selected to zero before multiplication.
Stale NaN/infinite K/V in an excluded slot therefore cannot contaminate a visible
result. Finite additive masks remain active. Active nonfinite values may propagate.
The rule covers paged, CP, sink/dual-pool and causal ring-prefill attention and
both source decompositions. Ordinary all-masked softmax retains its undefined/NaN
source result; sink attention includes the sink denominator and returns zero for
fully excluded finite-sink rows. Native masking probes run on bounded mini/ref
geometries in `tests/test_attention_masking.py`.

## Source operation policy

The supported source subset is static approximate inference, not a full IEEE
arithmetic implementation. Source f16/f32 elementwise arithmetic preserves its
declared result precision: f16 operands widen for arithmetic and each source
operation rounds its result to f16. Movement and selection preserve raw bits,
including signed zeros and NaN payloads. Typed f16/i32 reductions use a structural
slice/fold baseline with the initializer included once; the f32 single-axis
literal-initializer path retains its vector fold. I32 contractions wrap products
and additions modulo 2^32; signed I32 division uses exact restoring division and
truncates toward zero in the defined nonzero-divisor/nonoverflow domain.
ONNX f16 and bf16 composites (for example `Softmax`) follow the ONNX reference evaluator, which computes them in the
narrow type. PyTorch programs follow PyTorch's CPU kernels instead, for f16 and bf16 alike (see below). `TOTALORDER`
floating comparisons remain an implementation gap. Ordinary
FLOAT comparisons retain ordered NaN behavior (with unordered inequality). Division and square root deserve separate source-to-L1
checks: a twin executing an incorrect rewrite would reproduce the same error.
The native lowering of F32 division estimates the quotient with `rsqrt`, corrects it once with the exact integer
remainder and rounds that result once, so it returns the bits of IEEE division, including subnormal results.
The compiler implements square root as `x * rsqrt(x)`, preserving signed zero
and positive infinity by explicit selection; negative inputs and NaNs produce NaN.
Division composes `rsqrt(abs(b))` with two multiplies, sign/zero correction and a
power-of-two lift/rescale for small numerators. This avoids squaring a denominator
and preserves its sign. These are approximate composite implementations, not
correctly rounded IEEE division/square root.

`tests/arithmetic_semantics_check.py` uses an independent NumPy-f64 oracle rounded
to f32, checks its selected finite probes within four f32 ULP, and checks a
signed-zero/NaN/infinity matrix exactly in plain and sharded paths. The bound is
that regression campaign's acceptance threshold, not an exhaustive proof for all
f32 inputs. Generic source maximum/minimum receive explicit NaN propagation and
signed-zero correction rather than inheriting bare device maxNum/minNum semantics.

PyTorch programs keep PyTorch's rules where they differ from ONNX. `max_pool*` gives NaN for a window with a NaN and
the index of its last NaN; `scatter_reduce` with `amax`/`amin` keeps a NaN wherever it is written. Both cost a second
pass over a 0/1 flag (about 1.9 to 2.6 times the cycles of the pool alone). `rms_norm` computes f16 and bf16 in f32
with the epsilon of f32 when none is given, and rounds once. A comparison with a Python number or a 0-d tensor takes
PyTorch's result type, so `x == 0.1` compares in the type of `x`. The mean over an axis of length 0 is NaN.
`adaptive_max_pool*` also gives NaN for a window with a NaN and the index of its last NaN, and else the first maximum.
`logsumexp` is PyTorch's definition (`LogSumExp.cpp`) with its maximum taken over one more `-inf` along each reduced
axis that can be empty, so the same program covers a runtime extent of 0 (`-inf`, as PyTorch). `unique(dim=...)`
compares rows by their first column where one is less or greater (a NaN is neither, so its column is passed over), and
merges neighbours equal by `==` (so rows with NaN are never merged). Where that comparison is a consistent (strict
weak) order, row order matches PyTorch's CPU kernel. Where it is not (`[0, 1]`, `[NaN, 1]`, `[2, 0]`: the first two are
neither less nor greater, yet `[0, 1] < [2, 0] < [NaN, 1]`), PyTorch's result depends on its C++ standard library sort,
so `tspc` exposes two explicit modes via `DeploymentConfig.unique_dim_order` (native importer flag
`--unique-dim-order`).

- `unique_dim_order="pytorch_cpu"` (default): reproduces the introsort order observed on the verified baseline
  (`torch 2.13.0+cu130`, `GCC 13.3` libstdc++, `BLAS_INFO=mkl`; see PyTorch v2.13.0
  [`Unique.cpp#L334-L442`](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/Unique.cpp#L334-L442)
  and GCC 13.3 `stl_algo.h` / `stl_heap.h`) using parallel-segment median-of-3 Hoare partitioning followed by final
  insertion sort. This is tied to that verified PyTorch/GCC library combination and is not a blanket parity claim across
  other PyTorch versions, standard libraries, or adversarial non-shrinking inputs. Depth-0 heapsort fallback (and
  `sorted=False` matching PyTorch `Unique.cpp#L439-L442`) exist only in isolated candidate snapshots (`heap7`,
  `sorted10`, `unative11`) and have not yet achieved a unified public `n > 16` ISS pass across all shapes.
- `unique_dim_order="legacy_rank"` (explicit opt-in): preserves the prior deterministic rule that orders rows by the
  number of rows less than each, breaking ties in input order.

For f16 and bf16, PyTorch's kernels compute composites in f32 and round where the kernel rounds, and tspc does the
same: `softmax`, `silu` (as `x / (1 + exp(-x))`), `var`, `var_mean` and `native_layer_norm` round once;
`log_softmax` (also `_log_softmax`) rounds the sum of exponentials and its logarithm to the narrow type, then
subtracts in f32; `scaled_dot_product_attention` keeps scores, exponentials and their sum in f32, rounds the
unnormalized weights before they meet the values, divides once and rounds once. `sum(dtype=...)` and
`mean(dtype=...)` convert the input first, then reduce. `tests/test_torch_semantics.py` checks these bit for bit
against eager PyTorch with random inputs. An operator that tspc compiles through PyTorch's own decomposition
(`cross_entropy_loss`, for example) follows that decomposition, which can differ from the eager kernel in the last
bit.

Signed zeros in PyTorch programs follow PyTorch's rules where its kernels have one rule at every size and type. A
bound given as a number replaces x only where x is beyond it, so `relu`, `relu6`, `hardtanh` and `clamp`,
`clamp_min`, `clamp_max` by numbers keep `-0.0` at a bound of `+0.0` and `+0.0` at a bound of `-0.0`; a NaN in x or
in a bound gives NaN, and a lower bound above the upper one gives the upper one. `sum`, `mean` and `nansum` start
from `+0.0`, so a sum of `-0.0` alone is `+0.0`. (The ONNX route keeps OpenTSP's order, in which `-0.0 < +0.0`.)
PyTorch's CPU kernels have no single rule, and tspc keeps OpenTSP's order, for: `maximum`, `minimum`, `amax`,
`amin`, `fmax`, `fmin`, `softshrink` and `clamp` by tensors on equal zeros (the result depends on the vector lane,
the length and, for `fmax`/`fmin`, the type), and for the payload of a bf16 NaN (PyTorch's vector path writes
`0xFFFF`, its scalar path keeps the input's bits, as tspc does). Linear `interpolate` follows PyTorch's
decomposition, which gives `+0.0` where the eager kernel gives `-0.0`. `tests/test_torch_semantics.py`
(`test_signed_zero`) checks the rules above with 40 values, so both PyTorch's vector body and its scalar tail.

`lgamma` and `digamma` are series, not PyTorch's kernels. For f16 and bf16 they compute in f32 and round once, and
the results equal PyTorch's. For f32 and f64 they are approximations: `lgamma` uses Stirling's series from 8 on, the
Taylor series of `ln Gamma(2 + e)` in [1.5, 2.5) with exact steps down from below 8, and reflection for x < 0;
`digamma` follows PyTorch's `calc_digamma` (recurrence up to 10, asymptotic series, reflection), with the reflection's
`pi / tan(pi x)` reduced exactly in f32 where PyTorch computes it in f64. Measured error against the exact value,
absolute below magnitude 1 and relative above: f32 `lgamma` at most 3e-7 (bound 4e-7, PyTorch 6e-8), f32
`digamma` at most 7e-7 (bound 1e-6, PyTorch 7e-7), f64 `lgamma` 1.5e-15, f64 `digamma` 3.4e-16. Poles,
infinities and NaN give PyTorch's results exactly. Near the negative roots of `lgamma` the error is absolute.
`tests/test_torch_semantics.py` (`test_gamma_bounds`) checks the f32 bounds.

For any added approximation, document finite range, zeros/signs, NaN/infinity,
subnormal and overflow behavior, and rejection domains. Test positive and negative
operands, signed zeros, extremes and non-power-of-two tails in plain and sharded
paths. An unsupported semantic domain must reject explicitly rather than silently
change a source operation. [Support inventory](../support.json) links the relevant
tests and marks qualification separately from accepted syntax.

## Accuracy and model quality

For a fixed profile and lowering, L1/native comparisons use bitwise checks where
the fixture specifies them. Source/eager comparisons use numerical thresholds.
The generalization campaign's `_verify_case_numerics` defines
`scale = max(1, max(abs(reference)))` and requires:

| Mode | Max absolute error (strictly below) | Minimum cosine similarity |
| --- | --- | --- |
| f16 weights | `max(0.05, 0.001 * scale)` | `0.99995` |
| fp8 weights | `max(0.5, 0.01 * scale)` | `0.995` |

These are that campaign's gate, not universal operator error bounds. Its six-layer
FP16 Pythia check also requires all selected next tokens to match and HF cosine
at least `0.9999`. FP8 records next-token matches without enforcing the same token
criterion. Neither establishes perplexity, benchmark quality, long-generation
stability or application suitability. Qualify a new precision mode against a
chosen task metric and corpus before making a model-quality claim.

`tests/tile_twin_check.py` also requires explicit `--max-abs-logit` and
`--max-abs-hidden` bounds; `--min-token-agreement` defaults to 1.0. These are
caller-selected acceptance criteria, not quality measurements. The generalization
numerical helper rejects empty, mismatched and nonfinite comparison data; FP8
next-token agreement remains reported-only unless a separate policy is imposed.

The fixed TinyStories GPT-2 3M campaign uses all eight layers and the complete
50,257-token head. Its policy records checkpoint/tokenizer digests and four
authored texts before measurement. At 61 next-token positions, the first complete
run matches FP32 top-1 choices throughout, with perplexity 11.40145 versus 11.39959
and maximum absolute logit error 0.02199. The independent Torch precision oracle
additionally rounds attention queries/probabilities to f16, alongside linear
inputs, matrices, embeddings and stored KV; norms/activation/accumulation remain
f32. Maximum prefix-KV error is 0.00390625 across 976 array comparisons. These are
selected fixed-corpus results, not model-wide accuracy bounds or long-generation
qualification. `tests/model_quality_policy.py` fixes acceptance thresholds;
`tests/model_quality_check.py` repeats the complete campaign and records timing
domains, identities, outputs/state comparisons and cleanup.

## Integer tensor data

I32 tensor add/subtract/multiply and negation wrap modulo 2^32. Comparisons retain
signed or unsigned integer ordering, including values outside f32's consecutive
integer range. Selection and layout movement preserve payload bits. Conversion
to f32 is an explicit device operation with round-to-nearest-even behavior.
The named-tensor result ABI carries I32 words directly. The grouped W4A8 contract
defines its own saturating activation conversion and I32 accumulator policy; an
integer result does not itself establish a quantized projection.

## ONNX arithmetic boundaries

For a negative floating-base integer power, invert the base before squaring.
Fixed integer exponents retain their sign and parity through all 64 bits.
F16 power rounds at the source result. ReduceMean accumulates F16 in F32 and
rounds the normalized result to F16. I32 mean separates whole multiples from
signed residuals and truncates the exact mean toward zero. F32 reductions
retain device accumulation order and range. Source predicates are exact
observables even when an upstream comparison allows a floating tolerance.

The static signed quantization path scales in F32, rounds halfway cases to the
even integer, adds the zero point and saturates to [-128, 127]. Dequantization
subtracts the zero point before multiplication. To keep reciprocal error from moving a
half step across a decision boundary, the converter splits the scale and
compares a residual against half an F32 ULP. Tests exercise signed ties,
neighboring F32 values, nonbinary scales, channel zero points and saturation. F32 sine and cosine reduce by
multiples of pi and use a polynomial. Large angles lose reduction precision.
The opset 18 tests use inputs from zero through five with absolute and relative
tolerance 2e-6. No full-domain accuracy guarantee follows from those tests.
