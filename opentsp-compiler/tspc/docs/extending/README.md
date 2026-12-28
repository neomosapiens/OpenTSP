# IR, passes and extension guide

State arguments may declare `opentsp.state_kind = "kv_pool"` or `"sequence"`
alongside `opentsp.role = "state"`. The explicit kind selects storage independently
of the argument name. KV pools require f16 storage and the sharded path requires
`[slots, heads, head_dim]`. Sequence storage requires a leading slot dimension.
Existing graphs without this attribute retain historical name/lineage
classification for compatibility. New graph producers should supply the explicit
kind. Native admission rejects unknown kinds, roles, duplicate names and
nonpositive/dynamic argument or result dimensions before emitting target IR. External declarations and control-flow entry functions reject with a source-domain diagnostic.

Serving composites use version 1. Unknown versions reject before partitioning or
lowering, including transitional names. Attention validates global query/KV head
ratios, matching head widths/pools and result types before local sharding can hide
an incompatible layout.

The raw decoder ABI requires every f32 runtime argument to have rank at least
two and the same leading wave-row count. Partitioning and lowering infer rows
from runtime arguments, independently of resident or integer argument order.
Use `compile_tensor_program` for arbitrary logical input shapes; its wrapper packs
each tensor into one native row. A constant-only native source has one row.

The implementation is kernel-less: source graphs lower into vector dataflow and
whole-program schedules, including resident memory, instruction paging and C2C
transfers. The following are actual implementation boundaries; historical diagrams
of separate `tsp.place`, `tsp.sched` and `tsp.isa` dialects describe design intent,
not additional shipped public IRs.

| Boundary | Representation / entry point | Responsibilities |
| --- | --- | --- |
| Source | StableHLO `func.func`, or `tspc.fx.module` from a PyTorch step | Static tensor shapes, named/role arguments, `opentsp.*` serving composites with decompositions |
| Static legalization | `--tspc-legalize-tensors`, `Transforms/TensorLegalize.cpp` | Bounded pad/convolution/window/constant-gather and general-dot rewrites before partitioning; static reverse geometry and precision checks |
| Plan/partition | PlanSpec v1, `tsp_part`, `--tspc-partition`, `--tspc-extract-stage` | Mesh axes, ownership, stage I/O and explicit/recognized graph partitioning |
| L1 | `--tspc-lower-general`, `tsp_tile` plus vector `arith`/`math` | Tile layout, resident weights/state, lanes, decomposed arithmetic and static collectives |
| Schedule | `tspc-sched --system` | SRAM allocation/reuse, queue/resource timing, links, streams, text paging, assembly and SystemManifest |
| Execute | `BundleLoader`, `Runtime`, assembler/ISS | Artifact admission, residents, runtime maps, persistent state and run results |

L1 vector width comes from the machine description. Short logical vectors use
leading lanes and canonical zero tails. Residents carry source argument indices
and roles; reads/writes carry layout/address information. `tspc.tile_interp` and
`tile_ref` form the executable L1 reference. For a new operation, retain a separate
source oracle so agreement below L1 cannot hide a wrong lowering.

`Sched/LaneDemand.cpp` conservatively traces observable vector lanes backward from
returns and effects. Native MXM expansion can omit inactive-lane cleanup when
those lanes cannot reach an observation, for example behind a constant select or
discarding shift. Unknown consumers demand all input lanes. This analysis changes
expansion cost, while preserving the primitive's observable zero-tail contract;
it must be tested with both cleanup-required and cleanup-elided programs.

`Sched/MemoryAccess.cpp` describes resident read/write footprints, including
runtime-addressed ranges. Placement uses the same symbol authority as grouped
effect ordering. Loads preceding a possibly aliasing store become owned SSA
snapshots; the store waits for their reads. Runtime-patched addresses also become
fixed allocations before host return. A borrowed SRAM address alone cannot
represent a pre-mutation value. Tests must exercise reads on both sides of a
mutation, grouped waves, partial ranges, and restart persistence.

`Transforms/StateVersions.cpp` handles the earlier functional source boundary.
Supported reads of an old sequence-state value move before its update, together
with pure dependencies that can safely move. Native memory analysis then
preserves the read's SSA value. One resident has one writable version chain;
divergent updates, returning an older version and unsupported post-update uses
require separate resident storage and reject. This is a deliberate source policy,
not a copy-on-write implementation for arbitrary tensors.

Explicit source `first_op`/`end_op` spans index incoming non-return operations in
`@main`. Partitioning attaches ownership before legalization expands an operator,
then preserves it through sharding and extraction. Spans must be nonempty,
in bounds, disjoint, cover every operation and follow forward stage order.
They cannot mix with decoder layer spans. L1 scheduling interprets op spans in
its own input IR; source ordinals cannot be reused after lowering.

The pager bootstraps writable text even when a queue's first instruction needs a
runtime patch. Its latest-feasible fetch plan can fall back to eager prefetch
when a later burst otherwise strands a block. Both policies enforce the same IQ
capacity, text ownership, arrival and self-fetch constraints; a planning failure
remains a failure until assembled execution qualifies the resulting schedule.
If eager prefetch overflows the IQ and smaller initial images eventually cannot
hold the first parcel, preserve the original fetch-slot failure. The scheduler
needs that cause to retry with denser fetch holes or a different bounded cutter
placement. A terminal small-image diagnostic must not erase retry eligibility.

Tensor parallelism splits a quantized projection by the rows of its weight only. The
scale of an input row and the order of its groups cover the whole row, so the lowering
gathers a split input first, and gathers the result when every chip needs it. The result
equals the one-chip result in each bit. The lowering refuses a projection whose operands
and result do not agree on the rows that a chip holds.

Partitioning and general lowering invoke the same source legalizer. It transforms
`@main`, leaving private composite decompositions alone, and preserves explicit
stage annotations for replicated direct-lowering inputs. Layout permutations use
the shared native reindexer: expanding reversal into scalar slices needlessly
increases instruction fetch demand on small profiles. Source rewrites must respect
the expansion budget and reject unsupported sharding before generating target IR.
Checks include the operation, its operand ancestry and argument metadata;
nonreplicated dimensions and pending partial reductions require a separate
legalization policy, even when the operation itself has no sharding annotation.
Convolution uses a canonical output/spatial/feature order internally and restores
the declared dimension order after grouped contractions. Canonical pooling bodies
reuse ordinary vector arithmetic, including constant-only operations, so the
device numerical policy applies to windows beginning in padding as well.

## Adding a source operation: a negation example

Negation illustrates the workflow even though it is already implemented. Start
with a tiny named f32 StableHLO function using `stablehlo.negate` and an independent
NumPy `-x` oracle. Include values of both signs, zeros and a tail length that is
not VL. Compile/invoke it as in the [stateless tutorial](../tutorials/README.md). A test using
only positive all-one vectors would miss sign/domain and lane-tail mistakes.

1. Inspect `tspc/fx.py` for the source ATen mapping and `tspc/frontend.py` for
   textual emission. An unknown frontend operation must name the unsupported op.
   Do not emit a source op merely because StableHLO can parse it.
2. Add or inspect both plain and sharded dispatch in
   `compiler/lib/Transforms/LowerGeneral.cpp`. Use existing TileBuilder/vector
   operations and preserve source shape, dtype, masking and zero tails. For
   negation the arithmetic identity is multiplication by minus one, with a
   deliberate signed-zero/special-value policy checked against the source oracle.
3. If an existing vector primitive suffices, keep the change at lowering. If a new
   L1 operation is necessary, define it and its verifier in
   `compiler/include/tspc/Tile/TileOps.td` / `compiler/lib/Tile/TileDialect.cpp`,
   add twin semantics in `tspc/tile_ref.py` and dispatch in `tspc/tile_interp.py`,
   then implement scheduling in `compiler/lib/Sched/`.
4. Add source-to-L1 semantic cases and an adverse control that changes the sign or
   leaves a tail lane live. Add native execution versus the independent expected
   output and L1, then test sharded ownership where supported. Add explicit
   refusal fixtures for unimplemented shapes/dtypes instead of silent fallback.
5. Update [support.json](../support.json), [numerics](../numerics/README.md) and qualification
   metadata. Wire the test into the installed release suite when it is part of the release
   promise. Run source/package checks as well as native execution.

An operation touching aliases/state also needs effect annotations, logical layout
roundtrips, preflight/fault tests and persistence across restart. A collective or
transfer needs routing/link-slot verification and latency-bound/jitter cases.
Changing a machine-dependent formula requires testing multiple profiles and
binding the compiler/packer/assembler/ISS identities, not merely changing a
constant in the Python twin.

Static ATen window mappings live in `tspc/_fx_windows.py`, separately from serving
decompositions. Schema-named arguments preserve stride, groups, dilation, padding,
pool divisor and edge policies. Values-only max-pool exports may discard indices;
requesting those indices must reject until the public typed result ABI supports
them. Preserve such policy checks when adding new ATen overloads.

## Static collective composition

The public collective surface is `tspc.collectives`: `all_reduce`,
`reduce_scatter`, `all_gather`, and `all_to_all`. Each returns a complete static
L1 `@tile` MLIR module. It is not a runtime communicator API.

```python
from tspc.collectives import all_reduce
text = all_reduce([0, 1], 1, lanes=320, dtype="f32",
                  kind="add", tree="balanced", algorithm="one_shot")
```

The positional `vectors` count means vectors per rank for all-reduce and
reduce-scatter, total owned inputs for all-gather, and vectors per ordered rank
pair for all-to-all. Reduce-scatter/all-gather accept `counts` summing to the
vector count, with zero-count ranks permitted and positive total count required.
An imported topology allocates its complete node set, including nodes outside
the collective rank list. The native chip limit applies to that complete system;
selecting two ranks from a four-node topology does not make it a two-chip system.
Algorithms are `auto/one_shot/two_phase/tree` for all-reduce,
`auto/direct/tree` for reduce-scatter/all-gather, and `auto/direct` for all-to-all.
Invalid rank sets, dtypes, counts and algorithms reject before native compilation.
 This two-chip add all-reduce is valid on the `ref` profile (VL 320):

```mlir
module {
  func.func @tile(%a: vector<320xf32>, %b: vector<320xf32>)
      -> (vector<320xf32>, vector<320xf32>) {
    %sum:2 = tsp_part.all_reduce %a, %b chips [0, 1]
      kind "add" tree "balanced" algo "one_shot"
      : (vector<320xf32>, vector<320xf32>)
      -> (vector<320xf32>, vector<320xf32>)
    return %sum#0, %sum#1 : vector<320xf32>, vector<320xf32>
  }
}
```

Save as `all_reduce.mlir`, verify and compile in the release environment:

```bash
"$TSPC_OPT" all_reduce.mlir -o verified.mlir
"$TSPC_SCHED" verified.mlir --machine=ref --system --ots-asm="$OTS_ASM" \
  -o collective.ots --manifest collective.json
```

Chip order defines rank order. Operands are rank-major vectors; all-reduce returns
the same number of vectors for each rank. Reduce-scatter consumes per-rank input
segments and returns the distributed reduced segments; all-gather reverses the
ownership expansion. `counts` supports static uneven/zero segments where verified.
All-to-all transposes fixed per-peer segments. Reductions support add/max and
linear/balanced tree order; legal algorithms are operation-specific and the
verifier rejects incompatible choices.

Composition is SSA: pass a reduce-scatter result to all-gather rather than making
host collective calls. The source distribution's `tests/collective_plan_check.py`
contains runnable builders and L1/ISS comparisons for that chain, uneven counts,
zero segments, single-rank operation, rank-order failures, multiple dtypes and
latency jitter. Run that qualification entry point with its `--help` prerequisites
before advertising a new collective layout. The scheduler's C++ expansion API
uses internal allocation/link-ledger structures and has no stable standalone C ABI.

## Supplying a workload to placement search

`tspc.workloads.WorkloadProvider` describes the chain metadata, candidate mesh
constraints and L0 generators consumed by `search.solve_dp(provider, cache, ...)`.
A provider supplies layer types/order, stable `arch_sig`, handoff widths, head/layer
L0 generation and valid configurations. Changing graph semantics, weight layout
or shape policy must change `arch_sig` to prevent cost-cache aliasing. Implementing
this protocol injects a new chain without adding model branches to the search.
It does not turn chain DP into an arbitrary-DAG partitioner.

### Describing a model

`tspc` contains no model. The usual way to supply one is a `tspc.workloads.ModelSource`,
which `tspc.workloads.ChainWorkload` turns into a provider. A source declares:

- its layer types in order, the handoff widths, the vocabulary and a `signature`;
- `layer_step`, `head_step` and `stage_step`: PyTorch modules with a `specs` list of
  `(name, shape, dtype, role)` for their arguments;
- `splits(layer_type)`: the dimensions that a tensor-parallel degree cuts;
- the names of the weights that are stacked by expert, and of those that each chip
  of a stage holds whole.

The planner reads everything else from the arguments of the steps: the bytes of the
weights, the layers with experts, and the layers with paged state, which are the ones
that a context-parallel degree cuts.

Quantization does not depend on the family. `opentsp_models.matrix.QuantizedSource` turns
any source whose step functions project with `matrix.linear` and read tables with
`matrix.rows` into one with W4 matrices and A8 activations. Router weights and the
stacked weights of experts stay in f16, because `moe_ffn` has no integer form.

The separate package `opentsp_models` describes the published model families in this
way (`opentsp_models/sources.py`), and its `ModelLayers` opens a model directory. It
uses the public interface of `tspc`, and `tspc` does not import it. `tspc-plan` loads
the provider that `--provider MODULE:CLASS` names, `opentsp_models:ModelLayers` by
default, and passes further arguments with `--provider-option NAME=VALUE`. Importing
`tspc.search` or `tspc.workloads` does not import torch. Building programs from steps
requires the `models` dependencies.

Search analysis labels `evidence: "estimated"` and timing domain
`"modeled_device_with_c2c_handoffs"`. The installed `tspc-plan` CLI realizes
selected stages by default. A typed native-stage failure excludes that interval,
mesh, precision-bank and head configuration and reruns search, up to
`--max-realization-attempts` (64 by default). Missing tools and unrelated errors
propagate immediately. Exclusion is conservative across physical placements and
budget exhaustion is not a global infeasibility proof.

`--analysis FILE` preserves modeled objectives, actual selected-stage schedules,
stage estimate error and every rejection. The plan's `qualification` also binds
tool hashes, workload identity and realization facts. A failed run leaves its
analysis incomplete/failed and preserves the previous valid plan. Use
`--estimate-only` only for explicitly labeled estimates.
Publish a selected plan as feasible only after its realization succeeds; estimates alone do not establish loadable artifacts,
complete execution or measured serving latency.

Search retains terminal interval/mesh alternatives for head fusion and preserves
latency/bottleneck tradeoffs for throughput selection. Throughput uses exact
ratios; printed rounding cannot change selection. The bounded exhaustive oracle
covers 100 small graphs under both objectives. It does not prove optimality on
arbitrary graphs or physical mappings. Modeled throughput assumes concurrent
pipeline stages and DP replicas; the reference single-process cluster executes
stages and replicas serially. Host serving throughput must be measured separately.

For explicit topology routing, `tspc.topology.topology_route_hops` defaults to
`cost_domain="uniform"`: imported graphs route by uniform hop cost. The explicit
`"dragonfly_hierarchy"` domain selects the built-in hierarchy cost policy; the
built-in native Dragonfly router retains that hierarchy, while imported native
topologies use uniform costs. A chip number or port number in an imported graph
does not establish physical latency or hierarchy. Keep route costs separate from
the device latency bounds used to schedule transfers.
