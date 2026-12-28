# Artifacts and compatibility

The portable bundle root is the directory containing `deployment.json`. Keep the
index, topology, per-template stage plans, L1 MLIR, system manifests and assembly
together when relocating it. Weights remain separate and are resolved by logical
name through the loader's provider. Absolute paths, missing files and traversal
outside the bundle root reject during admission.

Machine-readable JSON Schemas ship for the [deployment index](../schemas/deployment-v1.schema.json), [named tensor signature](../schemas/tensor-signature-v1.schema.json), and [synchronous driver descriptor](../schemas/driver-capabilities-v1.schema.json). They use JSON Schema draft 2020-12 and permit additional optional fields, matching the current reader policy. Resolve sibling schema references relative to the schema directory.

The executable admission authority is `tspc.loader.admit_cluster`; a JSON structural
schema alone cannot establish topology connectivity, compiled-state capacity,
artifact integrity or machine identity. Admission snapshots metadata and binds
assembly digests before provisioning. It must complete before device creation.

| Artifact | Version | Required meaning |
| --- | --- | --- |
| PlanSpec | `version: 1` | `profile`, nonempty `meshes` and `stages`; mesh axes and stage ownership; optional rows/groups, precision, page size, capacity and serving metadata |
| DeploymentManifest | `version: 1`, `contract_version: "0.1"` or `"0.2"` | Profile, topology path, templates, stage instances, boundaries, capacities and execution metadata |
| SystemManifest | `version: 1` (legacy absence means 1) | Local chip count/list, assembly paths, machine profile/digest, topology, compiled arguments/results, timing and state layout |
| Collective index | `artifact_kind: "collective"`, `version: 1` | Typed fixed specialization, compiler provenance, complete local topology, one native template and mandatory artifact hashes; admitted through `admit_collective` |
| Shape selection index | `version: 1` | Exact source/shape/compiler identity and hash/path of an ordinary tensor deployment; consumed by `TensorFamily` |
| State layout | `version: 1` | Machine profile/VL and logical tensor origins/shapes with physical pool/spool placements |
| Tensor signature | Present for `execution_kind: "tensor"` | Ordered named input/output specs with original logical shape and dtype, bound to compiled arguments/results |
| Topology | No independent negotiated version | Positive chip count and links of `{"a": [chip, port], "b": [chip, port]}`; unique endpoints |

## Deployment index

For `tspc-partition`, PlanSpec `first_op`/`end_op` spans index the incoming L0
`@main` operations, excluding `func.return`. Supply complete, nonoverlapping,
nonempty spans in forward stage order; do not mix them with layer spans.
Ownership is attached before source legalization expands operations. The raw L1
scheduler uses indices in its own input program. Extraction rebases the selected
stage and removes the original spans, so L0 ordinals never become L1 ordinals.

Common fields are `profile`, `dp_replicas`, `rows`, `groups`, `slots`,
`state_slots`, power-of-two positive `page_size`, `weight_dtype`, `capacity`,
`templates`, `stages`, `boundaries`, and `topology`. The optional `artifacts` map
keys relative paths and values lowercase SHA-256 digests. New writers index their
artifacts. Legacy unindexed assembly is still digest-bound at admission/load.
`timing_summary` and `sram_summary` report measurements/estimates; they do not
change executable semantics.

`weight_dtype="w4a8"` requires contract 0.2, a
[quantization descriptor](../schemas/quantization.schema.json), and its matching
`quantized_w4a8_v1` (static A8) or `quantized_w4a8_v2` (per-row A8), or `quantized_w4a8_v3`
(per-input-group A8) capability.
The descriptor must equal the compiled SystemManifest and stage PlanSpec
descriptor. Native manifests also record source projection and integer matrix
counts; an unquantized program cannot be admitted by changing its precision
string. Artifact W4 and expanded resident I8 have different capacity costs.

Each template has a unique `tmpl_id`, positive `chips` (at most 512),
`system_manifest`, `l1_mlir`, `stage_plan`, `arg_specs` and `out_specs`.
An argument is `[name, positive_shape, dtype, role]`, with role `runtime`, `weight`
or `state`. A template result is `[positive_shape, dtype]` with f16/f32 allowed for resident
state results. Named tensor data and intermediate boundaries can also carry I32,
with dtype agreement checked against native results. Integer public tensor
results require `integer_tensor_results`. Decoder final-output modes retain their
F32 representation.
See [dtype roles](../support/README.md).

Each stage identifies `(dp_rank, stage_id)`, `tmpl_key`, matching `template_id`,
`phys_chips`, `sym_remap`, and `stage_io`. The latter contains `in_keys`,
`out_keys`, and parallel `out_returns`. State output keys start `state:`;
intermediate edges use `ssa:` keys. Chips cannot be shared across stage instances.
Replicas have identical contiguous stage IDs. Physical allocation must contain
all owned chips and all compiled links must exist in the actual topology.
Caller allocation IDs must be unique nonnegative integers; Boolean and float
aliases are invalid. Functional graph allocations and topologies are validated
before child admission, including graphs with no child native kernels.

Source compilation snapshots the requested PlanSpec. A stage inherits its mesh's
physical chip list when no stage list is supplied, so the native cutter sees the
allocation bound. Cutter stage chip lists are budgets: the deployment records the
realized prefix. Explicit meshes require an exact allocation size. The model-provider composition entry point follows the same policy: logical
mesh dimensions are separate from a cutter stage chip budget, and an automatic
plan retains no forced chip list. Automatic stages get disjoint realized
physical prefixes even if their templates deduplicate. A realized
count exceeding the supplied allocation rejects before index publication; a
larger native result cannot be paired with a shorter physical list.

Boundaries name replica, source/destination stages, output/input keys, shape,
dtype and endpoint chips. They point forward, have one producer per destination,
join matching runtime tensors with identical declared dtype and require a route. Execution currently copies
these values through host memory.

Decoder bundles additionally declare `model_id`, positive `layers`/`vocab_size`,
`executes`, `input_mode` (`hidden_states` or `token_ids`), and `output_mode`
(`full_logits`, `top_k`, `greedy_id`). Final output is one f32 tensor
`[rows, vocab_size]`, or `[rows, 2]` for greedy output; `top_k` validates its count
against the vocabulary. `token_ids` mode requires a compiled i32 token argument.
Tensor bundles use the named signature instead of these decoder result semantics.

The optional version-1 `serving-model.json` sidecar binds a normalized dense
`ModelSpec` to the deployment execution identity for the SDK serving adapter.
Model-provider compilation writes it for supported dense specifications. It
includes artifact digests and all deployment fields except template `run_cycles`
and `timing_summary`, which timing calibration may change. Generic bundle
admission does not require this sidecar; the SDK adapter requires and validates
it before provisioning. See [serving](../serving/README.md).

## State layout and addressing

A tensor's placements describe KV pools or spools, chip, local symbol and physical
address geometry. KV layout includes slot/head intervals; spool layout includes
stride, vector quads/bases and optional segmented-axis metadata. Export/import
reconstructs logical tensors from those placements, optionally checking replicas.
The loader derives capacity and physical address limits from compiled pools and
runtime bindings. A declared `state_addressing` annotation cannot override a
compiled token-addressed pool. Page capacity, logical context and reserved padding
sinks must agree. Internal-DP state handoff is not a supported general interface.

## Evolution and negotiation

Consumers accept deployment v1/contracts 0.1 and 0.2, SystemManifest v1, state
layout v1 and PlanSpec v1. Unknown version values reject. Unrecognized optional
JSON fields are presently tolerated by the Python loader; missing required fields,
invalid types and unsupported enum values reject. Do not use unknown fields to
request behavior. `required_capabilities` is the explicit list of required feature
strings: admission rejects unknown or unavailable values before device creation.
Tensor execution and nonempty `required_capabilities` require contract 0.2. The
writer emits 0.2 for those bundles so legacy 0.1-only readers reject the new
semantics by version. Ordinary decoder bundles continue to use 0.1. Admission
rejects a tensor/required-feature bundle that incorrectly declares 0.1; merely
adding a behavioral field to an old contract cannot establish compatibility.
Both execution kinds support `static_schedule` and `host_stage_forwarding`; decoder
adds `decoder_batch` and `resident_state`, tensor adds `named_tensor_io`. Sealed `variants`
reject with `UNSUPPORTED_FEATURE`.

`RuntimeCapabilities` describes the admitted decoder instance (profile, shape
grid, timing, state specs, modes, faults and features). Callers must inspect it
before selecting optional operations. A future required capability or new semantic
meaning needs an explicitly supported consumer contract and compatibility tests;
adding a producer field does not make old consumers implement it.

Migration within 0.1: regenerate a bundle with the current writer, preserve external
weight names, admit against the actual allocation, then load/run representative
inputs and compare outputs/state. Moving from legacy `porbeagle.*` IR metadata to
`opentsp.*` uses the transitional accepted aliases; new emitters write `opentsp.*`.
There is no automatic upgrade from an unknown artifact version. Producer/consumer
fixtures must cover relocation, missing/changed files, version rejection and
unsupported dtype/role combinations before a format change is released.

## Collective and shape selection indices

A collective index contains `key`, `descriptor`, `spec`, `profile`, `rows: 1`,
`page_size: 16`, `topology`, `template` and mandatory `artifacts`, in addition to
its kind/version. `spec` records operation, rank-ordered local chips, total vector
count, dtype, profile, ownership counts, reduction kind/tree and algorithm.
`descriptor` binds that spec, canonical topology, source hash, compiler options
and tool/Python/SDK/machine provenance to the SHA-256 cache key. The one template
uses the native template fields above, with f16/f32 runtime vectors and no resident
arguments/state. All rank ownership, typed homes, memory bounds and topology
checks run before device creation. See [collective runtime](../collectives/README.md).

A shape index contains `key`, `descriptor`, `bundle` and `bundle_sha256`. Its
descriptor records policy version, exact generated source, named input shapes,
profile, output names, chip budget and compiler identity. The bundle path stays
inside its cache entry and resolves to an ordinary 0.2 deployment. Exact input
signature and ordinary admission are required on every hit. Neither new index is
a replacement for `deployment.json`; their version namespaces are separate. See
[shape families](../specialization/README.md). Hashes detect changes to indexed bytes and
are not signatures authenticating a publisher.

Quantized checkpoints may carry explicit f16 exceptions alongside packed W4
matrices and f32 auxiliaries. Each binding records its storage dtype, shape and
digest; the checkpoint identity includes that policy. Source signatures and
provider semantic identities must preserve those per-weight choices across
stage extraction. The deployment requires positive native integer projection
evidence across its templates; an unquantized head template is permitted within
a mixed deployment. W4A8 does not describe every auxiliary or exception tensor.

## Execution identity

Functional publication checks ordered operands, composite names and results
against normalized SSA and records the normalized module and kernel identities.
Collectives retain the scheduler's ordered return homes before relocation and
reject overlapping results. Recompile older bundles missing these records.
The checks detect an inconsistent publication or a changed component. A
producer can reissue all files together. For a pinned deployment pass
`expected_execution_sha256` to `admit_cluster`, `admit_collective` or collective
load. Obtain the expected digest through a trusted release channel using
`tspc.artifact_cache.artifact_key(manifest.data)` on the approved parsed index.
A digest computed from the received index alone establishes no provenance.
