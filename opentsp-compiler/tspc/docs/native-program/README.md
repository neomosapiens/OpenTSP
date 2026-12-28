# Native program IR

The opt-in native program pipeline takes an MLIR module with a `tsp.program`
attribute. The same C++ verifiers run on text, bytecode and pass output.
Use a matching `tspc-opt`, `tspc-sched`, machine description and OpenTSP SDK.

## Compile and check an example

From an extracted compiler source distribution with the
[toolchain environment](../installation/README.md) active, run the following commands.
The example adds two inputs twice, subtracts the first input from the second
sum and returns both sums, the difference and the first input.

```bash
set -e
work=$(mktemp -d)
"$TSPC_OPT" compiler/test/IR/mix.mlir --tspc-machine=ref \
    --tsp-structure --tsp-distribute --tsp-tile --tsp-schedule \
    --emit-bytecode -o "$work/mix.mlirbc"
"$TSPC_OPT" "$work/mix.mlirbc" --verify-roundtrip -o "$work/mix.mlir"
"$TSPC_SCHED" "$work/mix.mlirbc" --machine=ref --ots-asm "$OTS_ASM" \
    -o "$work/mix.ots" --manifest "$work/mix.json"
"$OTS_ASM" asm -o "$work/mix.elf" "$work/mix.ots"
python tests/compiler_execution_check.py --report "$work/execution.json"
```

The last command independently compiles the source on `ref` and `mini`.
It matches every recorded dispatch to assembly, checks the SRAM bank rule,
assembles the programs and runs them on the ISS. It compares every valid
output lane against source arithmetic, including the final element and the
bypass. The test needs NumPy and the ISS binding.

Stop the command at a pass boundary to inspect a revision. The driver accepts
MLIR bytecode directly. Debug text includes an escaped source witness.

## Transactional entry point

Use `--tsp-compile` to run the same four level transitions in a private module.
Enable producer merging explicitly with `--tsp-compile=merge=true`. The latter
inserts `--tsp-merge` after structuring. A failed transition discards the
candidate and leaves the input available. Separate pass invocations publish
each successful step individually.

```bash
"$TSPC_OPT" compiler/test/IR/mix.mlir --tsp-compile=merge=true \
    --tspc-machine=mini --emit-bytecode -o "$work/merged.mlirbc"
"$TSPC_SCHED" "$work/merged.mlirbc" --machine=mini --ots-asm "$OTS_ASM" \
    -o "$work/merged.ots" --manifest "$work/merged.json"
python tests/compiler_execution_check.py --merge --report "$work/merge-comparison.json"
```

The C++ API in `tspc/IR/Pipeline.h` takes an MLIR module and `CompileOptions`.
Capture the target with `tspc::sched::currentTarget()` after a successful
`loadMachine`. The options hold an immutable snapshot. The compiler installs
it for the invocation and restores the caller's snapshot on every exit.
Native worker threads install the same snapshot with `TargetScope`.
Keep the MLIR context alive for the returned module's lifetime.

A successful merge records the predecessor bytecode and old-to-new node
and value ordinals in `tsp.transform`. The verifier follows each original
definition and every operand, including return operands. Two old nodes may
share a new one only when their attributes, types, operands, scope and
pure semantics agree. The new rule retains every source origin. If no
merge applies the revision is unchanged.

Obtain graph views with `GraphIndex::build`. Before reuse, check
`isCurrent()`. Publication or a structural edit invalidates the view.
`encode` returns a null attribute on a stale view. Never keep raw operation
or value handles past a mutation. Rebuild the index for the new revision.

## Version 1 records

IDs are local to one revision. The entry symbol, level, nonnegative revision
and source SHA-256 live in `tsp.program`. The importer supplies the digest.
The reader checks its encoding and later transitions check continuity.
Establish the identity of the source bytes separately at import.

| Level and producer | Contents | Consumer check |
| --- | --- | --- |
| IR-0, source | Typed entry with `tsp.signature`, source slot maps and symbolic constraints | Verify the ordered ABI, legal operations, lexical definitions and consistent bounds. |
| IR-1, `--tsp-structure` | `tsp.graph`, `tsp.rules` and dynamic `tsp.facts` | Reconstruct operands, captures, constants, origin correspondence, strict policy, state versions and dimension classes. |
| IR-2, `--tsp-distribute` | `tsp.distribution` over the IR-1 graph | Resolve owners and rank-local programs. Check every remote use and public return against the SSA operands. |
| IR-3, `--tsp-tile` | Physical `@tile`, `tsp.layout`, target digest and an inert IR-2 bytecode witness in `tsp.parent` | Verify the witness, its revision and source, then check the lowering, windows, ordered uses, output map and actual vector operations. |
| IR-4, `--tsp-schedule` | `tsp.schedule` containing native instructions and last cycle (`#tsp_tile.code`, one buffer), home addresses and page count | Rerun the scheduler and page planner. Verify all records before emission. Changing schedule options requires a new revision. |

### Logical identities

- Each `tsp.signature` port carries its zero-based ordinal, role, MLIR type
  and optional unique name within its direction. Repeated SSA values keep
  all their public slots. On a computation, `tsp.slots` maps each original
  input or output position to a compact ordinal. An omitted position is
  `-1`. The compact ordinals must appear in order without gaps.
- `--tsp-index` materializes the graph without changing the computation.
  Number block arguments, then results in operation preorder. A capture
  records `[parent, region, consumer, slot, value]` at each crossed scope.
  A constant record retains its typed payload.
- A shape constraint binds `[entry input, axis]` pairs to a shared symbol
  with inclusive bounds and a positive multiple. Each dynamic fact records
  `[value, axis, representative, min, max, multiple]`. Equal elementwise axes
  share a representative. Zero is a valid extent. Malformed or stale facts
  fail at verification.
- Each rule names its strategy and policy. An origin records
  `[scope, node, source result, current result]`. No-result operations use
  `-1` for both result positions. State effects record
  `[resource, incoming version, outgoing version]` using SSA identities.
  At a branch the joined SSA value supplies the selected version.
- The default rank group is a singleton. For whole-value placement, supply
  ordered logical ranks, input owners, operation placement in preorder and
  output homes in one option. For example,
  `'--tsp-distribute=ranks=3,7 inputs=3,7 placement=3,7,7 outputs=7,3,7,7'`
  applies to the computation in `compiler/test/IR/distributed.mlir` at
  IR-1. A transfer records `[value, sender, receiver, consumer, slot]`.
  A return records `[node, ordinal, value, rank]`. Physical chip IDs are
  assigned separately.

### Physical ABI

The physical graph numbers vectors in SSA definition order. Its layout
indexes each vector by `[logical value, flat offset, valid lanes]`. Each
physical argument and result maps to `[logical port, physical value]`.
The scheduler manifest exposes `source_sha256`, `program_revision` and
`vector_abi`. For each direction the latter contains the ordered logical
types and one `[port, flat offset, valid lanes]` binding per physical home.
The order matches `args` and `results` in the manifest. An empty tensor has
a type and no vector homes. A loader must ignore padding beyond valid lanes.

IR-4 freezes the per-queue dispatch before the assembler cuts executable
pages. The emitted manifest and assembled image are separate artifacts.
An IR-4 verification alone establishes neither target execution nor runtime
admission.

## Current implementation boundary

The initial physical path implements singleton, straight-line, statically
shaped pointwise addition, subtraction and multiplication with compatible
vector encodings. The logical fixtures additionally exercise nested captures,
branch state, symbolic constraints and two-rank placement. Physical execution
of these additional forms remains open. Existing frontend, deployment and
serving requirements continue to apply to the redesigned stack.

Run the native tests with `ctest --test-dir build --output-on-failure` after
building with testing enabled. The IR fixture runner compares the verified
pipelines and required errors with `tests/fixtures/compiler_program_inventory.json`
and writes `build/program-ir-observations.json`. Separate controls mutate the
population, semantic records, physical bindings and scheduler input.
