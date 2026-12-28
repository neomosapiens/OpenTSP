# Inspect source semantics

Run `--tsp-semantics` on an [imported IR-0 program](../native-import/README.md).
The pass records shape constraints, values, numerical requirements and
effects in `tsp.semantics`. It preserves the source operation, optional
positions, tensor types and public signature. Run the example from a
writable directory with the [native tools](../installation/README.md) on hand.

## Bind an invocation

This module contracts the second axis of `x` with the first axis of `w`.
The transpose consumes the product. The example leaves both outer
dimensions dynamic at import.

```bash
set -euo pipefail
cat > projection.mlir <<'MLIR'
module {
  func.func @main(%x: tensor<?x3xf32>, %w: tensor<3x?xf32>) -> tensor<?x?xf32> {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<?x3xf32>, tensor<3x?xf32>) -> tensor<?x?xf32>
    %b = stablehlo.transpose %a, dims = [1, 0] : (tensor<?x?xf32>) -> tensor<?x?xf32>
    return %b : tensor<?x?xf32>
  }
}
MLIR
"$TSPC_IMPORT" --format=stablehlo projection.mlir > input.mlir
"$TSPC_OPT" input.mlir --tsp-semantics -o generic.mlir
"$TSPC_OPT" input.mlir '--tsp-semantics=bind=0:7x3;1:3x5' -o bound.mlir
grep -F 'array<i64: 2, 7, 5>, array<i64: 3, 5, 7>' bound.mlir
"$TSPC_OPT" bound.mlir --emit-bytecode -o bound.mlirbc
"$TSPC_OPT" bound.mlirbc --verify-roundtrip -o checked.mlir
```

The two result rows describe a 7 × 5 contraction and a 5 × 7 return.
Ordinals in `bind` refer to the inputs of the entry function. Omit a
binding to leave the input unconstrained beyond its source declaration.
Use `2:` for a scalar at ordinal 2 and `2:0x5` for a matrix with no rows.
A binding supplies every axis of one input. Repeated ordinals, negative
sizes, wrong ranks and contradictory equalities are errors.

## Read the records

Use the [program index](../native-program/README.md) for node and value IDs.
The table uses square brackets for ordered fields in a row.

| Field | Meaning |
| --- | --- |
| `revision`, `bindings` | The program revision and ordered `[input, extent…]` specialization records. |
| `shapes` | `[value, extent…]` for each known rank. An absent row leaves rank unknown. A single field denotes a scalar. An extent of −1 denotes an unresolved dimension. |
| `integer_bounds`, `integer_values` | Inclusive `[value, low, high]` bounds and exact small `[value, element…]` payloads. Here −1 is an ordinary signed integer. |
| `container_values` | Ordered `[value, member…]` definition IDs. Repeated IDs preserve repeated uses. An empty container has a row with no members. |
| `precision` | Exact discrete values or strict arithmetic. The sensitive flag traces inputs that can change a decision or effect. |
| `decisions` | Operation-specific obligations such as ranking ties, quantization scale, zero point, rounding and saturation. |
| `guards` | Outstanding conditions such as axis bounds, broadcast alternatives, reshape products, unresolved export expressions, branch selection and loop carries. |
| `state_accesses` | `[node, operand, resource, before, after]`. Reads preserve the version. Mutating a shared view updates the same resource. A functional write can leave an older version readable. |
| `communicator_accesses` | `[node, communicator, before, after]`. The call sequence advances for zero-count operations too. |
| `random_streams` | `[node, stream]` for each ONNX draw, potentially active Dropout or StableHLO `rng`. The key is the original operation ID. A StableHLO `rng_bit_generator` takes and returns its state explicitly. Programs without implicit draws omit this field. |

A residual condition stays with its operation or expression. A consumer
must establish it, enforce it at the point of use or handle its complement.
Sample export hints cannot discharge it. In particular, a reshape can
return a view or a copy. The stride check distinguishes known layouts.
An unresolved storage guard still needs a layout decision before reuse.

The verifier recomputes the records from the original graph and recorded
bindings. Recompute the analysis after a graph rewrite. Editing an inferred
result, state version or numerical decision in isolation fails verification.

## Compare logical execution

In a testing build, run the source and observer suites from the source
distribution.

```bash
ctest --test-dir build -R '^tspc-source-' --output-on-failure --no-tests=error
```

The tests construct independent source expectations and feed verified
bytecode to `build/bin/tspc-ir-check`. For a single replay, pipe the bytecode
to this test executable with a JSON input file and the external data root
as its two arguments. Each array entry supplies `dtype`, `shape` and
little-endian hexadecimal `bytes` in logical row-major order. A sub-byte
code occupies one byte in this observation format. The trace records
each executed operation and its ordered results. A loop can contribute
several occurrences of the same node. An untaken region contributes none.

The observer is a test-only consumer. Its executable cases and the broader
schema and shape inventories are separate measurements. A missing observer
is an execution coverage gap. Import, analysis and logical replay alone
establish no device execution or deployment verdict.
