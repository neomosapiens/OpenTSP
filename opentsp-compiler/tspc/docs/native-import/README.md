# Native semantic import

Use `tspc-import` to turn an ONNX model, a Torch export archive or a StableHLO
module into verified [IR-0](../native-program/README.md). The command emits MLIR to
standard output. Diagnostics go to standard error. An import result describes
source semantics. Device coverage, placement, execution and service
qualification require separate evidence.

## Run an import

After [installation](../installation/README.md), select a file and preserve its external
data directory. These commands check a text and bytecode round trip.

```bash
set -euo pipefail
"$TSPC_IMPORT" --format=onnx model.onnx > model.mlir
"$TSPC_OPT" --emit-bytecode model.mlir -o model.mlirbc
"$TSPC_OPT" model.mlirbc --verify-roundtrip -o checked.mlir
"$TSPC_IMPORT" --format=export program.pt2 > export.mlir
"$TSPC_IMPORT" --format=stablehlo --entry=score score.mlir > score.ir0.mlir
```

Select the corresponding Python adapter when the input is already in memory.
The Python layer serializes the source and invokes the same executable.

```python
from pathlib import Path
import torch
from tspc import source

module = torch.fx.symbolic_trace(torch.nn.Linear(4, 8))
batch = torch.export.Dim("batch", min=2, max=16)
ir = source.import_fx(module, (torch.ones(3, 4),), dynamic_shapes=({0: batch},))
Path("linear.mlir").write_text(ir)
```

| Adapter | Accepted input |
| --- | --- |
| `source.import_onnx` | ModelProto, bytes or a path. Supply a path when the model references external data. |
| `source.import_export` | ExportedProgram, PT2 bytes or a path. |
| `source.import_fx` | GraphModule or nn.Module, example arguments and optional keyword arguments, dynamic shapes and capture strictness. |
| `source.import_stablehlo` | MLIR text, bytecode, portable artifact bytes or a pathlib.Path. Use `entry=` to select among public functions. |

The adapters use `TSPC_IMPORT` when set and otherwise resolve `tspc-import` on
the executable path. A rejected source raises `tspc.source.ImportError`.
The earlier static import APIs retain their original output types.

## Inspect an imported program

- `tsp.program` identifies the source, entry, IR level and revision.
  `tsp.signature` records ordered ports. `tsp.graph` records individual
  operand occurrences and lexical captures. Multiple return positions can
  reference one value.
- ONNX applications record the imported opset, resolved revision, type
  variables by position, omitted slots, explicit attributes, defaults and
  determinism. Local functions retain their own import tables. Overridable
  initializers stay at the corresponding input positions. External storage
  records include slice bounds and content hashes. Keep the files available
  until the last consumer has read them.
- Torch applications keep their overload, original argument tree, defaults,
  result positions, alias relations and writes. Loop and conditional bodies
  are regions. Input axes retain their symbolic ranges. For an affine axis
  use its root, multiplier and offset together with the source range. An open
  upper bound is marked explicitly. The native reader ignores sample inputs
  and requires a declared representation for opaque constants.
  Floating options and their list elements keep binary64 precision, including
  the sign of zero. In tagged floating fields, the PT2 encodings
  `"Infinity"`, `"-Infinity"` and `"NaN"` denote the corresponding IEEE
  values. The same words in string arguments remain strings.
- StableHLO retains quantized element types, scales, zero points and
  axis numbers through bytecode. An ordinary composite with a defined
  decomposition becomes a call to that function. The call keeps its
  name, version and attributes in `tsp_source.decomposition`. The
  reserved `opentsp.` and `porbeagle.` names require a registered
  contract even when a decomposition is present. Serving
  composites in both supported namespaces use the same versioned logical
  contract as direct Torch captures. For a module from the
  [collective library](../collectives/README.md), use the StableHLO text entry point.
  IR-0 records the ordered logical ranks and ownership of each vector. A
  communicator sequence identifies the order of source calls in a function.
  The runtime binds invocation epochs.

Use [source semantics](../native-semantics/README.md) to bind input dimensions, inspect
intermediate facts and check effect histories on the imported program.

## Check coverage

```bash
"$TSPC_IMPORT" --source-inventory > declarations.json
"$TSPC_IMPORT" --onnx-schemas=18 > opset18.json
"$TSPC_IMPORT" --onnx-schemas=21 > opset21.json
ctest --test-dir build -R '^tspc-source-' --output-on-failure --no-tests=error
```

The inventory includes the ONNX schema history, compatibility extensions,
StableHLO operations and composites, Torch dispatcher declarations, export
primitives and collective contracts. A dispatcher entry alone establishes
the existence of a declaration. For example, a custom object represented by
a pickle still requires an explicit semantic contract.

The regression suite compares declarations against the upstream registries
and the published [opset 18 promises](../onnx-opset18.json). It checks type
binding separately from whole-model imports. The composition tests move
source results into repeated consumer positions, including loop carries.
The release suite also checks source archives, build pins and the installed
environment. Retain the per-test JSON records in the build directory.
