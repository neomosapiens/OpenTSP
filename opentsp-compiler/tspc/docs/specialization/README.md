# Exact shape families

`TensorFamily` selects from a finite set of declared f32 input shapes. Each member
compiles into a version-0.2 tensor or functional graph bundle. Both expose
the same logical signature through `DeploymentManifest.tensor_signature()`.
Cache admission checks the input shapes, roles and requested output names on
both routes. It does not change the static layout of a loaded
program.

```python
import numpy as np
from tspc.specialization import TensorFamily


def source(shapes):
    rows, columns = shapes["x"]
    ty = f"tensor<{rows}x{columns}xf32>"
    return f'''module {{func.func @main(
      %x: {ty} {{opentsp.name="x", opentsp.role="runtime"}}) -> {ty} {{
      %y = stablehlo.add %x, %x : {ty}
      return %y : {ty} }} }}'''


family = TensorFamily(
    source, [{"x": (1, 3)}, {"x": (2, 5)}],
    cache_dir="/path/to/shape-cache", profile="mini", output_names=["double"],
    tspc_opt="tspc-opt", tspc_sched="tspc-sched", ots_asm="ots-asm",
)
runner = family.runner()
try:
    for shape in ((1, 3), (2, 5), (1, 3)):
        x = np.ones(shape, np.float32)
        assert np.array_equal(runner.invoke({"x": x}).outputs["double"], x * 2)
finally:
    runner.close()
```

The source factory receives a copied mapping of names to static dimension tuples
and returns StableHLO MLIR. All declared variants have the same input names.
Dimensions must be positive; scalar tensors use `()`. Arguments must have the
exact requested shape, f32 dtype, `opentsp.name` and runtime role. Constants are
allowed. This initial family interface refuses resident weights/state,
data-dependent conditionals/loops, random/effectful operations and dynamic
operations within a specialization. Ordinary named-tensor programs retain their
separate resident-weight support.

Defaults bound the family/cache to eight specializations and 32,768 total input
elements per declaration. `chip_budget` bounds each realized specialization.
Cache identity includes generated source, input shapes, output names, profile,
chip budget, machine tables, compiler/assembler binaries, Python compiler sources
and SDK identity. Capacity is shared by all families using a cache directory.
Every hit validates the cache index, bundle hash, compiled signature and ordinary
bundle admission. Failed builds leave no published entry; a corrupt entry
refuses reuse. A subsequent cache operation reclaims interrupted builders’
reserved `.building-*` directories under the exclusive root lock; symlinks are
unlinked without following them.

`specialize(shapes)` compiles or validates a cache hit and returns the ordinary
`deployment.json` path. The version-1 `specialization.json` beside it describes
selection provenance. It is not a deployment manifest and is not supplied to
`BundleLoader`. No variant selection is hidden from older deployment readers.

A runner owns at most one loaded variant. It reuses a loaded matching shape;
otherwise it compiles and admits the next variant, closes the old allocation, then
loads the next. Unsupported requests and compilation/admission failures preserve
the current variant. Provisioning or execution failure fences the runner until
close/reload; shape switching cannot silently recover it. Calls must be
serialized. Close is idempotent and reports cleanup failures. No resident state
is migrated across shapes. Physical device allocation across separate runners
remains the caller's responsibility.

`runner(device_driver=factory, system_options=options)` forwards the existing
synchronous driver boundary to each ordinary bundle. Selected tests execute
mini/ref scalar and multiple-input variants, compare independent results, and
inject failed compilation, provisioning, execution and cleanup. These tests
qualify bounded static selection, not general dynamic-shape device kernels or
arbitrary source control flow.
