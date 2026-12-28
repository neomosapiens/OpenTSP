# Compile and run tutorials

Source `WORK_DIR/env.sh` as described in
[installation](../installation/README.md). Run every command from a directory
outside the source checkout (for example `cd "$WORK_DIR/run"`) with
`python -B -s` so Python imports the installed packages from `site-packages`.

The examples ship inside the installed wheel and require `TSPC_OPT`,
`TSPC_SCHED`, `OTS_ASM`, matching StableHLO Python bindings, and the reference
ISS binding. Pass a directory argument to keep generated bundles. Omitting it
uses a temporary directory.

## A stateless named tensor graph

```bash
python -B -s -m tspc.docs.examples.stateless
```

[stateless.py](../examples/stateless.py) compiles a StableHLO add with named
`x` and `bias` inputs, each `f32` `[2,3]`, and names the result `sum`. It admits
and loads the bundle without weights and calls
`cluster.invoke_replica(0, {"x": x, "bias": bias})`. Every element is checked
against NumPy addition, producing `[0.5, 1.5, 2.5]` and `[3.5, 4.5, 5.5]`. The
printed cycle count excludes host time.

```python
from tspc.tensor import compile_tensor_program

bundle_path = compile_tensor_program(
    stablehlo_text, tspc_opt, tspc_sched, ots_asm,
    work_dir=work_dir, profile="ref", output_names=["sum"],
)
```

Arguments must carry unique `opentsp.name` attributes and static positive
shapes, with at least one runtime input. `chip_budget=1` is the default, and a
larger explicit budget allows cutter distribution across chips. Load using the
actual chip allocation recorded in the deployment. See
[support](../support/README.md) for accepted layouts and dtypes.

## An ONNX quantization graph

```bash
python -B -s -m tspc.docs.examples.onnx_qdq
```

[onnx_qdq.py](../examples/onnx_qdq.py) builds an opset-18 ONNX graph containing
`QuantizeLinear`, `DequantizeLinear`, and `Sub` with `int8` zero point, imports
it via `tspc.onnx.import_onnx`, compiles and admits the bundle, and invokes it
on an ISS allocation. `tools/release.sh --build-only` runs both `stateless.py`
and `onnx_qdq.py` automatically against the freshly installed wheel.

## A recurrent graph with two named outputs

```bash
python -B -s -c 'from importlib.resources import files; import runpy; runpy.run_path(str(files("tspc") / "docs/examples/recurrent.py"), run_name="__main__")'
```

[recurrent.py](../examples/recurrent.py) compiles `next_state = state + x` and
`output = next_state * next_state`. It invokes the loaded graph three times,
feeding each returned host-owned state into the next step, and checks each step
against scalar arithmetic. Final values are `[3, 3, 3, 3]` for state and
`[9, 9, 9, 9]` for output. Resident state allocation is demonstrated next.

## A decoder with resident KV

If `torch` and `safetensors` are absent from the environment, install the
`models` extra from the wheel built in `WORK_DIR/dist`. Keep the external SDK
dependency pinned at `opentsp-tools==0.1.0`.

```bash
python -B -s -c 'from importlib.resources import files; import runpy; runpy.run_path(str(files("tspc") / "docs/examples/decoder.py"), run_name="__main__")'
```

[decoder.py](../examples/decoder.py) creates a one-layer, width-320 dense
decoder, compiles an explicit one-chip PlanSpec, synthesizes deterministic
resident weights, and admits and loads the deployment. Its `StepBatch` supplies
one physical row with page 0, slot 0 then slot 1, visible length 1 then 2, one
query segment, one sequence-state placeholder, and logits row 0. RoPE inputs use
the identity rotation for this plumbing fixture. The loader initializes KV to
zero, and the second step preserves the first slot. The example asserts finite
logits, output shape, and retained KV, then closes the cluster.

Synthetic weights verify runtime plumbing rather than pretrained model quality.
For the opt-in version 2 deployment compiler across four chips, see
[pipeline.py](../examples/pipeline.py) and the
[pipeline guide](../pipeline/README.md).

Always close devices in `finally`. Keep `deployment.json` beside its relative
artifacts when relocating a bundle, and supply external weights under the same
logical names. See [runtime](../runtime/README.md) for lifecycle and fault
rules and [artifacts](../artifacts/README.md) for bundle compatibility.
