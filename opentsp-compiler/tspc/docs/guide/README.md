# Using the OpenTSP compiler

Start with the 32-element addition below. It takes no checkpoint and checks
every output. Then use the same `tang138k` profile to build a step that the
Tang Mega 138K Pro can run. These examples use TSPC 0.1.0a1 and OpenTSP 0.1.

| What you have | Entry point | What to run |
|---|---|---|
| Static ONNX model with named tensors | `tspc.pipeline.compile_onnx` | Open the returned descriptor with `tspc.deployment.load` and invoke the ISS |
| Static indexed step with a row ID, position and index result | `compile_onnx` with `stop_index` or `tspc-tang` | Check the package with `tang-sim`, then use the Tang loader |
| StableHLO, PyTorch export or FX | [Source entry points](../pipeline/README.md) | Check the selected deployment and its input signature |
| Existing tensor, decoder or multi-chip examples | [Tutorials](../tutorials/README.md) | Use the reader from the matching example |

A profile specifies the machine. The graph and target capabilities determine
which interface can execute its result. The board accepts one indexed device
step. The same profile also supports ordinary tensor programs on the ISS.

### Choose your stopping point

| Goal | Needs | Result to keep |
|---|---|---|
| Validate the installation | Native tools, Python package and ISS | Exact tensor comparison in section 2 |
| Exercise the FPGA ABI without a checkpoint | The same build plus Rust and Verilator | Two small images, a four-ID trace and a stage-by-stage comparison |
| Compile an existing model | A checked static graph, known precision and an independent reference | Descriptor or indexed package, source digest, arguments and diagnostics |
| Reproduce the recorded model | Matching checkpoint and tokenizer | Image identity, 1,618 non-boot snapshots and a 2 MiB state dump |
| Run on hardware | Correct FPGA configuration and USB debugger | Returned IDs, state checks, run counters and board build identity |

### Hardware behind the example

<a href="https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html"><img src="../tang/tang-mega-138k-pro.jpg" alt="Sipeed Tang Mega 138K Pro Dock with its FPGA module and two DDR3 packages" width="460"></a>

The **Sipeed Tang Mega 138K Pro Dock** pairs a Gowin GW5AST-LV138FPG676AC1/I0 with 1 GB of DDR3. The FPGA provides 138,240 LUT4s, 340 block RAMs and 298 DSP units. The measured version B build runs two 16-byte superlanes at 50 MHz. It keeps 192 KiB of architectural SRAM on chip. A 100 MHz, 256-bit interface serves program text, weights and KV in DDR3. JTAG carries commands and results.

[Sipeed board specifications](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) · [Pro schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) · [Gowin GW5AST data sheet](https://cdn.gowinsemi.com.cn/DS1239E.pdf) · [Photo by Sipeed, MIT](../tang/LICENSE.sipeed.txt)

The `tang138k` profile is usable in simulation without the Dock. Selecting it changes the legal program geometry. A board program also needs the indexed I/O interface and a compatible bitstream. Read the [implementation and its limits](https://github.com/neomosapiens/OpenTSP/blob/main/docs/fpga-prototype.md#limits) before deploying a new workload.

## 1. Prepare a matching installation

Use the [installation guide](../installation/README.md) for the native build
prerequisites. On the tested Linux x86-64 setup use CPython 3.12, the Rust
1.94.0 toolchain and a C++17 compiler. The wheel supplies Python code.
The importer, optimizer, scheduler, assembler and ISS binding come from the
matching build. Run the following in Bash from the repository root. Keep that
shell for the remaining examples.

```bash
export ROOT="$PWD"
source "${OPENTSP_TOOLCHAIN:-$HOME/.local/opt/opentsp-toolchain}/env.sh"
export WORK="$(mktemp -d)"
export BUILD="$WORK/build"
JOBS=4 bash opentsp-compiler/tools/release.sh --build-only "$BUILD"
source "$BUILD/env.sh"
export OUT="$(mktemp -d)"
cd "$OUT"
python -B -s -m tspc.docs.examples.stateless
tspc-tang --help
```

If a matching installation already exists, set `ROOT` and `BUILD`, source
`"$BUILD/env.sh"` and start at the `OUT` line. Choose new output directories
outside the checkout. This avoids importing a different copy of `tspc`.
`--build-only` runs installed smoke examples and skips the full maintainer
qualification. See [testing](../testing/README.md) for the separate checks.

### Check what the shell will run

```bash
python -B -s - <<'PY'
import importlib.metadata as metadata
import os, pathlib, sys, tspc
print(sys.executable, sys.version.split()[0])
print(metadata.version("opentsp-tspc"), tspc.__file__)
for key in ("TSPC_IMPORT", "TSPC_OPT", "TSPC_SCHED"):
    tool = pathlib.Path(os.environ[key])
    print(key, tool.name, tool.is_file(), os.access(tool, os.X_OK))
    if not tool.is_file() or not os.access(tool, os.X_OK):
        raise SystemExit(f"check {key}")
PY
```

The printed paths should refer to one build. If an old shell finds a different version, source the matching `env.sh` again from outside the source tree. The wheel contains the examples and manuals. See [how to locate the installed manuals](../README.md). The optional exporter uses its own model dependencies. A Mac connected to a configured board only needs the host tools and the matched image and tokenizer for section 6.

### Directory conventions

| Name | Contents | Can be reused? |
|---|---|---|
| `ROOT` | OpenTSP checkout with the FPGA profile and simulation sources | Yes, if the revision matches the installed native tools |
| `WORK`, `BUILD` | External staging directory and native toolchain installation | Yes, across separate example outputs |
| `OUT` | New workspace containing the tensor descriptor, examples and comparison files | Give each compilation a fresh child path |
| `STEP` | ONNX graph with the exported literals | Treat it like the checkpoint, including any external data |
| `PKG` | One complete indexed deployment | Transfer the matching board pair. Retain the rest to diagnose mismatches |

## 2. Compile and run without a board

Copy this into `add.py` in `OUT` and run `python -B -s add.py`. ONNX opset
18 defines a single addition. The two inputs are independent runtime values.

```python
from pathlib import Path
import numpy as np
from onnx import TensorProto, helper
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

def vector(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 32])

graph = helper.make_graph(
    [helper.make_node("Add", ["x", "bias"], ["sum"])],
    "offset", [vector("x"), vector("bias")], [vector("sum")])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
config = DeploymentConfig(profile="tang138k")
result = compile_onnx(model, config=config, work_dir=Path("addition"))
assert result.pipeline == "native-ir0-ir4"
print(result.path, result.route, result.identity)
x = np.arange(32, dtype=np.float32).reshape(1, 32)
bias = np.full_like(x, 0.5)
with load(result) as device:
    run = device.invoke({"x": x, "bias": bias})
    np.testing.assert_array_equal(run.outputs["sum"], x + bias)
    print(run.outputs["sum"][0, :4], run.cycles)
```

The first four values are `[0.5 1.5 2.5 3.5]`. This example on the recorded
build used 163 ISS cycles. The printed path names a content-addressed JSON
file. Use `result.path` instead of guessing a filename. Keep the descriptor,
its identity and all relative artifacts together. Supply the exact input
names, dtypes and shapes on every call. The context manager closes the device.

To adapt the example, pass a path in place of `model`, keep any external data
next to the ONNX file, and change the feeds and expected values. Bind
symbolic shapes with `input_shapes` at compilation. Check [operator
support](../support/README.md) and [numerical policy](../numerics/README.md)
before interpreting a difference from the source framework.

### Take your own ONNX graph through the same path

1. List graph inputs after removing fixed initializers. Record the ONNX domains, opsets, element types, shapes and expected outputs. Retain the directory of external tensors. Use a path for a file-backed model.
2. Resolve symbolic extents for one case, for example `input_shapes={"x": (1, 32)}`. Shared symbols must receive consistent dimensions. Check the [import rules](../native-import/README.md) and [shape families](../specialization/README.md) before attempting a range.
3. Begin with the public signature and an independent expected result. A valid ONNX model can still exceed the target's operation, memory, instruction or numerics support. A tensor result uses the runtime handle above. Choose the indexed interface only when the graph itself implements that contract.
4. Compare named outputs with the same order of operations and precision. Check state updates across calls before measuring speed. Keep the first failing input and stage, including the physical profile and selected candidate.

For a single-file static model, this preflight reports types and initializer names without printing tensor contents. Run it after setting `STEP`.

```bash
python - "$STEP" <<'PY'
import sys, onnx
onnx.checker.check_model(sys.argv[1])
m = onnx.load(sys.argv[1], load_external_data=False)
print("opsets", [(op.domain or "ai.onnx", op.version) for op in m.opset_import])
fixed = {w.name for w in m.graph.initializer}
print(len(fixed), "initializers", sorted(fixed)[:3])
for kind, values in (("in", m.graph.input), ("out", m.graph.output)):
    for v in values:
        if v.name in fixed:
            continue
        t = v.type.tensor_type
        shape = [d.dim_value if d.HasField("dim_value") else d.dim_param or "?" for d in t.shape.dim]
        print(kind, v.name, onnx.TensorProto.DataType.Name(t.elem_type), shape)
PY
```

### Choose compilation options

| Decision | Public API or CLI | Effect |
|---|---|---|
| Select the machine | `DeploymentConfig(profile="tang138k")` or `--profile tang138k` | The Python default is `mini`. The Tang command defaults to `tang138k`. |
| Stay on the native path | `route="auto"` or `"static"`, `policy="device-resident"` | Check the returned `pipeline` and `route`. Passing a stop index requests an indexed result. |
| Compare forms | `optimize=True` or `--optimize` | Python defaults to false. The Tang command defaults to true. Use `--no-optimize` to omit the optimized form. |
| Authorize matrix lowering | `approximate_f32_matmul=True` or `--mxm32` | Opt into the target's reduced-precision path. Record this in accuracy comparisons. |
| Choose the stop rule | `compile_onnx(..., stop_index=n)` or `--end-token n` | A model output index ends the run. The CLI default 65535 disables the early stop. `None` in Python leaves interface selection to the compiler. |
| Supply state or multiple ranks | `state`, `ranks`, `binding` and `stages` | Consult the [runtime](../runtime/README.md) and [pipeline](../pipeline/README.md). The Xlb3 sequencer takes one resident rank and one deployment stage. |

For an indexed step, use two one-element i32 controls for an input index and position. The first participates in a table lookup. End with a first-index ArgMax and an i32 cast. State inputs and replacements must pair up. An arbitrary classifier with a float tensor input is a useful tensor program but has a different input interface. Read the [exact constraints](../tang/README.md#indexed-io-contract) before changing an exporter.

### An indexed program without a checkpoint

The [two-table classifier](../examples/indexed_vote.py) generates its own ONNX graph. A row has one vote for the next class. On odd steps a second table adds a stronger vote for a position-dependent class. A 64 × 64 projection shifts the winning class by two. The selected ID feeds the next iteration. The graph has no persistent state. All input and intermediate integers are exactly representable in this example.

Build the two simulators once. The following commands keep their outputs outside the checkout. If you already have matching executables, set `SIM`, `CORE` and `PROFILE` to their absolute paths.

```bash
cd "$ROOT"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$OUT/cargo}"
cargo build --release -p tang-sim
bash opentsp-fpga/sim/build.sh "$OUT/rtl" core
export SIM="$CARGO_TARGET_DIR/release/tang-sim"
export CORE="$OUT/rtl/core"
export PROFILE="$ROOT/opentsp-fpga/config/tang138k.json"
cd "$OUT"
python -m tspc.docs.examples.indexed_vote "$OUT/vote" --sim "$SIM" --profile "$PROFILE"
python -m tspc.docs.examples.indexed_vote "$OUT/tie" --tie --sim "$SIM" --profile "$PROFILE"
for name in vote tie; do
    dir="$OUT/$name"
    "$SIM" "$PROFILE" "$dir" --dump "$OUT/$name.bin" --stats "$OUT/$name.tsv" 4 6
    "$CORE" "$dir/flat" "$dir/ddr.bin" --gaps 81 --check "$OUT/$name.bin" 4 6
    python -m tspc.docs.examples.inspect_indexed "$dir" --stats "$OUT/$name.tsv"
done
```

| Case | Independent expected IDs from initial row 6 | What to check |
|---|---|---|
| Normal | `9 13 16 15` | At position 0, row 6 votes for 7, then the projection selects 9. At position 1, the second table makes 11 win, producing 13. |
| All scores tied | `0 0 0 0` | The zero projection must keep the earliest class, including after feedback. |

Both packages have 1,044 vectors (33,408 bytes), an empty prefill list, four decode stages and no refills. On the checked build, boot takes 47 ISS cycles. Each complete step uses `120 + 446 + 199 + 549 = 1,314` cycles. Four steps plus boot give 5,303 cycles. With the illustrated gap seed, Verilator took 18,846 clocks and reported `passed` for each package. This is a simulation measurement. Changing the gap pattern can change clocks without changing the visible results.

## 3. Compile TinyStories-8M for the FPGA

Set `CHECKPOINT` to a trusted local directory for
[roneneldan/TinyStories-8M](https://huggingface.co/roneneldan/TinyStories-8M/tree/8612e3b15c66ffa94eaa6ee0de5c96edd2d630af)
with `tokenizer.json` and either `model.safetensors` or `pytorch_model.bin`.
Use `safetensors` for the former or PyTorch for the latter. Check the license
of the files you use. Keep weights and generated images outside the repository.

```bash
: "${CHECKPOINT:?set CHECKPOINT to the local checkpoint directory}"
export STEP="$OUT/step.onnx" PKG="$OUT/board"
python -m opentsp_models.tinystories "$CHECKPOINT" "$STEP"
tspc-tang "$STEP" --profile tang138k --mxm32 --optimize \
  --end-token 50256 -o "$PKG"
```

The optional exporter describes one GPT-Neo step. Its two i32 controls are
the input token and its position. The 16 state pairs carry K and V for eight
layers. The model chooses the first maximum among 50,257 logits. The terminal
index 50256 belongs to this deployment. The compiler accepts the resulting
graph through its public ONNX interface. The [indexed I/O contract](../tang/README.md)
also covers unrelated stateless and stateful graphs.

`--mxm32` explicitly accepts half-precision matrix operands, f32 rounding of
32-product blocks, ordered accumulation and the target reduction rules.
Near ties can change the token compared with a full f32 framework. Use
`--no-optimize` and a fresh output directory for a separate functional
baseline. The CLI enables optimization by default. In Python set
`DeploymentConfig(optimize=True, approximate_f32_matmul=True, profile="tang138k")`
and pass `stop_index=50256`. The [API example](../tang/README.md#compile-a-step)
shows the call.

### Check the export before scheduling

Run the preflight from section 2. For this revision expect opset 18, 120 initializers, `token` and `position` of shape `[1]`, and sixteen f16 tensors of shape `[16, 256, 16]`. The 17 outputs consist of state replacements and `next_token`. The state footprint is `16 × 16 × 256 × 16 × 2 = 2,097,152` bytes. A different context, tokenizer, position convention or state layout invalidates the recorded comparison.

The exporter is the model-specific part. TSPC receives static ONNX. The compiler has to prove that the graph fits the supported forms, that operands can use the target numerical policy and that the live data and instruction queues can be scheduled. A change to a checkpoint can alter the legality of a constant conversion even if the tensor shapes match. Keep the exported ONNX graph, the tokenizer revision and the exact arguments together in your private build record.

### Compare the two forms

The optimized call above also considers the functional form. Read `attempts` before launching another build. Compile a second directory only if you need to run the other candidate or investigate a difference.

| Candidate in this run | Sum of scored stage spans | Unlinked data bytes |
|---|---:|---:|
| Functional | 1,418,420 | 40,903,648 |
| Optimized, selected | 1,382,366 | 40,808,576 |

A lower span influenced selection. To compare actual performance, hold the profile, input graph, prompt IDs, stop rule and numerical settings fixed. Use the two candidates' own text and data files. Compare outputs before interpreting latency. The [architecture guide](../architecture/README.md) follows the winning projection through every IR level.

## 4. Inspect the package before loading it

| Files in `PKG` | Purpose |
|---|---|
| `lowering.json` | Source, profile, machine and IR identities, candidate decisions, ports, instruction counts and artifact digests |
| `program.json` and `flat` | Structured program for the ISS and the flattened text for the RTL simulator |
| `ddr.bin` | Packed input data, including weights and state space, for those simulations |
| `image.bin` and `image.json` | Linked board image and its metadata. Transfer both from the same build |

```bash
python - <<'PY'
import hashlib, json, os
from pathlib import Path

folder = Path(os.environ["PKG"])
record = json.loads((folder / "lowering.json").read_text())
assert record["profile"] == "tang138k"
assert record["route"] == "indexed-dma-v1"
assert record["plan"]["kind"] == "native-ir0-ir4"
assert record["plan"]["level"] == 4
for name, digest in record["artifacts"].items():
    assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
for trial in record["attempts"]:
    print(trial.get("optimized"), trial.get("schedule_span"), trial.get("reason"))
print(record["artifacts"]["image.bin"])
PY
```

For the optimized example the final digest is
`dafb69993a458567d7d18238b935984f7d0821c66f2495e21183a86735217192`
for 41,286,816 bytes. Compare identities only with matching inputs and
tools. The CLI prints the identity of `lowering.json`. Its `image_bytes`
field describes the 40,808,576-byte data section before linking. The
`schedule_span` is a compiler comparison metric. Measure actual cycles on
the ISS and actual processor clocks on the FPGA.

### Confirm where execution starts

The [package inspector](../examples/inspect_indexed.py) reads local metadata and fixed filenames. It checks the five recorded artifact digests, target and IR identities, launch sequence, stage span, image size, header, lists and terminators. These checks detect mismatched files. Use a trusted build record for provenance. The inspector neither executes the image nor validates arbitrary instructions.

```bash
python -m tspc.docs.examples.inspect_indexed "$PKG"
```

For the recorded input the first lines are

```text
tang138k  IR-4 r12  1290213 vectors
entry vectors  boot 1290176  prefill 1290177  decode 1290192  header 1290212
stages  prefill 118  decode 158  refills 98
```

These offsets count 32-byte vectors. For example, the header starts at byte 41,286,784, exactly 32 bytes before the end. A `flat` digest mismatch means the RTL instructions do not belong to the report. Stop and restore a complete directory. To see this failure without touching the good package, make an independent copy of the small classifier.

```bash
negative="$(mktemp -d)"
cp -R "$OUT/vote" "$negative/mixed"
printf Z >>"$negative/mixed/flat"
if python -m tspc.docs.examples.inspect_indexed "$negative/mixed"; then
    echo "unexpected acceptance of a changed file" >&2
    exit 1
fi
```

Expect `digest mismatch for flat`. Leave `PKG` and the original classifier untouched.

## 5. Compare the ISS and RTL

Use the `SIM`, `CORE` and `PROFILE` paths from section 2. The stage dump for this
run needs about 318 MB. The simulation consumes the four token IDs of
“Once upon a time” and requests eight new tokens.

```bash
cd "$ROOT"
: "${SIM:?use the simulator setup in section 2}"
: "${CORE:?use the simulator setup in section 2}"
: "${PROFILE:?set the profile path from section 2}"
"$SIM" "$PROFILE" "$PKG" --dump "$OUT/sram.bin" --stats "$OUT/stats.tsv" \
  --dump-kv "$OUT/kv.bin" 8 7454 2402 257 640
"$CORE" "$PKG/flat" "$PKG/ddr.bin" --check "$OUT/sram.bin" \
  --gaps 1109 8 7454 2402 257 640
```

Expect `11 612 373 257 1310 2576 3706 20037`, spelling “, there was a
little girl named Lily”. The reference counts 12,180,327 architectural
cycles including cold boot. The RTL checker compares 1,618 non-boot
stage snapshots under inserted memory delays. For the recorded inputs
`kv.bin` contains 2,097,152 bytes with SHA-256
`2e707886c254a12861a99473375a9358841d79d3d19503783a9a4055da518d7f`.

### Find the first differing step

```bash
python -m tspc.docs.examples.inspect_indexed "$PKG" --stats "$OUT/stats.tsv"
python - "$OUT/kv.bin" "$OUT/stats.tsv" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
kv, stats = map(Path, sys.argv[1:])
rows = [line.split() for line in stats.read_text().splitlines() if line]
assert len(rows) == 3 * 118 + 8 * 158 == 1618
assert sum(int(row[2]) for row in rows) + 234 == 12180327
assert kv.stat().st_size == 2097152
assert sha256(kv.read_bytes()).hexdigest() == "2e707886c254a12861a99473375a9358841d79d3d19503783a9a4055da518d7f"
print("recorded request matches")
PY
```

The statistics contain one row per non-boot launch with stage name, layer tag, architectural cycles, read vectors and written vectors. The inspector groups the final complete decode list by the roles in `lowering.json`. For a mismatched row, retain the first differing invocation and its input state. Check its predecessors before blaming the final reduction.

| Scope | Result for this example | Interpretation |
|---|---|---|
| Boot | 234 cycles | One-time launch outside the TSV |
| First three prompt IDs | 3 × 118 stages, 479,071 cycles per ID | Execute through the last persistent update |
| Last prompt ID and seven feedback IDs | 8 × 158 stages, 1,342,860 cycles per ID | Compute an output token each time |
| Last decode list | 1,266,049 reads, 4,224 writes | Counts are 32-byte vectors at the ISS interface |
| Head within the last list | 810,445 cycles | Combine `contract` and `rank`. The final `index` costs another 543 cycles |

If the ISA reference changes, regenerate the comparison data with a matching build. If a new RTL implementation adds or removes physical stalls, use the same reference payload and vary `--gaps`. A successful match on one gap seed gives evidence for that execution only.

## 6. Run on the configured board

Use the [board guide](https://github.com/neomosapiens/OpenTSP/blob/main/docs/fpga-prototype-board.md)
for device revision, DDR geometry, constraints and volatile configuration.
On the connected host, use the same checkout, make `PKG` point to the
transferred pair and set `TOKENIZER` to the matching tokenizer JSON file.
Install `libftdi1` and the Python `tokenizers` package. Select the intended
USB debugger by serial number. Loading replaces the resident DDR image.

```bash
: "${TOKENIZER:?set TOKENIZER to the matching tokenizer.json}"
PORT="jtag:${SERIAL:?set SERIAL to the USB debugger serial number}"
python3 opentsp-fpga/host/tang.py "$PORT" status
python3 opentsp-fpga/host/tang.py "$PORT" load "$PKG"
python3 opentsp-fpga/host/tang.py "$PORT" generate "$PKG" \
  --tokenizer "$TOKENIZER" --limit 8 "Once upon a time"
python3 opentsp-fpga/host/tang.py "$PORT" status
```

Expect the same completion and zero error bits. Check that memory is ready
and idle before issuing another request. Reload after a power cycle. The
first request includes boot. The host command's delivery rate includes
transport effects. See the [hardware measurements](https://github.com/neomosapiens/OpenTSP/blob/main/docs/fpga-prototype.md#measured-performance)
for the separate steady-state calculation.

### Know what the command checks

For a different connected host, copy `image.bin` and `image.json` from the same `PKG`, set `TOKENIZER` to the matching local file and run the host command from the OpenTSP checkout. `tang.py` reads the bitstream-independent image header. Programming the FPGA itself is a separate step described in the board guide.

1. **Status.** Expect `errors 0000000`, memory ready and idle. A blinking heartbeat tells you the oscillator runs. It cannot certify memory training.
2. **Load.** The tool checks length and checksum, transfers blocks, then checks the complete DDR image. Record the SHA-256 alongside the short transport checksum.
3. **Generate.** Confirm the immutable spans before the request. The state region changes during execution. For `P` prompt IDs the host limits the number of generated IDs to `positions − P + 1`. Empty input and exhausted context are errors.
4. **Compare.** Match the tokenizer and returned IDs first. On the example, `7454 2402 257 640` leads to `11 612 373 257 1310 2576 3706 20037`. Compare state separately when qualifying a new image.
5. **Measure.** The cold request took 62,537,573 board clocks at 50 MHz, or 1.25075146 s. The preloaded steady-state measurements are 17.772 prefill and 7.394 decode tokens/s. Host delivery timing includes additional overhead.

To reproduce a timing comparison, hold the clock and bitstream fixed. Measure several preloaded requests, change one of the two lengths at a time, and check that the stop index did not shorten a run. Divide the difference in clocks by the difference in executed steps and by the clock rate. The [published counter pairs](https://github.com/neomosapiens/OpenTSP/blob/main/docs/tang138k-run.json) include the separate head isolation experiment.

## Diagnose a compile failure

An invalid option can fail at `DeploymentConfig` construction. A valid request can still be rejected during compilation. Preserve the first structured diagnostic. This pattern wraps a call inside an application.

```python
from tspc.contracts import CompilationError

def compile_checked(source, output, config, **kwargs):
    try:
        return compile_onnx(source, work_dir=output, config=config, **kwargs)
    except CompilationError as error:
        print(error.phase, error.verdict, error.reason)
        print("evidence fields", sorted(error.evidence))
        raise
```

| Diagnostic | Practical response |
|---|---|
| `UnsupportedSignature` | Compare the actual operator, dtype, shape and state pairs with the selected interface. Minimize to a small graph. |
| `ConflictingConstraints` | Check route, residency, ranks, explicit stop index and resource overrides. A special stop index requires compatible indexed I/O. |
| `PlanningUnresolved` | Inspect the specific phase and evidence. A missing tool and a search that ran out of choices require different fixes. |
| `InvariantViolation` | Retain a minimal reproducer and the failing IR identities. Report it as an internal failure. |

## Troubleshooting

| Symptom | First check |
|---|---|
| Missing native tool, missing binding or a different import | Source the matching `env.sh` and inspect `python -c 'import tspc; print(tspc.__file__)'` outside the checkout |
| The compiler refuses the output path | Use a new, empty, non-symlink directory. Retain the old package for comparison |
| A stop index needs indexed device I/O | Check the target capability, graph inputs and first-index output. Use the ordinary ISS path without a stop index for tensor results |
| Placement fails | Inspect the first diagnostic for capacity, IQ or unsupported forms. Preserve the graph and selected profile when reporting it |
| Wrong token or state | Compare token IDs, first differing stage and raw KV in that order. Check width, byte order, precision and the position limit |
| JTAG reports a different identity or image check fails | Stop. Recheck the selected cable, bitstream and paired files before reloading |

For a compiler defect, retain the exact command, version, diagnostic, source
and profile hashes and a minimal input that may be shared. See the
[compiler architecture](../architecture/README.md) for the stage that owns
each decision.
