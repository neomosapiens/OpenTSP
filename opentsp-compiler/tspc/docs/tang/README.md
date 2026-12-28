# Compile for the Tang Mega 138K Pro

See the [user guide](../guide/README.md) for a complete TinyStories-8M
request and the [architecture guide](../architecture/README.md) for the
compiler passes, machine description and indexed I/O contract.

`tang138k` is a machine description used by the native IR-0 through
IR-4 pipeline. Its two superlanes, 12 MEM slices per side, 256 words
per slice and 512-byte instruction queues come from the 0.1 profile.
There are two deployment formats.

* Ordinary tensor calls use the standard resident schedule, assembly,
  deployment manifest and ISS runtime. The compact allocation can place
  a 16-stream load across the two sides and reserve a quad on each for
  operands. Logical multi-rank tests use several simulated devices.
* The Xlb3 FPGA sequencer also provides the `indexed-dma-v1` interface.
  A compatible single-rank indexed step produces a loadable FPGA image.
  The sequencer only understands that interface. It keeps the model,
  persistent buffers and queue images in volatile DDR. Architectural
  SRAM is entirely on chip.

## Target and board contract

<a href="https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html"><img src="tang-mega-138k-pro.jpg" alt="Sipeed Tang Mega 138K Pro Dock with its FPGA module and two DDR3 packages" width="430"></a>

The tested Sipeed Tang Mega 138K Pro Dock uses a Gowin GW5AST-LV138FPG676AC1/I0 build targeting B. The device provides 138,240 LUT4s, 340 block RAMs and 298 DSP units. Two 512 MB DDR3 packages sit on the module beside the FPGA.

[Sipeed board specifications](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) · [Pro schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) · [Gowin GW5AST data sheet](https://cdn.gowinsemi.com.cn/DS1239E.pdf) · [Photo by Sipeed, MIT](LICENSE.sipeed.txt)

| What code sees | How Xlb3 supplies it |
|---|---|
| 32-byte vectors and 24 active SRAM slices | 192 KiB on chip. The 50 MHz core schedules shared matrix, vector and switch hardware. |
| One indexed input step | Boot, prefill and decode lists are loaded over JTAG. A local sequencer advances positions. |
| External 32-byte addresses | 25-bit vector indices. A 100 MHz, 256-bit user port feeds the 400 MHz, 32-bit DDR3 interface. |
| Program text | 128 32-bit units per active IQ. Additional text can enter through scheduled fetch pages. |
| State | Mutable DDR spans and fixed spans receive different checks between runs. |

Inspect the [machine file](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-compiler/compiler/machines/tang138k.json), [SDK profile](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-arch-spec/config/tang138k.json), [RTL mapping](https://github.com/neomosapiens/OpenTSP/blob/main/docs/fpga-prototype.md) and [hardware bring-up procedure](https://github.com/neomosapiens/OpenTSP/blob/main/docs/fpga-prototype-board.md). The measured board used the 15-row-bit controller. Verify the device revision and memory geometry of any other board.

## Compile a step

After building the matching native tools and Python package, run from
the OpenTSP checkout. Set `BUILD` to the external build directory.
Set `STEP` to a static ONNX file, and `STOP` to the terminal output
index or 65535 to disable early stopping.

```bash
source "$BUILD/env.sh"
OUT="$(mktemp -d)"
tspc-tang "$STEP" --profile tang138k --mxm32 --end-token "$STOP" -o "$OUT/board"
```

The command is a wrapper over the public Python API. This equivalent
call uses a separate directory.

```python
import os
from tspc.contracts import DeploymentConfig
from tspc.pipeline import compile_onnx

config = DeploymentConfig(profile="tang138k", optimize=True, approximate_f32_matmul=True)
result = compile_onnx(os.environ["STEP"], work_dir="example-out", config=config,
                      stop_index=int(os.environ["STOP"]))
assert result.pipeline == "native-ir0-ir4"
assert result.route == "indexed-dma-v1"
print(result.path)
```

Set the shell variables with `export` before the Python example. Use
an empty or new output directory. With optimization enabled the driver
compares the checked structured and optimized forms. The issue span
in the report counts scheduled issue dates. Measure execution cycles
on the ISS and FPGA clocks on hardware.

## How the compiler chooses a layout

1. `tspc-import` reads the input and the ordinary `--tsp-semantics`
   and `--tsp-structure` passes construct checked source and structured
   IR. The optional native optimizer can combine scalar expressions.
2. `--tsp-distribute` materializes IR-2 ownership. This sequencer
   requires a single device. The profile advertises its external I/O
   capability in the compiler's machine description.
3. `--tsp-tile` derives typed `tsp_tile.window` values, matrix and
   gather layouts, state ownership, and affine transfer bounds from
   IR-2. Replay against the parent checks the physical revision.
4. `--tsp-schedule` allocates scratch by liveness, selects ingress
   slices, assigns instruction queues and issue times, inserts refill
   pages and cuts launches at SRAM boundaries. IR-4 records these
   decisions and both transfer lists. The prefill prefix ends at the
   last required state write. A stateless prefix can be empty.
5. `tspc-sched` accepts only a verified IR-4 revision for this
   interface. The SDK assembles its frozen instructions, relocates the
   refill payloads and links the descriptors. `program.json` and
   `flat` contain the program. Simulation loads packed data separately
   from `ddr.bin`. The board receives the combined `image.bin` with
   `image.json` describing the header and checksum intervals.
   `lowering.json` records input and IR hashes, tool identities,
   decisions, scratch use, instruction inventory and artifact hashes.

IR level and revision are separate fields. An optimizer rewrite can
advance the revision while remaining within IR-1. Both forms finish
at IR-4. The functional form materializes blocks for a separate index
reduction. The optimized form may fuse it into the producer.

The scheduler can combine adjacent constant matrix rows with a common
input and keep a running first-index maximum when a contraction feeds
one reduction. The physical placement in the machine description is
calibrated offline on integer-valued, synthetic matrix probes. To
repeat the experiment, build the core, export the simulator paths
below and run `python opentsp-compiler/tools/calibrate_indexed.py
--profile tang138k --core "$TANG_CORE" --report "$OUT/placement.json" -j 8`.
The objective is the sum of contraction clocks measured by Verilator.
Every candidate uses the same generated inputs and must agree with
the ISS and independent integer results. This measures the RTL core
under the simulator's memory assumptions.

## Indexed I/O contract

* The first two arguments are one-element i32 tensors for a row index
  and invocation ordinal. Static f16 state arrays are optional. Each
  state has one unaliased replacement output. The scalar i32 return
  is a first-index ArgMax cast. It must fit the indexed table and the
  sequencer's 16-bit field. The input sequence and stop condition
  belong to the deployment. No token IDs are part of the compiler.
* Supported building blocks include row gathers, whole-vector element
  maps, linear views, casts, power-of-two last-axis folds, single-row
  MatMul and unit-scale Gemm with a constant right operand, and paired
  batched products against ordinal-indexed state. An indexed state
  has shape `[B,T,VL/2]` with even B and T a multiple of VL.
  A consumer can request row or transposed storage. The compiler
  checks bounds on SRAM, DMA strides, address loops and IQ use.
  A contraction feeding the index reduction may have a partial final
  tile. Its padding repeats the last row to preserve first-index ties.
  Unsupported layouts and numerical operations, including Log on Xlb3,
  cause compilation errors.
* `--mxm32` opts in to this interface's approximate numerical contract.
  Matrix inputs must explicitly widen from f16. Constant elements must
  round-trip exactly through finite f16. Groups of 32 products round
  to f32 and accumulate in order. Reductions use a fixed tree and
  superlane folds. Reciprocal square roots use RSqrt. Near ties may
  change relative to a framework running f32. The ISS is the execution
  reference for the compiled program.
* This is the instruction subset of an FPGA prototype. Tests on these
  programs cannot establish full OpenTSP conformance or arbitrary graph
  support. In particular, a portable multi-chip bundle requires its
  runtime and cannot be loaded by the board sequencer.

## Reproduce the TinyStories-8M example

Use the optional model exporter with a local trusted checkpoint and
matching tokenizer. The example uses revision
`8612e3b15c66ffa94eaa6ee0de5c96edd2d630af`. Its eight layers and
256 positions are properties of this input graph. Earlier prompt
tokens run the state prefix. The final input token runs the complete
step. Tokenization and display are host functions. Row lookups,
attention, persistent state updates, projections, normalization,
nonlinear operations and selection run on the device.

```bash
source "$BUILD/env.sh"
OUT="$(mktemp -d)"
export STEP="$OUT/step.onnx" STOP=50256
python -m opentsp_models.tinystories "$CHECKPOINT" "$STEP"
tspc-tang "$STEP" --mxm32 --end-token "$STOP" -o "$OUT/board"
cargo build --release -p tang-sim
bash opentsp-fpga/sim/build.sh "$OUT/rtl" core
export TANG_CORE="$OUT/rtl/core"
export TANG_SIM="${CARGO_TARGET_DIR:-target}/release/tang-sim"
export TANG_PROFILE="$PWD/opentsp-fpga/config/tang138k.json"
PKG="$OUT/board"
"$TANG_SIM" "$TANG_PROFILE" "$PKG" --dump "$OUT/stages" \
  --stats "$OUT/stats.tsv" --dump-kv "$OUT/kv" 8 7454 2402 257 640
"$TANG_CORE" "$PKG/flat" "$PKG/ddr.bin" --check "$OUT/stages" \
  --gaps 1109 8 7454 2402 257 640
just compiler-tang
```

The expected IDs after “Once upon a time” are
`11 612 373 257 1310 2576 3706 20037`. The dump holds active SRAM
after each non-boot launch. The last file holds raw state bytes.
The regression suite also compiles a separate stateless retrieval
graph, checks renamed graphs, and rejects early emission and changes
to the frozen schedule.

### Verify the launch lists before moving the files

```bash
python -m tspc.docs.examples.inspect_indexed "$PKG" --stats "$OUT/stats.tsv"
```

The [inspector](../examples/inspect_indexed.py) checks the local digests, selected schedule, header offsets and list terminators. For the example, expect 118 prefill and 158 decode launches. `image.bin` has 1,290,213 vectors including the lists and header. Use the [architecture guide](../architecture/README.md#reconstruct-the-linked-image) to decode the seven regions and reproduce the LM head's stage totals.

If the model is unavailable, run the [checkpoint-free classifier](../examples/indexed_vote.py) as described in the [user guide](../guide/README.md#2-compile-and-run-without-a-board). Its four-launch decode list and empty prefix make a useful check that the target does not require the TinyStories graph.

## Run on a configured board

Transfer the unmodified image and metadata. Set `PKG` on the connected
machine. Set `TOKENIZER` to the local tokenizer and `PORT` to `jtag:`
followed by the USB Debugger serial number. The loader needs libftdi1
and the Python tokenizers package.

```bash
python3 opentsp-fpga/host/tang.py "$PORT" status
python3 opentsp-fpga/host/tang.py "$PORT" load "$PKG"
python3 opentsp-fpga/host/tang.py "$PORT" generate "$PKG" \
  --tokenizer "$TOKENIZER" --limit 8 "Once upon a time"
```

Reload after power loss, configuration or a program change. Loading
replaces volatile memory. Generation checks the immutable regions.
Keep model inputs, packed weights and generated programs outside Git.
