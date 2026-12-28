# TSPC architecture

TSPC makes two decisions at different scales. It assigns the graph's work
and state to devices, then gives individual instructions a place and a time
on each device. A profile describes the resources available to make those
decisions. The caller chooses the input signature, numerical policy and
deployment constraints. See the [user guide](../guide/README.md) to run the
examples and the [support inventory](../support/README.md) for accepted inputs.

## Three contracts meet at a target

| Contract | Fixed by | What can vary independently |
|---|---|---|
| Source semantics | Operators, signatures, types, effects and numerical policy | Different legal placements or rewrites can preserve the public result. A permission to approximate is part of the request. |
| Program geometry | SDK profile, compiler machine, assembly and verification rules | Many graphs can target one profile. Machine changes can alter queue capacity, instruction timing or the feasible slice assignment. |
| Execution interface | Named tensor descriptors, or the indexed DMA image accepted by the FPGA sequencer | A loader must understand the selected artifact and its lifecycle. An ISS tensor deployment and a linked board image have different entry points. |

<a href="https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html"><img src="../tang/tang-mega-138k-pro.jpg" alt="Sipeed Tang Mega 138K Pro Dock with its FPGA module and two DDR3 packages" width="390"></a>

The example maps to a Sipeed Tang Mega 138K Pro Dock with a Gowin GW5AST-LV138FPG676AC1/I0, 138,240 LUT4s, 340 block RAMs, 298 DSP units and 1 GB DDR3. A 50 MHz two-superlane processor uses 192 KiB of architectural SRAM. The 100 MHz, 256-bit DDR port serves the external payload. The physical implementation folds the datapaths over clocks while preserving observable architectural dates.

[Sipeed board specifications](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) · [Pro schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) · [Gowin GW5AST data sheet](https://cdn.gowinsemi.com.cn/DS1239E.pdf) · [Photo by Sipeed, MIT](../tang/LICENSE.sipeed.txt)

### Follow a compilation in the source tree

The following files are relative to `opentsp-compiler/`. The [source tree](https://github.com/neomosapiens/OpenTSP/tree/main/opentsp-compiler) contains the native implementation. The Python package carries the public interfaces and examples.

| Question | Entry point | Output or failure boundary |
|---|---|---|
| Which frontend and deployment constraints apply? | [`tspc/pipeline.py`](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-compiler/tspc/pipeline.py), `contracts.py` | Validate the public request and select the native or explicitly requested alternative route. |
| Which native command builds this candidate? | [`tspc/coordinator.py`](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-compiler/tspc/coordinator.py) | Candidate-specific lowering, bytecode, text and manifest. Distinguish missing build tools from unsupported graphs. |
| Which properties survive each level? | [`compiler/lib/IR/`](https://github.com/neomosapiens/OpenTSP/tree/main/opentsp-compiler/compiler/lib/IR) | `Semantics.cpp`, `Structured.cpp`, `Optimize.cpp` and `Distribution.cpp` establish the program before physical placement. |
| Where are the target-specific choices? | [Machine definition](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-compiler/compiler/machines/tang138k.json), `Physical.cpp`, `Windows.cpp` | Select the legal physical representation. A machine capability and a compatible signature jointly admit indexed windows. |
| Who chooses queue text and dates? | `Schedule.cpp` and [`WindowSchedule.cpp`](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-compiler/compiler/lib/IR/WindowSchedule.cpp) | Resource assignments, transfer descriptors, issue dates and fetch pages become verified IR-4 data. |
| Who loads the result? | `tspc/deployment.py` or [`tspc/_indexed_io.py`](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-compiler/tspc/_indexed_io.py) and the [board loader](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-fpga/host/tang.py) | Tensor descriptors are admitted into a runtime. Indexed instruction text is assembled and linked with the board data payload. |

## The native path

This diagram follows the native ONNX route in `tspc.pipeline.compile_onnx`.
The Python driver owns candidate selection and publication. The C++ tools
construct and check the IR. The selected execution interface determines
which files and runtime consume the final schedule.

```mermaid
flowchart TD
  source["Static model and bindings"] --> ir0["IR-0 · Source and semantics"]
  ir0 --> ir1["IR-1 · Structured computation"]
  ir1 --> opt["Optional rewrites at IR-1"]
  ir1 --> ir2["IR-2 · Distribution"]
  opt --> ir2
  ir2 --> ir3["IR-3 · Physical tiles and layouts"]
  ir3 --> ir4["IR-4 · Scheduled instructions"]
  machine["Machine, policy and constraints"] --> ir2
  machine --> ir3
  machine --> ir4
  ir4 --> emit["Emission, assembly and checks"]
  emit --> resident["Tensor deployment"]
  emit --> indexed["Indexed DMA package"]
  resident --> iss["ISS deployment runtime"]
  indexed --> sim["Stage ISS and RTL simulation"]
  indexed --> board["FPGA sequencer"]
```

| Boundary | Decision and invariant | Where to inspect it |
|---|---|---|
| IR-0 | Preserve source operations, types, optional inputs and literals. Resolve bindings and record shape, effect and numerical constraints | `tspc-import`, `--tsp-semantics`, [source semantics](../native-semantics/README.md) |
| IR-1 | Express the computation and dependencies in structured form. Optional rewrites must retain the public signature and required effects | `--tsp-structure`, `--tsp-optimize`, [structured IR](../native-structure/README.md) |
| IR-2 | Assign ownership to logical ranks and specify transfers and physical bindings. A single rank still passes through distribution | `--tsp-distribute`, [distribution](../native-distribution/README.md) |
| IR-3 | Map values to physical vectors, layouts and addressable windows on the selected machine. Check shapes, capacities and precision | `--tsp-tile`, `Physical.cpp` and `Windows.cpp` |
| IR-4 | Choose issue dates, resource assignments, transfers, refills and launch boundaries. Record the schedule and its parent identity | `--tsp-schedule`, `Schedule.cpp` and `WindowSchedule.cpp` |
| Emission | Verify the scheduled form, encode queue programs, place data and retain enough metadata to identify the execution | `tspc-sched`, `ots-asm`, `tspc.coordinator` and `tspc._indexed_io` |

A **level** describes what has been decided. A **revision** identifies a
particular step in a derivation. Rewriting IR-1 several times changes the
revision while keeping the same level. In the optimized TinyStories example
the revisions are 0, 1, 9, 10, 11 and 12 for IR-0, IR-1, optimized IR-1,
IR-2, IR-3 and IR-4 respectively. Consumers check the level, revision,
machine and relevant parent relationships. Other graphs can finish with different revision numbers.

### Inspect a derivation

After the [ONNX export](../guide/README.md#3-compile-tinystories-8m-for-the-fpga),
use the installed tool variables in the same shell. The example replays
the optimized candidate in separate invocations. The snapshots include
model literals. Save them outside source control.

```bash
IR="$(mktemp -d)"
"$TSPC_IMPORT" --format=onnx --expand-estimators --materialize-external \
  "$STEP" > "$IR/import.mlir"
lower_step() {
  "$TSPC_OPT" --tspc-machine=tang138k "$1" --emit-bytecode < "$IR/$2" > "$IR/$3"
}
lower_step --tsp-semantics import.mlir ir0.bc
lower_step --tsp-structure ir0.bc ir1.bc
lower_step --tsp-optimize=passes=all ir1.bc ir1-opt.bc
lower_step --tsp-distribute ir1-opt.bc ir2.bc
lower_step --tsp-tile=approximate-f32-matmul=true ir2.bc ir3.bc
lower_step --tsp-schedule ir3.bc ir4.bc
python - "$IR/ir4.bc" "$PKG/lowering.json" <<'PY'
import hashlib, json, pathlib, sys
ir, report = map(pathlib.Path, sys.argv[1:])
selected = json.loads(report.read_bytes())
assert selected["plan"]["optimized"]
assert hashlib.sha256(ir.read_bytes()).hexdigest() == selected["semantics"]
print(selected["plan"]["kind"], selected["plan"]["revision"])
PY
```

The check assumes the optimized form won with the same input, profile and
tool versions as in the user guide. For a different selection inspect
`attempts` and compare the matching candidate. A byte match detects a
divergence between the driver and the replay. Arithmetic correctness needs
a separate execution comparison.

## One result through every IR level

![The vocabulary projection from three ONNX operations to a physical dot.argmax window and a scheduled indexed image](../tang/tang138k-lowering.svg)

The following trace uses the optimized graph from the user guide. Percent-prefixed numbers identify values in these snapshots only. They can change after a rewrite. Compare typed operands, use lists, effects and origins before comparing printed numbers.

### IR-0 preserves what the caller meant

The exporter emits a static step with 18 inputs and 17 outputs. The two scalar controls are represented by single-element i32 tensors. Sixteen f16 state arrays are read and replaced. The public result is one i32 index. Input shapes, defaults, static literals, effects and required checks belong to the semantic contract.

There are **614** `tsp_source.onnx` operations and **120** `tsp_source.literal` definitions. The final three operations below use simplified notation. The real IR carries typed attributes, source slots and numerical information.

```text
%731 = Gemm(%730, %0, transB=1)                    [1,256] × [50257,256] → [1,50257]
%732 = ArgMax(%731, axis=1, keepdims=0, select_last_index=0)              → [1] i64
%733 = Cast(%732, to=i32)                                                → [1] i32
```

The output index on a tie is observable. Repeating the final real row as padding is safe only if lower indices keep priority. Changing to last-index selection could produce a padded ID. Resolve unsupported semantics at this level or report the restriction when a target cannot realize them.

### IR-1 exposes structured work and legal rewrites

[Structured programs](../native-structure/README.md) express domains, operand access, scalar programs and reductions. Here `map` applies per element, `reindex` changes how elements are addressed, `indexed` performs data-dependent access, `fold` reduces a domain and `contract` pairs free and contracted dimensions. The initial structured projection becomes `contract → fold → map`. A legal rewrite must preserve the outputs, state dependencies and required numerical order.

| Structured body | Literal | Indexed | Map | Reindex | Fold | Contract | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 120 | 2 | 454 | 42 | 51 | 65 | 734 |
| r9 | 120 | 2 | 273 | 42 | 51 | 65 | 553 |

The optimized tail is `%550 contract(%549, %0)`, `%551 fold(%550)` and `%552 map(%551)`. A reduction of 181 map definitions measures the change in this representation. A map can contain several scalar steps. Operation counts cannot predict physical clock time. Inspect the [optimization rules and cost accounting](../optimization/README.md) when evaluating a rewrite.

### IR-2 determines ownership and communication

The [distribution pass](../native-distribution/README.md) records who owns an operation, how a value reaches each consumer, where results return and how logical ranks bind to chips. An explicit placement must cover the relevant operations. Automatic placement can explore assignments subject to the topology and search budget. Transfers, collectives and state dependencies must remain well-formed.

This candidate has rank 0 bound to device 0, with no inter-chip transfers. The structured body still has 553 definitions. The distribution contract now constrains all later placements. The 158 stages of a generated token are local launches on this rank. They do not express 158 distributed pipeline stages. Similarly, a stage called `rank130` reduces class scores. Its name has no connection to a device rank.

### IR-3 assigns physical representations

[`Windows.cpp`](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-compiler/compiler/lib/IR/Windows.cpp) checks the indexed form and produces typed windows. The known input index addresses a tiled constant at vector 393,216. The position lookup starts at 1,263,104. The two reads become `gather.tile` and `gather.row` followed by `add.f32`. Both produce the same logical width of 256. A tied table can serve both lookup and final projection.

The 576 window definitions include 48 `dot`, eight `dot.rows`, eight `dot.columns`, eight `store.row`, eight `store.column` and one `dot.argmax`. Other windows handle conversions, broadcasts, scalar work and memory. A typical KV pair is stored so the score product can read keys as rows and the weighted sum can consume transposed values. The compiler rejects a state that requires conflicting layouts.

```text
%574   convert.f32.f16       1 × 256 → vector<8x32xf16>
%575   dot.argmax(%574)      window = [393216, 1571, 8, 50257, 256, 64]
                              result = vector<1x32xi32>, logical extent 1
```

| Field of this contraction window | Value | Derivation |
|---|---:|---|
| Weight base | 393,216 | External address in 32-byte vectors. The tiled projection starts here. |
| Row groups | 1,571 | Ceiling of 50,257 / 32 |
| Column tiles | 8 | 256 / 32 |
| Valid rows | 50,257 | Logical output extent before the index reduction |
| Group limit | 256 | Minimum of the slice depth, instruction loop bound and issue-date bound |
| Vectors per tile | 64 | 32 × 32 × 2 / 32. Four groups of 16 byte planes |

In this case the group limit follows `min(256, floor(65535 / (8 × 4)), floor((2²⁰ − 46 − 24 − 43 − 2 × 64) / (8 × 64)))`. The depth term wins. This is an upper bound before choosing a concrete reduction schedule. The six fields are specific to this window kind.

Count definition lines in the bytecode from the replay. The printer also serializes the operation list in metadata. Counting all occurrences of the string `tsp_tile.window` double-counts this program. The printed representation can be large even with dense elements elided. Pipe it straight to the filter.

```bash
"$TSPC_OPT" --tspc-machine=tang138k --mlir-elide-elementsattrs-if-larger=8 \
  < "$IR/ir3.bc" |
  LC_ALL=C grep -acE '^[[:space:]]*%[0-9]+ = "tsp_tile\.window"\('
```

### IR-4 schedules the windows

`tsp.schedule` adds the assignment of operations to queues, issue times, transfers, refills and launch boundaries. The 576 definitions remain. A producer's logical delay, position along a stream and ready operand date constrain a consumer. At a downstream distance of `d` positions, a result committed at date `c` arrives at the corresponding gap at `c + d`, subject to the instruction's sampling rule. A serializer must preserve these dates even when an FPGA datapath takes several clocks. The [stream regression](https://github.com/neomosapiens/OpenTSP/blob/main/docs/fpga-prototype.md#stream-visibility-under-stalls) shows why a premature physical write fails under a stall.

The scheduler places short-lived values into scratch and tracks their uses. Before an MXM overwrites its output quad, `spillResult` duplicates one live span for all aliases that still need it. The selected manifest reports `peak_scratch = 1176` in vector-plane words. This is the allocator's live high-water mark. Other storage includes matrix inputs, reserved ranges and refill pages. It cannot be subtracted directly from the device's total bits to infer another feasible schedule.

The selected ingress order is `EWEE`. The recorded sixteen slice IDs are `55, 52, 0, 53, 45, 44, 46, 1, 3, 54, 6, 5, 4, 47, 2, 7`. They come from placement under this machine and graph. A later schedule may choose a different assignment. The boot launch installs 98 refill pages of 16 text units, or 6,272 data bytes. Page ownership and the staged fetch capacity must agree with the IQ that receives the text.

## Decisions above and below a profile

`DeploymentConfig` carries rank count, bindings, state pairs, search budget
and optional numerical permissions. `tspc.pipeline` resolves the source and
machine, then calls `tspc.coordinator.compile_group`. The coordinator passes
these choices to the native tools and collects schedule, manifest and IR
identities. The [deployment guide](../pipeline/README.md) also covers the
StableHLO, PyTorch export and FX interfaces, placement objectives, and
explicit alternative routes. Check `result.pipeline`, `result.route` and
`result.departure` when comparing deployments.

The SDK profile gives the architectural geometry, bank organization, queue
limits and timing. The compiler machine file adds physical placement choices
and supported external I/O. For example, `tang138k` has 32 lanes and 12
active memory slices on either side. A half-precision install can take 16
byte planes from both sides together. Requiring all 16 on one side would
incorrectly reject this target. An instruction queue holds 128 32-bit text
units. The pager must budget both resident text and outstanding fetch data.

### Ordinary tensor programs

Tensor inputs and results have an explicit ABI. The scheduler tracks
lifetimes, chooses SRAM homes and can reuse a location after the last
consumer. Some programs need several images. For eligible pure results it
can partition the graph by output dependencies and supply arguments to an
image only when needed. A shared dependency can then require recomputation.
Effects and persistent updates restrict such cuts. The scheduler can retry
mandatory placement when optional chaining exhausts a bank. See
[physical feasibility](../native-feasibility/README.md) for limits and
failure classifications.

The generic deployment records bindings, program objects and data
requirements. `tspc.deployment.load` admits the descriptor against its
identity and device allocation. A handle owns the resources for invocation
and cleanup. Explicit multi-rank placement adds topology and link checks.
This deployment format has its own [runtime contract](../runtime/README.md).

### Indexed device programs

A machine may advertise `external_io = indexed-dma-v1`. The initial
structural test in `indexedABI` looks for two one-element i32 input tensors,
a lookup using the first input and a cast of an ArgMax as a scalar i32
result. Further validation checks the whole graph, optional state
replacements, the first-index rule, numerical forms and address bounds.
The Xlb3 interface requires one device-resident rank and one deployment
stage. Inside this stage the sequencer can run many independent queue images.

**A worked example.** The TinyStories exporter builds a 614-node ONNX step.
The first two inputs select a token and a position. Sixteen half-precision
state arrays carry eight key/value pairs. The same compiler passes handle a
table lookup without state. Model names, vocabulary size, weights and token
IDs are absent from the selection rule.

1. **Layout.** `Windows.cpp` derives typed `tsp_tile.window` values and
   explicit uses. Key rows support score products. Value columns support
   weighted sums. In the example, the 16 arrays each hold
   `16 × 256 × 16` half values. Together they occupy 2 MiB in board DDR.
2. **Schedule.** `WindowSchedule.cpp` allocates live scratch, places matrix
   traffic, schedules producers and consumers, and emits transfers and
   refills. The state-producing prefix ends at the last required update.
   A stateless graph can have an empty prefix. On this run IR-3 contains
   576 windows. The output has 118 prefix stages and 158 stages for a
   complete step. The prefix is part of the full list.
3. **Selection.** The vocabulary projection computes 50,257 dot products
   of width 256. Tiles of 32 rows need 50,272 slots. Repeating the last
   row for padding preserves the first maximum. When the graph permits,
   a running maximum and index are kept as tiles arrive. The example uses
   13 projection stages and 14 reduction stages, then one selection stage.
4. **Link.** The emitter accepts verified IR-4. `tspc._indexed_io` checks the
   device ABI, assembles the scheduled text, resolves refill data and builds
   the transfer descriptors. It publishes the complete directory from a
   temporary sibling. The ISS and RTL consume text and data separately.
   The board loader transfers a linked image and verifies its metadata.

The indexed driver compares the sum of last issue dates plus one over
scored stages. The functional and optimized forms here scored 1,418,420
and 1,382,366. The chosen form used 1,342,860 architectural cycles for one
complete step. The measured FPGA used about 6.76 million 50 MHz clocks
per steady-state decode step. These numbers answer different questions.
The linker leaves `cycles` unset and reports `schedule_span` explicitly.

## How candidate selection works

The ONNX driver records the model identity, resolves input defaults and state options, then asks the coordinator to build eligible forms. The functional search can propose explicit owner maps and chip bindings. Fixed source-operation owners are incompatible with replacing those operations by optimization. On the native single-rank example below, one binding survives. The driver still considers functional and optimized forms when requested.

```text
for each permitted placement and form
    lower with that candidate's options
    verify the IR and qualify the selected interface
    record the result or its phase and reason
    keep a successful candidate on strict improvement
publish the best qualified record and its attempts
```

A placement search can terminate at its first feasible placement under the corresponding objective. A bounded search does not prove global optimality. Ordinary and indexed deployments expose different scoring evidence. For an indexed candidate `qualify` sums `last + 1` over non-boot launches. An exact tie preserves the first successful candidate. Publication moves the score into `schedule_span` and sets `cycles` to null. A failed candidate can have a recorded reason while another succeeds. An internal `InvariantViolation` propagates to the caller.

| Stage of a review | What to compare |
|---|---|
| Same source? | ONNX and external data, input signature, numerical permissions and state pairs |
| Same target? | SDK profile digest, compiler machine digest, selected rank binding and ABI |
| Same candidate? | `attempts`, `plan.optimized`, scheduled bytecode hash (`semantics`), plan and manifest |
| Same payload? | Per-file digests, positions, stop index, fixed and mutable bounds |
| Same execution? | Prompt IDs, number of results, ISS statistics, per-stage memories and board counters |

The [SDK profile](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-arch-spec/config/tang138k.json) and [FPGA copy](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-fpga/config/tang138k.json) are byte-identical on the recorded revision. The compiler machine file has its own digest. It also describes placement and external I/O. Queue geometry alone would be insufficient to target the sequencer.

## Inside a scheduled vocabulary projection

![The 1,571 groups of vocabulary rows become 12 full chunks and a tail. A rank step carries the first maximum across chunks](../tang/tang138k-head.svg)

### Why the chunk holds 127 groups

`contractIndex` considers a materialized reduction and a version that carries the winner as it streams the weights. The online form needs optimization enabled, enough weight traffic to cover its vector work and enough slice space for its refill pattern. If these checks fail, the materialized version tiles the reduction by a power of two that fits. The [two-table example](../examples/indexed_vote.py) uses the same public entry point with different dimensions and no state.

For the streamed path the code caps the group count by the counter policy (127), the IR-3 bound (256) and the queue budget. With 16 vector queues and 128 text units per IQ, the third term is `floor(16 × floor(128 / 3) / 5) = 134`. The minimum is 127. This bound belongs to this implementation of the scheduler. It places no requirement on the vocabulary of a model.

```text
12 full chunks × 127 groups + 47 remaining groups = 1,571
1,571 × 8 tiles per group × 64 vectors per tile    = 804,352 vectors
804,352 × 32 bytes                                = 25,739,264 bytes
```

Each lane tracks its current maximum and the age of that winner in row groups. The carried peak starts at negative infinity. For a chunk beginning at group `s` with `n` groups, age `a < n` yields `(s + n − 1) × 32 + lane − a × 32`. If the winner did not change in the chunk, select the prior index. This lets the vector work overlap the projection and avoids retaining a full array of logits. Final reduction and tie handling must agree with the source across lanes as well as chunks. Test ties at a chunk boundary and the last partial tile.

### A worked trace from the simulator

| Stages per full step | Count | ISS cycles | Read vectors | Written vectors |
|---|---:|---:|---:|---:|
| `vector` | 66 | 56,572 | 2,832 | 0 |
| `matvec` | 32 | 399,296 | 393,216 | 0 |
| `update` | 16 | 7,412 | 36 | 4,224 |
| `dotrows` | 8 | 34,296 | 32,768 | 0 |
| `dotcols` | 8 | 34,296 | 32,768 | 0 |
| `rank` | 14 | 2,973 | 73 | 0 |
| `contract` | 13 | 807,472 | 804,352 | 0 |
| `index` | 1 | 543 | 4 | 0 |
| Total | 158 | 1,342,860 | 1,266,049 | 4,224 |

`update117` is the end of the prefix. The last layer must write its state, but a prompt-only step can stop there. A full step continues at `vector118` and enters the head at `rank130`. Each full contract launch reads 65,024 vectors in 65,264 ISS cycles. The tail `contract155` reads 24,064 in 24,304 cycles. The interleaved `rank` work ends at `rank156`. Combining the two roles gives 810,445 architectural cycles. `index157` is outside that boundary. Reproduce this table from `tang-sim --stats` with [the inspector](../examples/inspect_indexed.py) and the [simulation commands](../guide/README.md#5-compare-the-iss-and-rtl).

## From scheduled text to a running processor

For a named tensor deployment the runtime admits a checked descriptor and creates a handle for invocation. For indexed I/O, `tspc._indexed_io` checks the scheduled payload and asks the SDK assembler to encode instructions. It can reject overridable input defaults, a partial or incompatible state declaration, the wrong rank or residency, a stop ID outside the permitted range and unsupported per-image resource overrides. It does not choose new issue dates or recover a graph from the emitted text.

### One schedule has three consumers

| Reader | Inputs | What it checks or executes |
|---|---|---|
| `tang-sim` | Profile, `program.json`, `ddr.bin` | Run lists on the ISS and capture SRAM, external state and logical cycle totals |
| Verilator core | `flat`, `ddr.bin` and the reference stage dump | Recreate launches, insert memory stalls and check stage-visible bytes |
| Board sequencer | `image.bin` with offsets and checksums from `image.json` | Walk lists in DDR3, load queues, advance position and use selected IDs without a host dispatch per stage |

The common `lowering.json` report binds these outputs to the candidate and their digests. The image contains weights. Keep it in the same controlled storage as the model. The standard OpenTSP object format continues to keep weights separate. This linked board payload is a platform transport format.

### Reconstruct the linked image

The sequencer uses little-endian 32-bit words packed eight per 32-byte vector. Addresses below are vectors, with an exclusive end. They belong to the exact image in the [run record](https://github.com/neomosapiens/OpenTSP/blob/main/docs/tang138k-run.json).

| Vector interval | Payload | Lifetime |
|---|---|---|
| `[0, 393216)` | Backbone matrix tiles | Fixed |
| `[393216, 1197568)` | Shared token lookup and projection tiles | Fixed |
| `[1197568, 1263104)` | 65,536 vectors of K and V | Mutable across steps |
| `[1263104, 1275268)` | Other tables, constants and the final 196 vectors of instruction refill data | Fixed |
| `[1275268, 1290176)` | Stage text, stage records and DMA descriptors | Fixed |
| `[1290176, 1290212)` | Boot, prompt and generation lists | Fixed |
| `[1290212, 1290213)` | Five header words and zero padding | Fixed |

1. **Text.** A queue begins with `(queue_id << 24) | unit_count` and its 32-bit text units. The stage's complete text is rounded up to a vector boundary.
2. **Stage.** Its record holds text base, text vector count and `n_in | (n_out << 8)`. Input descriptors precede output descriptors. Each count must fit in eight bits.
3. **Transfer.** Each [DMA descriptor](https://github.com/neomosapiens/OpenTSP/blob/main/opentsp-fpga/rtl/board_dma.sv) spans eight words. The first holds a 25-bit base, index selector, lane mode and host flag. The next three hold layer and two index strides. The last four encode nested loops with a 20-bit count and a 12-bit stride. Indexing can select a row or a single byte lane for a transposed update.
4. **Lists.** A nonzero word sets bit 31 and combines a six-bit layer with the stage record address. Zero terminates each list. A prompt prefix can share stage records with the full decode list.
5. **Header.** The words are `[1290176, 1290177, 1290192, 256, 50256]` for boot, prefill, decode, positions and stop ID. Three zero words pad the vector. The loader passes the header offset to the board.

The original data occupy 1,275,268 vectors. Linking adds 14,945 vectors, giving 41,286,816 bytes. `image.json.fixed` names the two immutable spans on either side of KV. The first load checks the complete image. Subsequent requests check the immutable regions. The [board guide](https://github.com/neomosapiens/OpenTSP/blob/main/docs/fpga-prototype-board.md) explains the separate FPGA configuration.

### Decide where to make a change

| Proposed extension | First place to work | Useful falsification case |
|---|---|---|
| A new graph frontend or source operator | [Semantic import](../native-import/README.md), source semantics and structured legalization | A different axis, absent optional operand, unsupported dtype or effect |
| A new graph rewrite | Typed structured IR plus its legality check | Ambiguous ordering, a boundary tie, shared consumer or state update that blocks the rewrite |
| Another profile | SDK geometry, machine capabilities, resource checks and scheduler | A legal operation that cannot fit a single hemisphere or IQ on the new profile |
| A new indexed window | Physical representation, verifier and window scheduler | Unrepresentable shape, incompatible state layout or out-of-range transfer |
| A new board protocol | Encoder and linker together with the sequencer and host | Wrong header, stale text, invalid descriptor count and a stalled response |

Keep optional exporter logic in the frontend. Add a second unrelated graph to every new target feature test. Compare public outputs and state before using a lower score as evidence of improvement. See the [extension guide](../extending/README.md) for additional registration and verification rules.

## How to locate a discrepancy

| First difference | Compare |
|---|---|
| Input or IR-0 | Opset, initializer bytes, symbolic bindings, checkpoint export |
| IR-1 or IR-2 | Reduction order, state effects, candidate choice and rank ownership |
| IR-3 or IR-4 | Machine digest, bank placement, issue dates and queue refill ownership |
| Same schedule, different execution | Decoded instructions, packed words, then per-stage SRAM and KV bytes |
| Same tokens, different speed | Launch count and architectural cycles first, then stalls, memory traffic and board-clock counts |

Use [testing and evidence levels](../testing/README.md) to choose a check.
The measured FPGA example covers the [indexed instruction subset](../tang/README.md).
It does not establish support for other boards or full ISA conformance.
