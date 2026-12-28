# OpenTSP on the Tang Mega 138K Pro

The `tang138k` prototype runs a compiled [TinyStories-8M](https://huggingface.co/roneneldan/TinyStories-8M) step on two superlanes. Once the image is loaded, a single request runs the prompt and continues generating on the board. The host tokenizes text, sends IDs and displays the reply.

| Measured system | Configuration or result |
|---|---|
| FPGA | GW5AST-LV138FPG676AC1/I0, build target GW5AST-138B |
| OpenTSP | 50 MHz, two 16-byte superlanes, 32-byte vectors |
| Memory | 192 KiB architectural SRAM on chip, 256-bit DDR3 user port at 100 MHz |
| Routed design | 63,576 logic units, 68,930 registers, 340 of 340 BSRAMs, 144.5 of 298 DSP units |
| Worst constrained slack | +0.192 ns setup, +0.181 ns hold |
| TinyStories-8M, one sequence | 17.772 prefill tokens/s, 7.394 decode tokens/s, 72.536 ms for the LM head |

[Build the board image](../opentsp-compiler/tspc/docs/guide/README.md) · [Build and configure the FPGA](fpga-prototype-board.md) · [Measurement method](#measured-performance) · [Run record and hashes](tang138k-run.json) · [Supported subset](#limits)

## Identify the board

[![Sipeed Tang Mega 138K Pro Dock, with the GW5AST module in the middle, DDR3 at its right and the USB debugger on the right edge](../opentsp-compiler/tspc/docs/tang/tang-mega-138k-pro.jpg)](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html)

The photograph shows the Sipeed Tang Mega 138K Pro system-on-module on its Pro Dock. Find the square FPGA in the center and the two DDR3 packages immediately to its right. On the right edge, the lower of the two USB-C sockets is labeled JTAG & UART. The DC input sits above them. This is a product photograph. It cannot identify the markings on the tested unit.

[Sipeed board specifications](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) · [Pro schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) · [Gowin GW5AST data sheet](https://cdn.gowinsemi.com.cn/DS1239E.pdf) · [Photo by Sipeed, MIT](../opentsp-compiler/tspc/docs/tang/LICENSE.sipeed.txt)

| Layer | Product or device capacity | Connection to the measured prototype |
|---|---|---|
| Pro module | 50 × 70 mm, 22 nm Gowin Arora V GW5AST-LV138FPG676AC1/I0 | The flow selected device version B. [Sipeed’s revision notes](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) explain the B/C distinction for shadow RAM. This build disables distributed SRAM and uses no `RAM16` cells. |
| FPGA package | FPG676A, 27 × 27 mm, 1 mm pitch, 676 ball positions, 312 I/Os | The routed port report identifies 85 signals. Package coordinates and die row/column numbers are different address systems. |
| Fabric | 138,240 LUT4s and 138,240 fabric registers, 298 DSP units, 12 PLLs, 16 global clocks | 50 MHz processor, 100 MHz DDR user interface. The router's register denominator also includes I/O capacity. |
| Block SRAM | 340 blocks × 18 Kibit = 6,120 Kibit = 765 KiB of raw bits | All 340 blocks are occupied. Packing, read ports and parity widths determine usable capacity. Architectural SRAM consumes 87 blocks for 192 KiB of payload. |
| External storage | Two 512 MB DDR3 packages and two 128 Mbit flash devices | The DDR3 controller drives a 32-bit bus. Weights, stage text, transfer lists and KV live in DDR3. The tested configuration leaves flash untouched. |
| Dock | 12 V DC input, USB JTAG/UART debugger, six user LEDs, four buttons, PCIe edge, two SFP+ cages and a Gigabit Ethernet port | Xlb3 uses JTAG for commands and replies. PCIe, the transceivers, Ethernet and the hard AE350 processor do no inference work. |

See the [Arora V family](https://www.gowinsemi.com/en/product/arora-v-fpga/), [device tables 1-1 and 1-2](https://cdn.gowinsemi.com.cn/DS1239E.pdf#page=11) and [controller configuration](https://github.com/sipeed/TangMega-138KPro-example/tree/d3cebf1703f1bcd06dca8a53bf2b660c86a5ec16/ddr_test/Hynix_400MHz). Board-level capability, a configured clock and measured traffic answer different questions. The rates below use the actual 400 MHz DDR interface configuration. The tested memory part number was unreadable.

## From the die to the RTL

![Schematic of the GW5AST resource bands aligned with the corresponding logic, SRAM, arithmetic, clocks and I/O of the OpenTSP implementation](images/tang138k-die.svg)

Read this schematic alongside [Gowin DS1239-1.0.3E, figure 2-1](https://cdn.gowinsemi.com.cn/DS1239E.pdf#page=14). A configurable function unit (CFU) provides logic and registers. A configurable logic section (CLS) is a finer unit the router reports. The colored stripes explain which resource classes serve which RTL. A schematic cannot locate an individual multiplier. The [package map](#from-the-dock-to-the-package), [block RAM placement](#where-the-memories-land) and [critical path](#a-setup-path-in-physical-coordinates) use tool coordinates.

| Follow a signal | RTL hierarchy under `tang138k_top` | Resource and boundary |
|---|---|---|
| A request or a returned token | [JTAG link](../opentsp-fpga/board/link.sv) → [board sequencer](../opentsp-fpga/rtl/tang_board.sv) | Dedicated `GW_JTAG` registers and asynchronous FIFOs cross TCK into the core clock domain. |
| A program stage | `u_board` → `u_core` → queue generators | The sequencer prefetches text. The seven groups decode from synchronous memory into ready events. |
| A committed operand | [`u_board/u_core/u_store`](../opentsp-fpga/rtl/tang_store.sv) | 87 SRAM blocks and 46 committed-stream blocks supply data. Physical backpressure can stop the next date. |
| A matrix product | `u_core/u_mxm` → [dot pipeline](../opentsp-fpga/rtl/mxm_dot.sv) | 17 memory blocks, DSP products and an exact reduction before f32 rounding. A block consumes two input beats per row. |
| A vector or switch operation | `u_core/u_vxm`, `u_core/u_sxm` | Two vector pipelines share function hardware. The switch routes eight bytes per clock. Synthesis reports six and zero block RAMs respectively. |
| A future result | `u_store/u_dates` → pending → committed | Reservation logic assigns the logical date. A 75-block store separates fill time from visibility. |
| A model read or KV write | [`u_board` DMA](../opentsp-fpga/rtl/board_dma.sv) → [`u_bridge`](../opentsp-fpga/rtl/board_cdc.sv) → `u_ddr3` | Core requests cross to the 100 MHz user clock. The bridge consumes 17 block RAMs and the DDR IP consumes 24. |

### From the Dock to the package

![Routed port coordinates on the 26 by 26 package index. DDR3 uses banks 6 and 7, JTAG uses bank 10, system signals use banks 3 and 4](images/tang138k-package.svg)

The diagram indexes all 676 ball positions with A1 at the upper left. Colored points are the 85 ports in `tang138k.rpt.txt`, section 7. Gray positions include supply, ground, reserved and unused balls. Use the [physical constraints](../opentsp-fpga/board/tang138k_pro.cst) and the [schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) for board orientation. Dedicated JTAG ports appear in the report even though the user constraints omit their locations.

| Bank | Named ports | Examples and purpose |
|---|---:|---|
| 6 | 44 | 32 data, 4 data mask and 4 complementary DQS pairs |
| 7 | 27 | 15 address, 3 bank, CK pair, CKE, CS, RAS, CAS, WE, ODT and reset |
| 10 | 4 | H12 TCK, H11 TMS, H10 TDI, J10 TDO |
| 3 | 8 | P16 `sys_clk`, P15 TX, N16 RX and LEDs 1 through 5 |
| 4 | 2 | K16 active-low reset, J14 LED 0 |

For example, a store to the transposed V cache can update one byte of a 32-byte vector. `top.sv` inverts the 32 byte enables into the controller mask. The controller presents four physical mask pins over eight DDR transfers. A logical 25-bit vector index selects a 32-byte location. The IP receives `{1'b0, address, 3'b000}` in units of 32-bit words. Address geometry, byte enables and data width must agree across this boundary.

## Board data path

![JTAG connects the host to the sequencer and two-superlane core. A separate 256-bit DDR3 path supplies program and model data.](images/tang138k-board.svg)

1. **Load once.** The [JTAG link](../opentsp-fpga/board/link.sv) transfers an image and commands. The image header selects boot, prompt and generation lists. The host can check the resident bytes before starting.
2. **Run a list.** The [sequencer](../opentsp-fpga/rtl/tang_board.sv) prefetches stage text, loads instruction queues (IQs) between runs, then starts the core. The [DMA engine](../opentsp-fpga/rtl/board_dma.sv) walks transfer descriptors. Position, layer and token indices select rows without a host round trip.
3. **Compute and retain state.** Stage restarts preserve SRAM. The compiler schedules the core's receive and send instructions against DMA. The board keeps the key/value (KV) cache in DDR3 across positions. It feeds the greedy choice back as the next input and reports each ID, then the clock and cycle counters.

The [top level](../opentsp-fpga/board/top.sv) uses the 50 MHz crystal on [pin P16](../opentsp-fpga/board/tang138k_pro.cst) for `sys_clk`. The DDR3 configuration has 15 row bits, 10 column bits, three bank bits and a 32-bit bus at 400 MHz. Double data rate gives a theoretical 3.2 GB/s, equal to 32 bytes × 100 MHz on the user port. Arbitration, command acceptance, stalls and byte masks reduce useful throughput. The diagram shows functional connections. The placement view below locates the board, bridge and core memories.

The [clock bridge](../opentsp-fpga/rtl/board_cdc.sv) separates commands from replies. Each FIFO synchronizes registered Gray pointers through two registers. DDR-side pointers are presented on the falling edge. The controller reserves a response tag before a read, caps outstanding reads at 60 and has a 128-entry return FIFO. Byte enables support updates to the transposed value cache.

## Logical machine and physical resources

The [OpenTSP profile](../opentsp-fpga/config/tang138k.json) defines the geometry, delay in **architectural cycles** and queue capacities seen by a program. The [compiler machine file](../opentsp-compiler/compiler/machines/tang138k.json) describes the target's capabilities and I/O contract. The RTL can spend several **50 MHz clocks** on one architectural cycle while preserving the dates of visible results. Profile declarations alone do not establish RTL support for an opcode.

| Contract | Implementation |
|---|---|
| Two superlanes, 16 byte lanes each | A stream word is 256 bits. Matrix loads read two adjacent byte planes together from the even and odd stream banks. |
| Two rows, 32 streams per row, 45 positions | The committed file uses 48 physical diagonals per stream. A separate store holds pending writes. |
| 12 active memory slices per hemisphere | The 88-entry address space has active IDs 0–11 and 44–55. Each active slice has 256 words of 32 bytes. All 24 × 256 × 32 bytes (192 KiB) reside in on-chip block RAM. |
| 512 bytes of IQ per active queue | One 128 × 32-bit region per queue. The generators share instruction memories within each group. Text is loaded between stages. The core also supports a restricted `Ifetch`. |
| f16 32 × 32 matrix, two planes per hemisphere, two accumulator indices | Each superlane supplies eight physical products per clock. A row takes two beats for all 32 lanes. Product sums retain full precision through the dot reduction before the f32 rounding step. One adder updates the f32 accumulator. |
| 32 logical vector elements | Two physical lane pipelines, one per superlane, and a shared special-function pipeline. Within-superlane reductions preserve the original order. |
| Switch operations | Eight byte lanes per clock. Sixteen maps feed Shift, Permute and Distribute. |

**On-chip SRAM.** Three banks of 2,048 × 256 bits implement the active slices. Four address generators each cover six slices. Within each group, the pair number selects the bank. The generator number, slice within the pair and word select the address. One generator can issue a load while another samples a store operand. Separate RAM addresses carry the load and the returning store. The load interlock checks all four outstanding store tags. A load reserves a pending slot immediately and uses the data port on return. While that port is free, an ingress vector can be accepted in the load issue clock with a separate reservation.

The [core](../opentsp-fpga/rtl/tang_core.sv) has seven hardware event generators, four for memory and one each for vector, matrix/switch and link queues. They decode parcels and loops ahead of execution. The issue state machine selects ready events and waits for physical operands, space, ingress data and execution results. It shares datapaths between events within an architectural cycle. A matrix product can proceed while the front end does other work. The cost of sharing is substantial, especially when streaming the vocabulary projection. A logical cycle can span many processor clocks.

The vendor flow maps wide storage onto `SDPX9B` blocks, packs narrow memories into depth-appropriate configurations, and registers the memory outputs. The text prefetch FIFO and the seven event queues use synchronous RAM reads. Short delay lines use registers. Use the placement and timing views below to trace physical sites. The original exploration under `opentsp-fpga/floorplan` uses [Apicula](https://github.com/YosysHQ/apicula) data and is separate from this build.

![The issue logic reads committed streams, reserves dated results and feeds execution units. A 32-lane dot product uses two beats.](images/tang138k-core.svg)

### Following a matrix row

The [matrix engine](../opentsp-fpga/rtl/tang_mxm.sv) installs eight rows at a time from eight pairs of byte planes. Four installs fill a 32 × 32 tile. On `ABC`, lanes 0–7 and 16–23 supply the first 16 products. Lanes 8–15 and 24–31 supply the other 16. The [dot pipeline](../opentsp-fpga/rtl/mxm_dot.sv) returns the rounded result 14 clocks after the second beat. A tile occupies 64 input beats. Feeding, filling and draining the pipeline, waiting for operands and processing `ACC` all affect elapsed time. The 32 row results become available together for the accumulator, which processes one per clock.

The [vector engine](../opentsp-fpga/rtl/tang_vxm.sv) and [switch](../opentsp-fpga/rtl/tang_sxm.sv) time-share their own hardware. The scheduler must still respect all logical latencies. In this profile the skew fields are zero. An IQ fetch has 28 cycles of latency, a 16-byte/cycle rate and eight staging entries. Stream destinations and instruction timing are expressed in the same architectural coordinates as the ISS.

| Selected operation | Logical delay in cycles |
|---|---:|
| Host receive | 2 |
| SRAM read | 10 |
| Shift / Permute, Distribute | 12, 16 |
| Matrix install, `ABC`, `ACC` | 14, 24, 46 |
| Vector arithmetic, Exp / TanH / RSqrt | 24, 60 |

### Follow one tile across the chip

Take the first full chunk of the vocabulary projection, `contract131`. One 32 × 32 half-precision tile occupies 2,048 bytes, or 64 DDR vectors. At full utilization that many beats take 640 ns at the user port. The dot input alone takes 64 core clocks, or 1.28 µs. These are lower bounds for individual operations. They overlap and exclude arbitration, pipeline fill, retirement and stage loading.

| Step | Clock or logical time | What changes |
|---|---|---|
| Fetch | DDR user clock | DMA reads the packed tile through the command FIFO. Reply tags direct each 256-bit vector to its consumer. |
| Receive | Core clock and an architectural RX delay of 2 | The ingress path reserves a dated stream destination. An empty return FIFO holds physical progress. |
| Install | Four groups of eight rows | Adjacent byte planes form f16 operands. Each superlane contributes half the row. |
| Dot and accumulate | 64 input beats, then dependent results | MXM consumes two beats per row, accumulates over eight column tiles and reserves the result planes. |
| Rank | After a chunk of row groups | Vector operations update the maximum and winner information. Only the selected index returns to the request loop. |

![One 32 by 32 tile uses 64 DDR vectors. Twelve chunks of 127 groups and a tail of 47 feed the running maximum](../opentsp-compiler/tspc/docs/tang/tang138k-head.svg)

The [compiler derivation](../opentsp-compiler/tspc/docs/architecture/README.md) explains how the graph selects this schedule. The stage reads 65,024 weight vectors. The ISS counts 65,264 logical cycles for it. Those nearby numbers have different units. The hardware counters below measure the cost of actually supplying the data and running the shared pipelines.

## Stream visibility under stalls

A value at gap `g` in architectural cycle `c` follows a diagonal `g − c`. Several writes can target the same diagonal at different dates. In the original implementation an early physical write could overwrite a still-live value when a later operation stalled. The [reproducer](../opentsp-fpga/tests/test_stream.py) issues reads of `0x11` and `0x22` at dates 0 and 8. They are due at 10 and 18. A receive stalls the physical core. Stores must still sample the first byte at 12 and the second at 20. Early reuse yielded `0x2222` where the ISS required `0x2211`.

The [calendar](../opentsp-fpga/rtl/stream_calendar.sv) reserves one slot per byte plane at issue. The logical commit date and producer class choose the region. The count at that date chooses the slot. Capacity assumes a supported, legal program without conflicting writers at the same station, stream and date. The two VXM latencies share a single date count.

| Source | Logical latency | Dates × slots | Total |
|---|---:|---:|---:|
| VXM lane or function | 24 or 60 | 64 × 64 | 4,096 |
| SRAM read | 10 | 16 × 32 | 512 |
| MXM accumulator | 46 | 64 × 4 | 256 |
| SXM Distribute | 16 | 32 × 4 | 128 |
| SXM Shift or Permute | 12 | 16 × 4 | 64 |
| Host receive | 2 | 4 × 4 | 16 |

The [store](../opentsp-fpga/rtl/tang_store.sv) keeps all 256 data bits and 12 destination bits in each pending entry. It uses 5,072 of 5,120 physical entries. Each date ring extends beyond its maximum logical latency. Physical stalls leave the calendar in place. The accumulator books four planes before its result is ready. Later fills must meet the reserved date. The calendar can read ahead while a consumer is stalled. It holds read data and valid bits together until the current date can retire them. The issue logic permits early writes only to gaps that remaining consumers cannot sample. The registered write path preserves read-before-commit at each date. A final ACC, TURN or RX plane can finish its private write one clock into the next date. The corresponding gaps are 2, 4 and 5. The core has no stream input at those gaps or at 3, 5 and 6 one date later. The physical diagonal stays constant and the checked simulator verifies the original due date. The delay cells between the calendar taps shift on a registered enable. Allocation and retirement use the current counts, including on consecutive advances. Pending-store slot overflow sets a sticky error.

The issue logic uses the diagonal modulo 64. At time `t` the store recovers the gap as `(diagonal + t) mod 64`, then selects committed row, stream and `(gap − t) mod 48`. Distinct live gaps from 0 through 44 cannot collide in this file at the same instant. The crucial extra rule is deferred retirement. Address arithmetic alone cannot prevent a premature overwrite.

Startup primes the queue heads without consuming a logical cycle. Stage completion waits for outstanding stream commits, address configuration, fetched IQ delivery and physical drain. An instruction's consumer readiness delay alone does not create a pending architectural write. See [the alias test](../opentsp-fpga/tests/test_stream.py) and [the simulation monitor](../opentsp-fpga/sim/reuse_check.svh), which tracks full commit dates and uses an independent 64-diagonal shadow file.

### Reproduce the stalled receive

The following isolates the core from the physical board. Use the simulator paths from the [user guide](../opentsp-compiler/tspc/docs/guide/README.md#2-compile-and-run-without-a-board). From the repository root, generate the original three-stage fixture with one receive, no time shift and a shared diagonal. The fixture uses fixed test bytes and needs no checkpoint.

```bash
case_dir="$(mktemp -d)"
python3 -B - "$case_dir" <<'PY'
from pathlib import Path
import runpy, sys
fixture = runpy.run_path("opentsp-fpga/tests/test_stream.py")
fixture["package"](Path(sys.argv[1]), separate=False, count=1, shift=0)
PY
python3 opentsp-fpga/sim/flat.py "$case_dir" > "$case_dir/flat"
"$SIM" "$PROFILE" "$case_dir" --dump "$case_dir/reference" 1 0
for gate in 0 20 80 160 4096; do
    "$CORE" "$case_dir/flat" "$case_dir/ddr.bin" \
        --check "$case_dir/reference" --delay-last "$gate" 1 0
done
```

The [core harness](../opentsp-fpga/sim/core.cpp) withholds each stage's last input until the local clock index reaches the selected gate. That index is a minimum release time. It is not an additive delay. The sums below cover all three stages. Each run compared the stage-visible SRAM with the ISS, produced decimal 8,721 (`0x2211`) and reported `passed`.

| Last input gate (clocks) | 0 | 20 | 80 | 160 | 4,096 |
|---|---:|---:|---:|---:|---:|
| Verilator core clocks | 294 | 295 | 338 | 498 | 8,370 |
| Architectural cycles | 76 | 76 | 76 | 76 | 76 |

The fixture also allows an independent diagonal as a control, a second receive, and shifts around the 48-slot file and 64-date rings. With a shift of `k` the expected count is `76 + k`. This experiment distinguishes unchanged architectural observations from a changing physical cost. The short test exercises the stream path. It leaves DDR training and clock-domain checks to other tests.

## What runs on the FPGA

The [TSPC target](../opentsp-compiler/tspc/docs/tang/README.md) compiles a recurrent ONNX graph to the sequencer format. It emits distinct prefill and generation lists. Prefill drops operations after the last required KV update. Generation includes the vocabulary projection and greedy selection. The optimized compiler interleaves maximum and index tracking with tiled projections. It generates its own instruction queues and DMA descriptors.

The compiled program performs token and position lookup, all eight transformer blocks, attention, KV updates and final selection on the device. See the [compiler architecture](../opentsp-compiler/tspc/docs/architecture/README.md) for how the graph becomes queue text and transfer descriptors.

### Hand-scheduled reference

The [reference program](../opentsp-fpga/program/tinystories.py) uses board DDR3 for immutable tables, weights, program text and a mutable 2 MiB KV cache. DMA feeds and drains the existing OpenTSP host streams. DDR3 holds no architectural SRAM slices. Both prefill and greedy generation execute all eight transformer blocks on the programmed device.

| Stages | Computation |
|---|---|
| `embed` | Token and position lookup, vector addition and attention mask |
| `norm_0`, `norm_1`, `norm_2` | Residuals and f32 normalization using RSqrt |
| `queries`, `out`, `expand`, `contract` | Q/K/V, attention output and MLP projections |
| `cache`, `scores` | Store K rows and V columns and evaluate attention scores |
| `exponentials`, `softmax` | Mask, subtract per-head maximum, exponentiate and normalize |
| `attention`, `join` | Weighted values and head assembly |
| `gelu` | Tanh form of GELU |
| `head`, `pick` | Dense vocabulary projection and argmax with the lowest index on ties |

For each 32 × 32 f16 matrix block, four stream installs take eight rows apiece. `ABC` computes the product and `ACC` combines partial results. The LM head occupies a single stage. It processes 50,272 rows including padding for the 50,257-token vocabulary. The last prompt position and each subsequent generation step execute the head.

The head receives 804,352 32-byte weight vectors, one per architectural cycle in this schedule. The head routes four successive vectors east, west, east, east using three receive queues, in the original DDR order. Each group of 32 logits consumes eight blocks. The ABC and ACC queues fit seven blocks per recurring fetch, with an eight-chunk rotation for ACC. The QKV, expansion and head stages share the same 36 words of refill text on SRAM slice 55. Attention scores and values use three blocks per refill, contraction uses six, and the output projection fits both queues without a refill. The running comparison processes two result groups per recurring fetch and ends without a redundant refill. All 50,257 choices retain their original indices. A copy of the final embedding pads the last group, and lower indices win ties.

[The staging map](../opentsp-fpga/program/weight_map.json) fixes the offset to the first install and assigns the 16 weight planes to slices. A legal placement must preserve the write-to-read interval and avoid physical bank conflicts. Use the ISS to check the entire generated program. Then compare the actual RTL clock counts on a long prompt and consecutive decode steps. A lower architectural cycle count can still take more physical clocks when the event queues compete for ports. The original [map search](../opentsp-fpga/program/weight_map.py) supplies candidates using an earlier port model.

## Synthesis, placement and routing

The tested `Xlb3` build used native macOS Gowin `gw_sh` V1.9.12.04-1, GowinSynthesis, top `tang138k_top`, timing-driven placement and routing with both options set to 2. The [build script](../opentsp-fpga/board/build.py) combines the core, board, JTAG, clocks and DDR3 IP. It disables automatic RAM read/write bypass insertion. Address collision checks remain necessary. Generating the RTL from commit `c49ec31` reproduced the build input byte for byte. The [record](tang138k-run.json) includes SHA-256 digests for the RTL, reports and volatile configuration file.

The tool targeted version B with the 15-row-bit Hynix example configuration. Board ID `0x1081b` and user code `0xa971` were observed. The ID cannot distinguish B from C and the package markings were inaccessible. Verify the part and DDR geometry before using the [board guide](fpga-prototype-board.md) on another unit.

### Logic after synthesis

These are subtree counts from `tang138k_syn_rsc.xml`. The core includes the store and execution units. The total includes the complete board design. Adding these rows would double-count resources.

| Instance | LUT | ALU | Registers | BSRAM |
|---|---:|---:|---:|---:|
| `tang138k_top` | 54,265 | 9,208 | 68,930 | 340 |
| `u_board` | 50,742 | 8,959 | 63,110 | 299 |
| `u_board/u_core` | 46,806 | 8,513 | 59,434 | 287 |
| Core store | 3,675 | 52 | 2,556 | 208 |
| VXM | 9,581 | 3,095 | 15,814 | 6 |
| MXM | 6,466 | 1,746 | 10,057 | 17 |
| SXM | 2,837 | 40 | 3,646 | 0 |
| `u_bridge` | 87 | 15 | 143 | 17 |
| `u_ddr3` | 3,387 | 189 | 5,619 | 24 |

The synthesis inventory includes 70 `MULT27X36`, four `MULTALU27X18` and one `MULT12X12`. Gowin converts these primitives to equivalent DSP usage in the routed report.

### Routed resources

Placement took 5 min 31 s and routing 41 min 11 s. The table uses `tang138k.rpt.txt`. Percentages are computed from the counts to one decimal place.

| Resource | Used | Available | Used (%) |
|---|---:|---:|---:|
| Logic (54,010 LUT + 9,566 ALU) | 63,576 | 138,240 | 46.0 |
| Registers (includes I/O capacity) | 68,930 | 139,140 | 49.5 |
| Configurable logic sections (CLS) | 60,440 | 69,120 | 87.4 |
| I/O ports | 85 | 312 | 27.2 |
| BSRAM | 340 | 340 | 100.0 |
| DSP equivalents | 144.5 | 298 | 48.5 |

![Three on-chip SRAM banks use 87 BSRAMs, pending results use 75 and committed streams 46. Other core functions and the board use the remaining 132.](images/tang138k-bsram.svg)

All 340 memories are occupied (72 `SDPB`, 262 `SDPX9B`, four `pROM`, two `pROMX9`). The core's other 79 blocks split into 40 for queues and heads, eight directly under `u_core`, eight for ingress, six for the vector functions and 17 for MXM. Increasing IQ depth or widening a datapath may require repacking existing memories. High CLS occupancy also constrains placement even with unused logic.

### Where the memories land

A logical word spans several physical blocks. [`ram_sdp`](../opentsp-fpga/rtl/ram.sv) configures each Gowin `SDPX9B` as 2,048 × 9, 1,024 × 18 or 512 × 36. The primitive has separate read and write ports and a registered output. For logical width `W` and primitive width `B`, a bank occupies `ceil(W / B)` blocks. It takes two clocks from the RAM address to that output. The surrounding store adds its own address and selection registers. The issue logic prevents unsupported same-word collisions.

| [Store instance](../opentsp-fpga/rtl/tang_store.sv) | Banks and depth | Width calculation | Physical blocks |
|---|---|---|---:|
| `g_pair[p].u_mem` | 3 × 2,048 | 3 × ceil(256 / 9) | 87 |
| `g_pending[b].u_ram` | 2 × 2,048 | 2 × ceil(268 / 9) | 60 |
| `u_other` | 1 × 1,024 | ceil(268 / 18) | 15 |
| `g_parity[p].u_low` | 2 × 1,024 | 2 × ceil(256 / 18) | 30 |
| `g_parity[p].u_high` | 2 × 512 | 2 × ceil(256 / 36) | 16 |
| Total under `u_store` | | 87 + 75 + 46 | 208 |

The parity banks contain `2 × (1024 + 512) = 3072` words, exactly `2 × 32 × 48` diagonals. Reading an odd-numbered stream and its neighbor advances the pair index in the even bank. A single physical copy can supply both. The high pending segment has room for 1,024 results from the non-VXM producers. Of those, 976 are addressable by the calendar.

#### Placed memories and multipliers

[![Eleven physical resource rows in Gowin GRID order. Six BSRAM rows contain 340 instances. Five DSP rows contain 75 arithmetic instances.](images/tang138k-placement.svg)](images/tang138k-placement.svg)

The [placement table](tang138k-placement.csv) comes from a second native Mac build with placement export enabled. Its `.posp` file identifies each hard block by **GRID row and row-local resource index**. BSRAM uses the upper scale. DSP uses the lower scale. An A/B pair occupies the top and bottom halves of a split mark in this drawing. Those labels identify distinct resources. They do not establish that ECC is active. Consecutive rows on the page follow actual grid order. Horizontal distances are schematic because these two resource classes have different indexes. See [Gowin SUG1541, section 2.4](https://www.gowinsemi.com/en/document/main/database/14/?order=DESC&page=5&support_search=&type=version) for the naming convention.

| RTL owner | BSRAM instances | DSP instances | Read this in the map |
|---|---:|---:|---|
| Architectural SRAM | 87 | 0 | Distributed over R10, R28, R46, R64, R82 and R100 |
| Pending / committed | 75 / 46 | 0 | The committed file sits on the first four memory rows. Pending slots also reach the lower rows. |
| IQs and queue heads | 40 | 3 | One DSP under each of the link, vector and matrix/switch queue hierarchies |
| Core ingress and egress | 16 | 0 | Eight blocks for each direction |
| MXM | 17 | 18 | Sixteen dot multipliers and two adder primitives. Dot instances occupy R37, R55, R73 and R91, at columns 140 through 176 |
| VXM | 6 | 52 | The two lanes use four DSP instances on R19. The shared function hierarchy has another 48 |
| Board and DMA | 12 | 2 | Eight text, two token and two link memories. The two DMA address products are at R73C17 and R91C17 |
| Bridge and DDR IP | 17 / 24 | 0 | FIFOs bridge the two clocks. The DDR pins terminate on banks 6 and 7 |
| **Total** | **340** | **75** | Instance count. The routed report separately charges 144.5 equivalent DSP units |

**Trace a physical instance.** The low 9-bit fragment of SRAM bank 0's logical word is `u_store/g_pair[0].u_mem/g_part[0].u`. It is assigned to `BSRAM_R100[11][A]`. The first fragment of pending bank 1 is at `BSRAM_R82[23][B]`. The high part of the odd stream bank begins at `BSRAM_R46[27][B]`. Follow the 16 physical matrix product inputs to `u_mxm/u_dot/g_mul[0].u/g_in.u` for one example. The export gives `DSP_R73[56]` and explicitly annotates `R73C170`. The CSV leaves the column blank where the tool supplies none.

The [repeat procedure](fpga-prototype-board.md#export-the-placed-hard-blocks) added `-gen_posp`. Both builds have identical synthesis resource files. The PnR text differs only in the design path, timestamp and tool runtime or memory use. The timing text differs only in the design path and timestamp. Of 37,279 lines in the two `.fs` files, only line 24, the creation-time comment, differs. The [run record](tang138k-run.json) keeps both complete hashes and the common digest after removing that single line. All hardware measurements below belong to the original Xlb3 configuration.

### Timing closure at 50 MHz

The [SDC](../opentsp-fpga/board/tang138k_pro.sdc) defines five clocks. The 50 MHz core and the 100 MHz user port are timed against each other. The other clock groups are asynchronous to them. The timing report `tang138k.tr` lists 146,287 paths, 230,008 endpoints, zero setup and hold violations and zero total negative slack for each check.

| Check | Minimum slack | Condition or path |
|---|---:|---|
| Setup | +0.192 ns | Slow, 0.873 V, 0 °C. Memory queue 1 head `due_0_s0/Q` to core `tail_1_s1/CE` |
| Hold | +0.181 ns | Fast, 0.927 V, 85 °C |
| Recovery | +0.792 ns | Reset release |
| Removal | +1.206 ns | Reset release |
| Minimum pulse width | +2.278 ns | Clock pulse check |
| `clk` → `sys_clk` setup | +6.300 ns | Command FIFO pointer |
| `sys_clk` → `clk` setup | +5.413 ns | Reply FIFO pointer |

The report gives 50.484 MHz for the core and 113.112 MHz for the DDR user port as local Fmax estimates. The board ran at **50 and 100 MHz**. The constraints for the DDR memory clock, reference and JTAG clock are 400, 100 and 25 MHz respectively. Timing closure applies to the analyzed paths and models. It does not certify asynchronous crossings, board traces, DDR training or operation at a higher clock.

The global resource table shows 7 of 8 PRIMARY resources and all 8 LW resources used. The memory clock uses HCLK0 on banks 6 and 7. These counts describe routing resources and differ from the five named SDC clocks. Review the build warnings with the reports. In particular, `PR1014` flags generic routing on `sys_clk_d` and possible skew. Synthesis also reports width truncations, mixed assignments, RAM mapping and removed logic. Keep the post-synthesis address-loop and clock-crossing checks in the [qualification procedure](fpga-prototype-board.md#validate-address-loops-after-synthesis).

### A setup path in physical coordinates

![Six landmarks along the worst reported sys_clk path. Net delay accounts for 12.358 ns of the 19.540 ns data path](images/tang138k-critical.svg)

In `tang138k.tr`, locate **Setup Analysis Report[3] → Path1**. The diagram joins successive timing sites and groups repeated row/column pairs. The drawing preserves their coordinates. Actual switch boxes, wire lengths and track choices require the router database.

1. The due register in memory queue 1 launches at `R43C93[2][B]`. [Priority selection](../opentsp-fpga/rtl/tang_core.sv) chooses `mg` and reads the selected event `me`. The select output at `R43C102` has reported fanout 52. Its net to `R43C87` takes 3.352 ns.
2. Carry logic and pull control reach the store. The path passes `u_store/get_s1` at `R53C95` and `u_store/u_dates/reserve_at_12_s4` at `R60C111`. This couples the choice of an event to the accounting of future work.
3. The enable on `tail_1_s1` at `R56C93[1][A]` controls the outstanding tail count. The core must drain late results before ending the stage. Adding a pipeline register on this path would require rechecking reservations, date advance and drain together.

The report counts 17 logic levels. The data delay is `0.344 + 6.838 + 12.358 = 19.540 ns` (clock-to-Q, cell and routing). Launch clock insertion is about 5.939 ns. Both required and arrival times use the same reference edge, so `25.671 − 25.479 = +0.192 ns`. A long route in the control network explains why the remaining DSP count alone gives little information about the next achievable clock rate.

## Measured performance

The run used the optimized TSPC path at `c49ec31`, the `tang138k` profile and the same `Xlb3` bitstream throughout. [Recompile the example](../opentsp-compiler/tspc/docs/guide/README.md) with `--mxm32 --optimize`. The model exporter provides a recurrent ONNX graph. The compiler uses its normal IR-0 through IR-4 passes, then emits the indexed DMA package. The checkpoint, tokenizer, exported step and generated image stay outside the source tree. No hand-scheduled queues enter this build.

| Work per additional token | Architectural cycles | Mean FPGA clocks | Time at 50 MHz | Tokens/s |
|---|---:|---:|---:|---:|
| Prefill, one more input before the last | 479,071 | 2,813,436 | 56.269 ms | 17.772 |
| Decode, one more output | 1,342,860 | 6,762,037 | 135.241 ms | 7.394 |
| LM head within decode, excluding final index selection | 810,445 | 3,626,795 | 72.536 ms | — |

**How to recompute the rates.** Start with a resident image. For each pair of board counters in the [run record](tang138k-run.json), take the absolute difference and divide by the number of extra steps. Average those clock counts, then divide 50,000,000 by that mean for tokens/s. Prefill uses one versus two input IDs at a fixed output count. Decode uses one versus 36 outputs at fixed input, divided by 35. Both use three pairs. The head probe alternates the order of one and nine executions of the head stages over four pairs, dividing each difference by eight. This isolates incremental work. It excludes host tokenization, loading and transport setup.

From the repository root, replay the calculation with Python.

```python
import json
from pathlib import Path
from statistics import mean

run = json.loads(Path("docs/tang138k-run.json").read_text())
m = run["measurements"]
hz = run["hardware"]["fpga_hz"]

def cost(pairs, extra_steps):
    return mean(abs(b - a) / extra_steps for a, b in pairs)

prefill = cost(m["prefill_clocks_1_2_inputs"], 1)
decode = cost(m["decode_clocks_1_36_outputs"], 35)
head = cost(m["head_clocks_1_9_repeats"], 8)
print(f"{hz / prefill:.3f} prefill tokens/s, {hz / decode:.3f} decode tokens/s")
print(f"{1000 * head / hz:.3f} ms in the LM head, {100 * head / decode:.1f}% of decode")
```

### Where decode time goes

The last input produces the first prediction. Earlier prompt inputs use a 118-stage prefix ending at the required KV updates. The full 158-stage step also runs the final normalization, vocabulary projection, reduction and choice. The head spans 27 stages. For 50,257 choices the padded projection reads 50,272 × 256 × 2 bytes, or 804,352 weight vectors. The compiler keeps running maxima and indices as it streams tiles. Thirteen projection stages cost 807,472 architectural cycles and 14 reduction stages cost 2,973. The last index stage takes a further 543 cycles.

The head accounts for about **53.6%** of the measured decode time. One decode step averages **5.04 FPGA clocks per architectural cycle**. Improving the architectural schedule helps only to the extent that the physical machine can issue, move and retire those operations faster.

| Same-board comparison | Prefill tokens/s | Decode tokens/s | Head ms | Head cycles |
|---|---:|---:|---:|---:|
| Earlier specialized compiler (A5) | 17.481 | 7.263 | 73.975 | 810,454 |
| Hand schedule (G2319) | 16.233 | 7.463 | 72.332 | 804,576 |
| General TSPC pipeline, optimized | 17.772 | 7.394 | 72.536 | 810,445 |

The [paired runs](tang138k-run.json) compare three separate images. The general pipeline achieved approximately 0.9% lower decode throughput than the hand schedule and 9.5% higher prefill throughput. The first table reports the repeat measurement on the final image. Both runs round to the same values.

### A complete request

| Input | Result |
|---|---|
| Prompt | `Once upon a time` → `7454 2402 257 640` |
| Eight returned IDs | `11 612 373 257 1310 2576 3706 20037` |
| Decoded continuation | `, there was a little girl named Lily` |
| With boot, image already loaded | 234 + 3 × 479,071 + 8 × 1,342,860 = 12,180,327 architectural cycles |
| Board counter | 62,537,573 clocks, or 1.25075146 s |
| Verilator core, `--gaps 1109` | 61,377,626 clocks, same architectural cycles, 1,618 non-boot SRAM snapshots compared |

The DDR stall sequences differ between the simulation and board. The ISS, RTL and board agree on the example's output IDs and architectural cycles. Across eight test requests the board matched all 61 generated IDs from the ISS and the independent numerical reference. For all eight, ISS and reference agreed on all 2 MiB of KV bytes. Full board KV readback was checked for the example and the boundary case (254 inputs, three outputs). The final returned ID is not consumed, so the latter uses exactly 256 positions.

Separate projection checks covered 2,048 input activations. The unfused path exposed 402,056 valid logits and 120 padding values. The fused path exposed 3,328 local maxima and their position counters. It does not write back every logit. These checks use the chosen f16 matrix semantics and do not guarantee identical text from an unconstrained fp32 framework.

## Checking the result

- `just compiler-tang` checks the Python API, CLI, ISS outputs, KV layout and image linkage. Set `TANG_CORE` to the Verilator executable for placement probes and differential simulation.
- `just fpga-program` compares the ISS program with a NumPy reference using synthetic weights.
- `just fpga-rtl` checks arithmetic, queue generation, stream stalls and wraparound, randomized programs, stage-end SRAM and cycle counts, the board logic, host recovery, asynchronous FIFOs and JTAG framing. Fault controls perturb results, reference bytes or transport checksums. The cycle comparisons cover the tested schedules.
- The `cells` builds use project models of Gowin primitives. The dedicated link test models the user-register data phase. Top-level simulation substitutes PLL and DDR models and uses UART. The physical build adds `GW_JTAG` and the actual vendor IP.
- [The board guide](fpga-prototype-board.md) separates device timing and pin checks from programming, memory tests and generation. The architectural reference is the ISS running the same quantized program. A floating-point checkpoint can choose different tokens near ties.

## Limits

This prototype has no claim of full [OpenTSP 0.1 RTL conformance](../opentsp-arch-spec/docs/platform.md#71-rtl-conformance). ECC, fault handling and chip-to-chip communication remain incomplete. A diagnostic-free result on this workload cannot establish behavior for all legal programs or traces. Some unsupported parcels do not raise an error.

- Vector `Log`, f16 and i8 transcendental forms and groups of four superlanes are unsupported.
- The switch lacks Transpose, Rotate, Select and wide map loads.
- The matrix path supports the workload's f16 stream installs, plane selection and f32 accumulation. Other formats, separate load/install and i32 accumulation are outside this subset.
- Memory lacks Gather, Scatter and SetSegment. Control lacks IfetchM, Sync, Notify, HostWait, SetVL, Config and multiple instructions per parcel.
- Programs must be statically scheduled without architectural queue waits. Each queue allows one open Ifetch. The current RTL can start only one Ifetch per architectural cycle across all queues. The matrix and comparison generators check that constraint when constructing their schedules. A stage must end before cycle 2²⁰.
- The supplied model uses one sequence, greedy generation and at most 256 positions.

## Next steps

1. **Make room before widening.** Measure lifetime and port conflicts in the pending store and IQs. Recheck wraparound, stalls and the last outstanding write before reclaiming any RAM.
2. **Measure both sides of the schedule.** Compare refill, queue contention and DMA wait clocks on the same generated image. Use the head probe alongside complete requests so a local gain cannot hide slower prefill or decode.
3. **Revisit clock distribution.** Investigate `sys_clk_d` routing and the queue-head enable path. Rerun native place and route, CDC checks, memory tests and physical-board comparisons for each new clock target.
4. **Expand the supported subset.** Add a reference case, an adverse control and RTL differential coverage for each additional operation and fault behavior. Qualify longer contexts and new recurrent graphs separately.
