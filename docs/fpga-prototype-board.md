# Build and run OpenTSP on the Tang Mega 138K Pro

The [implementation notes](fpga-prototype.md) explain the two-superlane core, the board shim and the supported instruction subset. The steps below target **GW5AST-138B** in the `GW5AST-LV138FPG676AC1/I0` package with the 15-row-bit DDR3 interface. Confirm the board revision and memory geometry before programming a different board. The JTAG ID alone cannot select between B and C. The Hynix example name identifies the controller configuration used here. The package markings of the test board were inaccessible.

## Find the correct module and ports

[![Sipeed Tang Mega 138K Pro Dock, with the GW5AST module in the middle, DDR3 at its right and the USB debugger on the right edge](../opentsp-compiler/tspc/docs/tang/tang-mega-138k-pro.jpg)](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html)

[Sipeed board specifications](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) · [Pro schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) · [Gowin GW5AST data sheet](https://cdn.gowinsemi.com.cn/DS1239E.pdf) · [Photo by Sipeed, MIT](../opentsp-compiler/tspc/docs/tang/LICENSE.sipeed.txt)

With the PCIe edge down as in the photo, the FPGA is in the center. Two 512 MB DDR3 packages sit to the right on the 50 × 70 mm module. The Dock has a 12 V DC input and a power switch. Locate the USB-C socket labeled **JTAG & UART** below the user USB port. The user port cannot supply board power. Use the [board maker's setup instructions](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) for your unit.

| Check before running | Expected for this build |
|---|---|
| FPGA | Gowin GW5AST-LV138FPG676AC1/I0, version B in the IDE, FPG676A package. 138,240 LUT4s, 340 BSRAMs and 298 DSPs |
| Memory | 1 GB DDR3 with a 32-bit bus. The matching controller uses a 400 MHz DDR clock and a 100 MHz, 256-bit user port |
| Platform | P16 supplies 50 MHz to the two-superlane processor with 192 KiB of on-chip architectural SRAM. K16 resets it |
| Debugger | USB JTAG channel A. Use the intended debugger serial number. The same cable's serial channel is a separate interface |
| Feedback | Six active-low LEDs. Verify DDR readiness and error flags with the protocol before loading |

[Package ball map](images/tang138k-package.svg) · [Pin constraints](../opentsp-fpga/board/tang138k_pro.cst) · [Clock constraints](../opentsp-fpga/board/tang138k_pro.sdc) · [FPGA family](https://www.gowinsemi.com/en/product/arora-v-fpga/)

### Keep the three inputs separate

| Input | Consumer | Survives |
|---|---|---|
| `tang138k.fs` from the Mac build | Programmer, volatile SRAM operation. Configures the processor and board interface | Model loads and requests until reconfiguration or power loss |
| Matching `image.bin` and `image.json` | `tang.py load` checks the pair and copies the binary to DDR3. `generate` uses header and checksums from the JSON | Requests can change KV. Reload the full pair after reconfiguration or power loss |
| `tokenizer.json` from the checkpoint | Host encodes prompts and decodes returned IDs | Remains a host file. Pass it explicitly when it sits outside the package |

If the correct processor is already configured, start with `status` and the [load procedure](#load-run-and-repeat). A new ONNX graph within the same interface can change the program image without rebuilding the FPGA. A changed queue geometry, clock constraint or memory organization requires separate compatibility checks.

## Compile a model image with TSPC

The [compiler user guide](../opentsp-compiler/tspc/docs/guide/README.md) walks through the measured TinyStories-8M example. Compare the counters with the [board measurements](fpga-prototype.md#measured-performance). Use the compiled package as a unit. Offsets and checksums from the hand-scheduled example below belong to a separate image.

The [Tang compiler guide](../opentsp-compiler/tspc/docs/tang/README.md) covers the ONNX input, optional RTL tuning, image checks and direct loading. Both generators below and in that guide use the same board ABI. Each generated image has its own checksum and header.

## Build the separate hand-scheduled reference image

Use the [TinyStories-8M checkpoint](https://huggingface.co/roneneldan/TinyStories-8M/tree/8612e3b15c66ffa94eaa6ee0de5c96edd2d630af) and its tokenizer. Install the toolchain described in the [testing guide](testing.md), NumPy, PyTorch and `tokenizers`. Run from the repository root. Set `CHECKPOINT` to the directory containing `pytorch_model.bin` and `tokenizer.json`, and `PKG` to an output directory outside the checkout.

```bash
source "${OPENTSP_TOOLCHAIN:-$HOME/.local/opt/opentsp-toolchain}/env.sh"
cargo build --release -p tang-sim
python3 opentsp-fpga/program/tinystories.py "$CHECKPOINT" "$PKG"
python3 opentsp-fpga/program/image.py "$PKG"
cp "$CHECKPOINT/tokenizer.json" "$PKG/"
target/release/tang-sim opentsp-fpga/config/tang138k.json "$PKG" 8 7454 2402 257 640
```

For this revision of the checkpoint the packed image is 41,110,272 bytes, SHA-256 `2a763c8523ff2f764d84e1f2e57c4e9d474f0188c53ef60010e5f2d30fb586c0`. The reference run for “Once upon a time” should return `11 612 373 257 1310 2576 3706 20037`. Resolve diagnostics before loading a program. The hardware implements a subset of the profile. A clean ISS run alone cannot validate arbitrary programs for this prototype.

## Prepare the Mac build

Use a licensed native Gowin EDA installation. This build uses the two modules below from [Sipeed's Hynix 400 MHz example at d3cebf1](https://github.com/sipeed/TangMega-138KPro-example/tree/d3cebf1703f1bcd06dca8a53bf2b660c86a5ec16/ddr_test/Hynix_400MHz/src). Supply a local copy under `IP_DIR` with one definition of each module. The repository does not include these vendor files.

| Module | Source relative to `IP_DIR` | SHA-256 |
|---|---|---|
| `Gowin_PLL` | `gowin_pll/gowin_pll.v` | `3b9eb7de6e51132286d4865f73729e7211bb10529fd823f921fbf016964d2f72` |
| `D3_400` | `ddr3_memory_interface/DDR3_400.v` | `2572cb175e601d7582accc797c15332d343cc7199e7200ee87c5dc5fe7237165` |

The DDR3 interface is 32 bits wide with 15 row, 10 column and 3 bank bits. Each 256-bit transfer covers eight beats. The 50 MHz crystal clocks the processor and board logic. The PLL supplies the 100 MHz controller reference and the 400 MHz memory clock. The controller returns a 100 MHz user clock. The shell also supplies `data/ipcores/gw_jtag.v`. Set `GW_JTAG` if the local installation places it elsewhere.

Set `BUILD` to a fresh external output directory. The subshell confines Gowin's dynamic libraries to the build.

```bash
IDE=/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE
export GW_SH="$IDE/bin/gw_sh"
(
    export DYLD_LIBRARY_PATH="$IDE/lib" DYLD_FRAMEWORK_PATH="$IDE/lib"
    python3 opentsp-fpga/board/build.py "$BUILD" "$IP_DIR"
)
```

Use `--prepare` to inspect `opentsp.sv` and `build.tcl` before running `gw_sh build.tcl` from the build directory. The build enables the Gowin RAM and multiplier implementations and the JTAG user registers. It disables automatic read/write bypass insertion for block RAM. Valid reads and writes to the same location must be disjoint. Keep the storage, CDC and fault tests in the qualification run.

## Inspect the routed design

See the [worked resource and timing tables](fpga-prototype.md#synthesis-placement-and-routing) for a complete reference build. Use the final reports from the same run as the bitstream. In `impl/gwsynthesis/tang138k_syn_rsc.xml`, check that the full processor including `u_store`, `u_vxm`, `u_mxm` and `u_sxm` is present along with `u_ddr3` and `u_bridge`. A controller-only test cannot establish processor fit.

- Check `impl/pnr/tang138k.rpt.txt` against `board/tang138k_pro.cst`. The four dedicated JTAG pins are TCK H12, TMS H11, TDI H10 and TDO J10. Check global clocks, pin standards, utilization and warnings.
- Inspect the active constraints in `impl/pnr/tang138k.tr`. Require all expected clocks and no negative setup, hold, recovery, removal or minimum pulse width slacks. Check the endpoint and total negative slack tables. The expected frequencies in MHz are 50 for `sys_clk`, 25 for `tck_pad_i`, 400 for `memory_clk`, and 100 each for `clk` and `clk100`. Two setup tables cover the two crossing directions between `sys_clk` and `clk`. The unrestricted setup report shows the worst paths across clock pairs. Check the global endpoint, Fmax and slack summaries as well.
- Inspect the timing exceptions. Intermittent TCK crosses through two Gray-pointer FIFOs. Internal DDR PHY clocks follow the vendor IP constraints. A timing report cannot qualify board traces, memory training or asynchronous behavior by itself.
- Save the reports, tool version and SHA-256 of `impl/pnr/tang138k.fs` together. Never substitute a different implementation's timing report.

### Trace a port and an internal path

The [package view](images/tang138k-package.svg) uses section 7 of the text report. The [timing map](images/tang138k-critical.svg) uses `Setup Analysis Report[3]` in the timing report. This example prints destinations from the local build. Check the reported clocks and slack before comparing site labels. A different router seed or input can move the critical path.

```bash
python3 - "$BUILD/impl/pnr" <<'PY'
from collections import Counter
from pathlib import Path
import re, sys

pnr = Path(sys.argv[1])
report = (pnr / "tang138k.rpt.txt").read_text()
ports = report.split("7. Pinout by Port Name")[1].split("8. All Package Pins")[0]
counts = Counter()
for line in ports.splitlines():
    fields = [v.strip() for v in line.split("|")]
    if len(fields) >= 8 and re.fullmatch(r"[A-Z]+\d+/\d+", fields[2]):
        ball, bank = fields[2].split("/")
        counts[int(bank)] += 1
        if fields[0] in ("sys_clk", "rst_n", "tck_pad_i", "ddr_addr[0]"):
            print(fields[0], ball, bank, fields[5])
print(sorted(counts.items()))
sta = (pnr / "tang138k.tr").read_text()
first = sta.split("3.3.1.3 Setup Analysis Report[3]")[-1].split("Path2")[0]
for line in first.split("Data Required Path:")[0].splitlines():
    if re.search(r"Slack|From |To |tC2Q|tNET.*R\d+C\d+", line):
        print(" ".join(line.split()))
PY
```

The reference bank counts are `[(3, 8), (4, 2), (6, 44), (7, 27), (10, 4)]`. The external clock is at P16 in bank 3. The worst reported setup path runs from the `due` register in MEM queue 1 to the `tail` enable. Read the [path discussion](fpga-prototype.md#a-setup-path-in-physical-coordinates) before attributing the delay to arithmetic.

### Export the placed hard blocks

The normal build needs no additional files. To reproduce the [physical map](fpga-prototype.md#where-the-memories-land), prepare a fresh external build with the same source, IP, target, constraints and tool version. Use the [Gowin Tcl guide](https://cdn.gowinsemi.com.cn/SUG1220E.pdf) entry for `-gen_posp`. The tested command was `run pnr`. With an empty implementation directory it ran synthesis first. This is a separate native build and takes time.

```bash
MAP_BUILD="$(mktemp -d)"
python3 opentsp-fpga/board/build.py "$MAP_BUILD" "$IP_DIR" --prepare
python3 - "$MAP_BUILD/build.tcl" <<'PY'
from pathlib import Path
import sys
tcl = Path(sys.argv[1])
source = tcl.read_text()
assert source.count("run all") == 1
tcl.write_text(source.replace("run all", "set_option -gen_posp 1\nrun pnr"))
PY
(
    cd "$MAP_BUILD"
    export DYLD_LIBRARY_PATH="$IDE/lib" DYLD_FRAMEWORK_PATH="$IDE/lib"
    "$GW_SH" build.tcl
)
python3 opentsp-site/placement.py "$MAP_BUILD/impl/pnr/tang138k.posp" > "$MAP_BUILD/sites.csv"
```

The [reader](../opentsp-site/placement.py) parses the Xlb3 naming scheme and rejects duplicate sites, unknown owners or inconsistent row annotations. It retains the native BSRAM or DSP index, optional A/B designation and any explicitly reported column. It groups vendor controller cells under `u_ddr3`. For this design, compare the result with the [published 415 rows](tang138k-placement.csv). A new version can move an instance.

To test equivalence, compare the full files before excluding any metadata. The following check admits exactly one difference, the timestamp line observed in this pair. A different configuration requires its own qualification.

```bash
python3 - "$BUILD" "$MAP_BUILD" <<'PY'
import hashlib, pathlib, sys
files = [(pathlib.Path(d) / "impl/pnr/tang138k.fs").read_bytes() for d in sys.argv[1:]]
for data in files:
    print("full file", hashlib.sha256(data).hexdigest())
a, b = (s.splitlines(keepends=True) for s in files)
assert len(a) == len(b)
changes = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
assert changes in ([], [23])
assert a[23].startswith(b"//Created Time:") and b[23].startswith(b"//Created Time:")
assert a[:23] + a[24:] == b[:23] + b[24:]
print("excluding timestamp", hashlib.sha256(b"".join(a[:23] + a[24:])).hexdigest())
PY
```

On the recorded pair the timestamp-excluded SHA-256 is `ec03ccfdff50183c6d8485f8a8268d35315a5d2d2617b3b8067b5d42ec4b583c`. Keep both original files and the complete [provenance record](tang138k-run.json). The export run supplied the placement view. It did not add a hardware benchmark.

## Validate address loops after synthesis

Build a separate synthesis job using the same device, options and `opentsp.sv`, with `mem_queues` as the top module. Omit the board constraints and peripheral IP and use `run syn`. Set `NETLIST` to the resulting Verilog netlist and `PRIMS` to the matching Gowin `simlib/gw5a/prim_sim.v`. Use an external output directory.

```bash
iverilog -g2012 -s tb_agt -o "$BUILD/agt.vvp" "$PRIMS" "$NETLIST" opentsp-fpga/sim/tb_agt.sv
vvp "$BUILD/agt.vvp"
vvp "$BUILD/agt.vvp" +FAULT
```

Require 1,452 matching references across 12 paths in the first run. The fault run must stop on an AGT mismatch. A separate `tang_core` synthesis can run `sim/tb_alias.sv` in the same way with top `tb_alias`. Check all 64 bytes and 76 architectural cycles. Repeat memory transfers on hardware with fresh data for each loop length. A single reference can succeed even when a tool drops the last address loop.

## Configure volatile FPGA SRAM

Connect the Pro Dock's USB debugger and check the cable location. Close any program using the JTAG interface. In the Gowin Programmer GUI, select **SRAM Program**. The equivalent commands for the tested CLI build are below. First list cables, then set `LOCATION` to the intended channel A location. It may change after reconnecting.

```bash
PROG="$IDE/../Programmer/bin"
gowin_programmer() {
    DYLD_LIBRARY_PATH="$PROG:$PROG/../lib" DYLD_FRAMEWORK_PATH="$PROG:$PROG/../lib" \
        "$PROG/programmer_cli" "$@"
}
gowin_programmer --scan-cables
```

```bash
device=(--device GW5AST-138B --location "${LOCATION:?select the target debugger}")
gowin_programmer "${device[@]}" --operation_index 0
```

Check the intended target and the reported ID `0x0001081B`. Verify that operation 2 is **SRAM Program** in the installed CLI. Reconfiguration replaces the running design. Leave flash untouched.

```bash
gowin_programmer "${device[@]}" --frequency 2.5MHz --operation_index 2 --fsFile "$BUILD/impl/pnr/tang138k.fs"
gowin_programmer "${device[@]}" --operation_index 0
head -n 20 "$BUILD/impl/pnr/tang138k.fs" | grep UserCode
```

Match the reported user code with the file. The user code is a short identifier. Archive the complete bitstream hash as well.

| LED index | Ball | Active-low indication |
|---|---|---|
| 0 | J14 | DDR training and core reset release complete |
| 1 | R26 | Boot stage completed |
| 2 | L20 | Run active |
| 3 | M25 | Queue error |
| 4 | N21 | Free-running heartbeat, one period every 2²⁶ / 50 MHz ≈ 1.342 s |
| 5 | N23 | Sticky DDR response overflow |

## Load, run and repeat

Install `libftdi1` for the JTAG link. On macOS with Homebrew the driver also checks `/opt/homebrew/lib/libftdi1.dylib`. Set `TANG_FTDI` to override its location. Use the debugger's USB serial number for `SERIAL`, distinct from its numerical cable location. For example, a serial port ending in `-<serial>1` represents the B channel. The JTAG driver uses channel A. It checks IDCODE and the design's link signature before sending commands.

```bash
TOKENIZER="${TOKENIZER:-$PKG/tokenizer.json}"
PORT="jtag:${SERIAL:?select USB debugger by serial}"
python3 opentsp-fpga/host/tang.py "$PORT" status
python3 opentsp-fpga/host/tang.py "$PORT" load "$PKG"
python3 opentsp-fpga/host/tang.py "$PORT" generate "$PKG" --tokenizer "$TOKENIZER" --limit 8 "Once upon a time"
python3 opentsp-fpga/host/tang.py "$PORT" generate "$PKG" --tokenizer "$TOKENIZER" --limit 4 "The tiny robot"
python3 opentsp-fpga/host/tang.py "$PORT" status
```

Expect zero error bits and ready, idle memory. With the matching tokenizer the second prompt should return `373 523 3772 290`. The first invocation executes the boot stage. Subsequent invocations reuse the resident constants. The tool prints both processor clocks and architectural cycles. The rate after the first token includes host delivery delays.

The host checks each 64 KiB block during load and checks a rolling checksum of the entire image in memory. Each generate command checks only the immutable regions because the running program updates KV. A checksum is weaker than a byte comparison. Reconfigure and reload after power loss. Reload after a memory or transport error if the checks fail.

The UART remains available by giving a serial device path and installing `pyserial`. Its default is 2 Mbaud, 8N1. The tested Pro Dock could receive UART requests but its return path did not produce a usable reply. The hardware tests used JTAG. Keep the two transports mutually exclusive. If a link check fails, inspect the board identity, flags, reset release, memory calibration and cable ownership before retrying. A heartbeat alone establishes only clock activity.

### Interpret an unexpected result

| Observation | Check in this order |
|---|---|
| No USB device or IDCODE | Inspect the power switch and JTAG & UART connector, select the correct cable, release any programmer or terminal that owns channel A. Confirm the expected ID before configuration. |
| Heartbeat only | The free-running counter excludes the DDR ready gate. Check the PLL lock, DDR calibration and synchronized reset release. Recheck the target version, DDR IP geometry and constraints. |
| Memory ready, wrong image | Compare the two local artifacts, their vector count and the digests in `lowering.json`. Transfer the entire matching pair. Keep the fixed-region check enabled. |
| Repeat request fails | Check queue group bits, overflow and the fixed-region checksums. Compare the ISS and hardware KV region separately. KV is deliberately mutable. |
| Correct IDs at an unexpected rate | Check the actual core clock and the number of prefill and generation steps. Separate load, boot, clock counters and host wall time. `--clock` changes the reporting conversion only. |

The host sees a ready mask with bits 0, 1 and 2 for booted, running and memory present. The error byte describes the seven queue groups. A request with `P` input IDs and `G` returned IDs executes `P − 1` prefill steps and `G` complete steps. The last prompt ID produces the first new ID. This is why a four-ID prompt and eight results occupy eleven positions in the [recorded run](tang138k-run.json).
