# OpenTSP RTL for the Tang Mega 138K Pro

The prototype executes compiled OpenTSP programs on a Sipeed Tang Mega 138K Pro Dock. The measured `Xlb3` build runs two superlanes at 50 MHz. The host loads an image, tokenizes text and displays the generated IDs as text. The board runs embedding lookup, all eight blocks, attention, KV updates, the vocabulary projection and greedy selection.

[![Sipeed Tang Mega 138K Pro Dock, with the GW5AST module in the middle, DDR3 at its right and the USB debugger on the right edge](../opentsp-compiler/tspc/docs/tang/tang-mega-138k-pro.jpg)](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html)

[Sipeed board specifications](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) · [Pro schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) · [Gowin GW5AST data sheet](https://cdn.gowinsemi.com.cn/DS1239E.pdf) · [Photo by Sipeed, MIT](../opentsp-compiler/tspc/docs/tang/LICENSE.sipeed.txt)

| Part of the system | What this build uses |
|---|---|
| Module and Dock | Gowin GW5AST-LV138FPG676AC1/I0, version B build target, 50 MHz oscillator and integrated USB JTAG debugger |
| FPGA | 138,240 LUT4s, 340 × 18 Kibit block RAM and 298 DSP units. Routing occupied 60,440 of 69,120 logic sections and every block RAM |
| Processor | 2 × 16 byte lanes, 24 × 256 × 32 bytes of on-chip SRAM, 512 bytes per active instruction queue |
| External memory | 1 GB DDR3, 32 data pins, 400 MHz CK. The 100 MHz controller port transfers 32 bytes at a time |
| One sequence | TinyStories-8M reached 17.772 prefill tokens/s and 7.394 decode tokens/s on the loaded board |

The product photograph identifies the module and connectors. Confirm the actual chip revision and memory geometry before using a different unit. The measured board's JTAG ID does not distinguish B and C.

## Follow the hardware

![JTAG to stage sequencer and DMA, OpenTSP core, clock bridge and external DDR3](../docs/images/tang138k-board.svg)

| Start here | Then inspect |
|---|---|
| [Machine geometry and logical dates](config/tang138k.json) | [Issue, reservation and drain](rtl/tang_core.sv), [SRAM and streams](rtl/tang_store.sv), [commit dates](rtl/stream_calendar.sv) |
| [Matrix engine](rtl/tang_mxm.sv) | [Dot pipeline](rtl/mxm_dot.sv), [vector](rtl/tang_vxm.sv) and [switch](rtl/tang_sxm.sv) |
| [Stage sequencer](rtl/tang_board.sv) | [Transfer descriptors](rtl/board_dma.sv), [clock bridge](rtl/board_cdc.sv), [JTAG transport](board/link.sv) |
| [FPGA top](board/top.sv) | [Port locations](board/tang138k_pro.cst), [clocks and exceptions](board/tang138k_pro.sdc), [native build](board/build.py) |

## Reproduce a result

1. Read the [processor design and physical mapping](../docs/fpga-prototype.md) for the supported subset, stalls, resource figures and timing margins.
2. Use the [compiler guide](../opentsp-compiler/tspc/docs/guide/README.md) to compile a step, inspect it, and compare the [ISS runner](crates/) with [Verilator](sim/build.sh). Simulation needs no physical board.
3. Follow the [native build and bring-up guide](../docs/fpga-prototype-board.md) with separately supplied IP. Configure volatile SRAM, check the memory flags, load the matching linked image and compare the response and counters with the [run record](../docs/tang138k-run.json).

The [hand-scheduled example](program/tinystories.py) and the compiler emit independent images. The [floorplan experiments](floorplan/) are exploratory. Use the routed evidence in the design guide for the actual build. The RTL implements a subset of OpenTSP 0.1.
