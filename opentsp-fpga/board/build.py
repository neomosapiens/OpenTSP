# SPDX-License-Identifier: Apache-2.0
"""Builds the bitstream for the Tang Mega 138K Pro Dock with Gowin EDA.

usage: build.py BUILD_DIR IP_DIR [--prepare]

IP_DIR contains the Gowin_PLL and D3_400 sources listed in docs/fpga-prototype-board.md.
GW_SH selects the Gowin shell. GW_JTAG can override the path to the vendor gw_jtag.v.
Use --prepare to write opentsp.sv and build.tcl without running the tools."""
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RTL = os.path.join(HERE, "..", "rtl")
PART, DEVICE = "GW5AST-LV138FPG676AC1/I0", "GW5AST-138B"

OPTIONS = {
    "synthesis_tool": "gowinsynthesis", "output_base_name": "tang138k", "top_module": "tang138k_top", "verilog_std": "sysv2017",
    "rw_check_on_ram": 0, "timing_driven": 1, "place_option": 2, "route_option": 2, "print_all_synthesis_warning": 1,
    "use_cpu_as_gpio": 1, "use_sspi_as_gpio": 1,
    "convert_sdp32_36_to_sdp16_18": 0,
}


def sources():
    """All RTL in one text, so that the switch and the include file hold for every module in any tool."""
    def read(*path):
        return Path(*path).read_text()

    header = read(RTL, "tang.svh")
    parts = ["`define GOWIN\n`define TANG_JTAG\n", read(HERE, "link.sv")] + [read(RTL, name) for name in read(RTL, "files.txt").split()]
    parts += [subprocess.run([sys.executable, os.path.join(RTL, "tables.py")], check=True, capture_output=True, text=True).stdout]
    parts += [read(HERE, "top.sv")]
    return re.sub(r'^`include "tang\.svh"$', lambda _: header, "\n".join(parts), flags=re.M)


def find(folder, module):
    """The generated file that defines the module; _tmp.v files are Gowin's instantiation templates."""
    for at, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(at, name)
            if name.endswith(".v") and not name.endswith("_tmp.v"):
                with open(path, errors="replace") as f:
                    if re.search(rf"^module\s+{module}\b", f.read(), re.M):
                        return path
    sys.exit(f"no Verilog file below {folder} defines {module}")


def main():
    args = [a for a in sys.argv[1:] if a != "--prepare"]
    if len(args) != 2:
        sys.exit(__doc__)
    out, ip = map(os.path.abspath, args)
    cores = [find(ip, module) for module in ("Gowin_PLL", "D3_400")]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "opentsp.sv"), "w") as f:
        f.write(sources())
    shell = os.environ.get("GW_SH", "gw_sh")
    jtag = os.environ.get("GW_JTAG")
    if jtag:
        jtag = Path(jtag).resolve()
    else:
        binary = shutil.which(shell)
        if not binary:
            sys.exit("set GW_SH to gw_sh or GW_JTAG to the vendor gw_jtag.v for --prepare")
        jtag = Path(binary).resolve().parent.parent / "data/ipcores/gw_jtag.v"
    if not jtag.is_file():
        sys.exit(f"missing {jtag}, set GW_JTAG to the vendor gw_jtag.v")
    lines = [f"set_device -name {DEVICE} {PART}"]
    constraints = [os.path.join(HERE, f"tang138k_pro.{kind}") for kind in ("cst", "sdc")]
    lines += [f"add_file {{{path}}}" for path in [jtag, "opentsp.sv", *cores, *constraints]]
    lines += [f"set_option -{name} {value}" for name, value in OPTIONS.items()] + ["run all", ""]
    with open(os.path.join(out, "build.tcl"), "w") as f:
        f.write("\n".join(lines))
    if "--prepare" not in sys.argv:
        subprocess.run([shell, "build.tcl"], cwd=out, check=True)


if __name__ == "__main__":
    main()
