#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Synthesize, pin, place and route the datapath skeleton with the open-source Gowin flow. The timing model of that flow is
# approximate; it does not replace a Gowin EDA build.
#   pip install yowasp-yosys yowasp-nextpnr-himbaechel-gowin
#   run.sh OUTPUT_DIR [pinned|free] [SEED] [MHZ]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?output directory}; mode=${2:-pinned}; seed=${3:-1}; mhz=${4:-110}
mkdir -p "$out"; cd "$out"
"${YOSYS:-yowasp-yosys}" -q -p "read_verilog -sv $here/skeleton.sv; synth_gowin -family gw5a -top top -json $mode.net.json; tee -o $mode.stat stat"
if [ "$mode" = pinned ]; then python3 "$here/floorplan.py" pinned.net.json pinned.net.json; fi
printf 'IO_LOC "clk" P16;\nIO_LOC "si" K16;\nIO_LOC "so" P15;\n' > pins.cst
"${NEXTPNR:-yowasp-nextpnr-himbaechel-gowin}" --json "$mode.net.json" --write "$mode.$seed.json" --device GW5AST-LV138FPG676AC1/I0 \
  --vopt family=GW5AST-138C --vopt cst=pins.cst --freq "$mhz" --seed "$seed" --timing-allow-fail --report "$mode.$seed.report.json" \
  > "$mode.$seed.log" 2>&1
grep "Max frequency" "$mode.$seed.log" | tail -1
