#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Builds simulators of the RTL with Verilator; each source file in this directory describes its program.
#   build.sh BUILD_DIR core     BUILD_DIR/core    the core alone (core.cpp), for comparison with tang-sim cycle by cycle
#   build.sh BUILD_DIR cells    BUILD_DIR/cells   the same core with the Gowin primitives of the board build (gowin_cells.sv)
#   build.sh BUILD_DIR board    BUILD_DIR/board   all board logic behind a memory model (board.cpp)
#   build.sh BUILD_DIR top      BUILD_DIR/top     board/top.sv with the primitives and stand-ins for Gowin's modules (gowin_model.sv)
# The serial line runs at eight clocks per bit.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); rtl=$here/../rtl
out=${1:?build directory}; kind=${2:?core, cells, board or top}
mkdir -p "$out"; out=$(cd "$out" && pwd)
"${PYTHON:-python3}" "$rtl/tables.py" > "$out/tables.sv"
mapfile -t files < <(sed "s|^|$rtl/|" "$rtl/files.txt")
options=(-Wno-PINCONNECTEMPTY -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-DECLFILENAME -Wno-WIDTHEXPAND)
flags="-O2 -DDIVISOR=8"
case $kind in
    core) top=tang_core; main=core.cpp; options+=(-DTANG_CHECK -I"$here") ;;
    cells) top=tang_core; main=core.cpp; flags="$flags -DGOWIN_CELLS"; options+=(-DTANG_CHECK -DGOWIN -I"$here"); files+=("$here/gowin_cells.sv") ;;
    board) top=tang_board; main=board.cpp; options+=(-GDIVISOR=8 -GTIMEOUT=14) ;;
    top)
        top=tang138k_top; main=board.cpp; flags="$flags -DBOARD_TOP"
        sed 's/DIVISOR(25)/DIVISOR(8)/' "$here/../board/top.sv" > "$out/top.sv"
        files+=("$out/top.sv" "$here/gowin_model.sv" "$here/gowin_cells.sv"); options+=(-DGOWIN -Wno-UNDRIVEN -Wno-PINCONNECTEMPTY -Wno-SYNCASYNCNET) ;;
    *) echo "unknown simulator $kind" >&2; exit 2 ;;
esac
verilator --cc --exe --build -j "${TANG_BUILD_JOBS:-8}" -O3 -Wall "${options[@]}" --x-assign fast --x-initial fast -I"$rtl" -Mdir "$out/$kind.build" --top-module "$top" \
    -CFLAGS "$flags" -MAKEFLAGS OPT_FAST=-O2 -o "$out/$kind" "${files[@]}" "$out/tables.sv" "$here/$main" > "$out/$kind.log" 2>&1 \
    || { cat "$out/$kind.log"; exit 1; }
