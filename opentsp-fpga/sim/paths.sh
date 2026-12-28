#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Black-box path tests. These benches also accept
# a vendor primitive library and the respective synthesized module in place of RTL.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
rtl=$here/../rtl
work=${1:?build directory}
mkdir -p "$work"
work=$(cd "$work" && pwd)
build_path() {
    local unit=$1
    shift
    local out=$work/$unit
    mkdir -p "$out"
    verilator --binary --timing -j "${TANG_BUILD_JOBS:-8}" -Wno-TIMESCALEMOD -I"$rtl" --top-module "tb_$unit" \
        --Mdir "$out" -o "$out/check" "$@" "$here/tb_$unit.sv" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }
    "$out/check"
    if "$out/check" +FAULT > "$out/fault.log" 2>&1; then
        echo "$unit missed the injected bit flip" >&2
        exit 1
    fi
    grep -q "mismatch at" "$out/fault.log" || { cat "$out/fault.log"; exit 1; }
}
ulimit -c 0
build_path agt "$rtl/pick.sv" "$rtl/iq_store.sv" "$rtl/mem_queues.sv"
build_path store "$rtl/ram.sv" "$rtl/mux.sv" "$rtl/mul.sv" "$rtl/stream_calendar.sv" "$rtl/tang_store.sv"
if "$work/store/check" +PAIR_FAULT > "$work/store/pair-fault.log" 2>&1; then
    echo "store missed the adjacent operand fault" >&2
    exit 1
fi
grep -q "adjacent mismatch at" "$work/store/pair-fault.log"
build_path cdc "$rtl/board_cdc.sv"
"$work/cdc/check" +SLOW

build_path link "$rtl/board_cdc.sv" "$here/../board/link.sv"
"$work/link/check" +FAST
