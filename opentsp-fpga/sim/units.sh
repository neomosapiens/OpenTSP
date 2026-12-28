#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Checks the arithmetic RTL against tsp-numerics in Verilator, with one injected wrong result per unit that must be found.
#   units.sh BUILD_DIR [COUNT] [SEED] [UNIT...]
# With GOWIN=1 the units use the primitives of the board build (gowin_cells.sv).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..; rtl=$here/../rtl
out=${1:?build directory}; count=${2:-2000000}; seed=${3:-1}; shift $(($# < 3 ? $# : 3))
units=${*:-lane dot exp tanh rsqrt}
vectors=${TANG_VECTORS:-$root/target/release/tang-vectors}
cells=(); if [ -n "${GOWIN:-}" ]; then cells=(-DGOWIN "$here/gowin_cells.sv"); fi
mkdir -p "$out"; out=$(cd "$out" && pwd)

unit() { # name top inputs latency sources...
    local name=$1 top=$2 inputs=$3 latency=$4 dir=$out/$1 flags=""; shift 4
    if [ "$name" = dot ]; then flags=-DTWO_BEATS; fi
    verilator --cc --exe --build -O3 --assert -Wall -Wno-UNUSEDSIGNAL -Wno-DECLFILENAME -Wno-WIDTHEXPAND -Mdir "$dir" --top-module "$top" \
        -CFLAGS "-O2 $flags -DUNIT=V$top -DINPUTS=$inputs -DLATENCY=$latency" -o "$name" "$@" "${cells[@]}" "$here/$top.sv" "$here/unit.cpp" > "$dir.log" 2>&1 \
        || { cat "$dir.log"; exit 1; }
}
check() { # vector set, unit
    "$vectors" "$1" "$count" "$seed" | "$out/$2/$2" | sed "s/^/$1: /"
    if "$vectors" "$1" 4000 "$seed" --fault | "$out/$2/$2" > "$out/$1.fault"; then echo "$1: the injected fault was not found"; exit 1; fi
    grep -q " 1 wrong" "$out/$1.fault"
}
for u in $units; do
    case $u in
        lane) unit lane tb_lane 4 9 "$rtl/vxm_lane.sv" "$rtl/mul.sv"; check lane lane ;;
        dot) unit dot tb_dot 32 8 "$rtl/mxm_dot.sv" "$rtl/mul.sv"; check dot dot ;;
        exp | tanh | rsqrt)
            python3 "$rtl/tables.py" > "$out/tables.sv"
            case $u in exp) latency=27 ;; tanh) latency=47 ;; rsqrt) latency=31 ;; esac
            unit "$u" tb_func 2 "$latency" "$rtl/vxm_func.sv" "$rtl/mul.sv" "$out/tables.sv"; check "$u" "$u" ;;
        *) echo "unknown unit $u"; exit 2 ;;
    esac
done
