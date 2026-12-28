#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Every f32 input on which Exp, TanH and RSqrt need arithmetic, compared with tsp-numerics: 880 million values, a few minutes.
#   exhaustive.sh BUILD_DIR        (after units.sh BUILD_DIR has built the units)
# Left to the random test: inputs whose result is a constant or x itself, negative inputs of TanH, which only changes the sign,
# and most exponents of RSqrt, which depends on the exponent only through its parity.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export vectors=${TANG_VECTORS:-$here/../../target/release/tang-vectors} out=${1:?build directory}
{
    for e in $(seq 96 134); do echo exp "$e"; echo exp $((e + 256)); done
    for e in $(seq 113 132); do echo tanh "$e"; done
    for e in 0 1 2 126 127 128 129; do echo rsqrt "$e"; done
} | xargs -P "$(nproc)" -L 1 bash -c '
    from=$(printf %x $(($1 << 23)))
    "$vectors" "$0" --from "$from" 8388608 | "$out/$0/$0" | sed "s/^/$0 $from: /"' > "$out/exhaustive.log" || true
awk '/ vectors, /{n += $3; bad += $5; c++} END {print c " ranges, " n " vectors, " bad " wrong"; exit !(c == 105 && bad == 0)}' "$out/exhaustive.log"
