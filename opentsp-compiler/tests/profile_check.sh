#!/usr/bin/env bash
# One model/profile: ISS against L1. Source a host environment only when explicitly requested.
set -euo pipefail
if [ "$#" -lt 3 ]; then echo "usage: $0 MODEL PROFILE SLOTS [system_check args]" >&2; exit 2; fi
if [ -n "${PORBEAGLE_ENV:-}" ]; then source "$PORBEAGLE_ENV"; fi
model=$1; prof=$2; slots=$3; shift 3
[[ "$slots" =~ ^[1-9][0-9]*$ ]] || { echo "SLOTS must be positive" >&2; exit 2; }
for tool in "${TSPC_OPT:-}" "${TSPC_SCHED:-}" "${OTS_ASM:-}"; do
  [ -n "$tool" ] && command -v "$tool" >/dev/null || { echo "missing executable: $tool" >&2; exit 2; }
done
here=$(cd "$(dirname "$0")" && pwd)
n=$(basename "$model")_${prof//\//_}
root=${TSPC_TEST_WORK_ROOT:-${TMPDIR:-/tmp}/tspc-profile}
mkdir -p "$root"
W=$(mktemp -d "$root/${n//[^a-zA-Z0-9_.-]/_}.XXXXXX")
affinity=()
if [ -n "${TSPC_TEST_CPUSET:-}" ]; then affinity=(taskset -c "$TSPC_TEST_CPUSET"); fi
"${affinity[@]}" python3 "$here/system_check.py" --model "$model" --tspc-opt "$TSPC_OPT" --tspc-sched "$TSPC_SCHED" --asm "$OTS_ASM" \
  --profile "$prof" --slots "$slots" --tokens "${TOKENS:-5,17,42,99,3,200,7,11}" --latency 209,228 --work "$W" --out "$W.json" "$@" > "$W.log" 2>&1 || { cat "$W.log" >&2; exit 1; }
echo "$n: $(tail -n 1 "$W.log") (artifacts: $W)"
