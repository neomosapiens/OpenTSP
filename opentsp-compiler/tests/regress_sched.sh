#!/usr/bin/env bash
# Compare baseline/current manifests (excluding timing/path fields) and every chip program.
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: $0 NAME L1 [GROUPS] (set TSPC_BASELINE_SCHED, TSPC_SCHED, OTS_ASM)" >&2
  exit 2
fi
if [ -n "${PORBEAGLE_ENV:-}" ]; then source "$PORBEAGLE_ENV"; fi
n=$1; l1=$2; g=${3:-1}
[[ "$n" =~ ^[a-zA-Z0-9_.-]+$ && "$n" != . && "$n" != .. ]] || { echo "invalid NAME" >&2; exit 2; }
[[ "$g" =~ ^[1-9][0-9]*$ && -f "$l1" ]] || { echo "expected an L1 file and positive GROUPS" >&2; exit 2; }
B=${TSPC_BASELINE_SCHED:-}
for tool in "$B" "${TSPC_SCHED:-}" "${OTS_ASM:-}"; do
  [ -n "$tool" ] && command -v "$tool" >/dev/null || { echo "missing executable: $tool" >&2; exit 2; }
done
root=${TSPC_TEST_WORK_ROOT:-${TMPDIR:-/tmp}/tspc-regress}
mkdir -p "$root"
W=$(mktemp -d "$root/$n.XXXXXX")
mkdir "$W/a" "$W/b"
affinity=()
if [ -n "${TSPC_TEST_CPUSET:-}" ]; then affinity=(taskset -c "$TSPC_TEST_CPUSET"); fi
# Run sequentially so either tool's exit status is preserved and no background
# compiler is left running when the other fails.
"${affinity[@]}" "$B" --system "$l1" -o "$W/a/d" --manifest "$W/a/d.json" --ots-asm "$OTS_ASM" --groups="$g" > "$W/a.log" 2>&1 || { cat "$W/a.log" >&2; exit 1; }
"${affinity[@]}" "$TSPC_SCHED" --system "$l1" -o "$W/b/d" --manifest "$W/b/d.json" --ots-asm "$OTS_ASM" --groups="$g" > "$W/b.log" 2>&1 || { cat "$W/b.log" >&2; exit 1; }
python3 - "$W" <<'PY'
import json
from pathlib import Path
import sys

work = Path(sys.argv[1])
a, b = (json.loads((work / side / "d.json").read_text()) for side in ("a", "b"))
for manifest in (a, b):
    for key in ("timing", "timing_table", "machine", "state_layout"):
        manifest.pop(key, None)
    for chip in manifest["chip"]:
        chip.pop("ots", None)
        chip.pop("end", None)
left = {p.name: p.read_bytes() for p in (work / "a").glob("d.chip*.ots")}
right = {p.name: p.read_bytes() for p in (work / "b").glob("d.chip*.ots")}
# all([]) is never evidence that a compiled program agrees.
complete = len(left) == a["chips"] > 0 and len(right) == b["chips"] > 0
same, programs = a == b, complete and left == right
print(work.name, "chips", a["chips"], "manifest identical" if same else "MANIFEST DIFFERS",
      "| programs identical" if programs else "| PROGRAMS DIFFER OR MISSING", "artifacts:", work)
sys.exit(0 if same and programs else 1)
PY
