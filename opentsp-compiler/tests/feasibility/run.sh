#!/usr/bin/env bash
# Run in a configured OpenTSP environment from a repository checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:?supply an unused results directory}"
probe="${TSPC_FEASIBILITY_PROBE:-}"
if [ -z "$probe" ] || [ ! -f "$probe" ]; then
  echo "missing feasibility probe script: set TSPC_FEASIBILITY_PROBE to the probe.py path" >&2
  exit 2
fi
mkdir "$out"
out="$(cd "$out" && pwd)"
export PYTHONPATH="$here/..:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
: "${TSPC_OPT:?}" "${TSPC_SCHED:?}" "${OTS_ASM:?}"
# Multiprocessing passes descriptors over a local socket with a short path.
export TMPDIR=/tmp
cd "$out"
python "$probe" > probe.jsonl
python "$here/semantic_check.py" > semantic.json
python "$here/compiler_check.py" > compiler.json
"$TSPC_SCHED" --selftest-links > links.log 2>&1
python "$here/distributed_check.py" > distributed.json
python "$here/serving_check.py" > serving.json
python "$here/corpus_check.py" corpus.json
python "$here/review.py" "$out"
