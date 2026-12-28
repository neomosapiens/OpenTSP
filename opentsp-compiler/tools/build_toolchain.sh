#!/usr/bin/env bash
# Build the compiler's pinned LLVM/MLIR and StableHLO toolchain with Python bindings.
# Layout under TP uses src/{llvm-project,stablehlo} and build/{llvm,stablehlo}.
# Release with assertions, host target, Python bindings, and external caches.
#
# Usage
#   JOBS=4 TP=/path/to/toolchain TSPC_BUILD_PYTHON=/path/to/python bash tools/build_toolchain.sh [all|llvm|stablehlo]
set -euo pipefail

usage() {
  echo "usage: $0 [all|llvm|stablehlo]" >&2
}

what=${1:-all}
case "$what" in
  -h|--help)
    usage
    exit 0
    ;;
  all|llvm|stablehlo)
    ;;
  *)
    echo "error: unknown target '$what'" >&2
    usage
    exit 2
    ;;
esac

if [ "$#" -gt 1 ]; then
  echo "error: unexpected extra arguments" >&2
  usage
  exit 2
fi

TP=${TP:-${XDG_CACHE_HOME:-$HOME/.cache}/opentsp/tspc-toolchain}
JOBS=${JOBS:-4}
PY=${TSPC_BUILD_PYTHON:-$TP/venv/bin/python}
ARCHIVES=${TSPC_TOOLCHAIN_ARCHIVES:-$TP/src}
LLVM_COMMIT=939349d63c9f68c22d1ee6a8c18037de5c615a04
STABLEHLO_COMMIT=1d03e52ca775b31c22a0720166780faa7039d5b3
LLVM_SHA256=7a966593c31d1f294e2f776c7c6b5bb2abb250d0d017b7393771a7efffc890e3
STABLEHLO_SHA256=b3cc94e7ceaeeaac954ff4f536d9c6453de2896dcfa9929a1a6290a176681571
STABLEHLO_LEGACY_SHA256=a8772e4d8a3ce9ccd37277a025462d125a46d410b0d4e98cfa85c504278a6597

for cmd in cmake ninja sha256sum tar grep; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "error: missing required build tool '$cmd' on PATH" >&2
    exit 2
  fi
done

if [ ! -x "$PY" ]; then
  echo "error: TSPC_BUILD_PYTHON is not executable: $PY" >&2
  exit 2
fi

case "$JOBS" in
  ''|*[!0-9]*|0)
    echo "error: JOBS must be a positive integer (got '$JOBS')" >&2
    exit 2
    ;;
esac

export PYTHONDONTWRITEBYTECODE=1
export PATH="$(dirname "$PY"):$PATH"

mkdir -p "$TP/src"
cd "$TP/src"

archive() {
  local name=$1 url=$2 sha=$3 legacy=${4:-$3}
  local path="$ARCHIVES/$name"
  if [ ! -f "$path" ]; then
    if [ "${TSPC_OFFLINE:-0}" = "1" ]; then
      echo "error: offline mode enabled and archive is missing: $path" >&2
      exit 2
    fi
    if ! command -v curl >/dev/null 2>&1; then
      echo "error: missing 'curl' needed to download $name" >&2
      exit 2
    fi
    mkdir -p "$ARCHIVES"
    curl -fsSL --retry 3 "$url" -o "$path.part"
    mv "$path.part" "$path"
  fi
  if ! printf '%s  %s\n' "$sha" "$path" | sha256sum --check --status; then
    printf '%s  %s\n' "$legacy" "$path" | sha256sum --check
  fi
  if [ "$path" != "$TP/src/$name" ] && [ ! -e "$TP/src/$name" ]; then
    ln -s "$path" "$TP/src/$name"
  fi
}

if [ ! -d llvm-project ]; then
  archive llvm-939349d6.tar.gz "https://codeload.github.com/llvm/llvm-project/tar.gz/$LLVM_COMMIT" \
    "$LLVM_SHA256"
  tar xzf llvm-939349d6.tar.gz
  mv "llvm-project-$LLVM_COMMIT" llvm-project
fi

if [ ! -d stablehlo ]; then
  archive stablehlo-1d03e52c.tar.gz "https://codeload.github.com/openxla/stablehlo/tar.gz/$STABLEHLO_COMMIT" \
    "$STABLEHLO_SHA256" "$STABLEHLO_LEGACY_SHA256"
  mkdir stablehlo
  tar xzf stablehlo-1d03e52c.tar.gz --strip-components=1 -C stablehlo
fi

if [ "$(cat stablehlo/build_tools/llvm_version.txt)" != "$LLVM_COMMIT" ]; then
  echo "error: StableHLO pins another LLVM commit" >&2
  exit 1
fi

# Guard clang-only warning flags in StableHLO Python bindings so GCC builds succeed.
PYCM=stablehlo/stablehlo/integrations/python/CMakeLists.txt
if ! grep -q "tspc: clang-only options" "$PYCM"; then
  "$PY" -B - "$PYCM" <<'PY'
import pathlib
import sys

p = pathlib.Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
old = """add_compile_options(-Wno-error=cast-qual -Wno-error=nested-anon-types
  -Wno-error=extra-semi -Wno-error=zero-length-array
  -Wno-error=covered-switch-default)"""
if old not in s:
    sys.exit("error: expected clang-only warning block not found in StableHLO CMakeLists.txt")
s = s.replace(
    old,
    '# tspc: clang-only options\nif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")\n' + old + "\nendif()",
    1,
)
p.write_text(s, encoding="utf-8")
PY
fi

if [ "$what" = "llvm" ] || [ "$what" = "all" ]; then
  cmake -GNinja -S llvm-project/llvm -B "$TP/build/llvm" \
    -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON \
    -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD=host \
    -DLLVM_INCLUDE_TOOLS=ON -DLLVM_BUILD_TOOLS=OFF -DLLVM_INCLUDE_TESTS=OFF \
    -DLLVM_INCLUDE_UTILS=ON -DLLVM_BUILD_UTILS=ON -DLLVM_INSTALL_UTILS=ON \
    -DLLVM_ENABLE_BINDINGS=OFF -DLLVM_VERSION_SUFFIX="" -DCMAKE_PLATFORM_NO_VERSIONED_SONAME:BOOL=ON \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON -DPython3_EXECUTABLE="$PY" \
    -DLLVM_ENABLE_LLD=OFF
  cmake --build "$TP/build/llvm" -j "$JOBS"
  cmake --build "$TP/build/llvm" -j "$JOBS" --target FileCheck not count
fi

if [ "$what" = "stablehlo" ] || [ "$what" = "all" ]; then
  cmake -GNinja -S stablehlo -B "$TP/build/stablehlo" \
    -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON \
    -DSTABLEHLO_ENABLE_BINDINGS_PYTHON=ON -DPython3_EXECUTABLE="$PY" \
    -DMLIR_DIR="$TP/build/llvm/lib/cmake/mlir" -DLLVM_ENABLE_LLD=OFF -DSTABLEHLO_ENABLE_LLD=OFF
  cmake --build "$TP/build/stablehlo" -j "$JOBS"
fi

echo "toolchain built under $TP/build"
