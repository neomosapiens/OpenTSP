#!/usr/bin/env bash
# Build the OpenTSP compiler and matching SDK artifacts in a fresh work directory.
# Default mode runs CTest and the full installed conformance suite.
# Explicit --build-only builds, checks tool loading, and runs installed stateless.py
# and onnx_qdq.py examples while bypassing only full CTest and conformance.
#
# Usage
#   tools/release.sh WORK_DIR [OPENTSP_GIT_CHECKOUT]
#   tools/release.sh --build-only WORK_DIR [OPENTSP_GIT_CHECKOUT]
#
# Optional environment variables
#   TSPC_RELEASE_PYTHON    CPython 3.12 executable (default python3.12)
#   OPENTSP_RUST_TOOLCHAIN Rustup toolchain name or version (must provide rustc 1.94.0)
#   OPENTSP_EXPECT_COMMIT  Optional full 40-hex commit pin checked against HEAD
#   TSPC_TOOLCHAIN         Existing LLVM/MLIR/StableHLO toolchain root
#   TSPC_WHEELHOUSE        Local wheel directory for offline Python installs
#   TSPC_OFFLINE           Set to 1 to require offline inputs with zero downloads
#   TSPC_EXTENDED          Set to 1 to run extended_check.py in full mode
#   JOBS                   Parallelism for CMake and Cargo builds (default 2)
set -euo pipefail

usage() {
  echo "usage: $0 [--build-only] WORK_DIR [OPENTSP_GIT_CHECKOUT]" >&2
}

build_only=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --build-only)
      build_only=1
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "error: unknown option '$1'" >&2
      usage
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  usage
  exit 2
fi

work_arg=$1
backend=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)

if [ "$#" -eq 2 ]; then
  upstream_arg=$2
elif [ "$(basename "$backend")" = "opentsp-compiler" ] && git -C "$backend/.." rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  upstream_arg="$backend/.."
else
  echo "error: OPENTSP_GIT_CHECKOUT is required when running outside an OpenTSP checkout" >&2
  usage
  exit 2
fi

if [ ! -d "$upstream_arg" ]; then
  echo "error: OPENTSP_GIT_CHECKOUT does not exist: $upstream_arg" >&2
  exit 2
fi
upstream=$(cd "$upstream_arg" && pwd -P)

if [ "$(uname -s)/$(uname -m)" != "Linux/x86_64" ]; then
  echo "error: this release recipe targets Linux x86-64" >&2
  exit 2
fi

case "$work_arg" in
  ''|*[[:space:]]*)
    echo "error: WORK_DIR must be non-empty and contain no whitespace: '$work_arg'" >&2
    exit 2
    ;;
esac

if [ -e "$work_arg" ] || [ -L "$work_arg" ]; then
  echo "error: refusing to overwrite existing WORK_DIR: $work_arg" >&2
  exit 2
fi

work_parent=$(dirname "$work_arg")
if [ ! -d "$work_parent" ]; then
  echo "error: parent directory of WORK_DIR does not exist: $work_parent" >&2
  exit 2
fi
work_parent_real=$(cd "$work_parent" && pwd -P)
work_base=$(basename "$work_arg")
if [ -z "$work_base" ] || [ "$work_base" = "." ] || [ "$work_base" = ".." ] || [ "$work_base" = "/" ]; then
  echo "error: invalid WORK_DIR basename: $work_arg" >&2
  exit 2
fi
work_planned="$work_parent_real/$work_base"

case "$work_planned" in
  *[[:space:]]*)
    echo "error: resolved WORK_DIR contains whitespace: '$work_planned'" >&2
    exit 2
    ;;
esac

if [ -e "$work_planned" ] || [ -L "$work_planned" ]; then
  echo "error: refusing to overwrite existing WORK_DIR: $work_planned" >&2
  exit 2
fi

case "$work_planned/" in
  "$upstream/"*)
    echo "error: WORK_DIR must stay outside OPENTSP_GIT_CHECKOUT: $work_planned" >&2
    exit 2
    ;;
  "$backend/"*)
    echo "error: WORK_DIR must stay outside the compiler source tree: $work_planned" >&2
    exit 2
    ;;
esac

for cmd in git tar rustup ldd; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "error: missing required tool '$cmd' on PATH" >&2
    exit 2
  fi
done

sdk_commit=$(git -C "$upstream" rev-parse --verify HEAD)
if [ -n "${OPENTSP_EXPECT_COMMIT:-}" ] && [ "$sdk_commit" != "$OPENTSP_EXPECT_COMMIT" ]; then
  echo "error: checkout HEAD $sdk_commit does not match OPENTSP_EXPECT_COMMIT $OPENTSP_EXPECT_COMMIT" >&2
  exit 2
fi

# Clear Python env overrides before probing the interpreter so startup stays isolated.
caller_ld_library_path=${LD_LIBRARY_PATH:-}
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE TSPC_MACHINES_DIR OPENTSP_ISS_MODULE
export PYTHONDONTWRITEBYTECODE=1

python=${TSPC_RELEASE_PYTHON:-python3.12}
python_cand=$(command -v "$python" || printf '%s' "$python")
if [ ! -x "$python_cand" ]; then
  echo "error: CPython 3.12 interpreter not found or not executable: $python" >&2
  exit 2
fi
python_abs=$("$python_cand" -B -E -s -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$python_cand")
if [ -z "$python_abs" ] || [ ! -x "$python_abs" ]; then
  echo "error: resolved Python interpreter is not executable: $python" >&2
  exit 2
fi
"$python_abs" -B -E -s - <<'PY'
import sys

if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
    sys.exit("error: CPython 3.12 is required")
PY

rust_version_required=1.94.0
rust_toolchain=${OPENTSP_RUST_TOOLCHAIN:-$rust_version_required}
rust_version_output=$(rustup run "$rust_toolchain" rustc --version 2>&1) || {
  echo "error: failed to run rustc from toolchain $rust_toolchain: $rust_version_output" >&2
  exit 2
}
if ! printf '%s\n' "$rust_version_output" | grep -q "^rustc ${rust_version_required//./\\.} "; then
  echo "error: Rust compiler $rust_version_required is required (toolchain $rust_toolchain reported: $rust_version_output)" >&2
  exit 2
fi

jobs=${JOBS:-2}
case "$jobs" in
  ''|*[!0-9]*|0)
    echo "error: JOBS must be a positive integer (got '$jobs')" >&2
    exit 2
    ;;
esac

if [ -n "${TSPC_WHEELHOUSE:-}" ] && [ ! -d "$TSPC_WHEELHOUSE" ]; then
  echo "error: TSPC_WHEELHOUSE does not exist: $TSPC_WHEELHOUSE" >&2
  exit 2
fi

if [ "${TSPC_OFFLINE:-0}" = "1" ]; then
  if [ -z "${TSPC_WHEELHOUSE:-}" ]; then
    echo "error: TSPC_OFFLINE=1 requires TSPC_WHEELHOUSE" >&2
    exit 2
  fi
  if [ -z "${TSPC_TOOLCHAIN:-}" ] || [ ! -d "$TSPC_TOOLCHAIN/build/llvm/lib/cmake/mlir" ] || [ ! -d "$TSPC_TOOLCHAIN/src/stablehlo" ] || [ ! -d "$TSPC_TOOLCHAIN/build/stablehlo" ]; then
    echo "error: TSPC_OFFLINE=1 requires a prebuilt TSPC_TOOLCHAIN" >&2
    exit 2
  fi
  export CARGO_NET_OFFLINE=true
fi

norm_ld_library_path=$("$python_abs" -B -E -s - "$caller_ld_library_path" <<'PY'
import os
import sys

seen = set()
out = []
for part in sys.argv[1].split(os.pathsep):
    if not part or not os.path.isabs(part):
        continue
    norm = os.path.normpath(part)
    if norm in seen or not os.path.isdir(norm):
        continue
    seen.add(norm)
    out.append(norm)
print(os.pathsep.join(out))
PY
)
if [ -n "$norm_ld_library_path" ]; then
  export LD_LIBRARY_PATH="$norm_ld_library_path"
else
  unset LD_LIBRARY_PATH
fi

check_elf_and_ldd() {
  local label=$1 bin=$2
  if [ ! -x "$bin" ]; then
    echo "error: $label is missing or not executable: $bin" >&2
    exit 1
  fi
  local ldd_out
  if ! ldd_out=$(ldd "$bin" 2>&1); then
    echo "error: ldd failed for $label ($bin)" >&2
    printf '%s\n' "$ldd_out" >&2
    exit 1
  fi
  if printf '%s\n' "$ldd_out" | grep -Eq 'not found|cannot open|No such file|error while loading|not a dynamic executable'; then
    echo "error: unresolved shared library for $label ($bin)" >&2
    printf '%s\n' "$ldd_out" >&2
    exit 1
  fi
}

mkdir "$work_planned"
work=$work_planned
mkdir "$work/OpenTSP" "$work/backend-src" "$work/dist" "$work/upstream-wheels" "$work/backend" "$work/run" "$work/tmp"
export TMPDIR="$work/tmp"

# Archive the SDK snapshot from HEAD while excluding opentsp-compiler so the monorepo stays clean.
if git -C "$upstream" ls-tree -d --name-only "$sdk_commit" -- opentsp-compiler | grep -qx 'opentsp-compiler'; then
  git -C "$upstream" archive "$sdk_commit" -- . ':!opentsp-compiler' | tar -x -C "$work/OpenTSP"
else
  git -C "$upstream" archive "$sdk_commit" | tar -x -C "$work/OpenTSP"
fi

# Stage the local (possibly uncommitted) compiler tree into a private copy before packaging.
"$python_abs" -B -E -s - "$backend" "$work/backend-src" <<'PY'
import os
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1]).resolve()
dst = Path(sys.argv[2]).resolve()
skip_dirs = {".git", "__pycache__", "build", "dist", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
for root, dirs, files in os.walk(src):
    rel_root = Path(root).relative_to(src)
    dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.endswith(".egg-info"))
    out_dir = dst / rel_root
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(files):
        if name.endswith((".pyc", ".pyo")):
            continue
        shutil.copy2(Path(root) / name, out_dir / name, follow_symlinks=False)
PY

"$python_abs" -m venv "$work/venv"
py="$work/venv/bin/python"
export PATH="$work/venv/bin:$PATH"

if [ -n "${TSPC_WHEELHOUSE:-}" ]; then
  "$py" -B -s -m pip install --no-index --find-links "$TSPC_WHEELHOUSE" --only-binary=:all: \
    -r "$work/backend-src/tools/release-requirements.txt"
  "$py" -B -s -m pip install --no-index --find-links "$TSPC_WHEELHOUSE" --no-deps 'torch==2.13.0+cpu'
else
  "$py" -B -s -m pip install --only-binary=:all: -r "$work/backend-src/tools/release-requirements.txt"
  "$py" -B -s -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.13.0+cpu'
fi

# Check cmake and ninja after pip installs release-requirements.txt into the venv.
for cmd in cmake ninja; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "error: missing required build tool '$cmd' on PATH after Python setup" >&2
    exit 2
  fi
done

export OPENTSP_ROOT="$work/OpenTSP"
export OTS_SPEC_DIR="$work/ots-spec"
bash "$work/backend-src/tools/spec_overlay.sh" "$OPENTSP_ROOT/opentsp-arch-spec" "$OTS_SPEC_DIR"

"$py" -B -s -m build --no-isolation --outdir "$work/dist" "$work/backend-src"
"$py" -B -s "$work/backend-src/tools/verify_sdist.py" --sdist "$work"/dist/opentsp_tspc-*.tar.gz
tar -xzf "$work"/dist/opentsp_tspc-*.tar.gz --strip-components=1 -C "$work/backend"

# Apply the shipped SDK extensions strictly inside the owned snapshot.
"$py" -B -s "$work/backend/tools/sdk_extensions.py" --tree "$OPENTSP_ROOT" \
  --docs "$work/backend/tspc/docs" --out "$work/sdk-extensions.json"
"$py" -B -s -m pip wheel --no-deps --no-build-isolation --wheel-dir "$work/upstream-wheels" \
  "$OPENTSP_ROOT/opentsp-arch-spec" "$OPENTSP_ROOT/opentsp-sw-toolchain" "$OPENTSP_ROOT/opentsp-vllm"
"$py" -B -s -m pip install --no-index --find-links "$work/upstream-wheels" \
  "$work"/dist/opentsp_tspc-*.whl "$work"/upstream-wheels/opentsp_vllm-*.whl
"$py" -B -s -m pip check

toolchain=${TSPC_TOOLCHAIN:-$work/toolchain}
if [ -z "${TSPC_TOOLCHAIN:-}" ]; then
  TP="$toolchain" JOBS="$jobs" TSPC_BUILD_PYTHON="$py" bash "$work/backend/tools/build_toolchain.sh"
fi

cmake -S "$work/backend/compiler" -B "$work/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON \
  -DMLIR_DIR="$toolchain/build/llvm/lib/cmake/mlir" \
  -DSTABLEHLO_SRC="$toolchain/src/stablehlo" -DSTABLEHLO_BUILD="$toolchain/build/stablehlo"
cmake --build "$work/build" -j "$jobs"

prefix="$work/installed"
cmake --install "$work/build" --prefix "$prefix"
cmake --install "$toolchain/build/stablehlo" --prefix "$prefix" --component StablehloUnifiedPythonModules
site=$("$py" -B -s -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$prefix/python_packages/stablehlo" > "$site/tspc-stablehlo.pth"

cargo_flags=(--locked --release --jobs "$jobs")
if [ "${TSPC_OFFLINE:-0}" = "1" ] || [ "${CARGO_NET_OFFLINE:-0}" = "1" ] || [ "${CARGO_NET_OFFLINE:-}" = "true" ]; then
  cargo_flags+=(--offline)
fi

target="$work/rust"
rustup run "$rust_toolchain" cargo build "${cargo_flags[@]}" \
  --manifest-path "$OPENTSP_ROOT/Cargo.toml" --target-dir "$target" -p ots-asm -p tsp-iss
install -m 755 "$target/release/ots-asm" "$target/release/tsp-iss" "$prefix/bin/"

PYO3_BUILD_EXTENSION_MODULE=1 PYO3_NO_PYTHON=1 \
  rustup run "$rust_toolchain" cargo build "${cargo_flags[@]}" \
    --manifest-path "$OPENTSP_ROOT/opentsp-vllm/native/Cargo.toml" --target-dir "$target/binding" \
    --features replay,native-mem-prefetch
install -m 755 "$target/binding/release/lib_tsp_iss.so" "$site/opentsp_vllm/_tsp_iss.abi3.so"

# Write env.sh keeping $work/backend intact so CTest absolute source paths stay valid.
{
  printf 'source %q\n' "$work/venv/bin/activate"
  printf 'unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE TSPC_MACHINES_DIR\n'
  printf 'export PYTHONDONTWRITEBYTECODE=1\n'
  if [ -n "$norm_ld_library_path" ]; then
    printf 'export LD_LIBRARY_PATH=%q\n' "$norm_ld_library_path"
  else
    printf 'unset LD_LIBRARY_PATH\n'
  fi
  printf 'export OPENTSP_ROOT=%q\n' "$OPENTSP_ROOT"
  printf 'export OTS_SPEC_DIR=%q\n' "$OTS_SPEC_DIR"
  printf 'export OPENTSP_ISS_MODULE=%q\n' "opentsp_vllm._tsp_iss"
  printf 'export TSPC_IMPORT=%q\n' "$prefix/bin/tspc-import"
  printf 'export TSPC_OPT=%q\n' "$prefix/bin/tspc-opt"
  printf 'export TSPC_SCHED=%q\n' "$prefix/bin/tspc-sched"
  printf 'export TSPC_IR_CHECK=%q\n' "$work/build/bin/tspc-ir-check"
  printf 'export OTS_ASM=%q\n' "$prefix/bin/ots-asm"
  printf 'export TSP_ISS=%q\n' "$prefix/bin/tsp-iss"
  printf 'export TSPC_BUILD_DIR=%q\n' "$work/build"
  printf 'export TSPC_CTEST_DIR=%q\n' "$work/build"
  printf 'export TSPC_PREFIX=%q\n' "$prefix"
} > "$work/env.sh"

{
  printf 'source %q\n' "$work/env.sh"
  printf 'export TSPC_IMPORT=%q\n' "$work/build/bin/tspc-import"
  printf 'export TSPC_OPT=%q\n' "$work/build/bin/tspc-opt"
  printf 'export TSPC_SCHED=%q\n' "$work/build/bin/tspc-sched"
  printf 'export TSPC_IR_CHECK=%q\n' "$work/build/bin/tspc-ir-check"
  printf 'export TSPC_BINDINGS_CHECK=%q\n' "$work/build/bin/tspc-bindings-check"
  printf 'export TSPC_DIST_CHECK=%q\n' "$work/build/bin/tspc-dist-check"
  printf 'export TSPC_DOMAIN_CHECK=%q\n' "$work/build/bin/tspc-domain-check"
  printf 'export TSPC_FEASIBILITY_CHECK=%q\n' "$work/build/bin/tspc-feasibility-check"
  printf 'export TSPC_FRONTIER=%q\n' "$work/build/bin/tspc-scheduler-frontier-check"
  printf 'export TSPC_STORAGE_CHECK=%q\n' "$work/build/bin/tspc-storage-check"
  printf 'export PYTHONPATH=%q"${PYTHONPATH:+:$PYTHONPATH}"\n' "$work/backend/tools/opentsp-configurator"
} > "$work/test-env.sh"

source "$work/env.sh"

check_elf_and_ldd TSPC_IMPORT "$TSPC_IMPORT"
check_elf_and_ldd TSPC_OPT "$TSPC_OPT"
check_elf_and_ldd TSPC_SCHED "$TSPC_SCHED"
check_elf_and_ldd TSPC_IR_CHECK "$TSPC_IR_CHECK"
check_elf_and_ldd OTS_ASM "$OTS_ASM"
check_elf_and_ldd TSP_ISS "$TSP_ISS"

cp -R "$work/backend/tests" "$work/run/tests"
cd "$work/run"

"$py" -B -s - <<'PY'
from pathlib import Path
import sys
import sysconfig

from mlir.dialects import stablehlo
from opentsp_tools import profile
from tspc import iss, loader

site = Path(sysconfig.get_path("purelib")).resolve()
if not Path(loader.__file__).resolve().is_relative_to(site):
    sys.exit(f"error: tspc.loader imported outside site-packages: {loader.__file__}")
bound = iss.load_binding()
if not Path(bound.__file__).resolve().is_relative_to(site):
    sys.exit(f"error: ISS binding imported outside site-packages: {bound.__file__}")
if profile.load("test/fp8_rate2").vlanes <= 0:
    sys.exit("error: flattened test profile failed to load")
if not getattr(stablehlo, "register_dialect", None):
    sys.exit("error: StableHLO Python bindings missing register_dialect")
PY

# Run shipped examples directly from the installed wheel via importlib.resources.
for ex in stateless.py onnx_qdq.py; do
  "$py" -B -s - "$ex" "$work/examples-out/${ex%.py}" <<'PY'
import importlib.resources as res
import runpy
import sys
from pathlib import Path

site_dir = Path(res.files("tspc").joinpath("docs", "examples", sys.argv[1]))
if not site_dir.is_file():
    sys.exit(f"error: installed example not found: {site_dir}")
sys.argv = [str(site_dir), sys.argv[2]]
runpy.run_path(str(site_dir), run_name="__main__")
PY
done

if [ "$build_only" -eq 1 ]; then
  echo "BUILD_ONLY_OK work=$work sdk_commit=$sdk_commit (full CTest and conformance bypassed by --build-only)"
  exit 0
fi

# ONNX 1.23.2 uses a different JPEG2000 byte stream without Pillow.
# Keep its test-only encoder out of the production wheels and build-only path.
ctest_index=()
if [ -n "${TSPC_WHEELHOUSE:-}" ]; then
  ctest_index=(--no-index --find-links "$TSPC_WHEELHOUSE")
fi
"$py" -B -s -m pip install "${ctest_index[@]}" --only-binary=:all: 'Pillow==12.2.0'

# Default full mode sources test-env.sh so build-tree test tools share one directory and bundled configurator is importable.
source "$work/test-env.sh"
ctest --test-dir "$work/build" --output-on-failure --no-tests=error
"$py" -B -s tests/opentsp_contract_check.py --full --work "$work/conformance"
if [ "${TSPC_EXTENDED:-0}" = "1" ]; then
  "$py" -B -s tests/extended_check.py --work "$work/extended" --out "$work/extended/qualification.json"
fi
