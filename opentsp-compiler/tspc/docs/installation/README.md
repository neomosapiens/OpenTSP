# Install and build

The Python distribution `opentsp-tspc` `0.1.0a1` installs the `tspc-plan` and
`tspc-readiness` console scripts. Inspect their flags with `tspc-plan --help`
and `tspc-readiness --help`. The generated `env.sh` exports absolute paths in
`TSPC_IMPORT`, `TSPC_OPT`, `TSPC_SCHED`, `TSPC_IR_CHECK`, `OTS_ASM`, and
`TSP_ISS` without adding `installed/bin` or `build/bin` to `PATH`. Invoke
native tools through those variables (for example `"$TSPC_OPT" --help`). Note
that `tspc-ir-check` accepts positional arguments only and exits with code 2 on
`--help`.

Keep the component version (`opentsp-tspc` `0.1.0a1`) separate from the pinned
external SDK dependency (`opentsp-tools==0.1.0`) when configuring lockfiles or
package indexes. Optional extras in `pyproject.toml` cover `models` (`torch`,
`safetensors`) and `test` (`transformers==5.19.0`).

## Prerequisites

The build script targets Linux x86-64 on an executable filesystem with CPython
3.12, a C and C++17 toolchain, and `rustup` providing `rustc 1.94.0`. Reserve at least 3 GiB of free space in `WORK_DIR` for a prebuilt-toolchain
`--build-only` run, and substantially more when building LLVM/MLIR and
StableHLO from source. Package metadata allows Python 3.11 through
3.14, while CPython 3.12 is the supported build environment.

On Ubuntu 24.04, install the system libraries and Rust 1.94.0.

```bash
sudo apt-get install build-essential curl git libgmp-dev libzstd-dev \
  libarchive-dev libfreeimage-dev libicu-dev libre2-dev libprotobuf-dev \
  protobuf-compiler python3.12-dev python3.12-venv zlib1g-dev
rustup toolchain install 1.94.0 --profile minimal
```

The [native importer](../native-import/README.md) requires Protobuf 3.21 or
newer and `libarchive`. The reference build uses ONNX `1.23.2` and Torch
`2.13.0+cpu` to obtain source declarations, while the compiled executable reads
model files and archives in C++. The test executable `tspc-ir-check` links
FreeImage, ICU, and RE2 for image decoding, case conversion, and ONNX pattern
matching.

## Build from this checkout (`--build-only`)

Run `tools/release.sh --build-only WORK_DIR` from `opentsp-compiler/` with a
fresh absolute `WORK_DIR` outside the repository and free of whitespace.

```bash
cd opentsp-compiler
JOBS=4 bash tools/release.sh --build-only /abs/path/to/fresh-work-dir
source /abs/path/to/fresh-work-dir/env.sh
```

When run inside an OpenTSP checkout, the script uses the parent checkout
automatically. Pass a second argument (`OPENTSP_GIT_CHECKOUT`) when running from
an extracted source tree outside the repository. The script snapshots the SDK
with `git archive` (excluding `opentsp-compiler`) into `WORK_DIR/OpenTSP`, so
the source checkout stays untouched.

During `--build-only`, the script performs these steps.

1. Validates Linux x86-64, CPython 3.12, `rustc 1.94.0` from `rustup`, and
   `WORK_DIR` isolation.
2. Creates a clean virtual environment at `WORK_DIR/venv` and installs
   `tools/release-requirements.txt` plus `torch==2.13.0+cpu`.
3. Builds a flat profile symlink overlay at `WORK_DIR/ots-spec` using
   `tools/spec_overlay.sh` so profiles outside `ref` and `mini` resolve from
   `$OTS_SPEC_DIR/config/<name>.json`.
4. Packages `opentsp-tspc`, verifies the source distribution with
   `tools/verify_sdist.py`, and unpacks it into `WORK_DIR/backend`.
5. Applies the three packaged SDK extension patches (`opentsp-vllm-kv-dtype`,
   `opentsp-vllm-compiled-output`, and `opentsp-device-reprogram`) strictly
   inside the disposable `WORK_DIR/OpenTSP` snapshot via
   `tools/sdk_extensions.py`, recording hashes in `WORK_DIR/sdk-extensions.json`.
6. Builds the pinned LLVM/MLIR (`939349d6`) and StableHLO (`1d03e52c`) toolchain
   via `tools/build_toolchain.sh`, or reuses `TSPC_TOOLCHAIN` when provided.
7. Compiles `tspc-import`, `tspc-opt`, `tspc-sched`, and `tspc-ir-check` with
   CMake and Ninja, installs the compiler artifacts and StableHLO Python modules
   into `WORK_DIR/installed`, and writes `tspc-stablehlo.pth` into `site-packages`.
8. Builds `ots-asm`, `tsp-iss`, and the `opentsp_vllm._tsp_iss` PyO3 binding
   with Cargo (`--locked --release`) into `WORK_DIR/rust`, never mutating the
   source checkout.
9. Writes `WORK_DIR/env.sh`, checks dynamic library loading with `ldd`, verifies
   that `tspc.loader` and the ISS binding import from `site-packages`, confirms
   profile loading and StableHLO Python registration, and executes the installed
   `stateless.py` and `onnx_qdq.py` examples.

Keep `WORK_DIR` intact because `env.sh` references its virtual environment,
installed binaries, snapshot, and CTest build directory. Treat native binaries
and Python extensions as platform-specific.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `TSPC_RELEASE_PYTHON` | CPython 3.12 executable path (defaults to `python3.12`) |
| `OPENTSP_RUST_TOOLCHAIN` | Rustup toolchain name or version. Named toolchains are accepted when `rustc --version` reports `1.94.0` |
| `OPENTSP_EXPECT_COMMIT` | Optional full 40-hex commit pin checked against `HEAD` of the OpenTSP checkout |
| `TSPC_TOOLCHAIN` | Prebuilt LLVM/MLIR and StableHLO root matching the layout produced by `tools/build_toolchain.sh` |
| `TSPC_WHEELHOUSE` | Local directory of CPython 3.12 wheels used for offline Python installation |
| `TSPC_OFFLINE` | Set to `1` to disallow network downloads. Requires `TSPC_WHEELHOUSE` and `TSPC_TOOLCHAIN`, and sets `CARGO_NET_OFFLINE=true` |
| `TSPC_EXTENDED` | Set to `1` to run `tests/extended_check.py` after full conformance mode |
| `JOBS` | Positive integer parallelism for CMake and Cargo builds (defaults to `2`) |

## Offline build configuration

For isolated or air-gapped environments, prepare a wheelhouse containing every
wheel required by `tools/release-requirements.txt` plus `torch==2.13.0+cpu`, a
prebuilt `TSPC_TOOLCHAIN`, and an offline Cargo home containing the cached
registry. Redirect caches away from read-only home directories before running
`tools/release.sh`.

```bash
export TSPC_OFFLINE=1
export TSPC_WHEELHOUSE=/abs/path/to/wheelhouse
export TSPC_TOOLCHAIN=/abs/path/to/toolchain
export CARGO_HOME=/abs/path/to/cargo-home
export CARGO_NET_OFFLINE=true
export RUSTUP_NO_UPDATE_CHECK=1
export PIP_CONFIG_FILE=/dev/null
export TMPDIR=/abs/path/to/tmp
export XDG_CACHE_HOME=/abs/path/to/cache
export PIP_CACHE_DIR=/abs/path/to/pip-cache
JOBS=4 bash tools/release.sh --build-only /abs/path/to/fresh-work-dir
```

## Full maintainer mode

Omitting `--build-only` runs CTest and `tests/opentsp_contract_check.py --full`
after building and checking the examples.

```bash
JOBS=4 bash tools/release.sh /abs/path/to/fresh-work-dir
```

Keep `WORK_DIR/env.sh` for installed CLI tools and examples. For standalone
full discovery that checks single-directory `build/bin` tool provenance and
imports the bundled `opentsp-configurator` package, source `WORK_DIR/test-env.sh`
instead. Full maintainer mode and extended suites also depend on external
inputs absent from a bare checkout, including independent reference packages
(`OPENTSP_REFERENCE_ROOT` containing `executor/contract.py`,
`models/kimi_linear`, and `models/qwen4_exp`), runtime executor scripts
(`OPENTSP_EXECUTOR_DIR`), model checkpoints, optional
serving-engine installs, and hash-pinned baseline executables for performance
comparison tests. See [testing and evidence levels](../testing/README.md) for
the exact scope of each suite.

## Standalone configurator package

The pure-stdlib service configurator requires no native tools, NumPy, ONNX,
Torch, or MLIR. Install it into any Python 3.11 or newer environment.

```bash
python -m pip install ./tools/opentsp-configurator
opentsp-configurator --help
```

## Troubleshooting and expected failure diagnostics

- **Missing or wrong Python interpreter.** `release.sh` exits with code 2 when
  `TSPC_RELEASE_PYTHON` cannot execute and exits nonzero (code 1) when the
  interpreter does not report CPython 3.12.
- **Wrong Rust compiler version.** `release.sh` exits with code 2 when
  `rustup run "$OPENTSP_RUST_TOOLCHAIN" rustc --version` fails or does not start
  with `rustc 1.94.0 `. Pass the installed toolchain name through
  `OPENTSP_RUST_TOOLCHAIN` if it differs from `1.94.0`.
- **Invalid `WORK_DIR`.** Existing paths, paths containing whitespace, or paths
  nested inside the OpenTSP checkout or `opentsp-compiler/` exit with code 2.
- **Missing offline prerequisites.** Setting `TSPC_OFFLINE=1` without
  `TSPC_WHEELHOUSE` or a complete `TSPC_TOOLCHAIN` exits with code 2 before
  creating `WORK_DIR`.
- **Unresolved shared libraries.** Missing system libraries (`libprotobuf`,
  `libarchive`, `libfreeimage`, `libicu`, `libre2`, `libzstd`, `libgmp`) or
  missing `LD_LIBRARY_PATH` entries for the toolchain trigger an `ldd` failure
  after building.
- **Unset native tool variables in manual test runs.** Running native tests
  without sourcing `WORK_DIR/env.sh` stops on missing `TSPC_OPT`, `TSPC_SCHED`,
  `TSPC_IMPORT`, `OTS_ASM`, or `TSP_ISS`.
- **Optional environment gaps.** In minimal Python environments without `onnx`,
  `tests/test_public_reference.py`'s support inventory check raises
  `ModuleNotFoundError`. Use `pyflakes` from the repository shared toolchain
  environment for Python static checks.
- **Cargo offline errors.** Missing cached crates when `CARGO_NET_OFFLINE=true`
  fail the `ots-asm`, `tsp-iss`, or PyO3 binding step. Supply a populated
  `CARGO_HOME` registry copy.

For repository-level conventions and toolchain setup, read the repository root
`AGENTS.md`, `README.md`, `opentsp-arch-spec/README.md`, and `docs/testing.md`.
