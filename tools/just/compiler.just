# Optional compiler component recipes using explicit toolchain paths.
compiler-fast:
    PYTHONPATH=opentsp-compiler python3 opentsp-compiler/tests/fast_check.py

compiler-setup:
    python3 -m pip install -e 'opentsp-compiler[models,test]'

compiler-build build_dir toolchain:
    cmake -S opentsp-compiler/compiler -B '{{build_dir}}' -G Ninja -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR='{{toolchain}}/build/llvm/lib/cmake/mlir' -DSTABLEHLO_SRC='{{toolchain}}/src/stablehlo' -DSTABLEHLO_BUILD='{{toolchain}}/build/stablehlo'
    cmake --build '{{build_dir}}' -j 2
    ctest --test-dir '{{build_dir}}' --output-on-failure --no-tests=error

compiler-test work:
    python3 opentsp-compiler/tests/opentsp_contract_check.py --full --work '{{work}}'

# Build native compiler tools and run the installed contract suite in an external work directory.
compiler-qualify work toolchain:
    python3 -c 'from pathlib import Path; import sys; p=Path(sys.argv[1]); sys.exit("compiler work directory must be absolute and outside the source checkout" if not p.is_absolute() or p.resolve().is_relative_to(Path.cwd().resolve()) else 0)' '{{work}}'
    just compiler-setup
    just compiler-build '{{work}}/build' '{{toolchain}}'
    PYTHONPATH='{{toolchain}}/build/stablehlo/python_packages/stablehlo' TSPC_IMPORT='{{work}}/build/bin/tspc-import' TSPC_OPT='{{work}}/build/bin/tspc-opt' TSPC_SCHED='{{work}}/build/bin/tspc-sched' TSPC_IR_CHECK='{{work}}/build/bin/tspc-ir-check' just compiler-test '{{work}}/qualification'

# Compile, link and run generated programs on the prototype ISS wrapper.
# With TANG_CORE set the test also runs a stalled Verilator differential.
compiler-tang:
    cargo build --release -p tang-sim
    OPENTSP_ROOT="$PWD" OTS_SPEC_DIR="$PWD/opentsp-arch-spec" PYTHONPATH="$PWD/opentsp-compiler:$PWD/opentsp-sw-toolchain/python:$PWD/opentsp-arch-spec/reference${PYTHONPATH:+:$PYTHONPATH}" TANG_SIM="${CARGO_TARGET_DIR:-$PWD/target}/release/tang-sim" python3 opentsp-compiler/tests/tang_target_check.py
