# tspc: static inference compiler for OpenTSP.
# Out-of-tree MLIR project, built against LLVM/MLIR + StableHLO (../tools/build_toolchain.sh):
#   cmake -GNinja -S . -B build -DMLIR_DIR=$TP/build/llvm/lib/cmake/mlir -DSTABLEHLO_BUILD=$TP/build/stablehlo -DSTABLEHLO_SRC=$TP/src/stablehlo
cmake_minimum_required(VERSION 3.31.0)
project(tspc LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")

find_package(MLIR REQUIRED CONFIG)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include ${PROJECT_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})

# StableHLO (L0): headers from the source tree and its build tree, libraries from its build tree.
set(STABLEHLO_SRC "" CACHE PATH "StableHLO source tree")
set(STABLEHLO_BUILD "" CACHE PATH "StableHLO build tree")
include_directories(${STABLEHLO_SRC} ${STABLEHLO_BUILD})
link_directories(${STABLEHLO_BUILD}/lib)

include(GNUInstallDirs)
file(RELATIVE_PATH TSPC_INSTALLED_MACHINES_DIR "${CMAKE_INSTALL_FULL_BINDIR}"
     "${CMAKE_INSTALL_FULL_DATADIR}/tspc/machines")

# StableHLO's static libraries (no exported CMake targets): one link group, so their order does not matter.
set(STABLEHLO_LIBS StablehloPasses StablehloOps ChloOps VhloOps VhloTypes StablehloBase StablehloAssemblyFormat
    StablehloTypeInference StablehloBroadcastUtils StablehloBroadcastLowering StablehloPassUtils StablehloTypeConversion StablehloSerialization
    StablehloPortableApi StablehloOptimizationPasses StablehloLinalgTransforms StablehloReplicaGroupUtils Version)

add_compile_options("-include" "${PROJECT_SOURCE_DIR}/include/tspc/Support/AsanMlirAbi.h")
add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)

include(CTest)
if(BUILD_TESTING)
  # Observation only. There is no dependency from compiler or runtime targets.
# CTest schedules by PROCESSORS, so tell it how many workers each test really runs: its --jobs, or the
# largest pool its script starts. Those workers' compilers then run one at a time, single threaded.
# Read affinity + cgroup CPU quota via Python instead of ProcessorCount()/nproc, because GNU nproc
# honors OMP_NUM_THREADS/OMP_THREAD_LIMIT and would under-report slots to 1.
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
    "import math, os
from pathlib import Path
cpus = len(os.sched_getaffinity(0))
p2 = Path('/sys/fs/cgroup/cpu.max')
if p2.is_file():
    parts = p2.read_text().split()
    if len(parts) == 2 and parts[0] != 'max':
        q, per = int(parts[0]), int(parts[1])
        if q > 0 and per > 0:
            cpus = min(cpus, max(1, q // per))
else:
    q1 = Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')
    p1 = Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
    if q1.is_file() and p1.is_file():
        q, per = int(q1.read_text().strip()), int(p1.read_text().strip())
        if q > 0 and per > 0:
            cpus = min(cpus, max(1, q // per))
print(max(1, cpus))"
  OUTPUT_VARIABLE TSPC_PROCESSORS
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE TSPC_PROCESSORS_RC
)
if(NOT TSPC_PROCESSORS_RC EQUAL 0 OR NOT TSPC_PROCESSORS MATCHES "^[0-9]+$" OR TSPC_PROCESSORS LESS 1)
  message(FATAL_ERROR "failed to determine effective CPU count via Python affinity/cgroup check (rc=${TSPC_PROCESSORS_RC}, out='${TSPC_PROCESSORS}')")
endif()
function(tspc_test)
  cmake_parse_arguments(PARSE_ARGV 0 TEST "" "NAME" "COMMAND")
  add_test(${ARGV})
  set(workers 1)
  foreach(argument IN LISTS ARGV)
    if(argument MATCHES "/tests/[^/]+\\.py$" AND EXISTS "${argument}")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${argument}")
      file(STRINGS "${argument}" pools REGEX "max_workers=[0-9]+|\"--jobs\".*default=[0-9]+")
      foreach(pool IN LISTS pools)
        string(REGEX MATCH "(max_workers|default)=([0-9]+)" _ "${pool}")
        if(CMAKE_MATCH_2 GREATER workers)
          set(workers "${CMAKE_MATCH_2}")
        endif()
      endforeach()
    endif()
  endforeach()
  list(FIND ARGV "--jobs" position)
  if(NOT position EQUAL -1)
    math(EXPR position "${position} + 1")
    list(GET ARGV ${position} workers)
  endif()
  if(workers GREATER TSPC_PROCESSORS)
    set(workers "${TSPC_PROCESSORS}")
  endif()
  set_tests_properties("${TEST_NAME}" PROPERTIES PROCESSORS "${workers}"
    ENVIRONMENT_MODIFICATION "TSPC_GRAPH_JOBS=set:1;TSPC_THREADS=set:1")
endfunction()

  add_llvm_executable(tspc-ir-check test/ir-check.cpp lib/Reference/Evaluator.cpp lib/Reference/Map.cpp lib/Reference/Steps.cpp lib/Reference/Events.cpp
    lib/Reference/Tensor.cpp lib/Reference/Shape.cpp lib/Reference/Regions.cpp lib/Reference/Containers.cpp
    lib/Reference/Serving.cpp lib/Reference/Grouped.cpp lib/Reference/Attention.cpp
    lib/Reference/Torch.cpp lib/Reference/TorchMath.cpp lib/Reference/TorchScalars.cpp
    lib/Reference/Collective.cpp lib/Reference/Stable.cpp lib/Reference/StableRegions.cpp
    lib/Reference/StableGrid.cpp lib/Reference/StableFolds.cpp
    lib/Reference/Numeric.cpp lib/Reference/Transform.cpp lib/Reference/Reduction.cpp
    lib/Reference/Contraction.cpp lib/Reference/Window.cpp
    lib/Reference/Loss.cpp
    lib/Reference/Normalize.cpp
    lib/Reference/Projection.cpp
    lib/Reference/Indexed.cpp
    lib/Reference/Selection.cpp
    lib/Reference/Products.cpp
    lib/Reference/Sampling.cpp
    lib/Reference/Recurrent.cpp
    lib/Reference/DotAttention.cpp
    lib/Reference/Stream.cpp
    lib/Reference/Spectrum.cpp
    lib/Reference/Records.cpp
    lib/Reference/Spatial.cpp
    lib/Reference/Draws.cpp
    lib/Reference/Text.cpp
    lib/Reference/Training.cpp
    lib/Reference/Estimators.cpp lib/Reference/Features.cpp lib/Reference/Predictors.cpp
    lib/Reference/Ranking.cpp lib/Reference/Indexing.cpp lib/Reference/Quantization.cpp)
  llvm_update_compile_flags(tspc-ir-check)
  target_compile_options(tspc-ir-check PRIVATE -fexceptions -ffp-contract=off)
  find_path(FREEIMAGE_INCLUDE_DIR FreeImage.h REQUIRED)
  find_library(FREEIMAGE_LIBRARY freeimage REQUIRED)
  find_path(RE2_INCLUDE_DIR re2/re2.h REQUIRED)
  find_library(RE2_LIBRARY re2 REQUIRED)
  find_package(ICU REQUIRED COMPONENTS uc)
  target_include_directories(tspc-ir-check PRIVATE "${FREEIMAGE_INCLUDE_DIR}" "${RE2_INCLUDE_DIR}")
  # Only the logical observer links the pinned StableHLO interpreter.
  target_link_libraries(tspc-ir-check PRIVATE
    -Wl,--start-group StablehloReferenceOps StablehloReferenceAxes StablehloReferenceElement
    StablehloReferenceScope StablehloReferenceIndex StablehloReferenceValue StablehloReferenceProcess
    StablehloReferenceProcessGrid StablehloReferenceTensor StablehloReferenceToken
    StablehloReferenceErrors StablehloReferenceTypes ${STABLEHLO_LIBS} MLIRFuncTransforms -Wl,--end-group
    TspcFrontend "${FREEIMAGE_LIBRARY}" "${RE2_LIBRARY}" ICU::uc)
  # Pack relative dynamic relocations via RELR on native Linux ASan builds of
  # tspc-ir-check only. Probes run uncached per configure (paired baseline and
  # packed try_run + ELF64-LE DT_RELR/DT_RELRSZ/DT_RELRENT/PT_LOAD check) so
  # stale caches, ignored flags, broken linkers, or Python -O cannot misreport
  # support. Leaves Release, non-Linux, cross-compiles, special sysroots,
  # multi-config generators, OFF, and unsupported linkers/loaders unchanged
  # (no inverse flag).
  option(TSPC_ENABLE_SAN_RELR
    "Enable -Wl,-z,pack-relative-relocs on native Linux ASan tspc-ir-check when supported" ON)
  unset(TSPC_HOST_SUPPORTS_SAN_RELR CACHE)
  unset(TSPC_SAN_RELR_CACHED_SIG CACHE)
  if(TSPC_ENABLE_SAN_RELR AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING
     AND NOT CMAKE_CONFIGURATION_TYPES
     AND NOT CMAKE_SYSROOT AND NOT CMAKE_SYSROOT_COMPILE AND NOT CMAKE_SYSROOT_LINK
     AND NOT CMAKE_FIND_ROOT_PATH)
    set(_tspc_relr_cxx_flags "${CMAKE_CXX_FLAGS}")
    set(_tspc_relr_exe_flags "${CMAKE_EXE_LINKER_FLAGS}")
    if(CMAKE_BUILD_TYPE)
      string(TOUPPER "${CMAKE_BUILD_TYPE}" _tspc_relr_cfg_upper)
      set(_tspc_relr_cxx_flags "${_tspc_relr_cxx_flags} ${CMAKE_CXX_FLAGS_${_tspc_relr_cfg_upper}}")
      set(_tspc_relr_exe_flags "${_tspc_relr_exe_flags} ${CMAKE_EXE_LINKER_FLAGS_${_tspc_relr_cfg_upper}}")
    endif()
    set(_tspc_relr_asan_re "(^|[ \t])-fsanitize=([^ \t]*,)?address(,[^ \t]*)?([ \t]|$)")
    if(_tspc_relr_cxx_flags MATCHES "${_tspc_relr_asan_re}" OR _tspc_relr_exe_flags MATCHES "${_tspc_relr_asan_re}")
      set(_tspc_relr_dir "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/tspc_relr_probe")
      set(_tspc_relr_src "${_tspc_relr_dir}/probe.cpp")
      set(_tspc_relr_bin "${_tspc_relr_dir}/probe_packed.bin")
      file(REMOVE_RECURSE "${_tspc_relr_dir}")
      file(MAKE_DIRECTORY "${_tspc_relr_dir}")
      file(WRITE "${_tspc_relr_src}"
        "static int relr_probe_target = 42;\n"
        "static int *volatile relr_probe_ptr = &relr_probe_target;\n"
        "int main() { return *relr_probe_ptr == 42 ? 0 : 1; }\n")
      set(_tspc_relr_had_try_cfg FALSE)
      if(DEFINED CMAKE_TRY_COMPILE_CONFIGURATION)
        set(_tspc_relr_had_try_cfg TRUE)
        set(_tspc_relr_saved_try_cfg "${CMAKE_TRY_COMPILE_CONFIGURATION}")
      endif()
      if(CMAKE_BUILD_TYPE)
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${CMAKE_BUILD_TYPE}")
      endif()
      # Paired baseline probe (no RELR flag): fail loudly if toolchain/linker/loader is broken.
      try_run(_tspc_relr_base_rc _tspc_relr_base_ok
        "${_tspc_relr_dir}/base"
        "${_tspc_relr_src}"
        NO_CACHE
        CMAKE_FLAGS "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
        LINK_OPTIONS "-pie"
        COMPILE_OUTPUT_VARIABLE _tspc_relr_base_cout
        RUN_OUTPUT_VARIABLE _tspc_relr_base_rout)
      if(NOT _tspc_relr_base_ok OR NOT "${_tspc_relr_base_rc}" STREQUAL "0")
        file(REMOVE_RECURSE "${_tspc_relr_dir}")
        message(FATAL_ERROR
          "tspc-ir-check: RELR baseline probe failed (compiled=${_tspc_relr_base_ok}, run_rc=${_tspc_relr_base_rc}); refusing to mask an invalid toolchain/linker/loader as unsupported RELR\n${_tspc_relr_base_cout}\n${_tspc_relr_base_rout}")
      endif()
      # Paired packed probe: CMAKE_EXE_LINKER_FLAGS is propagated by try_run (do not duplicate).
      try_run(_tspc_relr_pack_rc _tspc_relr_pack_ok
        "${_tspc_relr_dir}/pack"
        "${_tspc_relr_src}"
        NO_CACHE
        CMAKE_FLAGS "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
        LINK_OPTIONS "-pie" "-Wl,-z,pack-relative-relocs"
        COPY_FILE "${_tspc_relr_bin}"
        COMPILE_OUTPUT_VARIABLE _tspc_relr_pack_cout
        RUN_OUTPUT_VARIABLE _tspc_relr_pack_rout)
      if(_tspc_relr_had_try_cfg)
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${_tspc_relr_saved_try_cfg}")
      else()
        unset(CMAKE_TRY_COMPILE_CONFIGURATION)
      endif()
      set(_tspc_relr_enabled FALSE)
      set(_tspc_relr_has_dt "skipped")
      if(_tspc_relr_pack_ok AND "${_tspc_relr_pack_rc}" STREQUAL "0" AND EXISTS "${_tspc_relr_bin}")
        execute_process(
          COMMAND "${Python3_EXECUTABLE}" -B -c
            "import struct, sys
try:
    with open(sys.argv[1], 'rb') as f:
        d = f.read()
except OSError as e:
    sys.stderr.write(str(e) + '\\n')
    sys.exit(2)
if len(d) < 64 or d[:6] != b'\\x7fELF\\x02\\x01' or d[6] != 1:
    sys.stderr.write('not valid elf64-le\\n')
    sys.exit(2)
e_phoff, = struct.unpack_from('<Q', d, 32)
e_phentsize, e_phnum = struct.unpack_from('<HH', d, 54)
if e_phentsize < 56 or e_phnum == 0 or e_phoff + e_phentsize * e_phnum > len(d):
    sys.stderr.write('invalid phdr table\\n')
    sys.exit(2)
loads = []
tags = {}
found_dyn = False
for i in range(e_phnum):
    o = e_phoff + i * e_phentsize
    p_type, = struct.unpack_from('<I', d, o)
    p_off, p_vaddr, _, p_filesz, p_memsz = struct.unpack_from('<QQQQQ', d, o + 8)
    if p_type == 1:
        loads.append((p_vaddr, p_vaddr + p_memsz))
    elif p_type == 2:
        if found_dyn or p_filesz % 16 != 0 or p_off + p_filesz > len(d):
            sys.stderr.write('invalid PT_DYNAMIC\\n')
            sys.exit(2)
        found_dyn = True
        for j in range(0, p_filesz, 16):
            tag, val = struct.unpack_from('<qQ', d, p_off + j)
            if tag == 0:
                break
            tags[tag] = val
if not found_dyn:
    sys.stderr.write('missing PT_DYNAMIC\\n')
    sys.exit(2)
relr, relrsz, relrent = tags.get(36, 0), tags.get(35, 0), tags.get(37, 0)
if relr == 0 and relrsz == 0 and relrent == 0:
    sys.exit(1)
if relr == 0 or relrsz == 0 or relrent != 8 or relrsz % 8 != 0:
    sys.stderr.write(f'malformed DT_RELR: addr={relr} sz={relrsz} ent={relrent}\\n')
    sys.exit(2)
if not any(lo <= relr and relr + relrsz <= hi for lo, hi in loads):
    sys.stderr.write(f'DT_RELR unmapped: addr={relr} sz={relrsz}\\n')
    sys.exit(2)
sys.exit(0)"
            "${_tspc_relr_bin}"
          RESULT_VARIABLE _tspc_relr_has_dt
          ERROR_VARIABLE _tspc_relr_dt_err
          ERROR_STRIP_TRAILING_WHITESPACE)
        if(_tspc_relr_has_dt EQUAL 0)
          set(_tspc_relr_enabled TRUE)
        elseif(NOT _tspc_relr_has_dt EQUAL 1)
          file(REMOVE_RECURSE "${_tspc_relr_dir}")
          message(FATAL_ERROR
            "tspc-ir-check: RELR ELF probe validation failed (rc=${_tspc_relr_has_dt}): ${_tspc_relr_dt_err}")
        endif()
      elseif(_tspc_relr_pack_ok AND "${_tspc_relr_pack_rout}" MATCHES "(AddressSanitizer|LeakSanitizer|runtime error:)")
        file(REMOVE_RECURSE "${_tspc_relr_dir}")
        message(FATAL_ERROR
          "tspc-ir-check: RELR packed probe hit sanitizer error (run_rc=${_tspc_relr_pack_rc})\n${_tspc_relr_pack_rout}")
      endif()
      file(REMOVE_RECURSE "${_tspc_relr_dir}")
      if(_tspc_relr_enabled)
        target_link_options(tspc-ir-check PRIVATE "-Wl,-z,pack-relative-relocs")
        message(STATUS "tspc-ir-check: enabled -Wl,-z,pack-relative-relocs (uncached paired probe, verified DT_RELR/SZ/ENT + PT_LOAD + runtime)")
      else()
        message(STATUS "tspc-ir-check: RELR unsupported or ineffective (compiled=${_tspc_relr_pack_ok}, run_rc=${_tspc_relr_pack_rc}, dt_rc=${_tspc_relr_has_dt}); keeping baseline link flags")
      endif()
    endif()
  endif()
  tspc_test(NAME tspc-source-deviceupattention
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 93 --operators Attention --report "${CMAKE_BINARY_DIR}/source-deviceupattention.json")
  tspc_test(NAME tspc-source-deviceupflex
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upflex.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --report "${CMAKE_BINARY_DIR}/source-deviceupflex.json")
  tspc_test(NAME tspc-source-devicedotattention
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_dotattention.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedotattention.json")
  tspc_test(NAME tspc-source-deviceuprecurrence
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 81 --operators RNN GRU LSTM LinearAttention CausalConvWithState --report "${CMAKE_BINARY_DIR}/source-deviceuprecurrence.json")
  tspc_test(NAME tspc-source-devicerecurrence
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_recurrence.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicerecurrence.json")
  tspc_test(NAME tspc-source-deviceuptransform
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --runtime-axes --count 26 --operators DFT STFT --report "${CMAKE_BINARY_DIR}/source-deviceuptransform.json")
  tspc_test(NAME tspc-source-deviceupxsoftmax
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes attention_3d_causal_bf16 attention_4d_attn_mask_causal_bf16 attention_4d_causal_bf16 attention_4d_causal_padded_kv_bf16 attention_local_window_gqa_rank4_mask flexattention_double_expanded_ver26 --count 18 --faults 1 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxsoftmax.json")
  tspc_test(NAME tspc-source-deviceupxsoftmaxpad
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes attention_4d_padded_kv_bf16 --count 3 --faults 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxsoftmaxpad.json")
  tspc_test(NAME tspc-source-devicetransform
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_transform.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicetransform.json")
  tspc_test(NAME tspc-source-deviceuptfidf
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 21 --operators TfIdfVectorizer --report "${CMAKE_BINARY_DIR}/source-deviceuptfidf.json")
  tspc_test(NAME tspc-source-deviceuptraining
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_uptraining.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --report "${CMAKE_BINARY_DIR}/source-deviceuptraining.json")
  tspc_test(NAME tspc-source-deviceupestimator
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upestimator.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --report "${CMAKE_BINARY_DIR}/source-deviceupestimator.json")
  tspc_test(NAME tspc-source-deviceml
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_ml.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceml.json")
  tspc_test(NAME tspc-source-deviceupxlinearattn
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes linear_attention_explicit_scale linear_attention_fp16 linear_attention_gated_delta --count 18 --faults 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxlinearattn.json")
  tspc_test(NAME tspc-source-deviceupxcrop
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes center_crop_pad_crop_and_pad center_crop_pad_crop_expanded center_crop_pad_pad --count 9 --faults 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxcrop.json")
  tspc_test(NAME tspc-source-deviceupxcropaxes
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes center_crop_pad_crop_axes center_crop_pad_crop_negative_axes --count 9 --faults 1 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxcropaxes.json")
  tspc_test(NAME tspc-source-deviceupxaffine2d
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes affine_grid_2d --count 6 --faults 1 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxaffine2d.json")
  tspc_test(NAME tspc-source-deviceupxaffine3d
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes affine_grid_3d --count 6 --faults 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxaffine3d.json")
  tspc_test(NAME tspc-source-deviceguardedshapes
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_guarded_shapes.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceguardedshapes.json")
  tspc_test(NAME tspc-source-deviceuprandom
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_uprandom.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --report "${CMAKE_BINARY_DIR}/source-deviceuprandom.json")
  tspc_test(NAME tspc-source-devicerandom
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_random.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicerandom.json")
  tspc_test(NAME tspc-source-deviceupcontainers
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upcontainers.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --report "${CMAKE_BINARY_DIR}/source-deviceupcontainers.json")
  tspc_test(NAME tspc-source-devicecontainerinputs
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_container_inputs.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicecontainerinputs.json")
  tspc_test(NAME tspc-source-deviceupstrings
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstrings.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --report "${CMAKE_BINARY_DIR}/source-deviceupstrings.json")
  tspc_test(NAME tspc-source-devicestrings
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_strings.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicestrings.json")
  tspc_test(NAME tspc-source-deviceupimage
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upimage.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 28 --formats bmp pnm tiff png jpeg --report "${CMAKE_BINARY_DIR}/source-deviceupimage.json")
  set_tests_properties(tspc-source-deviceupimage PROPERTIES TIMEOUT 3600)
  tspc_test(NAME tspc-source-deviceimage
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_image_decode.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 24 --report "${CMAKE_BINARY_DIR}/source-deviceimage.json")
  set_tests_properties(tspc-source-deviceimage PROPERTIES TIMEOUT 7200)
  tspc_test(NAME tspc-source-devicefx
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_fx.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicefx.json")
  tspc_test(NAME tspc-source-devicefxcontrol
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_fx_control.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicefxcontrol.json")
  tspc_test(NAME tspc-source-devicehlo
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_hlo.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --source "${STABLEHLO_SRC}"
            --tools "${STABLEHLO_BUILD}/bin" --suite core
            --report "${CMAKE_BINARY_DIR}/source-devicehlo.json")
  tspc_test(NAME tspc-source-devicehloregions
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_hlo.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --source "${STABLEHLO_SRC}"
            --tools "${STABLEHLO_BUILD}/bin" --suite regions
            --report "${CMAKE_BINARY_DIR}/source-devicehloregions.json")
  tspc_test(NAME tspc-source-devicereject
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_reject.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicereject.json")
  tspc_test(NAME tspc-source-devicefeasibilityrecovery
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_feasibility_recovery.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicefeasibilityrecovery.json")
  set_tests_properties(tspc-source-devicefeasibilityrecovery PROPERTIES TIMEOUT 1200)
  tspc_test(NAME tspc-source-deviceupcontout
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upcontout.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 6 --count 33 --report "${CMAKE_BINARY_DIR}/source-deviceupcontout.json")
  tspc_test(NAME tspc-source-deviceupunpool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upxrest.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 4 --operators MaxUnpool --count 6 --report "${CMAKE_BINARY_DIR}/source-deviceupunpool.json")
  tspc_test(NAME tspc-source-deviceupelem1
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --count 296 --operators Abs Add And BitShift BitwiseAnd BitwiseNot BitwiseOr BitwiseXor Ceil Clip Constant Div Equal Floor Greater GreaterOrEqual HardSwish --report "${CMAKE_BINARY_DIR}/source-deviceupelem1.json")
  tspc_test(NAME tspc-source-deviceupelem2
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --count 308 --operators IsInf IsNaN Less LessOrEqual Max Min Mish Mul Neg Not Or Reciprocal Relu Round Softsign Sqrt Sub Sum Where Xor --report "${CMAKE_BINARY_DIR}/source-deviceupelem2.json")
  tspc_test(NAME tspc-source-deviceuppool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --worker-gib 12 --count 131 --operators AveragePool LpPool MaxPool --report "${CMAKE_BINARY_DIR}/source-deviceuppool.json")
  tspc_test(NAME tspc-source-deviceupmat
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --count 234 --operators ArgMax ArgMin EyeLike Gemm Hardmax MatMul Trilu --report "${CMAKE_BINARY_DIR}/source-deviceupmat.json")
  tspc_test(NAME tspc-source-deviceupview
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --count 123 --operators Concat Flatten Shape Size Transpose --report "${CMAKE_BINARY_DIR}/source-deviceupview.json")
  tspc_test(NAME tspc-source-deviceupdyno
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --count 68 --operators ConstantOfShape Range Reshape TopK --status [=[{"success":0,"invalid_shape":2}]=] --report "${CMAKE_BINARY_DIR}/source-deviceupdyno.json")
  tspc_test(NAME tspc-source-deviceupgather
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --count 74 --operators Gather GatherElements GatherND Scatter ScatterElements ScatterND --status [=[{"success":0,"index_out_of_range":1}]=] --report "${CMAKE_BINARY_DIR}/source-deviceupgather.json")
  tspc_test(NAME tspc-source-deviceupscan
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 4 --count 10 --operators Scan --report "${CMAKE_BINARY_DIR}/source-deviceupscan.json")
  tspc_test(NAME tspc-source-deviceupmisc
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upxrest.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 4 --operators Identity Loop --count 10 --report "${CMAKE_BINARY_DIR}/source-deviceupmisc.json")
  tspc_test(NAME tspc-source-deviceupxclean
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes celu clip dynamicquantizelinear elu gelu greater hardsigmoid hardswish leakyrelu less logsoftmax mish mvn prelu relu selu shrink softmax softplus softsign swiglu swish thresholdedrelu --count 250 --report "${CMAKE_BINARY_DIR}/source-deviceupxclean.json")
  tspc_test(NAME tspc-source-deviceupxshape
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes depthtospace group rms spacetodepth --count 81 --faults 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxshape.json")
  tspc_test(NAME tspc-source-deviceupxnll
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes nllloss --count 54 --faults 1 --report "${CMAKE_BINARY_DIR}/source-deviceupxnll.json")
  tspc_test(NAME tspc-source-deviceupxsce1
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes sce --shard 0/4 --count 26 --faults 1 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxsce1.json")
  tspc_test(NAME tspc-source-deviceupxsce2
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes sce --shard 1/4 --count 26 --faults 1 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxsce2.json")
  tspc_test(NAME tspc-source-deviceupxsce3
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes sce --shard 2/4 --count 25 --faults 1 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxsce3.json")
  tspc_test(NAME tspc-source-deviceupxsce4
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes sce --shard 3/4 --count 25 --faults 1 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxsce4.json")
  set_tests_properties(tspc-source-deviceuppool tspc-source-deviceupxsce1 tspc-source-deviceupxsce2 tspc-source-deviceupxsce3 tspc-source-deviceupxsce4 PROPERTIES TIMEOUT 3600)
  tspc_test(NAME tspc-source-deviceupxreduce
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upxrest.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --prefixes reduce_ --count 123 --report "${CMAKE_BINARY_DIR}/source-deviceupxreduce.json")
  tspc_test(NAME tspc-source-deviceupxflex
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upxrest.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --prefixes flexattention_ --exclude-prefixes flexattention_double_expanded_ver26 --count 30 --report "${CMAKE_BINARY_DIR}/source-deviceupxflex.json")
  tspc_test(NAME tspc-source-deviceupxseq
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upxrest.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --prefixes causal_ linear_ rotary_ --exclude-prefixes linear_attention_explicit_scale linear_attention_fp16 linear_attention_gated_delta --count 87 --report "${CMAKE_BINARY_DIR}/source-deviceupxseq.json")
  tspc_test(NAME tspc-source-deviceupxattn1
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upxrest.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --prefixes attention_ --exclude-prefixes attention_3d_causal_bf16 attention_4d_attn_mask_causal_bf16 attention_4d_causal_bf16 attention_4d_causal_padded_kv_bf16 attention_local_window_gqa_rank4_mask attention_4d_padded_kv_bf16 --shard 0/3 --count 87 --report "${CMAKE_BINARY_DIR}/source-deviceupxattn1.json")
  tspc_test(NAME tspc-source-deviceupxattn2
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upxrest.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --prefixes attention_ --exclude-prefixes attention_3d_causal_bf16 attention_4d_attn_mask_causal_bf16 attention_4d_causal_bf16 attention_4d_causal_padded_kv_bf16 attention_local_window_gqa_rank4_mask attention_4d_padded_kv_bf16 --shard 1/3 --count 87 --report "${CMAKE_BINARY_DIR}/source-deviceupxattn2.json")
  tspc_test(NAME tspc-source-deviceupxattn3
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upxrest.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 8 --prefixes attention_ --exclude-prefixes attention_3d_causal_bf16 attention_4d_attn_mask_causal_bf16 attention_4d_causal_bf16 attention_4d_causal_padded_kv_bf16 attention_local_window_gqa_rank4_mask attention_4d_padded_kv_bf16 --shard 2/3 --count 87 --report "${CMAKE_BINARY_DIR}/source-deviceupxattn3.json")
  tspc_test(NAME tspc-source-deviceupclosure
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upclosure.py"
            --cmake "${PROJECT_SOURCE_DIR}/CMakeLists.txt"
            --ctest-file "${CMAKE_BINARY_DIR}/CTestTestfile.cmake"
            --report "${CMAKE_BINARY_DIR}/source-deviceupclosure.json")
  tspc_test(NAME tspc-source-devicespatial
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_spatial.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicespatial.json")
  tspc_test(NAME tspc-source-deviceupdeform
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 8 --operators DeformConv --report "${CMAKE_BINARY_DIR}/source-deviceupdeform.json")
  tspc_test(NAME tspc-source-deviceuproialign
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 9 --operators RoiAlign --status [=[{"success":0,"index_out_of_range":1}]=] --report "${CMAKE_BINARY_DIR}/source-deviceuproialign.json")
  tspc_test(NAME tspc-source-deviceupcol2im
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 15 --operators Col2Im --status [=[{"success":0,"invalid_shape":2}]=] --report "${CMAKE_BINARY_DIR}/source-deviceupcol2im.json")
  tspc_test(NAME tspc-source-devicecontroledges
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_control_edges.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicecontroledges.json")
  tspc_test(NAME tspc-source-deviceunpool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_unpool.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceunpool.json")
  tspc_test(NAME tspc-source-deviceupnonzero
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 3 --operators NonZero --status [=[{"success":0,"index_out_of_range":1,"invalid_shape":2}]=] --report "${CMAKE_BINARY_DIR}/source-deviceupnonzero.json")
  tspc_test(NAME tspc-source-deviceuptensorscatter
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 3 --operators TensorScatter --status [=[{"success":0,"index_out_of_range":1}]=] --report "${CMAKE_BINARY_DIR}/source-deviceuptensorscatter.json")
  tspc_test(NAME tspc-source-devicedet
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_det.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedet.json")
  tspc_test(NAME tspc-source-deviceupdet
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 6 --operators Det --report "${CMAKE_BINARY_DIR}/source-deviceupdet.json")
  tspc_test(NAME tspc-source-deviceoverlap
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_overlap.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceoverlap.json")
  tspc_test(NAME tspc-source-devicefiltering
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_filtering.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicefiltering.json")
  tspc_test(NAME tspc-source-deviceupnms
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 30 --operators NonMaxSuppression --status [=[{"success":0,"invalid_shape":2}]=] --report "${CMAKE_BINARY_DIR}/source-deviceupnms.json")
  tspc_test(NAME tspc-source-deviceupunique
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_unique.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceupunique.json")
  tspc_test(NAME tspc-source-deviceupcompress
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 13 --operators Compress --status [=[{"success":0,"invalid_shape":2}]=] --report "${CMAKE_BINARY_DIR}/source-deviceupcompress.json")
  tspc_test(NAME tspc-source-devicescanlimits
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_scanlimits.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicescanlimits.json")
  tspc_test(NAME tspc-source-deviceupxrange
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes range_ --count 12 --faults 2 3 --report "${CMAKE_BINARY_DIR}/source-deviceupxrange.json")
  tspc_test(NAME tspc-source-deviceupxwindows
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes blackmanwindow hammingwindow hannwindow --count 18 --faults 2 3 --report "${CMAKE_BINARY_DIR}/source-deviceupxwindows.json")
  tspc_test(NAME tspc-source-devicereversebounds
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_reversebounds.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicereversebounds.json")
  tspc_test(NAME tspc-source-deviceupxlayer
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_expansions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --prefixes layer_normalization --count 76 --faults 2 --report "${CMAKE_BINARY_DIR}/source-deviceupxlayer.json")
  tspc_test(NAME tspc-source-deviceunaryshape
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_unaryshape.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceunaryshape.json")
  tspc_test(NAME tspc-source-deviceshapearithmetic
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_shapearithmetic.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceshapearithmetic.json")
  tspc_test(NAME tspc-source-deviceroots
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_roots.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceroots.json")
  tspc_test(NAME tspc-source-devicemel
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_mel.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicemel.json")
  tspc_test(NAME tspc-source-devicegenerators
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_generators.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicegenerators.json")
  tspc_test(NAME tspc-source-deviceupmel
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 3 --operators MelWeightMatrix --status [=[{"success":0,"invalid_shape":2}]=] --report "${CMAKE_BINARY_DIR}/source-deviceupmel.json")
  tspc_test(NAME tspc-source-deviceupaffine
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 8 --operators AffineGrid --status [=[{"success":0,"invalid_shape":2}]=] --report "${CMAKE_BINARY_DIR}/source-deviceupaffine.json")
  tspc_test(NAME tspc-source-deviceupwindows
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 18 --operators BlackmanWindow HammingWindow HannWindow --status [=[{"success":0,"invalid_shape":2}]=] --report "${CMAKE_BINARY_DIR}/source-deviceupwindows.json")
  tspc_test(NAME tspc-source-deviceuphot
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 16 --operators OneHot --status [=[{"success":0,"invalid_shape":2}]=] --report "${CMAKE_BINARY_DIR}/source-deviceuphot.json")
  tspc_test(NAME tspc-source-devicepower
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_power.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicepower.json")
  tspc_test(NAME tspc-source-devicedoublecast
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_doublecast.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedoublecast.json")
  tspc_test(NAME tspc-source-deviceremainder
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_remainder.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceremainder.json")
  tspc_test(NAME tspc-source-deviceuppower
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 36 --operators Pow --report "${CMAKE_BINARY_DIR}/source-deviceuppower.json")
  tspc_test(NAME tspc-source-deviceupremainder
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 57 --operators Mod --report "${CMAKE_BINARY_DIR}/source-deviceupremainder.json")
  tspc_test(NAME tspc-source-deviceupgaussian
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 8 --operators Erf Celu --report "${CMAKE_BINARY_DIR}/source-deviceupgaussian.json")
  tspc_test(NAME tspc-source-devicedoublecontract
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_doublecontract.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedoublecontract.json")
  tspc_test(NAME tspc-source-deviceupeinsum
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 21 --operators Einsum --report "${CMAKE_BINARY_DIR}/source-deviceupeinsum.json")
  tspc_test(NAME tspc-source-deviceintmat
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_intmat.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceintmat.json")
  tspc_test(NAME tspc-source-deviceupintmat
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 23 --operators QLinearMatMul MatMulInteger --report "${CMAKE_BINARY_DIR}/source-deviceupintmat.json")
  tspc_test(NAME tspc-source-devicepairing
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_pairing.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicepairing.json")
  tspc_test(NAME tspc-source-deviceuppositions
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_positions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceuppositions.json")
  tspc_test(NAME tspc-source-deviceupgates
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 4 --operators Swish SwiGLU --report "${CMAKE_BINARY_DIR}/source-deviceupgates.json")
  tspc_test(NAME tspc-source-losscost
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_loss_cost.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-losscost.json")
  tspc_test(NAME tspc-source-devicesamplewords
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_samplewords.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicesamplewords.json")
  tspc_test(NAME tspc-source-deviceresize
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_resize.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceresize.json")
  tspc_test(NAME tspc-source-deviceupresize
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --runtime-axes --count 118 --operators Resize Upsample --report "${CMAKE_BINARY_DIR}/source-deviceupresize.json")
  tspc_test(NAME tspc-source-devicegrid
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_grid.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicegrid.json")
  tspc_test(NAME tspc-source-devicejoinbounds
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_joinbounds.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicejoinbounds.json")
  tspc_test(NAME tspc-source-deviceupgrid
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 54 --operators GridSample --report "${CMAKE_BINARY_DIR}/source-deviceupgrid.json")
  tspc_test(NAME tspc-source-devicefoldflow
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_foldflow.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicefoldflow.json")
  tspc_test(NAME tspc-source-devicedoublefold
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_doublefold.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedoublefold.json")
  tspc_test(NAME tspc-source-devicedoublemath
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_doublemath.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedoublemath.json")
  tspc_test(NAME tspc-source-devicelogfold
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_logfold.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicelogfold.json")
  tspc_test(NAME tspc-source-deviceuplse
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --runtime-axes --count 27 --operators ReduceLogSumExp --report "${CMAKE_BINARY_DIR}/source-deviceuplse.json")
  tspc_test(NAME tspc-source-devicecount
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_count.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicecount.json")
  tspc_test(NAME tspc-source-devicepredicates
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_predicates.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicepredicates.json")
  tspc_test(NAME tspc-source-deviceangles
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_angles.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceangles.json")
  tspc_test(NAME tspc-source-deviceuptrig
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 66 --operators Acos Acosh Asin Asinh Atan Atanh Cos Cosh Sin Sinh Tan --report "${CMAKE_BINARY_DIR}/source-deviceuptrig.json")
  tspc_test(NAME tspc-source-devicebanks
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_banks.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicebanks.json")
  tspc_test(NAME tspc-source-deviceuploss
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 5 --count 156 --operators NegativeLogLikelihoodLoss SoftmaxCrossEntropyLoss --status [=[{"success":0,"index_out_of_range":1}]=] --report "${CMAKE_BINARY_DIR}/source-deviceuploss.json")
  tspc_test(NAME tspc-source-deviceloss
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_loss.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceloss.json")
  tspc_test(NAME tspc-source-devicestats
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_stats.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicestats.json")
  tspc_test(NAME tspc-source-deviceupnorm
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 123 --operators LayerNormalization BatchNormalization GroupNormalization InstanceNormalization LpNormalization LRN MeanVarianceNormalization RMSNormalization --report "${CMAKE_BINARY_DIR}/source-deviceupnorm.json")
  tspc_test(NAME tspc-source-devicecodepath
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_codepath.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicecodepath.json")
  tspc_test(NAME tspc-source-deviceupquant
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 61 --operators QuantizeLinear DequantizeLinear DynamicQuantizeLinear --report "${CMAKE_BINARY_DIR}/source-deviceupquant.json")
  tspc_test(NAME tspc-source-pagerscaling
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_pager_scaling.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-pagerscaling.json")
  tspc_test(NAME tspc-source-devicecompact
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_compact.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicecompact.json")
  tspc_test(NAME tspc-source-narrowbinding
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_narrow_binding.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-narrowbinding.json")
  tspc_test(NAME tspc-source-deviceupcasts
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 314 --operators Cast CastLike --report "${CMAKE_BINARY_DIR}/source-deviceupcasts.json")
  tspc_test(NAME tspc-source-devicedynamicviews
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_dynamic_views.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedynamicviews.json")
  tspc_test(NAME tspc-source-devicelivestride
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_live_stride.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicelivestride.json")
  tspc_test(NAME tspc-source-devicebffold
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_bfloat_folds.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicebffold.json")
  tspc_test(NAME tspc-source-devicebfloat
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_bfloat.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicebfloat.json")
  tspc_test(NAME tspc-source-bfloatbinding
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_bfloat_binding.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-bfloatbinding.json")
  tspc_test(NAME tspc-source-deviceupstrides
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --runtime-axes --count 49 --operators Slice Pad ReverseSequence --report "${CMAKE_BINARY_DIR}/source-deviceupstrides.json")
  tspc_test(NAME tspc-source-deviceviewguards
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_view_guards.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceviewguards.json")
  tspc_test(NAME tspc-source-deviceuprepeat
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --runtime-axes --count 30 --operators CenterCropPad Expand Tile --report "${CMAKE_BINARY_DIR}/source-deviceuprepeat.json")
  tspc_test(NAME tspc-source-deviceupunits
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --runtime-axes --count 69 --operators Squeeze Unsqueeze Split --report "${CMAKE_BINARY_DIR}/source-deviceupunits.json")
  tspc_test(NAME tspc-source-deviceupblocks
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 24 --operators BitCast DepthToSpace SpaceToDepth --report "${CMAKE_BINARY_DIR}/source-deviceupblocks.json")
  tspc_test(NAME tspc-source-extentvalues
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_extent_values.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-extentvalues.json")
  tspc_test(NAME tspc-source-devicemetadata
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_metadata.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicemetadata.json")
  tspc_test(NAME tspc-source-devicepoolnd
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_pools_nd.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicepoolnd.json")
  tspc_test(NAME tspc-source-deviceupconv
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --jobs 12 --count 72 --operators Conv ConvTranspose ConvInteger QLinearConv GlobalAveragePool GlobalMaxPool --report "${CMAKE_BINARY_DIR}/source-deviceupconv.json")
  tspc_test(NAME tspc-source-devicesoftmax
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_softmax.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicesoftmax.json")
  tspc_test(NAME tspc-source-deviceupprob
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --count 42 --operators Softmax LogSoftmax --report "${CMAKE_BINARY_DIR}/source-deviceupprob.json")
  tspc_test(NAME tspc-source-devicefixedsplat
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_fixed_splat.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicefixedsplat.json")
  tspc_test(NAME tspc-source-devicesplat
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_splat.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicesplat.json")
  tspc_test(NAME tspc-source-devicediagonals
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_diagonals.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicediagonals.json")
  tspc_test(NAME tspc-source-deviceindices
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_indices.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceindices.json")
  tspc_test(NAME tspc-source-deviceaxis
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_axis.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceaxis.json")
  tspc_test(NAME tspc-source-deviceupfold
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --runtime-axes --jobs 12 --count 279 --operators ReduceL1 ReduceL2 ReduceSum ReduceSumSquare ReduceLogSum ReduceMax ReduceMin ReduceMean ReduceProd CumSum CumProd --report "${CMAKE_BINARY_DIR}/source-deviceupfold.json")
  tspc_test(NAME tspc-source-devicedoubleproduct
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_double_product.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedoubleproduct.json")
  tspc_test(NAME tspc-source-deviceactivations
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_upstream.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --count 107 --operators Exp Log Tanh Sigmoid LeakyRelu Elu HardSigmoid ThresholdedRelu Softplus Selu Shrink PRelu Sign Gelu Mean --report "${CMAKE_BINARY_DIR}/source-deviceactivations.json")
  tspc_test(NAME tspc-source-devicequotients
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_quotients.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicequotients.json")
  tspc_test(NAME tspc-source-devicenan
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_nan.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicenan.json")
  tspc_test(NAME tspc-source-devicesqrt
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_square_root.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicesqrt.json")
  tspc_test(NAME tspc-source-devicecontainers
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_containers.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicecontainers.json")
  tspc_test(NAME tspc-source-deviceconstants
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_constants.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceconstants.json")
  tspc_test(NAME tspc-source-deviceunpack
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_unpack.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceunpack.json")
  tspc_test(NAME tspc-source-deviceattention
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_attention.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceattention.json")
  tspc_test(NAME tspc-source-deviceexperts
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_experts.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceexperts.json")
  tspc_test(NAME tspc-source-devicequantcodes
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_quantcodes.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicequantcodes.json")
  tspc_test(NAME tspc-source-devicequantized
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_quantized.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicequantized.json")
  tspc_test(NAME tspc-source-deviceserving
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_serving.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceserving.json")
  tspc_test(NAME tspc-source-devicepools
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_pools.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicepools.json")
  tspc_test(NAME tspc-source-devicealiases
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_aliases.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicealiases.json")
  tspc_test(NAME tspc-source-devicestateimages
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_state_images.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicestateimages.json")
  tspc_test(NAME tspc-source-devicestate
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_state.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicestate.json")
  tspc_test(NAME tspc-source-deviceregions
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_regions.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceregions.json")
  tspc_test(NAME tspc-source-deviceboundmap
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_boundmap.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceboundmap.json")
  tspc_test(NAME tspc-source-devicecapacity
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_capacity.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-devicecapacity.json")
  tspc_test(NAME tspc-source-devicerange
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_range.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicerange.json")
  tspc_test(NAME tspc-source-devicefixedrange
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_fixedrange.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicefixedrange.json")
  tspc_test(NAME tspc-source-devicedouble
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_double.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedouble.json")
  tspc_test(NAME tspc-source-devicewidecast
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_widecast.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicewidecast.json")
  tspc_test(NAME tspc-source-devicebits
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_bits.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicebits.json")
  tspc_test(NAME tspc-source-devicerounding
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_rounding.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicerounding.json")
  tspc_test(NAME tspc-source-devicedivision
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_division.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedivision.json")
  tspc_test(NAME tspc-source-devicedynamicmap
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_dynamicmap.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedynamicmap.json")
  tspc_test(NAME tspc-source-devicerankwords
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_rankwords.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicerankwords.json")
  tspc_test(NAME tspc-source-deviceranking
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_ranking.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceranking.json")
  tspc_test(NAME tspc-source-deviceresidency
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_residency.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-deviceresidency.json")
  tspc_test(NAME tspc-source-devicesegments
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_segments.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicesegments.json")
  tspc_test(NAME tspc-source-devicenarrow
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_narrow.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicenarrow.json")
  tspc_test(NAME tspc-source-devicecasts
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_casts.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicecasts.json")
  tspc_test(NAME tspc-source-devicefold
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_fold.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicefold.json")
  tspc_test(NAME tspc-source-devicecontract
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_contract.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicecontract.json")
  tspc_test(NAME tspc-source-devicehomes
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_homes.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicehomes.json")
  tspc_test(NAME tspc-source-devicestrides
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_strides.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicestrides.json")
  tspc_test(NAME tspc-source-devicereuse
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_reuse.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicereuse.json")
  tspc_test(NAME tspc-source-deviceorder
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_order.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceorder.json")
  tspc_test(NAME tspc-source-deviceboundaries
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_boundaries.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceboundaries.json")
  tspc_test(NAME tspc-source-devicereindex
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_reindex.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicereindex.json")
  tspc_test(NAME tspc-source-devicefetchslots
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_fetch_slots.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicefetchslots.json")
  tspc_test(NAME tspc-source-deviceextents
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_extents.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceextents.json")
  tspc_test(NAME tspc-source-devicepages
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_paging.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicepages.json")
  tspc_test(NAME tspc-source-devicereshape
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_reshape.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicereshape.json")
  tspc_test(NAME tspc-source-devicegather
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_gather.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicegather.json")
  tspc_test(NAME tspc-source-devicewords
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_bindings.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicewords.json")
  tspc_test(NAME tspc-source-devicedriver
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_driver.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-devicedriver.json")
  tspc_test(NAME tspc-source-deviceproject
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_projection.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-deviceproject.json")
  tspc_test(NAME tspc-source-devicemap
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicemap.json")
  tspc_test(NAME tspc-source-probabilities
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_pair_probabilities.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-probabilities.json")
  tspc_test(NAME tspc-source-predictors
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_predictors.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-predictors.json")
  tspc_test(NAME tspc-source-features
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_feature_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-features.json")
  tspc_test(NAME tspc-source-roiwindow
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_roi_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-roiwindow.json")
  tspc_test(NAME tspc-source-servingstages
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_serving_stages.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-servingstages.json")
  tspc_test(NAME tspc-source-hloexternal
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stable_external.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --source "${STABLEHLO_SRC}" --tools "${STABLEHLO_BUILD}/bin" --report "${CMAKE_BINARY_DIR}/source-hloexternal.json")
  tspc_test(NAME tspc-source-hlofolds
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stable_folds.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-hlofolds.json")
  tspc_test(NAME tspc-source-hologrids
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stable_grid_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --source "${STABLEHLO_SRC}" --tools "${STABLEHLO_BUILD}/bin" --report "${CMAKE_BINARY_DIR}/source-hologrids.json")
  tspc_test(NAME tspc-source-hlonested
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stable_nested_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-hlonested.json")
  tspc_test(NAME tspc-source-hlocases
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stable_fixture_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --source "${STABLEHLO_SRC}" --tools "${STABLEHLO_BUILD}/bin" --report "${CMAKE_BINARY_DIR}/source-hlocases.json")
  tspc_test(NAME tspc-source-fxout
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_export_out_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-fxout.json")
  tspc_test(NAME tspc-source-hloquant
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stable_quant_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --source "${STABLEHLO_SRC}" --tools "${STABLEHLO_BUILD}/bin" --report "${CMAKE_BINARY_DIR}/source-hloquant.json")
  tspc_test(NAME tspc-source-hlodecomp
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stable_decomposition_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-hlodecomp.json")
  tspc_test(NAME tspc-source-hlofixtures
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stable_fixture_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --source "${STABLEHLO_SRC}" --tools "${STABLEHLO_BUILD}/bin" --report "${CMAKE_BINARY_DIR}/source-hlofixtures.json")
  tspc_test(NAME tspc-source-fxsymbol
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_export_symbolic_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-fxsymbol.json")
  tspc_test(NAME tspc-source-fxgraphs
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_export_graph_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-fxgraphs.json")
  tspc_test(NAME tspc-source-fxrepro
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_export_fixture_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-fxrepro.json")
  tspc_test(NAME tspc-source-fxlists
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_fx_lists_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-fxlists.json")
  tspc_test(NAME tspc-source-fxcompare
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_fx_comparison_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-fxcompare.json")
  tspc_test(NAME tspc-source-numberuses
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_export_number_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-numberuses.json")
  tspc_test(NAME tspc-source-exportfloatlists
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_export_float_lists.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-exportfloatlists.json")
  tspc_test(NAME tspc-source-exportnumbers
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_export_numbers.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-exportnumbers.json")
  tspc_test(NAME tspc-source-fxsteps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_fx_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-fxsteps.json")
  tspc_test(NAME tspc-source-modcompare
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_modifier_comparison.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-modcompare.json")
  tspc_test(NAME tspc-source-modifiers
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_modifier_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-modifiers.json")
  tspc_test(NAME tspc-source-registeredsteps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_registered_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-registeredsteps.json")
  tspc_test(NAME tspc-source-estimators
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_estimator_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-estimators.json")
  tspc_test(NAME tspc-source-textedges
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_text_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-textedges.json")
  tspc_test(NAME tspc-source-recordcodec
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_string_codec.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-recordcodec.json")
  tspc_test(NAME tspc-source-stablerandom
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stable_random_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-stablerandom.json")
  tspc_test(NAME tspc-source-randomsteps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_random_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-randomsteps.json")
  tspc_test(NAME tspc-source-expandedsteps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_expanded_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-expandedsteps.json")
  tspc_test(NAME tspc-source-halfexp
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_half_exp_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-halfexp.json")
  tspc_test(NAME tspc-source-expansioncompare
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_expansion_comparison_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-expansioncompare.json")
  tspc_test(NAME tspc-source-expandedoracle
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_expanded_oracle_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-expandedoracle.json")
  tspc_test(NAME tspc-source-numericnodes
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_upstream_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-numericnodes.json")
  tspc_test(NAME tspc-source-eventsteps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_event_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-eventsteps.json")
  tspc_test(NAME tspc-source-frameworksteps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_framework_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-frameworksteps.json")
  tspc_test(NAME tspc-source-rangesteps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_range_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-rangesteps.json")
  tspc_test(NAME tspc-source-scalarsteps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_scalar_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-scalarsteps.json")
  tspc_test(NAME tspc-source-tensorsteps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_tensor_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-tensorsteps.json")
  tspc_test(NAME tspc-source-mapped
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_mapped_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-mapped.json")
  tspc_test(NAME tspc-source-structureguide
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_structure_guide.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-structureguide.json")
  tspc_test(NAME tspc-source-routeinventory
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_lowering_inventory.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-routeinventory.json")
  tspc_test(NAME tspc-source-fxcoverage
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_export_coverage.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-fxcoverage.json")
  tspc_test(NAME tspc-source-helperedges
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_helper_edges.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --binder "$<TARGET_FILE:tspc-bindings-check>" --report "${CMAKE_BINARY_DIR}/source-helperedges.json")
  tspc_test(NAME tspc-source-effects
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_structured_effects.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-effects.json")
  tspc_test(NAME tspc-source-portclosure
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_port_closure.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --binder "$<TARGET_FILE:tspc-bindings-check>" --report "${CMAKE_BINARY_DIR}/source-portclosure.json")
  tspc_test(NAME tspc-source-helperclosure
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_helper_closure.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-helperclosure.json")
  tspc_test(NAME tspc-source-frameworks
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_structured_dialects.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-frameworks.json")
  tspc_test(NAME tspc-source-structuredpopulation
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_structured_population.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-structuredpopulation.json")
  tspc_test(NAME tspc-source-tensorir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_tensor_legalization.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-tensorir.json")
  tspc_test(NAME tspc-source-scalar
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_scalar_legalization.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-scalar.json")
  tspc_test(NAME tspc-source-maps
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_map_legalization.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-maps.json")
  tspc_test(NAME tspc-source-aliasir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_alias_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-aliasir.json")
  tspc_test(NAME tspc-source-projectionir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_projection_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-projectionir.json")
  tspc_test(NAME tspc-source-dialectshapes
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_shape_dialects.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-dialectshapes.json")
  tspc_test(NAME tspc-source-indirect
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_indirect_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-indirect.json")
  tspc_test(NAME tspc-source-historicalir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_operator_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-historicalir.json")
  tspc_test(NAME tspc-source-servingir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_serving_semantics.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-servingir.json")
  tspc_test(NAME tspc-source-containers
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_container_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-containers.json")
  tspc_test(NAME tspc-source-controlir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_dialect_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-controlir.json")
  tspc_test(NAME tspc-source-collectiveir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_collective_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-collectiveir.json")
  tspc_test(NAME tspc-source-constraints
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_constraint_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-constraints.json")
  tspc_test(NAME tspc-source-sempop
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_semantic_population.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-sempop.json")
  tspc_test(NAME tspc-source-stateir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_state_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-stateir.json")
  tspc_test(NAME tspc-source-precision
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_precision_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-precision.json")
  tspc_test(NAME tspc-source-sensitivity
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_sensitivity_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-sensitivity.json")
  tspc_test(NAME tspc-source-regions
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_region_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-regions.json")
  tspc_test(NAME tspc-source-regionfacts
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_region_facts.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-regionfacts.json")
  tspc_test(NAME tspc-source-dynamicir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_dynamic_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-dynamicir.json")
  tspc_test(NAME tspc-source-gatherir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_index_execution.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-gatherir.json")
  tspc_test(NAME tspc-source-ranking
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_ranking_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --evaluator "$<TARGET_FILE:tspc-ir-check>" --report "${CMAKE_BINARY_DIR}/source-ranking.json")
  tspc_test(NAME tspc-source-intervals
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_value_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-intervals.json")
  tspc_test(NAME tspc-source-symbols
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_symbol_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-symbols.json")
  tspc_test(NAME tspc-source-shapes
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_shape_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-shapes.json")
  tspc_test(NAME tspc-source-occurrence
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_observation_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --report "${CMAKE_BINARY_DIR}/source-occurrence.json")
  tspc_test(NAME tspc-source-sourceinventory
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_source_inventory.py"
            --driver "$<TARGET_FILE:tspc-import>" --report "${CMAKE_BINARY_DIR}/source-inventory.json")
  tspc_test(NAME tspc-source-collective
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_collective_source_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-collective.json")
  tspc_test(NAME tspc-source-pins
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_pins_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --report "${CMAKE_BINARY_DIR}/source-pins.json")
  tspc_test(NAME tspc-source-closure
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_closure_check.py"
            --report "${CMAKE_BINARY_DIR}/source-closure.json")
  tspc_test(NAME tspc-source-adapter
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_adapter_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-adapter.json")
  set_tests_properties(tspc-source-adapter PROPERTIES ENVIRONMENT "TSPC_IMPORT=$<TARGET_FILE:tspc-import>")
  tspc_test(NAME tspc-source-export
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_export_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-export.json")
  tspc_test(NAME tspc-source-torch
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_torch_schema_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --report "${CMAKE_BINARY_DIR}/source-torch.json")
  tspc_test(NAME tspc-source-composites
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_composite_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-composites.json")
  tspc_test(NAME tspc-source-stablehlo
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_stablehlo_import_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-stablehlo.json")
  set_tests_properties(tspc-source-stablehlo tspc-source-composites tspc-source-sourceinventory PROPERTIES
    ENVIRONMENT_MODIFICATION "PYTHONPATH=path_list_prepend:${STABLEHLO_BUILD}/python_packages/stablehlo")
  add_llvm_executable(tspc-bindings-check test/source-bindings.cpp)
  llvm_update_compile_flags(tspc-bindings-check)
  target_compile_options(tspc-bindings-check PRIVATE -fexceptions)
  target_link_libraries(tspc-bindings-check PRIVATE TspcFrontend)
  tspc_test(NAME tspc-source-formals
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_formal_check.py"
            --binder "$<TARGET_FILE:tspc-bindings-check>" --report "${CMAKE_BINARY_DIR}/source-formals.json")
  add_llvm_executable(tspc-domain-check test/domain-check.cpp)
  llvm_update_compile_flags(tspc-domain-check)
  target_compile_options(tspc-domain-check PRIVATE -fexceptions)
  target_link_libraries(tspc-domain-check PRIVATE TspcFrontend)
  tspc_test(NAME tspc-domain-check
    COMMAND "$<TARGET_FILE:tspc-domain-check>")
  add_llvm_executable(tspc-storage-check test/source-storage.cpp)
  llvm_update_compile_flags(tspc-storage-check)
  target_link_libraries(tspc-storage-check PRIVATE TspcFrontend)
  tspc_test(NAME tspc-source-access
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_external_access_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --reader "$<TARGET_FILE:tspc-storage-check>" --report "${CMAKE_BINARY_DIR}/source-access.json")
  tspc_test(NAME tspc-source-external
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_external_source_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --report "${CMAKE_BINARY_DIR}/source-external.json")
  tspc_test(NAME tspc-source-bindings
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_onnx_binding_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-bindings.json")
  tspc_test(NAME tspc-source-composition
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_onnx_composition_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --report "${CMAKE_BINARY_DIR}/source-composition.json")
  tspc_test(NAME tspc-source-population
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_onnx_population.py"
            --driver "$<TARGET_FILE:tspc-import>" --report "${CMAKE_BINARY_DIR}/source-population.json" --jobs 8)
  tspc_test(NAME tspc-source-onnx
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_onnx_import_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --report "${CMAKE_BINARY_DIR}/source-onnx-observations.json")
  tspc_test(NAME tspc-source-schemas
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_schema_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --report "${CMAKE_BINARY_DIR}/source-schema-observations.json")
  find_program(TSPC_FILECHECK FileCheck HINTS "${LLVM_TOOLS_BINARY_DIR}" REQUIRED)
  set(program_inventory "${PROJECT_SOURCE_DIR}/../tests/fixtures/compiler_program_inventory.json")
  add_llvm_executable(tspc-program-target-check test/program-target.cpp)
  llvm_update_compile_flags(tspc-program-target-check)
  target_link_libraries(tspc-program-target-check PRIVATE TspcProgram MLIRParser
    -Wl,--start-group StablehloOps StablehloBase StablehloAssemblyFormat StablehloTypeInference
    StablehloBroadcastUtils -Wl,--end-group MLIRQuantDialect MLIRShapeDialect MLIRTensorDialect)
  tspc_test(NAME tspc-program-target
    COMMAND tspc-program-target-check "${PROJECT_SOURCE_DIR}/test/IR/mix.mlir")
  tspc_test(NAME tspc-program-dispatch
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_dispatch_test.py")
  tspc_test(NAME tspc-program-inventory
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_ir_population_test.py"
            --tspc-opt "$<TARGET_FILE:tspc-opt>" --test-dir "${PROJECT_SOURCE_DIR}/test/IR"
            --filecheck "${TSPC_FILECHECK}" --inventory "${program_inventory}")
  tspc_test(NAME tspc-program-controls
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_program_check.py"
            --tspc-opt "$<TARGET_FILE:tspc-opt>" --test-dir "${PROJECT_SOURCE_DIR}/test/IR")
  tspc_test(NAME tspc-program-ir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_ir_check.py"
            --tspc-opt "$<TARGET_FILE:tspc-opt>" --filecheck "${TSPC_FILECHECK}"
            --test-dir "${PROJECT_SOURCE_DIR}/test/IR" --inventory "${program_inventory}"
            --report "${CMAKE_BINARY_DIR}/program-ir-observations.json")
  tspc_test(NAME tspc-tile-ir
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_ir_check.py"
            --tspc-opt "$<TARGET_FILE:tspc-opt>" --filecheck "${TSPC_FILECHECK}"
            --test-dir "${PROJECT_SOURCE_DIR}/test/Tile")
  add_llvm_executable(tspc-immutable-allocation-check test/immutable-allocation.cpp)
  llvm_update_compile_flags(tspc-immutable-allocation-check)
  target_link_libraries(tspc-immutable-allocation-check PRIVATE TspcSched)
  tspc_test(NAME tspc-immutable-allocation COMMAND tspc-immutable-allocation-check)
  add_llvm_executable(tspc-placement-fallback-check test/placement-fallback.cpp)
  llvm_update_compile_flags(tspc-placement-fallback-check)
  target_link_libraries(tspc-placement-fallback-check PRIVATE TspcSched MLIRParser)
  tspc_test(NAME tspc-placement-fallback COMMAND tspc-placement-fallback-check)
  add_llvm_executable(tspc-pager-convergence-check test/pager-convergence.cpp)
  llvm_update_compile_flags(tspc-pager-convergence-check)
  target_link_libraries(tspc-pager-convergence-check PRIVATE TspcSched)
  foreach(count 1000 5000 10000)
    tspc_test(NAME tspc-pager-convergence-${count} COMMAND tspc-pager-convergence-check ${count})
  endforeach()
  add_llvm_executable(tspc-scheduler-frontier-check test/scheduler-frontier.cpp)
  llvm_update_compile_flags(tspc-scheduler-frontier-check)
  target_link_libraries(tspc-scheduler-frontier-check PRIVATE TspcSched)
  foreach(kind matvec-i8 matvec-f16 vxm state-store shift permute broadcast distribute)
    foreach(chain chain buffered)
      foreach(fence zero late)
        tspc_test(NAME tspc-frontier-${kind}-${chain}-${fence}
          COMMAND tspc-scheduler-frontier-check ${kind} ${chain} ${fence})
      endforeach()
    endforeach()
  endforeach()
  add_llvm_executable(tspc-feasibility-check test/feasibility-check.cpp)
  llvm_update_compile_flags(tspc-feasibility-check)
  target_link_libraries(tspc-feasibility-check PRIVATE TspcProgram LLVMSupport)
  tspc_test(NAME tspc-source-devicefeasibilityoracle
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_feasibility_oracle.py"
            --checker "$<TARGET_FILE:tspc-feasibility-check>"
            --report "${CMAKE_BINARY_DIR}/source-devicefeasibilityoracle.json")
  add_llvm_executable(tspc-dist-check test/dist-check.cpp)
  llvm_update_compile_flags(tspc-dist-check)
  target_link_libraries(tspc-dist-check PRIVATE TspcProgram LLVMSupport)
  tspc_test(NAME tspc-source-distplan
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_dist_plan_check.py"
            --checker "$<TARGET_FILE:tspc-dist-check>"
            --report "${CMAKE_BINARY_DIR}/source-distplan.json")
  tspc_test(NAME tspc-source-devicedistributed
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_distributed.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedistributed.json")
  set_tests_properties(tspc-source-devicedistributed PROPERTIES TIMEOUT 1200)
  tspc_test(NAME tspc-source-devicedistexec
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_device_distributed_exec.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-devicedistexec.json")
  set_tests_properties(tspc-source-devicedistexec PROPERTIES TIMEOUT 1200)
  tspc_test(NAME tspc-source-runtimeauthority
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_runtime_authority_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-runtimeauthority.json")
  set_tests_properties(tspc-source-runtimeauthority PROPERTIES TIMEOUT 600)
  tspc_test(NAME tspc-source-servingcontract
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_serving_contract_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-servingcontract.json")
  set_tests_properties(tspc-source-servingcontract PROPERTIES TIMEOUT 600)
  tspc_test(NAME tspc-source-qwenpp16
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_qwen_pp16_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-qwenpp16.json")
  set_tests_properties(tspc-source-qwenpp16 PROPERTIES TIMEOUT 600)
  add_llvm_executable(tspc-optimize-check test/optimize-check.cpp)
  llvm_update_compile_flags(tspc-optimize-check)
  target_link_libraries(tspc-optimize-check PRIVATE TspcProgram TspcSched MLIRParser
    -Wl,--start-group StablehloOps StablehloBase StablehloAssemblyFormat StablehloTypeInference
    StablehloBroadcastUtils -Wl,--end-group MLIRQuantDialect MLIRShapeDialect MLIRTensorDialect)
  tspc_test(NAME tspc-optimize-native
    COMMAND tspc-optimize-check "$<TARGET_FILE:tspc-opt>" "$<TARGET_FILE:tspc-sched>")
  tspc_test(NAME tspc-source-optimization
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_optimization_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-optimization.json")
  set_tests_properties(tspc-source-optimization PROPERTIES TIMEOUT 600)
  tspc_test(NAME tspc-source-perfcomparison
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_perf_comparison_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-perfcomparison.json")
  set_tests_properties(tspc-source-perfcomparison PROPERTIES TIMEOUT 1200)
  tspc_test(NAME tspc-source-evalcontract
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/../tests/compiler_eval_contract_check.py"
            --driver "$<TARGET_FILE:tspc-import>" --opt "$<TARGET_FILE:tspc-opt>"
            --sched "$<TARGET_FILE:tspc-sched>" --report "${CMAKE_BINARY_DIR}/source-evalcontract.json")
  set_tests_properties(tspc-source-evalcontract PROPERTIES TIMEOUT 300)
endif()

install(TARGETS tspc-import tspc-opt tspc-sched RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY machines/ DESTINATION ${CMAKE_INSTALL_DATADIR}/tspc/machines
        FILES_MATCHING PATTERN "*.json")
install(FILES ../LICENSE-APACHE-2.0 DESTINATION ${CMAKE_INSTALL_DATADIR}/tspc)
