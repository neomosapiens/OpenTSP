# Compile the pinned upstream schema definitions as C++. The wheel carries
# their sources and .proto files. The resulting tool has no Python dependency.
set(Protobuf_USE_STATIC_LIBS ON)
find_package(Protobuf 3.21 REQUIRED)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
    [=[from importlib.metadata import distribution
d = distribution('onnx')
if d.version != '1.23.2':
    raise RuntimeError(f'Expected ONNX 1.23.2, found {d.version}')
print(d.locate_file('').resolve())]=]
  OUTPUT_VARIABLE ONNX_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
set(ONNX_DIR "${ONNX_ROOT}/onnx")
set(PROTO_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${PROTO_DIR}/onnx")
foreach(schema onnx-ml onnx-operators-ml onnx-data)
  set(file "${PROTO_DIR}/onnx/${schema}.pb")
  add_custom_command(OUTPUT "${file}.cc" "${file}.h"
    COMMAND protobuf::protoc "--proto_path=${ONNX_ROOT}" "--cpp_out=${PROTO_DIR}"
            "${ONNX_DIR}/${schema}.proto"
    DEPENDS "${ONNX_DIR}/${schema}.proto" "${ONNX_DIR}/onnx-ml.proto" protobuf::protoc VERBATIM)
  list(APPEND ONNX_PROTO "${file}.cc" "${file}.h")
endforeach()
file(GLOB_RECURSE ONNX_SOURCES CONFIGURE_DEPENDS
  "${ONNX_DIR}/common/*.cc" "${ONNX_DIR}/defs/*.cc"
  "${ONNX_DIR}/inliner/*.cc" "${ONNX_DIR}/shape_inference/*.cc"
  "${ONNX_DIR}/version_converter/*.cc")
add_library(TspcOnnx STATIC ${ONNX_PROTO} ${ONNX_SOURCES} "${ONNX_DIR}/checker.cc")
target_include_directories(TspcOnnx SYSTEM PUBLIC "${PROTO_DIR}" "${ONNX_ROOT}")
target_compile_definitions(TspcOnnx PUBLIC ONNX_NAMESPACE=onnx ONNX_ML=1)
target_link_libraries(TspcOnnx PUBLIC protobuf::libprotobuf)
target_compile_options(TspcOnnx PRIVATE -fexceptions -frtti)
set(TORCH_DECLARATIONS "${CMAKE_CURRENT_BINARY_DIR}/TorchDeclarations.inc")
set(TORCH_SYNTAX "${PROJECT_SOURCE_DIR}/../tools/torch_declarations.py")
add_custom_command(OUTPUT "${TORCH_DECLARATIONS}"
  COMMAND "${Python3_EXECUTABLE}" "${TORCH_SYNTAX}" "${TORCH_DECLARATIONS}"
  DEPENDS "${TORCH_SYNTAX}" "${PROJECT_SOURCE_DIR}/../tspc/ops.py" VERBATIM)
add_library(TspcSource STATIC Parameters.cpp Torch.cpp TorchOps.cpp ExportBindings.cpp ExportShapes.cpp "${TORCH_DECLARATIONS}" Schema.cpp SourceOps.cpp Inference.cpp Bindings.cpp Storage.cpp Composite.cpp Collective.cpp)
target_include_directories(TspcSource PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(TspcSource PRIVATE -fexceptions -fno-rtti)
target_link_libraries(TspcSource PUBLIC TspcPart TspcOnnx MLIRFuncDialect MLIRQuantDialect MLIRIR LLVMSupport)
add_dependencies(TspcSource MLIRSourceOpsIncGen)

find_package(LibArchive REQUIRED)
add_library(TspcFrontend STATIC Import.cpp Functions.cpp TypeConstraints.cpp Infer.cpp Stable.cpp Archive.cpp Export.cpp TorchExpand.cpp Classical.cpp)
target_compile_options(TspcFrontend PRIVATE -fexceptions -fno-rtti)
target_link_libraries(TspcFrontend PUBLIC TspcProgram TspcSource MLIRParser LibArchive::LibArchive
  -Wl,--start-group ${STABLEHLO_LIBS} -Wl,--end-group
  MLIRQuantDialect MLIRShapeDialect MLIRTensorDialect MLIRTransforms)
