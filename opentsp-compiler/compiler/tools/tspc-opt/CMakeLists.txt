get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
add_llvm_executable(tspc-opt tspc-opt.cpp)
llvm_update_compile_flags(tspc-opt)
target_link_libraries(tspc-opt PRIVATE TspcMachine
  ${dialect_libs} ${conversion_libs} MLIROptLib MLIRRegisterAllDialects MLIRRegisterAllPasses MLIRFuncInlinerExtension TspcPart TspcTile TspcTransforms
  -Wl,--start-group ${STABLEHLO_LIBS} -Wl,--end-group)
