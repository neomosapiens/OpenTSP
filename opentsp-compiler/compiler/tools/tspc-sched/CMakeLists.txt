add_llvm_executable(tspc-sched tspc-sched.cpp)
llvm_update_compile_flags(tspc-sched)
target_link_libraries(tspc-sched PRIVATE TspcProgram TspcSched TspcPart TspcTile MLIRParser MLIRArithDialect MLIRMathDialect MLIRFuncDialect MLIRIR
  -Wl,--start-group StablehloOps StablehloBase StablehloAssemblyFormat StablehloTypeInference StablehloBroadcastUtils -Wl,--end-group
  MLIRQuantDialect MLIRShapeDialect MLIRTensorDialect)
