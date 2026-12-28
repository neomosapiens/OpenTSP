add_llvm_executable(tspc-import tspc-import.cpp)
llvm_update_compile_flags(tspc-import)
target_compile_options(tspc-import PRIVATE -fexceptions)
target_link_libraries(tspc-import PRIVATE TspcFrontend)
