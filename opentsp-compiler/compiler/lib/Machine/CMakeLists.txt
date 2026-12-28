add_mlir_library(TspcMachine
  Machine.cpp
  LINK_LIBS PUBLIC LLVMSupport)
target_compile_definitions(obj.TspcMachine PRIVATE
  TSPC_MACHINES_DIR="${PROJECT_SOURCE_DIR}/machines"
  TSPC_INSTALLED_MACHINES_DIR="${TSPC_INSTALLED_MACHINES_DIR}")
