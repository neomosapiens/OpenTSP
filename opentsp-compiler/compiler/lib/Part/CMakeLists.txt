add_mlir_dialect_library(TspcPart
  PartDialect.cpp
  Plan.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/tspc/Part

  DEPENDS
  MLIRPartOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  LLVMSupport
)
