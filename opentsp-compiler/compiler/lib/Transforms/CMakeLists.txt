add_mlir_library(TspcTransforms
  AttachPlan.cpp
  ExtractStage.cpp
  TensorLegalize.cpp
  IndexedRows.cpp
  StateVersions.cpp
  Partition.cpp
  LowerGeneral.cpp
  DEPENDS MLIRTileOpsIncGen MLIRPartOpsIncGen
  LINK_LIBS PUBLIC TspcMachine TspcPart TspcTile MLIRArithDialect MLIRMathDialect MLIRFuncDialect MLIRPass MLIRIR MLIRSideEffectInterfaces)
