add_mlir_dialect_library(TspcTile
  ScheduleCode.cpp
  TileDialect.cpp
  ADDITIONAL_HEADER_DIRS ${PROJECT_SOURCE_DIR}/include/tspc/Tile
  DEPENDS MLIRTileOpsIncGen
  LINK_LIBS PUBLIC TspcMachine MLIRIR MLIRInferTypeOpInterface)
