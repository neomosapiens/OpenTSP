add_mlir_library(TspcSched
  Scheduler.cpp
  Walk.cpp
  Images.cpp
  LaneDemand.cpp
  MemoryAccess.cpp
  Pager.cpp
  Place.cpp
  LinkSchedule.cpp
  Collective.cpp
  System.cpp
  DEPENDS MLIRTileOpsIncGen MLIRPartOpsIncGen
  LINK_LIBS PUBLIC TspcMachine TspcPart TspcTile MLIRArithDialect MLIRMathDialect MLIRFuncDialect MLIRIR MLIRSupport LLVMSupport)
