#ifndef TSPC_IR_LEGALIZATION_H
#define TSPC_IR_LEGALIZATION_H
#include "tspc/IR/Graph.h"

namespace tspc::ir {
mlir::FailureOr<mlir::ArrayAttr> leafSignatures(mlir::Builder &b, mlir::Operation *op);
mlir::FailureOr<mlir::ArrayAttr> closure(mlir::ModuleOp module, const GraphIndex &index,
                                        mlir::DictionaryAttr contract = {});
/// Legalize a checked application in the caller's unpublished draft.
mlir::FailureOr<mlir::Operation *> lowerApplication(mlir::OpBuilder &b, mlir::Operation *op);
/// Retarget one use without coercion or dependence on the defining operation.
mlir::LogicalResult bindUse(mlir::OpOperand &input, mlir::Value replacement);
void registerKernelDialect(mlir::DialectRegistry &registry);
/// Convert in an unpublished copy. Preserve the exact predecessor for
/// transition verification, never as an executable program.
mlir::OwningOpRef<mlir::ModuleOp> legalize(mlir::ModuleOp input, const GraphIndex &index);
mlir::LogicalResult verifyLegalization(mlir::ModuleOp module, const GraphIndex &index);
/// While alive, structured programs made on this thread may lack the lowering witness that ties them to an IR-0
/// parent. It is for trials that are scheduled for their cost and then dropped. It is deliberately not an attribute:
/// no file can claim it.
class CostTrialScope {
public:
  CostTrialScope();
  ~CostTrialScope();
  CostTrialScope(const CostTrialScope &) = delete;
  CostTrialScope &operator=(const CostTrialScope &) = delete;
  static bool active();
};

} // namespace tspc::ir
#endif
