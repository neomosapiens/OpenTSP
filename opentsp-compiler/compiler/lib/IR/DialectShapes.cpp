// Specialize the types seen by the registered dialect's inference interface.
// Keep the source graph and every pre-specialization type unchanged.
#include "SemanticAnalysis.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult Propagation::stableShapes(Operation *op) {
  if (!op->getNumOperands() || !op->getNumResults())
    return success();
  if (op->hasTrait<OpTrait::SameOperandsAndResultShape>()) {
    for (Value input : op->getOperands())
      if (const auto &dims = at(input).shape)
        for (Value result : op->getResults())
          if (failed(refine(result, *dims)))
            return failure();
    return success();
  }
  Block temporary;
  SmallVector<Value> args;
  for (Value input : op->getOperands()) {
    auto type = dyn_cast<RankedTensorType>(input.getType());
    const auto &known = at(input).shape;
    if (!type || type.hasStaticShape() || !known) {
      args.push_back(input);
      continue;
    }
    Extents specialized = *known;
    for (auto &n : specialized)
      if (n == unknownExtent)
        n = ShapedType::kDynamic;
    // Encodings carrying type bounds require their own refinement.
    if (type.getEncoding()) {
      args.push_back(input);
      guard(op, "stablehlo-encoding");
      continue;
    }
    args.push_back(temporary.addArgument(type.clone(specialized), input.getLoc()));
  }
  SmallVector<ShapedTypeComponents> inferred;
  if (auto iface = dyn_cast<InferTypeOpInterface>(op)) {
    SmallVector<Type> results;
    if (failed(iface.inferReturnTypes(op->getContext(), op->getLoc(), args, op->getAttrDictionary(),
                                      op->getPropertiesStorage(), op->getRegions(), results)))
      return op->emitError("incompatible StableHLO shapes");
    for (auto type : results) {
      if (auto tensor = dyn_cast<RankedTensorType>(type))
        inferred.emplace_back(tensor.getShape());
      else
        inferred.emplace_back();
    }
  } else if (auto shape = dyn_cast<InferShapedTypeOpInterface>(op)) {
    // Some operations implement reification alone. A silent failure of
    // this optional interface is unknown. A diagnosed contradiction is
    // an invalid invocation, even for a program with dynamic result types.
    bool diagnosed = false;
    ScopedDiagnosticHandler diagnostics(op->getContext(), [&](Diagnostic &diagnostic) {
      diagnosed |= diagnostic.getSeverity() == DiagnosticSeverity::Error;
      return failure();
    });
    if (failed(shape.inferReturnTypeComponents(op->getContext(), op->getLoc(), ValueRange(args),
                                               op->getAttrDictionary(), op->getPropertiesStorage(),
                                               op->getRegions(), inferred))) {
      if (diagnosed)
        return op->emitError("incompatible StableHLO shapes");
      guard(op, "stablehlo-shape");
      return success();
    }
  } else {
    if (llvm::any_of(op->getResultTypes(), [](Type t) {
          auto type = dyn_cast<ShapedType>(t);
          return type && !type.hasStaticShape();
        }))
      guard(op, "stablehlo-shape");
    return success();
  }
  if (inferred.size() != op->getNumResults())
    return op->emitError("inconsistent StableHLO inferred result count");
  for (auto [out, dims] : llvm::zip(op->getResults(), inferred)) {
    if (!dims.hasRank())
      continue;
    Extents shape;
    for (auto d : dims.getDims())
      shape.push_back(ShapedType::isDynamic(d) ? unknownExtent : d);
    if (failed(refine(out, shape)))
      return failure();
  }
  return success();
}
} // namespace tspc::ir
