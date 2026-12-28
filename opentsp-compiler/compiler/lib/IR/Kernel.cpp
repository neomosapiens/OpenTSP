#include "KernelBuilder.h"
#include "tspc/IR/Legalization.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
#include "tspc/Kernel/KernelOpsDialect.cpp.inc"
#define GET_OP_CLASSES
#include "tspc/Kernel/KernelOps.cpp.inc"

namespace tspc::kernel {
void KernelDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tspc/Kernel/KernelOps.cpp.inc"
      >();
}

LogicalResult MapOp::verify() {
  auto code = getProgram();
  if (code.getAs<StringAttr>("domain") != "broadcast" || code.getAs<StringAttr>("guard") != "all")
    return emitOpError("structured map requires a complete broadcast domain");
  auto steps = code.getAs<ArrayAttr>("steps");
  auto output = code.getAs<IntegerAttr>("result");
  if (!steps || steps.empty() || !output || !output.getType().isSignlessInteger(64))
    return emitOpError("missing structured scalar program or result");
  SmallVector<Type> terms;
  for (auto v : getInputs())
    terms.push_back(getElementTypeOrSelf(v));
  for (auto step : steps) {
    auto record = dyn_cast<DictionaryAttr>(step);
    auto name = record ? record.getAs<StringAttr>("opcode") : StringAttr();
    auto args = record ? record.getAs<DenseI64ArrayAttr>("args") : DenseI64ArrayAttr();
    auto type = record ? record.getAs<TypeAttr>("type") : TypeAttr();
    if (!name || !args || !type || record.size() != 3)
      return emitOpError("malformed structured scalar step");
    for (auto id : args.asArrayRef())
      if (id < 0 || size_t(id) >= terms.size())
        return emitOpError("structured helper cycle or undefined scalar reference");
    auto arity = ir::scalarArity(name.getValue());
    if (!arity || *arity != args.size())
      return emitOpError("unknown structured scalar step or wrong arity");
    auto element = type.getValue();
    if (name == "lt" || name == "le" || name == "gt" || name == "ge" || name == "eq") {
      if (!element.isInteger(1) || terms[args[0]] != terms[args[1]])
        return emitOpError("structured comparison result must be boolean with matching inputs");
    } else if (name == "isnan" || name == "isinf") {
      if (!element.isInteger(1) || !isa<FloatType>(terms[args[0]]))
        return emitOpError("invalid structured floating predicate");
    } else if (name != "cast") {
      if (name == "select" && !terms[args[0]].isInteger(1))
        return emitOpError("structured selection needs a predicate");
      if (name == "pow" && terms[args[0]] != element)
        return emitOpError("structured power base type mismatch");
      if (name != "pow")
        for (auto ref : args.asArrayRef().drop_front(name == "select"))
          if (terms[ref] != element)
            return emitOpError("structured scalar type mismatch");
    }
    terms.push_back(element);
  }
  if (output.getInt() != int64_t(terms.size() - 1) || terms.back() != getElementTypeOrSelf(getOutput()))
    return emitOpError("structured map result mismatch");
  return success();
}
} // namespace tspc::kernel

void tspc::ir::registerKernelDialect(DialectRegistry &registry) {
  registry.insert<kernel::KernelDialect>();
}
