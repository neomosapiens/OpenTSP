#include "tspc/Source/Torch.h"
#include "llvm/Support/ErrorHandling.h"

namespace tspc::source {
const llvm::json::Object &exportPrimitives() {
  static const llvm::json::Object arity = [] {
    llvm::json::Object table{{"torch.ops.higher_order.cond", 4}, {"torch.ops.higher_order.while_loop", 4},
                             {"_operator.neg", 1}, {"_operator.not_", 1}};
    for (llvm::StringRef name : {"add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "le",
                                 "lt", "ge", "gt", "eq", "ne", "and_", "or_", "getitem"})
      table[std::string("_operator.") + name.str()] = 2;
    return table;
  }();
  return arity;
}

const llvm::json::Value &torchSchemas() {
  static const llvm::json::Value table = [] {
    static constexpr char declarations[] =
#include "TorchDeclarations.inc"
        ;
    auto parsed = llvm::json::parse(llvm::StringRef(declarations, sizeof(declarations) - 1));
    if (!parsed)
      llvm::report_fatal_error("invalid compiled-in torch declarations");
    return std::move(*parsed);
  }();
  return table;
}

const llvm::json::Object *torchSchema(llvm::StringRef target) {
  return torchSchemas().getAsObject()->getObject("operators")->getObject(target);
}
} // namespace tspc::source
