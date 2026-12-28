#ifndef TSPC_TILE_SCHEDULECODE_H
#define TSPC_TILE_SCHEDULECODE_H

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Dialect.h"
#include "llvm/ADT/StringMap.h"

namespace tspc::tile {
namespace detail {
struct CodeAttrStorage;
}

/// The instructions of one chip image, in issue order of the scheduler and then of the pager:
///   #tsp_tile.code<instructions = [{cycle = 4 : i64, queue = 7 : i64, text = "read 0x10, E:0, 0x0"}], last = 4 : i64>
/// A schedule can hold millions of them, with few distinct texts. They stay in one buffer that holds each
/// distinct text once, not in an attribute for each field.
/// Equal streams have equal buffers, so two records of a schedule compare by their attributes.
class CodeAttr : public mlir::Attribute::AttrBase<CodeAttr, mlir::Attribute, detail::CodeAttrStorage> {
public:
  using Base::Base;
  static constexpr llvm::StringLiteral name = "tsp_tile.code";
  static constexpr llvm::StringLiteral mnemonic = "code";

  /// Collects the instructions of one attribute.
  class Builder {
  public:
    void add(int64_t cycle, int64_t queue, llvm::StringRef text);
    CodeAttr finish(mlir::MLIRContext *ctx, int64_t last) const;
    /// Whether finish() would return `attr`. It creates no attribute, so threads can call it.
    bool matches(mlir::Attribute attr, int64_t last) const;

  private:
    std::string buffer;
    llvm::StringMap<int64_t> texts; // the distinct texts, in the order of their first use
    int64_t previous = 0;
  };

  /// The cycle that the record names as the last dispatch.
  int64_t getLast() const;
  void walk(llvm::function_ref<void(int64_t cycle, int64_t queue, llvm::StringRef text)> visit) const;

  static mlir::Attribute parse(mlir::DialectAsmParser &parser);
  void print(mlir::DialectAsmPrinter &printer) const;
};
} // namespace tspc::tile

MLIR_DECLARE_EXPLICIT_TYPE_ID(tspc::tile::CodeAttr)
#endif
