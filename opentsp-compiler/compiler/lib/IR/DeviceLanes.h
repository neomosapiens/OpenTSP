#ifndef TSPC_IR_DEVICELANES_H
#define TSPC_IR_DEVICELANES_H
#include "mlir/IR/Builders.h"
#include <array>
#include <map>

namespace tspc::ir {
/// Materialize row-major logical element references as lossless vector moves.
/// One instance per straight-line block keeps shared values in dominance order.
class DeviceLanes {
  mlir::OpBuilder &b;
  int64_t lanes;
  std::map<int64_t, llvm::DenseMap<std::pair<mlir::Value, int64_t>, mlir::Value>> splats;
  using Address = std::pair<mlir::Value, int64_t>;
  std::map<int64_t, llvm::DenseMap<llvm::SmallVector<Address, 4>, mlir::Value>> projected, superlanes;
  using Block = std::map<std::array<int64_t, 3>, mlir::Value>;
  using BlockKey = std::pair<llvm::SmallVector<mlir::Value, 4>, std::array<int64_t, 3>>;
  struct Before {
    bool operator()(const BlockKey &x, const BlockKey &y) const {
      auto less = [](mlir::Value a, mlir::Value b) { return a.getAsOpaquePointer() < b.getAsOpaquePointer(); };
      if (x.second != y.second)
        return x.second < y.second;
      return std::lexicographical_compare(x.first.begin(), x.first.end(), y.first.begin(), y.first.end(), less);
    }
  };
  std::map<int64_t, std::map<BlockKey, Block, Before>> blocks;
  using Destinations = std::map<int64_t, llvm::SmallVector<int64_t>>;

  mlir::Value gather(mlir::Location loc, llvm::ArrayRef<mlir::Value> source, const Destinations &destinations);
  mlir::Value column(mlir::Location loc, llvm::ArrayRef<mlir::Value> source, int64_t first, int64_t stride,
                     int64_t count);
  mlir::Value takeColumns(mlir::Location loc, llvm::ArrayRef<mlir::Value> source, llvm::ArrayRef<int64_t> offsets);
  mlir::Value shift(mlir::Location loc, mlir::Value x, int64_t by);

public:
  int64_t chipTag = 0;
  DeviceLanes(mlir::OpBuilder &b, int64_t lanes) : b(b), lanes(lanes) {}

  mlir::Value take(mlir::Location loc, llvm::ArrayRef<mlir::Value> source,
                   llvm::ArrayRef<int64_t> offsets);
  mlir::FailureOr<mlir::Value> project(mlir::Operation *op, int64_t slot,
                                      llvm::ArrayRef<mlir::Value> source,
                                      mlir::Type input, mlir::Type output, int64_t start, int64_t count);
};
} // namespace tspc::ir
#endif
