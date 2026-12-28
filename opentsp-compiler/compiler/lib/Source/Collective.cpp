#include "tspc/Source/Collective.h"
#include "tspc/Source/SourceOps.h"
#include "tspc/Part/PartOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseSet.h"
#include <limits>

using namespace mlir;
namespace tspc::source {
const llvm::json::Object &collectiveSchemas() {
  static const llvm::json::Object schemas = [] {
    using namespace llvm::json;
    Object table;
    for (StringRef name : {"all_reduce", "reduce_scatter", "all_gather", "all_to_all"}) {
      bool reduce = name == "all_reduce" || name == "reduce_scatter";
      bool partition = name == "reduce_scatter" || name == "all_gather";
      bool transport = name == "all_gather" || name == "all_to_all";
      Array types{"f16", "f32", "i32"};
      if (transport) {
        types.push_back("i8");
        types.push_back("ui8");
      }
      Array algorithms = name == "all_reduce" ? Array{"auto", "one_shot", "two_phase", "tree"}
                                              : Array{"auto", "direct"};
      if (partition)
        algorithms.push_back("tree");
      table[name] = Object{{"version", 1}, {"types", std::move(types)}, {"counts", partition || name == "all_to_all"},
                           {"algorithms", std::move(algorithms)}, {"reductions", reduce ? Array{"add", "max"} : Array{}},
                           {"trees", reduce ? Array{"balanced", "linear"} : Array{}}};
    }
    return table;
  }();
  return schemas;
}
namespace {
struct Group {
  int64_t id;
  int64_t next;
};
struct Scope {
  llvm::DenseMap<Attribute, Group> groups;

  FailureOr<DictionaryAttr> resolve(Operation *op, DictionaryAttr request) {
    if (!request)
      return op->emitOpError("missing collective request");
    Builder b(op->getContext());
    auto name = request.getAs<StringAttr>("name");
    auto ranks = request.getAs<DenseI64ArrayAttr>("chips");
    if (!name || !ranks || !ranks.size())
      return op->emitOpError("missing collective name or ranks");
    llvm::DenseSet<int64_t> distinct;
    for (auto rank : ranks.asArrayRef())
      if (rank < 0 || !distinct.insert(rank).second)
        return op->emitOpError("invalid or duplicate collective rank");
    bool ar = name == "all_reduce", ag = name == "all_gather";
    bool rs = name == "reduce_scatter", aa = name == "all_to_all";
    auto *schema = collectiveSchemas().getObject(name.getValue());
    if (!schema)
      return op->emitOpError("unregistered collective");
    auto algorithm = request.getAs<StringAttr>("algo");
    if (!algorithm)
      algorithm = b.getStringAttr("auto");
    auto allowed = [&](StringRef key, StringAttr value) {
      return value && llvm::any_of(*schema->getArray(key),
                                   [&](const llvm::json::Value &x) { return x.getAsString() == value.getValue(); });
    };
    if (!allowed("algorithms", algorithm))
      return op->emitOpError("invalid collective algorithm");
    auto reduction = request.getAs<StringAttr>("kind");
    auto tree = request.getAs<StringAttr>("tree");
    if (ar || rs) {
      if (!allowed("reductions", reduction) || !allowed("trees", tree))
        return op->emitOpError("invalid collective reduction order");
    } else {
      if (reduction || tree)
        return op->emitOpError("transport collective cannot reduce");
      reduction = tree = b.getStringAttr("none");
    }
    int64_t size = ranks.size(), inputs = op->getNumOperands(), outputs = op->getNumResults();
    auto explicitCounts = request.getAs<DenseI64ArrayAttr>("counts");
    bool aaExplicitCounts = aa && request.contains("counts");
    if (aaExplicitCounts && (!explicitCounts || explicitCounts.size() != size * size))
      return op->emitOpError("invalid all_to_all collective counts");
    if (request.contains("counts") && !aaExplicitCounts && (!explicitCounts || (!ag && !rs) || explicitCounts.size() != size))
      return op->emitOpError("invalid collective counts");

    auto allowedElem = [&](Type elem) {
      if (elem.isF16() || elem.isF32() || elem.isSignlessInteger(32))
        return true;
      return (ag || aa) && elem.isInteger(8);
    };

    auto checkIO = [&](Type ty, const char *errMsg) -> bool {
      if (auto input = dyn_cast<VectorType>(ty)) {
        if (input.getRank() != 1 || !allowedElem(input.getElementType())) {
          op->emitOpError(errMsg);
          return false;
        }
        return true;
      }
      if (auto tensor = dyn_cast<RankedTensorType>(ty)) {
        if (!tensor.hasStaticShape() || !allowedElem(tensor.getElementType())) {
          op->emitOpError(errMsg);
          return false;
        }
        return true;
      }
      op->emitOpError(errMsg);
      return false;
    };

    SmallVector<int64_t> counts, inputRanks, outputRanks;
    int64_t vectors = 0;
    if (aaExplicitCounts) {
      int64_t total = 0;
      for (int64_t c : explicitCounts.asArrayRef()) {
        if (c < 0 || c > std::numeric_limits<int64_t>::max() - total)
          return op->emitOpError("collective counts exceed vector count");
        total += c;
      }
      if (total <= 0 || inputs != total || outputs != total)
        return op->emitOpError("incorrect collective arity for explicit all_to_all counts");
      vectors = total;
      counts.assign(explicitCounts.asArrayRef().begin(), explicitCounts.asArrayRef().end());
      SmallVector<int64_t> inOff(size * size, 0), outOff(size * size, 0);
      int64_t ic = 0, oc = 0;
      for (int64_t src = 0; src < size; ++src)
        for (int64_t dst = 0; dst < size; ++dst) {
          inOff[src * size + dst] = ic;
          int64_t c = counts[src * size + dst];
          ic += c;
          inputRanks.append(c, src);
        }
      for (int64_t dst = 0; dst < size; ++dst)
        for (int64_t src = 0; src < size; ++src) {
          outOff[dst * size + src] = oc;
          int64_t c = counts[src * size + dst];
          oc += c;
          outputRanks.append(c, dst);
        }
      for (int64_t i = 0; i < inputs; ++i) {
        if (!checkIO(op->getOperand(i).getType(), "invalid collective input type"))
          return failure();
      }
      for (int64_t src = 0; src < size; ++src)
        for (int64_t dst = 0; dst < size; ++dst) {
          int64_t c = counts[src * size + dst];
          for (int64_t k = 0; k < c; ++k) {
            int64_t srcIdx = inOff[src * size + dst] + k;
            int64_t dstIdx = outOff[dst * size + src] + k;
            if (op->getResult(dstIdx).getType() != op->getOperand(srcIdx).getType())
              return op->emitOpError("collective result type mismatch at ") << dstIdx;
          }
        }
    } else {
      vectors = ag ? inputs : rs ? outputs : aa ? inputs / size / size : inputs / size;
      if (vectors <= 0 || (ag ? inputs != vectors : aa ? inputs != vectors * size * size : inputs != vectors * size) ||
          (rs ? outputs != vectors : aa ? outputs != inputs : outputs != size * vectors))
        return op->emitOpError("incorrect collective arity");
      int64_t remaining = vectors;
      for (int64_t rank = 0; rank < size; ++rank) {
        int64_t count = vectors;
        if (ag || rs) {
          count = explicitCounts ? explicitCounts[rank] : vectors / size + (rank < vectors % size);
          if (count < 0 || count > remaining)
            return op->emitOpError("collective counts exceed vector count");
          remaining -= count;
        }
        counts.push_back(count);
        auto group = aa ? vectors * size : vectors;
        inputRanks.append(ag ? count : group, rank);
        outputRanks.append(rs ? count : group, rank);
      }
      if ((ag || rs) && remaining)
        return op->emitOpError("collective counts do not cover vectors");

      // Check each logical vector independently. Different positions can
      // legitimately have different vector types in the same call.
      for (int64_t i = 0; i < inputs; ++i) {
        Type input = op->getOperand(i).getType();
        if (!checkIO(input, "invalid collective input type"))
          return failure();
        if ((ar || rs) && input != op->getOperand(i % vectors).getType())
          return op->emitOpError("collective reduction type mismatch");
      }
      for (int64_t i = 0; i < outputs; ++i) {
        int64_t source = i % vectors;
        if (aa) {
          int64_t pair = i / vectors;
          source += (pair % size * size + pair / size) * vectors;
        }
        if (op->getResult(i).getType() != op->getOperand(source).getType())
          return op->emitOpError("collective result type mismatch at ") << i;
      }
    }
    auto &group = groups.try_emplace(ranks, Group{int64_t(groups.size()), 0}).first->second;
    NamedAttrList record;
    record.set("name", name);
    record.set("version", b.getI64IntegerAttr(*schema->getInteger("version")));
    record.set("communicator", b.getI64IntegerAttr(group.id));
    record.set("sequence", b.getI64IntegerAttr(group.next++));
    record.set("epoch", b.getStringAttr("invocation"));
    record.set("ranks", ranks);
    record.set("counts", b.getDenseI64ArrayAttr(counts));
    record.set("input_ranks", b.getDenseI64ArrayAttr(inputRanks));
    record.set("output_ranks", b.getDenseI64ArrayAttr(outputRanks));
    record.set("vectors", b.getI64IntegerAttr(vectors));
    record.set("algorithm", algorithm);
    record.set("reduction", reduction);
    record.set("tree", tree);
    return record.getDictionary(b.getContext());
  }
};
} // namespace

LogicalResult importCollectives(ModuleOp module) {
  for (auto fn : module.getOps<func::FuncOp>()) {
    Scope scope;
    SmallVector<Operation *> calls;
    fn.walk([&](Operation *op) {
      if (isa<part::AllReduceOp, part::ReduceScatterOp, part::AllGatherOp, part::AllToAllOp>(op))
        calls.push_back(op);
    });
    for (auto *op : calls) {
      OpBuilder b(op);
      NamedAttrList fields(op->getAttrs());
      fields.set("name", b.getStringAttr(op->getName().stripDialect()));
      auto request = fields.getDictionary(b.getContext());
      auto protocol = scope.resolve(op, request);
      if (failed(protocol))
        return failure();
      auto result = CollectiveOp::create(b, op->getLoc(), op->getResultTypes(), op->getOperands(), request, *protocol);
      op->replaceAllUsesWith(result.getResults());
      op->erase();
    }
  }
  return success();
}

LogicalResult resolveCollectiveOps(ModuleOp module) {
  for (auto fn : module.getOps<func::FuncOp>()) {
    Scope scope;
    auto walk = fn.walk([&](CollectiveOp op) {
      auto protocol = scope.resolve(op, op.getRequest());
      if (failed(protocol))
        return WalkResult::interrupt();
      op.setProtocolAttr(*protocol);
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      return failure();
  }
  return success();
}

LogicalResult verifyCollectives(ModuleOp module) {
  for (auto fn : module.getOps<func::FuncOp>()) {
    Scope scope;
    auto walk = fn.walk([&](CollectiveOp op) {
      auto protocol = scope.resolve(op, op->getAttrOfType<DictionaryAttr>("request"));
      if (failed(protocol))
        return WalkResult::interrupt();
      if (op->getAttr("protocol") != *protocol) {
        op.emitOpError("collective protocol differs from source request or communicator order");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      return failure();
  }
  return success();
}
} // namespace tspc::source
