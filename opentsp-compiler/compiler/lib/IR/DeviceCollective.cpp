#include "DeviceBlock.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Part/PartOps.h"
#include "mlir/IR/Builders.h"

using namespace mlir;
namespace tspc::ir {

Lowered DeviceBlock::collective(Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto coll = dyn_cast<kernel::CollectiveOp>(op);
  if (!coll)
    return op->emitOpError("expected structured collective operation");
  DictionaryAttr proto = coll.getProtocol();
  DictionaryAttr req = coll.getRequest();
  Location loc = op->getLoc();

  StringAttr nameAttr = proto.getAs<StringAttr>("name");
  if (!nameAttr)
    nameAttr = req.getAs<StringAttr>("name");
  DenseI64ArrayAttr ranksAttr = proto.getAs<DenseI64ArrayAttr>("ranks");
  if (!ranksAttr)
    ranksAttr = req.getAs<DenseI64ArrayAttr>("chips");
  if (!nameAttr || !ranksAttr || ranksAttr.empty())
    return op->emitOpError("missing collective name or ranks");

  SmallVector<int64_t> physChips;
  physChips.reserve(ranksAttr.size());
  for (int64_t rk : ranksAttr.asArrayRef())
    physChips.push_back(mapRankToChip ? mapRankToChip(rk) : rk);
  auto physChipsAttr = b.getDenseI64ArrayAttr(physChips);

  StringAttr kindAttr = proto.getAs<StringAttr>("reduction");
  if (!kindAttr)
    kindAttr = req.getAs<StringAttr>("kind");
  StringAttr treeAttr = proto.getAs<StringAttr>("tree");
  if (!treeAttr)
    treeAttr = req.getAs<StringAttr>("tree");
  StringAttr algoAttr = req.getAs<StringAttr>("algo");
  if (!algoAttr)
    algoAttr = proto.getAs<StringAttr>("algorithm");
  if (algoAttr && algoAttr.getValue() == "auto" && !req.get("algo"))
    algoAttr = StringAttr();

  StringRef name = nameAttr.getValue();
  const bool isReduction = (name == "all_reduce" || name == "reduce_scatter");
  auto allowedLogicalElem = [&](Type logical) {
    Type elem = getElementTypeOrSelf(logical);
    if (elem.isF16() || elem.isF32() || elem.isSignlessInteger(32))
      return true;
    return !isReduction && elem.isInteger(8);
  };

  DenseI64ArrayAttr countsAttr = req.getAs<DenseI64ArrayAttr>("counts");
  if (!countsAttr && name != "all_to_all")
    countsAttr = proto.getAs<DenseI64ArrayAttr>("counts");

  SmallVector<Value> flatIn;
  SmallVector<int64_t> inCounts;
  inCounts.reserve(inputs.size());
  for (auto [idx, in] : llvm::enumerate(inputs)) {
    if (in.aggregate || !in.high.empty() || !allowedLogicalElem(op->getOperand(idx).getType()))
      return op->emitOpError("collective operand must be physical f16/f32/i32 (or i8/ui8 transport) vectors");
    int64_t inCap = in.capacity;
    if (inCap < 0)
      inCap = shapes[index.ids.at(op->getOperand(idx))].capacity;
    if (inCap < 0) {
      if (auto rvt = dyn_cast<VectorType>(op->getOperand(idx).getType()))
        inCap = rvt.getNumElements();
      else if (auto rt = dyn_cast<RankedTensorType>(op->getOperand(idx).getType()); rt && rt.hasStaticShape())
        inCap = rt.getNumElements();
    }
    if (inCap >= 0) {
      int64_t expIn = inCap / lanes + (inCap % lanes != 0);
      if (int64_t(in.low.size()) != expIn)
        return op->emitOpError("collective operand physical vector count does not match logical capacity");
    } else if (in.low.empty()) {
      return op->emitOpError("collective operand must be physical f16/f32/i32 (or i8/ui8 transport) vectors");
    }
    for (Value v : in.low) {
      auto vt = dyn_cast<VectorType>(v.getType());
      if (!vt || vt.getRank() != 1 || vt.getDimSize(0) != lanes ||
          (!vt.getElementType().isF16() && !vt.getElementType().isF32() && !vt.getElementType().isSignlessInteger(32) &&
           (isReduction || !vt.getElementType().isInteger(8))))
        return op->emitOpError("collective operand must have physical vector<L x f16|f32|i32>");
      flatIn.push_back(v);
    }
    inCounts.push_back(int64_t(in.low.size()));
  }

  SmallVector<Type> flatOutTypes;
  SmallVector<int64_t> outVecCounts;
  SmallVector<int64_t> outCapacities;
  outVecCounts.reserve(op->getNumResults());
  outCapacities.reserve(op->getNumResults());
  for (Value r : op->getResults()) {
    if (!allowedLogicalElem(r.getType()))
      return op->emitOpError("collective result element type is not supported");
    VectorType vt = deviceVector(b, lanes, r.getType());
    int64_t cap = shapes[index.ids.at(r)].capacity;
    if (cap < 0) {
      if (auto rvt = dyn_cast<VectorType>(r.getType()))
        cap = rvt.getNumElements();
      else if (auto rt = dyn_cast<RankedTensorType>(r.getType()); rt && rt.hasStaticShape())
        cap = rt.getNumElements();
      else
        cap = lanes;
    }
    int64_t numVecs = cap / lanes + (cap % lanes != 0);
    outCapacities.push_back(cap);
    outVecCounts.push_back(numVecs);
    flatOutTypes.append(size_t(numVecs), vt);
  }

  DenseI64ArrayAttr physCountsAttr;
  if (countsAttr && (name == "reduce_scatter" || name == "all_gather")) {
    const int64_t G = int64_t(physChips.size());
    SmallVector<int64_t> scaled(size_t(G), 0);
    int64_t cursor = 0;
    for (int64_t g = 0; g < G; ++g) {
      int64_t logCnt = countsAttr[size_t(g)];
      for (int64_t k = 0; k < logCnt; ++k) {
        scaled[size_t(g)] += (name == "all_gather") ? inCounts[size_t(cursor)] : outVecCounts[size_t(cursor)];
        ++cursor;
      }
    }
    physCountsAttr = b.getDenseI64ArrayAttr(scaled);
  } else if (name == "all_to_all") {
    const int64_t G = int64_t(physChips.size());
    if (G <= 0)
      return op->emitOpError("all_to_all requires at least one rank");
    const int64_t numPairs = G * G;
    SmallVector<int64_t> logCounts(size_t(numPairs), 0);
    if (countsAttr) {
      if (int64_t(countsAttr.size()) != numPairs)
        return op->emitOpError("all_to_all counts length must equal G*G");
      int64_t totalLog = 0;
      for (int64_t idx = 0; idx < numPairs; ++idx) {
        int64_t c = countsAttr[size_t(idx)];
        if (c < 0 || c > int64_t(inCounts.size()) - totalLog)
          return op->emitOpError("all_to_all counts exceed operand count");
        logCounts[size_t(idx)] = c;
        totalLog += c;
      }
      if (totalLog != int64_t(inCounts.size()))
        return op->emitOpError("all_to_all counts do not cover operands");
    } else {
      if (inCounts.empty() || int64_t(inCounts.size()) % numPairs != 0)
        return op->emitOpError("all_to_all operand count must be a positive multiple of G*G");
      const int64_t K = int64_t(inCounts.size()) / numPairs;
      if (auto vecAttr = proto.getAs<IntegerAttr>("vectors"); vecAttr && vecAttr.getInt() != K)
        return op->emitOpError("all_to_all protocol vectors count does not match operand arity");
      std::fill(logCounts.begin(), logCounts.end(), K);
    }

    SmallVector<int64_t> logInOff(size_t(numPairs), 0), logOutOff(size_t(numPairs), 0);
    int64_t inCursor = 0, outCursor = 0;
    for (int64_t src = 0; src < G; ++src)
      for (int64_t dst = 0; dst < G; ++dst) {
        logInOff[size_t(src * G + dst)] = inCursor;
        inCursor += logCounts[size_t(src * G + dst)];
      }
    for (int64_t dst = 0; dst < G; ++dst)
      for (int64_t src = 0; src < G; ++src) {
        logOutOff[size_t(dst * G + src)] = outCursor;
        outCursor += logCounts[size_t(src * G + dst)];
      }
    if (outCursor != int64_t(outVecCounts.size()))
      return op->emitOpError("all_to_all result count does not match logical counts");

    SmallVector<int64_t> scaled(size_t(numPairs), 0);
    for (int64_t src = 0; src < G; ++src)
      for (int64_t dst = 0; dst < G; ++dst) {
        int64_t pair = src * G + dst;
        int64_t cnt = logCounts[size_t(pair)];
        int64_t iBase = logInOff[size_t(pair)];
        int64_t oBase = logOutOff[size_t(dst * G + src)];
        for (int64_t k = 0; k < cnt; ++k) {
          int64_t iv = inCounts[size_t(iBase + k)];
          int64_t ov = outVecCounts[size_t(oBase + k)];
          if (iv != ov)
            return op->emitOpError("all_to_all physical vector count mismatch for (src=")
                   << src << ", dst=" << dst << ", k=" << k << ")";
          scaled[size_t(pair)] += iv;
        }
      }
    physCountsAttr = b.getDenseI64ArrayAttr(scaled);
  }

  const int64_t G = int64_t(physChips.size());
  if (G <= 0 || op->getNumOperands() == 0 || op->getNumResults() == 0)
    return op->emitOpError("collective requires positive rank count and logical operands/results");
  if (name == "all_reduce") {
    if (int64_t(inCounts.size()) % G != 0 || inCounts.size() != outVecCounts.size())
      return op->emitOpError("all_reduce logical operand/result count mismatch");
    for (size_t i = 0; i < inCounts.size(); ++i)
      if (inCounts[i] != outVecCounts[i])
        return op->emitOpError("all_reduce physical vector count mismatch at slot ") << i;
  } else if (name == "all_gather") {
    if (int64_t(outVecCounts.size()) != G * int64_t(inCounts.size()))
      return op->emitOpError("all_gather logical result count mismatch");
    if (countsAttr) {
      if (int64_t(countsAttr.size()) != G)
        return op->emitOpError("all_gather counts length must equal G");
      int64_t sum = 0;
      for (int64_t c : countsAttr.asArrayRef()) {
        if (c < 0 || c > int64_t(inCounts.size()) - sum)
          return op->emitOpError("all_gather counts invalid or exceed operand count");
        sum += c;
      }
      if (sum != int64_t(inCounts.size()))
        return op->emitOpError("all_gather counts sum does not match logical operand count");
    }
    const size_t V = inCounts.size();
    for (int64_t g = 0; g < G; ++g)
      for (size_t v = 0; v < V; ++v)
        if (outVecCounts[size_t(g) * V + v] != inCounts[v])
          return op->emitOpError("all_gather physical vector count mismatch for rank ") << g << ", slot " << v;
  } else if (name == "reduce_scatter") {
    if (int64_t(inCounts.size()) != G * int64_t(outVecCounts.size()))
      return op->emitOpError("reduce_scatter logical operand count mismatch");
    if (countsAttr) {
      if (int64_t(countsAttr.size()) != G)
        return op->emitOpError("reduce_scatter counts length must equal G");
      int64_t sum = 0;
      for (int64_t c : countsAttr.asArrayRef()) {
        if (c < 0 || c > int64_t(outVecCounts.size()) - sum)
          return op->emitOpError("reduce_scatter counts invalid or exceed result count");
        sum += c;
      }
      if (sum != int64_t(outVecCounts.size()))
        return op->emitOpError("reduce_scatter counts sum does not match logical result count");
    }
    const size_t V = outVecCounts.size();
    for (int64_t g = 0; g < G; ++g)
      for (size_t v = 0; v < V; ++v)
        if (inCounts[size_t(g) * V + v] != outVecCounts[v])
          return op->emitOpError("reduce_scatter physical vector count mismatch for rank ") << g << ", slot " << v;
  }

  if (flatIn.empty() && flatOutTypes.empty()) {
    if (name == "all_reduce" || name == "reduce_scatter") {
      if (!kindAttr || !treeAttr)
        return op->emitOpError(name) << " requires reduction kind and tree";
    } else if (name != "all_gather" && name != "all_to_all") {
      return op->emitOpError("unsupported collective '") << name << "'";
    }
    if (llvm::any_of(inCounts, [](int64_t c) { return c != 0; }) ||
        llvm::any_of(outVecCounts, [](int64_t c) { return c != 0; }) ||
        llvm::any_of(outCapacities, [](int64_t c) { return c != 0; }))
      return op->emitOpError("zero-capacity collective cannot carry physical vectors or non-zero capacity");
    DeviceResults outputs;
    outputs.reserve(op->getNumResults());
    for (size_t i = 0; i < op->getNumResults(); ++i) {
      DeviceTensor dt;
      dt.logical = op->getResult(i).getType();
      dt.capacity = 0;
      outputs.push_back(std::move(dt));
    }
    return outputs;
  }

  Operation *lowered = nullptr;
  if (name == "all_reduce") {
    if (!kindAttr || !treeAttr)
      return op->emitOpError("all_reduce requires reduction kind and tree");
    lowered = part::AllReduceOp::create(b, loc, flatOutTypes, flatIn, physChipsAttr, kindAttr, treeAttr, algoAttr)
                  .getOperation();
  } else if (name == "reduce_scatter") {
    if (!kindAttr || !treeAttr)
      return op->emitOpError("reduce_scatter requires reduction kind and tree");
    lowered = part::ReduceScatterOp::create(b, loc, flatOutTypes, flatIn, physChipsAttr, kindAttr, treeAttr,
                                            physCountsAttr, algoAttr)
                  .getOperation();
  } else if (name == "all_gather") {
    lowered = part::AllGatherOp::create(b, loc, flatOutTypes, flatIn, physChipsAttr, physCountsAttr, algoAttr)
                  .getOperation();
  } else if (name == "all_to_all") {
    lowered = part::AllToAllOp::create(b, loc, flatOutTypes, flatIn, physChipsAttr, physCountsAttr, algoAttr)
                  .getOperation();
  } else {
    return op->emitOpError("unsupported collective '") << name << "'";
  }

  DeviceResults outputs;
  outputs.reserve(op->getNumResults());
  size_t outCursor = 0;
  for (size_t i = 0; i < op->getNumResults(); ++i) {
    Value origRes = op->getResult(i);
    DeviceTensor dt;
    dt.logical = origRes.getType();
    dt.capacity = outCapacities[i];
    int64_t nVec = outVecCounts[i];
    for (int64_t v = 0; v < nVec; ++v)
      dt.low.push_back(lowered->getResult(outCursor++));
    outputs.push_back(std::move(dt));
  }
  return outputs;
}

} // namespace tspc::ir
