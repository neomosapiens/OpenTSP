#include "DeviceBlock.h"
#include "DeviceParameters.h"
#include "tspc/Source/SourceOps.h"
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
DeviceTensor scalar(Type elem, DeviceValue word) {
  DeviceTensor tensor;
  tensor.logical = RankedTensorType::get({}, elem);
  tensor.capacity = 1;
  tensor.append(word);
  return tensor;
}

DeviceValue zero(DeviceEmitter &device, Location loc, Type logical) {
  auto type = deviceVector(device.b, device.lanes, logical);
  auto elem = getElementTypeOrSelf(logical);
  Value empty = arith::ConstantOp::create(device.b, loc, device.b.getZeroAttr(type));
  return {empty, elem.isInteger(64) || elem.isF64() ? empty : Value()};
}

DeviceValue dim(const DeviceTensor &x, int64_t i, DeviceWords &words) {
  if (!x.dimensions.empty())
    return x.dimensions[i];
  return words.integer(cast<RankedTensorType>(x.logical).getDimSize(i));
}

int64_t axisAt(DeviceParameters &p, StringRef field, int64_t i, int64_t rank) {
  auto axes = p.list(field);
  if (axes && i >= int64_t(axes.size()))
    return -1;
  int64_t axis = axes ? axes[i] : 0;
  return axis < 0 ? axis + rank : axis;
}

DeviceValue lookupFlat(DeviceEmitter &device, OpBuilder &b, Location loc, int64_t lanes,
                       DeviceWords &words, const DeviceTensor &x, Value address, DeviceValue pad) {
  if (!x.capacity)
    return pad;
  DeviceValue result = pad;
  for (int64_t k = 0; k < x.capacity; ++k) {
    Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, address, words.constant(k));
    DeviceValue sample = x.read(device.moves, loc, SmallVector<int64_t>(lanes, k));
    result = words.select(hit, sample, result);
  }
  return result;
}

Value flattenRuntime(OpBuilder &b, Location loc, DeviceWords &words, ArrayRef<DeviceValue> dims,
                     ArrayRef<Value> coords) {
  Value address = words.constant(0);
  for (auto [d, c] : llvm::zip_equal(dims, coords)) {
    Value prod = arith::MulIOp::create(b, loc, address, d.low);
    address = arith::AddIOp::create(b, loc, prod, c);
  }
  return address;
}

static bool validStringTensor(const DeviceTensor &t, int64_t lanes) {
  if (t.stringCapacity < 1 || t.capacity < 0 || (t.capacity > 0 && t.stringCapacity > INT64_MAX / t.capacity))
    return false;
  int64_t bytes = t.capacity * t.stringCapacity;
  return int64_t(t.low.size()) == (bytes + lanes - 1) / lanes &&
         int64_t(t.stringLengths.size()) == (t.capacity + lanes - 1) / lanes && t.high.empty();
}

static Value lookupWordVec(DeviceEmitter &device, OpBuilder &b, Location loc, int64_t lanes, DeviceWords &words,
                           ArrayRef<Value> vecs, int64_t count, Value address) {
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  Value result = arith::ConstantOp::create(b, loc, b.getZeroAttr(i32Vec));
  if (count <= 0)
    return result;
  for (int64_t k = 0; k < count; ++k) {
    Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, address, words.constant(k));
    Value sample = device.moves.take(loc, vecs, SmallVector<int64_t>(lanes, k));
    result = arith::SelectOp::create(b, loc, hit, sample, result);
  }
  return result;
}

static Value lookupStringBytes(DeviceEmitter &device, OpBuilder &b, Location loc, int64_t lanes, DeviceWords &words,
                               const DeviceTensor &src, Value elemAddress, ArrayRef<int64_t> byteIdx) {
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  Value i32Zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(i32Vec));
  if (src.capacity <= 0)
    return i32Zero;
  SmallVector<bool> valid(lanes, false);
  bool anyValid = false, allValid = true;
  for (int64_t l = 0; l < lanes; ++l) {
    if (byteIdx[l] >= 0 && byteIdx[l] < src.stringCapacity) {
      valid[l] = true;
      anyValid = true;
    } else {
      allValid = false;
    }
  }
  if (!anyValid)
    return i32Zero;
  Value validMask = allValid ? Value()
                             : arith::ConstantOp::create(
                                   b, loc, DenseElementsAttr::get(VectorType::get({lanes}, b.getI1Type()),
                                                                  ArrayRef<bool>(valid)));
  Value result = i32Zero;
  SmallVector<int64_t> offs(lanes, 0);
  for (int64_t k = 0; k < src.capacity; ++k) {
    for (int64_t l = 0; l < lanes; ++l)
      offs[l] = valid[l] ? k * src.stringCapacity + byteIdx[l] : 0;
    Value raw = device.moves.take(loc, src.low, offs);
    if (validMask)
      raw = arith::SelectOp::create(b, loc, validMask, raw, i32Zero);
    Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, elemAddress, words.constant(k));
    result = arith::SelectOp::create(b, loc, hit, raw, result);
  }
  return result;
}

static FailureOr<DeviceTensor> maskStringTensor(Operation *op, OpBuilder &b, Location loc, int64_t lanes,
                                                DeviceWords &words, const DeviceTensor &sample, Value live) {
  if (!validStringTensor(sample, lanes))
    return op->emitOpError("invalid string vector result binding");
  DeviceTensor masked;
  masked.logical = sample.logical;
  masked.capacity = sample.capacity;
  masked.dimensions = sample.dimensions;
  masked.dimBounds = sample.dimBounds;
  masked.stringCapacity = sample.stringCapacity;
  Value mask = words.mask(live);
  Value i32Zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(VectorType::get({lanes}, b.getI32Type())));
  for (Value v : sample.stringLengths)
    masked.stringLengths.push_back(arith::SelectOp::create(b, loc, mask, v, i32Zero));
  for (Value v : sample.low)
    masked.low.push_back(arith::SelectOp::create(b, loc, mask, v, i32Zero));
  return masked;
}

// Extract a dense runtime-indexed slice along `axis` at logical index `which`
// (for dynamic tensors whose non-scan axes or scan axis are packed compactly).
FailureOr<DeviceTensor> sliceRuntimeAxis(Operation *op, DeviceEmitter &device, OpBuilder &b, int64_t lanes,
                                         DeviceWords &words, const DeviceTensor &x, int64_t axis, Value whichVec,
                                         ArrayRef<int64_t> sliceCaps, Value live) {
  auto loc = op->getLoc();
  auto xt = cast<RankedTensorType>(x.logical);
  SmallVector<int64_t> sliceLogicalShape(xt.getShape());
  sliceLogicalShape.erase(sliceLogicalShape.begin() + axis);
  auto sliceType = RankedTensorType::get(sliceLogicalShape, xt.getElementType());
  DeviceTensor out;
  out.logical = sliceType;
  int64_t cap = llvm::is_contained(sliceCaps, 0) ? 0 : 1;
  for (int64_t d : sliceCaps) {
    if (d < 0 || llvm::MulOverflow(cap, d, cap) || cap > INT32_MAX)
      return op->emitOpError("invalid scan slice volume");
  }
  out.capacity = cap;
  SmallVector<DeviceValue, 4> inDims, outDims;
  for (int64_t d = 0; d < xt.getRank(); ++d) {
    DeviceValue dv = dim(x, d, words);
    inDims.push_back(dv);
    if (d != axis)
      outDims.push_back(dv);
  }
  if (!sliceType.hasStaticShape())
    out.dimensions = outDims;
  if (int64_t(x.dimBounds.size()) == xt.getRank()) {
    for (int64_t d = 0; d < xt.getRank(); ++d)
      if (d != axis)
        out.dimBounds.push_back(x.dimBounds[d]);
  }
  DeviceValue outVol = out.volume(words);
  Value liveMask = live ? words.mask(live) : Value();
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  auto computeFlat = [&](Value elemPos) -> std::pair<Value, Value> {
    Value rest = elemPos;
    SmallVector<Value, 4> outCoords(outDims.size());
    for (int64_t j = int64_t(outDims.size()) - 1; j > 0; --j)
      std::tie(rest, outCoords[j]) = splitOffset(b, loc, words, rest, outDims[j].low, std::max<int64_t>(cap, 1));
    if (!outCoords.empty())
      outCoords.front() = rest;
    SmallVector<Value, 4> inCoords(outCoords);
    inCoords.insert(inCoords.begin() + axis, whichVec);
    Value flat = flattenRuntime(b, loc, words, inDims, inCoords);
    Value inRange = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, elemPos, outVol.low);
    if (liveMask)
      inRange = arith::AndIOp::create(b, loc, inRange, liveMask);
    return {flat, inRange};
  };
  if (isa<source::StringType>(xt.getElementType())) {
    if (!validStringTensor(x, lanes))
      return op->emitOpError("invalid string vector result binding");
    int64_t sc = x.stringCapacity;
    int64_t totalBytes = 0;
    if (cap > 0 && (llvm::MulOverflow(cap, sc, totalBytes) || totalBytes > INT32_MAX))
      return op->emitOpError("invalid scan string storage volume");
    out.stringCapacity = sc;
    if (cap == 0)
      return out;
    Value i32Zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(i32Vec));
    for (int64_t start = 0; start < cap; start += lanes) {
      SmallVector<int32_t> posArr(lanes);
      for (int64_t l = 0; l < lanes; ++l)
        posArr[l] = int32_t(std::min(start + l, cap));
      Value pos = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(posArr)));
      auto [flat, inRange] = computeFlat(pos);
      Value lenVal = lookupWordVec(device, b, loc, lanes, words, x.stringLengths, x.capacity, flat);
      out.stringLengths.push_back(arith::SelectOp::create(b, loc, inRange, lenVal, i32Zero));
    }
    for (int64_t bStart = 0; bStart < totalBytes; bStart += lanes) {
      SmallVector<int32_t> elemArr(lanes);
      SmallVector<int64_t> byteArr(lanes);
      for (int64_t l = 0; l < lanes; ++l) {
        int64_t bPos = bStart + l;
        if (bPos < totalBytes) {
          elemArr[l] = int32_t(bPos / sc);
          byteArr[l] = bPos % sc;
        } else {
          elemArr[l] = int32_t(cap);
          byteArr[l] = -1;
        }
      }
      Value elemPos = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(elemArr)));
      auto [flat, inRange] = computeFlat(elemPos);
      Value byteVal = lookupStringBytes(device, b, loc, lanes, words, x, flat, byteArr);
      out.low.push_back(arith::SelectOp::create(b, loc, inRange, byteVal, i32Zero));
    }
    return out;
  }
  DeviceValue pad = zero(device, loc, sliceType);
  for (int64_t start = 0; start < cap; start += lanes) {
    SmallVector<int32_t> posArr(lanes);
    for (int64_t l = 0; l < lanes; ++l)
      posArr[l] = int32_t(std::min(start + l, cap));
    Value pos = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(posArr)));
    auto [flat, inRange] = computeFlat(pos);
    DeviceValue val = lookupFlat(device, b, loc, lanes, words, x, flat, pad);
    out.append(words.select(inRange, val, pad));
  }
  return out;
}
} // namespace

Value DeviceBlock::control(Operation *op, const DeviceTensor &input) {
  if (input.capacity != 1 || input.low.size() != 1)
    return {};
  return device.moves.take(op->getLoc(), input.low, SmallVector<int64_t>(lanes, 0));
}

FailureOr<DeviceTensor> DeviceBlock::join(Operation *op, Type type, Value condition,
                                           const DeviceTensor &yes, const DeviceTensor &no) {
  if (auto tup = dyn_cast<TupleType>(type)) {
    if (!yes.aggregate || !no.aggregate || yes.aggregate->items.size() != tup.size() ||
        no.aggregate->items.size() != tup.size())
      return op->emitOpError("inconsistent physical tuple control result");
    DeviceWords words(b, op->getLoc(), lanes);
    auto members = std::make_shared<DeviceAggregate>();
    members->count = words.integer(tup.size());
    members->fixed = true;
    for (auto [elemType, yItem, nItem] : llvm::zip_equal(tup.getTypes(), yes.aggregate->items, no.aggregate->items)) {
      auto joined = join(op, elemType, condition, yItem, nItem);
      if (failed(joined))
        return failure();
      members->items.push_back(std::move(*joined));
    }
    DeviceTensor out;
    out.logical = type;
    out.aggregate = std::move(members);
    return out;
  }
  if (isa<source::OptionalType, source::SequenceType>(type) || yes.aggregate || no.aggregate) {
    if (!isa<source::OptionalType, source::SequenceType>(type) || !yes.aggregate || !no.aggregate ||
        !compatibleContainerType(yes.logical, type) || !compatibleContainerType(no.logical, type))
      return op->emitOpError("inconsistent physical control result");
    auto loc = op->getLoc();
    DeviceWords words(b, loc, lanes);
    Value take = words.mask(condition);
    auto zeroLike = [&](auto &self, const DeviceTensor &proto) -> DeviceTensor {
      DeviceTensor z;
      z.logical = proto.logical;
      if (proto.aggregate) {
        auto agg = std::make_shared<DeviceAggregate>();
        agg->count = words.integer(0);
        agg->fixed = false;
        for (const auto &child : proto.aggregate->items)
          agg->items.push_back(self(self, child));
        z.aggregate = std::move(agg);
        return z;
      }
      z.capacity = proto.capacity;
      if (isa<source::StringType>(getElementTypeOrSelf(proto.logical))) {
        z.stringCapacity = proto.stringCapacity;
        if (z.stringCapacity >= 1 && (z.capacity == 0 || z.stringCapacity <= INT64_MAX / z.capacity)) {
          Value i32Zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(VectorType::get({lanes}, b.getI32Type())));
          int64_t totalBytes = z.capacity * z.stringCapacity;
          z.low.assign((totalBytes + lanes - 1) / lanes, i32Zero);
          z.stringLengths.assign((z.capacity + lanes - 1) / lanes, i32Zero);
        }
      } else {
        auto pad = zero(device, loc, proto.logical);
        for (int64_t start = 0; start < z.capacity; start += lanes)
          z.append(pad);
      }
      if (isa<UnrankedTensorType>(proto.logical)) {
        int64_t envRank = proto.rank.high ? int64_t(proto.dimensions.size()) : DeviceTensor::kMaxUnrankedRank;
        z.rank = words.integer(0);
        z.dimensions.assign(envRank, words.integer(1));
      } else {
        auto rt = cast<RankedTensorType>(proto.logical);
        if (!rt.hasStaticShape())
          for (int64_t d = 0; d < rt.getRank(); ++d)
            z.dimensions.push_back(rt.isDynamicDim(d) ? words.integer(0) : words.integer(rt.getDimSize(d)));
      }
      return z;
    };
    auto members = std::make_shared<DeviceAggregate>();
    members->count = words.select(take, yes.aggregate->count, no.aggregate->count);
    members->fixed = yes.aggregate->fixed && no.aggregate->fixed &&
                     yes.aggregate->items.size() == no.aggregate->items.size();
    Type declElem = isa<source::SequenceType>(type) ? cast<source::SequenceType>(type).getElementType()
                                                    : cast<source::OptionalType>(type).getElementType();
    size_t count = std::max(yes.aggregate->items.size(), no.aggregate->items.size());
    for (size_t i = 0; i < count; ++i) {
      if (i < yes.aggregate->items.size() && i < no.aggregate->items.size()) {
        const auto &yi = yes.aggregate->items[i], &ni = no.aggregate->items[i];
        Type childType;
        if (yi.aggregate && ni.aggregate) {
          if (!compatibleContainerType(yi.logical, ni.logical))
            return op->emitOpError("inconsistent physical control result");
          childType = isa<source::OptionalType, source::SequenceType>(declElem)
                          ? declElem
                          : commonTensorType(yi.logical, ni.logical);
        } else if (!yi.aggregate && !ni.aggregate) {
          if (getElementTypeOrSelf(yi.logical) != getElementTypeOrSelf(ni.logical))
            return op->emitOpError("inconsistent physical control result");
          childType = isa<UnrankedTensorType>(declElem)
                          ? Type(UnrankedTensorType::get(getElementTypeOrSelf(yi.logical)))
                          : commonTensorType(yi.logical, ni.logical);
        } else {
          return op->emitOpError("inconsistent physical control result");
        }
        auto joined = join(op, childType, condition, yi, ni);
        if (failed(joined))
          return failure();
        members->items.push_back(std::move(*joined));
      } else {
        const auto &present = i < yes.aggregate->items.size() ? yes.aggregate->items[i] : no.aggregate->items[i];
        DeviceTensor absent = zeroLike(zeroLike, present);
        const DeviceTensor &yArg = i < yes.aggregate->items.size() ? present : absent;
        const DeviceTensor &nArg = i < yes.aggregate->items.size() ? absent : present;
        Type childType = isa<UnrankedTensorType>(declElem) ? declElem : present.logical;
        auto joined = join(op, childType, condition, yArg, nArg);
        if (failed(joined))
          return failure();
        members->items.push_back(std::move(*joined));
      }
    }
    DeviceTensor result;
    bool anyUnranked = isa<UnrankedTensorType>(declElem) ||
                       llvm::any_of(members->items, [](const DeviceTensor &it) {
                         return isa<UnrankedTensorType>(it.logical);
                       });
    if (anyUnranked) {
      Type unranked = UnrankedTensorType::get(getElementTypeOrSelf(declElem));
      for (auto &it : members->items)
        it = coerceContainer(std::move(it), unranked, words);
      result.logical = isa<source::SequenceType>(type) ? Type(source::SequenceType::get(type.getContext(), unranked))
                                                       : Type(source::OptionalType::get(type.getContext(), unranked));
    } else if (!members->items.empty()) {
      Type itemType = members->items.front().logical;
      for (size_t i = 1; i < members->items.size(); ++i)
        itemType = commonTensorType(itemType, members->items[i].logical);
      if (isa<UnrankedTensorType>(itemType)) {
        for (auto &it : members->items)
          it = coerceContainer(std::move(it), itemType, words);
      }
      result.logical = isa<source::SequenceType>(type) ? Type(source::SequenceType::get(type.getContext(), itemType))
                                                       : Type(source::OptionalType::get(type.getContext(), itemType));
    } else {
      result.logical = type;
    }
    result.aggregate = std::move(members);
    return result;
  }
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  Value take = words.mask(condition);
  auto joinStringPayloads = [&](DeviceTensor &result) -> LogicalResult {
    auto validStr = [&](const DeviceTensor &t) {
      if (t.stringCapacity < 1 || t.capacity < 0 || (t.capacity > 0 && t.stringCapacity > INT64_MAX / t.capacity))
        return false;
      int64_t bytes = t.capacity * t.stringCapacity;
      return int64_t(t.low.size()) == (bytes + lanes - 1) / lanes &&
             int64_t(t.stringLengths.size()) == (t.capacity + lanes - 1) / lanes && t.high.empty();
    };
    if (!validStr(yes) || !validStr(no))
      return op->emitOpError("invalid string vector result binding");
    int64_t outStrCap = std::max(yes.stringCapacity, no.stringCapacity);
    if (outStrCap < 1 || (result.capacity > 0 && outStrCap > INT64_MAX / result.capacity))
      return op->emitOpError("invalid string vector result binding");
    result.stringCapacity = outStrCap;
    if (result.capacity == 0)
      return success();
    auto i32Vec = VectorType::get({lanes}, b.getI32Type());
    Value i32Zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(i32Vec));
    for (int64_t start = 0; start < result.capacity; start += lanes) {
      auto readLen = [&](const DeviceTensor &tensor) -> Value {
        if (start >= tensor.capacity)
          return i32Zero;
        Value v = tensor.stringLengths[start / lanes];
        int64_t count = tensor.capacity - start;
        if (count < lanes && tensor.capacity < result.capacity)
          return arith::SelectOp::create(b, loc, device.laneMask(loc, 0, count), v, i32Zero);
        return v;
      };
      result.stringLengths.push_back(arith::SelectOp::create(b, loc, take, readLen(yes), readLen(no)));
    }
    int64_t totalBytes = result.capacity * outStrCap;
    if (yes.stringCapacity == no.stringCapacity) {
      for (int64_t start = 0; start < totalBytes; start += lanes) {
        auto readByte = [&](const DeviceTensor &tensor) -> Value {
          int64_t tBytes = tensor.capacity * outStrCap;
          if (start >= tBytes)
            return i32Zero;
          Value v = tensor.low[start / lanes];
          int64_t count = tBytes - start;
          if (count < lanes && tBytes < totalBytes)
            return arith::SelectOp::create(b, loc, device.laneMask(loc, 0, count), v, i32Zero);
          return v;
        };
        result.low.push_back(arith::SelectOp::create(b, loc, take, readByte(yes), readByte(no)));
      }
      return success();
    }
    auto i1Vec = VectorType::get({lanes}, b.getI1Type());
    for (int64_t start = 0; start < totalBytes; start += lanes) {
      auto readRepacked = [&](const DeviceTensor &tensor) -> Value {
        SmallVector<int64_t> offs(lanes, 0);
        SmallVector<bool> valid(lanes, false);
        bool anyValid = false, allValid = true;
        for (int64_t l = 0; l < lanes; ++l) {
          if (l < totalBytes - start) {
            int64_t pos = start + l;
            int64_t elemIdx = pos / outStrCap, byteIdx = pos % outStrCap;
            if (elemIdx < tensor.capacity && byteIdx < tensor.stringCapacity) {
              valid[l] = true;
              anyValid = true;
              offs[l] = elemIdx * tensor.stringCapacity + byteIdx;
              continue;
            }
          }
          allValid = false;
        }
        if (!anyValid)
          return i32Zero;
        Value raw = device.moves.take(loc, tensor.low, offs);
        if (allValid)
          return raw;
        Value mask = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i1Vec, ArrayRef<bool>(valid)));
        return arith::SelectOp::create(b, loc, mask, raw, i32Zero);
      };
      result.low.push_back(arith::SelectOp::create(b, loc, take, readRepacked(yes), readRepacked(no)));
    }
    return success();
  };
  auto dest = dyn_cast<RankedTensorType>(type);
  auto a = dyn_cast<RankedTensorType>(yes.logical), c = dyn_cast<RankedTensorType>(no.logical);
  if (dest && ((a && a.getRank() != dest.getRank()) || (c && c.getRank() != dest.getRank())))
    return op->emitOpError("inconsistent physical control result");
  if (!dest || !a || !c || a.getRank() != c.getRank()) {
    auto ta = dyn_cast<TensorType>(yes.logical), tc = dyn_cast<TensorType>(no.logical), td = dyn_cast<TensorType>(type);
    if (!ta || !tc || !td || ta.getElementType() != td.getElementType() || tc.getElementType() != td.getElementType())
      return op->emitOpError("inconsistent physical control result");
    if ((!a && !yes.rank.high) || (!c && !no.rank.high))
      return op->emitOpError("inconsistent physical control result");
    int64_t rY = a ? a.getRank() : int64_t(yes.dimensions.size());
    int64_t rN = c ? c.getRank() : int64_t(no.dimensions.size());
    int64_t envRank = std::max(rY, rN);
    DeviceTensor result;
    result.logical = UnrankedTensorType::get(td.getElementType());
    result.capacity = std::max(yes.capacity, no.capacity);
    DeviceValue rkY = a ? words.integer(a.getRank()) : yes.rank;
    DeviceValue rkN = c ? words.integer(c.getRank()) : no.rank;
    result.rank = words.select(take, rkY, rkN);
    auto dimAt = [&](const DeviceTensor &t, RankedTensorType rt, int64_t axis) {
      if (!rt)
        return axis < int64_t(t.dimensions.size()) ? t.dimensions[axis] : words.integer(1);
      return axis < rt.getRank() ? dim(t, axis, words) : words.integer(1);
    };
    for (int64_t d = 0; d < envRank; ++d)
      result.dimensions.push_back(words.select(take, dimAt(yes, a, d), dimAt(no, c, d)));
    if (isa<source::StringType>(td.getElementType())) {
      if (failed(joinStringPayloads(result)))
        return failure();
      return result;
    }
    auto pad = zero(device, loc, result.logical);
    for (int64_t start = 0; start < result.capacity; start += lanes) {
      auto read = [&](const DeviceTensor &tensor) -> DeviceValue {
        if (start >= tensor.capacity)
          return pad;
        auto value = tensor.at(start / lanes);
        int64_t count = tensor.capacity - start;
        if (count < lanes && tensor.capacity < result.capacity)
          return words.select(device.laneMask(loc, 0, count), value, pad);
        return value;
      };
      result.append(words.select(take, read(yes), read(no)));
    }
    return result;
  }
  if (a.getRank() != dest.getRank() || c.getRank() != dest.getRank() ||
      a.getElementType() != dest.getElementType() || c.getElementType() != dest.getElementType())
    return op->emitOpError("inconsistent physical control result");
  DeviceTensor result;
  result.logical = type;
  result.capacity = std::max(yes.capacity, no.capacity);
  auto hasSoundBound = [](const DeviceTensor &t, RankedTensorType rt, int64_t axis) {
    if (!rt.isDynamicDim(axis))
      return true;
    if (int64_t(t.dimBounds.size()) == rt.getRank() && t.dimBounds[axis].first >= 0 &&
        t.dimBounds[axis].first <= t.dimBounds[axis].second && t.dimBounds[axis].second <= INT32_MAX)
      return true;
    if (t.capacity <= 0)
      return false;
    // Volume capacity bounds axis `axis` only when every companion axis is provably >= 1.
    for (int64_t k = 0; k < rt.getRank(); ++k) {
      if (k == axis)
        continue;
      if (rt.isDynamicDim(k)) {
        if (int64_t(t.dimBounds.size()) != rt.getRank() || t.dimBounds[k].first < 1 ||
            t.dimBounds[k].first > t.dimBounds[k].second)
          return false;
      } else if (rt.getDimSize(k) < 1) {
        return false;
      }
    }
    return true;
  };
  bool allBoundsSound = !dest.hasStaticShape();
  for (int64_t i = 0; allBoundsSound && i < dest.getRank(); ++i)
    allBoundsSound = hasSoundBound(yes, a, i) && hasSoundBound(no, c, i);
  for (int64_t i = 0; i < dest.getRank(); ++i) {
    if (dest.isDynamicDim(i)) {
      if ((a.isDynamicDim(i) && yes.dimensions.empty()) || (c.isDynamicDim(i) && no.dimensions.empty()))
        return op->emitOpError("unbound control result dimension");
      result.dimensions.push_back(words.select(take, dim(yes, i, words), dim(no, i, words)));
      if (allBoundsSound)
        result.dimBounds.push_back({std::min(yes.least(i), no.least(i)), std::max(yes.limit(i), no.limit(i))});
    } else {
      if (a.getDimSize(i) != dest.getDimSize(i) || c.getDimSize(i) != dest.getDimSize(i))
        return op->emitOpError("control result conflicts with declared size");
      if (!dest.hasStaticShape()) {
        int64_t k = dest.getDimSize(i);
        result.dimensions.push_back(words.integer(k));
        if (allBoundsSound)
          result.dimBounds.push_back({k, k});
      }
    }
  }
  if (isa<source::StringType>(dest.getElementType())) {
    if (failed(joinStringPayloads(result)))
      return failure();
    return result;
  }
  auto pad = zero(device, loc, type);
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    auto read = [&](const DeviceTensor &tensor) -> DeviceValue {
      if (start >= tensor.capacity)
        return pad;
      auto value = tensor.at(start / lanes);
      int64_t count = tensor.capacity - start;
      if (count < lanes && tensor.capacity < result.capacity)
        return words.select(device.laneMask(loc, 0, count), value, pad);
      return value;
    };
    result.append(words.select(take, read(yes), read(no)));
  }
  return result;
}

Lowered DeviceBlock::branch(Operation *op, ArrayRef<DeviceTensor> inputs) {
  if (inputs.front().integers && inputs.front().integers.size() == 2) {
    int taken = inputs.front().integers[1] ? 1 : 0;
    return run(op->getRegion(taken).front(), {});
  }
  Value take = control(op, inputs.front());
  if (!take)
    return op->emitOpError("missing device branch predicate");
  DeviceWords words(b, op->getLoc(), lanes);
  Value skip = arith::SubIOp::create(b, op->getLoc(), words.constant(1), take);
  // Region labels and the order else, then are checked by BranchOp.
  auto no = run(op->getRegion(0).front(), {}, skip);
  if (failed(no))
    return failure();
  auto yes = run(op->getRegion(1).front(), {}, take);
  if (failed(yes))
    return failure();
  DeviceResults result;
  for (auto [slot, v] : llvm::enumerate(op->getResults())) {
    auto selected = join(op, shapes[index.ids.at(v)].type, take, (*yes)[slot], (*no)[slot]);
    if (failed(selected))
      return failure();
    result.push_back(std::move(*selected));
  }
  return result;
}

static std::optional<SmallVector<std::tuple<DeviceValue, int64_t, int64_t>, 4>> reifySymbolicBodyShape(
    Value root, Block &body, DeviceWords &words, const DenseMap<Value, DeviceTensor> &bound,
    llvm::function_ref<std::optional<SmallVector<std::tuple<DeviceValue, int64_t, int64_t>, 4>>(unsigned)> resolveArg) {
  using SymDim = std::tuple<DeviceValue, int64_t, int64_t>; // (value, cap or -1, const or -1)
  using SymShape = SmallVector<SymDim, 4>;
  auto fromTensor = [&](const DeviceTensor &t, int64_t skipAxis = -1) -> std::optional<SymShape> {
    auto rt = dyn_cast_if_present<RankedTensorType>(t.logical);
    if (!rt || t.aggregate)
      return std::nullopt;
    SymShape out;
    for (int64_t d = 0; d < rt.getRank(); ++d) {
      if (d == skipAxis)
        continue;
      if (!rt.isDynamicDim(d)) {
        int64_t k = rt.getDimSize(d);
        out.emplace_back(words.integer(k), k, k);
      } else if (d < int64_t(t.dimensions.size()) && t.dimensions[d].low) {
        int64_t lo = t.least(d), hi = t.limit(d);
        int64_t cst = (lo == hi && lo >= 0) ? lo : -1;
        out.emplace_back(t.dimensions[d], hi, cst);
      } else {
        return std::nullopt;
      }
    }
    return out;
  };
  auto staticShape = [&](RankedTensorType rt) -> std::optional<SymShape> {
    if (!rt || !rt.hasStaticShape())
      return std::nullopt;
    SymShape out;
    for (int64_t k : rt.getShape()) {
      if (k < 0)
        return std::nullopt;
      out.emplace_back(words.integer(k), k, k);
    }
    return out;
  };
  DenseMap<Value, std::optional<SymShape>> memo;
  SmallPtrSet<Value, 16> visiting;
  std::function<std::optional<SymShape>(Value, unsigned)> go =
      [&](Value v, unsigned depth) -> std::optional<SymShape> {
    if (!v || depth > 32)
      return std::nullopt;
    if (auto it = memo.find(v); it != memo.end())
      return it->second;
    if (!visiting.insert(v).second)
      return std::nullopt;
    auto finish = [&](std::optional<SymShape> res) -> std::optional<SymShape> {
      visiting.erase(v);
      memo[v] = res;
      return res;
    };
    if (auto arg = dyn_cast<BlockArgument>(v); arg && arg.getOwner() == &body)
      return finish(resolveArg(arg.getArgNumber()));
    if (auto it = bound.find(v); it != bound.end())
      return finish(fromTensor(it->second));
    Operation *def = v.getDefiningOp();
    if (!def)
      return finish(std::nullopt);
    auto resType = dyn_cast<RankedTensorType>(v.getType());
    // Pure LiteralOp (local or captured constant; never executes effects).
    if (isa<kernel::LiteralOp>(def))
      return finish(staticShape(resType));
    if (def->getNumRegions() != 0 || def->getBlock() != &body)
      return finish(std::nullopt);
    StringRef opName = def->getName().getStringRef();
    StringRef code = singleStep(def);
    DeviceParameters dp(def);

    // Identity wrapper.
    if (opName == "tsp_struct.view" && def->getNumOperands() == 1)
      return finish(go(def->getOperand(0), depth + 1));

    // Pure elementwise / broadcast MapOp (never executes body math).
    if (isa<kernel::MapOp>(def) && def->getNumOperands() >= 1) {
      SmallVector<SymShape, 4> opShapes;
      int64_t outRank = 0;
      for (Value opnd : def->getOperands()) {
        auto sh = go(opnd, depth + 1);
        if (!sh)
          return finish(staticShape(resType));
        outRank = std::max<int64_t>(outRank, sh->size());
        opShapes.push_back(std::move(*sh));
      }
      if (resType && resType.getRank() != outRank)
        return finish(std::nullopt);
      SymShape out;
      for (int64_t d = 0; d < outRank; ++d) {
        SymDim cur{words.integer(1), 1, 1};
        bool resolved = true;
        for (const auto &sh : opShapes) {
          int64_t skip = outRank - int64_t(sh.size());
          if (d < skip)
            continue;
          const auto &sd = sh[d - skip];
          if (std::get<2>(sd) == 1)
            continue;
          if (std::get<2>(cur) == 1) {
            cur = sd;
            continue;
          }
          int64_t c0 = std::get<2>(cur), c1 = std::get<2>(sd);
          if (c0 >= 0 && c1 >= 0) {
            if (c0 != c1) {
              resolved = false;
              break;
            }
            continue;
          }
          if (std::get<0>(cur).low == std::get<0>(sd).low && std::get<0>(cur).high == std::get<0>(sd).high) {
            int64_t cap = (std::get<1>(cur) >= 0 && std::get<1>(sd) >= 0)
                              ? std::min(std::get<1>(cur), std::get<1>(sd))
                              : std::max(std::get<1>(cur), std::get<1>(sd));
            std::get<1>(cur) = cap;
            continue;
          }
          resolved = false;
          break;
        }
        if (!resolved) {
          if (resType && !resType.isDynamicDim(d)) {
            int64_t k = resType.getDimSize(d);
            out.emplace_back(words.integer(k), k, k);
            continue;
          }
          return finish(std::nullopt);
        }
        out.push_back(cur);
      }
      return finish(out);
    }

    // Pure ReindexOp shape transfers.
    if (isa<kernel::ReindexOp>(def) && def->getNumOperands() >= 1) {
      if (code == "permute") {
        auto inSh = go(def->getOperand(0), depth + 1);
        if (!inSh)
          return finish(staticShape(resType));
        int64_t r = int64_t(inSh->size());
        SmallVector<int64_t, 8> perm;
        if (auto pAttr = dp.list("perm"))
          perm.assign(pAttr.asArrayRef().begin(), pAttr.asArrayRef().end());
        else
          for (int64_t d = r - 1; d >= 0; --d)
            perm.push_back(d);
        if (int64_t(perm.size()) != r)
          return finish(std::nullopt);
        SmallVector<bool, 8> seen(r, false);
        SymShape out;
        for (int64_t pIdx : perm) {
          if (pIdx < 0 || pIdx >= r || seen[pIdx])
            return finish(std::nullopt);
          seen[pIdx] = true;
          out.push_back((*inSh)[pIdx]);
        }
        return finish(out);
      }
      if (code == "insert_units" || code == "drop_units") {
        auto inSh = go(def->getOperand(0), depth + 1);
        if (!inSh)
          return finish(staticShape(resType));
        int64_t inRank = int64_t(inSh->size());
        SmallVector<int64_t, 8> axes;
        if (auto aAttr = dp.list("axes"))
          axes.assign(aAttr.asArrayRef().begin(), aAttr.asArrayRef().end());
        else if (auto vals = dp.integers(1); succeeded(vals))
          axes.assign(vals->begin(), vals->end());
        if (code == "insert_units") {
          int64_t outRank = inRank + int64_t(axes.size());
          SmallVector<bool, 8> isUnit(outRank, false);
          for (int64_t a : axes) {
            if (a < 0)
              a += outRank;
            if (a < 0 || a >= outRank || isUnit[a])
              return finish(std::nullopt);
            isUnit[a] = true;
          }
          SymShape out;
          int64_t j = 0;
          for (int64_t d = 0; d < outRank; ++d)
            out.push_back(isUnit[d] ? SymDim{words.integer(1), 1, 1} : (*inSh)[j++]);
          return finish(out);
        }
        // drop_units
        SmallVector<bool, 8> drop(inRank, false);
        if (axes.empty()) {
          for (int64_t d = 0; d < inRank; ++d) {
            int64_t c = std::get<2>((*inSh)[d]);
            if (c < 0)
              return finish(std::nullopt);
            drop[d] = (c == 1);
          }
        } else {
          for (int64_t a : axes) {
            if (a < 0)
              a += inRank;
            if (a < 0 || a >= inRank || drop[a])
              return finish(std::nullopt);
            drop[a] = true;
          }
        }
        SymShape out;
        for (int64_t d = 0; d < inRank; ++d)
          if (!drop[d])
            out.push_back((*inSh)[d]);
        return finish(out);
      }
      if (code == "segment") {
        SmallVector<SymShape, 4> opShapes;
        for (Value opnd : def->getOperands()) {
          auto sh = go(opnd, depth + 1);
          if (!sh)
            return finish(staticShape(resType));
          opShapes.push_back(std::move(*sh));
        }
        int64_t r = int64_t(opShapes[0].size());
        int64_t axis = dp.integer("axis", 0);
        if (axis < 0)
          axis += r;
        if (axis < 0 || axis >= r)
          return finish(std::nullopt);
        for (const auto &sh : opShapes)
          if (int64_t(sh.size()) != r)
            return finish(std::nullopt);
        SymShape out;
        for (int64_t d = 0; d < r; ++d) {
          if (d == axis) {
            DeviceValue sumVal = words.integer(0);
            int64_t sumCap = 0, sumCst = 0;
            bool allCst = true;
            for (const auto &sh : opShapes) {
              int64_t cap = std::get<1>(sh[d]);
              if (cap < 0 || llvm::AddOverflow(sumCap, cap, sumCap))
                return finish(std::nullopt);
              sumVal = words.plus(sumVal, std::get<0>(sh[d]));
              int64_t cst = std::get<2>(sh[d]);
              if (cst < 0 || llvm::AddOverflow(sumCst, cst, sumCst))
                allCst = false;
            }
            out.emplace_back(sumVal, sumCap, allCst ? sumCst : -1);
          } else {
            out.push_back(opShapes[0][d]);
          }
        }
        return finish(out);
      }
      if (code == "linear" || code == "broadcast") {
        if (auto st = staticShape(resType))
          return finish(st);
        auto inSh = go(def->getOperand(0), depth + 1);
        auto req = dp.integers(1);
        if (!inSh || failed(req))
          return finish(std::nullopt);
        if (code == "broadcast") {
          int64_t outRank = std::max<int64_t>(inSh->size(), req->size());
          SymShape out;
          for (int64_t d = 0; d < outRank; ++d) {
            int64_t iSkip = outRank - int64_t(inSh->size());
            int64_t rSkip = outRank - int64_t(req->size());
            int64_t rv = d < rSkip ? 1 : (*req)[d - rSkip];
            if (rv < 0)
              return finish(std::nullopt);
            if (d < iSkip || std::get<2>((*inSh)[d - iSkip]) == 1)
              out.emplace_back(words.integer(rv), rv, rv);
            else if (rv == 1)
              out.push_back((*inSh)[d - iSkip]);
            else if (std::get<2>((*inSh)[d - iSkip]) == rv)
              out.emplace_back(words.integer(rv), rv, rv);
            else
              return finish(std::nullopt);
          }
          return finish(out);
        }
        // linear (Reshape) with constant target shape
        bool allowZero = dp.integer("allowzero", 0) != 0;
        SymShape out;
        int64_t freeIdx = -1;
        for (auto [d, rv] : llvm::enumerate(*req)) {
          if (rv == -1) {
            if (freeIdx >= 0)
              return finish(std::nullopt);
            freeIdx = int64_t(d);
            out.emplace_back(DeviceValue{}, -1, -1);
          } else if (rv == 0 && !allowZero) {
            if (d >= inSh->size())
              return finish(std::nullopt);
            out.push_back((*inSh)[d]);
          } else if (rv >= 0) {
            out.emplace_back(words.integer(rv), rv, rv);
          } else {
            return finish(std::nullopt);
          }
        }
        if (freeIdx >= 0) {
          int64_t over = 1, under = 1;
          SmallVector<SymDim, 4> rest;
          for (const auto &sd : *inSh) {
            int64_t c = std::get<2>(sd);
            if (c >= 0) {
              if (llvm::MulOverflow(over, c, over))
                return finish(std::nullopt);
            } else {
              rest.push_back(sd);
            }
          }
          for (auto [d, sd] : llvm::enumerate(out)) {
            if (int64_t(d) == freeIdx)
              continue;
            int64_t c = std::get<2>(sd);
            if (c >= 0) {
              if (llvm::MulOverflow(under, c, under))
                return finish(std::nullopt);
            } else {
              auto it = llvm::find_if(rest, [&](const SymDim &x) {
                return std::get<0>(x).low == std::get<0>(sd).low &&
                       std::get<0>(x).high == std::get<0>(sd).high;
              });
              if (it == rest.end())
                return finish(std::nullopt);
              rest.erase(it);
            }
          }
          if (under <= 0)
            return finish(std::nullopt);
          if (rest.empty() && over % under == 0) {
            int64_t q = over / under;
            out[freeIdx] = {words.integer(q), q, q};
          } else if (rest.size() == 1 && over == under) {
            out[freeIdx] = rest[0];
          } else {
            return finish(std::nullopt);
          }
        }
        return finish(out);
      }
      if (auto st = staticShape(resType))
        return finish(st);
      return finish(std::nullopt);
    }

    // Pure GenerateOp shape transfers.
    if (isa<kernel::GenerateOp>(def)) {
      if (code == "literal" || code == "splat") {
        if (auto st = staticShape(resType))
          return finish(st);
        if (code == "splat") {
          if (auto dims = dp.integers(0); succeeded(dims) && llvm::all_of(*dims, [](int64_t d) { return d >= 0; })) {
            SymShape out;
            for (int64_t k : *dims)
              out.emplace_back(words.integer(k), k, k);
            return finish(out);
          }
        }
      }
      if (code == "extents" || code == "element_count")
        if (auto st = staticShape(resType))
          return finish(st);
      return finish(std::nullopt);
    }

    // Pure FoldOp with constant axes (never executes reduction math).
    if (isa<kernel::FoldOp>(def) && def->getNumOperands() >= 1) {
      if (auto st = staticShape(resType))
        return finish(st);
      auto inSh = go(def->getOperand(0), depth + 1);
      SmallVector<int64_t, 8> axes;
      if (auto aAttr = dp.list("axes"))
        axes.assign(aAttr.asArrayRef().begin(), aAttr.asArrayRef().end());
      else if (auto vals = dp.integers(1); succeeded(vals))
        axes.assign(vals->begin(), vals->end());
      else
        return finish(std::nullopt);
      if (!inSh)
        return finish(std::nullopt);
      int64_t r = int64_t(inSh->size());
      SmallVector<bool, 8> isRed(r, false);
      for (int64_t a : axes) {
        if (a < 0)
          a += r;
        if (a < 0 || a >= r)
          return finish(std::nullopt);
        isRed[a] = true;
      }
      bool keepdims = dp.integer("keepdims", 1) != 0;
      SymShape out;
      for (int64_t d = 0; d < r; ++d) {
        if (isRed[d]) {
          if (keepdims)
            out.emplace_back(words.integer(1), 1, 1);
        } else {
          out.push_back((*inSh)[d]);
        }
      }
      return finish(out);
    }

    // Never execute arbitrary/unknown/effectful ops or fabricate shapes.
    return finish(std::nullopt);
  };
  return go(root, 0);
}

// Stack in source order. For a Loop the iteration dimension is outermost
// and inactive samples have already been masked. Scan may use an arbitrary
// output axis and an independent traversal direction.
static FailureOr<DeviceTensor> stackTensors(
    Operation *op, DeviceEmitter &device, OpBuilder &b, int64_t lanes, Type type,
    ArrayRef<DeviceTensor> slices, int64_t axis, bool reverse, DeviceValue length,
    ArrayRef<DeviceValue> fallbackElemDims, ArrayRef<int64_t> fallbackElemCaps,
    ArrayRef<Value> sliceLive) {
  auto dest = cast<RankedTensorType>(type);
  if (axis < 0 || axis >= dest.getRank() ||
      (!dest.isDynamicDim(axis) && dest.getDimSize(axis) != int64_t(slices.size())))
    return op->emitOpError("incompatible scan count or output axis");
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  DeviceTensor result;
  result.logical = type;
  SmallVector<int64_t> dims(dest.getShape());
  dims[axis] = int64_t(slices.size());
  bool anyDynElem = false;
  SmallVector<DeviceValue, 4> elemDims;
  for (int64_t i = 0; i < dest.getRank(); ++i) {
    if (i == axis)
      continue;
    int64_t elemIdx = i < axis ? i : i - 1;
    if (dims[i] >= 0) {
      elemDims.push_back(words.integer(dims[i]));
      // Guard dynamic slice dimension against a declared static destination axis.
      for (size_t s = 0; s < slices.size(); ++s) {
        auto st = dyn_cast<RankedTensorType>(slices[s].logical);
        if (!st || elemIdx >= st.getRank())
          return op->emitOpError("nonuniform scan elements");
        if (st.isDynamicDim(elemIdx) && !slices[s].dimensions.empty()) {
          Value sDimNe = arith::SubIOp::create(
              b, loc, words.constant(1),
              words.equal(slices[s].dimensions[elemIdx], words.integer(dims[i])));
          Value liveS = (s < sliceLive.size() && sliceLive[s]) ? sliceLive[s] : words.constant(1);
          Value bad = arith::MulIOp::create(b, loc, liveS, sDimNe);
          device.status.include(b, loc, bad, 1, 2);
        }
      }
      continue;
    }
    anyDynElem = true;
    if (slices.empty()) {
      if (elemIdx < int64_t(fallbackElemDims.size()) && fallbackElemDims[elemIdx].low) {
        int64_t fbCap = (elemIdx < int64_t(fallbackElemCaps.size()) && fallbackElemCaps[elemIdx] >= 0)
                            ? fallbackElemCaps[elemIdx]
                            : 0;
        dims[i] = fbCap;
        elemDims.push_back(fallbackElemDims[elemIdx]);
        continue;
      }
      return op->emitOpError("missing scan element size for zero-trip dynamic result");
    }
    int64_t cap = -1;
    for (const auto &slice : slices) {
      auto st = dyn_cast<RankedTensorType>(slice.logical);
      if (!st || elemIdx >= st.getRank())
        return op->emitOpError("missing scan element size");
      int64_t lim = slice.limit(elemIdx);
      if (lim < 0)
        return op->emitOpError("missing scan element size");
      cap = std::max(cap, lim);
    }
    if (cap < 0)
      return op->emitOpError("missing scan element size");
    dims[i] = cap;
    // Choose element extent from the FIRST LIVE iteration (never an inactive
    // slice), and fault with status 2 if two live iterations disagree.
    DeviceValue haveFirst = words.integer(0);
    DeviceValue firstDim = (elemIdx < int64_t(fallbackElemDims.size()) && fallbackElemDims[elemIdx].low)
                               ? fallbackElemDims[elemIdx]
                               : dim(slices.front(), elemIdx, words);
    for (size_t s = 0; s < slices.size(); ++s) {
      Value liveS = (s < sliceLive.size() && sliceLive[s]) ? sliceLive[s] : words.constant(1);
      Value liveMask = words.mask(liveS);
      Value notYet = arith::SubIOp::create(b, loc, words.constant(1), haveFirst.low);
      Value takeFirst = words.mask(arith::MulIOp::create(b, loc, liveS, notYet));
      DeviceValue sDim = dim(slices[s], elemIdx, words);
      firstDim = words.select(takeFirst, sDim, firstDim);
      if (s > 0) {
        Value sDiff = arith::SubIOp::create(b, loc, words.constant(1), words.equal(sDim, firstDim));
        Value bothLive = arith::MulIOp::create(b, loc, liveS, haveFirst.low);
        Value bad = arith::MulIOp::create(b, loc, bothLive, sDiff);
        device.status.include(b, loc, bad, 1, 2);
      }
      haveFirst = {arith::SelectOp::create(b, loc, liveMask, words.constant(1), haveFirst.low),
                   haveFirst.high};
    }
    elemDims.push_back(firstDim);
  }
  SmallVector<DeviceValue, 4> outDims(dest.getRank());
  for (int64_t i = 0; i < dest.getRank(); ++i)
    outDims[i] = (i == axis) ? (length.low ? length : words.integer(dims[i])) : elemDims[i < axis ? i : i - 1];
  if (!dest.hasStaticShape())
    result.dimensions.assign(outDims.begin(), outDims.end());
  result.capacity = llvm::is_contained(dims, 0) ? 0 : 1;
  for (int64_t d : dims) {
    if (d < 0 || llvm::MulOverflow(result.capacity, d, result.capacity) || result.capacity > INT32_MAX)
      return op->emitOpError("invalid scan storage volume");
  }
  SmallVector<int64_t> elementShape(dest.getShape());
  elementShape.erase(elementShape.begin() + axis);
  for (auto &slice : slices) {
    auto st = dyn_cast<RankedTensorType>(slice.logical);
    if (!st || st.getRank() != int64_t(elementShape.size()))
      return op->emitOpError("nonuniform scan elements");
    for (int64_t k = 0; k < st.getRank(); ++k)
      if (elementShape[k] >= 0 && st.getDimSize(k) >= 0 && st.getDimSize(k) != elementShape[k])
        return op->emitOpError("nonuniform scan elements");
  }
  if (!dest.hasStaticShape()) {
    for (int64_t i = 0; i < dest.getRank(); ++i) {
      if (i == axis)
        result.dimBounds.push_back({length.low ? 0 : dims[i], dims[i]});
      else
        result.dimBounds.push_back({dest.isDynamicDim(i) ? 0 : dims[i], dims[i]});
    }
  }
  bool isString = isa<source::StringType>(dest.getElementType());
  int64_t outStrCap = 1;
  bool sameStrCap = true;
  if (isString) {
    for (const auto &slice : slices) {
      if (!validStringTensor(slice, lanes))
        return op->emitOpError("invalid string vector result binding");
      outStrCap = std::max(outStrCap, slice.stringCapacity);
    }
    sameStrCap = llvm::all_of(slices, [&](const DeviceTensor &s) { return s.stringCapacity == outStrCap; });
    int64_t totalBytes = 0;
    if (result.capacity > 0 && (llvm::MulOverflow(result.capacity, outStrCap, totalBytes) || totalBytes > INT32_MAX))
      return op->emitOpError("invalid scan string storage volume");
    result.stringCapacity = outStrCap;
  }
  if (slices.empty() || result.capacity == 0)
    return result;
  bool needRuntimePack = anyDynElem || (axis > 0 && length.low) || (reverse && length.low);
  if (isString) {
    int64_t totalBytes = result.capacity * outStrCap;
    auto i32Vec = VectorType::get({lanes}, b.getI32Type());
    Value i32Zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(i32Vec));
    if (!needRuntimePack && sameStrCap) {
      std::vector<DeviceTensor> lenViews;
      lenViews.reserve(slices.size());
      for (const auto &s : slices) {
        DeviceTensor lv;
        lv.logical = RankedTensorType::get({s.capacity}, b.getI32Type());
        lv.capacity = s.capacity;
        lv.low = s.stringLengths;
        lenViews.push_back(std::move(lv));
      }
      for (int64_t start = 0; start < result.capacity; start += lanes) {
        SmallVector<std::pair<int64_t, int64_t>> refs;
        for (int64_t i = start; i < std::min(start + lanes, result.capacity); ++i) {
          auto at = coordinates(i, dims);
          int64_t slot = reverse ? dims[axis] - 1 - at[axis] : at[axis];
          at.erase(at.begin() + axis);
          auto offset = flatten(at, elementShape);
          if (failed(offset))
            return op->emitOpError("invalid scan element address");
          refs.emplace_back(slot, *offset);
        }
        result.stringLengths.push_back(device.assemble(loc, lenViews, refs).low);
      }
      for (int64_t bStart = 0; bStart < totalBytes; bStart += lanes) {
        SmallVector<std::pair<int64_t, int64_t>> byteRefs;
        for (int64_t bPos = bStart; bPos < std::min(bStart + lanes, totalBytes); ++bPos) {
          int64_t elemIdx = bPos / outStrCap;
          int64_t byteIdx = bPos % outStrCap;
          auto at = coordinates(elemIdx, dims);
          int64_t slot = reverse ? dims[axis] - 1 - at[axis] : at[axis];
          at.erase(at.begin() + axis);
          auto offset = flatten(at, elementShape);
          if (failed(offset))
            return op->emitOpError("invalid scan element address");
          byteRefs.emplace_back(slot, (*offset) * outStrCap + byteIdx);
        }
        result.low.push_back(device.assemble(loc, slices, byteRefs).low);
      }
      return result;
    }
    DeviceValue outVol = words.integer(1);
    for (const auto &od : outDims)
      outVol = words.product(outVol, od);
    DeviceValue axisLen = length.low ? length : words.integer(dims[axis]);
    auto computeSlotAndCoords = [&](Value elemPos) -> std::tuple<Value, SmallVector<Value, 4>> {
      Value rest = elemPos;
      SmallVector<Value, 4> outCoords(dest.getRank());
      for (int64_t j = dest.getRank() - 1; j > 0; --j)
        std::tie(rest, outCoords[j]) = splitOffset(b, loc, words, rest, outDims[j].low,
                                                   std::max<int64_t>(result.capacity, 1));
      if (!outCoords.empty())
        outCoords.front() = rest;
      Value srcSlot = outCoords[axis];
      if (reverse) {
        Value last = arith::SubIOp::create(b, loc, axisLen.low, words.constant(1));
        srcSlot = arith::SubIOp::create(b, loc, last, srcSlot);
      }
      SmallVector<Value, 4> sliceCoords(outCoords);
      sliceCoords.erase(sliceCoords.begin() + axis);
      return {srcSlot, sliceCoords};
    };
    for (int64_t start = 0; start < result.capacity; start += lanes) {
      SmallVector<int32_t> posArr(lanes);
      for (int64_t l = 0; l < lanes; ++l)
        posArr[l] = int32_t(std::min(start + l, result.capacity));
      Value pos = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(posArr)));
      auto [srcSlot, sliceCoords] = computeSlotAndCoords(pos);
      Value picked = i32Zero;
      for (size_t s = 0; s < slices.size(); ++s) {
        SmallVector<DeviceValue, 4> sDims;
        for (int64_t k = 0; k < int64_t(elemDims.size()); ++k)
          sDims.push_back(dim(slices[s], k, words));
        Value sOff = flattenRuntime(b, loc, words, sDims, sliceCoords);
        Value sLen = lookupWordVec(device, b, loc, lanes, words, slices[s].stringLengths, slices[s].capacity, sOff);
        Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, srcSlot, words.constant(int64_t(s)));
        picked = arith::SelectOp::create(b, loc, hit, sLen, picked);
      }
      Value inRange = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pos, outVol.low);
      result.stringLengths.push_back(arith::SelectOp::create(b, loc, inRange, picked, i32Zero));
    }
    for (int64_t bStart = 0; bStart < totalBytes; bStart += lanes) {
      SmallVector<int32_t> elemArr(lanes);
      SmallVector<int64_t> byteArr(lanes);
      for (int64_t l = 0; l < lanes; ++l) {
        int64_t bPos = bStart + l;
        if (bPos < totalBytes) {
          elemArr[l] = int32_t(bPos / outStrCap);
          byteArr[l] = bPos % outStrCap;
        } else {
          elemArr[l] = int32_t(result.capacity);
          byteArr[l] = -1;
        }
      }
      Value elemPos = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(elemArr)));
      auto [srcSlot, sliceCoords] = computeSlotAndCoords(elemPos);
      Value picked = i32Zero;
      for (size_t s = 0; s < slices.size(); ++s) {
        SmallVector<DeviceValue, 4> sDims;
        for (int64_t k = 0; k < int64_t(elemDims.size()); ++k)
          sDims.push_back(dim(slices[s], k, words));
        Value sOff = flattenRuntime(b, loc, words, sDims, sliceCoords);
        Value sByte = lookupStringBytes(device, b, loc, lanes, words, slices[s], sOff, byteArr);
        Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, srcSlot, words.constant(int64_t(s)));
        picked = arith::SelectOp::create(b, loc, hit, sByte, picked);
      }
      Value inRange = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, elemPos, outVol.low);
      result.low.push_back(arith::SelectOp::create(b, loc, inRange, picked, i32Zero));
    }
    return result;
  }
  if (!needRuntimePack) {
    for (int64_t start = 0; start < result.capacity; start += lanes) {
      SmallVector<std::pair<int64_t, int64_t>> refs;
      for (int64_t i = start; i < std::min(start + lanes, result.capacity); ++i) {
        auto at = coordinates(i, dims);
        int64_t slot = reverse ? dims[axis] - 1 - at[axis] : at[axis];
        at.erase(at.begin() + axis);
        auto offset = flatten(at, elementShape);
        if (failed(offset))
          return op->emitOpError("invalid scan element address");
        refs.emplace_back(slot, *offset);
      }
      result.append(device.assemble(loc, slices, refs));
    }
    return result;
  }
  DeviceValue outVol = words.integer(1);
  for (const auto &od : outDims)
    outVol = words.product(outVol, od);
  DeviceValue pad = zero(device, loc, type);
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  DeviceValue axisLen = length.low ? length : words.integer(dims[axis]);
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    SmallVector<int32_t> posArr(lanes);
    for (int64_t l = 0; l < lanes; ++l)
      posArr[l] = int32_t(std::min(start + l, result.capacity));
    Value pos = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(posArr)));
    Value rest = pos;
    SmallVector<Value, 4> outCoords(dest.getRank());
    for (int64_t j = dest.getRank() - 1; j > 0; --j)
      std::tie(rest, outCoords[j]) = splitOffset(b, loc, words, rest, outDims[j].low,
                                                 std::max<int64_t>(result.capacity, 1));
    if (!outCoords.empty())
      outCoords.front() = rest;
    Value rawSlot = outCoords[axis];
    Value srcSlot = rawSlot;
    if (reverse) {
      Value last = arith::SubIOp::create(b, loc, axisLen.low, words.constant(1));
      srcSlot = arith::SubIOp::create(b, loc, last, rawSlot);
    }
    SmallVector<Value, 4> sliceCoords(outCoords);
    sliceCoords.erase(sliceCoords.begin() + axis);
    DeviceValue picked = pad;
    for (size_t s = 0; s < slices.size(); ++s) {
      SmallVector<DeviceValue, 4> sDims;
      for (int64_t k = 0; k < int64_t(elemDims.size()); ++k)
        sDims.push_back(dim(slices[s], k, words));
      Value sOff = flattenRuntime(b, loc, words, sDims, sliceCoords);
      DeviceValue sVal = lookupFlat(device, b, loc, lanes, words, slices[s], sOff, pad);
      Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, srcSlot, words.constant(int64_t(s)));
      picked = words.select(hit, sVal, picked);
    }
    Value inRange = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pos, outVol.low);
    result.append(words.select(inRange, picked, pad));
  }
  return result;
}

FailureOr<DeviceTensor> DeviceBlock::stack(Operation *op, Type type, ArrayRef<DeviceTensor> slices,
                                            int64_t axis, bool reverse, DeviceValue length) {
  return stackTensors(op, device, b, lanes, type, slices, axis, reverse, length, {}, {}, {});
}

Lowered DeviceBlock::loop(Operation *op, ArrayRef<DeviceTensor> inputs) {
  DeviceParameters p(op);
  auto &body = op->getRegion(0).front();
  int64_t carries = int64_t(body.getNumArguments()) - 2;
  if (carries < 0 || carries > op->getNumResults())
    return op->emitOpError("invalid number of carried values");
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  bool hasCond = p.slot(1) >= 0;
  Value one = words.constant(1), running = one, carriedCond = one;
  if (hasCond) {
    running = control(op, inputs[p.slot(1)]);
    if (!running)
      return op->emitOpError("invalid loop entry predicate");
    carriedCond = running;
  }
  DeviceValue trips;
  int64_t bound = sequenceCapacity;
  if (p.slot(0) >= 0) {
    const auto &n = inputs[p.slot(0)];
    if (n.capacity != 1 || n.high.empty())
      return op->emitOpError("invalid device loop trip count");
    if (n.upperBound >= 0)
      bound = bound < 0 ? n.upperBound : std::min(n.upperBound, bound);
    if (n.valueBounds.size() == 1 && n.valueBounds[0].second <= INT32_MAX)
      bound = std::max<int64_t>(0, bound < 0 ? n.valueBounds[0].second : std::min(n.valueBounds[0].second, bound));
    trips = n.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
    auto literal = p.integers(0);
    if (succeeded(literal) && literal->size() == 1) {
      int64_t known = std::max<int64_t>(0, literal->front());
      bound = bound < 0 ? known : std::min(known, bound);
    } else if (n.integers && n.integers.size() == 2) {
      int64_t known = std::max<int64_t>(0, n.integers[1]);
      bound = bound < 0 ? known : std::min(known, bound);
    }
  }
  // The leading dimension of every scan counts committed iterations.
  // Only unconditional consumers can contribute an inferred limit.
  for (auto scan : op->getResults().drop_front(carries)) {
    int64_t n = shapes[index.ids.at(scan)].scanLimit;
    if (n >= 0)
      bound = bound < 0 ? n : std::min(n, bound);
  }
  if (bound < 0)
    return op->emitOpError("unresolved iteration bound: the number of trips depends on the data, so give the most "
                           "trips as sequence_capacity");
  DeviceResults carriesIn;
  for (int64_t j = 0; j < carries; ++j) {
    if (p.slot(j + 2) < 0)
      return op->emitOpError("missing loop carry");
    carriesIn.push_back(inputs[p.slot(j + 2)]);
  }
  DeviceResults published;
  for (int64_t j = 0; j < carries; ++j) {
    Type resType = shapes[index.ids.at(op->getResult(j))].type;
    DeviceTensor init = carriesIn[j];
    if (isa<source::SequenceType>(resType) && isa<source::OptionalType>(init.logical) && init.aggregate &&
        init.aggregate->items.size() == 1 && isa<source::SequenceType>(init.aggregate->items[0].logical) &&
        init.aggregate->items[0].aggregate) {
      const auto &opt = *init.aggregate;
      const auto &inner = *opt.items[0].aggregate;
      auto members = std::make_shared<DeviceAggregate>(inner);
      members->fixed = false;
      members->count = words.select(words.mask(words.equal(opt.count, words.integer(1))), inner.count,
                                    words.integer(0));
      DeviceTensor unwrapped;
      unwrapped.logical = resType;
      unwrapped.aggregate = std::move(members);
      init = coerceContainer(std::move(unwrapped), resType, words);
    }
    published.push_back(std::move(init));
  }
  SmallVector<DeviceResults, 2> history(op->getNumResults() - carries);
  SmallVector<Value> iterLive;
  DeviceValue count = words.integer(0);
  auto active = [&](int64_t i) -> Value {
    if (!trips.low)
      return running;
    Value inBounds = words.less(words.integer(i), trips);
    return arith::MulIOp::create(b, loc, running, inBounds);
  };
  for (int64_t i = 0; i < bound; ++i) {
    Value live = active(i);
    iterLive.push_back(live);
    DeviceTensor iter = scalar(b.getI64Type(), words.integer(i));
    iter.integers = b.getDenseI64ArrayAttr({1, i});
    Value bodyCond = hasCond ? live : carriedCond;
    DeviceResults args{std::move(iter), scalar(b.getI1Type(), bodyCond)};
    llvm::append_range(args, carriesIn);
    auto yielded = run(body, args, live);
    if (failed(yielded))
      return failure();
    Value again = control(op, yielded->front());
    if (!again)
      return op->emitOpError("invalid continuation predicate");
    if (hasCond)
      running = arith::MulIOp::create(b, loc, live, again);
    else
      carriedCond = arith::SelectOp::create(b, loc, words.mask(live), again, carriedCond);
    count = words.plus(count, {live, words.constant(0)});
    // A live iteration implies every preceding iteration was live.
    // Keep its specialized carry for the next body, and select the last
    // committed value separately so early termination cannot overwrite it.
    for (int64_t j = 0; j < carries; ++j) {
      carriesIn[j] = (*yielded)[1 + j];
      Type type = shapes[index.ids.at(op->getResult(j))].type;
      auto update = join(op, type, live, carriesIn[j], published[j]);
      if (failed(update))
        return failure();
      published[j] = std::move(*update);
    }
    for (auto [j, samples] : llvm::enumerate(history)) {
      auto &sample = (*yielded)[1 + carries + j];
      if (isa<source::StringType>(getElementTypeOrSelf(sample.logical)) || sample.stringCapacity >= 0) {
        auto masked = maskStringTensor(op, b, loc, lanes, words, sample, live);
        if (failed(masked))
          return failure();
        samples.push_back(std::move(*masked));
        continue;
      }
      auto pad = zero(device, loc, sample.logical);
      auto mask = words.mask(live);
      auto &record = samples.emplace_back();
      record.logical = sample.logical;
      record.capacity = sample.capacity;
      record.dimensions = sample.dimensions;
      record.dimBounds = sample.dimBounds;
      for (size_t slot = 0; slot < sample.low.size(); ++slot)
        record.append(words.select(mask, sample.at(slot), pad));
    }
  }
  device.status.include(b, loc, active(bound), 1, 3);
  for (auto [j, samples] : llvm::enumerate(history)) {
    auto type = shapes[index.ids.at(op->getResult(carries + j))].type;
    auto target = cast<RankedTensorType>(type);
    if (target.getRank() && !target.isDynamicDim(0)) {
      Value bad = words.less(count, words.integer(target.getDimSize(0)));
      device.status.include(b, loc, bad, 1, 2);
    }
    SmallVector<DeviceValue, 4> fbDims;
    SmallVector<int64_t, 4> fbCaps;
    if (samples.empty() && !target.hasStaticShape()) {
      // Reify element extents symbolically without executing the body (never forge 0).
      if (Operation *term = body.getTerminator()) {
        if (size_t(1 + carries + j) < term->getNumOperands()) {
          Value yv = term->getOperand(1 + carries + j);
          auto resolveLoopArg = [&](unsigned argNo) -> std::optional<SmallVector<std::tuple<DeviceValue, int64_t, int64_t>, 4>> {
            if (argNo < 2 || argNo >= unsigned(2 + carries))
              return std::nullopt;
            const auto &t = inputs[argNo];
            auto ct = dyn_cast_if_present<RankedTensorType>(t.logical);
            if (!ct)
              return std::nullopt;
            SmallVector<std::tuple<DeviceValue, int64_t, int64_t>, 4> out;
            for (int64_t d = 0; d < ct.getRank(); ++d) {
              if (!ct.isDynamicDim(d))
                out.emplace_back(words.integer(ct.getDimSize(d)), ct.getDimSize(d), ct.getDimSize(d));
              else if (d < int64_t(t.dimensions.size()) && t.dimensions[d].low)
                out.emplace_back(t.dimensions[d], t.limit(d), t.least(d) == t.limit(d) ? t.limit(d) : -1);
              else
                return std::nullopt;
            }
            return out;
          };
          if (auto reified = reifySymbolicBodyShape(yv, body, words, this->bound, resolveLoopArg)) {
            for (const auto &sd : *reified) {
              fbDims.push_back(std::get<0>(sd));
              fbCaps.push_back(std::get<1>(sd));
            }
          }
        }
      }
    }
    auto result = stackTensors(op, device, b, lanes, type, samples, 0, false, count, fbDims, fbCaps, iterLive);
    if (failed(result))
      return failure();
    published.push_back(std::move(*result));
  }
  for (int64_t j = 0; j < carries; ++j)
    published[j] = coerceContainer(std::move(published[j]), shapes[index.ids.at(op->getResult(j))].type, words);
  return published;
}

Lowered DeviceBlock::sequenceMap(Operation *op, ArrayRef<DeviceTensor> inputs) {
  if (op->getNumRegions() != 1 || op->getRegion(0).empty() || inputs.empty())
    return op->emitOpError("invalid sequence_map structure");
  auto &body = op->getRegion(0).front();
  if (body.getNumArguments() != inputs.size())
    return op->emitOpError("mismatched sequence_map operand and body arity");
  if (!isa<source::SequenceType>(inputs.front().logical) || !inputs.front().aggregate)
    return op->emitOpError("sequence_map requires a leading sequence operand");
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  const auto &lead = *inputs.front().aggregate;
  int64_t slots = lead.items.size();
  DeviceValue count = lead.count;
  bool fixed = lead.fixed;
  for (size_t k = 1; k < inputs.size(); ++k) {
    if (!isa<source::SequenceType>(inputs[k].logical))
      continue;
    if (!inputs[k].aggregate)
      return op->emitOpError("unbound sequence_map operand");
    const auto &seq = *inputs[k].aggregate;
    Value mismatch = arith::SubIOp::create(b, loc, words.constant(1), words.equal(seq.count, count));
    device.status.include(b, loc, mismatch, 1, 2);
    slots = std::min<int64_t>(slots, seq.items.size());
    fixed &= seq.fixed;
  }
  SmallVector<DeviceResults, 2> buckets(op->getNumResults());
  for (int64_t i = 0; i < slots; ++i) {
    Value live = fixed ? Value() : words.less(words.integer(i), count);
    DeviceResults args;
    for (size_t k = 0; k < inputs.size(); ++k) {
      if (isa<source::SequenceType>(inputs[k].logical))
        args.push_back(inputs[k].aggregate->items[i]);
      else
        args.push_back(inputs[k]);
    }
    auto yielded = run(body, args, live);
    if (failed(yielded))
      return failure();
    if (yielded->size() != op->getNumResults())
      return op->emitOpError("mismatched sequence_map yield count");
    for (size_t r = 0; r < op->getNumResults(); ++r)
      buckets[r].push_back(std::move((*yielded)[r]));
  }
  DeviceResults results;
  for (size_t r = 0; r < op->getNumResults(); ++r) {
    Type resType = shapes[index.ids.at(op->getResult(r))].type;
    auto members = std::make_shared<DeviceAggregate>();
    members->items = std::move(buckets[r]);
    members->count = count;
    members->fixed = fixed;
    DeviceTensor out;
    out.logical = resType;
    out.aggregate = std::move(members);
    results.push_back(coerceContainer(std::move(out), resType, words));
  }
  return results;
}

Lowered DeviceBlock::scan(Operation *op, ArrayRef<DeviceTensor> inputs) {
  DeviceParameters p(op);
  auto &body = op->getRegion(0).front();
  int64_t scanned = p.integer("num_scan_inputs", -1);
  auto program = op->getAttrOfType<DictionaryAttr>("program");
  int64_t revision = 9;
  if (auto rev = program ? program.getAs<IntegerAttr>("revision") : IntegerAttr{})
    revision = rev.getInt();
  if (revision < 9) {
    int64_t carries = int64_t(body.getNumArguments()) - scanned;
    if (scanned <= 0 || carries < 0 || carries > int64_t(op->getNumResults()))
      return op->emitOpError("invalid scan argument binding");
    int64_t seqSlot = p.slot(0);
    bool hasSeqLen = seqSlot >= 0;
    if (hasSeqLen && size_t(seqSlot) >= inputs.size())
      return op->emitOpError("invalid scan argument binding");
    SmallVector<int64_t> carrySlots, scanSlots;
    for (int64_t j = 0; j < carries; ++j) {
      int64_t slot = p.slot(1 + j);
      if (slot < 0 || size_t(slot) >= inputs.size())
        return op->emitOpError("invalid scan argument binding");
      carrySlots.push_back(slot);
    }
    for (int64_t j = 0; j < scanned; ++j) {
      int64_t slot = p.slot(1 + carries + j);
      if (slot < 0 || size_t(slot) >= inputs.size())
        return op->emitOpError("invalid scan argument binding");
      scanSlots.push_back(slot);
    }
    auto reverse = p.list("directions");
    if (reverse && int64_t(reverse.size()) != scanned)
      return op->emitOpError("invalid scan direction count");
    int64_t batches = -1, length = -1;
    for (int64_t slot : scanSlots) {
      auto type = dyn_cast<RankedTensorType>(inputs[slot].logical);
      if (!type || !type.hasStaticShape() || type.getRank() < 2 ||
          (batches >= 0 && batches != type.getDimSize(0)) || (length >= 0 && length != type.getDimSize(1)))
        return op->emitOpError("unresolved scan iteration domain");
      batches = type.getDimSize(0);
      length = type.getDimSize(1);
    }
    for (int64_t slot : carrySlots) {
      auto type = dyn_cast<RankedTensorType>(inputs[slot].logical);
      if (!type || !type.hasStaticShape() || type.getRank() < 1 || type.getDimSize(0) != batches)
        return op->emitOpError("unresolved scan carry domain");
    }
    Type seqElem;
    if (hasSeqLen) {
      auto st = dyn_cast<RankedTensorType>(inputs[seqSlot].logical);
      if (!st || !st.hasStaticShape() || st.getRank() != 1 || st.getDimSize(0) != batches ||
          !st.getElementType().isInteger())
        return op->emitOpError("invalid scan sequence_lens operand");
      seqElem = st.getElementType();
    }
    auto loc = op->getLoc();
    DeviceWords words(b, loc, lanes);
    auto sliceAxis0 = [&](const DeviceTensor &x, int64_t idx) -> DeviceTensor {
      auto xt = cast<RankedTensorType>(x.logical);
      int64_t dim0 = xt.getDimSize(0);
      int64_t sliceCap = dim0 ? x.capacity / dim0 : 0;
      DeviceTensor out;
      out.logical = RankedTensorType::get(xt.getShape().drop_front(1), xt.getElementType());
      out.capacity = sliceCap;
      int64_t base = idx * sliceCap;
      for (int64_t start = 0; start < sliceCap; start += lanes) {
        SmallVector<int64_t> offsets;
        for (int64_t pos = start; pos < std::min(start + lanes, sliceCap); ++pos)
          offsets.push_back(base + pos);
        out.append(x.read(device.moves, loc, offsets));
      }
      return out;
    };
    int64_t numScans = int64_t(op->getNumResults()) - carries;
    SmallVector<DeviceResults, 2> batchCarries(carries), batchScans(numScans);
    for (int64_t bi = 0; bi < batches; ++bi) {
      DeviceValue seqLen;
      if (hasSeqLen) {
        auto seqRaw = inputs[seqSlot].read(device.moves, loc, SmallVector<int64_t>(lanes, bi));
        auto seqLenOr = words.convert(op, seqElem, b.getI64Type(), seqRaw);
        if (failed(seqLenOr))
          return failure();
        seqLen = *seqLenOr;
        device.status.include(b, loc, words.less(seqLen, words.integer(0)), 1, 2);
        device.status.include(b, loc, words.less(words.integer(length), seqLen), 1, 2);
      }
      DeviceResults state;
      for (int64_t slot : carrySlots)
        state.push_back(sliceAxis0(inputs[slot], bi));
      DeviceResults batchIn;
      std::vector<DeviceResults> timeSlices(scanned);
      for (int64_t j = 0; j < scanned; ++j) {
        batchIn.push_back(sliceAxis0(inputs[scanSlots[j]], bi));
        if (hasSeqLen && reverse && reverse[j])
          for (int64_t k = 0; k < length; ++k)
            timeSlices[j].push_back(sliceAxis0(batchIn.back(), k));
      }
      SmallVector<DeviceResults, 2> tHistory(numScans);
      for (int64_t t = 0; t < length; ++t) {
        Value live = hasSeqLen ? words.less(words.integer(t), seqLen) : Value();
        DeviceResults args(state);
        for (int64_t j = 0; j < scanned; ++j) {
          if (hasSeqLen && reverse && reverse[j] && !timeSlices[j].empty()) {
            DeviceValue srcIdx = words.plus(seqLen, words.integer(-(t + 1)));
            DeviceTensor selected = timeSlices[j].front();
            for (int64_t k = 1; k < length; ++k) {
              auto picked = join(op, selected.logical, words.equal(srcIdx, words.integer(k)),
                                 timeSlices[j][k], selected);
              if (failed(picked))
                return failure();
              selected = std::move(*picked);
            }
            args.push_back(std::move(selected));
          } else {
            int64_t which = reverse && reverse[j] ? length - 1 - t : t;
            args.push_back(sliceAxis0(batchIn[j], which));
          }
        }
        auto yielded = run(body, args, live);
        if (failed(yielded))
          return failure();
        if (int64_t(yielded->size()) != op->getNumResults())
          return op->emitOpError("invalid scan body result count");
        for (int64_t j = 0; j < carries; ++j) {
          if (hasSeqLen) {
            auto updated = join(op, state[j].logical, live, (*yielded)[j], state[j]);
            if (failed(updated))
              return failure();
            state[j] = std::move(*updated);
          } else {
            state[j] = (*yielded)[j];
          }
        }
        for (int64_t j = 0; j < numScans; ++j) {
          auto &sample = (*yielded)[carries + j];
          if (hasSeqLen) {
            auto pad = zero(device, loc, sample.logical);
            auto mask = words.mask(live);
            DeviceTensor masked;
            masked.logical = sample.logical;
            masked.capacity = sample.capacity;
            for (size_t slot = 0; slot < sample.low.size(); ++slot)
              masked.append(words.select(mask, sample.at(slot), pad));
            tHistory[j].push_back(std::move(masked));
          } else {
            tHistory[j].push_back(sample);
          }
        }
      }
      for (int64_t j = 0; j < carries; ++j)
        batchCarries[j].push_back(std::move(state[j]));
      for (int64_t j = 0; j < numScans; ++j) {
        auto fullOut = cast<RankedTensorType>(shapes[index.ids.at(op->getResult(carries + j))].type);
        if (!fullOut.hasStaticShape() || fullOut.getRank() < 2 ||
            fullOut.getDimSize(0) != batches || fullOut.getDimSize(1) != length)
          return op->emitOpError("unresolved scan output shape");
        auto perBatchType = RankedTensorType::get(fullOut.getShape().drop_front(1), fullOut.getElementType());
        auto seqOut = stack(op, perBatchType, tHistory[j], 0, false);
        if (failed(seqOut))
          return failure();
        batchScans[j].push_back(std::move(*seqOut));
      }
    }
    DeviceResults finalResults;
    for (int64_t j = 0; j < carries; ++j) {
      auto type = cast<RankedTensorType>(shapes[index.ids.at(op->getResult(j))].type);
      auto stacked = stack(op, type, batchCarries[j], 0, false);
      if (failed(stacked))
        return failure();
      finalResults.push_back(std::move(*stacked));
    }
    for (int64_t j = 0; j < numScans; ++j) {
      auto type = cast<RankedTensorType>(shapes[index.ids.at(op->getResult(carries + j))].type);
      auto stacked = stack(op, type, batchScans[j], 0, false);
      if (failed(stacked))
        return failure();
      finalResults.push_back(std::move(*stacked));
    }
    return finalResults;
  }
  int64_t carries = int64_t(inputs.size()) - scanned;
  if (scanned <= 0 || carries < 0 || carries > op->getNumResults() || inputs.size() != body.getNumArguments())
    return op->emitOpError("invalid scan argument binding");
  auto backwards = p.list("scan_input_directions");
  auto reverseOutput = p.list("scan_output_directions");
  if ((backwards && int64_t(backwards.size()) != scanned) ||
      (reverseOutput && reverseOutput.size() != op->getNumResults() - carries))
    return op->emitOpError("invalid scan direction count");
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  SmallVector<int64_t> axes;
  int64_t count = -1;
  bool anyDynamic = false;
  DeviceValue runtimeLen;
  for (int64_t j = 0; j < scanned; ++j) {
    const auto &x = inputs[carries + j];
    auto type = dyn_cast<RankedTensorType>(x.logical);
    if (!type)
      return op->emitOpError("unresolved scan iteration domain");
    int64_t axis = axisAt(p, "scan_input_axes", j, type.getRank());
    if (axis < 0 || axis >= type.getRank())
      return op->emitOpError("unresolved scan iteration domain");
    // Refuse Scan when an iteration/slice axis lacks a sound finite bound (never silently run 0 trips).
    auto hasSoundScanBound = [](const DeviceTensor &t, RankedTensorType rt, int64_t a) {
      if (!rt.isDynamicDim(a))
        return true;
      if (int64_t(t.dimBounds.size()) == rt.getRank() && t.dimBounds[a].first >= 0 &&
          t.dimBounds[a].first <= t.dimBounds[a].second && t.dimBounds[a].second <= INT32_MAX)
        return true;
      if (t.capacity <= 0)
        return false;
      for (int64_t k = 0; k < rt.getRank(); ++k) {
        if (k == a)
          continue;
        if (rt.isDynamicDim(k)) {
          if (int64_t(t.dimBounds.size()) != rt.getRank() || t.dimBounds[k].first < 1 ||
              t.dimBounds[k].first > t.dimBounds[k].second)
            return false;
        } else if (rt.getDimSize(k) < 1) {
          return false;
        }
      }
      return true;
    };
    if (!hasSoundScanBound(x, type, axis))
      return op->emitOpError("unresolved scan iteration domain");
    int64_t lim = x.limit(axis);
    if (lim < 0)
      return op->emitOpError("unresolved scan iteration domain");
    for (int64_t d = 0; d < type.getRank(); ++d)
      if (d != axis && (!hasSoundScanBound(x, type, d) || x.limit(d) < 0))
        return op->emitOpError("unresolved scan iteration domain");
    bool isDyn = !type.hasStaticShape();
    anyDynamic |= isDyn;
    DeviceValue thisLen = dim(x, axis, words);
    if (j == 0) {
      runtimeLen = thisLen;
      count = lim;
    } else {
      Value same = words.equal(thisLen, runtimeLen);
      Value mismatch = arith::SubIOp::create(b, loc, words.constant(1), same);
      device.status.include(b, loc, mismatch, 1, 2);
      count = std::min(count, lim);
    }
    axes.push_back(axis);
  }
  if (count < 0)
    return op->emitOpError("unresolved scan iteration domain");
  bool needLenGuard = anyDynamic;
  // Pre-slice inputs when dynamic reverse needs runtime index selection.
  SmallVector<DeviceResults, 2> dynSlices(scanned);
  if (needLenGuard) {
    for (int64_t j = 0; j < scanned; ++j) {
      if (!(backwards && backwards[j]))
        continue;
      const auto &x = inputs[carries + j];
      auto type = cast<RankedTensorType>(x.logical);
      int64_t axis = axes[j];
      SmallVector<int64_t> sliceCaps;
      for (int64_t d = 0; d < type.getRank(); ++d)
        if (d != axis)
          sliceCaps.push_back(x.limit(d));
      for (int64_t k = 0; k < count; ++k) {
        auto sliced = sliceRuntimeAxis(op, device, b, lanes, words, x, axis, words.constant(k), sliceCaps, Value());
        if (failed(sliced))
          return failure();
        dynSlices[j].push_back(std::move(*sliced));
      }
    }
  }
  DeviceResults state(inputs.take_front(carries));
  SmallVector<DeviceResults, 2> history(op->getNumResults() - carries);
  SmallVector<Value> iterLive;
  for (int64_t i = 0; i < count; ++i) {
    Value live = needLenGuard ? words.less(words.integer(i), runtimeLen) : Value();
    iterLive.push_back(live);
    DeviceResults args(state);
    for (int64_t j = 0; j < scanned; ++j) {
      const auto &x = inputs[carries + j];
      auto type = cast<RankedTensorType>(x.logical);
      int64_t axis = axes[j];
      if (!needLenGuard && type.hasStaticShape()) {
        int64_t which = backwards && backwards[j] ? count - i - 1 : i;
        SmallVector<int64_t> dims(type.getShape());
        dims.erase(dims.begin() + axis);
        auto &slice = args.emplace_back();
        slice.logical = RankedTensorType::get(dims, type.getElementType());
        slice.capacity = count ? x.capacity / count : 0;
        if (isa<source::StringType>(type.getElementType())) {
          if (!validStringTensor(x, lanes))
            return op->emitOpError("invalid string vector result binding");
          int64_t sc = x.stringCapacity;
          int64_t totalBytes = 0;
          if (slice.capacity > 0 && (llvm::MulOverflow(slice.capacity, sc, totalBytes) || totalBytes > INT32_MAX))
            return op->emitOpError("invalid scan string storage volume");
          slice.stringCapacity = sc;
          for (int64_t start = 0; start < slice.capacity; start += lanes) {
            SmallVector<int64_t> offsets;
            for (int64_t pos = start; pos < std::min(start + lanes, slice.capacity); ++pos) {
              auto coord = coordinates(pos, dims);
              coord.insert(coord.begin() + axis, which);
              auto at = flatten(coord, type.getShape());
              if (failed(at))
                return op->emitOpError("invalid scan slice");
              offsets.push_back(*at);
            }
            slice.stringLengths.push_back(device.moves.take(loc, x.stringLengths, offsets));
          }
          for (int64_t bStart = 0; bStart < totalBytes; bStart += lanes) {
            SmallVector<int64_t> byteOffsets;
            for (int64_t bPos = bStart; bPos < std::min(bStart + lanes, totalBytes); ++bPos) {
              int64_t elemPos = bPos / sc;
              int64_t byteIdx = bPos % sc;
              auto coord = coordinates(elemPos, dims);
              coord.insert(coord.begin() + axis, which);
              auto at = flatten(coord, type.getShape());
              if (failed(at))
                return op->emitOpError("invalid scan slice");
              byteOffsets.push_back((*at) * sc + byteIdx);
            }
            slice.low.push_back(device.moves.take(loc, x.low, byteOffsets));
          }
        } else {
          for (int64_t start = 0; start < slice.capacity; start += lanes) {
            SmallVector<int64_t> offsets;
            for (int64_t pos = start; pos < std::min(start + lanes, slice.capacity); ++pos) {
              auto coord = coordinates(pos, dims);
              coord.insert(coord.begin() + axis, which);
              auto at = flatten(coord, type.getShape());
              if (failed(at))
                return op->emitOpError("invalid scan slice");
              offsets.push_back(*at);
            }
            slice.append(x.read(device.moves, loc, offsets));
          }
        }
      } else if (backwards && backwards[j]) {
        DeviceValue srcIdx = words.plus(runtimeLen, words.integer(-(i + 1)));
        DeviceTensor selected = dynSlices[j].front();
        for (int64_t k = 1; k < count; ++k) {
          auto picked = join(op, selected.logical, words.equal(srcIdx, words.integer(k)),
                             dynSlices[j][k], selected);
          if (failed(picked))
            return failure();
          selected = std::move(*picked);
        }
        args.push_back(std::move(selected));
      } else {
        SmallVector<int64_t> sliceCaps;
        for (int64_t d = 0; d < type.getRank(); ++d)
          if (d != axis)
            sliceCaps.push_back(x.limit(d));
        auto sliced = sliceRuntimeAxis(op, device, b, lanes, words, x, axis, words.constant(i), sliceCaps, live);
        if (failed(sliced))
          return failure();
        args.push_back(std::move(*sliced));
      }
    }
    auto yielded = run(body, args, live);
    if (failed(yielded))
      return failure();
    for (int64_t j = 0; j < carries; ++j) {
      if (needLenGuard) {
        auto updated = join(op, state[j].logical, live, (*yielded)[j], state[j]);
        if (failed(updated))
          return failure();
        state[j] = std::move(*updated);
      } else {
        state[j] = (*yielded)[j];
      }
    }
    for (auto [j, samples] : llvm::enumerate(history)) {
      auto &sample = (*yielded)[carries + j];
      if (isa<source::StringType>(getElementTypeOrSelf(sample.logical)) || sample.stringCapacity >= 0) {
        if (needLenGuard) {
          auto masked = maskStringTensor(op, b, loc, lanes, words, sample, live);
          if (failed(masked))
            return failure();
          samples.push_back(std::move(*masked));
        } else {
          if (!validStringTensor(sample, lanes))
            return op->emitOpError("invalid string vector result binding");
          samples.push_back(sample);
        }
        continue;
      }
      if (needLenGuard) {
        auto pad = zero(device, loc, sample.logical);
        auto mask = words.mask(live);
        DeviceTensor masked;
        masked.logical = sample.logical;
        masked.capacity = sample.capacity;
        masked.dimensions = sample.dimensions;
        masked.dimBounds = sample.dimBounds;
        for (size_t slot = 0; slot < sample.low.size(); ++slot)
          masked.append(words.select(mask, sample.at(slot), pad));
        samples.push_back(std::move(masked));
      } else {
        samples.push_back(sample);
      }
    }
  }
  // Helper: reify symbolic non-scan extents when count == 0 without executing the body (never forge 0).
  auto inferZeroTripDims = [&](int64_t outIdx, RankedTensorType outType, int64_t outAxis,
                               SmallVectorImpl<DeviceValue> &fbDims, SmallVectorImpl<int64_t> &fbCaps) {
    Operation *term = body.getTerminator();
    if (!term || size_t(carries + outIdx) >= term->getNumOperands())
      return;
    Value yv = term->getOperand(carries + outIdx);
    auto resolveScanArg = [&](unsigned argNo) -> std::optional<SmallVector<std::tuple<DeviceValue, int64_t, int64_t>, 4>> {
      SmallVector<std::tuple<DeviceValue, int64_t, int64_t>, 4> out;
      if (argNo < unsigned(carries)) {
        const auto &c = inputs[argNo];
        auto ct = dyn_cast_if_present<RankedTensorType>(c.logical);
        if (!ct)
          return std::nullopt;
        for (int64_t d = 0; d < ct.getRank(); ++d) {
          if (!ct.isDynamicDim(d))
            out.emplace_back(words.integer(ct.getDimSize(d)), ct.getDimSize(d), ct.getDimSize(d));
          else if (d < int64_t(c.dimensions.size()) && c.dimensions[d].low)
            out.emplace_back(c.dimensions[d], c.limit(d), c.least(d) == c.limit(d) ? c.limit(d) : -1);
          else
            return std::nullopt;
        }
        return out;
      }
      unsigned si = argNo - unsigned(carries);
      if (si < unsigned(scanned)) {
        const auto &x = inputs[carries + si];
        auto xt = dyn_cast_if_present<RankedTensorType>(x.logical);
        if (!xt)
          return std::nullopt;
        for (int64_t d = 0; d < xt.getRank(); ++d) {
          if (d == axes[si])
            continue;
          if (!xt.isDynamicDim(d))
            out.emplace_back(words.integer(xt.getDimSize(d)), xt.getDimSize(d), xt.getDimSize(d));
          else if (d < int64_t(x.dimensions.size()) && x.dimensions[d].low)
            out.emplace_back(x.dimensions[d], x.limit(d), x.least(d) == x.limit(d) ? x.limit(d) : -1);
          else
            return std::nullopt;
        }
        return out;
      }
      return std::nullopt;
    };
    if (auto reified = reifySymbolicBodyShape(yv, body, words, bound, resolveScanArg)) {
      if (int64_t(reified->size()) == outType.getRank() - 1) {
        for (const auto &sd : *reified) {
          fbDims.push_back(std::get<0>(sd));
          fbCaps.push_back(std::get<1>(sd));
        }
      }
    }
    (void)outAxis;
  };
  for (auto [j, samples] : llvm::enumerate(history)) {
    auto type = cast<RankedTensorType>(shapes[index.ids.at(op->getResult(carries + j))].type);
    auto axis = axisAt(p, "scan_output_axes", j, type.getRank());
    if (needLenGuard && axis >= 0 && axis < type.getRank() && !type.isDynamicDim(axis)) {
      Value bad = arith::SubIOp::create(b, loc, words.constant(1),
                                        words.equal(runtimeLen, words.integer(type.getDimSize(axis))));
      device.status.include(b, loc, bad, 1, 2);
    }
    SmallVector<DeviceValue, 4> fbDims;
    SmallVector<int64_t, 4> fbCaps;
    if (samples.empty() && !type.hasStaticShape())
      inferZeroTripDims(j, type, axis, fbDims, fbCaps);
    auto result = stackTensors(op, device, b, lanes, type, samples, axis, reverseOutput && reverseOutput[j],
                               needLenGuard ? runtimeLen : DeviceValue{}, fbDims, fbCaps, iterLive);
    if (failed(result))
      return failure();
    state.push_back(std::move(*result));
  }
  return state;
}
} // namespace tspc::ir
