// Direct StableHLO retains its standard operations at IR-1. Evaluate a
// single verified application over live SSA operands. The compiler, ISS
// and installed runtime do not link the reference interpreter.
#include "StableRegions.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/reference/Ops.h"
#include "stablehlo/reference/Process.h"
#include "stablehlo/transforms/Passes.h"
#include "llvm/ADT/APFloat.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

using namespace mlir;
namespace tspc::reference {
namespace {
Type storage(Type element) {
  if (auto q = dyn_cast<quant::QuantizedType>(element)) return q.getStorageType();
  return element;
}

} // namespace

stablehlo::InterpreterValue pack(const Tensor &input) {
  if (isa<stablehlo::TokenType>(input.element))
    return stablehlo::Token(input.element.getContext());
  auto ty = RankedTensorType::get(input.shape, storage(input.element));
  std::vector<uint8_t> bytes(input.count() * input.width());
  input.copy(0, bytes);
  auto dense = DenseElementsAttr::getFromRawBuffer(ty, llvm::ArrayRef<char>(
      reinterpret_cast<const char *>(bytes.data()), bytes.size()));
  return stablehlo::makeTensor(dense);
}

namespace {
Tensor unpack(stablehlo::InterpreterValue value, Type type) {
  if (value.isToken() && isa<stablehlo::TokenType>(type)) {
    Tensor result;
    result.element = type;
    return result;
  }
  if (!value.isTensor()) throw Error("non-tensor result in element computation");
  auto data = value.getTensor();
  auto element = getElementTypeOrSelf(type);
  if (storage(element) != data.getElementType())
    throw Error("direct StableHLO result storage type changed");
  Tensor result(element, Extents(data.getType().getShape()));
  if (!result.data->empty())
    std::memcpy(result.data->data(), data.getData(), result.data->size());
  return result;
}

// Scalar leaves and rendezvous use the reference library. Invoke local
// bodies in Evaluator::run to retain every captured value and observation.
template <typename F>
void writeDequantizedFloat(Tensor &out, int64_t i, F val) {
  if (out.element.isF64()) {
    out.write<double>(i, static_cast<double>(val));
    return;
  }
  if (out.element.isF32()) {
    out.write<float>(i, static_cast<float>(val));
    return;
  }
  if (auto ft = dyn_cast<FloatType>(out.element)) {
    if (isa<Float4E2M1FNType, Float8E8M0FNUType>(ft)) {
      convert(out, i, Real(val), /*saturate=*/false, "nearest");
      return;
    }
    llvm::APFloat f(val);
    bool losesInfo = false;
    f.convert(ft.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
    uint64_t bits = f.bitcastToAPInt().getZExtValue();
    if (out.width() == 1)
      out.write<uint8_t>(i, static_cast<uint8_t>(bits));
    else
      out.write<uint16_t>(i, static_cast<uint16_t>(bits));
    return;
  }
  throw Error("unsupported floating dequantize target");
}

template <typename F>
int64_t quantizeNearestEven(F val, int64_t qmin, int64_t qmax) {
  if (std::isnan(val))
    return std::clamp<int64_t>(0, qmin, qmax);
  constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
  constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
  const F two63 = std::ldexp(F(1.0), 63);
  if (val <= -two63 || (qmin != kI64Min && val <= F(qmin)))
    return qmin;
  if (val >= two63 || (qmax != kI64Max && val >= F(qmax)))
    return qmax;
  F fl = std::floor(val);
  F rem = val - fl;
  int64_t base = static_cast<int64_t>(fl);
  if (base < qmax && (rem > F(0.5) || (rem == F(0.5) && ((base & 1) != 0))))
    ++base;
  return std::clamp<int64_t>(base, qmin, qmax);
}

struct QuantParams {
  quant::UniformQuantizedType qt;
  quant::UniformQuantizedPerAxisType qp;
  int64_t qDim = 0;
  ArrayRef<double> scales;
  ArrayRef<int64_t> zps;

  QuantParams(quant::QuantizedType q, ArrayRef<int64_t> shape, const char *errMsg)
      : qt(dyn_cast<quant::UniformQuantizedType>(q)),
        qp(dyn_cast<quant::UniformQuantizedPerAxisType>(q)) {
    if (!qt && !qp)
      throw Error(errMsg);
    if (qp) {
      qDim = qp.getQuantizedDimension();
      scales = qp.getScales();
      zps = qp.getZeroPoints();
      if (qDim < 0 || size_t(qDim) >= shape.size())
        throw Error("invalid quantized dimension");
    }
  }

  std::pair<double, int64_t> at(ArrayRef<int64_t> shape, int64_t i) const {
    if (qt)
      return {qt.getScale(), qt.getZeroPoint()};
    int64_t ax = positions(shape, i)[qDim];
    if (ax < 0 || size_t(ax) >= scales.size() || size_t(ax) >= zps.size())
      throw Error("quantization axis index out of bounds");
    return {scales[ax], zps[ax]};
  }
};

Tensor uniformDequantizeTensor(const Tensor &src, Type dstElem) {
  auto q = dyn_cast<quant::QuantizedType>(src.element);
  if (!q)
    throw Error("expected quantized source tensor");
  QuantParams params(q, src.shape, "unsupported quantized type");
  unsigned width = q.getStorageTypeIntegralWidth();
  Tensor out(dstElem, src.shape);
  bool expressedF64 = q.getExpressedType().isF64();
  for (int64_t i = 0; i < src.count(); ++i) {
    auto [scale, zp] = params.at(src.shape, i);
    uint64_t raw = 0;
    src.copy(i, {reinterpret_cast<uint8_t *>(&raw), src.width()});
    int64_t qInt = q.isSigned()
                       ? llvm::APInt(width, raw).getSExtValue()
                       : int64_t(llvm::APInt(width, raw).getZExtValue());
    if (expressedF64) {
      double val = (double(qInt) - double(zp)) * scale;
      writeDequantizedFloat(out, i, val);
    } else if (width == 32) {
      float diff = static_cast<float>(double(qInt) - double(zp));
      float val = diff * static_cast<float>(scale);
      writeDequantizedFloat(out, i, val);
    } else {
      float val = (static_cast<float>(qInt) - static_cast<float>(zp)) * static_cast<float>(scale);
      writeDequantizedFloat(out, i, val);
    }
  }
  return out;
}

Tensor uniformQuantizeTensor(const Tensor &src, Type dstElem) {
  auto q = dyn_cast<quant::QuantizedType>(dstElem);
  if (!q)
    throw Error("expected quantized target tensor");
  QuantParams params(q, src.shape, "unsupported target quantized type");
  unsigned width = q.getStorageTypeIntegralWidth();
  int64_t qmin = q.getStorageTypeMin();
  int64_t qmax = q.getStorageTypeMax();
  Tensor out(dstElem, src.shape);
  auto writeCode = [&](int64_t i, int64_t clamped) {
    uint64_t bits = static_cast<uint64_t>(clamped);
    if (width < 8)
      bits &= (uint64_t(1) << width) - 1;
    switch (out.width()) {
    case 1: out.write<uint8_t>(i, static_cast<uint8_t>(bits)); break;
    case 2: out.write<uint16_t>(i, static_cast<uint16_t>(bits)); break;
    case 4: out.write<uint32_t>(i, static_cast<uint32_t>(bits)); break;
    case 8: out.write<uint64_t>(i, bits); break;
    default: throw Error("unsupported quantized storage width");
    }
  };
  if (auto srcQ = dyn_cast<quant::QuantizedType>(src.element)) {
    if (srcQ == q) {
      Tensor copy = src;
      copy.element = dstElem;
      return copy;
    }
    QuantParams srcParams(srcQ, src.shape, "unsupported quantized source type");
    unsigned srcWidth = srcQ.getStorageTypeIntegralWidth();
    bool highPrecision = q.getExpressedType().isF64() || srcQ.getExpressedType().isF64();
    for (int64_t i = 0; i < src.count(); ++i) {
      auto [inScale, inZp] = srcParams.at(src.shape, i);
      auto [outScale, outZp] = params.at(src.shape, i);
      uint64_t raw = 0;
      src.copy(i, {reinterpret_cast<uint8_t *>(&raw), src.width()});
      int64_t qInt = srcQ.isSigned()
                         ? llvm::APInt(srcWidth, raw).getSExtValue()
                         : int64_t(llvm::APInt(srcWidth, raw).getZExtValue());
      double mergedScale = inScale / outScale;
      double mergedZp = double(outZp) - double(inZp) * mergedScale;
      int64_t clamped = 0;
      if (highPrecision) {
        double val = double(qInt) * mergedScale + mergedZp;
        clamped = quantizeNearestEven<double>(val, qmin, qmax);
      } else {
        float ms = static_cast<float>(mergedScale);
        float mz = static_cast<float>(mergedZp);
        float val = static_cast<float>(qInt) * ms;
        if (mz != 0.0f)
          val += mz;
        clamped = (width >= 32) ? quantizeNearestEven<double>(double(val), qmin, qmax)
                                : quantizeNearestEven<float>(val, qmin, qmax);
      }
      writeCode(i, clamped);
    }
    return out;
  }
  for (int64_t i = 0; i < src.count(); ++i) {
    auto [scale, zp] = params.at(src.shape, i);
    int64_t clamped = 0;
    if (src.element.isF64() || q.getExpressedType().isF64()) {
      double x = src.element.isF64()
                     ? src.read<double>(i)
                     : (src.element.isF32() ? double(src.read<float>(i)) : number(src, i));
      clamped = quantizeNearestEven<double>((x / scale) + double(zp), qmin, qmax);
    } else {
      float x = src.element.isF32() ? src.read<float>(i) : static_cast<float>(number(src, i));
      float shifted = (x / static_cast<float>(scale)) + static_cast<float>(zp);
      clamped = (width >= 32) ? quantizeNearestEven<double>(double(shifted), qmin, qmax)
                              : quantizeNearestEven<float>(shifted, qmin, qmax);
    }
    writeCode(i, clamped);
  }
  return out;
}

Results applyStandard(Operation &op, Args inputs, stablehlo::Process *process) {
  auto *ctx = op.getContext();
  auto loc = op.getLoc();
  auto module = OwningOpRef<ModuleOp>(ModuleOp::create(loc));
  OpBuilder builder(ctx);
  builder.setInsertionPointToStart(module->getBody());
  auto needsManualQuant = [](Type t) {
    return isa<quant::QuantizedType>(getElementTypeOrSelf(t));
  };
  bool manualQuant = llvm::any_of(op.getOperandTypes(), needsManualQuant) ||
                     llvm::any_of(op.getResultTypes(), needsManualQuant);
  bool rawStorageQuant = false;
  if (manualQuant) {
    if (isa<stablehlo::BitcastConvertOp>(op)) {
      rawStorageQuant = true;
    } else if (isa<stablehlo::ReshapeOp, stablehlo::DynamicReshapeOp,
                   stablehlo::BroadcastInDimOp, stablehlo::DynamicBroadcastInDimOp,
                   stablehlo::SliceOp, stablehlo::DynamicSliceOp, stablehlo::DynamicUpdateSliceOp,
                   stablehlo::GatherOp, stablehlo::DynamicGatherOp,
                   stablehlo::ReverseOp, stablehlo::PadOp, stablehlo::DynamicPadOp>(op)) {
      auto sameQuantStorageParams = [&](quant::QuantizedType a, quant::QuantizedType b) {
        if (a == b)
          return true;
        auto pa = dyn_cast<quant::UniformQuantizedPerAxisType>(a);
        auto pb = dyn_cast<quant::UniformQuantizedPerAxisType>(b);
        if (!pa || !pb)
          return false;
        bool baseMatch = pa.getFlags() == pb.getFlags() &&
                         pa.getStorageType() == pb.getStorageType() &&
                         pa.getExpressedType() == pb.getExpressedType() &&
                         pa.getStorageTypeMin() == pb.getStorageTypeMin() &&
                         pa.getStorageTypeMax() == pb.getStorageTypeMax() &&
                         pa.getScales() == pb.getScales() &&
                         pa.getZeroPoints() == pb.getZeroPoints();
        if (!baseMatch)
          return false;
        int64_t inQDim = pa.getQuantizedDimension();
        int64_t outQDim = pb.getQuantizedDimension();
        if (inQDim == outQDim)
          return true;
        if (isa<stablehlo::ReshapeOp, stablehlo::DynamicReshapeOp>(op)) {
          auto inTy = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
          auto outTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
          if (!inTy || !outTy || !inTy.hasStaticShape() || !outTy.hasStaticShape())
            return false;
          ArrayRef<int64_t> inShape = inTy.getShape();
          ArrayRef<int64_t> outShape = outTy.getShape();
          if (inQDim < 0 || size_t(inQDim) >= inShape.size() ||
              outQDim < 0 || size_t(outQDim) >= outShape.size())
            return false;
          if (inShape[inQDim] != outShape[outQDim])
            return false;
          int64_t inLead = 1, outLead = 1, inTrail = 1, outTrail = 1;
          for (int64_t d = 0; d < inQDim; ++d) inLead *= inShape[d];
          for (int64_t d = 0; d < outQDim; ++d) outLead *= outShape[d];
          for (size_t d = size_t(inQDim) + 1; d < inShape.size(); ++d) inTrail *= inShape[d];
          for (size_t d = size_t(outQDim) + 1; d < outShape.size(); ++d) outTrail *= outShape[d];
          return inLead == outLead && inTrail == outTrail;
        }
        if (isa<stablehlo::BroadcastInDimOp, stablehlo::DynamicBroadcastInDimOp>(op)) {
          auto inTy = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
          auto outTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
          if (!inTy || !outTy || !inTy.hasStaticShape() || !outTy.hasStaticShape())
            return false;
          ArrayRef<int64_t> inShape = inTy.getShape();
          ArrayRef<int64_t> outShape = outTy.getShape();
          ArrayRef<int64_t> bdims;
          if (auto b = dyn_cast<stablehlo::BroadcastInDimOp>(op))
            bdims = b.getBroadcastDimensions();
          else
            bdims = cast<stablehlo::DynamicBroadcastInDimOp>(op).getBroadcastDimensions();
          if (inQDim < 0 || size_t(inQDim) >= bdims.size() ||
              size_t(inQDim) >= inShape.size() || outQDim < 0 || size_t(outQDim) >= outShape.size())
            return false;
          return bdims[inQDim] == outQDim && inShape[inQDim] == outShape[outQDim];
        }
        return false;
      };
      quant::QuantizedType firstQuant;
      bool sameQuant = true;
      auto inspect = [&](Type t) {
        if (auto q = dyn_cast<quant::QuantizedType>(getElementTypeOrSelf(t))) {
          if (!firstQuant)
            firstQuant = q;
          else if (!sameQuantStorageParams(firstQuant, q))
            sameQuant = false;
        }
      };
      for (Type t : op.getOperandTypes()) inspect(t);
      for (Type t : op.getResultTypes()) inspect(t);
      rawStorageQuant = sameQuant && bool(firstQuant);
    }
  }
  auto replaceElem = [](Type t, Type elem) -> Type {
    if (auto r = dyn_cast<RankedTensorType>(t))
      return RankedTensorType::get(r.getShape(), elem, r.getEncoding());
    if (isa<UnrankedTensorType>(t))
      return UnrankedTensorType::get(elem);
    return elem;
  };
  auto loweredQuantType = [&](Type t) -> Type {
    if (auto q = dyn_cast<quant::QuantizedType>(getElementTypeOrSelf(t)))
      return replaceElem(t, rawStorageQuant ? q.getStorageType() : q.getExpressedType());
    return t;
  };
  SmallVector<Type> types;
  types.reserve(op.getNumOperands());
  for (Type t : op.getOperandTypes())
    types.push_back(manualQuant ? loweredQuantType(t) : t);
  SmallVector<Type> resTypes;
  resTypes.reserve(op.getNumResults());
  for (Type t : op.getResultTypes())
    resTypes.push_back(manualQuant ? loweredQuantType(t) : t);

  SmallVector<Tensor> workInputs;
  workInputs.reserve(inputs.size());
  for (const Tensor &in : inputs) {
    if (manualQuant) {
      if (auto q = dyn_cast<quant::QuantizedType>(in.element)) {
        if (rawStorageQuant) {
          Tensor rawIn = in;
          rawIn.element = q.getStorageType();
          workInputs.push_back(std::move(rawIn));
        } else {
          workInputs.push_back(uniformDequantizeTensor(in, q.getExpressedType()));
        }
        continue;
      }
    }
    workInputs.push_back(in);
  }

  auto fn = func::FuncOp::create(builder, loc, "main", builder.getFunctionType(types, resTypes));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);
  IRMapping map;
  SmallVector<stablehlo::InterpreterValue> args;
  SmallVector<Type> liveTypes;
  auto bind = [&](Value v, const Tensor &input) {
    auto arg = block->getArgument(args.size());
    map.map(v, arg);
    args.push_back(pack(input));
    liveTypes.push_back(isa<stablehlo::TokenType>(input.element)
                            ? input.element : RankedTensorType::get(input.shape, input.element));
  };
  for (auto [v, input] : llvm::zip(op.getOperands(), workInputs)) bind(v, input);
  auto *cloned = builder.clone(op, map);
  if (manualQuant) {
    for (auto [res, resTy] : llvm::zip(cloned->getResults(), resTypes))
      res.setType(resTy);
  }
  if (auto dot = dyn_cast<stablehlo::DotOp>(cloned)) {
    int64_t lhsRank = int64_t(workInputs[0].shape.size());
    if (lhsRank > 0) {
      auto dnums = stablehlo::DotDimensionNumbersAttr::get(ctx, {}, {}, {lhsRank - 1}, {0});
      auto dg = stablehlo::DotGeneralOp::create(
          builder, loc, cloned->getResult(0).getType(),
          cloned->getOperand(0), cloned->getOperand(1),
          dnums, dot.getPrecisionConfigAttr(), Attribute());
      dot.erase();
      cloned = dg.getOperation();
    }
  }
  func::ReturnOp::create(builder, loc, cloned->getResults());
  auto quantized = [](Type t) { return isa<quant::QuantizedType>(getElementTypeOrSelf(t)); };
  auto dynamic = [](Type t) {
    auto shaped = dyn_cast<ShapedType>(t);
    return shaped && !shaped.hasStaticShape();
  };
  bool refine = llvm::any_of(types, dynamic) || llvm::any_of(resTypes, dynamic);
  bool dequantize = !manualQuant && (llvm::any_of(types, quantized) || llvm::any_of(resTypes, quantized));
  if (refine || dequantize) {
    PassManager pm(ctx);
    if (refine) stablehlo::createStablehloRemoveDynamismPipeline(pm, liveTypes);
    if (dequantize) stablehlo::createStablehloLowerQuantPipeline(pm);
    if (failed(pm.run(*module))) throw Error("failed to refine direct StableHLO application");
    fn = module->lookupSymbol<func::FuncOp>("main");
  }
  if (!fn || llvm::any_of(fn.getResultTypes(), dynamic))
    throw Error("unresolved direct StableHLO shape");
  bool allEmptyResults = fn.getNumResults() > 0 && llvm::all_of(fn.getResultTypes(), [](Type t) {
    auto rt = dyn_cast<RankedTensorType>(t);
    return rt && rt.getNumElements() == 0;
  });
  bool emptyContraction =
      isa<stablehlo::DotOp, stablehlo::DotGeneralOp, stablehlo::ConvolutionOp, stablehlo::DynamicConvOp>(op) &&
      workInputs.size() >= 2 && (workInputs[0].count() == 0 || workInputs[1].count() == 0);
  if (allEmptyResults || emptyContraction) {
    if (fn.getNumResults() != op.getNumResults())
      throw Error("wrong direct StableHLO result count");
    Results tensors;
    for (size_t i = 0; i < op.getNumResults(); ++i) {
      Type origTy = op.getResult(i).getType();
      auto resolvedTy = dyn_cast<RankedTensorType>(fn.getResultTypes()[i]);
      if (!resolvedTy)
        throw Error("unresolved direct StableHLO shape");
      Extents outShape(resolvedTy.getShape());
      if (resolvedTy.getNumElements() == 0) {
        tensors.emplace_back(getElementTypeOrSelf(origTy), std::move(outShape));
      } else if (manualQuant && !rawStorageQuant && isa<quant::QuantizedType>(getElementTypeOrSelf(origTy))) {
        Tensor exprZero(resolvedTy.getElementType(), std::move(outShape));
        tensors.push_back(uniformQuantizeTensor(exprZero, getElementTypeOrSelf(origTy)));
      } else {
        tensors.emplace_back(getElementTypeOrSelf(origTy), std::move(outShape));
      }
    }
    return tensors;
  }
  auto result = stablehlo::eval(fn.getBody(), args, nullptr, process);
  if (result.size() != op.getNumResults()) throw Error("wrong direct StableHLO result count");
  Results tensors;
  for (size_t i = 0; i < result.size(); ++i) {
    Type origTy = op.getResult(i).getType();
    if (manualQuant && !rawStorageQuant && isa<quant::QuantizedType>(getElementTypeOrSelf(origTy))) {
      Tensor exprOut = unpack(result[i], resTypes[i]);
      tensors.push_back(uniformQuantizeTensor(exprOut, getElementTypeOrSelf(origTy)));
    } else {
      tensors.push_back(unpack(result[i], origTy));
    }
  }
  return tensors;
}
} // namespace

Results Evaluator::stable(Operation &op, ArrayRef<Tensor> inputs) {
  if (!process && isa<stablehlo::InfeedOp, stablehlo::OutfeedOp, stablehlo::SendOp, stablehlo::RecvOp,
                      stablehlo::ReplicaIdOp, stablehlo::PartitionIdOp, stablehlo::AllGatherOp,
                      stablehlo::AllToAllOp, stablehlo::AllReduceOp, stablehlo::ReduceScatterOp,
                      stablehlo::CollectiveBroadcastOp, stablehlo::CollectivePermuteOp,
                      stablehlo::CollectiveReduceOp>(op))
    throw Error("StableHLO communication requires a process grid");
  if (isa<stablehlo::InfeedOp>(op)) {
    auto fn = module.lookupSymbol<func::FuncOp>(process->infeed().getValue());
    if (!fn || fn.isExternal() || fn.getNumArguments()) throw Error("missing infeed function");
    auto result = run(fn.front(), {});
    result.push_back(inputs.front());
    return result;
  }
  if (isa<stablehlo::OutfeedOp>(op)) {
    json::Array payload;
    for (auto &t : inputs.drop_back()) payload.push_back(t.encode());
    outfeed.push_back(std::move(payload));
    return {inputs.back()};
  }
  if (isa<stablehlo::RngOp, stablehlo::RngBitGeneratorOp>(op))
    return stableDraw(&op, inputs);
  if (isa<stablehlo::IfOp>(op))
    return conditional(&op, inputs);
  if (isa<stablehlo::WhileOp>(op))
    return loop(&op, inputs);
  if (auto branch = dyn_cast<stablehlo::CaseOp>(op)) {
    auto n = int64_t(op.getNumRegions());
    auto i = static_cast<int64_t>(number(inputs[0], 0));
    if (!n) throw Error("empty case");
    return run(op.getRegion(i >= 0 && i < n ? i : n - 1).front(), {});
  }
  if (isa<stablehlo::TupleOp>(op)) {
    Tensor tuple;
    tuple.element = op.getResult(0).getType();
    tuple.members.assign(inputs.begin(), inputs.end());
    return {tuple};
  }
  if (auto get = dyn_cast<stablehlo::GetTupleElementOp>(op))
    return {inputs[0].members.at(get.getIndex())};
  if (isa<stablehlo::OptimizationBarrierOp>(op))
    return Results(inputs);
  if (!op.getNumResults()) throw Error("unhandled effectful StableHLO observer");
  auto element = getElementTypeOrSelf(op.getResult(0));
  if (isa<stablehlo::UniformDequantizeOp>(op))
    return {uniformDequantizeTensor(inputs[0], element)};
  if (isa<stablehlo::UniformQuantizeOp>(op))
    return {uniformQuantizeTensor(inputs[0], element)};
  if (auto c = dyn_cast<stablehlo::ConstantOp>(op)) {
    auto payload = dyn_cast<DenseElementsAttr>(c.getValue());
    if (!payload) throw Error("unsupported StableHLO literal storage");
    return {unpack(stablehlo::makeTensor(payload), op.getResult(0).getType())};
  }
  bool anyQuantOperand = llvm::any_of(op.getOperandTypes(), [](Type t) {
    return isa<quant::QuantizedType>(getElementTypeOrSelf(t));
  });
  if (auto dot = dyn_cast<stablehlo::DotGeneralOp>(op); dot && element.isF32() && !anyQuantOperand) {
    auto spec = dot.getDotDimensionNumbers();
    return {dotGeneral(inputs, element, spec.getLhsBatchingDimensions(), spec.getRhsBatchingDimensions(),
                       spec.getLhsContractingDimensions(), spec.getRhsContractingDimensions())};
  }
  if (auto transpose = dyn_cast<stablehlo::TransposeOp>(op)) {
    Tensor out = permuted(inputs[0], transpose.getPermutation());
    out.element = element;
    return {std::move(out)};
  }
  if (auto cat = dyn_cast<stablehlo::ConcatenateOp>(op)) {
    Tensor out = concatenate(inputs, cat.getDimension());
    out.element = element;
    return {std::move(out)};
  }
  if ((element.isF32() || element.isSignlessInteger(64)) && !anyQuantOperand) {
    if (isa<stablehlo::NegOp>(op)) return {elementwise("Neg", inputs, element)};
    if (isa<stablehlo::AddOp>(op)) return {pointwise("Add", element, inputs)};
    if (isa<stablehlo::SubtractOp>(op)) return {pointwise("Sub", element, inputs)};
    if (isa<stablehlo::MulOp>(op)) return {pointwise("Mul", element, inputs)};
  }
  if (op.getNumRegions()) {
    auto invoke = [&](unsigned i, Args args) {
      std::string name = op.getName().getStringRef().str();
      if (isa<stablehlo::SelectAndScatterOp>(op)) name += i ? ".scatter" : ".select";
      json::Array bound;
      for (auto &arg : args) bound.push_back(arg.encode());
      regionArguments.push_back(json::Object{{"name", name}, {"start", int64_t(trace.size())},
                                             {"inputs", std::move(bound)}});
      return run(op.getRegion(i).front(), args);
    };
    if (isa<stablehlo::AllReduceOp, stablehlo::CollectiveReduceOp, stablehlo::ReduceScatterOp>(op))
      return stableFold(op, inputs, *process, invoke);
    return stableRegions(op, inputs, invoke);
  }
  return applyStandard(op, inputs, process);
}
} // namespace tspc::reference
