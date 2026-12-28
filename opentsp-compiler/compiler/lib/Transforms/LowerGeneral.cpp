//===- LowerGeneral.cpp - L0 (StableHLO) -> L1 (tsp_tile), the general middle end ---------------------------===//
//
// tspc-lower-general: any step function tspc.fx emits (StableHLO over static shapes, the serving ops
// as composites) becomes a tsp_tile function `@tile` over vector<VL x T> (VL: the machine's lanes).
//
// Layout. Every tensor keeps its lane dimension on the lanes: the last dimension of size > 1 (trailing 1s are layout
// no-ops). The dimensions before it ("leading") enumerate vectors; the lane dimension is cut in chunks of VL.
//   Lanes: v[lead][chunk]; lanes past the end of the last chunk are padding (`clean`: they hold +0).
//   Scal:  one vector per element, the element replicated in all its lanes (reduction results, per-head scalars).
//   Const: a scalar.
// So broadcasts and reshapes that keep the lane dimension only re-index vectors; changing it repacks lanes with
// selects and shifts. Contractions:
//   - over the lane dimension of x against a resident weight: MXM matvec blocks (mxm.f16_rows x VL), as v2;
//   - over the lane dimension of both operands: MXM matvec_dyn, the operand with a free dimension installed as rows;
// Element broadcasts use bit-preserving shifts and selections; they do not convert through MXM precision.
// The serving composites are lowered as tspc v2 lowered them; state pools (opentsp.state_read / state_write) as
// pools in SRAM addressed at the row's state slot.
//
// The arguments of @tile, per wave row r: each runtime f32 tensor's vectors of that row (lead-major, chunk-minor),
// then mask_r (attention), slot_r (KV pools) and sslot_r (state pools). `tsp_tile.args` on @tile lists them.
//
//===--------------------------------------------------------------------------------------------------------===//
#include "tspc/ServingABI.h"
#include "tspc/Transforms/TensorLegalize.h"
#include "tspc/Transforms/IndexedRows.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "tspc/Part/PartOps.h"
#include "tspc/Part/Plan.h"
#include "tspc/Sched/Machine.h"
#include "tspc/Tile/TileOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include <cmath>
#include <numeric>
#include <tuple>

using namespace mlir;
namespace shlo = mlir::stablehlo;
namespace tile = tspc::tile;

namespace {
int64_t vectorWidth() { return tspc::sched::geometry().VL; }
int64_t mxmBlockRows() { return tspc::sched::geometry().BlockRows; }

using Shape = SmallVector<int64_t, 6>;

int64_t prod(ArrayRef<int64_t> s) { return std::accumulate(s.begin(), s.end(), int64_t(1), std::multiplies<>()); }
int64_t chunks(int64_t n) { return (n + vectorWidth() - 1) / vectorWidth(); }
int64_t chunkLen(int64_t n, int64_t j) { return std::min(vectorWidth(), n - vectorWidth() * j); }

// the shape without trailing 1s (rank >= 1)
Shape core(ArrayRef<int64_t> s) {
  Shape c(s.begin(), s.end());
  while (c.size() > 1 && c.back() == 1)
    c.pop_back();
  if (c.empty())
    c.push_back(1);
  return c;
}

// The host ABI indexes the wave row before interpreting each row's layout.
// Do not let removal of trailing unit dimensions merge that row axis into
// the lane dimension (for example [R, 1] must have one lane per row).
Shape runtimeRowShape(ArrayRef<int64_t> full) {
  return core(full.drop_front());
}

// Treat integers as tensor data by default. Only known address operands can
// omit their vector view; a whitelist of arithmetic consumers breaks layout-
// only DAGs whenever a new movement operation is introduced.
bool integerVectorUse(Value value) {
  SmallVector<Value> pending{value};
  llvm::DenseSet<Value> visited;
  while (!pending.empty()) {
    Value current = pending.pop_back_val();
    if (!visited.insert(current).second) continue;
    for (OpOperand &use : current.getUses()) {
      Operation *user = use.getOwner();
      if (isa<shlo::SliceOp, shlo::ReshapeOp, shlo::TransposeOp, shlo::BroadcastInDimOp>(user)) {
        pending.append(user->result_begin(), user->result_end());
        continue;
      }
      if (auto composite = dyn_cast<shlo::CompositeOp>(user)) {
        StringRef name = tspc::servingName(composite.getName());
        unsigned operand = use.getOperandNumber();
        if ((name == "kv_write" && operand == 2) ||
            ((name == "state_read" || name == "state_write") && operand == 1) ||
            ((name == "paged_attention" || name == "paged_attention_masked") && (operand == 3 || operand == 4)))
          continue;
      }
      return true;
    }
  }
  return false;
}

struct TV {
  enum Kind { Lanes, Scal, Const, Res, Pool, Int } kind = Lanes;
  Shape shape;                            // the core shape
  SmallVector<SmallVector<Value>> v;       // Lanes: [lead][chunk]; Scal: [element][0]
  bool clean = true;                       // Lanes: padding lanes are +0
  double cval = 0;                         // Const
  // Res: a window of a resident (2-D [rows, cols] or 1-D); Pool: a state tensor; Int: a runtime integer argument
  std::string sym;
  int64_t row0 = 0, col0 = 0, rows = 1, cols = 1, experts = 1;
  bool is1d = false, f16 = false, fp8 = false, asF32 = false;
  int intIndex = -1;                       // Int: the element (after slicing a [R] argument), -1: the whole
  std::string intName;
  struct SegCol { int64_t off, len; };
  SmallVector<SegCol, 3> segCols;          // Segmented 2-D resident windows along cols (e.g. conv_w)
  SmallVector<std::string> kvPools;        // Per-KV-head pool residents when split
  int64_t slotStart = 0, slotCount = 0, totalSlots = 0;
  int64_t lead() const { return shape.size() > 1 ? prod(ArrayRef<int64_t>(shape).drop_back()) : 1; }
  int64_t n() const { return shape.back(); }
};

struct MeshInfo {
  std::string name;
  int64_t tp = 1, ep = 1, cp = 1, dp = 1;
  SmallVector<int64_t> chips;
};

struct ShardInfo {
  enum Kind { Replicated, Sharded, HeadRep, Segmented, VocabSplits, RatioSplit, PartialSum } kind = Replicated;
  std::string mesh;
  int64_t P = 1, tp = 1, ep = 1, cp = 1, dp = 1;
  int64_t dim = -1, epDim = -1, cpDim = -1, dpDim = -1;
  int64_t heads = 0, rep = 1;
  SmallVector<int64_t, 3> segs, segHeads, segReps;
  SmallVector<int64_t> offsets, sizes;
  int64_t localDim0 = 1, localDim1 = 1;
  bool rowParallel = false, canonicalKv = false, moeFfn = false, branchConcat = false;
  bool partialEp = false, partialTp = false, partialLse = false, dpAttn = false, prefillCp = false;
  int64_t ownerTpRank = -1, ownerDpRank = -1;
};

static std::pair<int64_t, int64_t> cpSlotSpan(int64_t totalS, int64_t cp, int64_t cRank) {
  if (cp <= 1)
    return {0, totalS};
  int64_t base = totalS / cp, rem = totalS % cp;
  int64_t cnt = base + (cRank < rem ? 1 : 0);
  int64_t start = cRank * base + std::min(cRank, rem);
  return {start, cnt};
}

struct MeshCoords {
  int64_t d = 0, e = 0, c = 0, t = 0;
};

static MeshCoords coordsOf(int64_t g, int64_t ep, int64_t cp, int64_t tp) {
  int64_t T = std::max<int64_t>(1, tp);
  int64_t C = std::max<int64_t>(1, cp);
  int64_t E = std::max<int64_t>(1, ep);
  return {g / (E * C * T), (g / (C * T)) % E, (g / T) % C, g % T};
}

static int64_t index4D(int64_t d, int64_t e, int64_t c, int64_t t, int64_t ep, int64_t cp, int64_t tp) {
  return ((d * ep + e) * cp + c) * tp + t;
}

static SmallVector<int64_t> extractSubgroup(ArrayRef<int64_t> chips, int64_t ep, int64_t cp, int64_t tp, int64_t d,
                                            int64_t e, int64_t c, int64_t t, bool alongTp, bool alongCp, bool alongDp,
                                            bool alongEp) {
  int64_t Dp = std::max<int64_t>(1, int64_t(chips.size()) / (ep * cp * tp));
  int64_t dLo = alongDp ? 0 : d, dHi = alongDp ? Dp : d + 1;
  int64_t eLo = alongEp ? 0 : e, eHi = alongEp ? ep : e + 1;
  int64_t cLo = alongCp ? 0 : c, cHi = alongCp ? cp : c + 1;
  int64_t tLo = alongTp ? 0 : t, tHi = alongTp ? tp : t + 1;
  SmallVector<int64_t> out;
  for (int64_t di = dLo; di < dHi; ++di)
    for (int64_t ei = eLo; ei < eHi; ++ei)
      for (int64_t ci = cLo; ci < cHi; ++ci)
        for (int64_t ti = tLo; ti < tHi; ++ti)
          out.push_back(chips[index4D(di, ei, ci, ti, ep, cp, tp)]);
  return out;
}

struct ShardedTV {
  std::string mesh;
  SmallVector<int64_t> chips;
  SmallVector<TV, 1> shards;
  bool hostReplicated = false;
  ShardInfo info;
};

struct Lowering {
  ModuleOp module;
  OpBuilder b;
  Location loc;
  int64_t R = 0, window = 0, pageSize = 16, canonicalTp = 1;
  int64_t currentChip = -1, currentStage = -1;
  llvm::StringSet<> stateSyms;
  llvm::DenseMap<Value, TV> env;
  llvm::DenseMap<Value, ShardedTV> shardedEnv;
  llvm::StringMap<MeshInfo> meshMap;
  SmallVector<std::string> stageMesh, stageTemplate;
  SmallVector<Value> masks, slots, sslots;
  SmallVector<Value> extraMask; // paged_attention_masked: per row, an additive mask over the pool's slots
  llvm::StringMap<SmallVector<Value>> rowInts; // per-row integer arguments by name (slots, sslots, gslots, ...)
  std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, Value> cpMasks; // (totalS, cp, cRank, r) -> mask_cp
  std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>, Value> ringMasks; // (cp, Rloc, cRank, step, rl) -> mask_ring
  SmallVector<SmallVector<Value>> onehots, wslots;
  llvm::StringMap<Value> constCache;
  std::set<std::vector<int32_t>> usedPermuteMaps;
  llvm::DenseSet<Operation *> fusedReshapeChainOps;
  int64_t denseConstantId = 0;
  llvm::StringMap<int64_t> poolRows; // state pool -> rows of one slot
  std::map<std::pair<int64_t, std::string>, TV> segLoadedCache;
  struct PrefillKVPool {
    int64_t dp = 1, ep = 1, cp = 1, tp = 1, HkvLoc = 0, Rloc = 0, D = 0;
    SmallVector<TV, 0> perChip; // each chip's local KV rows: shape [Rloc * HkvLoc, chunks(D)] stored in TV::v
  };
  llvm::DenseMap<Value, PrefillKVPool> prefillKV;

  Lowering(ModuleOp m) : module(m), b(m.getContext()), loc(m.getLoc()) {}

  // ---- vectors and constants ------------------------------------------------------------------------------
  VectorType vt(bool f16) { return VectorType::get({vectorWidth()}, f16 ? b.getF16Type() : b.getF32Type()); }
  VectorType vtFp8() { return VectorType::get({vectorWidth()}, b.getF8E4M3FNType()); }
  bool isF16(Value v) { return cast<VectorType>(v.getType()).getElementType().isF16(); }
  bool isFp8(Value v) { return isa<Float8E4M3FNType>(cast<VectorType>(v.getType()).getElementType()); }
  Value to32(Value v) { return (isF16(v) || isFp8(v)) ? (Value)arith::ExtFOp::create(b, loc, vt(false), v) : v; }
  Value to16(Value v) {
    if (isFp8(v))
      return (Value)arith::ExtFOp::create(b, loc, vt(true), v);
    return isF16(v) ? v : (Value)arith::TruncFOp::create(b, loc, vt(true), v);
  }
  Value toE4M3(Value v) {
    if (isFp8(v))
      return v;
    if (auto ext = v.getDefiningOp<arith::ExtFOp>())
      if (isFp8(ext.getIn()))
        return ext.getIn();
    return (Value)arith::TruncFOp::create(b, loc, vtFp8(), v);
  }

  Value splat(double v, bool f16 = false) {
    auto e = f16 ? b.getF16FloatAttr(v) : b.getF32FloatAttr(v);
    // Cache the rounded declared-type bits: formatted NaNs lose payload/sign,
    // and decimal host values need not distinguish the target representation.
    std::string key = (f16 ? "h" : "f") + std::to_string(e.getValue().bitcastToAPInt().getZExtValue());
    auto it = constCache.find(key);
    if (it != constCache.end())
      return it->second;
    auto t = vt(f16);
    Value c = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(t, e));
    constCache[key] = c;
    return c;
  }
  Value constVec(ArrayRef<float> lanes, bool f16, StringRef key) {
    auto it = constCache.find(key);
    if (it != constCache.end())
      return it->second;
    SmallVector<Attribute> es;
    for (int64_t l = 0; l < vectorWidth(); ++l) {
      float x = l < (int64_t)lanes.size() ? lanes[l] : 0.0f;
      es.push_back(f16 ? (Attribute)b.getF16FloatAttr(x) : (Attribute)b.getF32FloatAttr(x));
    }
    Value c = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vt(f16), es));
    constCache[key] = c;
    return c;
  }

  FailureOr<TV> constantTV(shlo::ConstantOp op) {
    auto attr = dyn_cast<DenseElementsAttr>(op.getValue());
    if (!attr)
      return op.emitOpError("requires a dense constant"), failure();
    TV out;
    out.shape = core(cast<RankedTensorType>(op.getResult().getType()).getShape());
    if (attr.getElementType().isInteger(32) || attr.getElementType().isInteger(8) ||
        attr.getElementType().isInteger(1)) {
      SmallVector<APInt> values;
      for (APInt value : attr.getValues<APInt>()) values.push_back(value);
      auto element = cast<IntegerType>(attr.getElementType());
      auto type = VectorType::get({vectorWidth()}, element);
      out.kind = TV::Lanes;
      for (int64_t i = 0; i < out.lead(); ++i) {
        SmallVector<Value> row;
        for (int64_t j = 0; j < chunks(out.n()); ++j) {
          SmallVector<APInt> lanes(vectorWidth(), APInt(element.getWidth(), 0));
          int64_t offset = i*out.n() + j*vectorWidth();
          for (int64_t k = 0; k < chunkLen(out.n(), j); ++k) lanes[k] = values[offset+k];
          row.push_back(arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, ArrayRef<APInt>(lanes))));
        }
        out.v.push_back(std::move(row));
      }
      return out;
    }
    if (attr.getElementType().isF16()) {
      SmallVector<APFloat> values;
      for (const APFloat &value : attr.getValues<APFloat>()) values.push_back(value);
      auto vectorType = VectorType::get({vectorWidth()}, b.getF16Type());
      out.kind = TV::Lanes;
      for (int64_t i = 0; i < out.lead(); ++i) {
        SmallVector<Value> row;
        for (int64_t j = 0; j < chunks(out.n()); ++j) {
          SmallVector<APFloat> lanes(vectorWidth(), APFloat::getZero(APFloat::IEEEhalf()));
          int64_t offset = i*out.n()+j*vectorWidth();
          for (int64_t k = 0; k < chunkLen(out.n(), j); ++k) lanes[k] = values[offset+k];
          row.push_back(arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vectorType, ArrayRef<APFloat>(lanes))));
        }
        out.v.push_back(std::move(row));
      }
      out.clean = true;
      return out;
    }
    if (attr.isSplat()) {
      out.kind = TV::Const;
      out.cval = attr.getElementType().isInteger(1)
                     ? (attr.getSplatValue<bool>() ? 1.0 : 0.0)
                     : (attr.getElementType().isIntOrIndex() ? (double)attr.getSplatValue<APInt>().getSExtValue()
                                                             : attr.getSplatValue<APFloat>().convertToDouble());
      return out;
    }
    if (!attr.getElementType().isF32() && !attr.getElementType().isF16())
      return op.emitOpError("nonuniform constants require f32 or f16 elements"), failure();
    SmallVector<float> values;
    for (const APFloat &value : attr.getValues<APFloat>())
      values.push_back(value.convertToFloat());
    out.kind = TV::Lanes;
    std::string key = "dense" + std::to_string(denseConstantId++);
    for (int64_t i = 0; i < out.lead(); ++i) {
      SmallVector<Value> row;
      for (int64_t j = 0; j < chunks(out.n()); ++j) {
        int64_t offset = i * out.n() + j * vectorWidth();
        row.push_back(constVec(ArrayRef<float>(values).slice(offset, chunkLen(out.n(), j)),
                               attr.getElementType().isF16(), key + "_" + std::to_string(offset)));
      }
      out.v.push_back(std::move(row));
    }
    return out;
  }

  FailureOr<TV> convertTV(shlo::ConvertOp op, TV x, Shape shape) {
    Type source = cast<RankedTensorType>(op.getOperand().getType()).getElementType();
    Type target = op.getType().getElementType();
    if (source == target) { x.shape = core(shape); return x; }
    bool sourceInteger = source.isInteger(32) || source.isInteger(8);
    if ((target.isInteger(1) && (sourceInteger || source.isF32() || source.isF16())) ||
        (source.isInteger(1) && target.isInteger(32)) ||
        (source.isInteger(8) && target.isInteger(32)) ||
        (source.isInteger(32) && target.isInteger(8)) ||
        ((source.isF32() || source.isF16()) && target.isInteger(32))) {
      auto integerType = VectorType::get({vectorWidth()}, b.getI32Type());
      auto integer = [&](int32_t n) -> Value {
        return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(integerType, b.getI32IntegerAttr(n)));
      };
      if (source.isInteger(1) && x.kind == TV::Const) {
        TV result = laneTV(shape, {}, true);
        result.v.assign(result.lead(), SmallVector<Value>(chunks(result.n()), integer(x.cval != 0)));
        return result;
      }
      auto lanes = asLanes(op, x);
      if (failed(lanes)) return failure();
      for (auto &row : lanes->v)
        for (Value &value : row) {
          if (target.isInteger(1)) {
            if (sourceInteger)
              value = *emitCmp(shlo::ComparisonDirection::NE,
                  source.isInteger(8) ? (Value)tile::ConvertOp::create(b, loc, integerType, value) : value, integer(0));
            else
              value = *emitCmp(shlo::ComparisonDirection::NE, to32(value), splat(0.0));
          } else if (source.isInteger(1)) {
            value = arith::SelectOp::create(b, loc, value, integer(1), integer(0));
          } else if (source.isInteger(32)) {
            // StableHLO integer narrowing truncates low bits. The ISA's
            // numerical integer conversion saturates, so use a byte copy.
            value = arith::TruncIOp::create(b, loc, VectorType::get({vectorWidth()}, b.getI8Type()), value);
          } else if (source.isF32() || source.isF16()) {
            value = to32(value);
            Value rounded = tile::ConvertOp::create(b, loc, integerType, value);
            Value back = tile::ConvertOp::create(b, loc, vt(false), rounded);
            Value positive = *emitCmp(shlo::ComparisonDirection::GE, value, splat(0.0));
            Value above = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, back, value);
            Value below = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, back, value);
            Value down = arith::SelectOp::create(b, loc, above,
                arith::SubIOp::create(b, loc, rounded, integer(1)), rounded);
            Value up = arith::SelectOp::create(b, loc, below,
                arith::AddIOp::create(b, loc, rounded, integer(1)), rounded);
            value = arith::SelectOp::create(b, loc, positive, down, up);
          } else {
            value = tile::ConvertOp::create(b, loc, integerType, value);
          }
        }
      lanes->shape = core(shape);
      lanes->clean = false;
      return *lanes;
    }
    if ((source.isInteger(32) || source.isInteger(8)) && target.isF32()) {
      if (x.kind == TV::Const) {
        x.shape = core(shape);
        return x;
      }
      auto lanes = asLanes(op, x);
      if (failed(lanes)) return failure();
      for (auto &row : lanes->v)
        for (Value &value : row) value = tile::ConvertOp::create(b, loc, vt(false), value);
      lanes->shape = core(shape);
      return *lanes;
    }
    auto supported = [](Type type) {
      return type.isF32() || type.isF16() || isa<Float8E4M3FNType>(type);
    };
    if (!supported(source) || !supported(target))
      return op.emitOpError("conversions support only f32, f16 and f8E4M3FN"), failure();
    x.shape = core(shape);
    if (x.kind == TV::Const) {
      double value = x.cval;
      // Match the device's saturating E4M3FN conversion, including infinities.
      if (isa<Float8E4M3FNType>(target) && std::abs(value) > 448.0)
        value = std::copysign(448.0, value);
      APFloat rounded(value);
      bool losesInfo = false;
      rounded.convert(cast<FloatType>(target).getFloatSemantics(), APFloat::rmNearestTiesToEven, &losesInfo);
      x.cval = rounded.convertToDouble();
      return x;
    }
    if (x.kind == TV::Res) {
      // Widening storage is a lossless lazy view. A narrowing conversion must
      // materialize, otherwise a later widening would erase its rounding.
      bool lossless = target.isF32() || (target.isF16() && (x.f16 || x.fp8)) ||
                      (isa<Float8E4M3FNType>(target) && x.fp8);
      if (lossless) {
        x.asF32 = target.isF32();
        return x;
      }
      auto lanes = asLanes(op, x);
      if (failed(lanes))
        return failure();
      x = *lanes;
    }
    if (x.kind != TV::Lanes && x.kind != TV::Scal)
      return op.emitOpError("unsupported conversion input"), failure();
    for (auto &row : x.v)
      for (Value &value : row)
        value = target.isF16() ? to16(value) : isa<Float8E4M3FNType>(target) ? toE4M3(value) : to32(value);
    return x;
  }
  Value oneHot(int64_t l) {
    SmallVector<float> oh(vectorWidth(), 0.0f);
    oh[l] = 1.0f;
    return constVec(oh, true, "oh" + std::to_string(l));
  }
  Value rangeMask(int64_t lo, int64_t hi) {
    std::string key = "r" + std::to_string(lo) + "_" + std::to_string(hi);
    auto it = constCache.find(key);
    if (it != constCache.end())
      return it->second;
    SmallVector<bool> bits(vectorWidth());
    for (int64_t l = 0; l < vectorWidth(); ++l)
      bits[l] = lo <= l && l < hi;
    Value c = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(VectorType::get({vectorWidth()}, b.getI1Type()), ArrayRef<bool>(bits)));
    constCache[key] = c;
    return c;
  }
  Value splatBool(bool v) {
    std::string key = v ? "i1_1" : "i1_0";
    auto it = constCache.find(key);
    if (it != constCache.end())
      return it->second;
    Value c = arith::ConstantOp::create(
        b, loc, DenseElementsAttr::get(VectorType::get({vectorWidth()}, b.getI1Type()), b.getBoolAttr(v)));
    constCache[key] = c;
    return c;
  }
  Value shiftBy(Value v, int64_t by) {
    if (by == 0) return v;
    auto amount = b.getIntegerAttr(b.getIntegerType(64, true), by);
    if (cast<VectorType>(v.getType()).getElementType().isInteger(1)) {
      // Predicates have no SXM data representation. Move exact integer 0/1
      // words, then reconstruct the predicate; zero-filled lanes remain false.
      auto type = VectorType::get({vectorWidth()}, b.getI32Type());
      Value zero = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, b.getI32IntegerAttr(0)));
      Value one = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, b.getI32IntegerAttr(1)));
      Value encoded = arith::SelectOp::create(b, loc, v, one, zero);
      Value moved = tile::ShiftOp::create(b, loc, type, encoded, amount);
      return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, moved, one);
    }
    return tile::ShiftOp::create(b, loc, v.getType(), v, amount);
  }
  Value add(Value a, Value c) { return arith::AddFOp::create(b, loc, a, c); }

  // lanes [lo, hi) of x moved to start at lane dst (other lanes +0)
  Value piece(Value x, int64_t lo, int64_t hi, int64_t dst) {
    Value p = (lo == 0 && hi == vectorWidth()) ? x : (Value)arith::SelectOp::create(b, loc, rangeMask(lo, hi), x, zeroLike(x));
    return shiftBy(p, dst - lo);
  }

  // Lanes [from, from + size) of part `part` at lane `to` of the result.
  struct LanePiece {
    int64_t part, from, to, size;
  };

  TV placeLanes(ArrayRef<TV> parts, ArrayRef<LanePiece> pieces, Shape shape) {
    int64_t width = shape.back();
    TV result = laneTV(std::move(shape), {}, true);
    int64_t lead = result.lead();
    for (int64_t i = 0; i < lead; ++i) {
      SmallVector<Value> row(chunks(width));
      for (const LanePiece &piece_ : pieces) {
        for (int64_t f = 0; f < piece_.size;) {
          int64_t src = piece_.from + f, dst = piece_.to + f;
          int64_t sj = src / vectorWidth(), sl = src % vectorWidth(), dj = dst / vectorWidth(), dl = dst % vectorWidth();
          int64_t len = std::min({piece_.size - f, vectorWidth() - sl, vectorWidth() - dl});
          Value pc = piece(parts[piece_.part].v[i][sj], sl, sl + len, dl);
          row[dj] = row[dj] ? (Value)arith::SelectOp::create(b, loc, rangeMask(dl, dl + len), pc, row[dj]) : pc;
          f += len;
        }
      }
      for (Value &v : row)
        if (!v)
          v = splat(0.0);
      result.v.push_back(std::move(row));
    }
    return result;
  }

  Value zeroLike(Value value) {
    auto type = cast<VectorType>(value.getType());
    auto element = type.getElementType();
    if (element.isIntOrIndex())
      return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, b.getIntegerAttr(element, 0)));
    return splat(0.0, element.isF16());
  }

  Value treeSum(SmallVector<Value> xs) {
    while (xs.size() > 1) {
      SmallVector<Value> next;
      for (size_t i = 0; i + 1 < xs.size(); i += 2)
        next.push_back(add(xs[i], xs[i + 1]));
      if (xs.size() % 2)
        next.push_back(xs.back());
      xs = std::move(next);
    }
    return xs[0];
  }

  // ---- MXM primitives --------------------------------------------------------------------------------------
  llvm::DenseMap<Value, bool> roundedMxmCache[2];
  bool roundedMxmValue(Value value, bool fp8 = false) {
    auto &cache = roundedMxmCache[fp8 ? 1 : 0];
    if (auto found = cache.find(value); found != cache.end()) return found->second;
    auto element = cast<VectorType>(value.getType()).getElementType();
    bool rounded = fp8 ? isa<Float8E4M3FNType>(element) : element.isF16();
    if (rounded) { cache[value] = true; return true; }
    if (auto ext = value.getDefiningOp<arith::ExtFOp>()) {
      auto source = cast<VectorType>(ext.getIn().getType()).getElementType();
      rounded = fp8 ? isa<Float8E4M3FNType>(source) : source.isF16();
    } else if (auto select = value.getDefiningOp<arith::SelectOp>()) {
      // Tail cleanup and other exact selections do not widen the value domain.
      // Both arms must qualify: one rounded arm cannot justify narrowing the
      // other arm's arbitrary f32 values. Cache shared DAG proofs once.
      rounded = roundedMxmValue(select.getTrueValue(), fp8) &&
                roundedMxmValue(select.getFalseValue(), fp8);
    } else if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
      if (auto dense = dyn_cast<DenseFPElementsAttr>(constant.getValue()))
        rounded = llvm::all_of(dense.getValues<APFloat>(), [](const APFloat &x) { return x.isZero(); });
    }
    cache[value] = rounded;
    return rounded;
  }

  // General f32 source semantics must survive when MXM's operand format cannot
  // represent them. Use VXM products and reductions; MXM remains an optimization
  // for operands whose source already explicitly rounded to its format.
  Value floatMatvecRows(ArrayRef<Value> rows, Value x) {
    Value output = splat(0.0);
    for (auto [index, row] : llvm::enumerate(rows)) {
      Value product = arith::MulFOp::create(b, loc, to32(row), to32(x));
      Value sum = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), product);
      output = arith::SelectOp::create(b, loc, rangeMask(index, index+1), sum, output);
    }
    return output;
  }

  Value precisionMatvecRows(ArrayRef<Value> rows, Value x) {
    if (!roundedMxmValue(x) || llvm::any_of(rows, [&](Value row) { return !roundedMxmValue(row); }))
      return floatMatvecRows(rows, x);
    SmallVector<Value> halfRows;
    for (Value row : rows) halfRows.push_back(to16(row));
    return matvecRows(halfRows, to16(x));
  }

  // rows (f16 vectors, any number) times x16 -> lanes r = dot(rows[r], x16), packed over VL / BR blocks
  Value matvecRows(ArrayRef<Value> rows, Value x16) {
    Value y;
    for (size_t b0 = 0; b0 < rows.size(); b0 += mxmBlockRows()) {
      SmallVector<Value> blk(rows.begin() + b0, rows.begin() + std::min<size_t>(rows.size(), b0 + mxmBlockRows()));
      Value part = tile::MatvecDynOp::create(b, loc, vt(false), blk, x16);
      part = shiftBy(part, int64_t(b0) % vectorWidth());
      y = y ? (Value)arith::SelectOp::create(b, loc, rangeMask(b0, b0 + blk.size()), part, y) : part;
    }
    return y;
  }
  // Replicate an element with bit-preserving lane moves. MXM extraction via
  // f16 halves loses f32 extremes, subnormals, NaNs and signed zero.
  llvm::DenseMap<std::pair<int64_t, std::pair<Value, int64_t>>, Value> scalCache;
  Value elemSplatBits(Value x, int64_t lane) {
    auto key = std::make_pair(currentChip, std::make_pair(x, lane));
    if (auto it = scalCache.find(key); it != scalCache.end())
      return it->second;
    bool predicate = cast<VectorType>(x.getType()).getElementType().isInteger(1);
    Value data = predicate ? (Value)arith::SelectOp::create(b, loc, x, splat(1.0), splat(0.0)) : x;
    // Distribute broadcasts lane zero within each 16-lane superlane. Seed only
    // the first superlane, then copy whole superlanes across the vector. Permute
    // maps must remain bijective; repeated-index maps are not a broadcast ISA.
    // Preserve the data type: widening f16 would canonicalize NaN payloads.
    Value first = piece(data, lane, lane + 1, 0);
    Value result = tile::DistributeFirstOp::create(b, loc, data.getType(), first);
    for (int64_t width = 16; width < vectorWidth(); width *= 2) {
      Value moved = shiftBy(result, width);
      result = arith::SelectOp::create(b, loc, rangeMask(width, std::min(2 * width, vectorWidth())), moved, result);
    }
    if (predicate)
      result = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, result, splat(1.0));
    scalCache[key] = result;
    return result;
  }

  // Numerical kernels historically consume widened f32 scalar vectors.
  Value elemSplat(Value x, int64_t lane) { return to32(elemSplatBits(x, lane)); }

  // A -infinity attention mask means absence, even when stale K/V is NaN
  // or infinity. Mask scores before reduction and values before multiplication;
  // neither NaN + -inf nor 0 * NaN implements exclusion.
  llvm::DenseMap<std::pair<std::pair<int64_t, int64_t>, std::pair<Value, Value>>, Value> attentionLiveCache;
  Value attentionLive(Value mask, Value extra = {}) {
    auto key = std::make_pair(std::make_pair(currentChip, currentStage), std::make_pair(mask, extra));
    if (auto it = attentionLiveCache.find(key); it != attentionLiveCache.end())
      return it->second;
    Value live = *emitCmp(shlo::ComparisonDirection::NE, mask, splat(-INFINITY));
    if (extra) {
      Value other = *emitCmp(shlo::ComparisonDirection::NE, extra, splat(-INFINITY));
      Value flag = arith::SelectOp::create(b, loc, live,
          arith::SelectOp::create(b, loc, other, splat(1.0), splat(0.0)), splat(0.0));
      live = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, flag, splat(1.0));
    }
    attentionLiveCache[key] = live;
    return live;
  }
  Value attentionScore(Value score, Value mask, Value extra = {}) {
    Value sum = add(score, to32(mask));
    if (extra)
      sum = add(sum, to32(extra));
    return arith::SelectOp::create(b, loc, attentionLive(mask, extra), sum, splat(-INFINITY));
  }
  llvm::DenseMap<Value, Value> attentionFlagsCache;
  llvm::DenseMap<std::pair<std::pair<Value, Value>, int64_t>, Value> attentionSlotCache;
  Value attentionValue(Value value, Value live, int64_t slot, Value onehot = {}) {
    // Mask predicates are shared by all heads/chunks. A reduction broadcasts a
    // selected 0/1 flag in one step instead of VL-wide repeated lane moves.
    auto key = std::make_pair(std::make_pair(live, onehot), slot);
    Value valid;
    if (auto it = attentionSlotCache.find(key); it != attentionSlotCache.end()) {
      valid = it->second;
    } else {
      Value flags;
      if (auto it = attentionFlagsCache.find(live); it != attentionFlagsCache.end()) {
        flags = it->second;
      } else {
        flags = arith::SelectOp::create(b, loc, live, splat(1.0), splat(0.0));
        attentionFlagsCache[live] = flags;
      }
      Value sum;
      if (!onehot && vectorWidth() == 16) {
        // A single superlane can broadcast its selected flag directly. Avoid
        // one full predicate constant per slot on SRAM-constrained profiles.
        sum = tile::DistributeFirstOp::create(b, loc, vt(false), shiftBy(flags, -slot));
      } else {
        Value selected = onehot ? (Value)arith::MulFOp::create(b, loc, flags, to32(onehot))
                                : (Value)arith::SelectOp::create(b, loc, rangeMask(slot, slot + 1), flags, splat(0.0));
        sum = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), selected);
      }
      valid = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, sum, splat(0.0));
      attentionSlotCache[key] = valid;
    }
    return arith::SelectOp::create(b, loc, valid, to32(value), splat(0.0));
  }

  // ---- views ------------------------------------------------------------------------------------------------
  // a value as Lanes of its shape (Scal and Const materialised as replicated vectors; a resident loaded)
  FailureOr<TV> asLanes(Operation *op, const TV &x) {
    if (x.kind == TV::Int && !x.v.empty()) {
      TV value = laneTV(x.shape, x.v, x.clean);
      return asLanes(op, value);
    }
    if (x.kind == TV::Lanes)
      return x;
    TV out;
    out.kind = TV::Lanes;
    out.shape = x.shape;
    if (x.kind == TV::Const) {
      out.v.assign(out.lead(), SmallVector<Value>(chunks(out.n()), splat(x.cval)));
      out.clean = x.cval == 0 && !std::signbit(x.cval);
      return out;
    }
    if (x.kind == TV::Scal) {
      // [.., n] scalars per element -> lanes: each element selected into its lane
      for (int64_t i = 0; i < out.lead(); ++i) {
        SmallVector<Value> row(chunks(out.n()));
        for (int64_t e = 0; e < out.n(); ++e) {
          int64_t j = e / vectorWidth(), l = e % vectorWidth();
          Value s = x.v[i * out.n() + e][0];
          bool isI1 = cast<VectorType>(s.getType()).getElementType().isInteger(1);
          Value z = row[j] ? row[j] : (isI1 ? splatBool(false) : zeroLike(s));
          row[j] = arith::SelectOp::create(b, loc, rangeMask(l, l + 1), s, z);
        }
        out.v.push_back(row);
      }
      return out;
    }
    if (x.kind == TV::Pool && poolRows.count(x.sym)) {   // a state pool read whole: every row, static addresses
      auto sym = FlatSymbolRefAttr::get(b.getContext(), x.sym);
      auto resident = module.lookupSymbol<tile::ResidentOp>(x.sym);
      if (!resident) return op->emitOpError("sequence state resident is unavailable"), failure();
      bool half = cast<ShapedType>(resident.getType()).getElementType().isF16();
      int64_t per = poolRows.lookup(x.sym), n = out.n(), ch = chunks(n);
      for (int64_t i = 0; i < out.lead(); ++i) {
        SmallVector<Value> row;
        for (int64_t j = 0; j < ch; ++j)
          row.push_back(to32(tile::LoadOp::create(b, loc, vt(half), sym, b.getI64IntegerAttr(i * ch + j), b.getI64IntegerAttr(0),
                                             b.getI64IntegerAttr(chunkLen(n, j)))));
        out.v.push_back(row);
      }
      (void)per;
      return out;
    }
    if (x.kind == TV::Res && !x.segCols.empty()) {
      auto ckey = std::make_pair(currentChip, x.sym);
      if (auto it = segLoadedCache.find(ckey); it != segLoadedCache.end())
        return it->second;
      auto sym = FlatSymbolRefAttr::get(b.getContext(), x.sym);
      int64_t rows = x.is1d ? 1 : x.rows;
      int64_t totalCols = 0;
      for (const auto &sc : x.segCols)
        totalCols += sc.len;
      out.shape = x.shape;
      for (int64_t r = 0; r < rows; ++r) {
        SmallVector<Value> row(chunks(totalCols));
        int64_t dstOff = 0;
        for (const auto &sc : x.segCols) {
          for (int64_t j = 0; j < chunks(sc.len); ++j) {
            int64_t cLen = chunkLen(sc.len, j);
            Value v = tile::LoadOp::create(b, loc, x.fp8 ? vtFp8() : vt(x.f16), sym, b.getI64IntegerAttr(x.row0 + r),
                                           b.getI64IntegerAttr(sc.off + vectorWidth() * j), b.getI64IntegerAttr(cLen));
            if ((x.f16 || x.fp8) && x.asF32)
              v = to32(v);
            for (int64_t f = 0; f < cLen;) {
              int64_t dst = dstOff + vectorWidth() * j + f, dj = dst / vectorWidth(), dl = dst % vectorWidth();
              int64_t len = std::min(cLen - f, vectorWidth() - dl);
              Value pc = piece(v, f, f + len, dl);
              row[dj] = row[dj] ? (Value)arith::SelectOp::create(b, loc, rangeMask(dl, dl + len), pc, row[dj]) : pc;
              f += len;
            }
          }
          dstOff += sc.len;
        }
        for (Value &rv : row)
          if (!rv)
            rv = splat(0.0);
        out.v.push_back(std::move(row));
      }
      out.shape = {rows, totalCols};
      auto normalized = reshape(op, out, x.shape);
      if (failed(normalized)) return failure();
      segLoadedCache[ckey] = *normalized;
      return normalized;
    }
    if (x.kind == TV::Res) {
      auto sym = FlatSymbolRefAttr::get(b.getContext(), x.sym);
      auto resident = module.lookupSymbol<tile::ResidentOp>(x.sym);
      if (!resident) return op->emitOpError("resident tensor is unavailable"), failure();
      auto rawType = VectorType::get({vectorWidth()}, cast<RankedTensorType>(resident.getType()).getElementType());
      int64_t rows = x.is1d ? 1 : x.experts * x.rows, n = x.cols;
      for (int64_t r = 0; r < rows; ++r) {
        SmallVector<Value> row;
        for (int64_t j = 0; j < chunks(n); ++j) {
          Value v = tile::LoadOp::create(b, loc, rawType, sym, b.getI64IntegerAttr(x.row0 + r),
                                         b.getI64IntegerAttr(x.col0 + vectorWidth() * j), b.getI64IntegerAttr(chunkLen(n, j)));
          if ((x.f16 || x.fp8) && x.asF32)
            v = to32(v);
          row.push_back(v);
        }
        out.v.push_back(row);
      }
      // Physical resident rows retain trailing unit columns. Normalize only
      // after loading; core(shape) can otherwise make row/lane indexing disagree.
      out.shape = {rows, n};
      return reshape(op, out, x.shape);
    }
    return op->emitOpError("not tensor data"), failure();
  }

  // the replicated vector of element `e` (flat index) of x (any kind)
  Value scalarOf(const TV &x, int64_t e) {
    if (x.kind == TV::Const)
      return splat(x.cval);
    if (x.kind == TV::Scal)
      return x.v[e][0];
    int64_t i = e / x.n(), k = e % x.n();
    return elemSplatBits(x.v[i][k / vectorWidth()], k % vectorWidth());
  }

  TV laneTV(Shape shape, SmallVector<SmallVector<Value>> v, bool clean) {
    TV t;
    t.kind = TV::Lanes;
    t.shape = core(shape);
    // a lane dimension of one element that the core shape drops (e.g. x[:, e:e+1]): one vector per element, the
    // element at lane 0 -> Scal (each element broadcast across its vector)
    if (!v.empty() && int64_t(v.size()) != t.lead() && int64_t(v.size()) == prod(shape)) {
      t.kind = TV::Scal;
      for (auto &row : v)
        row = {elemSplatBits(row[0], 0)};
    }
    t.v = std::move(v);
    t.clean = clean;
    return t;
  }

  FailureOr<TV> resultRows(Operation *op, const TV &value, int64_t rows, int64_t columns) {
    auto lanes = asLanes(op, value);
    if (failed(lanes) || columns != 1 || rows == 1)
      return lanes;
    // Internal views drop trailing unit dimensions. The public row ABI still
    // needs one vector per row, even when each row has just one element.
    TV result = *lanes;
    result.shape = {rows, 1};
    result.v.clear();
    for (int64_t r = 0; r < rows; ++r) {
      Value scalar = scalarOf(*lanes, r);
      result.v.push_back({arith::SelectOp::create(b, loc, rangeMask(0, 1), scalar, zeroLike(scalar))});
    }
    result.clean = true;
    return result;
  }

  // set padding lanes of every vector to `fill`
  void cleanTV(TV &x, double fill = 0.0) {
    if (x.kind != TV::Lanes || (x.clean && fill == 0.0))
      return;
    int64_t last = chunks(x.n()) - 1, ln = chunkLen(x.n(), last);
    if (ln == vectorWidth())
      return;
    for (auto &row : x.v)
      if (cast<VectorType>(row[last].getType()).getElementType().isInteger(32)) {
        auto type = cast<VectorType>(row[last].getType());
        Value tail = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, b.getI32IntegerAttr(int32_t(fill))));
        row[last] = arith::SelectOp::create(b, loc, rangeMask(0, ln), row[last], tail);
      } else
        row[last] = arith::SelectOp::create(b, loc, rangeMask(0, ln), row[last], splat(fill, isF16(row[last])));
    if (fill == 0.0)
      x.clean = true;
  }

  // ---- reshape: re-index when the lane dimension is kept, else repack the flat order -----------------------
  FailureOr<TV> reshape(Operation *op, const TV &x, Shape to) {
    to = core(to);
    if (x.kind == TV::Const) {
      TV c = x;
      c.shape = to;
      return c;
    }
    if (x.kind == TV::Scal || x.kind == TV::Res) {
      if (x.kind == TV::Res && x.is1d) {
        TV r = x;
        r.shape = to;
        if (to.size() == 1)
          return r;
      }
      if (x.kind == TV::Scal) {
        TV s = x;
        s.shape = to;
        return s;
      }
    }
    auto xl = asLanes(op, x);
    if (failed(xl))
      return failure();
    if (xl->n() == to.back()) {
      TV out = *xl;
      out.shape = to;
      return out;
    }
    // repack: output vector (i, j) covers flat elements [i * n' + j * VL, ...)
    int64_t n0 = xl->n(), n1 = to.back(), lead1 = prod(ArrayRef<int64_t>(to).drop_back());
    SmallVector<SmallVector<Value>> v(lead1);
    for (int64_t i = 0; i < lead1; ++i)
      for (int64_t j = 0; j < chunks(n1); ++j) {
        int64_t f0 = i * n1 + j * vectorWidth(), f1 = f0 + chunkLen(n1, j);
        Value acc;
        for (int64_t f = f0; f < f1;) {           // the source pieces of [f0, f1)
          int64_t si = f / n0, sk = f % n0, sj = sk / vectorWidth(), sl = sk % vectorWidth();
          int64_t len = std::min({f1 - f, vectorWidth() - sl, n0 - sk});
          Value p = piece(xl->v[si][sj], sl, sl + len, f - f0);
          acc = acc ? (Value)arith::SelectOp::create(b, loc, rangeMask(f - f0, f - f0 + len), p, acc) : p;
          f += len;
        }
        v[i].push_back(acc ? acc : zeroLike(xl->v[0][0]));
      }
    return laneTV(to, std::move(v), true);
  }

  // Static permutation through lane moves/selects preserves source bits. No
  // f16 scalar extraction or arithmetic sum is needed to assemble each word.
  FailureOr<TV> transposeReshapedTV(Operation *op, const TV &x, Shape inFull, Shape outFull,
                                    Shape finalOutFull, ArrayRef<int64_t> permutation) {
    if (inFull.size() != permutation.size() || outFull.size() != permutation.size())
      return op->emitOpError("transpose rank mismatch"), failure();
    for (size_t d = 0; d < permutation.size(); ++d)
      if (outFull[d] != inFull[permutation[d]])
        return op->emitOpError("transpose requires compatible local shard shapes"), failure();
    auto sourceIndex = [&](int64_t flat) {
      Shape coords(inFull.size(), 0);
      for (int64_t d = int64_t(outFull.size()) - 1; d >= 0; --d) {
        coords[permutation[d]] = flat % outFull[d];
        flat /= outFull[d];
      }
      int64_t index = 0;
      for (size_t d = 0; d < inFull.size(); ++d)
        index = index * inFull[d] + coords[d];
      return index;
    };
    return reindexTV(op, x, finalOutFull, sourceIndex);
  }

  FailureOr<TV> transposeTV(Operation *op, const TV &x, Shape inFull, Shape outFull,
                            ArrayRef<int64_t> permutation) {
    return transposeReshapedTV(op, x, inFull, outFull, outFull, permutation);
  }

  FailureOr<TV> reverseTV(shlo::ReverseOp op, const TV &x, Shape full) {
    auto sourceIndex = [&](int64_t flat) {
      int64_t result = 0, stride = 1;
      for (int64_t d = int64_t(full.size()) - 1; d >= 0; --d) {
        int64_t coordinate = flat % full[d];
        flat /= full[d];
        if (llvm::is_contained(op.getDimensions(), d))
          coordinate = full[d] - 1 - coordinate;
        result += coordinate * stride;
        stride *= full[d];
      }
      return result;
    };
    return reindexTV(op, x, full, sourceIndex);
  }

  FailureOr<TV> reindexTV(Operation *op, const TV &x, Shape outFull,
                          llvm::function_ref<int64_t(int64_t)> sourceIndex) {
    if (x.kind == TV::Const) {
      TV out = x;
      out.shape = core(outFull);
      return out;
    }
    auto data = asLanes(op, x);
    if (failed(data))
      return failure();
    Shape target = core(outFull);
    int64_t width = target.back(), lead = prod(target) / width, vw = vectorWidth();
    Type elemTy = cast<VectorType>(data->v[0][0].getType()).getElementType();
    bool canPermute = elemTy.isF32() || elemTy.isF16() || elemTy.isF8E4M3FN() ||
                      elemTy.isSignlessInteger(8) || elemTy.isSignlessInteger(32);
    auto bitMask = [&](ArrayRef<bool> bits) -> Value {
      auto maskTy = VectorType::get({vw}, b.getI1Type());
      return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(maskTy, bits));
    };
    SmallVector<SmallVector<Value>> vectors(lead);
    for (int64_t i = 0; i < lead; ++i)
      for (int64_t j = 0; j < chunks(width); ++j) {
        int64_t nLanes = chunkLen(width, j);
        struct LaneMap {
          int64_t dstLane, srcLane;
        };
        struct SrcGroup {
          int64_t srcRow, srcChunk;
          SmallVector<LaneMap, 4> lanes;
        };
        SmallVector<SrcGroup, 4> groups;
        for (int64_t lane = 0; lane < nLanes; ++lane) {
          int64_t flat = i * width + j * vw + lane;
          int64_t src = sourceIndex(flat);
          int64_t sourceRow = src / data->n(), sourceCol = src % data->n();
          int64_t sourceChunk = sourceCol / vw, sourceLane = sourceCol % vw;
          auto it = llvm::find_if(groups, [&](const SrcGroup &g) {
            return g.srcRow == sourceRow && g.srcChunk == sourceChunk;
          });
          if (it == groups.end()) {
            groups.push_back({sourceRow, sourceChunk, {{lane, sourceLane}}});
          } else {
            it->lanes.push_back({lane, sourceLane});
          }
        }
        Value result = zeroLike(data->v[0][0]);
        for (size_t gi = 0; gi < groups.size(); ++gi) {
          const SrcGroup &g = groups[gi];
          Value srcVec = data->v[g.srcRow][g.srcChunk];
          bool firstWhole = (gi == 0 && groups.size() == 1 && int64_t(g.lanes.size()) == vw);
          int64_t shiftDelta = g.lanes[0].dstLane - g.lanes[0].srcLane;
          bool constShift = llvm::all_of(g.lanes, [&](const LaneMap &m) { return (m.dstLane - m.srcLane) == shiftDelta; });
          if (constShift && g.lanes.size() >= 2) {
            Value shifted = shiftDelta == 0
                                ? srcVec
                                : Value(tile::ShiftOp::create(b, loc, srcVec.getType(), srcVec, shiftDelta));
            if (firstWhole) {
              result = shifted;
            } else {
              SmallVector<bool> bits(vw, false);
              for (const LaneMap &m : g.lanes)
                bits[m.dstLane] = true;
              result = arith::SelectOp::create(b, loc, bitMask(bits), shifted, result);
            }
            continue;
          }
          if (canPermute && g.lanes.size() >= 2) {
            std::vector<int32_t> permMap(vw, int32_t(vw));
            SmallVector<bool> seenSrc(vw, false);
            bool distinctSrc = true;
            int64_t minSrc = vw, minDst = vw;
            for (const LaneMap &m : g.lanes) {
              minSrc = std::min(minSrc, m.srcLane);
              minDst = std::min(minDst, m.dstLane);
              if (seenSrc[m.srcLane]) {
                distinctSrc = false;
                break;
              }
              seenSrc[m.srcLane] = true;
              permMap[m.dstLane] = int32_t(m.srcLane);
            }
            if (distinctSrc) {
              auto emitBlend = [&](Value moved) {
                if (firstWhole) {
                  result = moved;
                } else {
                  SmallVector<bool> bits(vw, false);
                  for (const LaneMap &m : g.lanes)
                    bits[m.dstLane] = true;
                  result = arith::SelectOp::create(b, loc, bitMask(bits), moved, result);
                }
              };
              if (usedPermuteMaps.count(permMap) || usedPermuteMaps.size() < 6) {
                usedPermuteMaps.insert(permMap);
                emitBlend(tile::PermuteOp::create(b, loc, srcVec.getType(), srcVec, b.getDenseI32ArrayAttr(permMap)));
                continue;
              }
              std::vector<int32_t> normSrc(vw, int32_t(vw));
              for (const LaneMap &m : g.lanes)
                normSrc[m.dstLane] = int32_t(m.srcLane - minSrc);
              if (usedPermuteMaps.count(normSrc) || usedPermuteMaps.size() < 9) {
                usedPermuteMaps.insert(normSrc);
                Value sIn = minSrc == 0 ? srcVec
                                        : Value(tile::ShiftOp::create(b, loc, srcVec.getType(), srcVec, -minSrc));
                emitBlend(tile::PermuteOp::create(b, loc, sIn.getType(), sIn, b.getDenseI32ArrayAttr(normSrc)));
                continue;
              }
              std::vector<int32_t> normBoth(vw, int32_t(vw));
              for (const LaneMap &m : g.lanes)
                normBoth[m.dstLane - minDst] = int32_t(m.srcLane - minSrc);
              if (usedPermuteMaps.count(normBoth) || usedPermuteMaps.size() < 13) {
                usedPermuteMaps.insert(normBoth);
                Value sIn = minSrc == 0 ? srcVec
                                        : Value(tile::ShiftOp::create(b, loc, srcVec.getType(), srcVec, -minSrc));
                Value perm = tile::PermuteOp::create(b, loc, sIn.getType(), sIn, b.getDenseI32ArrayAttr(normBoth));
                Value sOut = minDst == 0 ? perm
                                         : Value(tile::ShiftOp::create(b, loc, perm.getType(), perm, minDst));
                emitBlend(sOut);
                continue;
              }
            }
          }
          // Fallback for repeated-source gathers, i1 vectors, or SXM map budget cap.
          for (size_t k = 0; k < g.lanes.size();) {
            int64_t dst0 = g.lanes[k].dstLane, src0 = g.lanes[k].srcLane, count = 1;
            while (k + count < g.lanes.size() && g.lanes[k + count].dstLane == dst0 + count &&
                   g.lanes[k + count].srcLane == src0 + count)
              ++count;
            Value moved = piece(srcVec, src0, src0 + count, dst0);
            result = arith::SelectOp::create(b, loc, rangeMask(dst0, dst0 + count), moved, result);
            k += count;
          }
        }
        vectors[i].push_back(result);
      }
    return laneTV(target, std::move(vectors), true);
  }

  // ---- slice ------------------------------------------------------------------------------------------------
  FailureOr<TV> slice(Operation *op, const TV &x, ArrayRef<int64_t> st, ArrayRef<int64_t> lim,
                      Shape full, Shape outFull, ArrayRef<int64_t> strides = {}) {
    if (!strides.empty() && llvm::any_of(strides, [](int64_t stride) { return stride != 1; })) {
      auto sourceIndex = [&](int64_t flat) {
        int64_t result = 0, step = 1;
        for (int64_t d = int64_t(full.size()) - 1; d >= 0; --d) {
          int64_t coordinate = flat % outFull[d];
          flat /= outFull[d];
          result += (st[d] + coordinate * strides[d]) * step;
          step *= full[d];
        }
        return result;
      };
      return reindexTV(op, x, outFull, sourceIndex);
    }
    if (x.kind == TV::Res) {
      TV out = x;
      if (full.size() > 2) {
        if (full.size() == 3 && full[1] == x.rows && full[2] == x.cols &&
            st[1] == 0 && lim[1] == full[1]) {
          out.row0 += st[0] * x.rows;
          out.experts = lim[0] - st[0];
          out.col0 += st[2];
          out.cols = lim[2] - st[2];
          out.shape = core(outFull);
          return out;
        }
        auto data = asLanes(op, x);
        if (failed(data)) return failure();
        return slice(op, *data, st, lim, full, outFull);
      }
      if (x.is1d) {
        out.col0 += st[0];
        out.cols = lim[0] - st[0];
      } else {
        out.row0 += st[0];
        out.rows = lim[0] - st[0];
        out.col0 += st[1];
        out.cols = lim[1] - st[1];
      }
      out.shape = core(outFull);
      return out;
    }
    if (x.kind == TV::Int) {
      TV out = x;
      if (x.intIndex < 0 && st.size() == 1 && lim[0] - st[0] == 1)
        out.intIndex = st[0];
      if (!x.v.empty()) {
        auto data = asLanes(op, x);
        if (failed(data)) return failure();
        auto sliced = slice(op, *data, st, lim, full, outFull);
        if (failed(sliced)) return failure();
        out.v = sliced->v;
        out.shape = sliced->shape;
      }
      return out;
    }
    if (x.kind == TV::Const) {
      TV c = x;
      c.shape = core(outFull);
      return c;
    }
    // index arithmetic on the full shapes, then the lanes of the core lane dimension
    TV xl;
    if (x.kind == TV::Scal) {
      TV out;
      out.kind = TV::Scal;
      out.shape = core(outFull);
      Shape strides(full.size(), 1);
      for (int d = int(full.size()) - 2; d >= 0; --d)
        strides[d] = strides[d + 1] * full[d + 1];
      int64_t total = prod(outFull);
      for (int64_t e = 0; e < total; ++e) {
        int64_t rem = e, src = 0;
        for (int d = int(outFull.size()) - 1; d >= 0; --d) {
          int64_t idx = rem % outFull[d];
          rem /= outFull[d];
          src += (idx + st[d]) * strides[d];
        }
        out.v.push_back({x.v[src][0]});
      }
      return out;
    }
    auto xl0 = asLanes(op, x);
    if (failed(xl0))
      return failure();
    xl = *xl0;
    // the lane dimension of the input in the full shape
    int laneDim = int(core(full).size()) - 1;
    Shape lfull(full.begin(), full.begin() + laneDim), lout(outFull.begin(), outFull.begin() + laneDim);
    int64_t lo = st[laneDim], hi = lim[laneDim], n1 = hi - lo;
    for (size_t d = laneDim + 1; d < full.size(); ++d)
      if (lim[d] - st[d] != full[d])
        return op->emitOpError("slice of trailing unit dimensions"), failure();
    int64_t leadOut = prod(lout);
    SmallVector<SmallVector<Value>> v;
    for (int64_t i = 0; i < leadOut; ++i) {
      int64_t rem = i, src = 0, stride = 1;
      for (int d = laneDim - 1; d >= 0; --d) {
        int64_t idx = rem % lout[d];
        rem /= lout[d];
        src += (idx + st[d]) * stride;
        stride *= lfull[d];
      }
      SmallVector<Value> row;
      if (lo == 0 && hi == xl.n()) {
        row = xl.v[src];
      } else {
        for (int64_t j = 0; j < chunks(n1); ++j) {
          int64_t f0 = lo + j * vectorWidth(), f1 = lo + j * vectorWidth() + chunkLen(n1, j);
          Value acc;
          for (int64_t f = f0; f < f1;) {
            int64_t sj = f / vectorWidth(), sl = f % vectorWidth(), len = std::min(f1 - f, vectorWidth() - sl);
            Value p = piece(xl.v[src][sj], sl, sl + len, f - f0);
            acc = acc ? (Value)arith::SelectOp::create(b, loc, rangeMask(f - f0, f - f0 + len), p, acc) : p;
            f += len;
          }
          row.push_back(acc ? acc : zeroLike(xl.v[0][0]));
        }
      }
      v.push_back(row);
    }
    TV out = laneTV(outFull, std::move(v), xl.clean || !(lo == 0 && hi == xl.n()));
    if (lo == 0 && hi == xl.n())
      out.clean = xl.clean;
    return out;
  }

  // ---- broadcast_in_dim -------------------------------------------------------------------------------------
  FailureOr<TV> broadcast(Operation *op, const TV &x, Shape inFull, Shape outFull, ArrayRef<int64_t> dims) {
    Shape oc = core(outFull);
    if (x.kind == TV::Const) {
      TV c = x;
      c.shape = oc;
      return c;
    }
    int outLane = int(oc.size()) - 1;
    Shape ic = core(inFull);
    int inLane = int(ic.size()) - 1;
    bool inTrivial = prod(inFull) == 1;
    // does the input's lane dimension land on the output's lane dimension?
    bool laneKept = !inTrivial && dims[inLane] == outLane && ic[inLane] == oc[outLane];
    // map an output element/lead index to the input flat element index
    auto inIndex = [&](ArrayRef<int64_t> oidx) {
      int64_t src = 0;
      for (size_t d = 0; d < inFull.size(); ++d) {
        int64_t idx = inFull[d] == 1 ? 0 : oidx[dims[d]];
        src = src * inFull[d] + idx;
      }
      return src;
    };
    auto unflat = [&](int64_t e, ArrayRef<int64_t> s) {
      SmallVector<int64_t> idx(s.size());
      for (int d = int(s.size()) - 1; d >= 0; --d) {
        idx[d] = e % s[d];
        e /= s[d];
      }
      return idx;
    };
    Shape ofull(outFull.begin(), outFull.end());
    if (laneKept) {
      auto xl = asLanes(op, x);
      if (failed(xl))
        return failure();
      // output leads over outFull[:outLane] (+ trailing ones), input leads likewise
      Shape oleadS(ofull.begin(), ofull.begin() + outLane);
      int64_t olead = prod(oleadS);
      SmallVector<SmallVector<Value>> v;
      for (int64_t i = 0; i < olead; ++i) {
        auto oi = unflat(i, oleadS);
        SmallVector<int64_t> full(ofull.size(), 0);
        for (int d = 0; d < outLane; ++d)
          full[d] = oi[d];
        int64_t src = inIndex(full) / std::max<int64_t>(1, ic[inLane]); // the input lead index
        // inIndex counts the lane dim with index 0, so the flat element / n is the lead
        v.push_back(xl->v[src]);
      }
      return laneTV(outFull, std::move(v), xl->clean);
    }
    // the output's lane dimension is new: every output lead holds one input element, replicated (Scal elements)
    TV xs = x;
    if (xs.kind == TV::Res || xs.kind == TV::Pool) {
      auto xl = asLanes(op, x);
      if (failed(xl))
        return failure();
      xs = *xl;
    }
    Shape oleadS(ofull.begin(), ofull.begin() + outLane);
    int64_t olead = prod(oleadS);
    SmallVector<SmallVector<Value>> v;
    for (int64_t i = 0; i < olead; ++i) {
      auto oi = unflat(i, oleadS);
      SmallVector<int64_t> full(ofull.size(), 0);
      for (int d = 0; d < outLane; ++d)
        full[d] = oi[d];
      int64_t src = inIndex(full);
      Value s = scalarOf(xs, src);
      v.push_back(SmallVector<Value>(chunks(oc.back()), s));
    }
    return laneTV(outFull, std::move(v), false);
  }

  // ---- elementwise ------------------------------------------------------------------------------------------
  // VXM has correctly rounded rsqrt, but no divide or sqrt instruction. These
  // compositions obey L0's bounded-precision contract, not correctly rounded
  // division/sqrt. Keep the exponent range intact: squaring a denominator
  // overflows/underflows even when the quotient is an ordinary finite number.
  // This proof excludes -0. NaNs are allowed: the arithmetic still propagates
  // them, while a proven +0 denominator has no sign correction to perform.
  bool nonnegativeOrNaN(Value value, unsigned depth = 0) {
    if (depth > 8)
      return false;
    if (value.getDefiningOp<math::ExpOp>())
      return true;
    if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
      auto data = dyn_cast<DenseFPElementsAttr>(constant.getValue());
      if (!data)
        return false;
      return llvm::all_of(data.getValues<APFloat>(), [](const APFloat &x) { return !x.isNegative() || x.isNaN(); });
    }
    if (auto sum = value.getDefiningOp<arith::AddFOp>())
      return nonnegativeOrNaN(sum.getLhs(), depth + 1) && nonnegativeOrNaN(sum.getRhs(), depth + 1);
    if (auto sum = value.getDefiningOp<tile::ReduceBcastOp>())
      return sum.getKind() == "add" && nonnegativeOrNaN(sum.getX(), depth + 1);
    return false;
  }

  bool isExpNegPlusOne(Value a, Value denominator) {
    auto sum = denominator.getDefiningOp<arith::AddFOp>();
    if (!sum)
      return false;
    auto matches = [&](Value exponential, Value one) {
      auto constant = one.getDefiningOp<arith::ConstantOp>();
      auto data = constant ? dyn_cast<DenseFPElementsAttr>(constant.getValue()) : DenseFPElementsAttr();
      if (!data || !data.isSplat() || data.getSplatValue<APFloat>().convertToDouble() != 1.0)
        return false;
      auto exp = exponential.getDefiningOp<math::ExpOp>();
      auto neg = exp ? exp->getOperand(0).getDefiningOp<arith::NegFOp>() : arith::NegFOp();
      return neg && neg->getOperand(0) == a;
    };
    return matches(sum.getLhs(), sum.getRhs()) || matches(sum.getRhs(), sum.getLhs());
  }

  Value divideFloat(Value a, Value c) {
    if (auto constant = c.getDefiningOp<arith::ConstantOp>()) {
      auto data = dyn_cast<DenseFPElementsAttr>(constant.getValue());
      if (data && data.isSplat()) {
        double denominator = data.getSplatValue<APFloat>().convertToDouble();
        int exponent;
        if (std::isfinite(denominator) && denominator != 0.0 &&
            std::frexp(std::abs(denominator), &exponent) == 0.5) {
          double inverse = 1.0 / denominator;
          // A representable power-of-two reciprocal is exact. Multiplication
          // then rounds the same exact real value once as source division,
          // including signed zeros, subnormal ties, infinities and NaNs.
          if (std::isfinite(static_cast<float>(inverse)))
            return arith::MulFOp::create(b, loc, a, splat(inverse));
        }
      }
    }
    if (isExpNegPlusOne(a, c)) {
      // For |a| < 2^-64, f32 exp(-a) is exactly 1, so dividing by
      // the original denominator is exactly a*0.5, including underflow ties.
      // Otherwise a finite quotient is normal: positive a has c <= 2;
      // negative a before exp overflow has |a|/c >= about 88/max_f32.
      // Use the original c so overflowed exp, infinities and NaNs retain
      // the behavior of the explicit source expression.
      Value rootInv = math::RsqrtOp::create(b, loc, c);
      Value quotient = arith::MulFOp::create(b, loc, arith::MulFOp::create(b, loc, a, rootInv), rootInv);
      Value small = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT,
                                         math::AbsFOp::create(b, loc, a), splat(0x1p-64));
      return arith::SelectOp::create(b, loc, small, arith::MulFOp::create(b, loc, a, splat(0.5)), quotient);
    }
    bool positiveDenominator = nonnegativeOrNaN(c);
    Value magnitude = positiveDenominator ? c : (Value)math::AbsFOp::create(b, loc, c);
    Value rootInv = math::RsqrtOp::create(b, loc, magnitude);
    // Lift small numerators before either multiply. Otherwise an intermediate
    // subnormal rounds twice (e.g. smallest_subnormal / 2 incorrectly stays
    // nonzero). The scaled finite quotient remains below 2^117 even for the
    // smallest denominator, so this cannot introduce intermediate overflow.
    Value small = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT,
                                       math::AbsFOp::create(b, loc, a), splat(0x1p-64));
    Value numerator = arith::SelectOp::create(b, loc, small,
                                              arith::MulFOp::create(b, loc, a, splat(0x1p32)), a);
    Value quotient = arith::MulFOp::create(b, loc, arith::MulFOp::create(b, loc, numerator, rootInv), rootInv);
    quotient = arith::SelectOp::create(b, loc, small,
                                      arith::MulFOp::create(b, loc, quotient, splat(0x1p-32)), quotient);
    // Approximation error must not change zero/nonzero classification at the
    // half-smallest-subnormal boundary. Compare a*2^64 with |c|*2^-86: near
    // this boundary both products are normal and exact powers-of-two scalings.
    Value subnormal = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT,
                                           math::AbsFOp::create(b, loc, quotient), splat(0x1p-126));
    Value aboveHalf = arith::CmpFOp::create(
        b, loc, arith::CmpFPredicate::OGT,
        arith::MulFOp::create(b, loc, math::AbsFOp::create(b, loc, a), splat(0x1p64)),
        arith::MulFOp::create(b, loc, magnitude, splat(0x1p-86)));
    Value nonzero = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT,
                                         math::AbsFOp::create(b, loc, quotient), splat(0.0));
    Value aNegative = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, a, splat(0.0));
    Value least = arith::SelectOp::create(b, loc, aNegative, splat(-0x1p-149), splat(0x1p-149));
    Value withLeast = arith::SelectOp::create(b, loc, nonzero, quotient, least);
    Value rounded = arith::SelectOp::create(b, loc, aboveHalf, withLeast,
                                            arith::MulFOp::create(b, loc, a, splat(0.0)));
    quotient = arith::SelectOp::create(b, loc, subnormal, rounded, quotient);
    if (positiveDenominator)
      return quotient;
    Value negative = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, c, splat(0.0));
    Value signedQuotient = arith::SelectOp::create(b, loc, negative,
                                                  arith::NegFOp::create(b, loc, quotient), quotient);
    // Comparisons cannot distinguish -0 from +0; native rsqrt can, and returns
    // the corresponding signed infinity. Multiplication also handles 0/0.
    Value zero = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, c, splat(0.0));
    Value atZero = arith::MulFOp::create(b, loc, a, math::RsqrtOp::create(b, loc, c));
    return arith::SelectOp::create(b, loc, zero, atZero, signedQuotient);
  }

  Value sqrtFloat(Value a) {
    Value root = arith::MulFOp::create(b, loc, a, math::RsqrtOp::create(b, loc, a));
    // 0*Inf and Inf*0 are NaN, while sqrt preserves signed zero and +Inf.
    // Negative finite values and -Inf deliberately retain the native NaN.
    Value zero = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, a, splat(0.0));
    Value infinity = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, a, splat(INFINITY));
    Value withZero = arith::SelectOp::create(b, loc, zero, a, root);
    return arith::SelectOp::create(b, loc, infinity, a, withZero);
  }

  Value extremumFloat(Value a, Value c, bool maximum) {
    Value numeric = maximum ? (Value)arith::MaxNumFOp::create(b, loc, a, c)
                            : (Value)arith::MinNumFOp::create(b, loc, a, c);
    // StableHLO maximum/minimum propagate either NaN. VXM's maxNum/minNum
    // ignore one NaN; retain their signed-zero order but restore propagation.
    Value nan = splat(NAN);
    Value cOrdered = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, c, c);
    Value withC = arith::SelectOp::create(b, loc, cOrdered, numeric, nan);
    Value aOrdered = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, a, a);
    return arith::SelectOp::create(b, loc, aOrdered, withC, nan);
  }

  FailureOr<Value> emitEw(Operation *op, Value a, Value c) {
    if (cast<ShapedType>(op->getResult(0).getType()).getElementType().isInteger(32)) {
      if (isa<shlo::AddOp>(op)) return (Value)arith::AddIOp::create(b, loc, a, c);
      if (isa<shlo::SubtractOp>(op)) return (Value)arith::SubIOp::create(b, loc, a, c);
      if (isa<shlo::MulOp>(op)) return (Value)arith::MulIOp::create(b, loc, a, c);
      if (isa<shlo::DivOp>(op)) {
        // Restoring binary division in the unsigned magnitude domain avoids
        // any f32 conversion (which loses integers above 2^24). Remainders fit
        // U32 even for abs(INT32_MIN); comparisons use the existing sign bias.
        auto type = cast<VectorType>(a.getType());
        auto integer = [&](int32_t n) -> Value {
          return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, b.getI32IntegerAttr(n)));
        };
        Value zero = integer(0), remainder = zero, quotient = zero;
        Value signA = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, a, zero);
        Value signC = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, c, zero);
        Value dividend = arith::SelectOp::create(b, loc, signA, arith::SubIOp::create(b, loc, zero, a), a);
        Value divisor = arith::SelectOp::create(b, loc, signC, arith::SubIOp::create(b, loc, zero, c), c);
        for (int bit = 31; bit >= 0; --bit) {
          Value power = integer(int32_t(uint32_t(1) << bit));
          Value present = *emitCmp(shlo::ComparisonDirection::GE, dividend, power, true);
          dividend = arith::SelectOp::create(b, loc, present,
              arith::SubIOp::create(b, loc, dividend, power), dividend);
          remainder = arith::AddIOp::create(b, loc, arith::AddIOp::create(b, loc, remainder, remainder),
              arith::SelectOp::create(b, loc, present, integer(1), zero));
          Value subtract = *emitCmp(shlo::ComparisonDirection::GE, remainder, divisor, true);
          remainder = arith::SelectOp::create(b, loc, subtract,
              arith::SubIOp::create(b, loc, remainder, divisor), remainder);
          quotient = arith::SelectOp::create(b, loc, subtract,
              arith::AddIOp::create(b, loc, quotient, power), quotient);
        }
        quotient = arith::SelectOp::create(b, loc, signA, arith::SubIOp::create(b, loc, zero, quotient), quotient);
        return (Value)arith::SelectOp::create(b, loc, signC, arith::SubIOp::create(b, loc, zero, quotient), quotient);
      }
      if (isa<shlo::NegOp>(op)) return (Value)arith::SubIOp::create(b, loc, zeroLike(a), a);
      if (isa<shlo::AbsOp>(op)) {
        Value zero = zeroLike(a);
        Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, a, zero);
        Value negated = arith::SubIOp::create(b, loc, zero, a);
        return (Value)arith::SelectOp::create(b, loc, negative, negated, a);
      }
      if (isa<shlo::MaxOp, shlo::MinOp>(op)) {
        Value less = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, a, c);
        return (Value)arith::SelectOp::create(b, loc, less,
            isa<shlo::MaxOp>(op) ? c : a, isa<shlo::MaxOp>(op) ? a : c);
      }
      return op->emitOpError("integer elementwise operation lacks a functional lowering"), failure();
    }
    Type element = cast<ShapedType>(op->getResult(0).getType()).getElementType();
    if (!element.isF32() && !element.isF16())
      return op->emitOpError("source floating elementwise arithmetic requires f16/f32 results"), failure();
    a = to32(a);
    if (c) c = to32(c);
    auto result = llvm::TypeSwitch<Operation *, FailureOr<Value>>(op)
        .Case([&](shlo::AddOp) { return (Value)arith::AddFOp::create(b, loc, a, c); })
        .Case([&](shlo::SubtractOp) { return (Value)arith::SubFOp::create(b, loc, a, c); })
        .Case([&](shlo::MulOp) { return (Value)arith::MulFOp::create(b, loc, a, c); })
        .Case([&](shlo::MaxOp) { return extremumFloat(a, c, true); })
        .Case([&](shlo::MinOp) { return extremumFloat(a, c, false); })
        .Case([&](shlo::DivOp) { return divideFloat(a, c); })
        .Case([&](shlo::ExpOp) { return (Value)math::ExpOp::create(b, loc, a); })
        .Case([&](shlo::LogisticOp) {
          Value tail = math::ExpOp::create(b, loc, arith::NegFOp::create(b, loc, math::AbsFOp::create(b, loc, a)));
          Value den = arith::AddFOp::create(b, loc, splat(1.0), tail);
          Value fraction = arith::MulFOp::create(b, loc, tail,
              math::RsqrtOp::create(b, loc, arith::MulFOp::create(b, loc, den, den)));
          Value negative = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, a, splat(0.0));
          return (Value)arith::SelectOp::create(b, loc, negative, fraction,
                                                arith::SubFOp::create(b, loc, splat(1.0), fraction));
        })
        .Case([&](shlo::LogOp) { return (Value)math::LogOp::create(b, loc, a); })
        .Case([&](shlo::RsqrtOp) { return (Value)math::RsqrtOp::create(b, loc, a); })
        .Case([&](shlo::SqrtOp) { return sqrtFloat(a); })
        .Case([&](shlo::TanhOp) { return (Value)math::TanhOp::create(b, loc, a); })
        .Case([&](shlo::NegOp) { return (Value)arith::NegFOp::create(b, loc, a); })
        .Case([&](shlo::AbsOp) { return (Value)math::AbsFOp::create(b, loc, a); })
        .Default([&](Operation *) -> FailureOr<Value> { return op->emitOpError("unsupported elementwise op"), failure(); });
    if (failed(result)) return failure();
    return element.isF16() ? to16(*result) : *result;
  }

  FailureOr<Value> emitCmp(shlo::ComparisonDirection dir, Value a, Value c, bool unsignedDomain = false) {
    if (cast<VectorType>(a.getType()).getElementType().isInteger(32)) {
      if (unsignedDomain) {
        Value bias = arith::ConstantOp::create(b, loc,
            DenseElementsAttr::get(cast<VectorType>(a.getType()), b.getI32IntegerAttr(INT32_MIN)));
        a = arith::AddIOp::create(b, loc, a, bias);
        c = arith::AddIOp::create(b, loc, c, bias);
      }
      bool invert = dir == shlo::ComparisonDirection::NE || dir == shlo::ComparisonDirection::LE ||
                    dir == shlo::ComparisonDirection::GE;
      bool swap = dir == shlo::ComparisonDirection::GT || dir == shlo::ComparisonDirection::LE;
      bool equality = dir == shlo::ComparisonDirection::EQ || dir == shlo::ComparisonDirection::NE;
      Value flag = arith::CmpIOp::create(b, loc,
          equality ? arith::CmpIPredicate::eq : arith::CmpIPredicate::slt, swap ? c : a, swap ? a : c);
      if (!invert) return flag;
      Value zero = zeroLike(a);
      Value one = arith::ConstantOp::create(b, loc,
          DenseElementsAttr::get(cast<VectorType>(a.getType()), b.getI32IntegerAttr(1)));
      Value inverted = arith::SelectOp::create(b, loc, flag, zero, one);
      return (Value)arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, inverted, one);
    }
    Value a32 = to32(a), c32 = to32(c);
    switch (dir) {
    case shlo::ComparisonDirection::EQ:
      return (Value)arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, a32, c32);
    case shlo::ComparisonDirection::LT:
      return (Value)arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, a32, c32);
    case shlo::ComparisonDirection::GT:
      return (Value)arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, a32, c32);
    case shlo::ComparisonDirection::LE: {
      Value lt = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, a32, c32);
      Value eq = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, a32, c32);
      Value flag = arith::SelectOp::create(b, loc, lt, splat(1.0),
          arith::SelectOp::create(b, loc, eq, splat(1.0), splat(0.0)));
      return (Value)arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, flag, splat(1.0));
    }
    case shlo::ComparisonDirection::GE: {
      Value gt = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, a32, c32);
      Value eq = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, a32, c32);
      Value flag = arith::SelectOp::create(b, loc, gt, splat(1.0),
          arith::SelectOp::create(b, loc, eq, splat(1.0), splat(0.0)));
      return (Value)arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, flag, splat(1.0));
    }
    case shlo::ComparisonDirection::NE: {
      Value eq = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, a32, c32);
      Value flag = arith::SelectOp::create(b, loc, eq, splat(0.0), splat(1.0));
      return (Value)arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, flag, splat(1.0));
    }
    }
    llvm_unreachable("unhandled comparison direction");
  }

  FailureOr<TV> compareTV(shlo::CompareOp op, SmallVector<TV, 4> xs, Shape shape) {
    bool unsignedDomain = false;
    if (auto type = op->getAttrOfType<shlo::ComparisonTypeAttr>("compare_type")) {
      if (type.getValue() == shlo::ComparisonType::TOTALORDER)
        return op.emitOpError("TOTALORDER comparisons are not supported"), failure();
      unsignedDomain = type.getValue() == shlo::ComparisonType::UNSIGNED;
    }
    for (auto &x : xs)
      if (x.kind == TV::Const)
        x.shape = shape;
    auto dir = op.getComparisonDirection();
    bool allScal = true, anyLanes = false;
    for (auto &x : xs) {
      allScal &= x.kind == TV::Scal || x.kind == TV::Const;
      anyLanes |= x.kind == TV::Lanes || x.kind == TV::Res;
    }
    if (!anyLanes && allScal) {
      TV out;
      out.kind = TV::Scal;
      out.shape = shape;
      for (int64_t e = 0; e < prod(shape); ++e) {
        auto r = emitCmp(dir, scalarOf(xs[0], e), scalarOf(xs[1], e), unsignedDomain);
        if (failed(r))
          return failure();
        out.v.push_back({*r});
      }
      return out;
    }
    SmallVector<TV, 4> ls;
    for (auto &x : xs) {
      auto l = asLanes(op, x);
      if (failed(l))
        return failure();
      ls.push_back(*l);
    }
    TV out = laneTV(shape, {}, false);
    for (int64_t i = 0; i < out.lead(); ++i) {
      SmallVector<Value> row;
      for (int64_t j = 0; j < chunks(out.n()); ++j) {
        auto r = emitCmp(dir, ls[0].v[i][j], ls[1].v[i][j], unsignedDomain);
        if (failed(r))
          return failure();
        row.push_back(*r);
      }
      out.v.push_back(row);
    }
    return out;
  }

  FailureOr<TV> selectTV(shlo::SelectOp op, SmallVector<TV, 4> xs, Shape shape) {
    for (auto &x : xs)
      if (x.kind == TV::Const)
        x.shape = shape;
    if (xs[0].kind == TV::Scal && xs[1].kind != TV::Lanes && xs[1].kind != TV::Res && xs[2].kind != TV::Lanes &&
        xs[2].kind != TV::Res) {
      TV out;
      out.kind = TV::Scal;
      out.shape = shape;
      bool half = op.getType().getElementType().isF16();
      for (int64_t e = 0; e < prod(shape); ++e) {
        Value left = scalarOf(xs[1], e), right = scalarOf(xs[2], e);
        out.v.push_back({arith::SelectOp::create(b, loc, xs[0].v[e][0],
            half ? to16(left) : to32(left), half ? to16(right) : to32(right))});
      }
      return out;
    }
    TV cL;
    if (xs[0].kind == TV::Const) {
      cL.kind = TV::Lanes;
      cL.shape = shape;
      cL.v.assign(cL.lead(), SmallVector<Value>(chunks(cL.n()), splatBool(xs[0].cval != 0.0)));
    } else {
      auto cr = asLanes(op, xs[0]);
      if (failed(cr))
        return failure();
      cL = *cr;
    }
    auto aL = asLanes(op, xs[1]), bL = asLanes(op, xs[2]);
    if (failed(aL) || failed(bL))
      return failure();
    TV out = laneTV(shape, {}, aL->clean && bL->clean);
    for (int64_t i = 0; i < out.lead(); ++i) {
      SmallVector<Value> row;
      for (int64_t j = 0; j < chunks(out.n()); ++j)
        row.push_back(arith::SelectOp::create(b, loc, cL.v[i][j],
            op.getType().getElementType().isF16() ? to16(aL->v[i][j]) : to32(aL->v[i][j]),
            op.getType().getElementType().isF16() ? to16(bL->v[i][j]) : to32(bL->v[i][j])));
      out.v.push_back(row);
    }
    return out;
  }

  LogicalResult elementwise(Operation *op) {
    SmallVector<TV, 4> xs;
    for (Value v : op->getOperands())
      xs.push_back(env.lookup(v));
    Shape shape = core(cast<RankedTensorType>(op->getResult(0).getType()).getShape());
    auto r = elementwiseTV(op, std::move(xs), shape);
    if (failed(r))
      return failure();
    env[op->getResult(0)] = *r;
    return success();
  }

  FailureOr<TV> elementwiseTV(Operation *op, SmallVector<TV, 4> xs, Shape shape) {
    for (auto &x : xs)
      if (x.kind == TV::Const)
        x.shape = shape;
    bool allScal = true, anyLanes = false, anyScal = false;
    for (auto &x : xs) {
      allScal &= x.kind == TV::Scal || x.kind == TV::Const;
      anyLanes |= x.kind == TV::Lanes || x.kind == TV::Res;
      anyScal |= x.kind == TV::Scal;
    }
    if (!anyLanes && allScal && anyScal) {
      TV out;
      out.kind = TV::Scal;
      out.shape = shape;
      for (int64_t e = 0; e < prod(shape); ++e) {
        auto r = emitEw(op, scalarOf(xs[0], e), xs.size() > 1 ? scalarOf(xs[1], e) : Value());
        if (failed(r))
          return failure();
        out.v.push_back({*r});
      }
      return out;
    }
    SmallVector<TV, 4> ls;
    for (auto &x : xs) {
      auto l = asLanes(op, x);
      if (failed(l))
        return failure();
      ls.push_back(*l);
      if (ls.back().shape != shape)
        return op->emitOpError("elementwise operand shapes differ after broadcasting"), failure();
    }
    TV out = laneTV(shape, {}, false);
    for (int64_t i = 0; i < out.lead(); ++i) {
      SmallVector<Value> row;
      for (int64_t j = 0; j < chunks(out.n()); ++j) {
        Value a = to32(ls[0].v[i][j]);
        Value c = ls.size() > 1 ? to32(ls[1].v[i][j]) : Value();
        auto r = emitEw(op, a, c);
        if (failed(r))
          return failure();
        row.push_back(*r);
      }
      out.v.push_back(row);
    }
    // +0 padding survives add/sub/mul/max/min of clean operands and sqrt/tanh/neg/abs
    bool c0 = ls[0].clean, c1 = ls.size() > 1 ? ls[1].clean : true;
    // A zero padding lane times an unknown padding lane can be NaN (0*Inf).
    out.clean = isa<shlo::MulOp>(op) ? (c0 && c1)
                : isa<shlo::AddOp, shlo::SubtractOp, shlo::MaxOp, shlo::MinOp>(op) ? (c0 && c1)
                : isa<shlo::SqrtOp, shlo::TanhOp, shlo::AbsOp>(op) ? c0
                                                                                 : false;
    return out;
  }

  // ---- reduce -----------------------------------------------------------------------------------------------
  LogicalResult reduce(shlo::ReduceOp op) {
    auto inT = cast<RankedTensorType>(op.getInputs()[0].getType());
    Shape full(inT.getShape().begin(), inT.getShape().end());
    Shape oc = core(cast<RankedTensorType>(op.getResult(0).getType()).getShape());
    auto r = reduceTV(op, env.lookup(op.getInputs()[0]), full, oc);
    if (failed(r))
      return failure();
    env[op.getResult(0)] = *r;
    return success();
  }

  FailureOr<TV> reduceTV(shlo::ReduceOp op, TV x, Shape full, Shape oc) {
    if (op.getInputs().size() != 1 || op.getDimensions().size() != 1)
      return op.emitOpError("single-input, single-dimension reductions"), failure();
    if (!cast<RankedTensorType>(op.getInputs()[0].getType()).getElementType().isF32())
      return op.emitOpError("reduction data must be f32"), failure();
    Operation *body = &op.getBody().front().front();
    StringRef kind = isa<shlo::AddOp>(body) ? "add" : isa<shlo::MaxOp>(body) ? "max"
                                                                  : isa<shlo::MinOp>(body) ? "min" : "";
    if (kind.empty())
      return op.emitOpError("add, max and min reductions only"), failure();
    Block &reducer = op.getBody().front();
    auto terminator = dyn_cast<shlo::ReturnOp>(reducer.getTerminator());
    if (reducer.getOperations().size() != 2 || body->getNumOperands() != 2 ||
        body->getNumResults() != 1 || !terminator || terminator.getNumOperands() != 1 ||
        terminator.getOperand(0) != body->getResult(0) ||
        !((body->getOperand(0) == reducer.getArgument(0) && body->getOperand(1) == reducer.getArgument(1)) ||
          (body->getOperand(1) == reducer.getArgument(0) && body->getOperand(0) == reducer.getArgument(1))))
      return op.emitOpError("reducer must directly return one binary add, max or min of its arguments"), failure();
    auto initOp = op.getInitValues()[0].getDefiningOp<shlo::ConstantOp>();
    auto initAttr = initOp ? dyn_cast<DenseElementsAttr>(initOp.getValue()) : DenseElementsAttr();
    if (!initAttr || !initAttr.isSplat() || !initAttr.getElementType().isF32())
      return op.emitOpError("reduction initializer must be a scalar f32 constant"), failure();
    double initial = initAttr.getSplatValue<APFloat>().convertToDouble();
    Value init = splat(initial);
    int64_t dim = op.getDimensions()[0];
    auto fold = [&](Value a, Value c) {
      return kind == "add" ? (Value)arith::AddFOp::create(b, loc, a, c) : extremumFloat(a, c, kind == "max");
    };
    int laneDim = int(core(full).size()) - 1;
    if (full[dim] == 1) {
      auto lanes = asLanes(op, x);
      if (failed(lanes))
        return failure();
      TV out = *lanes;
      out.shape = oc;
      for (auto &row : out.v)
        for (Value &value : row)
          value = fold(to32(value), init);
      out.clean = false;
      return out;
    }
    if (dim == laneDim && x.kind != TV::Scal) {
      auto xl = asLanes(op, x);
      if (failed(xl))
        return failure();
      TV l = *xl;
      cleanTV(l, kind == "add" ? 0.0 : kind == "max" ? -INFINITY : INFINITY);
      TV out;
      out.kind = TV::Scal;
      out.shape = oc;
      for (int64_t i = 0; i < l.lead(); ++i) {
        Value s = to32(l.v[i][0]);
        for (size_t j = 1; j < l.v[i].size(); ++j)
          s = fold(s, to32(l.v[i][j]));
        Value reduced;
        if (kind == "add") {
          reduced = tile::ReduceBcastOp::create(b, loc, s.getType(), b.getStringAttr("add"), s);
        } else {
          Value ordered = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, s, s);
          Value nanFlags = arith::SelectOp::create(b, loc, ordered, splat(0.0), splat(1.0));
          Value nanCount = tile::ReduceBcastOp::create(b, loc, s.getType(), b.getStringAttr("add"), nanFlags);
          Value noNan = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, nanCount, splat(0.0));
          Value values = kind == "min" ? (Value)arith::NegFOp::create(b, loc, s) : s;
          reduced = tile::ReduceBcastOp::create(b, loc, s.getType(), b.getStringAttr("maxx"), values);
          if (kind == "min")
            reduced = arith::NegFOp::create(b, loc, reduced);
          reduced = arith::SelectOp::create(b, loc, noNan, reduced, splat(NAN));
        }
        Value result = fold(reduced, init);
        // The device add-broadcast includes zero-filled permutation lanes. With
        // a -0 initializer, a sum of exclusively -0 source values must remain
        // -0 regardless of those implementation padding lanes.
        if (kind == "add" && initial == 0.0 && std::signbit(initial)) {
          Value failures = splat(0.0);
          for (size_t j = 0; j < l.v[i].size(); ++j) {
            Value rootInv = math::RsqrtOp::create(b, loc, to32(l.v[i][j]));
            Value negativeZero = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, rootInv, splat(-INFINITY));
            Value bad = arith::SelectOp::create(b, loc, negativeZero, splat(0.0), splat(1.0));
            bad = arith::SelectOp::create(b, loc, rangeMask(0, chunkLen(l.n(), j)), bad, splat(0.0));
            failures = add(failures, bad);
          }
          Value count = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), failures);
          Value allNegativeZero = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, count, splat(0.0));
          result = arith::SelectOp::create(b, loc, allNegativeZero, splat(-0.0), result);
        }
        out.v.push_back({result});
      }
      return out;
    }
    // a leading dimension (or a Scal): fold the vectors along it
    bool scal = x.kind == TV::Scal;
    TV xl = x;
    if (!scal) {
      auto l = asLanes(op, x);
      if (failed(l))
        return failure();
      xl = *l;
    }
    Shape leadS = scal ? full : Shape(full.begin(), full.begin() + laneDim);
    int64_t inner = 1;
    for (size_t d = dim + 1; d < leadS.size(); ++d)
      inner *= leadS[d];
    int64_t outer = prod(ArrayRef<int64_t>(leadS).take_front(dim));
    TV out;
    out.kind = scal ? TV::Scal : TV::Lanes;
    out.shape = oc;
    out.clean = false;
    for (int64_t o = 0; o < outer; ++o)
      for (int64_t in = 0; in < inner; ++in) {
        SmallVector<Value> row;
        size_t nch = scal ? 1 : xl.v[0].size();
        for (size_t j = 0; j < nch; ++j) {
          SmallVector<Value> terms;
          for (int64_t k = 0; k < full[dim]; ++k)
            terms.push_back(to32(xl.v[(o * full[dim] + k) * inner + in][j]));
          Value acc = terms[0];
          if (kind == "add") {
            acc = treeSum(terms);
          } else {
            for (size_t t = 1; t < terms.size(); ++t)
              acc = fold(acc, terms[t]);
          }
          row.push_back(fold(acc, init));
        }
        out.v.push_back(row);
      }
    return out;
  }

  // ---- dot_general ------------------------------------------------------------------------------------------
  // `table` holds the rows from `firstRow` on of a table of `allRows` rows. An index of another row gives -0.0.
  FailureOr<TV> readRows(Operation *op, const TV &table, const TV &indices, Shape outShape, int64_t firstRow = 0,
                         int64_t allRows = -1) {
    auto values = asLanes(op, indices);
    if (failed(values)) return failure();
    SmallVector<Value> scalarIndices;
    int64_t count = prod(outShape)/cast<RankedTensorType>(op->getOperand(0).getType()).getDimSize(1);
    for (int64_t index = 0; index < count; ++index) scalarIndices.push_back(scalarOf(*values, index));
    bool part = allRows >= 0 && (firstRow != 0 || table.rows != allRows);
    if (part && table.kind != TV::Res)
      return op->emitOpError("a table that is split by its rows must be a resident"), failure();
    SmallVector<Value> held;
    if (part) {
      auto type = VectorType::get({vectorWidth()}, b.getI32Type());
      auto integer = [&](int64_t n) -> Value {
        return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, b.getI32IntegerAttr(n)));
      };
      for (Value &index : scalarIndices) {
        Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, index, integer(0));
        index = arith::SelectOp::create(b, loc, negative, arith::AddIOp::create(b, loc, index, integer(allRows)), index);
        index = arith::AddIOp::create(b, loc, index, integer(-firstRow));
        Value below = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, index, integer(0));
        index = arith::SelectOp::create(b, loc, below, integer(table.rows), index);
        held.push_back(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, index, integer(table.rows)));
      }
    }
    if (table.kind != TV::Res) {
      // Functional baseline for computed tables. Select moves source bits;
      // multiplying a one-hot float mask would corrupt NaNs and infinities.
      auto data = asLanes(op, table);
      if (failed(data)) return failure();
      int64_t rows = cast<RankedTensorType>(op->getOperand(0).getType()).getDimSize(0);
      int64_t columns = cast<RankedTensorType>(op->getOperand(0).getType()).getDimSize(1);
      auto integerType = VectorType::get({vectorWidth()}, b.getI32Type());
      auto integer = [&](int64_t n) -> Value {
        return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(integerType, b.getI32IntegerAttr(n)));
      };
      SmallVector<SmallVector<Value>> result;
      for (Value index : scalarIndices) {
        Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, index, integer(0));
        index = arith::SelectOp::create(b, loc, negative,
                    arith::AddIOp::create(b, loc, index, integer(rows)), index);
        SmallVector<Value> output;
        for (int64_t col = 0; col < chunks(columns); ++col) {
          Value selected = zeroLike(data->v[0][col]);
          for (int64_t row = 0; row < rows; ++row) {
            Value equal = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, index, integer(row));
            Value source = columns == 1 ? scalarOf(*data, row) : data->v[row][col];
            selected = arith::SelectOp::create(b, loc, equal, source, selected);
          }
          output.push_back(selected);
        }
        result.push_back(std::move(output));
      }
      return laneTV(std::move(outShape), std::move(result), true);
    }
    auto rows = tspc::lowerIndexedResidentRows(b, module, op, table.sym, table.row0, table.rows,
                                               table.col0, table.cols, scalarIndices);
    if (failed(rows)) return failure();
    for (size_t row = 0; row < held.size(); ++row)
      for (Value &value : (*rows)[row]) value = arith::SelectOp::create(b, loc, held[row], to32(value), splat(-0.0));
    return laneTV(std::move(outShape), std::move(*rows), true);
  }

  FailureOr<TV> quantizedLinear(Operation *op, const TV &input, const TV &weight,
                                const TV &scaleInput, const TV &activationInput, Shape outShape) {
    if (weight.kind != TV::Res)
      return op->emitOpError("quantized_linear requires immutable resident weights"), failure();
    StringRef name = tspc::servingName(cast<shlo::CompositeOp>(op).getName());
    bool dynamic = name != "quantized_linear", groupwise = name == "quantized_linear_groupwise";
    auto x = asLanes(op, input), scales = asLanes(op, scaleInput);
    if (failed(x) || failed(scales)) return failure();
    cleanTV(*x);
    Value staticScale, staticReciprocal;
    if (!dynamic) {
      auto activation = asLanes(op, activationInput);
      if (failed(activation)) return failure();
      staticScale = scalarOf(*activation, 0);
      staticReciprocal = scalarOf(*activation, 1);
    }
    int64_t K = weight.cols, N = weight.rows;
    int64_t group = op->getAttrOfType<DictionaryAttr>("composite_attributes").getAs<IntegerAttr>("group_size").getInt();
    auto i8 = VectorType::get({vectorWidth()}, b.getI8Type()), i32 = VectorType::get({vectorWidth()}, b.getI32Type());
    int64_t lead = prod(outShape)/N;
    SmallVector<SmallVector<Value>> output(lead);
    auto sym = FlatSymbolRefAttr::get(b.getContext(), weight.sym);
    Value zeroI8 = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i8, b.getI8IntegerAttr(0)));
    for (int64_t r = 0; r < lead; ++r) {
      Value a = staticScale, reciprocal = staticReciprocal;
      auto groupActivation = [&](int64_t first, int64_t end) {
        Value maximum = splat(0.0);
        for (int64_t k = first/vectorWidth(); k*vectorWidth() < end; ++k) {
          Value source = K == 1 ? scalarOf(*x, r) : x->v[r][k];
          Value magnitude = math::AbsFOp::create(b, loc, to32(source));
          if (first != 0 || end != K)
            magnitude = arith::SelectOp::create(b, loc,
                rangeMask(std::max(int64_t(0), first-k*vectorWidth()), std::min(vectorWidth(), end-k*vectorWidth())), magnitude, splat(0.0));
          Value part = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), magnitude);
          maximum = arith::MaxNumFOp::create(b, loc, maximum, part);
        }
        Value scaled = arith::MulFOp::create(b, loc, maximum, splat(1.0/127.0));
        a = arith::MaxNumFOp::create(b, loc, scaled, splat(0x1p-120));
        Value root = math::RsqrtOp::create(b, loc, a);
        reciprocal = arith::MulFOp::create(b, loc, root, root);
      };
      if (dynamic && !groupwise) groupActivation(0, K);
      auto quantize = [&](int64_t k) -> Value {
        Value source = K == 1 ? scalarOf(*x, r) : x->v[r][k];
        Value scaled = arith::MulFOp::create(b, loc, to32(source), reciprocal);
        scaled = arith::MaxNumFOp::create(b, loc, scaled, splat(-127.0));
        scaled = arith::MinNumFOp::create(b, loc, scaled, splat(127.0));
        return tile::ConvertOp::create(b, loc, i8, scaled);
      };
      SmallVector<Value> inputChunks;
      if (!groupwise)
        for (int64_t k = 0; k < chunks(K); ++k) inputChunks.push_back(quantize(k));
      SmallVector<Value> activationScales;
      SmallVector<SmallVector<Value>> quantized;
      for (int64_t start = 0; start < K; start += group) {
        SmallVector<Value> groupValues;
        int64_t end = start+std::min(group, K-start);
        if (groupwise) groupActivation(start, end);
        activationScales.push_back(a);
        for (int64_t k = start/vectorWidth(); k*vectorWidth() < end; ++k) {
          // Mask activations within shared aligned weight blocks. Repacking a
          // separate padded matrix per group multiplies resident SRAM by VL/G.
          Value mask = rangeMask(std::max(int64_t(0), start-k*vectorWidth()), std::min(vectorWidth(), end-k*vectorWidth()));
          groupValues.push_back(arith::SelectOp::create(b, loc, mask, groupwise ? quantize(k) : inputChunks[k], zeroI8));
        }
        quantized.push_back(std::move(groupValues));
      }
      for (int64_t oj = 0; oj < chunks(N); ++oj) {
        Value result = splat(0.0);
        for (int64_t start = 0, g = 0; start < K; start += group, ++g) {
          Value accumulator;
          int64_t size = std::min(group, K-start);
          for (int64_t k = start/vectorWidth(), p = 0; k*vectorWidth() < start+size; ++k, ++p) {
            Value term = tile::MatvecOp::create(b, loc, i32, sym,
                b.getI64IntegerAttr(weight.row0+oj*vectorWidth()), b.getI64IntegerAttr(chunkLen(N, oj)),
                b.getI64IntegerAttr(weight.col0+k*vectorWidth()), b.getI64IntegerAttr(chunkLen(K, k)),
                quantized[g][p]);
            term.getDefiningOp()->setAttr("tsp_tile.quantized_projection", b.getUnitAttr());
            accumulator = accumulator ? (Value)arith::AddIOp::create(b, loc, accumulator, term) : term;
          }
          Value dot = tile::ConvertOp::create(b, loc, vt(false), accumulator);
          // Scales retain their physical [groups, N] layout even when core()
          // removes a trailing singleton N.
          Value scale = N == 1 ? scalarOf(*scales, g) : scales->v[g][oj];
          Value term = arith::MulFOp::create(b, loc, dot, scale);
          term = arith::MulFOp::create(b, loc, term, activationScales[g]);
          result = add(result, term);
        }
        output[r].push_back(result);
      }
    }
    TV result = laneTV(outShape, std::move(output), false);
    cleanTV(result);
    return result;
  }

  Value residentMatvec(const TV &weight, int64_t row, int64_t rows, int64_t col, int64_t cols, Value x) {
    auto sym = FlatSymbolRefAttr::get(b.getContext(), weight.sym);
    if ((!weight.f16 && !weight.fp8) || (!isF16(x) && !isFp8(x))) {
      SmallVector<Value> values;
      for (int64_t r = 0; r < rows; ++r) {
        Value value = tile::LoadOp::create(b, loc, weight.fp8 ? vtFp8() : vt(weight.f16), sym, b.getI64IntegerAttr(row + r),
                                         b.getI64IntegerAttr(col), b.getI64IntegerAttr(cols));
        values.push_back(value);
      }
      return floatMatvecRows(values, x);
    }
    return tile::MatvecOp::create(b, loc, vt(false), sym, b.getI64IntegerAttr(row),
                                  b.getI64IntegerAttr(rows), b.getI64IntegerAttr(col), b.getI64IntegerAttr(cols), x);
  }
  // x[.., K] (K the lane dimension) times a resident W[N, K] (contracting dim 1) -> [.., N]: v2's blocks
  TV linearWithX16(ArrayRef<SmallVector<Value>> x16, Shape oshape, const TV &w) {
    int64_t N = w.rows, K = w.cols, lead = int64_t(x16.size());
    int64_t blockR = w.fp8 ? int64_t(tspc::sched::geometry().Fp8BlockRows) : mxmBlockRows();
    oshape.back() = N;
    SmallVector<SmallVector<Value>> out(lead);
    for (int64_t oj = 0; oj < chunks(N); ++oj) {
      int64_t on = chunkLen(N, oj);
      SmallVector<SmallVector<Value>> halves(lead);
      for (int64_t ho = 0; ho < on; ho += blockR) {
        SmallVector<SmallVector<Value>> parts(lead);
        for (int64_t k = 0; k < chunks(K); ++k)
          for (int64_t i = 0; i < lead; ++i) {
            Value xv = x16[i][k];
            parts[i].push_back(residentMatvec(w, w.row0 + vectorWidth() * oj + ho, std::min(blockR, on - ho),
                                               w.col0 + vectorWidth() * k, chunkLen(K, k), xv));
          }
        for (int64_t i = 0; i < lead; ++i)
          halves[i].push_back(treeSum(parts[i]));
      }
      for (int64_t i = 0; i < lead; ++i) {
        Value y = halves[i][0];
        for (size_t h = 1; h < halves[i].size(); ++h) {
          int64_t offset = blockR * int64_t(h);
          y = arith::SelectOp::create(b, loc, rangeMask(offset, std::min(on, offset + blockR)),
                                     shiftBy(halves[i][h], offset), y);
        }
        out[i].push_back(y);
      }
    }
    return laneTV(oshape, std::move(out), true);
  }
  TV linear(const TV &x, const TV &w) {
    TV input = x;
    cleanTV(input);
    SmallVector<SmallVector<Value>> x16(input.lead());
    for (int64_t i = 0; i < input.lead(); ++i)
      for (Value v : input.v[i])
        x16[i].push_back(roundedMxmValue(v, w.fp8) ? (w.fp8 ? toE4M3(v) : to16(v)) : to32(v));
    return linearWithX16(x16, x.shape, w);
  }

  LogicalResult dot(shlo::DotGeneralOp op) {
    auto lt = cast<RankedTensorType>(op.getLhs().getType()), rt = cast<RankedTensorType>(op.getRhs().getType());
    Shape lfull(lt.getShape().begin(), lt.getShape().end()), rfull(rt.getShape().begin(), rt.getShape().end());
    Shape oc = core(op.getType().getShape());
    auto r = dotTV(op, env.lookup(op.getLhs()), env.lookup(op.getRhs()), lfull, rfull, oc);
    if (failed(r))
      return failure();
    env[op.getResult()] = *r;
    return success();
  }

  FailureOr<TV> dotTV(shlo::DotGeneralOp op, const TV &lhs, const TV &rhs, Shape lfull, Shape rfull, Shape oc) {
    auto dn = op.getDotDimensionNumbers();
    auto lb = dn.getLhsBatchingDimensions(), rb = dn.getRhsBatchingDimensions();
    auto lc = dn.getLhsContractingDimensions(), rc = dn.getRhsContractingDimensions();
    if (lc.size() != 1 || rc.size() != 1)
      return op.emitOpError("one contracting dimension"), failure();
    int lLane = int(core(lfull).size()) - 1, rLane = int(core(rfull).size()) - 1;
    // (1) a resident weight W[N, K] contracted on K with x's lane dimension
    if (rhs.kind == TV::Res && !rhs.is1d && lb.empty() && rc[0] == 1 && lc[0] == lLane) {
      auto x = asLanes(op, lhs);
      if (failed(x))
        return failure();
      if (x->n() != rhs.cols)
        return op.emitOpError("contracting sizes differ"), failure();
      TV out = linear(*x, rhs);
      out.shape = oc;
      return out;
    }
    // (2) both computed, contracted on both lane dimensions: per batch, the operand with a free dimension is
    // installed as rows, the other is the input vector
    if (lc[0] == lLane && rc[0] == rLane) {
      auto L = asLanes(op, lhs), Rr = asLanes(op, rhs);
      if (failed(L) || failed(Rr))
        return failure();
      cleanTV(*L);
      cleanTV(*Rr);
      int64_t nb = 1;
      for (int64_t d : lb)
        nb *= lfull[d];
      auto freeOf = [&](const Shape &full, ArrayRef<int64_t> bd, int64_t cd, int lane) {
        int64_t f = 1;
        for (int d = 0; d < lane; ++d)
          if (!llvm::is_contained(bd, d) && d != cd)
            f *= full[d];
        return f;
      };
      int64_t lf = freeOf(lfull, lb, lc[0], lLane), rf = freeOf(rfull, rb, rc[0], rLane);
      for (int64_t d : lb)
        if (d >= lLane)
          return op.emitOpError("batch dimensions lead"), failure();
      for (size_t k = 0; k < lb.size(); ++k)
        if (lb[k] != int64_t(k) || rb[k] != int64_t(k))
          return op.emitOpError("batch dimensions must be the leading dimensions"), failure();
      int64_t K = L->n();
      TV out;
      out.kind = TV::Lanes;
      out.shape = rf > 1 ? Shape{nb, lf, rf} : Shape{nb, lf};
      if (rf > 1) {
        for (int64_t bi = 0; bi < nb; ++bi)
          for (int64_t i = 0; i < lf; ++i) {
            SmallVector<Value> outputs;
            for (int64_t r0 = 0; r0 < rf; r0 += vectorWidth()) {
              Value acc;
              for (int64_t j = 0; j < chunks(K); ++j) {
                SmallVector<Value> rows;
                for (int64_t r = r0; r < std::min(rf, r0 + vectorWidth()); ++r)
                  rows.push_back(Rr->v[bi * rf + r][j]);
                Value y = precisionMatvecRows(rows, L->v[bi * lf + i][j]);
                acc = acc ? add(acc, y) : y;
              }
              outputs.push_back(acc);
            }
            out.v.push_back(std::move(outputs));
          }
      } else {
        for (int64_t bi = 0; bi < nb; ++bi) {
          SmallVector<Value> outputs;
          for (int64_t r0 = 0; r0 < lf; r0 += vectorWidth()) {
            Value acc;
            for (int64_t j = 0; j < chunks(K); ++j) {
              SmallVector<Value> rows;
              for (int64_t r = r0; r < std::min(lf, r0 + vectorWidth()); ++r)
                rows.push_back(L->v[bi * lf + r][j]);
              Value y = precisionMatvecRows(rows, Rr->v[bi][j]);
              acc = acc ? add(acc, y) : y;
            }
            outputs.push_back(acc);
          }
          out.v.push_back(std::move(outputs));
        }
      }
      out.clean = true;
      return reshape(op, out, oc);
    }
    return op.emitOpError("dot_general form not lowered (contracting a non-lane dimension)"), failure();
  }

  // ---- composites -------------------------------------------------------------------------------------------
  // [R, H, D] as v2 packed rows [R][chunks of H * D]
  FailureOr<SmallVector<SmallVector<Value>>> packed(Operation *op, const TV &x, int64_t heads, int64_t D) {
    Shape to = {R, heads * D};
    auto r = reshape(op, x, to);
    if (failed(r))
      return failure();
    return r->v;
  }

  // ---- tspc v2's attention lowering (packed rows [R][chunks of H * D]), unchanged --------------------------
  struct Rows {
    SmallVector<SmallVector<Value>> v;
    int64_t n = 0;
    bool clean = true;
  };
  struct Pool {
    std::string sym;
  };
  void place(ArrayRef<Value> xs, int64_t src, int64_t len, int64_t dst, SmallVector<Value> &out, bool f16 = false) {
    for (int64_t a = src / vectorWidth(); a * vectorWidth() < src + len; ++a) {
      int64_t s0 = std::max(src, a * vectorWidth()), s1 = std::min(src + len, (a + 1) * vectorWidth());
      int64_t d0 = dst + (s0 - src), d1 = d0 + (s1 - s0);
      for (int64_t c = d0 / vectorWidth(); c * vectorWidth() < d1; ++c) {
        int64_t e0 = std::max(d0, c * vectorWidth()), e1 = std::min(d1, (c + 1) * vectorWidth());
        int64_t f0 = s0 + (e0 - d0), f1 = f0 + (e1 - e0);
        Value piece = arith::SelectOp::create(b, loc, rangeMask(f0 - a * vectorWidth(), f1 - a * vectorWidth()), xs[a], splat(0.0, f16));
        piece = shiftBy(piece, (e0 - c * vectorWidth()) - (f0 - a * vectorWidth()));
        out[c] = out[c] ? (Value)arith::AddFOp::create(b, loc, out[c], piece) : piece;
      }
    }
  }

  SmallVector<Value> filled(SmallVector<Value> v, bool f16 = false) {
    for (auto &x : v)
      if (!x)
        x = splat(0.0, f16);
    return v;
  }

  // An f32 vector x as two f16 vectors: hi = f16(x) and lo = f16((x - hi) * 2^11), so x = hi + lo * 2^-11 to about
  // 22 bits at every magnitude (the remainder is exact in f32; the power-of-two scale keeps it out of the f16
  // subnormals). Used for splitting f32 softmax probabilities across MXM weighted-V products (part(hi) + part(lo) *
  // 2^-11). Where the high part is infinite or NaN (also beyond the f16 range), the low part is zero.
  static constexpr double kSplitScale = 2048.0;
  std::pair<Value, Value> splitF16(Value x) {
    if (isF16(x))
      return {x, Value()};
    Value hi = arith::TruncFOp::create(b, loc, vt(true), x);
    Value rest = arith::SubFOp::create(b, loc, x, arith::ExtFOp::create(b, loc, vt(false), hi));
    Value finite = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, math::AbsFOp::create(b, loc, rest),
                                         splat(INFINITY));
    rest = arith::SelectOp::create(b, loc, finite, arith::MulFOp::create(b, loc, rest, splat(kSplitScale)), splat(0.0));
    return {hi, arith::TruncFOp::create(b, loc, vt(true), rest)};
  }

  // Exact F32 dot products of row vectors against x, masking both sides to [col0, col1) so stale padding or
  // sibling-head NaN/inf lanes cannot contaminate the reduction via 0 * inf/NaN.
  Value maskedFloatMatvecRows(ArrayRef<Value> rows, Value x, int64_t col0, int64_t col1) {
    if (col0 > 0 || col1 < vectorWidth()) {
      Value m = rangeMask(col0, col1);
      Value z = splat(0.0);
      Value mx = arith::SelectOp::create(b, loc, m, to32(x), z);
      SmallVector<Value> masked;
      masked.reserve(rows.size());
      for (Value row : rows)
        masked.push_back(arith::SelectOp::create(b, loc, m, to32(row), z));
      return floatMatvecRows(masked, mx);
    }
    return floatMatvecRows(rows, x);
  }

  Value scoreResidentPool(FlatSymbolRefAttr ksym, Value qh, int64_t S, int64_t colOffset, int64_t cols,
                          int64_t active0, int64_t active1) {
    const bool hasInactiveCols = (active0 > 0 || active1 < cols);
    if (isF16(qh) && !hasInactiveCols) {
      Value part;
      for (int64_t sb = 0; sb < S; sb += mxmBlockRows()) {
        Value blk = tile::MatvecOp::create(b, loc, vt(false), ksym, b.getI64IntegerAttr(sb),
                                           b.getI64IntegerAttr(std::min(mxmBlockRows(), S - sb)),
                                           b.getI64IntegerAttr(colOffset), b.getI64IntegerAttr(cols), qh);
        part = part ? (Value)arith::AddFOp::create(b, loc, part, shiftBy(blk, sb)) : blk;
      }
      return part;
    }
    // Always evaluate F32-query resident key scores (and any F16-query slice with inactive sibling KV-head or
    // padding lanes inside [colOffset, colOffset + cols)) via exact streaming VXM F32 dot products (one key row live
    // at a time), masked strictly to [active0, active1). The split-F16 MXM path loses 24-bit F32 cancellations
    // (e.g. Q=[8392705, 8392704, 0, 0] dot [1, -1, 0, 0] collapses 1 -> 0), and unmasked MatvecOp leaks 0*NaN /
    // 0*inf from inactive sibling KV heads.
    const bool maskCols = (active0 > 0 || active1 < vectorWidth());
    Value m = maskCols ? rangeMask(active0, active1) : Value();
    Value z = splat(0.0);
    Value mx = maskCols ? (Value)arith::SelectOp::create(b, loc, m, to32(qh), z) : to32(qh);
    Value part = z;
    for (int64_t s = 0; s < S; ++s) {
      Value row = to32(tile::LoadOp::create(b, loc, vt(true), ksym, b.getI64IntegerAttr(s),
                                            b.getI64IntegerAttr(colOffset), b.getI64IntegerAttr(cols)));
      if (maskCols)
        row = arith::SelectOp::create(b, loc, m, row, z);
      Value product = arith::MulFOp::create(b, loc, row, mx);
      Value sum = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), product);
      part = arith::SelectOp::create(b, loc, rangeMask(s, s + 1), sum, part);
    }
    return part;
  }

  LogicalResult attention(shlo::CompositeOp op, const Rows &q, const Pool &kp, const Pool &vp, int64_t S, int64_t H,
                          int64_t Hkv, int64_t D) {
    if (S > vectorWidth())
      return op.emitOpError("attention covers pools of at most VL slots");
    if (H % Hkv)
      return op.emitOpError("query heads must be a multiple of the KV heads");
    auto ksym = FlatSymbolRefAttr::get(b.getContext(), kp.sym), vsym = FlatSymbolRefAttr::get(b.getContext(), vp.sym);
    int64_t G = H / Hkv, qd = H * D, kd = Hkv * D;
    Rows ctx;
    ctx.n = qd;
    ctx.v.resize(R);
    // scores and softmax head by head, every row of the wave in turn (the K pool's blocks serve all rows)
    SmallVector<SmallVector<Value>> probsOf(R), lowOf(R); // the f32 probabilities as f16 hi + lo
    for (int64_t h = 0; h < H; ++h)
      for (int64_t r = 0; r < R; ++r) {
        int64_t k = (h * D) / vectorWidth(), o = (h * D) % vectorWidth();
        SmallVector<std::pair<int64_t, Value>> parts; // (pool column chunk, the head's query lanes there)
        if (G == 1 && o + D <= vectorWidth()) {
          SmallVector<float> hm(vectorWidth(), 0.0f);
          for (int64_t l = o; l < o + D; ++l)
            hm[l] = 1.0f;
          parts.push_back({k, arith::MulFOp::create(b, loc, q.v[r][k], constVec(hm, false, "hm" + std::to_string(h)))});
        } else {
          SmallVector<Value> pl(chunks(kd));
          place(q.v[r], h * D, D, (h / G) * D, pl);
          for (int64_t c = 0; c < (int64_t)pl.size(); ++c)
            if (pl[c])
              parts.push_back({c, pl[c]});
        }
        Value sv;
        int64_t kh = h / G;
        for (auto [c, qh] : parts) {
          int64_t cols = chunkLen(kd, c);
          int64_t col0 = std::max<int64_t>(0, kh * D - vectorWidth() * c);
          int64_t col1 = std::min<int64_t>(cols, (kh + 1) * D - vectorWidth() * c);
          Value part = scoreResidentPool(ksym, qh, S, vectorWidth() * c, cols, col0, col1);
          sv = sv ? (Value)arith::AddFOp::create(b, loc, sv, part) : part;
        }
        sv = arith::MulFOp::create(b, loc, sv, splat(1.0 / std::sqrt((double)D)));
        Value sm = attentionScore(sv, masks[r], extraMask.empty() ? Value{} : extraMask[r]);
        Value m = tile::ReduceBcastOp::create(b, loc, sm.getType(), b.getStringAttr("maxx"), sm);
        Value e = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, sm, m));
        Value z = tile::ReduceBcastOp::create(b, loc, e.getType(), b.getStringAttr("add"), e);
        Value inv = math::RsqrtOp::create(b, loc, arith::MulFOp::create(b, loc, z, z));
        auto [hi, lo] = splitF16(arith::MulFOp::create(b, loc, e, inv));
        probsOf[r].push_back(hi);
        lowOf[r].push_back(lo);
      }
    for (int64_t r = 0; r < R; ++r) {
      SmallVector<SmallVector<Value>> accs(G); // per group member: per pool column chunk
      for (int64_t k = 0; k < chunks(kd); ++k) {
        int64_t dn = chunkLen(kd, k), d0 = vectorWidth() * k;
        // the expansion matrices of this chunk: row j = the f16 probabilities of member i of the group of column d0 + j,
        // once for the high parts and once for the low parts; selecting one slot of each and adding gives the f32
        // probability to 22 bits
        SmallVector<SmallVector<SmallVector<Value>>> blocks(G);
        for (int64_t i = 0; i < G; ++i)
          for (const auto *probs : {&probsOf[r], &lowOf[r]})
            for (int64_t ho = 0; ho < dn; ho += mxmBlockRows()) {
              SmallVector<Value> rows;
              for (int64_t j = ho; j < std::min(dn, ho + mxmBlockRows()); ++j)
                rows.push_back((*probs)[((d0 + j) / D) * G + i]);
              blocks[i].push_back(rows);
            }
        int64_t perPart = (dn + mxmBlockRows() - 1) / mxmBlockRows();
        // member by member, so that one member's expansion matrices (at most two: the MXM's two f16 planes) stay
        // installed over all the slots
        SmallVector<Value> acc(G);
        int64_t positions = window ? window * pageSize : S; // window positions, or every pool slot
        for (int64_t i = 0; i < G; ++i) {
          SmallVector<Value> terms;
          for (int64_t s = 0; s < positions; ++s) {
            Value onehot;
            if (window) {
              onehot = onehots[r][s];
            } else {
              SmallVector<float> oh(vectorWidth(), 0.0f);
              oh[s] = 1.0f;
              onehot = constVec(oh, true, "oh" + std::to_string(s));
            }
            Value y;
            for (size_t bi = 0; bi < blocks[i].size(); ++bi) {
              Value part = tile::MatvecDynOp::create(b, loc, vt(false), blocks[i][bi], onehot);
              part = shiftBy(part, mxmBlockRows() * (int64_t(bi) % perPart));
              if (int64_t(bi) >= perPart)
                part = arith::MulFOp::create(b, loc, part, splat(1.0 / kSplitScale));
              y = y ? (Value)arith::AddFOp::create(b, loc, y, part) : part;
            }
            Value v = window ? (Value)tile::LoadSlotOp::create(b, loc, vt(true), vsym, wslots[r][s], b.getI64IntegerAttr(d0),
                                                              b.getI64IntegerAttr(dn))
                             : (Value)tile::LoadOp::create(b, loc, vt(true), vsym, b.getI64IntegerAttr(s), b.getI64IntegerAttr(d0),
                                                           b.getI64IntegerAttr(dn));
            terms.push_back(arith::MulFOp::create(b, loc, y, attentionValue(v,
                attentionLive(masks[r], extraMask.empty() ? Value{} : extraMask[r]), s, window ? onehot : Value{})));
          }
          acc[i] = treeSum(terms);
        }
        if (G == 1)
          ctx.v[r].push_back(acc[0]);
        else
          for (int64_t i = 0; i < G; ++i)
            accs[i].push_back(acc[i]);
      }
      if (G > 1) {
        SmallVector<Value> out(chunks(qd));
        for (int64_t h = 0; h < H; ++h)
          place(accs[h % G], (h / G) * D, D, h * D, out);
        ctx.v[r] = filled(out);
      }
    }
    {
      auto r = reshape(op, laneTV({R, qd}, ctx.v, true), {R, H, D});
      if (failed(r))
        return failure();
      env[op.getResult(0)] = *r;
    }
    return success();
  }


  FailureOr<TV> concatTV(shlo::ConcatenateOp cc, SmallVector<TV, 4> inputs, ArrayRef<Shape> inFulls, Shape out);
  FailureOr<TV> ropeTV(shlo::CompositeOp op, const TV &xIn, const TV &cIn, const TV &sIn, Shape xs);
  FailureOr<TV> ropeInterleavedTV(shlo::CompositeOp op, const TV &xIn, const TV &cIn, const TV &sIn, Shape xs);
  SmallVector<SmallVector<Value>> moeExpertOut(ArrayRef<SmallVector<Value>> x16, ArrayRef<Value> wt,
                                               int64_t Rrows, int64_t Hin, int64_t Hout, const TV &w1, const TV &w3,
                                               const TV &w2e, StringRef act, double actP0, double actP1, bool preScale);
  FailureOr<TV> moeFfnTV(shlo::CompositeOp op, const TV &xIn, const TV &wtsIn, const TV &w13In, const TV &w2In,
                         Shape xs, Shape wtsShape);
  FailureOr<ShardedTV> moeFfnSharded(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId, StringRef mesh,
                                     int64_t dpSize, int64_t epSize, int64_t cpSize, int64_t tpSize, bool dpAttn,
                                     const ShardedTV &xStv, const ShardedTV &wtsStv, const TV &w13Base, const TV &w2Base,
                                     Shape xs, Shape wtsShape);
  FailureOr<TV> attnPoolSinkTV(shlo::CompositeOp op, const TV &qIn, ArrayRef<std::string> kSyms1,
                               ArrayRef<std::string> vSyms1, int64_t S1, const TV &mask1In,
                               ArrayRef<std::string> kSyms2, ArrayRef<std::string> vSyms2, int64_t S2,
                               const TV &mask2In, const TV &sinkIn, int64_t Hloc, int64_t HkvLoc, int64_t D,
                               int64_t Rloc = -1);
  FailureOr<TV> stateRWTV(shlo::CompositeOp op, const TV &pool, const TV &slot, const TV &valIn, Shape ps);
  FailureOr<TV> topkTV(shlo::CompositeOp op, const TV &xIn, Shape xs);
  FailureOr<TV> attentionPerKvHead(shlo::CompositeOp op, const TV &qIn, ArrayRef<std::string> kpSyms,
                                   ArrayRef<std::string> vpSyms, int64_t S, int64_t Hloc, int64_t HkvLoc, int64_t D,
                                   int64_t rOffset = 0, int64_t Rloc = -1);
  FailureOr<ShardedTV> attentionPerKvHeadCP(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId,
                                            StringRef mesh, int64_t dpSize, int64_t epSize, int64_t cpSize,
                                            int64_t tpSize, const ShardedTV &qStv, ArrayRef<TV> kpShards,
                                            ArrayRef<TV> vpShards, const ShardedTV *extraMaskStv, int64_t totalS,
                                            int64_t Rrows, int64_t Hglobal, int64_t HkvGlobal, int64_t D);
  FailureOr<ShardedTV> attnPoolSinkCP(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId, StringRef mesh,
                                      int64_t dpSize, int64_t epSize, int64_t cpSize, int64_t tpSize,
                                      const ShardedTV &qStv, ArrayRef<TV> kp1Shards, ArrayRef<TV> vp1Shards,
                                      const ShardedTV &m1Stv, int64_t S1, ArrayRef<TV> kp2Shards,
                                      ArrayRef<TV> vp2Shards, const ShardedTV *m2Stv, int64_t S2,
                                      const ShardedTV &sinkStv, int64_t Rrows, int64_t Hglobal, int64_t D);
  FailureOr<ShardedTV> prefillRingCP(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId, StringRef mesh,
                                     int64_t dpSize, int64_t epSize, int64_t cpSize, int64_t tpSize,
                                     const ShardedTV &qStv, const PrefillKVPool &kInfo, const PrefillKVPool *vInfoOpt,
                                     bool sharedKV, int64_t Rrows, int64_t Hglobal, int64_t D);
  FailureOr<TV> vocabArgmaxSingle(Operation *op, const TV &xIn, const Shape &xs);
  FailureOr<ShardedTV> linearCanonical(shlo::DotGeneralOp op, ArrayRef<int64_t> chips, int64_t stageId, StringRef mesh,
                                       int64_t dpSize, int64_t epSize, int64_t cpSize, int64_t tpSize,
                                       const ShardedTV &lhsStv, const ShardedTV &rhsStv, int64_t Rloc);
  FailureOr<ShardedTV> vocabArgmaxSharded(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId,
                                          StringRef mesh, const ShardInfo &outInfo, const ShardedTV &logitsStv,
                                          int64_t Rrows, int64_t V);
  ShardInfo parseShardInfo(Attribute shAttr, Attribute lnAttr, int64_t stageId);
  Shape localFullShape(ArrayRef<int64_t> globalFull, const ShardInfo &s, int64_t g);
  SmallVector<TV, 0> addAcrossTp(ArrayRef<TV> shards, const ShardInfo &info, ArrayRef<int64_t> chips);
  FailureOr<SmallVector<TV, 0>> gatherLanes(Operation *op, ArrayRef<TV> shards, const ShardInfo &info, int64_t width,
                                            ArrayRef<int64_t> chips, int64_t stageId);
  std::pair<int64_t, int64_t> segWindow(const ShardInfo &s, int64_t g, int k);
  SmallVector<std::pair<int64_t, int64_t>, 3> laneWindows(const ShardInfo &s, int64_t g, int64_t width);
  LogicalResult runSharded(func::FuncOp main, int64_t defaultStage);
  bool multiChipMode = false;

  LogicalResult composite(shlo::CompositeOp op);   // below
  LogicalResult run();
};

// ---- the serving composites ------------------------------------------------------------------------------
LogicalResult Lowering::composite(shlo::CompositeOp op) {
  StringRef name = tspc::servingName(op.getName());
  auto operand = [&](unsigned i) { return env.lookup(op.getOperand(i)); };
  auto shapeOf = [&](unsigned i) {
    auto t = cast<RankedTensorType>(op.getOperand(i).getType());
    return Shape(t.getShape().begin(), t.getShape().end());
  };
  if (name == "read_rows") {
    auto result = readRows(op, operand(0), operand(1), Shape(cast<RankedTensorType>(op.getResult(0).getType()).getShape()));
    if (failed(result)) return failure();
    env[op.getResult(0)] = *result;
    return success();
  }
  if (name == "quantized_linear" || name == "quantized_linear_dynamic" || name == "quantized_linear_groupwise") {
    auto result = quantizedLinear(op, operand(0), operand(1), operand(2), name == "quantized_linear" ? operand(3) : TV{},
                                 Shape(cast<RankedTensorType>(op.getResult(0).getType()).getShape()));
    if (failed(result)) return failure();
    env[op.getResult(0)] = *result;
    return success();
  }
  if (name == "kv_write") {
    TV pool = operand(0);
    TV slotTV = operand(2);
    Shape rs = shapeOf(1);
    auto rows = packed(op, operand(1), rs[1], rs[2]);
    if (pool.kind != TV::Pool || failed(rows))
      return op.emitOpError("kv_write(pool, rows, slots)");
    auto sym = FlatSymbolRefAttr::get(b.getContext(), pool.sym);
    SmallVector<Value> &kvSlots = (slotTV.kind == TV::Int && rowInts.count(slotTV.intName)) ? rowInts[slotTV.intName] : slots;
    int64_t n = rs[1] * rs[2];
    for (int64_t r = 0; r < R; ++r)
      for (int64_t j = 0; j < chunks(n); ++j)
        tile::WriteRowOp::create(b, loc, to16((*rows)[r][j]), sym, kvSlots[r], b.getI64IntegerAttr(vectorWidth() * j),
                                 b.getI64IntegerAttr(chunkLen(n, j)));
    env[op.getResult(0)] = pool;
    return success();
  }
  if (name == "rope" || name == "rope_partial") {
    auto r = ropeTV(op, operand(0), operand(1), operand(2), shapeOf(0));
    if (failed(r))
      return failure();
    env[op.getResult(0)] = *r;
    return success();
  }
  if (name == "rope_interleaved") {
    auto r = ropeInterleavedTV(op, operand(0), operand(1), operand(2), shapeOf(0));
    if (failed(r))
      return failure();
    env[op.getResult(0)] = *r;
    return success();
  }
  if (name == "moe_ffn") {
    auto r = moeFfnTV(op, operand(0), operand(1), operand(2), operand(3), shapeOf(0), shapeOf(1));
    if (failed(r))
      return failure();
    env[op.getResult(0)] = *r;
    return success();
  }
  if (name == "attn_pool_sink" || name == "dual_attn_pool_sink") {
    bool dual = name == "dual_attn_pool_sink";
    Shape qs = shapeOf(0), p1 = shapeOf(1);
    TV kp1 = operand(1);
    TV vp1 = dual ? operand(1) : operand(2);
    TV m1 = dual ? operand(2) : operand(3);
    TV sinkV = dual ? operand(5) : operand(4);
    if (kp1.kind != TV::Pool || vp1.kind != TV::Pool)
      return op.emitOpError("attn_pool_sink requires pool operands");
    SmallVector<std::string> ks2, vs2;
    int64_t S2 = 0;
    TV m2;
    if (dual) {
      TV kp2 = operand(3);
      if (kp2.kind != TV::Pool)
        return op.emitOpError("dual_attn_pool_sink requires cpool");
      ks2.push_back(kp2.sym);
      vs2.push_back(kp2.sym);
      S2 = shapeOf(3)[0];
      m2 = operand(4);
    }
    auto r = attnPoolSinkTV(op, operand(0), {kp1.sym}, {vp1.sym}, p1[0], m1, ks2, vs2, S2, m2, sinkV, qs[1], p1[1],
                            qs[2]);
    if (failed(r))
      return failure();
    env[op.getResult(0)] = *r;
    return success();
  }
  if (name == "state_read" || name == "state_write") {
    TV val = name == "state_write" ? operand(2) : TV{};
    auto r = stateRWTV(op, operand(0), operand(1), val, shapeOf(0));
    if (failed(r))
      return failure();
    env[op.getResult(0)] = *r;
    return success();
  }
  if (name == "topk_mask") {
    auto r = topkTV(op, operand(0), shapeOf(0));
    if (failed(r))
      return failure();
    env[op.getResult(0)] = *r;
    return success();
  }
  if (name == "paged_attention" || name == "paged_attention_masked") {
    Shape qs = shapeOf(0), ps = shapeOf(1);
    extraMask.clear();
    if (name == "paged_attention_masked") {
      auto ex = asLanes(op, operand(5));
      if (failed(ex) || ex->n() > vectorWidth())
        return op.emitOpError("paged_attention_masked: an extra mask of at most VL slots");
      for (int64_t r = 0; r < R; ++r)
        extraMask.push_back(to32(ex->v[r][0]));
    }
    auto q = packed(op, operand(0), qs[1], qs[2]);
    TV kp = operand(1), vp = operand(2);
    if (failed(q) || kp.kind != TV::Pool || vp.kind != TV::Pool)
      return op.emitOpError("paged_attention(q, kpool, vpool, tables, lens)");
    Rows qr;
    qr.v = *q;
    qr.n = qs[1] * qs[2];
    auto res = attention(op, qr, Pool{kp.sym}, Pool{vp.sym}, ps[0], qs[1], ps[1], qs[2]);
    extraMask.clear();
    return res;
  }
  if (name == "vocab_argmax") {
    Shape xs = shapeOf(0);
    auto r = vocabArgmaxSingle(op, operand(0), xs);
    if (failed(r))
      return failure();
    env[op.getResult(0)] = *r;
    return success();
  }
  return op.emitOpError("unknown composite ") << name;
}

struct ChipScope {
  Lowering &L;
  int64_t prevChip, prevStage;
  ChipScope(Lowering &L, int64_t chip, int64_t stage)
      : L(L), prevChip(L.currentChip), prevStage(L.currentStage) {
    L.currentChip = chip;
    L.currentStage = stage;
  }
  ~ChipScope() {
    L.currentChip = prevChip;
    L.currentStage = prevStage;
  }
};

struct ChipStamper : public OpBuilder::Listener {
  Lowering &L;
  explicit ChipStamper(Lowering &L) : L(L) {}
  void notifyOperationInserted(Operation *op, OpBuilder::InsertPoint) override {
    if (L.currentChip < 0)
      return;
    if (isa<func::ReturnOp, arith::ConstantOp, tspc::part::AllReduceOp, tspc::part::ReduceScatterOp,
            tspc::part::AllGatherOp, tspc::part::AllToAllOp>(op))
      return;
    if (auto load = dyn_cast<tile::LoadOp>(op))
      if (!L.stateSyms.count(load.getTable().str()))
        return;
    op->setAttr("tsp_part.chip", L.b.getI64IntegerAttr(L.currentChip));
    if (L.currentStage >= 0)
      op->setAttr("tsp_part.stage", L.b.getI64IntegerAttr(L.currentStage));
  }
};

struct ListenerGuard {
  OpBuilder &b;
  OpBuilder::Listener *prev;
  ListenerGuard(OpBuilder &b, OpBuilder::Listener *l) : b(b), prev(b.getListener()) { b.setListener(l); }
  ~ListenerGuard() { b.setListener(prev); }
};

FailureOr<TV> Lowering::vocabArgmaxSingle(Operation *op, const TV &xIn, const Shape &xs) {
  auto xl0 = asLanes(op, xIn);
  if (failed(xl0))
    return failure();
  TV xl = *xl0;
  cleanTV(xl, -INFINITY);
  Value ninf = splat(-INFINITY);
  TV out = laneTV({xs[0], 2}, {}, true);
  for (int64_t r = 0; r < xs[0]; ++r) {
    Value vmax = to32(xl.v[r][0]);
    for (size_t j = 1; j < xl.v[r].size(); ++j)
      vmax = arith::MaxNumFOp::create(b, loc, vmax, to32(xl.v[r][j]));
    Value m = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), vmax);
    Value bestNeg = ninf;
    for (size_t j = 0; j < xl.v[r].size(); ++j) {
      int64_t cLen = chunkLen(xs.back(), j);
      SmallVector<float> ni(vectorWidth(), -INFINITY);
      for (int64_t l = 0; l < cLen; ++l)
        ni[l] = -float(int64_t(j) * vectorWidth() + l);
      Value negVec = constVec(ni, false, "va_0_" + std::to_string(j) + "_" + std::to_string(cLen));
      Value eq = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, to32(xl.v[r][j]), m);
      Value cand = arith::SelectOp::create(b, loc, eq, negVec, ninf);
      bestNeg = arith::MaxNumFOp::create(b, loc, bestNeg, cand);
    }
    Value f = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), bestNeg);
    Value bestIdx = arith::NegFOp::create(b, loc, f);
    Value packed = arith::SelectOp::create(
        b, loc, rangeMask(0, 1), m,
        arith::SelectOp::create(b, loc, rangeMask(1, 2), bestIdx, splat(0.0)));
    out.v.push_back({packed});
  }
  return out;
}

ShardInfo Lowering::parseShardInfo(Attribute shAttr, Attribute lnAttr, int64_t stageId) {
  ShardInfo s;
  s.mesh = stageId >= 0 && stageId < int64_t(stageMesh.size()) ? stageMesh[stageId] : std::string("m0");
  if (auto sh = dyn_cast_or_null<DictionaryAttr>(shAttr)) {
    if (auto mr = sh.getAs<FlatSymbolRefAttr>("mesh"))
      s.mesh = mr.getValue().str();
    if (auto it = meshMap.find(s.mesh); it != meshMap.end()) {
      s.P = int64_t(it->second.chips.size());
      s.tp = it->second.tp;
      s.ep = it->second.ep;
      s.cp = it->second.cp;
      s.dp = it->second.dp;
    }
    if (auto pa = sh.getAs<ArrayAttr>("partial"); pa && !pa.empty()) {
      bool hasSum = false;
      for (Attribute pEl : pa)
        if (auto pd = dyn_cast<DictionaryAttr>(pEl))
          if (auto ax = pd.getAs<StringAttr>("axis")) {
            if (ax.getValue() == "ep") {
              s.partialEp = true;
              hasSum = true;
            } else if (ax.getValue() == "tp") {
              s.partialTp = true;
              hasSum = true;
            } else if (ax.getValue() == "cp") {
              s.partialLse = true;
            }
          }
      if (hasSum)
        s.kind = ShardInfo::PartialSum;
    }
    if (auto da = sh.getAs<ArrayAttr>("dims"))
      for (int64_t d = 0; d < int64_t(da.size()); ++d)
        if (auto dd = dyn_cast<DictionaryAttr>(da[d]))
          if (auto ax = dd.getAs<ArrayAttr>("axes"))
            for (Attribute a : ax)
              if (auto astr = dyn_cast<StringAttr>(a)) {
                StringRef av = astr.getValue();
                if (av == "tp" && s.kind != ShardInfo::PartialSum) {
                  s.kind = ShardInfo::Sharded;
                  s.dim = d;
                } else if (av == "ep" && s.kind != ShardInfo::PartialSum) {
                  s.kind = ShardInfo::Sharded;
                  s.epDim = d;
                } else if (av == "cp") {
                  s.cpDim = d;
                } else if (av == "dp") {
                  s.dpDim = d;
                }
              }
  } else if (auto it = meshMap.find(s.mesh); it != meshMap.end()) {
    s.P = int64_t(it->second.chips.size());
    s.tp = it->second.tp;
    s.ep = it->second.ep;
    s.cp = it->second.cp;
    s.dp = it->second.dp;
  }
  if (auto ln = dyn_cast_or_null<DictionaryAttr>(lnAttr)) {
    if (auto k = ln.getAs<StringAttr>("kind")) {
      StringRef ks = k.getValue();
      if (ks == "head_rep") {
        s.kind = ShardInfo::HeadRep;
        s.dim = ln.getAs<IntegerAttr>("dim").getInt();
        s.heads = ln.getAs<IntegerAttr>("heads").getInt();
        s.rep = ln.getAs<IntegerAttr>("rep").getInt();
      } else if (ks == "segmented") {
        s.kind = ShardInfo::Segmented;
        s.dim = ln.getAs<IntegerAttr>("dim").getInt();
        auto sg = ln.getAs<DenseI64ArrayAttr>("segs").asArrayRef();
        auto sh = ln.getAs<DenseI64ArrayAttr>("seg_heads").asArrayRef();
        auto sr = ln.getAs<DenseI64ArrayAttr>("seg_reps").asArrayRef();
        s.segs.assign(sg.begin(), sg.end());
        s.segHeads.assign(sh.begin(), sh.end());
        s.segReps.assign(sr.begin(), sr.end());
      } else if (ks == "vocab_splits") {
        s.kind = ShardInfo::VocabSplits;
        s.dim = ln.getAs<IntegerAttr>("dim").getInt();
        auto of = ln.getAs<DenseI64ArrayAttr>("offsets").asArrayRef();
        auto sz = ln.getAs<DenseI64ArrayAttr>("sizes").asArrayRef();
        s.offsets.assign(of.begin(), of.end());
        s.sizes.assign(sz.begin(), sz.end());
      } else if (ks == "ratio_split") {
        s.kind = ShardInfo::RatioSplit;
        s.heads = ln.getAs<IntegerAttr>("heads").getInt();
        s.rep = ln.getAs<IntegerAttr>("rep").getInt();
        s.localDim0 = ln.getAs<IntegerAttr>("local_dim0").getInt();
        s.localDim1 = ln.getAs<IntegerAttr>("local_dim1").getInt();
      }
    }
    if (auto rp = ln.getAs<BoolAttr>("row_parallel"); rp && rp.getValue())
      s.rowParallel = true;
    if (auto ck = ln.getAs<BoolAttr>("canonical_kv"); ck && ck.getValue())
      s.canonicalKv = true;
    if (auto mf = ln.getAs<BoolAttr>("moe_ffn"); mf && mf.getValue())
      s.moeFfn = true;
    if (auto da = ln.getAs<BoolAttr>("dp_attn"); da && da.getValue())
      s.dpAttn = true;
    if (auto pc = ln.getAs<BoolAttr>("prefill_cp"); pc && pc.getValue())
      s.prefillCp = true;
    if (auto bc = ln.getAs<BoolAttr>("branch_concat"); bc && bc.getValue())
      s.branchConcat = true;
    if (auto cd = ln.getAs<IntegerAttr>("cp_dim"))
      s.cpDim = cd.getInt();
    if (auto dd = ln.getAs<IntegerAttr>("dp_dim"))
      s.dpDim = dd.getInt();
    if (auto orank = ln.getAs<IntegerAttr>("owner_tp_rank"))
      s.ownerTpRank = orank.getInt();
    if (auto odr = ln.getAs<IntegerAttr>("owner_dp_rank"))
      s.ownerDpRank = odr.getInt();
  }
  return s;
}

Shape Lowering::localFullShape(ArrayRef<int64_t> globalFull, const ShardInfo &s, int64_t g) {
  Shape out(globalFull.begin(), globalFull.end());
  int64_t T = std::max<int64_t>(1, s.tp);
  int64_t Cp = std::max<int64_t>(1, s.cp);
  int64_t Ep = std::max<int64_t>(1, s.ep);
  int64_t Dp = std::max<int64_t>(1, s.dp);
  MeshCoords mc = coordsOf(g, Ep, Cp, T);
  if (s.kind == ShardInfo::Sharded && s.dim >= 0 && T > 1)
    out[s.dim] /= T;
  else if (s.kind == ShardInfo::HeadRep && s.dim >= 0 && T > 1)
    out[s.dim] /= s.heads;
  else if (s.kind == ShardInfo::VocabSplits && s.dim >= 0 && !s.sizes.empty())
    out[s.dim] = s.sizes[mc.t % int64_t(s.sizes.size())];
  else if (s.kind == ShardInfo::Segmented && s.dim >= 0 && T > 1) {
    int64_t loc = 0;
    for (size_t k = 0; k < s.segs.size(); ++k)
      loc += s.segs[k] / std::min(T, s.segHeads[k]);
    out[s.dim] = loc;
  } else if (s.kind == ShardInfo::RatioSplit && T > 1 && out.size() >= 2) {
    out[0] = s.localDim0;
    out[1] = s.localDim1;
  }
  if (s.epDim >= 0 && Ep > 1 && s.epDim != s.dim)
    out[s.epDim] /= Ep;
  if (s.dpDim >= 0 && Dp > 1 && s.dpDim != s.dim)
    out[s.dpDim] /= Dp;
  if (s.cpDim >= 0 && Cp > 1 && s.cpDim != s.dim && s.cpDim != s.epDim && s.cpDim != s.dpDim)
    out[s.cpDim] = cpSlotSpan(out[s.cpDim], Cp, mc.c).second;
  return out;
}

std::pair<int64_t, int64_t> Lowering::segWindow(const ShardInfo &s, int64_t g, int k) {
  int64_t base = 0;
  for (int i = 0; i < k; ++i)
    base += s.segs[i];
  int64_t T = std::max<int64_t>(1, s.tp);
  int64_t tRank = g % T;
  int64_t locLen = s.segs[k] / std::min(T, s.segHeads[k]);
  int64_t rep = std::max<int64_t>(1, T / s.segHeads[k]);
  return {base + (tRank / rep) * locLen, locLen};
}

// Whether tensor parallelism splits dimension `dim`.
static bool lanesSplit(const ShardInfo &s, int64_t dim) {
  return s.tp > 1 && s.dim == dim &&
         (s.kind == ShardInfo::Sharded || s.kind == ShardInfo::HeadRep || s.kind == ShardInfo::Segmented ||
          s.kind == ShardInfo::VocabSplits);
}

// The ranges (first, size) of a split dimension of `width` elements that chip `g` holds, in the order of its lanes.
SmallVector<std::pair<int64_t, int64_t>, 3> Lowering::laneWindows(const ShardInfo &s, int64_t g, int64_t width) {
  int64_t T = std::max<int64_t>(1, s.tp), t = g % T;
  if (s.kind == ShardInfo::Segmented) {
    SmallVector<std::pair<int64_t, int64_t>, 3> windows;
    for (size_t k = 0; k < s.segs.size(); ++k)
      windows.push_back(segWindow(s, g, int(k)));
    return windows;
  }
  if (s.kind == ShardInfo::VocabSplits)
    return {{s.offsets[t % s.offsets.size()], s.sizes[t % s.sizes.size()]}};
  if (s.kind == ShardInfo::HeadRep)
    return {{t / s.rep * (width / s.heads), width / s.heads}};
  return {{t * (width / T), width / T}};
}

// The sum of a value over the tensor-parallel chips of each group, on each of them.
SmallVector<TV, 0> Lowering::addAcrossTp(ArrayRef<TV> shards, const ShardInfo &info, ArrayRef<int64_t> chips) {
  int64_t T = std::max<int64_t>(1, info.tp), Ep = std::max<int64_t>(1, info.ep), Cp = std::max<int64_t>(1, info.cp);
  SmallVector<TV, 0> result(shards.begin(), shards.end());
  for (int64_t first = 0; first < int64_t(chips.size()); first += T) {
    MeshCoords at = coordsOf(first, Ep, Cp, T);
    SmallVector<Value> sent;
    for (int64_t t = 0; t < T; ++t)
      for (const auto &row : shards[first + t].v) sent.append(row.begin(), row.end());
    auto sum = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(sent.size(), vt(false)), sent,
        b.getDenseI64ArrayAttr(extractSubgroup(chips, Ep, Cp, T, at.d, at.e, at.c, 0, true, false, false, false)),
        b.getStringAttr("add"), b.getStringAttr("balanced"), b.getStringAttr("auto"));
    size_t next = 0;
    for (int64_t t = 0; t < T; ++t)
      for (auto &row : result[first + t].v)
        for (Value &value : row) value = sum.getResult(next++);
  }
  return result;
}

// All `width` lanes of a value whose lanes tensor parallelism splits as `info` says, on every chip.
FailureOr<SmallVector<TV, 0>> Lowering::gatherLanes(Operation *op, ArrayRef<TV> shards, const ShardInfo &info,
                                                    int64_t width, ArrayRef<int64_t> chips, int64_t stageId) {
  int64_t T = std::max<int64_t>(1, info.tp), Ep = std::max<int64_t>(1, info.ep), Cp = std::max<int64_t>(1, info.cp),
          Dp = std::max<int64_t>(1, info.dp);
  if (int64_t(chips.size()) != Dp * Ep * Cp * T)
    return op->emitOpError("gather of split lanes needs a chip for each mesh coordinate"), failure();
  // Chips that repeat lanes of an earlier one send nothing new.
  SmallVector<LanePiece> pieces;
  int64_t covered = 0, most = 0;
  for (int64_t t = 0; t < T; ++t) {
    int64_t at = 0;
    for (auto [first, size] : laneWindows(info, t, width)) {
      if (llvm::none_of(pieces, [&](const LanePiece &p) { return p.to == first; })) {
        pieces.push_back({t, at, first, size});
        covered += size;
      }
      at += size;
    }
    most = std::max(most, chunks(at));
  }
  if (covered != width)
    return op->emitOpError("split lanes do not cover the value"), failure();
  SmallVector<TV, 0> result(shards.size());
  for (int64_t d = 0; d < Dp; ++d)
    for (int64_t e = 0; e < Ep; ++e)
      for (int64_t c = 0; c < Cp; ++c) {
        SmallVector<int64_t> group = extractSubgroup(chips, Ep, Cp, T, d, e, c, 0, true, false, false, false);
        int64_t lead = shards[index4D(d, e, c, 0, Ep, Cp, T)].lead();
        SmallVector<Value> sent;
        for (int64_t t = 0; t < T; ++t) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
          for (int64_t r = 0; r < lead; ++r)
            for (int64_t j = 0; j < most; ++j)
              sent.push_back(j < int64_t(shards[g].v[r].size()) ? to32(shards[g].v[r][j]) : splat(0.0));
        }
        int64_t total = int64_t(sent.size());
        auto all = tspc::part::AllGatherOp::create(b, loc, SmallVector<Type>(T * total, vt(false)), sent,
                                                    b.getDenseI64ArrayAttr(group), DenseI64ArrayAttr(), StringAttr());
        for (int64_t t = 0; t < T; ++t) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
          SmallVector<TV, 0> parts(T);
          for (int64_t from = 0; from < T; ++from) {
            parts[from] = laneTV({lead, most * vectorWidth()}, {}, true);
            for (int64_t r = 0; r < lead; ++r) {
              SmallVector<Value> row;
              for (int64_t j = 0; j < most; ++j)
                row.push_back(all.getResult(t * total + (from * lead + r) * most + j));
              parts[from].v.push_back(std::move(row));
            }
          }
          Shape shape = shards[g].shape;
          if (shape.empty()) shape = {width};
          shape.back() = width;
          result[g] = placeLanes(parts, pieces, shape);
        }
      }
  return result;
}

FailureOr<TV> Lowering::concatTV(shlo::ConcatenateOp cc, SmallVector<TV, 4> inputs, ArrayRef<Shape> inFulls, Shape out) {
  int64_t dim = cc.getDimension();
  int lane = int(core(out).size()) - 1;
  if (dim > lane) {
    // Trailing unit dimension stripped by core(out); single input normalized to Lanes if resident/pool.
    if (inputs[0].kind == TV::Res || inputs[0].kind == TV::Pool)
      return asLanes(cc, inputs[0]);
    return inputs[0];
  }
  if (dim < lane) {
    int64_t outer = prod(ArrayRef<int64_t>(out).take_front(dim));
    TV res = laneTV(out, {}, true);
    SmallVector<TV, 4> parts;
    for (const TV &tv : inputs) {
      auto l = asLanes(cc, tv);
      if (failed(l))
        return failure();
      parts.push_back(*l);
    }
    for (int64_t o = 0; o < outer; ++o)
      for (size_t p = 0; p < parts.size(); ++p) {
        int64_t per = parts[p].lead() / outer;
        for (int64_t i = 0; i < per; ++i)
          res.v.push_back(parts[p].v[o * per + i]);
        res.clean &= parts[p].clean;
      }
    return res;
  }
  TV res = laneTV(out, {}, true);
  int64_t n = res.n();
  SmallVector<TV, 4> parts;
  SmallVector<int64_t> offs;
  SmallVector<bool> unitDropped;
  int64_t off = 0;
  for (size_t idx = 0; idx < inputs.size(); ++idx) {
    // core() strips trailing 1s (so a [..., 1] operand concatenated along `dim` has core rank <= dim).
    bool dropped = int64_t(inputs[idx].shape.size()) <= dim;
    unitDropped.push_back(dropped);
    if (dropped && inputs[idx].kind != TV::Res && inputs[idx].kind != TV::Pool) {
      parts.push_back(inputs[idx]);
    } else {
      auto l = asLanes(cc, inputs[idx]);
      if (failed(l))
        return failure();
      parts.push_back(*l);
    }
    offs.push_back(off);
    off += inFulls[idx][dim];
  }
  for (int64_t i = 0; i < res.lead(); ++i) {
    SmallVector<Value> row(chunks(n));
    for (size_t p = 0; p < parts.size(); ++p) {
      if (unitDropped[p]) {
        Value sv = scalarOf(parts[p], i);
        int64_t dst = offs[p], dj = dst / vectorWidth(), dl = dst % vectorWidth();
        Value pc = arith::SelectOp::create(b, loc, rangeMask(dl, dl + 1), sv, zeroLike(sv));
        row[dj] = row[dj] ? (Value)arith::SelectOp::create(b, loc, rangeMask(dl, dl + 1), pc, row[dj]) : pc;
        continue;
      }
      int64_t pn = parts[p].n();
      for (int64_t f = 0; f < pn;) {
        int64_t sj = f / vectorWidth(), sl = f % vectorWidth(), dst = offs[p] + f, dj = dst / vectorWidth(), dl = dst % vectorWidth();
        int64_t len = std::min({pn - f, vectorWidth() - sl, vectorWidth() - dl});
        Value pc = piece(parts[p].v[i][sj], sl, sl + len, dl);
        row[dj] = row[dj] ? (Value)arith::SelectOp::create(b, loc, rangeMask(dl, dl + len), pc, row[dj]) : pc;
        f += len;
      }
    }
    for (auto &v : row)
      if (!v)
        v = splat(0.0);
    res.v.push_back(row);
  }
  return res;
}

FailureOr<TV> Lowering::ropeTV(shlo::CompositeOp op, const TV &xIn, const TV &cIn, const TV &sIn, Shape xs) {
  int64_t D = xs.back(), rd = D;
  if (auto a = op.getCompositeAttributes().getAs<IntegerAttr>("rotary"))
    rd = a.getInt();
  auto xl = asLanes(op, xIn), cl = asLanes(op, cIn), sl = asLanes(op, sIn);
  if (failed(xl) || failed(cl) || failed(sl))
    return failure();
  if (rd > vectorWidth())
    return op.emitOpError("rope over rotary width wider than VL"), failure();
  TV out = *xl;
  int64_t d0 = chunkLen(D, 0);
  for (int64_t i = 0; i < xl->lead(); ++i) {
    Value v = xl->v[i][0];
    Value sw = add(piece(v, rd / 2, rd, 0), piece(v, 0, rd / 2, rd / 2));
    if (rd < d0)
      sw = add(sw, piece(v, rd, d0, rd));
    out.v[i][0] = add(arith::MulFOp::create(b, loc, v, cl->v[i][0]), arith::MulFOp::create(b, loc, sw, sl->v[i][0]));
    for (int64_t c = 1; c < chunks(D); ++c) {
      Value vc = xl->v[i][c];
      out.v[i][c] = add(arith::MulFOp::create(b, loc, vc, cl->v[i][c]),
                        arith::MulFOp::create(b, loc, vc, sl->v[i][c]));
    }
  }
  return out;
}

FailureOr<TV> Lowering::ropeInterleavedTV(shlo::CompositeOp op, const TV &xIn, const TV &cIn, const TV &sIn, Shape xs) {
  int64_t D = xs.back(), rd = D;
  if (auto a = op.getCompositeAttributes().getAs<IntegerAttr>("rotary"))
    rd = a.getInt();
  if (rd <= 0 || rd > D || (D % 2) != 0 || (rd % 2) != 0)
    return op.emitOpError("rope_interleaved expects even positive rotary width <= D"), failure();
  auto xl = asLanes(op, xIn), cl = asLanes(op, cIn), sl = asLanes(op, sIn);
  if (failed(xl) || failed(cl) || failed(sl))
    return failure();
  int64_t rotStart = D - rd;
  SmallVector<SmallVector<int32_t>> permMaps(chunks(D));
  SmallVector<bool> needPerm(chunks(D), false);
  for (int64_t c = 0; c < chunks(D); ++c) {
    int64_t cStart = c * vectorWidth(), cEnd = cStart + chunkLen(D, c);
    int64_t ovLo = std::max(cStart, rotStart), ovHi = std::min(cEnd, D);
    if (ovLo < ovHi) {
      needPerm[c] = true;
      permMaps[c].assign(vectorWidth(), int32_t(vectorWidth()));
      for (int64_t l = 0; l < cEnd - cStart; ++l) {
        int64_t g = cStart + l;
        permMaps[c][l] = (rotStart <= g && g < D) ? int32_t(l ^ 1) : int32_t(l);
      }
    }
  }
  TV out = *xl;
  for (int64_t i = 0; i < xl->lead(); ++i)
    for (int64_t c = 0; c < chunks(D); ++c) {
      Value v = to32(xl->v[i][c]);
      Value sw = needPerm[c] ? (Value)tile::PermuteOp::create(b, loc, vt(false), v, b.getDenseI32ArrayAttr(permMaps[c]))
                             : v;
      out.v[i][c] = add(arith::MulFOp::create(b, loc, v, to32(cl->v[i][c])),
                        arith::MulFOp::create(b, loc, sw, to32(sl->v[i][c])));
    }
  out.clean = xl->clean && cl->clean;
  return out;
}

SmallVector<SmallVector<Value>> Lowering::moeExpertOut(ArrayRef<SmallVector<Value>> x16, ArrayRef<Value> wt,
                                                      int64_t Rrows, int64_t Hin, int64_t Hout, const TV &w1,
                                                      const TV &w3, const TV &w2e, StringRef act, double actP0,
                                                      double actP1, bool preScale) {
  int64_t I = w1.rows, iChunks = chunks(I), oChunks = chunks(Hout);
  Value one = splat(1.0);
  TV g = linearWithX16(x16, {Rrows, Hin}, w1);
  TV u = linearWithX16(x16, {Rrows, Hin}, w3);
  SmallVector<SmallVector<Value>> h16(Rrows);
  for (int64_t r = 0; r < Rrows; ++r)
    for (int64_t j = 0; j < iChunks; ++j) {
      Value gv = to32(g.v[r][j]), uv = to32(u.v[r][j]), hv;
      if (act == "silu") {
        if (actP0 > 0.0) {
          Value lim = splat(actP0), nlim = splat(-actP0);
          gv = arith::MinNumFOp::create(b, loc, gv, lim);
          uv = arith::MinNumFOp::create(b, loc, arith::MaxNumFOp::create(b, loc, uv, nlim), lim);
        }
        Value ex = math::ExpOp::create(b, loc, arith::NegFOp::create(b, loc, gv));
        Value denom = add(one, ex);
        Value sig = math::RsqrtOp::create(b, loc, arith::MulFOp::create(b, loc, denom, denom));
        hv = arith::MulFOp::create(b, loc, arith::MulFOp::create(b, loc, gv, sig), uv);
      } else {
        Value a0 = arith::MulFOp::create(
            b, loc, splat(actP0), math::TanhOp::create(b, loc, arith::MulFOp::create(b, loc, gv, splat(1.0 / actP0))));
        Value ex = math::ExpOp::create(b, loc, arith::NegFOp::create(b, loc, gv));
        Value denom = add(one, ex);
        Value sig = math::RsqrtOp::create(b, loc, arith::MulFOp::create(b, loc, denom, denom));
        Value a = arith::MulFOp::create(b, loc, a0, sig);
        if (actP1 > 0.0)
          uv = arith::MulFOp::create(
              b, loc, splat(actP1), math::TanhOp::create(b, loc, arith::MulFOp::create(b, loc, uv, splat(1.0 / actP1))));
        hv = arith::MulFOp::create(b, loc, a, uv);
      }
      if (preScale)
        hv = arith::MulFOp::create(b, loc, hv, wt[r]);
      h16[r].push_back(w2e.fp8 ? toE4M3(hv) : to16(hv));
    }
  TV ye = linearWithX16(h16, {Rrows, I}, w2e);
  SmallVector<SmallVector<Value>> cur(Rrows, SmallVector<Value>(oChunks));
  for (int64_t r = 0; r < Rrows; ++r)
    for (int64_t oj = 0; oj < oChunks; ++oj) {
      Value yv = to32(ye.v[r][oj]);
      cur[r][oj] = preScale ? yv : (Value)arith::MulFOp::create(b, loc, yv, wt[r]);
    }
  return cur;
}

static LogicalResult parseMoeAttrs(shlo::CompositeOp op, const TV &w13In, const TV &w2In, Shape xs, Shape wtsShape,
                                   StringRef &act, double &actP0, double &actP1, bool &preScale) {
  if (w13In.kind != TV::Res || w2In.kind != TV::Res)
    return op.emitOpError("moe_ffn requires resident w13 and w2"), failure();
  int64_t Hin = xs[1], E = wtsShape[1], I = w2In.cols;
  if (w13In.experts != E || w2In.experts != E || w13In.rows != 2 * I || w13In.cols != Hin)
    return op.emitOpError("moe_ffn shape mismatch between w13, w2, x, and weights"), failure();
  act = "silu";
  if (auto a = op.getCompositeAttributes().getAs<StringAttr>("act"))
    act = a.getValue();
  actP0 = 0.0;
  actP1 = 0.0;
  if (auto a = op.getCompositeAttributes().getAs<FloatAttr>("act_p0"))
    actP0 = a.getValueAsDouble();
  if (auto a = op.getCompositeAttributes().getAs<FloatAttr>("act_p1"))
    actP1 = a.getValueAsDouble();
  preScale = false;
  if (auto a = op.getCompositeAttributes().getAs<BoolAttr>("pre_scale"))
    preScale = a.getValue();
  if (act != "silu" && act != "situ")
    return op.emitOpError("unsupported moe_ffn activation: ") << act, failure();
  if (act == "situ" && actP0 == 0.0)
    return op.emitOpError("moe_ffn situ requires nonzero act_p0"), failure();
  return success();
}

FailureOr<TV> Lowering::moeFfnTV(shlo::CompositeOp op, const TV &xIn, const TV &wtsIn, const TV &w13In, const TV &w2In,
                                   Shape xs, Shape wtsShape) {
  StringRef act;
  double actP0 = 0.0, actP1 = 0.0;
  bool preScale = false;
  if (failed(parseMoeAttrs(op, w13In, w2In, xs, wtsShape, act, actP0, actP1, preScale)))
    return failure();
  int64_t Rrows = xs[0], Hin = xs[1], E = wtsShape[1], Hout = w2In.rows, I = w2In.cols;
  int64_t oChunks = chunks(Hout);

  auto xL0 = asLanes(op, xIn), wtsL0 = asLanes(op, wtsIn);
  if (failed(xL0) || failed(wtsL0))
    return failure();
  TV xL = *xL0, wtsL = *wtsL0;
  cleanTV(xL);
  SmallVector<SmallVector<Value>> x16(Rrows);
  for (int64_t r = 0; r < Rrows; ++r)
    for (Value v : xL.v[r])
      x16[r].push_back(w13In.fp8 ? toE4M3(v) : to16(v));

  auto pushCarry = [&](SmallVector<SmallVector<SmallVector<Value>>> &carry, SmallVector<SmallVector<Value>> cur) {
    size_t lvl = 0;
    while (true) {
      if (lvl == carry.size())
        carry.emplace_back();
      if (carry[lvl].empty()) {
        carry[lvl] = std::move(cur);
        break;
      }
      for (int64_t r = 0; r < Rrows; ++r)
        for (int64_t oj = 0; oj < oChunks; ++oj)
          cur[r][oj] = add(carry[lvl][r][oj], cur[r][oj]);
      carry[lvl].clear();
      ++lvl;
    }
  };

  // Streaming binary-carry balanced tree accumulator (holds at most ceil(log2(E)) + 1 live terms)
  SmallVector<SmallVector<SmallVector<Value>>> carry;
  for (int64_t e = 0; e < E; ++e) {
    SmallVector<Value> wt(Rrows);
    for (int64_t r = 0; r < Rrows; ++r)
      wt[r] = scalarOf(wtsL, r * E + e);
    TV w1 = w13In, w3 = w13In, w2e = w2In;
    w1.experts = w3.experts = w2e.experts = 1;
    w1.row0 = e * 2 * I;
    w1.rows = I;
    w1.shape = {I, Hin};
    w3.row0 = e * 2 * I + I;
    w3.rows = I;
    w3.shape = {I, Hin};
    w2e.row0 = e * Hout;
    w2e.rows = Hout;
    w2e.shape = {Hout, I};
    pushCarry(carry, moeExpertOut(x16, wt, Rrows, Hin, Hout, w1, w3, w2e, act, actP0, actP1, preScale));
  }
  SmallVector<SmallVector<Value>> total;
  for (size_t lvl = 0; lvl < carry.size(); ++lvl) {
    if (carry[lvl].empty())
      continue;
    if (total.empty()) {
      total = std::move(carry[lvl]);
    } else {
      for (int64_t r = 0; r < Rrows; ++r)
        for (int64_t oj = 0; oj < oChunks; ++oj)
          total[r][oj] = add(carry[lvl][r][oj], total[r][oj]);
    }
  }
  return laneTV({Rrows, Hout}, std::move(total), true);
}

FailureOr<ShardedTV> Lowering::moeFfnSharded(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId,
                                             StringRef mesh, int64_t dpSize, int64_t epSize, int64_t cpSize,
                                             int64_t tpSize, bool dpAttn, const ShardedTV &xStv,
                                             const ShardedTV &wtsStv, const TV &w13Base, const TV &w2Base, Shape xs,
                                             Shape wtsShape) {
  StringRef act;
  double actP0 = 0.0, actP1 = 0.0;
  bool preScale = false;
  if (failed(parseMoeAttrs(op, w13Base, w2Base, xs, wtsShape, act, actP0, actP1, preScale)))
    return failure();
  int64_t Rfull = xs[0], Hin = xs[1], E = wtsShape[1], Hout = w2Base.rows, I = w2Base.cols;
  int64_t Dp = std::max<int64_t>(1, dpSize);
  int64_t Ep = std::max<int64_t>(1, epSize);
  int64_t Cp = std::max<int64_t>(1, cpSize);
  int64_t T = std::max<int64_t>(1, tpSize);
  int64_t EpEff = (dpAttn && Dp > 1) ? (Dp * Ep) : Ep;
  if (E % EpEff != 0 || I % T != 0)
    return op.emitOpError("moe_ffn dimensions not divisible by (ep, tp)"), failure();

  int64_t P = int64_t(chips.size());
  bool isPrefillCp = xStv.info.prefillCp && Cp > 1 && xStv.info.cpDim == 0;
  int64_t rowPar = isPrefillCp ? Cp : Dp;
  bool rowShardedX = (Dp > 1 && xStv.info.dpDim == 0) || isPrefillCp;
  int64_t Rloc = (rowPar > 1) ? (Rfull / rowPar) : Rfull;
  int64_t E_loc = E / EpEff, oChunks = chunks(Hout), xChunks = chunks(Hin), wChunks = chunks(E);
  int64_t effM = (canonicalTp > 1 && I % canonicalTp == 0 && canonicalTp >= T && canonicalTp % T == 0) ? canonicalTp : T;
  int64_t L = effM / T, leafI = I / effM;

  // If DP-attention + EP-MoE (dpAttn && Dp > 1), AllGather local Rloc activations & router weights across dp first.
  SmallVector<TV, 0> fullXByChip(P), fullWtsByChip(P);
  if (dpAttn && Dp > 1) {
    for (int64_t e = 0; e < Ep; ++e)
      for (int64_t c = 0; c < Cp; ++c)
        for (int64_t t = 0; t < T; ++t) {
          SmallVector<int64_t> dpChips = extractSubgroup(chips, Ep, Cp, T, 0, e, c, t, false, false, true, false);
          SmallVector<Value> agXIns, agWIns;
          int64_t vxPer = Rloc * xChunks, vwPer = Rloc * wChunks;
          agXIns.reserve(Dp * vxPer);
          agWIns.reserve(Dp * vwPer);
          for (int64_t d = 0; d < Dp; ++d) {
            int64_t g = index4D(d, e, c, t, Ep, Cp, T);
            ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
            TV xi = (xStv.hostReplicated || xStv.mesh != mesh) ? xStv.shards[0] : xStv.shards[g];
            TV wi = (wtsStv.hostReplicated || wtsStv.mesh != mesh) ? wtsStv.shards[0] : wtsStv.shards[g];
            auto xl = asLanes(op, xi), wl = asLanes(op, wi);
            if (failed(xl) || failed(wl))
              return failure();
            cleanTV(*xl);
            int64_t rOff = rowShardedX ? 0 : d * Rloc;
            for (int64_t rl = 0; rl < Rloc; ++rl) {
              for (int64_t j = 0; j < xChunks; ++j)
                agXIns.push_back(xl->v[rOff + rl][j]);
              for (int64_t j = 0; j < wChunks; ++j)
                agWIns.push_back(wl->v[rOff + rl][j]);
            }
          }
          int64_t totX = Dp * vxPer, totW = Dp * vwPer;
          auto agX = tspc::part::AllGatherOp::create(b, loc, SmallVector<Type>(Dp * totX, vt(false)), agXIns,
                                                      b.getDenseI64ArrayAttr(dpChips), DenseI64ArrayAttr(), StringAttr());
          auto agW = tspc::part::AllGatherOp::create(b, loc, SmallVector<Type>(Dp * totW, vt(false)), agWIns,
                                                      b.getDenseI64ArrayAttr(dpChips), DenseI64ArrayAttr(), StringAttr());
          for (int64_t d = 0; d < Dp; ++d) {
            int64_t g = index4D(d, e, c, t, Ep, Cp, T);
            SmallVector<SmallVector<Value>> xr(Rfull), wr(Rfull);
            for (int64_t r = 0; r < Rfull; ++r) {
              for (int64_t j = 0; j < xChunks; ++j)
                xr[r].push_back(agX.getResult(d * totX + r * xChunks + j));
              for (int64_t j = 0; j < wChunks; ++j)
                wr[r].push_back(agW.getResult(d * totW + r * wChunks + j));
            }
            fullXByChip[g] = laneTV({Rfull, Hin}, std::move(xr), true);
            fullWtsByChip[g] = laneTV({Rfull, E}, std::move(wr), true);
          }
        }
  }

  int64_t compRows = (dpAttn && Dp > 1) ? Rfull : Rloc;
  SmallVector<SmallVector<SmallVector<Value>>> chipChunks(P, SmallVector<SmallVector<Value>>(compRows));
  for (int64_t g = 0; g < P; ++g) {
    ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
    MeshCoords mc = coordsOf(g, Ep, Cp, T);
    int64_t eRankEff = (dpAttn && Dp > 1) ? (mc.d * Ep + mc.e) : mc.e;
    int64_t e0 = eRankEff * E_loc, i0 = mc.t * (I / T);
    TV xL, wtsL;
    if (dpAttn && Dp > 1) {
      xL = fullXByChip[g];
      wtsL = fullWtsByChip[g];
    } else {
      TV xIn = (xStv.hostReplicated || xStv.mesh != mesh) ? xStv.shards[0] : xStv.shards[g];
      TV wtsIn = (wtsStv.hostReplicated || wtsStv.mesh != mesh) ? wtsStv.shards[0] : wtsStv.shards[g];
      auto xL0 = asLanes(op, xIn), wtsL0 = asLanes(op, wtsIn);
      if (failed(xL0) || failed(wtsL0))
        return failure();
      xL = *xL0;
      wtsL = *wtsL0;
      if (rowPar > 1 && xL.lead() == Rfull) {
        int64_t rOff = (isPrefillCp ? mc.c : mc.d) * Rloc;
        SmallVector<SmallVector<Value>> xsSub(xL.v.begin() + rOff, xL.v.begin() + rOff + Rloc);
        SmallVector<SmallVector<Value>> wsSub(wtsL.v.begin() + rOff, wtsL.v.begin() + rOff + Rloc);
        xL = laneTV({Rloc, Hin}, std::move(xsSub), xL.clean);
        wtsL = laneTV({Rloc, E}, std::move(wsSub), wtsL.clean);
      }
      cleanTV(xL);
    }
    SmallVector<SmallVector<Value>> x16(compRows);
    for (int64_t r = 0; r < compRows; ++r)
      for (Value v : xL.v[r])
        x16[r].push_back(w13Base.fp8 ? toE4M3(v) : to16(v));

    SmallVector<SmallVector<SmallVector<SmallVector<Value>>>> carries(L);
    for (int64_t e = e0; e < e0 + E_loc; ++e) {
      SmallVector<Value> wt(compRows);
      for (int64_t r = 0; r < compRows; ++r)
        wt[r] = scalarOf(wtsL, r * E + e);
      for (int64_t l = 0; l < L; ++l) {
        int64_t li0 = i0 + l * leafI;
        TV w1 = w13Base, w3 = w13Base, w2e = w2Base;
        w1.experts = w3.experts = w2e.experts = 1;
        w1.row0 = w13Base.row0 + e * 2 * I + li0;
        w1.rows = leafI;
        w1.col0 = 0;
        w1.cols = Hin;
        w1.shape = {leafI, Hin};
        w3.row0 = w13Base.row0 + e * 2 * I + I + li0;
        w3.rows = leafI;
        w3.col0 = 0;
        w3.cols = Hin;
        w3.shape = {leafI, Hin};
        w2e.row0 = w2Base.row0 + e * Hout;
        w2e.rows = Hout;
        w2e.col0 = w2Base.col0 + li0;
        w2e.cols = leafI;
        w2e.shape = {Hout, leafI};
        SmallVector<SmallVector<Value>> cur = moeExpertOut(x16, wt, compRows, Hin, Hout, w1, w3, w2e, act, actP0, actP1, preScale);
        auto &carry = carries[l];
        size_t lvl = 0;
        while (true) {
          if (lvl == carry.size())
            carry.emplace_back();
          if (carry[lvl].empty()) {
            carry[lvl] = std::move(cur);
            break;
          }
          for (int64_t r = 0; r < compRows; ++r)
            for (int64_t oj = 0; oj < oChunks; ++oj)
              cur[r][oj] = add(carry[lvl][r][oj], cur[r][oj]);
          carry[lvl].clear();
          ++lvl;
        }
      }
    }

    SmallVector<SmallVector<SmallVector<Value>>> leafTotals(L);
    for (int64_t l = 0; l < L; ++l) {
      for (size_t lvl = 0; lvl < carries[l].size(); ++lvl) {
        if (carries[l][lvl].empty())
          continue;
        if (leafTotals[l].empty()) {
          leafTotals[l] = std::move(carries[l][lvl]);
        } else {
          for (int64_t r = 0; r < compRows; ++r)
            for (int64_t oj = 0; oj < oChunks; ++oj)
              leafTotals[l][r][oj] = add(carries[l][lvl][r][oj], leafTotals[l][r][oj]);
        }
      }
    }
    for (int64_t r = 0; r < compRows; ++r)
      for (int64_t oj = 0; oj < oChunks; ++oj) {
        SmallVector<Value> terms;
        terms.reserve(L);
        for (int64_t l = 0; l < L; ++l)
          terms.push_back(leafTotals[l][r][oj]);
        chipChunks[g][r].push_back(treeSum(std::move(terms)));
      }
  }

  ShardedTV res;
  res.mesh = mesh.str();
  res.chips.assign(chips.begin(), chips.end());
  if (P == 1) {
    res.shards.push_back(laneTV({Rfull, Hout}, std::move(chipChunks[0]), true));
    return res;
  }

  if (dpAttn && Dp > 1) {
    SmallVector<SmallVector<SmallVector<Value>>> rsChunks(P, SmallVector<SmallVector<Value>>(Rloc));
    int64_t vOut = Rfull * oChunks;
    for (int64_t e = 0; e < Ep; ++e)
      for (int64_t c = 0; c < Cp; ++c)
        for (int64_t t = 0; t < T; ++t) {
          SmallVector<int64_t> dpChips = extractSubgroup(chips, Ep, Cp, T, 0, e, c, t, false, false, true, false);
          SmallVector<Value> rsIns;
          rsIns.reserve(Dp * vOut);
          for (int64_t d = 0; d < Dp; ++d) {
            int64_t g = index4D(d, e, c, t, Ep, Cp, T);
            for (int64_t r = 0; r < Rfull; ++r)
              for (int64_t oj = 0; oj < oChunks; ++oj)
                rsIns.push_back(chipChunks[g][r][oj]);
          }
          auto rsOp = tspc::part::ReduceScatterOp::create(
              b, loc, SmallVector<Type>(vOut, vt(false)), rsIns, b.getDenseI64ArrayAttr(dpChips),
              b.getStringAttr("add"), b.getStringAttr("balanced"), DenseI64ArrayAttr(), b.getStringAttr("auto"));
          for (int64_t d = 0; d < Dp; ++d) {
            int64_t g = index4D(d, e, c, t, Ep, Cp, T);
            for (int64_t rl = 0; rl < Rloc; ++rl)
              for (int64_t oj = 0; oj < oChunks; ++oj)
                rsChunks[g][rl].push_back(rsOp.getResult((d * Rloc + rl) * oChunks + oj));
          }
        }
    res.shards.resize(P);
    if (Ep * T == 1) {
      for (int64_t g = 0; g < P; ++g)
        res.shards[g] = laneTV({Rloc, Hout}, std::move(rsChunks[g]), true);
      return res;
    }
    int64_t V = Rloc * oChunks;
    for (int64_t d = 0; d < Dp; ++d)
      for (int64_t c = 0; c < Cp; ++c) {
        SmallVector<int64_t> subChips = extractSubgroup(chips, Ep, Cp, T, d, 0, c, 0, true, false, false, true);
        int64_t subG = int64_t(subChips.size());
        SmallVector<Value> arIns;
        arIns.reserve(subG * V);
        for (int64_t e = 0; e < Ep; ++e)
          for (int64_t t = 0; t < T; ++t) {
            int64_t g = index4D(d, e, c, t, Ep, Cp, T);
            for (int64_t rl = 0; rl < Rloc; ++rl)
              for (int64_t oj = 0; oj < oChunks; ++oj)
                arIns.push_back(rsChunks[g][rl][oj]);
          }
        auto arOp = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(subG * V, vt(false)), arIns,
                                                    b.getDenseI64ArrayAttr(subChips), b.getStringAttr("add"),
                                                    b.getStringAttr("balanced"), b.getStringAttr("auto"));
        int64_t idx = 0;
        for (int64_t e = 0; e < Ep; ++e)
          for (int64_t t = 0; t < T; ++t) {
            int64_t g = index4D(d, e, c, t, Ep, Cp, T);
            SmallVector<SmallVector<Value>> rows(Rloc);
            for (int64_t rl = 0; rl < Rloc; ++rl)
              for (int64_t oj = 0; oj < oChunks; ++oj)
                rows[rl].push_back(arOp.getResult((idx * V) + rl * oChunks + oj));
            res.shards[g] = laneTV({Rloc, Hout}, std::move(rows), true);
            ++idx;
          }
      }
    return res;
  }

  // Pure DP (or prefill_cp with ep/tp) reduces only within (ep, tp) per (d, c).
  res.shards.resize(P);
  if (Ep * T == 1) {
    for (int64_t g = 0; g < P; ++g)
      res.shards[g] = laneTV({Rloc, Hout}, std::move(chipChunks[g]), true);
    return res;
  }
  if (Dp == 1 && Cp == 1) {
    int64_t V = Rloc * oChunks;
    SmallVector<Value> arIns;
    arIns.reserve(P * V);
    for (int64_t g = 0; g < P; ++g)
      for (int64_t r = 0; r < Rloc; ++r)
        for (int64_t oj = 0; oj < oChunks; ++oj)
          arIns.push_back(chipChunks[g][r][oj]);
    auto arOp = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(P * V, vt(false)), arIns,
                                                b.getDenseI64ArrayAttr(chips), b.getStringAttr("add"),
                                                b.getStringAttr("balanced"), b.getStringAttr("auto"));
    for (int64_t g = 0; g < P; ++g) {
      SmallVector<SmallVector<Value>> rows(Rloc);
      for (int64_t r = 0; r < Rloc; ++r)
        for (int64_t oj = 0; oj < oChunks; ++oj)
          rows[r].push_back(arOp.getResult(g * V + r * oChunks + oj));
      res.shards[g] = laneTV({Rloc, Hout}, std::move(rows), true);
    }
    return res;
  }
  int64_t V = Rloc * oChunks;
  for (int64_t d = 0; d < Dp; ++d)
    for (int64_t c = 0; c < Cp; ++c) {
      SmallVector<int64_t> subChips = extractSubgroup(chips, Ep, Cp, T, d, 0, c, 0, true, false, false, true);
      int64_t subG = int64_t(subChips.size());
      SmallVector<Value> arIns;
      arIns.reserve(subG * V);
      for (int64_t e = 0; e < Ep; ++e)
        for (int64_t t = 0; t < T; ++t) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          for (int64_t r = 0; r < Rloc; ++r)
            for (int64_t oj = 0; oj < oChunks; ++oj)
              arIns.push_back(chipChunks[g][r][oj]);
        }
      auto arOp = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(subG * V, vt(false)), arIns,
                                                  b.getDenseI64ArrayAttr(subChips), b.getStringAttr("add"),
                                                  b.getStringAttr("balanced"), b.getStringAttr("auto"));
      int64_t idx = 0;
      for (int64_t e = 0; e < Ep; ++e)
        for (int64_t t = 0; t < T; ++t) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          SmallVector<SmallVector<Value>> rows(Rloc);
          for (int64_t r = 0; r < Rloc; ++r)
            for (int64_t oj = 0; oj < oChunks; ++oj)
              rows[r].push_back(arOp.getResult(idx * V + r * oChunks + oj));
          res.shards[g] = laneTV({Rloc, Hout}, std::move(rows), true);
          ++idx;
        }
    }
  return res;
}

FailureOr<TV> Lowering::attnPoolSinkTV(shlo::CompositeOp op, const TV &qIn, ArrayRef<std::string> kSyms1,
                                       ArrayRef<std::string> vSyms1, int64_t S1, const TV &mask1In,
                                       ArrayRef<std::string> kSyms2, ArrayRef<std::string> vSyms2, int64_t S2,
                                       const TV &mask2In, const TV &sinkIn, int64_t Hloc, int64_t HkvLoc, int64_t D,
                                       int64_t Rloc) {
  int64_t Ruse = Rloc > 0 ? Rloc : R;
  if (S1 > vectorWidth() || S2 > vectorWidth())
    return op.emitOpError("attn_pool_sink covers pools of at most VL slots"), failure();
  if (Hloc % HkvLoc != 0)
    return op.emitOpError("query heads must be a multiple of KV heads"), failure();
  auto ql = asLanes(op, qIn);
  auto m1L = asLanes(op, mask1In);
  auto sinkL = asLanes(op, sinkIn);
  if (failed(ql) || failed(m1L) || failed(sinkL))
    return failure();
  TV m2L;
  bool dual = S2 > 0;
  if (dual) {
    auto r = asLanes(op, mask2In);
    if (failed(r))
      return failure();
    m2L = *r;
  }
  int64_t G = Hloc / HkvLoc;
  bool perKh1 = int64_t(kSyms1.size()) == HkvLoc;
  bool perKh2 = dual && int64_t(kSyms2.size()) == HkvLoc;
  if (!perKh1 && kSyms1.size() != 1)
    return op.emitOpError("attn_pool_sink expects 1 or Hkv pools"), failure();
  if (dual && !perKh2 && kSyms2.size() != 1)
    return op.emitOpError("dual_attn_pool_sink expects 1 or Hkv cpools"), failure();
  if (dual && perKh1 != perKh2)
    return op.emitOpError("dual_attn_pool_sink requires matching pool layout across wpool and cpool"), failure();

  Value ninf = splat(-INFINITY), floorM = splat(-1e30), scale = splat(1.0 / std::sqrt(double(D)));
  SmallVector<SmallVector<Value>> p1Of(Ruse), p2Of(Ruse);
  auto qVecsOf = [&](int64_t r, int64_t h) {
    SmallVector<Value> qh = ql->v[r * Hloc + h];
    if (!ql->clean) {
      int64_t lc = chunks(D) - 1, dn = chunkLen(D, lc);
      if (dn < vectorWidth())
        qh[lc] = arith::SelectOp::create(b, loc, rangeMask(0, dn), qh[lc], splat(0.0, isF16(qh[lc])));
    }
    return qh;
  };
  auto scorePool = [&](int64_t h, int64_t r, ArrayRef<std::string> kSyms, bool perKh, int64_t S, Value mask) -> Value {
    int64_t kh = h / G;
    auto ksym = FlatSymbolRefAttr::get(b.getContext(), kSyms[perKh ? kh : 0]);
    int64_t kd = perKh ? D : HkvLoc * D;
    SmallVector<Value> qhVecs = qVecsOf(r, h);
    SmallVector<std::pair<int64_t, Value>> parts;
    if (perKh) {
      for (int64_t c = 0; c < chunks(D); ++c)
        parts.push_back({c, qhVecs[c]});
    } else {
      SmallVector<Value> pl(chunks(kd));
      place(qhVecs, 0, D, kh * D, pl);
      for (int64_t c = 0; c < chunks(kd); ++c)
        if (pl[c])
          parts.push_back({c, pl[c]});
    }
    Value sv;
    for (auto [c, qh] : parts) {
      int64_t cols = chunkLen(kd, c);
      int64_t col0 = perKh ? 0 : std::max<int64_t>(0, kh * D - vectorWidth() * c);
      int64_t col1 = perKh ? cols : std::min<int64_t>(cols, (kh + 1) * D - vectorWidth() * c);
      Value part = scoreResidentPool(ksym, qh, S, vectorWidth() * c, cols, col0, col1);
      sv = sv ? add(sv, part) : part;
    }
    sv = arith::MulFOp::create(b, loc, sv, scale);
    Value sm = attentionScore(sv, mask);
    if (S < vectorWidth())
      sm = arith::SelectOp::create(b, loc, rangeMask(0, S), sm, ninf);
    return sm;
  };

  for (int64_t h = 0; h < Hloc; ++h) {
    Value sinkH = scalarOf(*sinkL, h);
    for (int64_t r = 0; r < Ruse; ++r) {
      Value sc1 = scorePool(h, r, kSyms1, perKh1, S1, m1L->v[r][0]);
      Value mx = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), sc1);
      Value sc2;
      if (dual) {
        sc2 = scorePool(h, r, kSyms2, perKh2, S2, m2L.v[r][0]);
        Value m2 = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), sc2);
        mx = arith::MaxNumFOp::create(b, loc, mx, m2);
      }
      mx = arith::MaxNumFOp::create(b, loc, arith::MaxNumFOp::create(b, loc, mx, sinkH), floorM);
      Value e1 = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, sc1, mx));
      if (S1 < vectorWidth())
        e1 = arith::SelectOp::create(b, loc, rangeMask(0, S1), e1, splat(0.0));
      Value den = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), e1);
      Value e2;
      if (dual) {
        e2 = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, sc2, mx));
        if (S2 < vectorWidth())
          e2 = arith::SelectOp::create(b, loc, rangeMask(0, S2), e2, splat(0.0));
        den = add(den, tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), e2));
      }
      den = add(den, math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, sinkH, mx)));
      Value inv = math::RsqrtOp::create(b, loc, arith::MulFOp::create(b, loc, den, den));
      p1Of[r].push_back(arith::MulFOp::create(b, loc, e1, inv)); // f32: elemSplat moves bits
      if (dual)
        p2Of[r].push_back(arith::MulFOp::create(b, loc, e2, inv));
    }
  }

  auto accumPoolV = [&](SmallVector<Value> &terms, StringRef sym, Value pVec, Value mask, int64_t S, int64_t d0, int64_t dn) {
    auto vsym = FlatSymbolRefAttr::get(b.getContext(), sym);
    for (int64_t s = 0; s < S; ++s) {
      Value ps = elemSplat(pVec, s);
      Value v = tile::LoadOp::create(b, loc, vt(true), vsym, b.getI64IntegerAttr(s), b.getI64IntegerAttr(d0),
                                     b.getI64IntegerAttr(dn));
      terms.push_back(arith::MulFOp::create(b, loc, ps, attentionValue(v, attentionLive(mask), s)));
    }
  };
  SmallVector<SmallVector<Value>> ctxV(Ruse * Hloc);
  for (int64_t r = 0; r < Ruse; ++r)
    for (int64_t h = 0; h < Hloc; ++h) {
      int64_t kh = h / G;
      if (perKh1) {
        for (int64_t c = 0; c < chunks(D); ++c) {
          int64_t dn = chunkLen(D, c), d0 = vectorWidth() * c;
          SmallVector<Value> terms;
          accumPoolV(terms, vSyms1[kh], p1Of[r][h], m1L->v[r][0], S1, d0, dn);
          if (dual)
            accumPoolV(terms, vSyms2[kh], p2Of[r][h], m2L.v[r][0], S2, d0, dn);
          ctxV[r * Hloc + h].push_back(treeSum(terms));
        }
      } else {
        int64_t kd = HkvLoc * D;
        SmallVector<Value> poolAcc(chunks(kd));
        int64_t loChunk = (kh * D) / vectorWidth(), hiChunk = ((kh + 1) * D - 1) / vectorWidth();
        for (int64_t cp = loChunk; cp <= hiChunk; ++cp) {
          int64_t dn = chunkLen(kd, cp), d0 = vectorWidth() * cp;
          SmallVector<Value> terms;
          accumPoolV(terms, vSyms1[0], p1Of[r][h], m1L->v[r][0], S1, d0, dn);
          if (dual)
            accumPoolV(terms, vSyms2[0], p2Of[r][h], m2L.v[r][0], S2, d0, dn);
          poolAcc[cp] = treeSum(terms);
        }
        SmallVector<Value> placed(chunks(D));
        place(poolAcc, kh * D, D, 0, placed);
        ctxV[r * Hloc + h] = filled(std::move(placed));
      }
    }
  return laneTV({Ruse, Hloc, D}, std::move(ctxV), true);
}

FailureOr<TV> Lowering::attentionPerKvHead(shlo::CompositeOp op, const TV &qIn, ArrayRef<std::string> kpSyms,
                                           ArrayRef<std::string> vpSyms, int64_t S, int64_t Hloc, int64_t HkvLoc,
                                           int64_t D, int64_t rOffset, int64_t Rloc) {
  int64_t Ruse = Rloc > 0 ? Rloc : R;
  if (S > vectorWidth())
    return op.emitOpError("attention covers pools of at most VL slots"), failure();
  if (HkvLoc <= 0)
    return op.emitOpError("attention requires HkvLoc > 0 (check KV pool resident tag)"), failure();
  if (Hloc % HkvLoc)
    return op.emitOpError("local query heads must be a multiple of local KV heads"), failure();
  auto ql = asLanes(op, qIn);
  if (failed(ql))
    return failure();
  int64_t Gloc = Hloc / HkvLoc;
  SmallVector<SmallVector<Value>> probsOf(Ruse);
  for (int64_t lh = 0; lh < Hloc; ++lh) {
    auto ksym = FlatSymbolRefAttr::get(b.getContext(), kpSyms[lh / Gloc]);
    for (int64_t r = 0; r < Ruse; ++r) {
      const SmallVector<Value> &qhVec = ql->v[r * Hloc + lh];
      Value sv;
      for (int64_t c = 0; c < chunks(D); ++c) {
        int64_t dn = chunkLen(D, c);
        Value qc = qhVec[c];
        if (dn < vectorWidth())
          qc = arith::SelectOp::create(b, loc, rangeMask(0, dn), qc, splat(0.0, isF16(qc)));
        Value part = scoreResidentPool(ksym, qc, S, vectorWidth() * c, dn, 0, dn);
        sv = sv ? (Value)arith::AddFOp::create(b, loc, sv, part) : part;
      }
      sv = arith::MulFOp::create(b, loc, sv, splat(1.0 / std::sqrt((double)D)));
      Value sm = attentionScore(sv, masks[rOffset + r], extraMask.empty() ? Value{} : extraMask[r]);
      Value m = tile::ReduceBcastOp::create(b, loc, sm.getType(), b.getStringAttr("maxx"), sm);
      Value e = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, sm, m));
      Value z = tile::ReduceBcastOp::create(b, loc, e.getType(), b.getStringAttr("add"), e);
      Value inv = math::RsqrtOp::create(b, loc, arith::MulFOp::create(b, loc, z, z));
      probsOf[r].push_back(arith::MulFOp::create(b, loc, e, inv)); // f32; the expansion below takes hi + lo
    }
  }
  SmallVector<SmallVector<Value>> ctxV(Ruse * Hloc);
  int64_t positions = window ? window * pageSize : S;
  for (int64_t r = 0; r < Ruse; ++r) {
    for (int64_t lh = 0; lh < Hloc; ++lh) {
      auto vsym = FlatSymbolRefAttr::get(b.getContext(), vpSyms[lh / Gloc]);
      for (int64_t c = 0; c < chunks(D); ++c) {
        int64_t dn = chunkLen(D, c), d0 = vectorWidth() * c;
        // the expansion matrices: every row the f16 high parts, then every row the f16 low parts, of the probabilities
        auto [high, low] = splitF16(probsOf[r][lh]);
        SmallVector<SmallVector<Value>> blocks;
        for (Value half : {high, low})
          for (int64_t ho = 0; half && ho < dn; ho += mxmBlockRows()) {
            SmallVector<Value> rows(std::min(dn, ho + mxmBlockRows()) - ho, half);
            blocks.push_back(std::move(rows));
          }
        int64_t perPart = (dn + mxmBlockRows() - 1) / mxmBlockRows();
        SmallVector<Value> terms;
        for (int64_t s = 0; s < positions; ++s) {
          Value onehot;
          if (window) {
            onehot = onehots[rOffset + r][s];
          } else {
            SmallVector<float> oh(vectorWidth(), 0.0f);
            oh[s] = 1.0f;
            onehot = constVec(oh, true, "oh" + std::to_string(s));
          }
          Value y;
          for (size_t bi = 0; bi < blocks.size(); ++bi) {
            Value part = tile::MatvecDynOp::create(b, loc, vt(false), blocks[bi], onehot);
            part = shiftBy(part, mxmBlockRows() * (int64_t(bi) % perPart));
            if (int64_t(bi) >= perPart)
              part = arith::MulFOp::create(b, loc, part, splat(1.0 / kSplitScale));
            y = y ? (Value)arith::AddFOp::create(b, loc, y, part) : part;
          }
          Value v = window
                        ? (Value)tile::LoadSlotOp::create(b, loc, vt(true), vsym, wslots[rOffset + r][s],
                                                          b.getI64IntegerAttr(d0), b.getI64IntegerAttr(dn))
                        : (Value)tile::LoadOp::create(b, loc, vt(true), vsym, b.getI64IntegerAttr(s),
                                                      b.getI64IntegerAttr(d0), b.getI64IntegerAttr(dn));
          terms.push_back(arith::MulFOp::create(b, loc, y, attentionValue(v,
              attentionLive(masks[rOffset + r], extraMask.empty() ? Value{} : extraMask[r]), s, window ? onehot : Value{})));
        }
        ctxV[r * Hloc + lh].push_back(treeSum(terms));
      }
    }
  }
  return laneTV({Ruse, Hloc, D}, std::move(ctxV), true);
}

FailureOr<ShardedTV> Lowering::attentionPerKvHeadCP(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId,
                                                  StringRef mesh, int64_t dpSize, int64_t epSize, int64_t cpSize,
                                                  int64_t tpSize, const ShardedTV &qStv, ArrayRef<TV> kpShards,
                                                  ArrayRef<TV> vpShards, const ShardedTV *extraMaskStv, int64_t totalS,
                                                  int64_t Rrows, int64_t Hglobal, int64_t HkvGlobal, int64_t D) {
  (void)HkvGlobal;
  int64_t P = int64_t(chips.size());
  int64_t Dp = std::max<int64_t>(1, dpSize), Ep = std::max<int64_t>(1, epSize),
          Cp = std::max<int64_t>(1, cpSize), T = std::max<int64_t>(1, tpSize);
  (void)Dp;
  int64_t Rloc = Rrows / Dp;
  Value ninf = splat(-INFINITY), zero = splat(0.0), floorM = splat(-1e30), minDen = splat(1e-30);
  Value scale = splat(1.0 / std::sqrt(double(D)));

  auto extractLaneWindow = [&](ArrayRef<Value> vecs, int64_t start, int64_t count) -> Value {
    if (count <= 0)
      return ninf;
    Value acc;
    for (int64_t f = 0; f < count;) {
      int64_t gpos = start + f, sj = gpos / vectorWidth(), sl = gpos % vectorWidth();
      int64_t len = std::min(count - f, vectorWidth() - sl);
      Value p = piece(to32(vecs[sj]), sl, sl + len, f);
      acc = acc ? add(acc, p) : p;
      f += len;
    }
    if (count < vectorWidth())
      acc = arith::SelectOp::create(b, loc, rangeMask(0, count), acc, ninf);
    return acc;
  };

  struct ChipLocalState {
    int64_t Hloc = 0;
    int64_t slotCount = 0;
    SmallVector<Value> live; // [Rloc], shared across heads
    SmallVector<SmallVector<Value>> sm;   // [Rloc][Hloc]
    SmallVector<SmallVector<Value>> mLoc; // [Rloc][Hloc]
  };
  SmallVector<ChipLocalState, 0> cls(P);
  SmallVector<TV, 0> qLanes(P);
  for (int64_t g = 0; g < P; ++g) {
    ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
    MeshCoords mc = coordsOf(g, Ep, Cp, T);
    auto [slotStart, slotCount] = cpSlotSpan(totalS, Cp, mc.c);
    TV qIn = (qStv.hostReplicated || qStv.mesh != mesh) ? qStv.shards[0] : qStv.shards[g];
    auto ql = asLanes(op, qIn);
    if (failed(ql))
      return failure();
    int64_t qRoff = (qIn.shape[0] == Rrows && Dp > 1) ? mc.d * Rloc : 0;
    int64_t Hloc = int64_t(ql->v.size()) / qIn.shape[0];
    if (qIn.shape[0] == Rrows && Dp > 1) {
      SmallVector<SmallVector<Value>> subQ(ql->v.begin() + qRoff * Hloc, ql->v.begin() + (qRoff + Rloc) * Hloc);
      qLanes[g] = laneTV({Rloc, Hloc, D}, std::move(subQ), ql->clean);
    } else {
      qLanes[g] = *ql;
    }
    int64_t HkvLoc = int64_t(kpShards[g].kvPools.size());
    if (HkvLoc <= 0 || Hloc <= 0 || Hloc % HkvLoc ||
        vpShards[g].kvPools.size() != kpShards[g].kvPools.size())
      return op.emitOpError("attention requires matching KV pool residents and divisible query heads"), failure();
    int64_t Gloc = Hloc / HkvLoc;
    cls[g].live.resize(Rloc);
    cls[g].Hloc = Hloc;
    cls[g].slotCount = slotCount;
    cls[g].sm.assign(Rloc, SmallVector<Value>(Hloc));
    cls[g].mLoc.assign(Rloc, SmallVector<Value>(Hloc));

    TV exL;
    bool hasExtra = (extraMaskStv != nullptr);
    int64_t exRoff = 0;
    if (hasExtra) {
      TV exIn = (extraMaskStv->hostReplicated || extraMaskStv->mesh != mesh) ? extraMaskStv->shards[0]
                                                                             : extraMaskStv->shards[g];
      auto el = asLanes(op, exIn);
      if (failed(el))
        return failure();
      exL = *el;
      if (exIn.shape[0] == Rrows && Dp > 1)
        exRoff = mc.d * Rloc;
    }

    for (int64_t lh = 0; lh < Hloc; ++lh) {
      auto ksym = FlatSymbolRefAttr::get(b.getContext(), kpShards[g].kvPools[lh / Gloc]);
      for (int64_t rl = 0; rl < Rloc; ++rl) {
        if (slotCount <= 0) {
          cls[g].sm[rl][lh] = ninf;
          cls[g].mLoc[rl][lh] = ninf;
          continue;
        }
        const SmallVector<Value> &qhVec = qLanes[g].v[rl * Hloc + lh];
        Value sv;
        for (int64_t c = 0; c < chunks(D); ++c) {
          int64_t dn = chunkLen(D, c);
          Value qc = qhVec[c];
          if (dn < vectorWidth())
            qc = arith::SelectOp::create(b, loc, rangeMask(0, dn), qc, splat(0.0, isF16(qc)));
          Value part = scoreResidentPool(ksym, qc, slotCount, vectorWidth() * c, dn, 0, dn);
          sv = sv ? add(sv, part) : part;
        }
        sv = arith::MulFOp::create(b, loc, sv, scale);
        Value mCp = cpMasks.at({totalS, Cp, mc.c, mc.d * Rloc + rl});
        Value exWin = hasExtra ? extractLaneWindow(exL.v[exRoff + rl], slotStart, slotCount) : Value{};
        cls[g].live[rl] = attentionLive(mCp, exWin);
        Value sm = attentionScore(sv, mCp, exWin);
        if (slotCount < vectorWidth())
          sm = arith::SelectOp::create(b, loc, rangeMask(0, slotCount), sm, ninf);
        cls[g].sm[rl][lh] = sm;
        cls[g].mLoc[rl][lh] = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), sm);
      }
    }
  }

  int64_t Hloc = cls[0].Hloc;
  int64_t dCh = chunks(D);
  SmallVector<SmallVector<SmallVector<Value>>> mGlob(P, SmallVector<SmallVector<Value>>(Rloc, SmallVector<Value>(Hloc)));
  for (int64_t d = 0; d < Dp; ++d)
    for (int64_t e = 0; e < Ep; ++e)
      for (int64_t t = 0; t < T; ++t) {
        SmallVector<int64_t> cpChips = extractSubgroup(chips, Ep, Cp, T, d, e, 0, t, false, true, false, false);
        int64_t Vm = Rloc * Hloc;
        SmallVector<Value> arIns;
        arIns.reserve(Cp * Vm);
        for (int64_t c = 0; c < Cp; ++c) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          for (int64_t rl = 0; rl < Rloc; ++rl)
            for (int64_t lh = 0; lh < Hloc; ++lh)
              arIns.push_back(cls[g].mLoc[rl][lh]);
        }
        auto mAr = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(Cp * Vm, vt(false)), arIns,
                                                   b.getDenseI64ArrayAttr(cpChips), b.getStringAttr("max"),
                                                   b.getStringAttr("balanced"), b.getStringAttr("auto"));
        for (int64_t c = 0; c < Cp; ++c) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
          for (int64_t rl = 0; rl < Rloc; ++rl)
            for (int64_t lh = 0; lh < Hloc; ++lh) {
              Value mg = mAr.getResult((c * Vm) + rl * Hloc + lh);
              // Only replace an empty shard's -inf maximum. Clamping a
              // finite additive mask (e.g. -1e35) changes a valid softmax.
              Value empty = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, mg, ninf);
              mGlob[g][rl][lh] = arith::SelectOp::create(b, loc, empty, floorM, mg);
            }
        }
      }

  SmallVector<SmallVector<SmallVector<Value>>> lLoc(P, SmallVector<SmallVector<Value>>(Rloc, SmallVector<Value>(Hloc)));
  SmallVector<SmallVector<SmallVector<SmallVector<Value>>>> oLoc(
      P, SmallVector<SmallVector<SmallVector<Value>>>(Rloc, SmallVector<SmallVector<Value>>(Hloc, SmallVector<Value>(dCh))));
  for (int64_t g = 0; g < P; ++g) {
    ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
    int64_t HkvLoc = int64_t(vpShards[g].kvPools.size());
    int64_t Gloc = Hloc / HkvLoc;
    int64_t sc = cls[g].slotCount;
    for (int64_t rl = 0; rl < Rloc; ++rl)
      for (int64_t lh = 0; lh < Hloc; ++lh) {
        if (sc <= 0) {
          lLoc[g][rl][lh] = zero;
          for (int64_t c = 0; c < dCh; ++c)
            oLoc[g][rl][lh][c] = zero;
          continue;
        }
        Value eVec = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, cls[g].sm[rl][lh], mGlob[g][rl][lh]));
        if (sc < vectorWidth())
          eVec = arith::SelectOp::create(b, loc, rangeMask(0, sc), eVec, zero);
        lLoc[g][rl][lh] = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), eVec);
        auto vsym = FlatSymbolRefAttr::get(b.getContext(), vpShards[g].kvPools[lh / Gloc]);
        for (int64_t c = 0; c < dCh; ++c) {
          int64_t dn = chunkLen(D, c), d0 = vectorWidth() * c;
          SmallVector<Value> terms;
          for (int64_t s = 0; s < sc; ++s) {
            Value ps = elemSplat(eVec, s);
            Value v = tile::LoadOp::create(b, loc, vt(true), vsym, b.getI64IntegerAttr(s), b.getI64IntegerAttr(d0),
                                           b.getI64IntegerAttr(dn));
            terms.push_back(arith::MulFOp::create(b, loc, ps, attentionValue(v, cls[g].live[rl], s)));
          }
          oLoc[g][rl][lh][c] = treeSum(terms);
        }
      }
  }

  ShardedTV res;
  res.mesh = mesh.str();
  res.chips.assign(chips.begin(), chips.end());
  res.shards.resize(P);
  int64_t Vsum = Rloc * Hloc * (1 + dCh);
  for (int64_t d = 0; d < Dp; ++d)
    for (int64_t e = 0; e < Ep; ++e)
      for (int64_t t = 0; t < T; ++t) {
        SmallVector<int64_t> cpChips = extractSubgroup(chips, Ep, Cp, T, d, e, 0, t, false, true, false, false);
        SmallVector<Value> arIns;
        arIns.reserve(Cp * Vsum);
        for (int64_t c = 0; c < Cp; ++c) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          for (int64_t rl = 0; rl < Rloc; ++rl)
            for (int64_t lh = 0; lh < Hloc; ++lh) {
              arIns.push_back(lLoc[g][rl][lh]);
              for (int64_t ch = 0; ch < dCh; ++ch)
                arIns.push_back(oLoc[g][rl][lh][ch]);
            }
        }
        auto sAr = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(Cp * Vsum, vt(false)), arIns,
                                                   b.getDenseI64ArrayAttr(cpChips), b.getStringAttr("add"),
                                                   b.getStringAttr("balanced"), b.getStringAttr("auto"));
        for (int64_t c = 0; c < Cp; ++c) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
          SmallVector<SmallVector<Value>> ctxV(Rloc * Hloc);
          int64_t base = c * Vsum;
          for (int64_t rl = 0; rl < Rloc; ++rl)
            for (int64_t lh = 0; lh < Hloc; ++lh) {
              int64_t off = base + (rl * Hloc + lh) * (1 + dCh);
              Value lGlob = arith::MaxNumFOp::create(b, loc, sAr.getResult(off), minDen);
              Value inv = math::RsqrtOp::create(b, loc, arith::MulFOp::create(b, loc, lGlob, lGlob));
              for (int64_t ch = 0; ch < dCh; ++ch)
                ctxV[rl * Hloc + lh].push_back(arith::MulFOp::create(b, loc, sAr.getResult(off + 1 + ch), inv));
            }
          res.shards[g] = laneTV({Rloc, Hloc, D}, std::move(ctxV), true);
        }
      }
  return res;
}

FailureOr<ShardedTV> Lowering::attnPoolSinkCP(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId,
                                              StringRef mesh, int64_t dpSize, int64_t epSize, int64_t cpSize,
                                              int64_t tpSize, const ShardedTV &qStv, ArrayRef<TV> kp1Shards,
                                              ArrayRef<TV> vp1Shards, const ShardedTV &m1Stv, int64_t S1,
                                              ArrayRef<TV> kp2Shards, ArrayRef<TV> vp2Shards,
                                              const ShardedTV *m2Stv, int64_t S2, const ShardedTV &sinkStv,
                                              int64_t Rrows, int64_t Hglobal, int64_t D) {
  (void)Hglobal;
  int64_t P = int64_t(chips.size());
  int64_t Dp = std::max<int64_t>(1, dpSize), Ep = std::max<int64_t>(1, epSize),
          Cp = std::max<int64_t>(1, cpSize), T = std::max<int64_t>(1, tpSize);
  (void)Dp;
  int64_t Rloc = Rrows / Dp;
  bool dual = S2 > 0;
  Value ninf = splat(-INFINITY), zero = splat(0.0), floorM = splat(-1e30), minDen = splat(1e-30);
  Value scale = splat(1.0 / std::sqrt(double(D)));

  auto extractLaneWindow = [&](ArrayRef<Value> vecs, int64_t start, int64_t count) -> Value {
    if (count <= 0)
      return ninf;
    Value acc;
    for (int64_t f = 0; f < count;) {
      int64_t gpos = start + f, sj = gpos / vectorWidth(), sl = gpos % vectorWidth();
      int64_t len = std::min(count - f, vectorWidth() - sl);
      Value p = piece(to32(vecs[sj]), sl, sl + len, f);
      acc = acc ? add(acc, p) : p;
      f += len;
    }
    if (count < vectorWidth())
      acc = arith::SelectOp::create(b, loc, rangeMask(0, count), acc, ninf);
    return acc;
  };

  struct ChipState {
    int64_t Hloc = 0, HkvLoc = 0, st1 = 0, sc1 = 0, st2 = 0, sc2 = 0;
    SmallVector<SmallVector<Value>> sm1, sm2, mLoc;
    SmallVector<Value> sinkH, live1, live2;
  };
  SmallVector<ChipState, 0> csVec(P);

  for (int64_t g = 0; g < P; ++g) {
    ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
    MeshCoords mc = coordsOf(g, Ep, Cp, T);
    auto [st1, sc1] = cpSlotSpan(S1, Cp, mc.c);
    auto [st2, sc2] = dual ? cpSlotSpan(S2, Cp, mc.c) : std::pair<int64_t, int64_t>{0, 0};
    TV qIn = (qStv.hostReplicated || qStv.mesh != mesh) ? qStv.shards[0] : qStv.shards[g];
    TV m1In = (m1Stv.hostReplicated || m1Stv.mesh != mesh) ? m1Stv.shards[0] : m1Stv.shards[g];
    TV sinkIn = (sinkStv.hostReplicated || sinkStv.mesh != mesh) ? sinkStv.shards[0] : sinkStv.shards[g];
    auto ql = asLanes(op, qIn), m1L = asLanes(op, m1In), sinkL = asLanes(op, sinkIn);
    if (failed(ql) || failed(m1L) || failed(sinkL))
      return failure();
    TV m2L;
    int64_t m2Roff = 0;
    if (dual) {
      TV m2In = (m2Stv->hostReplicated || m2Stv->mesh != mesh) ? m2Stv->shards[0] : m2Stv->shards[g];
      auto r = asLanes(op, m2In);
      if (failed(r))
        return failure();
      m2L = *r;
      if (m2In.shape[0] == Rrows && Dp > 1)
        m2Roff = mc.d * Rloc;
    }
    int64_t Hloc = int64_t(ql->v.size()) / qIn.shape[0];
    int64_t qRoff = (qIn.shape[0] == Rrows && Dp > 1) ? mc.d * Rloc : 0;
    int64_t m1Roff = (m1In.shape[0] == Rrows && Dp > 1) ? mc.d * Rloc : 0;
    int64_t HkvLoc = int64_t(kp1Shards[g].kvPools.size());
    if (HkvLoc <= 0 || Hloc <= 0 || Hloc % HkvLoc ||
        vp1Shards[g].kvPools.size() != kp1Shards[g].kvPools.size() ||
        (dual && (kp2Shards[g].kvPools.size() != kp1Shards[g].kvPools.size() ||
                  vp2Shards[g].kvPools.size() != kp1Shards[g].kvPools.size())))
      return op.emitOpError("attention requires matching KV pool residents and divisible query heads"), failure();
    int64_t G = Hloc / HkvLoc;
    bool perKh1 = (int64_t(kp1Shards[g].kvPools.size()) == HkvLoc);

    csVec[g].Hloc = Hloc;
    csVec[g].HkvLoc = HkvLoc;
    csVec[g].st1 = st1;
    csVec[g].sc1 = sc1;
    csVec[g].st2 = st2;
    csVec[g].sc2 = sc2;
    csVec[g].sm1.assign(Rloc, SmallVector<Value>(Hloc));
    csVec[g].sm2.assign(Rloc, SmallVector<Value>(Hloc));
    csVec[g].mLoc.assign(Rloc, SmallVector<Value>(Hloc));
    csVec[g].sinkH.resize(Hloc);
    csVec[g].live1.resize(Rloc);
    csVec[g].live2.resize(Rloc);

    auto scoreLocalPool = [&](int64_t lh, int64_t rl, const TV &pool, int64_t Sloc, Value maskVec) -> Value {
      if (Sloc <= 0)
        return ninf;
      int64_t kh = lh / G;
      auto ksym = FlatSymbolRefAttr::get(b.getContext(), pool.kvPools[perKh1 ? kh : 0]);
      int64_t kd = perKh1 ? D : HkvLoc * D;
      SmallVector<Value> qhVecs = ql->v[(qRoff + rl) * Hloc + lh];
      if (!ql->clean) {
        int64_t lc = chunks(D) - 1, dn = chunkLen(D, lc);
        if (dn < vectorWidth())
          qhVecs[lc] = arith::SelectOp::create(b, loc, rangeMask(0, dn), qhVecs[lc], splat(0.0, isF16(qhVecs[lc])));
      }
      SmallVector<std::pair<int64_t, Value>> parts;
      if (perKh1) {
        for (int64_t c = 0; c < chunks(D); ++c)
          parts.push_back({c, qhVecs[c]});
      } else {
        SmallVector<Value> pl(chunks(kd));
        place(qhVecs, 0, D, kh * D, pl);
        for (int64_t c = 0; c < chunks(kd); ++c)
          if (pl[c])
            parts.push_back({c, pl[c]});
      }
      Value sv;
      for (auto [c, qh] : parts) {
        int64_t cols = chunkLen(kd, c);
        int64_t col0 = perKh1 ? 0 : std::max<int64_t>(0, kh * D - vectorWidth() * c);
        int64_t col1 = perKh1 ? cols : std::min<int64_t>(cols, (kh + 1) * D - vectorWidth() * c);
        Value part = scoreResidentPool(ksym, qh, Sloc, vectorWidth() * c, cols, col0, col1);
        sv = sv ? add(sv, part) : part;
      }
      sv = arith::MulFOp::create(b, loc, sv, scale);
      Value sm = attentionScore(sv, maskVec);
      if (Sloc < vectorWidth())
        sm = arith::SelectOp::create(b, loc, rangeMask(0, Sloc), sm, ninf);
      return sm;
    };

    for (int64_t lh = 0; lh < Hloc; ++lh) {
      csVec[g].sinkH[lh] = scalarOf(*sinkL, lh);
      for (int64_t rl = 0; rl < Rloc; ++rl) {
        Value w1 = extractLaneWindow(m1L->v[m1Roff + rl], st1, sc1);
        csVec[g].live1[rl] = attentionLive(w1);
        Value s1v = scoreLocalPool(lh, rl, kp1Shards[g], sc1, w1);
        csVec[g].sm1[rl][lh] = s1v;
        Value mx = sc1 > 0 ? (Value)tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), s1v) : ninf;
        if (dual) {
          Value w2 = extractLaneWindow(m2L.v[m2Roff + rl], st2, sc2);
          csVec[g].live2[rl] = attentionLive(w2);
          Value s2v = scoreLocalPool(lh, rl, kp2Shards[g], sc2, w2);
          csVec[g].sm2[rl][lh] = s2v;
          if (sc2 > 0) {
            Value m2 = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), s2v);
            mx = arith::MaxNumFOp::create(b, loc, mx, m2);
          }
        }
        csVec[g].mLoc[rl][lh] = mx;
      }
    }
  }

  int64_t Hloc = csVec[0].Hloc;
  int64_t dCh = chunks(D);
  SmallVector<SmallVector<SmallVector<Value>>> mGlob(P, SmallVector<SmallVector<Value>>(Rloc, SmallVector<Value>(Hloc)));
  for (int64_t d = 0; d < Dp; ++d)
    for (int64_t e = 0; e < Ep; ++e)
      for (int64_t t = 0; t < T; ++t) {
        SmallVector<int64_t> cpChips = extractSubgroup(chips, Ep, Cp, T, d, e, 0, t, false, true, false, false);
        int64_t Vm = Rloc * Hloc;
        SmallVector<Value> arIns;
        arIns.reserve(Cp * Vm);
        for (int64_t c = 0; c < Cp; ++c) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          for (int64_t rl = 0; rl < Rloc; ++rl)
            for (int64_t lh = 0; lh < Hloc; ++lh)
              arIns.push_back(csVec[g].mLoc[rl][lh]);
        }
        auto mAr = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(Cp * Vm, vt(false)), arIns,
                                                   b.getDenseI64ArrayAttr(cpChips), b.getStringAttr("max"),
                                                   b.getStringAttr("balanced"), b.getStringAttr("auto"));
        for (int64_t c = 0; c < Cp; ++c) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
          for (int64_t rl = 0; rl < Rloc; ++rl)
            for (int64_t lh = 0; lh < Hloc; ++lh) {
              Value mg = mAr.getResult((c * Vm) + rl * Hloc + lh);
              mGlob[g][rl][lh] = arith::MaxNumFOp::create(
                  b, loc, arith::MaxNumFOp::create(b, loc, mg, csVec[g].sinkH[lh]), floorM);
            }
        }
      }

  SmallVector<SmallVector<SmallVector<Value>>> lLoc(P, SmallVector<SmallVector<Value>>(Rloc, SmallVector<Value>(Hloc)));
  SmallVector<SmallVector<SmallVector<SmallVector<Value>>>> oLoc(
      P, SmallVector<SmallVector<SmallVector<Value>>>(Rloc, SmallVector<SmallVector<Value>>(Hloc, SmallVector<Value>(dCh))));
  for (int64_t g = 0; g < P; ++g) {
    ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
    int64_t HkvLoc = csVec[g].HkvLoc, G = Hloc / HkvLoc;
    int64_t sc1 = csVec[g].sc1, sc2 = csVec[g].sc2;
    for (int64_t rl = 0; rl < Rloc; ++rl)
      for (int64_t lh = 0; lh < Hloc; ++lh) {
        Value mx = mGlob[g][rl][lh];
        Value den = zero;
        Value prob1, prob2; // f32 unnormalized probabilities
        if (sc1 > 0) {
          Value e1 = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, csVec[g].sm1[rl][lh], mx));
          if (sc1 < vectorWidth())
            e1 = arith::SelectOp::create(b, loc, rangeMask(0, sc1), e1, zero);
          den = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), e1);
          prob1 = e1; // f32: elemSplat moves the bits, the product is f32
        }
        if (dual && sc2 > 0) {
          Value e2 = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, csVec[g].sm2[rl][lh], mx));
          if (sc2 < vectorWidth())
            e2 = arith::SelectOp::create(b, loc, rangeMask(0, sc2), e2, zero);
          den = add(den, tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), e2));
          prob2 = e2;
        }
        lLoc[g][rl][lh] = den;
        int64_t kh = lh / G;
        auto vsym1 = FlatSymbolRefAttr::get(b.getContext(), vp1Shards[g].kvPools[kh]);
        for (int64_t ch = 0; ch < dCh; ++ch) {
          int64_t dn = chunkLen(D, ch), d0 = vectorWidth() * ch;
          SmallVector<Value> terms;
          for (int64_t s = 0; s < sc1; ++s) {
            Value ps = elemSplat(prob1, s);
            Value v = tile::LoadOp::create(b, loc, vt(true), vsym1, b.getI64IntegerAttr(s), b.getI64IntegerAttr(d0),
                                           b.getI64IntegerAttr(dn));
            terms.push_back(arith::MulFOp::create(b, loc, ps, attentionValue(v, csVec[g].live1[rl], s)));
          }
          if (dual && sc2 > 0) {
            auto vsym2 = FlatSymbolRefAttr::get(b.getContext(), vp2Shards[g].kvPools[kh]);
            for (int64_t s = 0; s < sc2; ++s) {
              Value ps = elemSplat(prob2, s);
              Value v = tile::LoadOp::create(b, loc, vt(true), vsym2, b.getI64IntegerAttr(s), b.getI64IntegerAttr(d0),
                                             b.getI64IntegerAttr(dn));
              terms.push_back(arith::MulFOp::create(b, loc, ps, attentionValue(v, csVec[g].live2[rl], s)));
            }
          }
          oLoc[g][rl][lh][ch] = terms.empty() ? zero : treeSum(terms);
        }
      }
  }

  ShardedTV res;
  res.mesh = mesh.str();
  res.chips.assign(chips.begin(), chips.end());
  res.shards.resize(P);
  int64_t Vsum = Rloc * Hloc * (1 + dCh);
  for (int64_t d = 0; d < Dp; ++d)
    for (int64_t e = 0; e < Ep; ++e)
      for (int64_t t = 0; t < T; ++t) {
        SmallVector<int64_t> cpChips = extractSubgroup(chips, Ep, Cp, T, d, e, 0, t, false, true, false, false);
        SmallVector<Value> arIns;
        arIns.reserve(Cp * Vsum);
        for (int64_t c = 0; c < Cp; ++c) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          for (int64_t rl = 0; rl < Rloc; ++rl)
            for (int64_t lh = 0; lh < Hloc; ++lh) {
              arIns.push_back(lLoc[g][rl][lh]);
              for (int64_t ch = 0; ch < dCh; ++ch)
                arIns.push_back(oLoc[g][rl][lh][ch]);
            }
        }
        auto sAr = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(Cp * Vsum, vt(false)), arIns,
                                                   b.getDenseI64ArrayAttr(cpChips), b.getStringAttr("add"),
                                                   b.getStringAttr("balanced"), b.getStringAttr("auto"));
        for (int64_t c = 0; c < Cp; ++c) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
          SmallVector<SmallVector<Value>> ctxV(Rloc * Hloc);
          int64_t base = c * Vsum;
          for (int64_t rl = 0; rl < Rloc; ++rl)
            for (int64_t lh = 0; lh < Hloc; ++lh) {
              int64_t off = base + (rl * Hloc + lh) * (1 + dCh);
              Value sinkExp = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, csVec[g].sinkH[lh], mGlob[g][rl][lh]));
              Value lGlob = arith::MaxNumFOp::create(b, loc, add(sAr.getResult(off), sinkExp), minDen);
              Value inv = math::RsqrtOp::create(b, loc, arith::MulFOp::create(b, loc, lGlob, lGlob));
              for (int64_t ch = 0; ch < dCh; ++ch)
                ctxV[rl * Hloc + lh].push_back(arith::MulFOp::create(b, loc, sAr.getResult(off + 1 + ch), inv));
            }
          res.shards[g] = laneTV({Rloc, Hloc, D}, std::move(ctxV), true);
        }
      }
  return res;
}

FailureOr<ShardedTV> Lowering::prefillRingCP(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId,
                                           StringRef mesh, int64_t dpSize, int64_t epSize, int64_t cpSize,
                                           int64_t tpSize, const ShardedTV &qStv, const PrefillKVPool &kInfo,
                                           const PrefillKVPool *vInfoOpt, bool sharedKV, int64_t Rrows,
                                           int64_t Hglobal, int64_t D) {
  (void)Hglobal;
  int64_t P = int64_t(chips.size());
  int64_t Dp = std::max<int64_t>(1, dpSize), Ep = std::max<int64_t>(1, epSize),
          Cp = std::max<int64_t>(1, cpSize), T = std::max<int64_t>(1, tpSize);
  (void)Dp;
  int64_t Rloc = kInfo.Rloc, dCh = chunks(D), HkvLoc = kInfo.HkvLoc;
  if (Rloc <= 0 || Rloc > vectorWidth())
    return op.emitOpError("prefill_cp ring chunk Rloc=") << Rloc << " exceeds VL=" << vectorWidth(), failure();
  Value ninf = splat(-INFINITY), zero = splat(0.0), floorM = splat(-1e30), minDen = splat(1e-30);
  Value scale = splat(1.0 / std::sqrt(double(D)));

  int64_t Hloc = int64_t(qStv.shards[0].v.size()) / qStv.shards[0].shape[0];
  if (HkvLoc <= 0 || Hloc <= 0 || Hloc % HkvLoc ||
      (!sharedKV && (!vInfoOpt || vInfoOpt->HkvLoc != HkvLoc || vInfoOpt->Rloc != Rloc ||
                     vInfoOpt->perChip.size() != kInfo.perChip.size())))
    return op.emitOpError("prefill attention requires matching KV residents and divisible query heads"), failure();
  int64_t Gloc = Hloc / HkvLoc;

  // Prepare Q_16, K_16, V_16 per chip and accumulators (mAcc, lAcc, oAcc).
  struct AccState {
    SmallVector<SmallVector<Value>> mAcc, lAcc;
    SmallVector<SmallVector<SmallVector<Value>>> oAcc;
  };
  SmallVector<TV, 0> qLanes(P);
  SmallVector<TV, 0> ringK(P), ringV(P);
  SmallVector<AccState, 0> acc(P);

  for (int64_t g = 0; g < P; ++g) {
    ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
    TV qIn = (qStv.hostReplicated || qStv.mesh != mesh) ? qStv.shards[0] : qStv.shards[g];
    auto ql = asLanes(op, qIn);
    if (failed(ql))
      return failure();
    qLanes[g] = *ql;
    Hloc = int64_t(qLanes[g].v.size()) / Rloc;
    ringK[g] = kInfo.perChip[g];
    ringV[g] = sharedKV ? kInfo.perChip[g] : vInfoOpt->perChip[g];
    acc[g].mAcc.assign(Rloc, SmallVector<Value>(Hloc));
    acc[g].lAcc.assign(Rloc, SmallVector<Value>(Hloc));
    acc[g].oAcc.assign(Rloc, SmallVector<SmallVector<Value>>(Hloc, SmallVector<Value>(dCh)));
  }

  for (int64_t step = 0; step < Cp; ++step) {
    SmallVector<TV, 0> curK(P), curV(P);
    if (step == 0) {
      curK = ringK;
      curV = ringV;
    } else {
      for (int64_t g = 0; g < P; ++g) {
        MeshCoords mc = coordsOf(g, Ep, Cp, T);
        int64_t prevG = index4D(mc.d, mc.e, (mc.c - 1 + Cp) % Cp, mc.t, Ep, Cp, T);
        curK[g] = ringK[prevG];
        curV[g] = sharedKV ? ringK[prevG] : ringV[prevG];
      }
    }

    for (int64_t g = 0; g < P; ++g) {
      ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
      MeshCoords mc = coordsOf(g, Ep, Cp, T);
      for (int64_t lh = 0; lh < Hloc; ++lh) {
        int64_t kh = lh / Gloc;
        for (int64_t rl = 0; rl < Rloc; ++rl) {
          Value sv;
          for (int64_t c = 0; c < dCh; ++c) {
            Value qc = qLanes[g].v[rl * Hloc + lh][c];
            int64_t dn = chunkLen(D, c);
            if (dn < vectorWidth())
              qc = arith::SelectOp::create(b, loc, rangeMask(0, dn), qc, splat(0.0, isF16(qc)));
            SmallVector<Value> kRows;
            kRows.reserve(Rloc);
            for (int64_t s = 0; s < Rloc; ++s)
              kRows.push_back(curK[g].v[s * HkvLoc + kh][c]);
            Value part = maskedFloatMatvecRows(kRows, qc, 0, dn);
            sv = sv ? add(sv, part) : part;
          }
          sv = arith::MulFOp::create(b, loc, sv, scale);
          Value rMask = ringMasks.at({Cp, Rloc, mc.c, step, rl});
          Value sm = attentionScore(sv, rMask);
          if (Rloc < vectorWidth())
            sm = arith::SelectOp::create(b, loc, rangeMask(0, Rloc), sm, ninf);
          Value mStep = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), sm);
          if (step == 0) {
            Value mCur = arith::MaxNumFOp::create(b, loc, mStep, floorM);
            Value eVec = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, sm, mCur));
            if (Rloc < vectorWidth())
              eVec = arith::SelectOp::create(b, loc, rangeMask(0, Rloc), eVec, zero);
            Value lCur = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), eVec);
                for (int64_t ch = 0; ch < dCh; ++ch) {
              SmallVector<Value> terms;
              for (int64_t s = 0; s < Rloc; ++s) {
                Value ps = elemSplat(eVec, s);
                Value vv = attentionValue(curV[g].v[s * HkvLoc + kh][ch], attentionLive(rMask), s);
                terms.push_back(arith::MulFOp::create(b, loc, ps, vv));
              }
              acc[g].oAcc[rl][lh][ch] = treeSum(terms);
            }
            acc[g].mAcc[rl][lh] = mCur;
            acc[g].lAcc[rl][lh] = lCur;
          } else {
            Value mNew = arith::MaxNumFOp::create(b, loc, acc[g].mAcc[rl][lh], mStep);
            Value alpha = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, acc[g].mAcc[rl][lh], mNew));
            Value eVec = math::ExpOp::create(b, loc, arith::SubFOp::create(b, loc, sm, mNew));
            if (Rloc < vectorWidth())
              eVec = arith::SelectOp::create(b, loc, rangeMask(0, Rloc), eVec, zero);
            Value lStep = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("add"), eVec);
            acc[g].lAcc[rl][lh] = add(arith::MulFOp::create(b, loc, acc[g].lAcc[rl][lh], alpha), lStep);
                for (int64_t ch = 0; ch < dCh; ++ch) {
              SmallVector<Value> terms;
              for (int64_t s = 0; s < Rloc; ++s) {
                Value ps = elemSplat(eVec, s);
                Value vv = attentionValue(curV[g].v[s * HkvLoc + kh][ch], attentionLive(rMask), s);
                terms.push_back(arith::MulFOp::create(b, loc, ps, vv));
              }
              Value oStep = treeSum(terms);
              acc[g].oAcc[rl][lh][ch] = add(arith::MulFOp::create(b, loc, acc[g].oAcc[rl][lh][ch], alpha), oStep);
            }
            acc[g].mAcc[rl][lh] = mNew;
          }
        }
      }
    }
    ringK = std::move(curK);
    ringV = std::move(curV);
  }

  ShardedTV res;
  res.mesh = mesh.str();
  res.chips.assign(chips.begin(), chips.end());
  res.shards.resize(P);
  for (int64_t g = 0; g < P; ++g) {
    ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
    SmallVector<SmallVector<Value>> ctxV(Rloc * Hloc);
    for (int64_t rl = 0; rl < Rloc; ++rl)
      for (int64_t lh = 0; lh < Hloc; ++lh) {
        Value denSafe = arith::MaxNumFOp::create(b, loc, acc[g].lAcc[rl][lh], minDen);
        Value inv = math::RsqrtOp::create(b, loc, arith::MulFOp::create(b, loc, denSafe, denSafe));
        for (int64_t ch = 0; ch < dCh; ++ch)
          ctxV[rl * Hloc + lh].push_back(arith::MulFOp::create(b, loc, acc[g].oAcc[rl][lh][ch], inv));
      }
    res.shards[g] = laneTV({Rloc, Hloc, D}, std::move(ctxV), true);
  }
  (void)Rrows;
  return res;
}

FailureOr<ShardedTV> Lowering::linearCanonical(shlo::DotGeneralOp op, ArrayRef<int64_t> chips, int64_t stageId,
                                               StringRef mesh, int64_t dpSize, int64_t epSize, int64_t cpSize,
                                               int64_t tpSize, const ShardedTV &lhsStv, const ShardedTV &rhsStv,
                                               int64_t Rloc) {
  int64_t P = int64_t(chips.size());
  int64_t Dp = std::max<int64_t>(1, dpSize), Ep = std::max<int64_t>(1, epSize),
          Cp = std::max<int64_t>(1, cpSize), T = std::max<int64_t>(1, tpSize);
  (void)Dp;
  int64_t Kloc = rhsStv.shards[0].cols, K = Kloc * T, N = rhsStv.shards[0].rows;
  bool isFp8 = rhsStv.shards[0].fp8;
  int64_t blockR = isFp8 ? int64_t(tspc::sched::geometry().Fp8BlockRows) : mxmBlockRows();
  int64_t effM = (canonicalTp > 1 && K % canonicalTp == 0 && canonicalTp >= T && canonicalTp % T == 0) ? canonicalTp : T;
  int64_t L = effM / T, leafK = K / effM;

  SmallVector<SmallVector<SmallVector<Value>>> chipChunks(P, SmallVector<SmallVector<Value>>(Rloc));
  for (int64_t g = 0; g < P; ++g) {
    ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
    int64_t tRank = g % T;
    const TV &W = rhsStv.shards[g];
    if (W.kind != TV::Res)
      return op.emitOpError("row-parallel dot_general rhs must be a resident weight"), failure();
    TV xIn = (lhsStv.hostReplicated || lhsStv.mesh != mesh) ? lhsStv.shards[0] : lhsStv.shards[g];
    int64_t inRows = xIn.shape.empty() ? Rloc : xIn.shape[0];
    if (inRows > Rloc) {
      MeshCoords mc = coordsOf(g, Ep, Cp, T);
      int64_t rOff = (lhsStv.info.prefillCp ? mc.c : mc.d) * Rloc;
      Shape rSt(xIn.shape.size(), 0), rLim(xIn.shape.begin(), xIn.shape.end()), rOut(xIn.shape.begin(), xIn.shape.end());
      rSt[0] = rOff;
      rLim[0] = rOff + Rloc;
      rOut[0] = Rloc;
      auto rSliced = slice(op, xIn, rSt, rLim, xIn.shape, rOut);
      if (failed(rSliced))
        return failure();
      xIn = *rSliced;
    }
    if (lhsStv.info.kind == ShardInfo::Replicated && T > 1) {
      auto sliced = slice(op, xIn, {0, tRank * Kloc}, {Rloc, (tRank + 1) * Kloc}, {Rloc, K}, {Rloc, Kloc});
      if (failed(sliced))
        return failure();
      xIn = *sliced;
    }
    if (xIn.shape != Shape{Rloc, Kloc})
      return op.emitOpError("a product that is split over its inner dimension needs an input of ")
                 << Kloc << " columns on each chip, and chip " << g << " has " << (xIn.shape.empty() ? 0 : xIn.shape.back()), failure();
    auto xg = asLanes(op, xIn);
    if (failed(xg))
      return failure();
    cleanTV(*xg);
    SmallVector<TV, 1> leaves;
    if (L == 1) {
      leaves.push_back(*xg);
    } else {
      for (int64_t l = 0; l < L; ++l) {
        auto sl = slice(op, *xg, {0, l * leafK}, {Rloc, (l + 1) * leafK}, {Rloc, Kloc}, {Rloc, leafK});
        if (failed(sl))
          return failure();
        leaves.push_back(*sl);
      }
    }
    SmallVector<SmallVector<SmallVector<Value>>> leaves16(L, SmallVector<SmallVector<Value>>(Rloc));
    for (int64_t l = 0; l < L; ++l)
      for (int64_t r = 0; r < Rloc; ++r)
        for (Value v : leaves[l].v[r])
          leaves16[l][r].push_back(roundedMxmValue(v, isFp8) ? (isFp8 ? toE4M3(v) : to16(v)) : to32(v));

    for (int64_t oj = 0; oj < chunks(N); ++oj) {
      int64_t on = chunkLen(N, oj);
      SmallVector<SmallVector<Value>> hoSums(Rloc);
      for (int64_t ho = 0; ho < on; ho += blockR) {
        for (int64_t r = 0; r < Rloc; ++r) {
          SmallVector<Value> leafAccs;
          for (int64_t l = 0; l < L; ++l) {
            int64_t colBase = W.col0 + l * leafK;
            SmallVector<Value> parts;
            for (int64_t k = 0; k < chunks(leafK); ++k)
              parts.push_back(residentMatvec(W, W.row0 + vectorWidth() * oj + ho, std::min(blockR, on - ho),
                                             colBase + vectorWidth() * k, chunkLen(leafK, k), leaves16[l][r][k]));
            leafAccs.push_back(treeSum(parts));
          }
          hoSums[r].push_back(treeSum(leafAccs));
        }
      }
      for (int64_t r = 0; r < Rloc; ++r) {
        Value y = hoSums[r][0];
        for (size_t h = 1; h < hoSums[r].size(); ++h) {
          int64_t offset = blockR * int64_t(h);
          y = arith::SelectOp::create(b, loc, rangeMask(offset, std::min(on, offset + blockR)),
                                     shiftBy(hoSums[r][h], offset), y);
        }
        chipChunks[g][r].push_back(y);
      }
    }
  }

  ShardedTV res;
  res.mesh = mesh.str();
  res.chips.assign(chips.begin(), chips.end());
  if (T == 1) {
    for (int64_t g = 0; g < P; ++g)
      res.shards.push_back(laneTV({Rloc, N}, std::move(chipChunks[g]), true));
    return res;
  }
  int64_t V = Rloc * chunks(N);
  res.shards.resize(P);
  for (int64_t d = 0; d < Dp; ++d)
    for (int64_t e = 0; e < Ep; ++e)
      for (int64_t c = 0; c < Cp; ++c) {
        SmallVector<int64_t> tpChips = extractSubgroup(chips, Ep, Cp, T, d, e, c, 0, true, false, false, false);
        SmallVector<Value> arIns;
        arIns.reserve(T * V);
        for (int64_t t = 0; t < T; ++t) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          for (int64_t r = 0; r < Rloc; ++r)
            for (int64_t oj = 0; oj < chunks(N); ++oj)
              arIns.push_back(chipChunks[g][r][oj]);
        }
        auto arOp = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(T * V, vt(false)), arIns,
                                                    b.getDenseI64ArrayAttr(tpChips), b.getStringAttr("add"),
                                                    b.getStringAttr("balanced"), b.getStringAttr("auto"));
        for (int64_t t = 0; t < T; ++t) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          SmallVector<SmallVector<Value>> rows(Rloc);
          for (int64_t r = 0; r < Rloc; ++r)
            for (int64_t oj = 0; oj < chunks(N); ++oj)
              rows[r].push_back(arOp.getResult(t * V + r * chunks(N) + oj));
          res.shards[g] = laneTV({Rloc, N}, std::move(rows), true);
        }
      }
  return res;
}

FailureOr<ShardedTV> Lowering::vocabArgmaxSharded(shlo::CompositeOp op, ArrayRef<int64_t> chips, int64_t stageId,
                                                  StringRef mesh, const ShardInfo &outInfo, const ShardedTV &logitsStv,
                                                  int64_t Rrows, int64_t V) {
  int64_t P = int64_t(chips.size());
  if (P == 1) {
    ChipScope cs(*this, multiChipMode ? chips[0] : -1, stageId);
    auto r = vocabArgmaxSingle(op, logitsStv.shards[0], {Rrows, V});
    if (failed(r))
      return failure();
    ShardedTV stv;
    stv.mesh = mesh.str();
    stv.chips.assign(chips.begin(), chips.end());
    stv.shards.push_back(*r);
    return stv;
  }
  int64_t Dp = std::max<int64_t>(1, outInfo.dp), Ep = std::max<int64_t>(1, outInfo.ep),
          Cp = std::max<int64_t>(1, outInfo.cp), T = std::max<int64_t>(1, outInfo.tp);
  bool rowShardedOut = (outInfo.dpDim == 0 && Dp > 1) || (outInfo.prefillCp && outInfo.cpDim == 0 && Cp > 1);
  int64_t rowPar = rowShardedOut ? (outInfo.prefillCp ? Cp : Dp) : 1;
  int64_t Rloc = Rrows / rowPar;

  Value ninf = splat(-INFINITY);
  SmallVector<SmallVector<Value>> localMax(P), localNegIdx(P);
  for (int64_t g = 0; g < P; ++g) {
    ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
    MeshCoords mc = coordsOf(g, Ep, Cp, T);
    TV xIn = logitsStv.mesh == mesh ? logitsStv.shards[g] : logitsStv.shards[0];
    auto xl0 = asLanes(op, xIn);
    if (failed(xl0))
      return failure();
    TV xl = *xl0;
    cleanTV(xl, -INFINITY);
    int64_t vSplits = int64_t(logitsStv.info.offsets.size());
    int64_t vIdx = vSplits > 0 ? (mc.t % vSplits) : 0;
    int64_t off = (logitsStv.info.kind == ShardInfo::VocabSplits && vSplits > 0) ? logitsStv.info.offsets[vIdx] : 0;
    int64_t sz = (logitsStv.info.kind == ShardInfo::VocabSplits && vSplits > 0) ? logitsStv.info.sizes[vIdx] : xl.n();
    for (int64_t r = 0; r < Rloc; ++r) {
      Value vmax = to32(xl.v[r][0]);
      for (size_t j = 1; j < xl.v[r].size(); ++j)
        vmax = arith::MaxNumFOp::create(b, loc, vmax, to32(xl.v[r][j]));
      Value m = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), vmax);
      Value bestNeg = ninf;
      for (size_t j = 0; j < xl.v[r].size(); ++j) {
        int64_t cLen = chunkLen(sz, j);
        SmallVector<float> ni(vectorWidth(), -INFINITY);
        for (int64_t l = 0; l < cLen; ++l)
          ni[l] = -float(off + int64_t(j) * vectorWidth() + l);
        Value negVec = constVec(ni, false, "va_" + std::to_string(off) + "_" + std::to_string(j) + "_" + std::to_string(cLen));
        Value eq = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, to32(xl.v[r][j]), m);
        Value cand = arith::SelectOp::create(b, loc, eq, negVec, ninf);
        bestNeg = arith::MaxNumFOp::create(b, loc, bestNeg, cand);
      }
      Value f = tile::ReduceBcastOp::create(b, loc, vt(false), b.getStringAttr("maxx"), bestNeg);
      localMax[g].push_back(m);
      localNegIdx[g].push_back(f);
    }
  }

  ShardedTV res;
  res.mesh = mesh.str();
  res.chips.assign(chips.begin(), chips.end());
  res.shards.resize(P);
  for (int64_t d = 0; d < Dp; ++d)
    for (int64_t e = 0; e < Ep; ++e)
      for (int64_t c = 0; c < Cp; ++c) {
        SmallVector<int64_t> tpChips = extractSubgroup(chips, Ep, Cp, T, d, e, c, 0, true, false, false, false);
        SmallVector<Value> maxIns;
        maxIns.reserve(T * Rloc);
        for (int64_t t = 0; t < T; ++t) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          for (int64_t r = 0; r < Rloc; ++r)
            maxIns.push_back(localMax[g][r]);
        }
        auto mAr = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(T * Rloc, vt(false)), maxIns,
                                                   b.getDenseI64ArrayAttr(tpChips), b.getStringAttr("max"),
                                                   b.getStringAttr("balanced"), b.getStringAttr("auto"));
        SmallVector<Value> tieIns;
        tieIns.reserve(T * Rloc);
        for (int64_t t = 0; t < T; ++t) {
          int64_t g = index4D(d, e, c, t, Ep, Cp, T);
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stageId);
          for (int64_t r = 0; r < Rloc; ++r) {
            Value mg = mAr.getResult(t * Rloc + r);
            Value isMax = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, localMax[g][r], mg);
            tieIns.push_back(arith::SelectOp::create(b, loc, isMax, localNegIdx[g][r], ninf));
          }
        }
        auto idxAr = tspc::part::AllReduceOp::create(b, loc, SmallVector<Type>(T * Rloc, vt(false)), tieIns,
                                                     b.getDenseI64ArrayAttr(tpChips), b.getStringAttr("max"),
                                                     b.getStringAttr("balanced"), b.getStringAttr("auto"));
        SmallVector<SmallVector<Value>> outRows(Rloc);
        {
          int64_t g0 = index4D(d, e, c, 0, Ep, Cp, T);
          ChipScope cs(*this, multiChipMode ? chips[g0] : -1, stageId);
          for (int64_t r = 0; r < Rloc; ++r) {
            Value mg = mAr.getResult(r);
            Value bestIdx = arith::NegFOp::create(b, loc, idxAr.getResult(r));
            Value packed = arith::SelectOp::create(
                b, loc, rangeMask(0, 1), mg,
                arith::SelectOp::create(b, loc, rangeMask(1, 2), bestIdx, splat(0.0)));
            outRows[r].push_back(packed);
          }
        }
        TV outTV = laneTV({Rloc, 2}, std::move(outRows), true);
        for (int64_t t = 0; t < T; ++t)
          res.shards[index4D(d, e, c, t, Ep, Cp, T)] = outTV;
      }
  return res;
}

FailureOr<TV> Lowering::stateRWTV(shlo::CompositeOp op, const TV &pool, const TV &slot, const TV &valIn, Shape ps) {
  int64_t index = slot.intIndex;
  auto slotType = dyn_cast<RankedTensorType>(op.getOperand(1).getType());
  if (index < 0 && slotType && slotType.hasStaticShape() && slotType.getNumElements() == 1) index = 0;
  if (pool.kind != TV::Pool || slot.kind != TV::Int || index < 0)
    return op.emitOpError("state_read/state_write(pool, sslots[r:r+1], ..)"), failure();
  auto resident = module.lookupSymbol<tile::ResidentOp>(pool.sym);
  if (!resident) return op.emitOpError("sequence state resident is unavailable"), failure();
  bool half = cast<ShapedType>(resident.getType()).getElementType().isF16();
  Shape inner(ps.begin() + 1, ps.end());
  Shape ic = core(inner);
  int64_t n = ic.back(), lead = ic.size() > 1 ? prod(ArrayRef<int64_t>(ic).drop_back()) : 1;
  int64_t perSlot = lead * chunks(n);
  auto sym = FlatSymbolRefAttr::get(b.getContext(), pool.sym);
  if (!rowInts.count(slot.intName))
    return op.emitOpError("state slot argument ") << slot.intName << " is not a per-row integer argument", failure();
  Value sv = rowInts[slot.intName][index];
  if (tspc::servingName(op.getName()) == "state_read") {
    SmallVector<SmallVector<Value>> v(lead);
    for (int64_t i = 0; i < lead; ++i)
      for (int64_t j = 0; j < chunks(n); ++j)
        v[i].push_back(to32(tile::StateLoadOp::create(b, loc, vt(half), sym, sv, b.getI64IntegerAttr(perSlot),
                                                 b.getI64IntegerAttr(i * chunks(n) + j),
                                                 b.getI64IntegerAttr(chunkLen(n, j)))));
    Shape outFull = {1};
    outFull.append(inner.begin(), inner.end());
    return laneTV(outFull, std::move(v), true);
  }
  auto x = reshape(op, valIn, ic);
  if (failed(x))
    return failure();
  TV xl = *x;
  cleanTV(xl);
  for (int64_t i = 0; i < lead; ++i)
    for (int64_t j = 0; j < chunks(n); ++j)
      tile::StateStoreOp::create(b, loc, half ? to16(xl.v[i][j]) : to32(xl.v[i][j]), sym, sv, b.getI64IntegerAttr(perSlot),
                                 b.getI64IntegerAttr(i * chunks(n) + j), b.getI64IntegerAttr(chunkLen(n, j)));
  return pool;
}

FailureOr<TV> Lowering::topkTV(shlo::CompositeOp op, const TV &xIn, Shape xs) {
  int64_t k = op.getCompositeAttributes().getAs<IntegerAttr>("k").getInt(), E = xs.back();
  auto xl0 = asLanes(op, xIn);
  if (failed(xl0))
    return failure();
  TV xl = *xl0;
  cleanTV(xl, -INFINITY);
  Value ninf = splat(-INFINITY), one = splat(1.0);
  TV out = laneTV(xs, {}, false);
  if (E <= vectorWidth()) {
    SmallVector<float> nl(vectorWidth());
    for (int64_t l = 0; l < vectorWidth(); ++l)
      nl[l] = -float(l);
    Value negLane = constVec(nl, false, "neglane");
    for (int64_t i = 0; i < xl.lead(); ++i) {
      Value x = to32(xl.v[i][0]), mask = splat(0.0);
      for (int64_t it = 0; it < k; ++it) {
        Value m = tile::ReduceBcastOp::create(b, loc, x.getType(), b.getStringAttr("maxx"), x);
        Value eq = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, x, m);
        Value cand = arith::SelectOp::create(b, loc, eq, negLane, ninf);
        Value f = tile::ReduceBcastOp::create(b, loc, x.getType(), b.getStringAttr("maxx"), cand);
        Value oh = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, negLane, f);
        mask = arith::SelectOp::create(b, loc, oh, one, mask);
        x = arith::SelectOp::create(b, loc, oh, ninf, x);
      }
      out.v.push_back({mask});
    }
    return out;
  }
  int64_t nch = chunks(E);
  SmallVector<Value> negChunks(nch);
  for (int64_t j = 0; j < nch; ++j) {
    int64_t cLen = chunkLen(E, j);
    SmallVector<float> nl(vectorWidth(), -INFINITY);
    for (int64_t l = 0; l < cLen; ++l)
      nl[l] = -float(j * vectorWidth() + l);
    negChunks[j] = constVec(nl, false, "neglane_c" + std::to_string(j) + "_" + std::to_string(cLen));
  }
  Value zero = splat(0.0);
  for (int64_t i = 0; i < xl.lead(); ++i) {
    SmallVector<Value> xsRow(nch), maskRow(nch, zero);
    for (int64_t j = 0; j < nch; ++j)
      xsRow[j] = to32(xl.v[i][j]);
    for (int64_t it = 0; it < k; ++it) {
      Value vmax = xsRow[0];
      for (int64_t j = 1; j < nch; ++j)
        vmax = arith::MaxNumFOp::create(b, loc, vmax, xsRow[j]);
      Value m = tile::ReduceBcastOp::create(b, loc, vmax.getType(), b.getStringAttr("maxx"), vmax);
      Value bestNeg = ninf;
      for (int64_t j = 0; j < nch; ++j) {
        Value eq = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, xsRow[j], m);
        Value cand = arith::SelectOp::create(b, loc, eq, negChunks[j], ninf);
        bestNeg = arith::MaxNumFOp::create(b, loc, bestNeg, cand);
      }
      Value f = tile::ReduceBcastOp::create(b, loc, bestNeg.getType(), b.getStringAttr("maxx"), bestNeg);
      for (int64_t j = 0; j < nch; ++j) {
        Value oh = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, negChunks[j], f);
        maskRow[j] = arith::SelectOp::create(b, loc, oh, one, maskRow[j]);
        xsRow[j] = arith::SelectOp::create(b, loc, oh, ninf, xsRow[j]);
      }
    }
    out.v.push_back(std::move(maskRow));
  }
  out.clean = true;
  return out;
}

LogicalResult Lowering::runSharded(func::FuncOp main, int64_t defaultStage) {
  b.setInsertionPointToEnd(module.getBody());
  if (stageMesh.empty()) {
    meshMap["m0"] = {"m0", 1, 1, 1, 1, {0}};
    stageMesh.push_back("m0");
  }
  auto meshChipsOf = [&](StringRef mname) -> ArrayRef<int64_t> {
    if (auto it = meshMap.find(mname); it != meshMap.end())
      return it->second.chips;
    return meshMap[stageMesh[0]].chips;
  };
  auto fullOf = [](Value v) {
    auto t = cast<RankedTensorType>(v.getType());
    return Shape(t.getShape().begin(), t.getShape().end());
  };

  struct RowArg {
    unsigned arg;
    std::string name;
    Shape full;
  };
  struct RuntimeRaw {
    std::string name;
    Shape full;
    SmallVector<SmallVector<Value>> vecs;
  };
  SmallVector<RowArg> rowArgs;
  SmallVector<std::string> intRow;
  llvm::DenseMap<Value, RuntimeRaw> runtimeRaw;
  llvm::DenseMap<Value, TV> weightBase;
  llvm::DenseMap<Value, ShardInfo> argShardInfo;

  for (auto [i, arg] : llvm::enumerate(main.getArguments())) {
    auto role = tspc::servingArgAttr(main, i, "role");
    auto name = tspc::servingArgAttr(main, i, "name");
    if (!role || !name)
      return main.emitError("argument ") << i << " lacks opentsp.role / opentsp.name";
    auto t = cast<RankedTensorType>(arg.getType());
    if (auto dtype = tspc::servingArgAttr(main, i, "dtype")) {
      Type storage = tspc::weightStorageType(dtype);
      if (role.getValue() != "weight" || !storage)
        return main.emitError("invalid opentsp.dtype on argument ") << i;
      t = RankedTensorType::get(t.getShape(), storage, t.getEncoding());
    }
    Shape full(t.getShape().begin(), t.getShape().end());
    ShardInfo sArg = parseShardInfo(main.getArgAttr(i, "tsp_part.sharding"), main.getArgAttr(i, "tsp_part.lineage"), defaultStage);
    argShardInfo[arg] = sArg;
    if (role.getValue() == "runtime") {
      if (!t.getElementType().isF32() && !t.getElementType().isF16() && !t.getElementType().isInteger(32))
        return main.emitError("runtime argument ") << i
            << " requires f16/f32 tensor data or i32 data/metadata; got " << t.getElementType();
      if (t.getElementType().isF32() || t.getElementType().isF16()) {
        rowArgs.push_back({(unsigned)i, name.str(), full});
      } else {
        if (integerVectorUse(arg)) rowArgs.push_back({(unsigned)i, name.str(), full});
        TV it;
        it.kind = TV::Int;
        it.intName = name.str();
        it.shape = core(full);
        ShardedTV stv;
        stv.mesh = sArg.mesh;
        ArrayRef<int64_t> argChips = meshChipsOf(sArg.mesh);
        stv.chips.assign(argChips.begin(), argChips.end());
        stv.info = sArg;
        stv.hostReplicated = true;
        stv.shards.push_back(it);
        shardedEnv[arg] = std::move(stv);
        if (t.getRank() == 1 && t.getDimSize(0) == R && name.getValue() != "pos" && name.getValue() != "lens")
          intRow.push_back(name.str());
      }
      continue;
    }
    std::string sym = name.str();
    ArrayRef<int64_t> chips = meshChipsOf(sArg.mesh);
    int64_t P = int64_t(chips.size());
    if (role.getValue() == "state") {
      ShardedTV stv;
      stv.mesh = sArg.mesh;
      stv.chips.assign(chips.begin(), chips.end());
      stv.info = sArg;
      auto stateKind = tspc::servingArgAttr(main, i, "state_kind");
      bool kv = stateKind ? stateKind.getValue() == "kv_pool"
                         : (sym.find("pool") != std::string::npos || sArg.canonicalKv) && t.getElementType().isF16() &&
                               full.size() == 3;
      if (kv && full.size() != 3)
        return main.emitError("sharded KV state requires [slots, heads, head_dim]");
      if (kv) {
        int64_t S = full[0], Hkv = full[1], D = full[2];
        int64_t T = std::max<int64_t>(1, sArg.tp), Ep = std::max<int64_t>(1, sArg.ep);
        int64_t Cp = std::max<int64_t>(1, sArg.cp), Dp = std::max<int64_t>(1, sArg.dp);
        int64_t slotCp = (Cp > 1 && sArg.cpDim == 0) ? Cp : 1;
        bool needSuffix = (P > 1 || Hkv > 1);
        if (needSuffix) {
          int64_t repTp = T > Hkv ? T / Hkv : 1;
          int64_t hc = T <= Hkv ? Hkv / T : 1;
          for (int64_t g = 0; g < P; ++g) {
            MeshCoords mc = coordsOf(g, Ep, Cp, T);
            int64_t cSlotRank = (slotCp > 1) ? mc.c : 0;
            auto [slotStart, slotCount] = cpSlotSpan(S, slotCp, cSlotRank);
            int64_t h0 = (mc.t / repTp) * hc, repIdx = mc.e * repTp + (mc.t % repTp);
            TV tv;
            tv.kind = TV::Pool;
            tv.slotStart = slotStart;
            tv.slotCount = slotCount;
            tv.totalSlots = S;
            tv.shape = {slotCount, hc, D};
            for (int64_t kh = h0; kh < h0 + hc; ++kh) {
              std::string rsym;
              if (Dp == 1 && Cp == 1) {
                rsym = Ep > 1 ? (sym + "__kh" + std::to_string(kh) + "__ep" + std::to_string(mc.e) + "__tp" +
                                 std::to_string(mc.t))
                              : (sym + "__kh" + std::to_string(kh) + "__tp" + std::to_string(g));
              } else {
                rsym = sym + "__kh" + std::to_string(kh);
                if (Dp > 1)
                  rsym += "__dp" + std::to_string(mc.d);
                if (Ep > 1)
                  rsym += "__ep" + std::to_string(mc.e);
                if (Cp > 1)
                  rsym += "__cp" + std::to_string(mc.c);
                rsym += "__tp" + std::to_string(mc.t);
              }
              Type rtype = RankedTensorType::get({slotCount, D}, t.getElementType());
              auto resOp = tile::ResidentOp::create(b, loc, b.getStringAttr(rsym), StringAttr(), TypeAttr::get(rtype),
                                                      role, b.getI64IntegerAttr(i));
              NamedAttribute lnf[] = {b.getNamedAttr("origin", b.getStringAttr(sym)),
                                      b.getNamedAttr("kind", b.getStringAttr("kv_pool")),
                                      b.getNamedAttr("logical_shape", b.getDenseI64ArrayAttr(full)),
                                      b.getNamedAttr("head_start", b.getI64IntegerAttr(kh)),
                                      b.getNamedAttr("head_count", b.getI64IntegerAttr(1)),
                                      b.getNamedAttr("total_heads", b.getI64IntegerAttr(Hkv)),
                                      b.getNamedAttr("head_dim", b.getI64IntegerAttr(D)),
                                      b.getNamedAttr("slot_start", b.getI64IntegerAttr(slotStart)),
                                      b.getNamedAttr("slot_count", b.getI64IntegerAttr(slotCount)),
                                      b.getNamedAttr("total_slots", b.getI64IntegerAttr(S)),
                                      b.getNamedAttr("dp_rank", b.getI64IntegerAttr(mc.d)),
                                      b.getNamedAttr("dp_size", b.getI64IntegerAttr(Dp)),
                                      b.getNamedAttr("cp_rank", b.getI64IntegerAttr(cSlotRank)),
                                      b.getNamedAttr("cp_size", b.getI64IntegerAttr(slotCp)),
                                      b.getNamedAttr("chip", b.getI64IntegerAttr(chips[g])),
                                      b.getNamedAttr("replica", b.getI64IntegerAttr(repIdx))};
              resOp->setAttr("tsp_part.lineage", b.getDictionaryAttr(lnf));
              stateSyms.insert(rsym);
              tv.kvPools.push_back(rsym);
              if (hc == 1)
                tv.sym = rsym;
            }
            stv.shards.push_back(std::move(tv));
          }
        } else {
          Type rtype = RankedTensorType::get({S, D}, t.getElementType());
          auto resOp = tile::ResidentOp::create(b, loc, b.getStringAttr(sym), StringAttr(), TypeAttr::get(rtype), role,
                                                  b.getI64IntegerAttr(i));
          NamedAttribute lnf[] = {b.getNamedAttr("origin", b.getStringAttr(sym)),
                                  b.getNamedAttr("kind", b.getStringAttr("kv_pool")),
                                  b.getNamedAttr("logical_shape", b.getDenseI64ArrayAttr(full)),
                                  b.getNamedAttr("head_start", b.getI64IntegerAttr(0)),
                                  b.getNamedAttr("head_count", b.getI64IntegerAttr(1)),
                                  b.getNamedAttr("total_heads", b.getI64IntegerAttr(1)),
                                  b.getNamedAttr("head_dim", b.getI64IntegerAttr(D)),
                                  b.getNamedAttr("slot_start", b.getI64IntegerAttr(0)),
                                  b.getNamedAttr("slot_count", b.getI64IntegerAttr(S)),
                                  b.getNamedAttr("total_slots", b.getI64IntegerAttr(S)),
                                  b.getNamedAttr("dp_rank", b.getI64IntegerAttr(0)),
                                  b.getNamedAttr("dp_size", b.getI64IntegerAttr(1)),
                                  b.getNamedAttr("cp_rank", b.getI64IntegerAttr(0)),
                                  b.getNamedAttr("cp_size", b.getI64IntegerAttr(1)),
                                  b.getNamedAttr("chip", b.getI64IntegerAttr(chips[0])),
                                  b.getNamedAttr("replica", b.getI64IntegerAttr(0))};
          resOp->setAttr("tsp_part.lineage", b.getDictionaryAttr(lnf));
          stateSyms.insert(sym);
          TV tv;
          tv.kind = TV::Pool;
          tv.sym = sym;
          tv.kvPools.push_back(sym);
          tv.slotStart = 0;
          tv.slotCount = S;
          tv.totalSlots = S;
          tv.shape = {S, 1, D};
          stv.shards.push_back(std::move(tv));
        }
      } else if (sArg.kind == ShardInfo::Segmented && std::max<int64_t>(1, sArg.tp) > 1) {
        int64_t T = std::max<int64_t>(1, sArg.tp), Ep = std::max<int64_t>(1, sArg.ep);
        int64_t Cp = std::max<int64_t>(1, sArg.cp), Dp = std::max<int64_t>(1, sArg.dp);
        for (int64_t g = 0; g < P; ++g) {
          MeshCoords mc = coordsOf(g, Ep, Cp, T);
          SmallVector<int64_t> starts(sArg.segs.size()), sizes(sArg.segs.size()), segOffs(sArg.segs.size());
          int64_t curOff = 0, convLoc = 0;
          for (size_t k = 0; k < sArg.segs.size(); ++k) {
            auto [sStart, sLen] = segWindow(sArg, g, int(k));
            segOffs[k] = curOff;
            starts[k] = sStart - curOff;
            sizes[k] = sLen;
            curOff += sArg.segs[k];
            convLoc += sLen;
          }
          Shape lfull = full;
          lfull[sArg.dim] = convLoc;
          Shape inner = core(Shape(lfull.begin() + 1, lfull.end()));
          int64_t lead = inner.size() > 1 ? prod(ArrayRef<int64_t>(inner).drop_back()) : 1;
          int64_t perSlot = lead * chunks(inner.back());
          std::string rsym;
          if (Dp == 1 && Cp == 1) {
            rsym = Ep > 1 ? (sym + "__ep" + std::to_string(mc.e) + "__tp" + std::to_string(mc.t))
                          : (sym + "__tp" + std::to_string(g));
          } else {
            rsym = sym;
            if (Dp > 1)
              rsym += "__dp" + std::to_string(mc.d);
            if (Ep > 1)
              rsym += "__ep" + std::to_string(mc.e);
            if (Cp > 1)
              rsym += "__cp" + std::to_string(mc.c);
            rsym += "__tp" + std::to_string(mc.t);
          }
          Type rtype = RankedTensorType::get({full[0] * perSlot, std::min(vectorWidth(), inner.back())}, t.getElementType());
          auto resOp = tile::ResidentOp::create(b, loc, b.getStringAttr(rsym), StringAttr(), TypeAttr::get(rtype),
                                                  role, b.getI64IntegerAttr(i));
          NamedAttribute lnf[] = {b.getNamedAttr("origin", b.getStringAttr(sym)),
                                  b.getNamedAttr("kind", b.getStringAttr("state_segmented")),
                                  b.getNamedAttr("logical_shape", b.getDenseI64ArrayAttr(full)),
                                  b.getNamedAttr("axis", b.getI64IntegerAttr(sArg.dim)),
                                  b.getNamedAttr("starts", b.getDenseI64ArrayAttr(starts)),
                                  b.getNamedAttr("sizes", b.getDenseI64ArrayAttr(sizes)),
                                  b.getNamedAttr("seg_offsets", b.getDenseI64ArrayAttr(segOffs)),
                                  b.getNamedAttr("total", b.getI64IntegerAttr(full[sArg.dim])),
                                  b.getNamedAttr("dp_rank", b.getI64IntegerAttr(mc.d)),
                                  b.getNamedAttr("dp_size", b.getI64IntegerAttr(Dp)),
                                  b.getNamedAttr("cp_rank", b.getI64IntegerAttr(0)),
                                  b.getNamedAttr("cp_size", b.getI64IntegerAttr(1)),
                                  b.getNamedAttr("chip", b.getI64IntegerAttr(chips[g]))};
          resOp->setAttr("tsp_part.lineage", b.getDictionaryAttr(lnf));
          stateSyms.insert(rsym);
          poolRows[rsym] = perSlot;
          resOp->setAttr("tsp_tile.sequence_stride", b.getI64IntegerAttr(perSlot));
          TV tv;
          tv.kind = TV::Pool;
          tv.sym = rsym;
          tv.shape = lfull;
          stv.shards.push_back(std::move(tv));
        }
      } else if ((sArg.kind == ShardInfo::Sharded || sArg.kind == ShardInfo::HeadRep) &&
                 std::max<int64_t>(1, sArg.tp) > 1) {
        int64_t T = std::max<int64_t>(1, sArg.tp), Ep = std::max<int64_t>(1, sArg.ep);
        int64_t Cp = std::max<int64_t>(1, sArg.cp), Dp = std::max<int64_t>(1, sArg.dp);
        int64_t repTp = sArg.kind == ShardInfo::HeadRep ? sArg.rep : 1;
        int64_t dimSz = full[sArg.dim];
        int64_t sz = sArg.kind == ShardInfo::HeadRep ? (dimSz / sArg.heads) : (dimSz / T);
        for (int64_t g = 0; g < P; ++g) {
          MeshCoords mc = coordsOf(g, Ep, Cp, T);
          int64_t start = (mc.t / repTp) * sz, repIdx = (mc.e * Cp + mc.c) * repTp + (mc.t % repTp);
          Shape lfull = full;
          lfull[sArg.dim] = sz;
          Shape inner = core(Shape(lfull.begin() + 1, lfull.end()));
          int64_t lead = inner.size() > 1 ? prod(ArrayRef<int64_t>(inner).drop_back()) : 1;
          int64_t perSlot = lead * chunks(inner.back());
          std::string rsym;
          if (Dp == 1 && Cp == 1) {
            rsym = Ep > 1 ? (sym + "__ep" + std::to_string(mc.e) + "__tp" + std::to_string(mc.t))
                          : (sym + "__tp" + std::to_string(g));
          } else {
            rsym = sym;
            if (Dp > 1)
              rsym += "__dp" + std::to_string(mc.d);
            if (Ep > 1)
              rsym += "__ep" + std::to_string(mc.e);
            if (Cp > 1)
              rsym += "__cp" + std::to_string(mc.c);
            rsym += "__tp" + std::to_string(mc.t);
          }
          Type rtype = RankedTensorType::get({full[0] * perSlot, std::min(vectorWidth(), inner.back())}, t.getElementType());
          auto resOp = tile::ResidentOp::create(b, loc, b.getStringAttr(rsym), StringAttr(), TypeAttr::get(rtype),
                                                  role, b.getI64IntegerAttr(i));
          NamedAttribute lnf[] = {b.getNamedAttr("origin", b.getStringAttr(sym)),
                                  b.getNamedAttr("kind", b.getStringAttr("state_dim")),
                                  b.getNamedAttr("logical_shape", b.getDenseI64ArrayAttr(full)),
                                  b.getNamedAttr("axis", b.getI64IntegerAttr(sArg.dim)),
                                  b.getNamedAttr("start", b.getI64IntegerAttr(start)),
                                  b.getNamedAttr("size", b.getI64IntegerAttr(sz)),
                                  b.getNamedAttr("total", b.getI64IntegerAttr(dimSz)),
                                  b.getNamedAttr("dp_rank", b.getI64IntegerAttr(mc.d)),
                                  b.getNamedAttr("dp_size", b.getI64IntegerAttr(Dp)),
                                  b.getNamedAttr("cp_rank", b.getI64IntegerAttr(0)),
                                  b.getNamedAttr("cp_size", b.getI64IntegerAttr(1)),
                                  b.getNamedAttr("chip", b.getI64IntegerAttr(chips[g])),
                                  b.getNamedAttr("replica", b.getI64IntegerAttr(repIdx))};
          resOp->setAttr("tsp_part.lineage", b.getDictionaryAttr(lnf));
          stateSyms.insert(rsym);
          poolRows[rsym] = perSlot;
          resOp->setAttr("tsp_tile.sequence_stride", b.getI64IntegerAttr(perSlot));
          TV tv;
          tv.kind = TV::Pool;
          tv.sym = rsym;
          tv.shape = lfull;
          stv.shards.push_back(std::move(tv));
        }
      } else if (P > 1) {
        int64_t T = std::max<int64_t>(1, sArg.tp), Ep = std::max<int64_t>(1, sArg.ep);
        int64_t Cp = std::max<int64_t>(1, sArg.cp), Dp = std::max<int64_t>(1, sArg.dp);
        Shape inner = core(Shape(full.begin() + 1, full.end()));
        int64_t lead = inner.size() > 1 ? prod(ArrayRef<int64_t>(inner).drop_back()) : 1;
        int64_t perSlot = lead * chunks(inner.back());
        Type rtype = RankedTensorType::get({full[0] * perSlot, std::min(vectorWidth(), inner.back())}, t.getElementType());
        for (int64_t g = 0; g < P; ++g) {
          MeshCoords mc = coordsOf(g, Ep, Cp, T);
          std::string rsym =
              Dp > 1 ? (sym + "__dp" + std::to_string(mc.d) + "__rep" + std::to_string(g))
                     : (sym + "__rep" + std::to_string(g));
          int64_t repIdx = Dp > 1 ? ((mc.e * Cp + mc.c) * T + mc.t) : g;
          auto resOp = tile::ResidentOp::create(b, loc, b.getStringAttr(rsym), StringAttr(), TypeAttr::get(rtype),
                                                  role, b.getI64IntegerAttr(i));
          NamedAttribute lnf[] = {b.getNamedAttr("origin", b.getStringAttr(sym)),
                                  b.getNamedAttr("kind", b.getStringAttr("state_dim")),
                                  b.getNamedAttr("logical_shape", b.getDenseI64ArrayAttr(full)),
                                  b.getNamedAttr("axis", b.getI64IntegerAttr(0)),
                                  b.getNamedAttr("start", b.getI64IntegerAttr(0)),
                                  b.getNamedAttr("size", b.getI64IntegerAttr(full[0])),
                                  b.getNamedAttr("total", b.getI64IntegerAttr(full[0])),
                                  b.getNamedAttr("dp_rank", b.getI64IntegerAttr(mc.d)),
                                  b.getNamedAttr("dp_size", b.getI64IntegerAttr(Dp)),
                                  b.getNamedAttr("cp_rank", b.getI64IntegerAttr(0)),
                                  b.getNamedAttr("cp_size", b.getI64IntegerAttr(1)),
                                  b.getNamedAttr("chip", b.getI64IntegerAttr(chips[g])),
                                  b.getNamedAttr("replica", b.getI64IntegerAttr(repIdx))};
          resOp->setAttr("tsp_part.lineage", b.getDictionaryAttr(lnf));
          stateSyms.insert(rsym);
          poolRows[rsym] = perSlot;
          resOp->setAttr("tsp_tile.sequence_stride", b.getI64IntegerAttr(perSlot));
          TV tv;
          tv.kind = TV::Pool;
          tv.sym = rsym;
          tv.shape = core(full);
          stv.shards.push_back(std::move(tv));
        }
      } else {
        Shape inner = core(Shape(full.begin() + 1, full.end()));
        int64_t lead = inner.size() > 1 ? prod(ArrayRef<int64_t>(inner).drop_back()) : 1;
        int64_t perSlot = lead * chunks(inner.back());
        Type rtype = RankedTensorType::get({full[0] * perSlot, std::min(vectorWidth(), inner.back())}, t.getElementType());
        auto resOp = tile::ResidentOp::create(b, loc, b.getStringAttr(sym), StringAttr(), TypeAttr::get(rtype), role,
                                                b.getI64IntegerAttr(i));
        NamedAttribute lnf[] = {b.getNamedAttr("origin", b.getStringAttr(sym)),
                                b.getNamedAttr("kind", b.getStringAttr("state_dim")),
                                b.getNamedAttr("logical_shape", b.getDenseI64ArrayAttr(full)),
                                b.getNamedAttr("axis", b.getI64IntegerAttr(0)),
                                b.getNamedAttr("start", b.getI64IntegerAttr(0)),
                                b.getNamedAttr("size", b.getI64IntegerAttr(full[0])),
                                b.getNamedAttr("total", b.getI64IntegerAttr(full[0])),
                                b.getNamedAttr("dp_rank", b.getI64IntegerAttr(0)),
                                b.getNamedAttr("dp_size", b.getI64IntegerAttr(1)),
                                b.getNamedAttr("cp_rank", b.getI64IntegerAttr(0)),
                                b.getNamedAttr("cp_size", b.getI64IntegerAttr(1)),
                                b.getNamedAttr("chip", b.getI64IntegerAttr(chips[0])),
                                b.getNamedAttr("replica", b.getI64IntegerAttr(0))};
        resOp->setAttr("tsp_part.lineage", b.getDictionaryAttr(lnf));
        stateSyms.insert(sym);
        poolRows[sym] = perSlot;
        resOp->setAttr("tsp_tile.sequence_stride", b.getI64IntegerAttr(perSlot));
        TV tv;
        tv.kind = TV::Pool;
        tv.sym = sym;
        tv.shape = core(full);
        stv.shards.push_back(std::move(tv));
      }
      shardedEnv[arg] = std::move(stv);
      continue;
    }

    if (t.getRank() > 3)
      return main.emitError("weights of rank > 3: ") << sym;
    Type rtype = t;
    if (t.getRank() == 3)
      rtype = RankedTensorType::get({t.getDimSize(0) * t.getDimSize(1), t.getDimSize(2)}, t.getElementType());
    tile::ResidentOp::create(b, loc, b.getStringAttr(sym), StringAttr(), TypeAttr::get(rtype), role,
                             b.getI64IntegerAttr(i));
    TV tv;
    tv.kind = TV::Res;
    tv.sym = sym;
    tv.f16 = t.getElementType().isF16();
    tv.fp8 = isa<Float8E4M3FNType>(t.getElementType());
    tv.is1d = t.getRank() == 1;
    if (t.getRank() == 3) {
      tv.experts = t.getDimSize(0);
      tv.rows = t.getDimSize(1);
      tv.cols = t.getDimSize(2);
    } else {
      tv.rows = tv.is1d ? 1 : t.getDimSize(0);
      tv.cols = tv.is1d ? t.getDimSize(0) : t.getDimSize(1);
    }
    tv.shape = core(full);
    weightBase[arg] = tv;
  }

  SmallVector<std::pair<int64_t, int64_t>, 4> cpMaskSpecs;   // (totalS, cp)
  SmallVector<std::pair<int64_t, int64_t>, 4> ringMaskSpecs; // (cp, Rloc)
  for (Operation &scanOp : main.getBody().front()) {
    auto cpOp = dyn_cast<shlo::CompositeOp>(scanOp);
    if (!cpOp)
      continue;
    StringRef cname = tspc::servingName(cpOp.getName());
    if (cname != "paged_attention" && cname != "paged_attention_masked")
      continue;
    int64_t scanStId = defaultStage;
    if (auto sa = scanOp.getAttrOfType<IntegerAttr>("tsp_part.stage"))
      scanStId = sa.getInt();
    ShardInfo sOp = parseShardInfo(scanOp.getAttr("tsp_part.sharding"), scanOp.getAttr("tsp_part.lineage"), scanStId);
    int64_t opCp = std::max<int64_t>(1, sOp.cp);
    if (opCp <= 1)
      continue;
    bool isPrefCp = scanStId >= 0 && scanStId < int64_t(stageTemplate.size()) && stageTemplate[scanStId] == "prefill_cp";
    if (isPrefCp) {
      std::pair<int64_t, int64_t> spec{opCp, R / opCp};
      if (!llvm::is_contained(ringMaskSpecs, spec))
        ringMaskSpecs.push_back(spec);
    } else {
      int64_t totalS = fullOf(cpOp.getOperand(1))[0];
      std::pair<int64_t, int64_t> spec{totalS, opCp};
      if (!llvm::is_contained(cpMaskSpecs, spec))
        cpMaskSpecs.push_back(spec);
    }
  }

  SmallVector<Type> inTypes;
  SmallVector<Attribute> argDesc;
  for (int64_t r = 0; r < R; ++r) {
    for (size_t k = 0; k < rowArgs.size(); ++k) {
      Shape c = runtimeRowShape(rowArgs[k].full);
      int64_t lead = prod(ArrayRef<int64_t>(c).drop_back());
      int64_t lanes = c.back();
      for (int64_t i = 0; i < lead; ++i)
        for (int64_t j = 0; j < chunks(lanes); ++j) {
          auto element = cast<RankedTensorType>(main.getArgument(rowArgs[k].arg).getType()).getElementType();
          inTypes.push_back(VectorType::get({vectorWidth()}, element));
          argDesc.push_back(b.getStrArrayAttr({rowArgs[k].name, std::to_string(r), std::to_string(i), std::to_string(j)}));
        }
    }
    for (int64_t w = 0; w < window * pageSize; ++w) {
      inTypes.push_back(vt(true));
      argDesc.push_back(b.getStrArrayAttr({"oh", std::to_string(r), std::to_string(w)}));
    }
    for (int64_t w = 0; w < window * pageSize; ++w) {
      inTypes.push_back(b.getI32Type());
      argDesc.push_back(b.getStrArrayAttr({"wslot", std::to_string(r), std::to_string(w)}));
    }
    inTypes.push_back(vt(false));
    argDesc.push_back(b.getStrArrayAttr({"mask", std::to_string(r)}));
    for (auto &nm : intRow) {
      inTypes.push_back(b.getI32Type());
      argDesc.push_back(b.getStrArrayAttr({nm, std::to_string(r)}));
    }
  }
  for (auto [totalS, opCp] : cpMaskSpecs)
    for (int64_t c = 0; c < opCp; ++c) {
      auto [slotStart, slotCount] = cpSlotSpan(totalS, opCp, c);
      for (int64_t r = 0; r < R; ++r) {
        inTypes.push_back(vt(false));
        argDesc.push_back(b.getStrArrayAttr({"mask_cp", std::to_string(r), std::to_string(c),
                                             std::to_string(slotStart), std::to_string(slotCount)}));
      }
    }
  for (auto [opCp, rLoc] : ringMaskSpecs)
    for (int64_t c = 0; c < opCp; ++c)
      for (int64_t step = 0; step < opCp; ++step)
        for (int64_t rl = 0; rl < rLoc; ++rl) {
          inTypes.push_back(vt(false));
          argDesc.push_back(b.getStrArrayAttr({"mask_ring", std::to_string(c), std::to_string(step),
                                               std::to_string(rl), std::to_string(rLoc), std::to_string(opCp)}));
        }
  auto ret = cast<func::ReturnOp>(main.getBody().front().getTerminator());
  SmallVector<Type> outTypes;
  SmallVector<unsigned> rowResults;
  for (auto [k, v] : llvm::enumerate(ret.getOperands())) {
    auto t = cast<RankedTensorType>(v.getType());
    if (t.getRank() == 2 && (t.getElementType().isF32() || t.getElementType().isF16() || t.getElementType().isInteger(32)) && t.getDimSize(0) == R) {
      rowResults.push_back(k);
      for (int64_t r = 0; r < R; ++r)
        for (int64_t j = 0; j < chunks(t.getDimSize(1)); ++j)
          outTypes.push_back(VectorType::get({vectorWidth()}, t.getElementType()));
    }
  }
  auto fn = func::FuncOp::create(b, loc, "tile", b.getFunctionType(inTypes, outTypes));
  fn->setAttr("tsp_tile.args", b.getArrayAttr(argDesc));
  Block *entry = fn.addEntryBlock();
  b.setInsertionPointToStart(entry);
  unsigned a = 0;
  SmallVector<SmallVector<SmallVector<Value>>> rowVecs(rowArgs.size());
  onehots.assign(R, {});
  wslots.assign(R, {});
  for (int64_t r = 0; r < R; ++r) {
    for (size_t k = 0; k < rowArgs.size(); ++k) {
      Shape c = runtimeRowShape(rowArgs[k].full);
      int64_t lead = prod(ArrayRef<int64_t>(c).drop_back());
      int64_t lanes = c.back();
      for (int64_t i = 0; i < lead; ++i) {
        SmallVector<Value> row;
        for (int64_t j = 0; j < chunks(lanes); ++j)
          row.push_back(entry->getArgument(a++));
        rowVecs[k].push_back(row);
      }
    }
    for (int64_t w = 0; w < window * pageSize; ++w)
      onehots[r].push_back(entry->getArgument(a++));
    for (int64_t w = 0; w < window * pageSize; ++w)
      wslots[r].push_back(entry->getArgument(a++));
    masks.push_back(entry->getArgument(a++));
    for (auto &nm : intRow)
      rowInts[nm].push_back(entry->getArgument(a++));
  }
  for (auto [totalS, opCp] : cpMaskSpecs)
    for (int64_t c = 0; c < opCp; ++c)
      for (int64_t r = 0; r < R; ++r)
        cpMasks[{totalS, opCp, c, r}] = entry->getArgument(a++);
  for (auto [opCp, rLoc] : ringMaskSpecs)
    for (int64_t c = 0; c < opCp; ++c)
      for (int64_t step = 0; step < opCp; ++step)
        for (int64_t rl = 0; rl < rLoc; ++rl)
          ringMasks[{opCp, rLoc, c, step, rl}] = entry->getArgument(a++);
  if (rowInts.count("slots"))
    slots = rowInts["slots"];
  if (rowInts.count("sslots"))
    sslots = rowInts["sslots"];
  for (size_t k = 0; k < rowArgs.size(); ++k)
    runtimeRaw[main.getArgument(rowArgs[k].arg)] = {rowArgs[k].name, rowArgs[k].full, rowVecs[k]};

  auto shardOfVal = [&](Value v, int64_t fallbackStage) -> ShardInfo {
    if (auto it = shardedEnv.find(v); it != shardedEnv.end())
      return it->second.info;
    if (auto it = argShardInfo.find(v); it != argShardInfo.end())
      return it->second;
    ShardInfo r;
    r.mesh = stageMesh[std::min<int64_t>(fallbackStage, stageMesh.size() - 1)];
    if (auto it = meshMap.find(r.mesh); it != meshMap.end()) {
      r.P = int64_t(it->second.chips.size());
      r.tp = it->second.tp;
      r.ep = it->second.ep;
      r.cp = it->second.cp;
      r.dp = it->second.dp;
    } else {
      r.P = int64_t(meshChipsOf(r.mesh).size());
    }
    return r;
  };

  auto operandShard = [&](Value v, int64_t fallbackStage, const ShardInfo &outS, const Shape &outFull) -> ShardInfo {
    ShardInfo sv = shardOfVal(v, fallbackStage);
    bool isRuntime = runtimeRaw.count(v);
    if (isRuntime && sv.kind == ShardInfo::Replicated &&
        (outS.kind == ShardInfo::Sharded || outS.kind == ShardInfo::HeadRep) && outS.dim == 1 &&
        fullOf(v).size() == 3 && fullOf(v) == outFull)
      return outS;
    bool isNonWeightAct = false;
    if (!isRuntime && !weightBase.count(v)) {
      if (auto it = shardedEnv.find(v); it != shardedEnv.end() && !it->second.shards.empty()) {
        isNonWeightAct = llvm::none_of(it->second.shards, [](const TV &t) {
          return t.kind == TV::Res || t.kind == TV::Pool;
        });
      }
    }
    if ((isRuntime || isNonWeightAct) && sv.ownerDpRank < 0) {
      bool outRowSharded = (outS.dp > 1 && outS.dpDim == 0) || (outS.prefillCp && outS.cpDim == 0);
      bool svRowSharded = (sv.dp > 1 && sv.dpDim == 0) || (sv.prefillCp && sv.cpDim == 0);
      if (outRowSharded && !svRowSharded && !fullOf(v).empty() && fullOf(v)[0] == R) {
        sv.mesh = outS.mesh;
        sv.P = outS.P;
        sv.tp = outS.tp;
        sv.ep = outS.ep;
        sv.cp = outS.cp;
        sv.dp = outS.dp;
        if (outS.prefillCp && outS.cpDim == 0) {
          sv.cpDim = 0;
          sv.prefillCp = true;
        }
        if (outS.dp > 1 && outS.dpDim == 0)
          sv.dpDim = 0;
      }
    }
    return sv;
  };

  auto sliceWeightTV = [&](TV w, const ShardInfo &s, int64_t g) -> TV {
    if (s.P <= 1 || s.kind == ShardInfo::Replicated || w.experts > 1)
      return w;
    int64_t T = std::max<int64_t>(1, s.tp);
    int64_t tRank = g % T;
    if (s.kind == ShardInfo::Segmented && ((!w.is1d && s.dim == 1) || (w.is1d && s.dim == 0))) {
      if (T <= 1)
        return w;
      int64_t tot = 0;
      w.segCols.clear();
      for (size_t k = 0; k < s.segs.size(); ++k) {
        auto [off, len] = segWindow(s, g, int(k));
        w.segCols.push_back({w.col0 + off, len});
        tot += len;
      }
      w.cols = tot;
      w.shape = w.is1d ? Shape{tot} : Shape{w.rows, tot};
      return w;
    }
    if ((s.kind == ShardInfo::Sharded || s.kind == ShardInfo::HeadRep || s.kind == ShardInfo::VocabSplits) &&
        s.dim >= 0) {
      int64_t dimSz = w.is1d ? w.cols : (s.dim == 0 ? w.rows : w.cols);
      int64_t off = 0, sz = dimSz;
      if (s.kind == ShardInfo::VocabSplits) {
        int64_t vIdx = g % int64_t(s.offsets.size());
        off = s.offsets[vIdx];
        sz = s.sizes[vIdx];
      } else {
        if (T <= 1)
          return w;
        if (s.kind == ShardInfo::HeadRep) {
          sz = dimSz / s.heads;
          off = (tRank / s.rep) * sz;
        } else {
          sz = dimSz / T;
          off = tRank * sz;
        }
      }
      if (w.is1d) {
        w.col0 += off;
        w.cols = sz;
        w.shape = {sz};
      } else if (s.dim == 0) {
        w.row0 += off;
        w.rows = sz;
        w.shape = {sz, w.cols};
      } else {
        w.col0 += off;
        w.cols = sz;
        w.shape = {w.rows, sz};
      }
    }
    return w;
  };

  auto getVal = [&](Value v, const ShardInfo &expect, StringRef meshName, int64_t P, int64_t g) -> TV {
    (void)P;
    if (auto it = runtimeRaw.find(v); it != runtimeRaw.end()) {
      const RuntimeRaw &raw = it->second;
      auto fromRaw = [&](Shape shape, SmallVector<SmallVector<Value>> values) {
        TV result = laneTV(std::move(shape), std::move(values), true);
        if (cast<RankedTensorType>(v.getType()).getElementType().isInteger(32)) {
          result.kind = TV::Int;
          result.intName = raw.name;
        }
        return result;
      };
      int64_t T = std::max<int64_t>(1, expect.tp);
      int64_t Ep = std::max<int64_t>(1, expect.ep);
      int64_t Cp = std::max<int64_t>(1, expect.cp);
      int64_t Dp = std::max<int64_t>(1, expect.dp);
      MeshCoords mc = coordsOf(g, Ep, Cp, T);
      bool rowSharded = (expect.prefillCp && Cp > 1 && expect.cpDim == 0) || (Dp > 1 && expect.dpDim == 0);
      int64_t rowPar = rowSharded ? (expect.prefillCp ? Cp : Dp) : 1;
      int64_t Rloc = R / rowPar;
      int64_t rStart = rowSharded ? ((expect.prefillCp ? mc.c : mc.d) * Rloc) : 0;
      if (T > 1 && raw.full.size() == 3 &&
          (expect.kind == ShardInfo::Sharded || expect.kind == ShardInfo::HeadRep) && expect.dim == 1) {
        int64_t H = raw.full[1], D = raw.full[2];
        int64_t rep = expect.kind == ShardInfo::HeadRep ? expect.rep : 1;
        int64_t hc = expect.kind == ShardInfo::HeadRep ? 1 : (H / T);
        int64_t h0 = (mc.t / rep) * hc;
        SmallVector<SmallVector<Value>> sub;
        for (int64_t rl = 0; rl < Rloc; ++rl)
          for (int64_t lh = 0; lh < hc; ++lh)
            sub.push_back(raw.vecs[(rStart + rl) * H + h0 + lh]);
        return laneTV({Rloc, hc, D}, std::move(sub), true);
      }
      if (rowSharded && !raw.full.empty() && raw.full[0] == R) {
        Shape inner = runtimeRowShape(raw.full);
        int64_t perRow = prod(ArrayRef<int64_t>(inner).drop_back());
        Shape c = raw.full;
        SmallVector<SmallVector<Value>> sub;
        sub.reserve(Rloc * perRow);
        for (int64_t i = 0; i < Rloc * perRow; ++i)
          sub.push_back(raw.vecs[rStart * perRow + i]);
        c[0] = Rloc;
        return fromRaw(std::move(c), std::move(sub));
      }
      return fromRaw(raw.full, raw.vecs);
    }
    if (auto it = weightBase.find(v); it != weightBase.end())
      return sliceWeightTV(it->second, expect, g);
    auto sliceRowsIfNeeded = [&](TV tv, const ShardInfo &srcInfo, const ShardInfo &dstInfo, int64_t g) -> TV {
      int64_t srcCp = std::max<int64_t>(1, srcInfo.cp), srcDp = std::max<int64_t>(1, srcInfo.dp);
      bool srcRowSharded =
          (srcDp > 1 && srcInfo.dpDim == 0) || (srcInfo.prefillCp && srcCp > 1 && srcInfo.cpDim == 0);
      int64_t srcRowPar = srcRowSharded ? (srcInfo.prefillCp ? srcCp : srcDp) : 1;
      int64_t dstEp = std::max<int64_t>(1, dstInfo.ep), dstCp = std::max<int64_t>(1, dstInfo.cp),
              dstT = std::max<int64_t>(1, dstInfo.tp), dstDp = std::max<int64_t>(1, dstInfo.dp);
      bool dstRowSharded =
          (dstDp > 1 && dstInfo.dpDim == 0) || (dstInfo.prefillCp && dstCp > 1 && dstInfo.cpDim == 0);
      int64_t dstRowPar = dstRowSharded ? (dstInfo.prefillCp ? dstCp : dstDp) : 1;
      if (srcRowPar == 1 && dstRowSharded && dstRowPar > 1 && !tv.shape.empty() && tv.shape[0] == R) {
        MeshCoords dstMc = coordsOf(g, dstEp, dstCp, dstT);
        int64_t dstRowRank = dstInfo.prefillCp ? dstMc.c : dstMc.d;
        int64_t Rloc = R / dstRowPar;
        if (tv.kind == TV::Const) {
          tv.shape[0] = Rloc;
        } else if ((tv.kind == TV::Lanes || tv.kind == TV::Scal) && tv.shape.size() >= 2 && tv.lead() % R == 0) {
          int64_t perRow = tv.lead() / R;
          SmallVector<SmallVector<Value>> sub(tv.v.begin() + dstRowRank * Rloc * perRow,
                                            tv.v.begin() + (dstRowRank + 1) * Rloc * perRow);
          tv.v = std::move(sub);
          tv.shape[0] = Rloc;
        } else if (tv.kind == TV::Scal && tv.shape.size() == 1 && int64_t(tv.v.size()) == R) {
          SmallVector<SmallVector<Value>> sub(tv.v.begin() + dstRowRank * Rloc,
                                            tv.v.begin() + (dstRowRank + 1) * Rloc);
          tv.v = std::move(sub);
          tv.shape = {Rloc};
        } else if (tv.kind == TV::Lanes && tv.shape.size() == 1) {
          auto sr = slice(main, tv, {dstRowRank * Rloc}, {(dstRowRank + 1) * Rloc}, {R}, {Rloc});
          if (succeeded(sr))
            tv = *sr;
        }
      }
      return tv;
    };
    const ShardedTV &stv = shardedEnv.at(v);
    if (stv.hostReplicated)
      return sliceRowsIfNeeded(stv.shards[0], stv.info, expect, g);
    if (stv.mesh != meshName) {
      int64_t srcEp = std::max<int64_t>(1, stv.info.ep), srcCp = std::max<int64_t>(1, stv.info.cp),
              srcT = std::max<int64_t>(1, stv.info.tp), srcDp = std::max<int64_t>(1, stv.info.dp);
      bool srcRowSharded =
          (srcDp > 1 && stv.info.dpDim == 0) || (stv.info.prefillCp && srcCp > 1 && stv.info.cpDim == 0);
      int64_t srcRowPar = srcRowSharded ? (stv.info.prefillCp ? srcCp : srcDp) : 1;
      int64_t dstEp = std::max<int64_t>(1, expect.ep), dstCp = std::max<int64_t>(1, expect.cp),
              dstT = std::max<int64_t>(1, expect.tp), dstDp = std::max<int64_t>(1, expect.dp);
      bool dstRowSharded =
          (dstDp > 1 && expect.dpDim == 0) || (expect.prefillCp && dstCp > 1 && expect.cpDim == 0);
      int64_t dstRowPar = dstRowSharded ? (expect.prefillCp ? dstCp : dstDp) : 1;
      MeshCoords dstMc = coordsOf(g, dstEp, dstCp, dstT);
      int64_t dstRowRank = dstRowSharded ? (expect.prefillCp ? dstMc.c : dstMc.d) : 0;

      if (srcRowPar > 1 && !dstRowSharded) {
        TV merged;
        for (int64_t rk = 0; rk < srcRowPar; ++rk) {
          int64_t srcIdx = -1;
          for (size_t idx = 0; idx < stv.shards.size(); ++idx) {
            MeshCoords smc = coordsOf(int64_t(idx), srcEp, srcCp, srcT);
            int64_t sRk = stv.info.prefillCp ? smc.c : smc.d;
            if (sRk == rk && (stv.shards[idx].kind != TV::Lanes || !stv.shards[idx].v.empty())) {
              srcIdx = int64_t(idx);
              break;
            }
          }
          const TV &sh = stv.shards[srcIdx >= 0 ? srcIdx : 0];
          if (rk == 0) {
            merged = sh;
          } else {
            merged.v.append(sh.v.begin(), sh.v.end());
          }
        }
        if (!merged.shape.empty())
          merged.shape[0] = R;
        return merged;
      }

      if (srcRowPar > 1 && dstRowSharded && srcRowPar == dstRowPar) {
        SmallVector<int64_t, 8> matching;
        for (size_t idx = 0; idx < stv.shards.size(); ++idx) {
          MeshCoords smc = coordsOf(int64_t(idx), srcEp, srcCp, srcT);
          int64_t sRk = stv.info.prefillCp ? smc.c : smc.d;
          if (sRk == dstRowRank && (stv.shards[idx].kind != TV::Lanes || !stv.shards[idx].v.empty()))
            matching.push_back(int64_t(idx));
        }
        if (!matching.empty())
          return stv.shards[matching[g % int64_t(matching.size())]];
      }

      TV picked = stv.shards[0];
      if (stv.info.kind == ShardInfo::Replicated && stv.shards.size() > 1) {
        ArrayRef<int64_t> dstChips = meshChipsOf(meshName);
        if (!stv.chips.empty() && !dstChips.empty()) {
          int64_t n0 = stv.chips[0] / 8, n1 = dstChips[0] / 8;
          bool allSame = (n0 == n1);
          for (int64_t c : stv.chips)
            allSame &= (c / 8 == n0);
          for (int64_t c : dstChips)
            allSame &= (c / 8 == n0);
          if (allSame) {
            picked = stv.shards[g % stv.shards.size()];
          } else {
            auto containsNode = [](const SmallVectorImpl<int64_t> &vec, int64_t val) {
              for (int64_t x : vec)
                if (x == val)
                  return true;
              return false;
            };
            int64_t dstChip = dstChips[g % int64_t(dstChips.size())];
            int64_t dstNode = dstChip / 8;
            SmallVector<int64_t, 8> srcNodes, dstNodes;
            for (int64_t c : stv.chips) {
              int64_t nd = c / 8;
              if (!containsNode(srcNodes, nd))
                srcNodes.push_back(nd);
            }
            for (int64_t c : dstChips) {
              int64_t nd = c / 8;
              if (!containsNode(dstNodes, nd))
                dstNodes.push_back(nd);
            }
            if (containsNode(srcNodes, dstNode)) {
              SmallVector<int64_t, 8> sameNodeIdxs;
              for (size_t idx = 0; idx < stv.chips.size(); ++idx)
                if (stv.chips[idx] / 8 == dstNode)
                  sameNodeIdxs.push_back(int64_t(idx));
              picked = stv.shards[sameNodeIdxs[g % int64_t(sameNodeIdxs.size())]];
            } else {
              int64_t dIdx = 0;
              for (size_t i = 0; i < dstNodes.size(); ++i)
                if (dstNodes[i] == dstNode) {
                  dIdx = int64_t(i);
                  break;
                }
              int64_t srcNode = srcNodes[dIdx % int64_t(srcNodes.size())];
              int64_t maxChip = 0;
              for (const auto &kv : meshMap)
                for (int64_t c : kv.getValue().chips)
                  maxChip = std::max(maxChip, c);
              int64_t N = (maxChip + 8) / 8;
              int64_t srcIdx = -1;
              if (N > 1 && srcNode != dstNode) {
                int64_t p = (dstNode - srcNode - 1 + N) % N;
                if (p < N - 1 && p < 32) {
                  int64_t exitChip = 8 * srcNode + p / 4;
                  for (size_t idx = 0; idx < stv.chips.size(); ++idx)
                    if (stv.chips[idx] == exitChip) {
                      srcIdx = int64_t(idx);
                      break;
                    }
                }
              }
              if (srcIdx < 0) {
                srcIdx = 0;
                for (size_t idx = 0; idx < stv.chips.size(); ++idx)
                  if (stv.chips[idx] / 8 == srcNode) {
                    srcIdx = int64_t(idx);
                    break;
                  }
              }
              picked = stv.shards[srcIdx];
            }
          }
        }
      }
      return sliceRowsIfNeeded(std::move(picked), stv.info, expect, g);
    }
    return sliceRowsIfNeeded(stv.shards[g], stv.info, expect, g);
  };

  auto wrapSharded = [&](Value v, const ShardInfo &sv, StringRef meshName,
                         ArrayRef<int64_t> chips, int64_t stage) -> ShardedTV {
    // Runtime tensor arguments are represented lazily in runtimeRaw. Their
    // scalar-metadata placeholder is not a materialized vector result.
    if (!runtimeRaw.count(v))
      if (auto it = shardedEnv.find(v); it != shardedEnv.end())
        return it->second;
    ShardedTV stv;
    stv.mesh = meshName.str();
    stv.chips.assign(chips.begin(), chips.end());
    stv.info = sv;
    bool rowSh = (sv.dp > 1 && sv.dpDim == 0) || (sv.prefillCp && sv.cpDim == 0);
    if (!rowSh && sv.kind == ShardInfo::Replicated) {
      stv.hostReplicated = true;
      ChipScope cs(*this, multiChipMode ? chips[0] : -1, stage);
      stv.shards.push_back(getVal(v, sv, meshName, chips.size(), 0));
    } else {
      for (size_t g = 0; g < chips.size(); ++g) {
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stage);
        stv.shards.push_back(getVal(v, sv, meshName, chips.size(), g));
      }
    }
    return stv;
  };

  ChipStamper stamper(*this);
  ListenerGuard lg(b, multiChipMode ? &stamper : nullptr);

  for (Operation &op : main.getBody().front()) {
    int64_t stId = defaultStage;
    if (auto sa = op.getAttrOfType<IntegerAttr>("tsp_part.stage"))
      stId = sa.getInt();
    if (isa<func::ReturnOp>(op)) {
      SmallVector<Value> outs;
      for (unsigned k : rowResults) {
        Value rv = ret.getOperand(k);
        Type resultElement = cast<RankedTensorType>(rv.getType()).getElementType();
        auto publicValue = [&](Value value) { return resultElement.isF16() ? to16(value) : to32(value); };
        ShardInfo info = shardOfVal(rv, stId);
        ShardedTV stv = wrapSharded(rv, info, info.mesh, meshChipsOf(info.mesh), stId);
        int64_t rst = stId;
        if (Operation *def = rv.getDefiningOp())
          if (auto sa = def->getAttrOfType<IntegerAttr>("tsp_part.stage"))
            rst = sa.getInt();
        int64_t rEp = std::max<int64_t>(1, stv.info.ep), rCp = std::max<int64_t>(1, stv.info.cp),
                rT = std::max<int64_t>(1, stv.info.tp), rDp = std::max<int64_t>(1, stv.info.dp);
        bool rowShardedRet =
            (rDp > 1 && stv.info.dpDim == 0) || (stv.info.prefillCp && rCp > 1 && stv.info.cpDim == 0);
        int64_t rowPar = rowShardedRet ? (stv.info.prefillCp ? rCp : rDp) : 1;
        int64_t Rloc = R / rowPar;
        bool colShardedRet = (stv.info.kind == ShardInfo::VocabSplits && stv.info.offsets.size() > 1) ||
                           (stv.info.kind == ShardInfo::Sharded && stv.info.dim == 1 && rT > 1);
        if (colShardedRet) {
          SmallVector<int64_t> colOffsets, colSizes;
          if (stv.info.kind == ShardInfo::VocabSplits && stv.info.offsets.size() > 1) {
            colOffsets.assign(stv.info.offsets.begin(), stv.info.offsets.end());
            colSizes.assign(stv.info.sizes.begin(), stv.info.sizes.end());
          } else {
            int64_t sz = fullOf(rv)[1] / rT;
            for (int64_t t = 0; t < rT; ++t) {
              colOffsets.push_back(t * sz);
              colSizes.push_back(sz);
            }
          }
          int64_t Vp = int64_t(colOffsets.size());
          bool vlAligned = true;
          for (int64_t off : colOffsets)
            if (off % vectorWidth() != 0)
              vlAligned = false;
          if (vlAligned) {
            for (size_t g = 0; g < stv.shards.size(); ++g) {
              ChipScope cs(*this, multiChipMode ? stv.chips[g] : -1, rst);
              cleanTV(stv.shards[g]);
            }
            for (int64_t r = 0; r < R; ++r) {
              int64_t rRank = rowShardedRet ? (r / Rloc) : 0, rl = rowShardedRet ? (r % Rloc) : r;
              for (int64_t vIdx = 0; vIdx < Vp; ++vIdx) {
                int64_t g = rowShardedRet
                                ? (stv.info.prefillCp ? index4D(0, 0, rRank, vIdx, rEp, rCp, rT)
                                                      : index4D(rRank, 0, 0, vIdx, rEp, rCp, rT))
                                : (stv.info.kind == ShardInfo::VocabSplits ? vIdx : index4D(0, 0, 0, vIdx, rEp, rCp, rT));
                ChipScope cs(*this, multiChipMode ? stv.chips[g] : -1, rst);
                for (Value v : stv.shards[g].v[rl])
                  outs.push_back(publicValue(v));
              }
            }
          } else {
            int64_t V = fullOf(rv)[1];
            for (int64_t r = 0; r < R; ++r) {
              int64_t rRank = rowShardedRet ? (r / Rloc) : 0, rl = rowShardedRet ? (r % Rloc) : r;
              int64_t baseG = rowShardedRet
                                    ? (stv.info.prefillCp ? index4D(0, 0, rRank, 0, rEp, rCp, rT)
                                                          : index4D(rRank, 0, 0, 0, rEp, rCp, rT))
                                    : 0;
              ChipScope cs(*this, multiChipMode ? stv.chips[baseG] : -1, rst);
              Value zero = resultElement.isInteger(32)
                  ? (Value)arith::ConstantOp::create(b, loc, DenseElementsAttr::get(VectorType::get({vectorWidth()}, resultElement), b.getI32IntegerAttr(0)))
                  : splat(0.0, resultElement.isF16());
              SmallVector<Value> assembled(chunks(V), zero);
              for (int64_t vIdx = 0; vIdx < Vp; ++vIdx) {
                int64_t g = rowShardedRet
                                ? (stv.info.prefillCp ? index4D(0, 0, rRank, vIdx, rEp, rCp, rT)
                                                      : index4D(rRank, 0, 0, vIdx, rEp, rCp, rT))
                                : (stv.info.kind == ShardInfo::VocabSplits ? vIdx : index4D(0, 0, 0, vIdx, rEp, rCp, rT));
                int64_t off = colOffsets[vIdx], sz = colSizes[vIdx];
                for (int64_t f = 0; f < sz;) {
                  int64_t sj = f / vectorWidth(), sl = f % vectorWidth();
                  int64_t dst = off + f, dj = dst / vectorWidth(), dl = dst % vectorWidth();
                  int64_t len = std::min({sz - f, vectorWidth() - sl, vectorWidth() - dl});
                  Value shifted = shiftBy(publicValue(stv.shards[g].v[rl][sj]), dl - sl);
                  assembled[dj] = arith::SelectOp::create(b, loc, rangeMask(dl, dl + len), shifted, assembled[dj]);
                  f += len;
                }
              }
              for (Value v : assembled)
                outs.push_back(v);
            }
          }
        } else if (rowShardedRet && !stv.hostReplicated) {
          SmallVector<TV, 0> cleaned(stv.shards.size());
          SmallVector<bool> doneClean(stv.shards.size(), false);
          for (int64_t r = 0; r < R; ++r) {
            int64_t rRank = r / Rloc, rl = r % Rloc;
            int64_t g = stv.info.prefillCp ? index4D(0, 0, rRank, 0, rEp, rCp, rT)
                                           : index4D(rRank, 0, 0, 0, rEp, rCp, rT);
            ChipScope cs(*this, multiChipMode ? stv.chips[g] : -1, rst);
            if (!doneClean[g]) {
              auto x = resultRows(&op, stv.shards[g], Rloc, fullOf(rv)[1]);
              if (failed(x))
                return failure();
              cleaned[g] = *x;
              cleanTV(cleaned[g]);
              doneClean[g] = true;
            }
            for (Value v : cleaned[g].v[rl])
              outs.push_back(publicValue(v));
          }
        } else {
          ChipScope cs(*this, multiChipMode ? stv.chips[0] : -1, rst);
          auto x = resultRows(&op, stv.shards[0], R, fullOf(rv)[1]);
          if (failed(x))
            return failure();
          TV rr = *x;
          cleanTV(rr);
          for (auto &row : rr.v)
            for (Value v : row)
              outs.push_back(publicValue(v));
        }
      }
      func::ReturnOp::create(b, loc, outs);
      continue;
    }

    ShardInfo sOut = parseShardInfo(op.getAttr("tsp_part.sharding"), op.getAttr("tsp_part.lineage"), stId);
    StringRef meshName = sOut.mesh;
    ArrayRef<int64_t> chips = meshChipsOf(meshName);
    int64_t P = int64_t(chips.size());
    int64_t T = std::max<int64_t>(1, sOut.tp);
    int64_t Ep = std::max<int64_t>(1, sOut.ep);
    int64_t Cp = std::max<int64_t>(1, sOut.cp);
    int64_t Dp = std::max<int64_t>(1, sOut.dp);
    bool isPrefillCp = (stId >= 0 && stId < int64_t(stageTemplate.size()) && stageTemplate[stId] == "prefill_cp");
    bool isDpAttn = (stId >= 0 && stId < int64_t(stageTemplate.size()) && stageTemplate[stId] == "dp_attn");
    auto activeChip = [&](int64_t g) -> bool {
      MeshCoords mc = coordsOf(g, Ep, Cp, T);
      if (sOut.ownerTpRank >= 0 && mc.t != sOut.ownerTpRank)
        return false;
      if (sOut.ownerDpRank >= 0 && (isPrefillCp ? mc.c : mc.d) != sOut.ownerDpRank)
        return false;
      return true;
    };

    if (auto c = dyn_cast<shlo::ConstantOp>(op)) {
      auto attr = dyn_cast<DenseElementsAttr>(c.getValue());
      if (attr && !attr.isSplat() && P > 1)
        return c.emitOpError("nonuniform inline constants currently require a single-chip stage; use a resident weight for sharded data");
      auto value = constantTV(c);
      if (failed(value))
        return failure();
      ShardedTV stv;
      stv.mesh = meshName.str();
      stv.chips.assign(chips.begin(), chips.end());
      stv.hostReplicated = true;
      stv.info = sOut;
      stv.shards.push_back(*value);
      shardedEnv[c.getResult()] = std::move(stv);
      continue;
    }

    ShardedTV outStv;
    outStv.mesh = meshName.str();
    outStv.chips.assign(chips.begin(), chips.end());
    outStv.info = sOut;
    bool sparseShards = (sOut.ownerTpRank >= 0 || sOut.ownerDpRank >= 0);
    if (sparseShards)
      outStv.shards.resize(P);
    auto emitShard = [&](int64_t g, TV tv) {
      if (sparseShards)
        outStv.shards[g] = std::move(tv);
      else
        outStv.shards.push_back(std::move(tv));
    };


    if (auto s = dyn_cast<shlo::SliceOp>(op)) {
      bool strided = llvm::any_of(s.getStrides(), [](int64_t stride) { return stride != 1; });
      ShardInfo sIn = shardOfVal(s.getOperand(), stId);
      Shape gIn = fullOf(s.getOperand()), gOut = fullOf(s.getResult());
      ArrayRef<int64_t> sts = s.getStartIndices(), lims = s.getLimitIndices();
      if (sIn.kind == ShardInfo::Replicated && runtimeRaw.count(s.getOperand()) &&
          (sOut.kind == ShardInfo::Sharded || sOut.kind == ShardInfo::HeadRep) && sOut.dim == 1 &&
          gIn.size() == 3 && sts[1] == 0 && lims[1] == gIn[1])
        sIn = sOut;
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        TV inTV = getVal(s.getOperand(), sIn, meshName, P, g);
        if (strided) {
          if (localFullShape(gIn, sIn, g) != gIn || localFullShape(gOut, sOut, g) != gOut)
            return s.emitOpError("strided slice requires replicated source and output layouts");
          auto result = slice(&op, inTV, sts, lims, gIn, gOut, s.getStrides());
          if (failed(result)) return failure();
          emitShard(g, *result);
        } else if (sIn.kind == ShardInfo::Segmented && sIn.dim >= 0 &&
            (sts[sIn.dim] != 0 || lims[sIn.dim] != gIn[sIn.dim])) {
          int64_t off = 0, localOff = 0, localLen = 0;
          bool found = false;
          for (size_t k = 0; k < sIn.segs.size(); ++k) {
            int64_t kLoc = sIn.segs[k] / std::min(T, sIn.segHeads[k]);
            if (sts[sIn.dim] == off && lims[sIn.dim] == off + sIn.segs[k]) {
              localLen = kLoc;
              found = true;
              break;
            }
            off += sIn.segs[k];
            localOff += kLoc;
          }
          if (!found)
            return s.emitOpError("segmented slice does not align with declared segments");
          Shape lIn = localFullShape(gIn, sIn, g), lOut = localFullShape(gOut, sOut, g);
          Shape stLoc(sts.begin(), sts.end()), limLoc(lims.begin(), lims.end());
          bool inRowSharded = (sIn.dp > 1 && sIn.dpDim == 0) || (sIn.prefillCp && sIn.cpDim == 0);
          bool rebasedRow = false;
          if (inTV.kind != TV::Int && sOut.ownerDpRank >= 0 && inRowSharded &&
              (sts[0] != 0 || lims[0] != gIn[0])) {
            MeshCoords mc =
                coordsOf(g, std::max<int64_t>(1, sIn.ep), std::max<int64_t>(1, sIn.cp), std::max<int64_t>(1, sIn.tp));
            int64_t rRank = sIn.prefillCp ? mc.c : mc.d;
            stLoc[0] -= rRank * lIn[0];
            limLoc[0] -= rRank * lIn[0];
            rebasedRow = true;
          }
          for (size_t d = 0; d < gIn.size(); ++d)
            if (int64_t(d) != sIn.dim && !(rebasedRow && d == 0) && sts[d] == 0 && lims[d] == gIn[d])
              limLoc[d] = lIn[d];
          stLoc[sIn.dim] = localOff;
          limLoc[sIn.dim] = localOff + localLen;
          for (size_t d = 0; d < lOut.size(); ++d)
            if (stLoc[d] < 0 || limLoc[d] > lIn[d] || (limLoc[d] - stLoc[d]) != lOut[d])
              return s.emitOpError("segmented slice local bounds mismatch on dim ") << d;
          auto sr = slice(&op, inTV, stLoc, limLoc, lIn, lOut);
          if (failed(sr))
            return failure();
          emitShard(g, *sr);
        } else if (inTV.kind == TV::Res && sIn.kind == ShardInfo::Replicated &&
                   (sOut.kind == ShardInfo::Sharded || sOut.kind == ShardInfo::HeadRep ||
                    sOut.kind == ShardInfo::VocabSplits)) {
          auto sr = slice(&op, inTV, sts, lims, gIn, gOut);
          if (failed(sr))
            return failure();
          emitShard(g, sliceWeightTV(*sr, sOut, g));
        } else {
          Shape lIn = localFullShape(gIn, sIn, g), lOut = localFullShape(gOut, sOut, g);
          Shape stLoc(sts.begin(), sts.end()), limLoc(lims.begin(), lims.end());
          bool rebased = false, rebasedRow = false;
          int64_t sInT = std::max<int64_t>(1, sIn.tp);
          if (sOut.ownerTpRank >= 0 && (sIn.kind == ShardInfo::Sharded || sIn.kind == ShardInfo::HeadRep) &&
              sIn.dim >= 0 && sInT > 1 && (sts[sIn.dim] != 0 || lims[sIn.dim] != gIn[sIn.dim])) {
            int64_t locDim = lIn[sIn.dim];
            int64_t tRank = g % sInT;
            stLoc[sIn.dim] -= tRank * locDim;
            limLoc[sIn.dim] -= tRank * locDim;
            rebased = true;
          }
          bool inRowSharded = (sIn.dp > 1 && sIn.dpDim == 0) || (sIn.prefillCp && sIn.cpDim == 0);
          if (inTV.kind != TV::Int && sOut.ownerDpRank >= 0 && inRowSharded &&
              (sts[0] != 0 || lims[0] != gIn[0])) {
            MeshCoords mc = coordsOf(g, std::max<int64_t>(1, sIn.ep), std::max<int64_t>(1, sIn.cp), sInT);
            int64_t rRank = sIn.prefillCp ? mc.c : mc.d;
            stLoc[0] -= rRank * lIn[0];
            limLoc[0] -= rRank * lIn[0];
            rebasedRow = true;
          }
          for (size_t d = 0; d < gIn.size(); ++d)
            if (!(rebased && int64_t(d) == sIn.dim) && !(rebasedRow && d == 0) &&
                sts[d] == 0 && lims[d] == gIn[d])
              limLoc[d] = lIn[d];
          if (inTV.kind != TV::Int && sIn.kind == ShardInfo::Replicated &&
              (sOut.kind == ShardInfo::Sharded || sOut.kind == ShardInfo::HeadRep ||
               sOut.kind == ShardInfo::VocabSplits) &&
              sOut.dim >= 0 && sOut.dim != sIn.dpDim && sOut.dim != sIn.cpDim) {
            int64_t sd = sOut.dim;
            int64_t span = limLoc[sd] - stLoc[sd];
            int64_t outT = std::max<int64_t>(1, sOut.tp);
            MeshCoords outMc = coordsOf(g, std::max<int64_t>(1, sOut.ep), std::max<int64_t>(1, sOut.cp), outT);
            int64_t off = 0, sz = span;
            if (sOut.kind == ShardInfo::VocabSplits && !sOut.offsets.empty()) {
              int64_t vIdx = outMc.t % int64_t(sOut.offsets.size());
              off = sOut.offsets[vIdx];
              sz = sOut.sizes[vIdx];
            } else if (sOut.kind == ShardInfo::HeadRep && outT > 1) {
              sz = span / sOut.heads;
              off = (outMc.t / sOut.rep) * sz;
            } else if (sOut.kind == ShardInfo::Sharded && outT > 1) {
              sz = span / outT;
              off = outMc.t * sz;
            }
            stLoc[sd] += off;
            limLoc[sd] = stLoc[sd] + sz;
          }
          if (inTV.kind != TV::Int) {
            for (size_t d = 0; d < lOut.size(); ++d)
              if (stLoc[d] < 0 || limLoc[d] > lIn[d] || (limLoc[d] - stLoc[d]) != lOut[d])
                return s.emitOpError("sharded slice local bounds mismatch on dim ") << d;
          }
          auto sr = slice(&op, inTV, stLoc, limLoc, lIn, lOut);
          if (failed(sr))
            return failure();
          emitShard(g, *sr);
        }
      }
    } else if (auto cv = dyn_cast<shlo::ConvertOp>(op)) {
      ShardInfo sIn = operandShard(cv.getOperand(), stId, sOut, fullOf(cv.getResult()));
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        auto converted = convertTV(cv, getVal(cv.getOperand(), sIn, meshName, P, g),
                                   localFullShape(fullOf(cv.getResult()), sOut, g));
        if (failed(converted))
          return failure();
        emitShard(g, *converted);
      }
    } else if (auto tr = dyn_cast<shlo::TransposeOp>(op)) {
      if (fusedReshapeChainOps.contains(&op))
        continue;
      ShardInfo sIn = shardOfVal(tr.getOperand(), stId);
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        auto result = transposeTV(&op, getVal(tr.getOperand(), sIn, meshName, P, g),
                                  localFullShape(fullOf(tr.getOperand()), sIn, g),
                                  localFullShape(fullOf(tr.getResult()), sOut, g), tr.getPermutation());
        if (failed(result))
          return failure();
        emitShard(g, *result);
      }
    } else if (auto rv = dyn_cast<shlo::ReverseOp>(op)) {
      ShardInfo sIn = shardOfVal(rv.getOperand(), stId);
      Shape full = fullOf(rv.getOperand());
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g)) continue;
        if (localFullShape(full, sIn, g) != full || localFullShape(full, sOut, g) != full)
          return rv.emitOpError("reverse requires replicated local tensor shapes");
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        auto result = reverseTV(rv, getVal(rv.getOperand(), sIn, meshName, P, g), full);
        if (failed(result)) return failure();
        emitShard(g, *result);
      }
    } else if (auto bc = dyn_cast<shlo::BroadcastInDimOp>(op)) {
      ShardInfo sIn = shardOfVal(bc.getOperand(), stId);
      Shape gIn = fullOf(bc.getOperand()), gOut = fullOf(bc.getResult());
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        TV x = getVal(bc.getOperand(), sIn, meshName, P, g);
        Shape lIn = localFullShape(gIn, sIn, g), lOut = localFullShape(gOut, sOut, g);
        if (x.kind == TV::Const)
          x.shape = core(lIn);
        auto br = broadcast(&op, x, lIn, lOut, bc.getBroadcastDimensions());
        if (failed(br))
          return failure();
        emitShard(g, *br);
      }
    } else if (auto rs = dyn_cast<shlo::ReshapeOp>(op)) {
      auto stageOf = [&](Operation *o) -> int64_t {
        if (auto sa = o->getAttrOfType<IntegerAttr>("tsp_part.stage"))
          return sa.getInt();
        return defaultStage;
      };
      if (fusedReshapeChainOps.contains(&op)) {
        if (auto tr = rs.getOperand().getDefiningOp<shlo::TransposeOp>()) {
          if (auto rs1 = tr.getOperand().getDefiningOp<shlo::ReshapeOp>()) {
            ShardInfo sOrig = shardOfVal(rs1.getOperand(), stId);
            ChipScope cs(*this, multiChipMode ? chips[0] : -1, stId);
            TV origX = getVal(rs1.getOperand(), sOrig, meshName, P, 0);
            Shape inFull = fullOf(rs1.getResult()), trOut = fullOf(tr.getResult()), outFull = fullOf(rs.getResult());
            auto fin = transposeReshapedTV(&op, origX, inFull, trOut, outFull, tr.getPermutation());
            if (failed(fin))
              return failure();
            emitShard(0, *fin);
            continue;
          }
        }
      }
      if (!multiChipMode && P == 1 && sOut.kind == ShardInfo::Replicated && rs.getResult().hasOneUse()) {
        if (auto tr = dyn_cast<shlo::TransposeOp>(*rs.getResult().getUsers().begin());
            tr && tr.getResult().hasOneUse() && tr->getBlock() == op.getBlock() &&
            stageOf(tr) == stId) {
          if (auto rs2 = dyn_cast<shlo::ReshapeOp>(*tr.getResult().getUsers().begin());
              rs2 && rs2->getBlock() == op.getBlock() && stageOf(rs2) == stId) {
            ShardInfo sOrig = shardOfVal(rs.getOperand(), stId);
            ShardInfo sTr = parseShardInfo(tr->getAttr("tsp_part.sharding"), tr->getAttr("tsp_part.lineage"), stId);
            ShardInfo sOut2 = parseShardInfo(rs2->getAttr("tsp_part.sharding"), rs2->getAttr("tsp_part.lineage"), stId);
            Shape s0 = fullOf(rs.getOperand()), s1 = fullOf(rs.getResult()),
                  s2 = fullOf(tr.getResult()), s3 = fullOf(rs2.getResult());
            if (sOrig.kind == ShardInfo::Replicated && sTr.kind == ShardInfo::Replicated &&
                sOut2.kind == ShardInfo::Replicated && prod(s0) == prod(s1) && prod(s1) == prod(s2) &&
                prod(s2) == prod(s3)) {
              fusedReshapeChainOps.insert(&op);
              fusedReshapeChainOps.insert(tr.getOperation());
              fusedReshapeChainOps.insert(rs2.getOperation());
              continue;
            }
          }
        }
      }
      ShardInfo sIn = shardOfVal(rs.getOperand(), stId);
      Shape gOut = fullOf(rs.getResult());
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        TV x = getVal(rs.getOperand(), sIn, meshName, P, g);
        Shape lOut = localFullShape(gOut, sOut, g);
        if (sIn.kind == ShardInfo::HeadRep && sOut.kind == ShardInfo::Sharded && T > 1) {
          Shape lOutC = core(lOut);
          int64_t lead = lOutC.size() > 1 ? prod(ArrayRef<int64_t>(lOutC).drop_back()) : 1;
          int64_t subW = lOutC.back(), fullW = subW * sIn.rep;
          int64_t subIdx = (g % T) % sIn.rep;
          auto flat = reshape(&op, x, {lead, fullW});
          if (failed(flat))
            return failure();
          auto sl = slice(&op, *flat, {0, subIdx * subW}, {lead, (subIdx + 1) * subW}, {lead, fullW}, {lead, subW});
          if (failed(sl))
            return failure();
          auto fin = reshape(&op, *sl, lOutC);
          if (failed(fin))
            return failure();
          emitShard(g, *fin);
        } else {
          auto rr = reshape(&op, x, core(lOut));
          if (failed(rr))
            return failure();
          emitShard(g, *rr);
        }
      }
    } else if (auto cc = dyn_cast<shlo::ConcatenateOp>(op)) {
      Shape gOut = fullOf(cc.getResult());
      int64_t cdim = cc.getDimension();
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        SmallVector<TV, 4> xs;
        SmallVector<Shape, 4> inFulls;
        bool allRep = true, anyRowOwner = false;
        MeshCoords mc = coordsOf(g, Ep, Cp, T);
        int64_t tRank = mc.t, rRank = isPrefillCp ? mc.c : mc.d;
        for (Value v : cc.getInputs()) {
          ShardInfo sv = shardOfVal(v, stId);
          if (cdim == 0 && sv.ownerDpRank >= 0) {
            anyRowOwner = true;
            if (sv.ownerDpRank != rRank)
              continue;
          }
          if (sOut.branchConcat && sv.ownerTpRank >= 0 && sv.ownerTpRank != tRank)
            continue;
          allRep &= (sv.kind == ShardInfo::Replicated);
          xs.push_back(getVal(v, sv, meshName, P, g));
          inFulls.push_back(localFullShape(fullOf(v), sv, g));
        }
        Shape lOut = localFullShape(gOut, sOut, g);
        if (sOut.kind == ShardInfo::Sharded && sOut.dim == cdim && T > 1 && allRep && !sOut.branchConcat &&
            !anyRowOwner) {
          auto cr = concatTV(cc, std::move(xs), inFulls, gOut);
          if (failed(cr))
            return failure();
          SmallVector<int64_t> starts(gOut.size(), 0), limits = lOut;
          starts[cdim] = tRank * lOut[cdim];
          limits[cdim] = (tRank + 1) * lOut[cdim];
          auto sr = slice(&op, *cr, starts, limits, gOut, lOut);
          if (failed(sr))
            return failure();
          emitShard(g, *sr);
        } else {
          auto cr = concatTV(cc, std::move(xs), inFulls, lOut);
          if (failed(cr))
            return failure();
          emitShard(g, *cr);
        }
      }
    } else if (auto dg = dyn_cast<shlo::DotGeneralOp>(op)) {
      ShardInfo sL = shardOfVal(dg.getLhs(), stId), sR = shardOfVal(dg.getRhs(), stId);
      Shape gL = fullOf(dg.getLhs()), gR = fullOf(dg.getRhs()), gO = fullOf(dg.getResult());
      if (sOut.rowParallel) {
        ShardedTV lhsStv = wrapSharded(dg.getLhs(), sL, meshName, chips, stId);
        ShardedTV rhsStv;
        rhsStv.mesh = meshName.str();
        rhsStv.chips.assign(chips.begin(), chips.end());
        rhsStv.info = sR;
        for (int64_t g = 0; g < P; ++g)
          rhsStv.shards.push_back(getVal(dg.getRhs(), sR, meshName, P, g));
        int64_t Rloc = localFullShape(gO, sOut, 0)[0];
        auto lr = linearCanonical(dg, chips, stId, meshName, Dp, Ep, Cp, T, lhsStv, rhsStv, Rloc);
        if (failed(lr))
          return failure();
        outStv = std::move(*lr);
        outStv.info = sOut;
        outStv.info.rowParallel = true;
      } else if (sOut.kind == ShardInfo::Segmented) {
        TV Wbase = getVal(dg.getRhs(), sR, meshName, P, 0);
        if (Wbase.kind != TV::Res)
          return dg.emitOpError("segmented dot_general rhs must be a resident weight");
        for (int64_t g = 0; g < P; ++g) {
          if (!activeChip(g))
            continue;
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          TV xIn = getVal(dg.getLhs(), sL, meshName, P, g);
          auto xl = asLanes(&op, xIn);
          if (failed(xl))
            return failure();
          int64_t Rloc = localFullShape(gO, sOut, g)[0];
          SmallVector<TV, 3> parts;
          int64_t totalCols = 0;
          for (size_t seg = 0; seg < sOut.segs.size(); ++seg) {
            auto [sOff, sLen] = segWindow(sOut, g, int(seg));
            TV Wseg = Wbase;
            Wseg.row0 += sOff;
            Wseg.rows = sLen;
            Wseg.shape = {sLen, Wseg.cols};
            TV part = linear(*xl, Wseg);
            parts.push_back(part);
            totalCols += sLen;
          }
          SmallVector<LanePiece> pieces;
          for (int64_t p = 0, at = 0; p < int64_t(parts.size()); at += parts[p].n(), ++p)
            pieces.push_back({p, 0, at, parts[p].n()});
          emitShard(g, placeLanes(parts, pieces, {Rloc, totalCols}));
        }
      } else {
        for (int64_t g = 0; g < P; ++g) {
          if (!activeChip(g))
            continue;
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          TV lhs = getVal(dg.getLhs(), sL, meshName, P, g);
          TV rhs = getVal(dg.getRhs(), sR, meshName, P, g);
          Shape lL = localFullShape(gL, sL, g), lR = localFullShape(gR, sR, g);
          Shape lO = localFullShape(gO, sOut, g), lOc = core(lO);
          // The operands and the result of a product must be split alike, or a chip would combine parts that do not meet.
          auto dims = dg.getDotDimensionNumbers();
          SmallVector<int64_t> expected;
          bool agree = true;
          for (auto [l, r] : llvm::zip_equal(dims.getLhsBatchingDimensions(), dims.getRhsBatchingDimensions())) {
            agree &= lL[l] == lR[r];
            expected.push_back(lL[l]);
          }
          for (auto [l, r] : llvm::zip_equal(dims.getLhsContractingDimensions(), dims.getRhsContractingDimensions()))
            agree &= lL[l] == lR[r];
          for (int64_t d = 0; d < int64_t(lL.size()); ++d)
            if (!llvm::is_contained(dims.getLhsBatchingDimensions(), d) && !llvm::is_contained(dims.getLhsContractingDimensions(), d))
              expected.push_back(lL[d]);
          for (int64_t d = 0; d < int64_t(lR.size()); ++d)
            if (!llvm::is_contained(dims.getRhsBatchingDimensions(), d) && !llvm::is_contained(dims.getRhsContractingDimensions(), d))
              expected.push_back(lR[d]);
          if (!agree || ArrayRef<int64_t>(expected) != ArrayRef<int64_t>(lO))
            return dg.emitOpError("dot_general has operands and a result that are split differently");
          auto dr = dotTV(dg, lhs, rhs, lL, lR, lOc);
          if (failed(dr))
            return failure();
          emitShard(g, *dr);
        }
      }
    } else if (auto rd = dyn_cast<shlo::ReduceOp>(op)) {
      ShardInfo sIn = shardOfVal(rd.getInputs()[0], stId);
      Shape gIn = fullOf(rd.getInputs()[0]), gOut = fullOf(rd.getResult(0));
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        TV x = getVal(rd.getInputs()[0], sIn, meshName, P, g);
        Shape lIn = localFullShape(gIn, sIn, g), lOc = core(localFullShape(gOut, sOut, g));
        auto rr = reduceTV(rd, x, lIn, lOc);
        if (failed(rr))
          return failure();
        emitShard(g, *rr);
      }
    } else if (auto cp = dyn_cast<shlo::CompositeOp>(op)) {
      StringRef name = tspc::servingName(cp.getName());
      if (name == "read_rows") {
        // A table that is split by its rows (the weight of a vocabulary-parallel head, for example) is read on each chip
        // that holds the row; the other chips add -0.0, which leaves every value as it is.
        Shape gT = fullOf(cp.getOperand(0)), gI = fullOf(cp.getOperand(1)), gO = fullOf(cp.getResult(0));
        auto tableShard = shardOfVal(cp.getOperand(0), stId), indexShard = operandShard(cp.getOperand(1), stId, sOut, gO);
        bool splitRows = lanesSplit(tableShard, 0);
        SmallVector<TV, 0> outputs(P);
        for (int64_t g = 0; g < P; ++g) {
          if (!activeChip(g)) continue;
          Shape lT = localFullShape(gT, tableShard, g), lO = localFullShape(gO, sOut, g);
          auto window = splitRows ? laneWindows(tableShard, g, gT[0]) : SmallVector<std::pair<int64_t, int64_t>, 3>{{0, gT[0]}};
          if (prod(localFullShape(gI, indexShard, g)) * lT[1] != prod(lO) || lT[0] != window[0].second || window.size() != 1 ||
              (splitRows && (sparseShards || !isa<FloatType>(cast<RankedTensorType>(cp.getResult(0).getType()).getElementType()))))
            return cp.emitOpError("read_rows has an index, a table and a result that are split differently");
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          auto result = readRows(cp, getVal(cp.getOperand(0), tableShard, meshName, P, g),
              getVal(cp.getOperand(1), indexShard, meshName, P, g), lO, window[0].first, gT[0]);
          if (failed(result)) return failure();
          outputs[g] = *result;
        }
        if (splitRows) outputs = addAcrossTp(outputs, tableShard, chips);
        for (int64_t g = 0; g < P; ++g)
          if (activeChip(g)) emitShard(g, std::move(outputs[g]));
      } else if (name == "quantized_linear" || name == "quantized_linear_dynamic" || name == "quantized_linear_groupwise") {
        // The scale of an input row and the order of its groups cover the whole row, so an input split along its lanes
        // is gathered first. The outputs are split: each chip computes the rows of the weight that it needs.
        Shape gX = fullOf(cp.getOperand(0)), gO = fullOf(cp.getResult(0));
        int64_t lane = int64_t(gO.size()) - 1, N = gO.back(), K = gX.back();
        ShardInfo sX = operandShard(cp.getOperand(0), stId, sOut, gO), sW = shardOfVal(cp.getOperand(1), stId);
        ShardInfo whole;
        whole.mesh = meshName.str();
        whole.P = P, whole.tp = T, whole.ep = Ep, whole.cp = Cp, whole.dp = Dp;
        bool gatherInput = lanesSplit(sX, lane), gatherOutput = !lanesSplit(sOut, lane) && lanesSplit(sW, 0);
        if (sX.ownerTpRank != sOut.ownerTpRank || (sX.ownerDpRank >= 0 && sX.ownerDpRank != sOut.ownerDpRank) ||
            (sparseShards && (gatherInput || gatherOutput)))
          return cp.emitOpError("quantized projection is not computed by the chips that hold its input");
        if (gatherInput && shardedEnv.count(cp.getOperand(0)) && shardedEnv.at(cp.getOperand(0)).mesh != meshName)
          return cp.emitOpError("quantized projection cannot gather an input that is split on another mesh");
        SmallVector<TV, 0> inputs(P), outputs(P);
        for (int64_t g = 0; g < P; ++g) {
          if (!activeChip(g)) continue;
          Shape lX = localFullShape(gX, sX, g), lO = localFullShape(gO, sOut, g);
          if (prod(ArrayRef<int64_t>(lX).drop_back()) != prod(ArrayRef<int64_t>(lO).drop_back()))
            return cp.emitOpError("quantized projection has different rows in its input and result on one chip");
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          auto x = asLanes(cp, getVal(cp.getOperand(0), sX, meshName, P, g));
          if (failed(x)) return failure();
          inputs[g] = *x;
        }
        if (gatherInput) {
          auto gathered = gatherLanes(cp, inputs, sX, K, chips, stId);
          if (failed(gathered)) return failure();
          inputs = std::move(*gathered);
        }
        const ShardInfo &rows = gatherOutput ? sW : sOut;
        for (int64_t g = 0; g < P; ++g) {
          if (!activeChip(g)) continue;
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          TV weight = getVal(cp.getOperand(1), whole, meshName, P, g), scales = getVal(cp.getOperand(2), whole, meshName, P, g);
          TV activation = name == "quantized_linear" ? getVal(cp.getOperand(3), whole, meshName, P, g) : TV{};
          Shape lO = localFullShape(gO, sOut, g);
          SmallVector<std::pair<int64_t, int64_t>, 3> windows{{0, N}};
          if (lanesSplit(rows, gatherOutput ? 0 : lane)) windows = laneWindows(rows, g, N);
          // A resident argument is whole here; a slice of one already holds only the rows of this chip.
          auto rowsOf = [&](const TV &tv, Value source, int64_t rowDim, std::pair<int64_t, int64_t> window) -> FailureOr<TV> {
            Shape held = fullOf(source), first(2, 0), end = held;
            ShardInfo info = shardOfVal(source, stId);
            if (shardedEnv.count(source) && lanesSplit(info, rowDim)) {
              if (windows.size() != 1 || laneWindows(info, g, N) != windows) return failure();
              held[rowDim] = end[rowDim] = window.second;
            } else {
              first[rowDim] = window.first, end[rowDim] = window.first + window.second;
            }
            Shape taken = held;
            taken[rowDim] = window.second;
            if (prod(tv.shape) != prod(held)) return failure();
            return slice(cp, tv, first, end, held, taken);
          };
          SmallVector<TV, 3> parts;
          SmallVector<LanePiece> pieces;
          int64_t width = 0;
          for (auto [first, size] : windows) {
            auto w = rowsOf(weight, cp.getOperand(1), 0, {first, size});
            auto s = rowsOf(scales, cp.getOperand(2), 1, {first, size});
            if (failed(w) || failed(s) || w->kind != TV::Res)
              return cp.emitOpError("quantized projection does not hold the rows of its weight and scales for this chip");
            lO.back() = size;
            auto part = quantizedLinear(cp, inputs[g], *w, *s, activation, lO);
            if (failed(part)) return failure();
            pieces.push_back({int64_t(parts.size()), 0, width, size});
            parts.push_back(*part);
            width += size;
          }
          lO.back() = width;
          outputs[g] = parts.size() == 1 ? parts[0] : placeLanes(parts, pieces, lO);
        }
        if (gatherOutput) {
          auto gathered = gatherLanes(cp, outputs, sW, N, chips, stId);
          if (failed(gathered)) return failure();
          outputs = std::move(*gathered);
        }
        for (int64_t g = 0; g < P; ++g)
          if (activeChip(g)) emitShard(g, std::move(outputs[g]));
      } else if (name == "vocab_argmax") {
        const ShardedTV &logitsStv = shardedEnv.at(cp.getOperand(0));
        int64_t V = fullOf(cp.getOperand(0))[1];
        auto vr = vocabArgmaxSharded(cp, chips, stId, meshName, sOut, logitsStv, R, V);
        if (failed(vr))
          return failure();
        outStv = std::move(*vr);
        outStv.info = sOut;
      } else if (name == "rope" || name == "rope_partial") {
        Shape gX = fullOf(cp.getOperand(0));
        ShardInfo sCos = operandShard(cp.getOperand(1), stId, sOut, fullOf(cp.getOperand(1)));
        ShardInfo sSin = operandShard(cp.getOperand(2), stId, sOut, fullOf(cp.getOperand(2)));
        for (int64_t g = 0; g < P; ++g) {
          if (!activeChip(g))
            continue;
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          TV x = getVal(cp.getOperand(0), sOut, meshName, P, g);
          TV cosV = getVal(cp.getOperand(1), sCos, meshName, P, g);
          TV sinV = getVal(cp.getOperand(2), sSin, meshName, P, g);
          auto rr = ropeTV(cp, x, cosV, sinV, localFullShape(gX, sOut, g));
          if (failed(rr))
            return failure();
          emitShard(g, *rr);
        }
      } else if (name == "state_read" || name == "state_write") {
        ShardInfo sPool = shardOfVal(cp.getOperand(0), stId);
        ShardInfo sSlot = shardOfVal(cp.getOperand(1), stId);
        ShardInfo sVal = (name == "state_write") ? shardOfVal(cp.getOperand(2), stId) : ShardInfo{};
        for (int64_t g = 0; g < P; ++g) {
          TV pool = getVal(cp.getOperand(0), sPool, meshName, P, g);
          if (!activeChip(g)) {
            if (name == "state_write")
              outStv.shards[g] = std::move(pool);
            continue;
          }
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          TV slot = getVal(cp.getOperand(1), sSlot, meshName, P, g);
          TV val = (name == "state_write") ? getVal(cp.getOperand(2), sVal, meshName, P, g) : TV{};
          auto sr = stateRWTV(cp, pool, slot, val, pool.shape);
          if (failed(sr))
            return failure();
          emitShard(g, *sr);
        }
        if (name == "state_write")
          outStv.info.ownerDpRank = -1;
      } else if (name == "kv_write") {
        ShardInfo sPool = shardOfVal(cp.getOperand(0), stId);
        ShardInfo sRows = shardOfVal(cp.getOperand(1), stId);
        ShardInfo sSlot = shardOfVal(cp.getOperand(2), stId);
        PrefillKVPool pkv;
        if (isPrefillCp && Cp > 1) {
          pkv.dp = Dp;
          pkv.ep = Ep;
          pkv.cp = Cp;
          pkv.tp = T;
          pkv.D = fullOf(cp.getOperand(1))[2];
          pkv.Rloc = R / Cp;
        }
        for (int64_t g = 0; g < P; ++g) {
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          MeshCoords mc = coordsOf(g, Ep, Cp, T);
          TV pool = getVal(cp.getOperand(0), sPool, meshName, P, g);
          TV slotTV = getVal(cp.getOperand(2), sSlot, meshName, P, g);
          SmallVector<Value> &kvSlots =
              (slotTV.kind == TV::Int && rowInts.count(slotTV.intName)) ? rowInts[slotTV.intName] : slots;
          auto rowsL = asLanes(&op, getVal(cp.getOperand(1), sRows, meshName, P, g));
          if (failed(rowsL))
            return failure();
          int64_t HkvLoc = int64_t(pool.kvPools.size()), D = fullOf(cp.getOperand(1))[2];
          int64_t Rloc = localFullShape(fullOf(cp.getOperand(1)), sRows, g)[0];
          int64_t rowRank = isPrefillCp ? mc.c : ((sRows.dp > 1 && sRows.dpDim == 0) ? mc.d : 0);
          int64_t rOff = rowRank * Rloc;
          TV k16TV = laneTV({Rloc * HkvLoc, D}, {}, true);
          for (int64_t rl = 0; rl < Rloc; ++rl)
            for (int64_t lkh = 0; lkh < HkvLoc; ++lkh) {
              SmallVector<Value> row16;
              if (isPrefillCp && Cp > 1)
                row16.reserve(chunks(D));
              auto sym = FlatSymbolRefAttr::get(b.getContext(), pool.kvPools[lkh]);
              for (int64_t j = 0; j < chunks(D); ++j) {
                Value v16 = to16(rowsL->v[rl * HkvLoc + lkh][j]);
                tile::WriteRowOp::create(b, loc, v16, sym, kvSlots[rOff + rl], b.getI64IntegerAttr(vectorWidth() * j),
                                         b.getI64IntegerAttr(chunkLen(D, j)));
                if (isPrefillCp && Cp > 1)
                  row16.push_back(v16);
              }
              if (isPrefillCp && Cp > 1)
                k16TV.v.push_back(std::move(row16));
            }
          if (isPrefillCp && Cp > 1) {
            pkv.HkvLoc = HkvLoc;
            pkv.perChip.push_back(std::move(k16TV));
          }
          outStv.shards.push_back(pool);
        }
        if (isPrefillCp && Cp > 1)
          prefillKV[cp.getResult(0)] = std::move(pkv);
      } else if (name == "paged_attention" || name == "paged_attention_masked") {
        ShardInfo sQ = shardOfVal(cp.getOperand(0), stId);
        ShardInfo sKp = shardOfVal(cp.getOperand(1), stId);
        Shape ps = fullOf(cp.getOperand(1)), qs = fullOf(cp.getOperand(0));
        if (isPrefillCp && Cp > 1) {
          if (name == "paged_attention_masked")
            return cp.emitOpError("ring prefill does not support explicit attention masks; use ordinary CP attention");
          ShardedTV qStv = wrapSharded(cp.getOperand(0), sQ, meshName, chips, stId);
          auto kIt = prefillKV.find(cp.getOperand(1));
          if (kIt == prefillKV.end())
            return cp.emitOpError("prefill_cp paged_attention requires preceding kv_write on same chip group");
          bool sharedKV = (cp.getOperand(1) == cp.getOperand(2));
          const PrefillKVPool *vPtr = nullptr;
          if (!sharedKV) {
            auto vIt = prefillKV.find(cp.getOperand(2));
            if (vIt == prefillKV.end())
              return cp.emitOpError("prefill_cp paged_attention requires preceding v kv_write");
            vPtr = &vIt->second;
          }
          auto ar = prefillRingCP(cp, chips, stId, meshName, Dp, Ep, Cp, T, qStv, kIt->second, vPtr, sharedKV, R,
                                  qs[1], qs[2]);
          if (failed(ar))
            return failure();
          outStv = std::move(*ar);
          outStv.info = sOut;
        } else if (Cp > 1) {
          ShardedTV qStv = wrapSharded(cp.getOperand(0), sQ, meshName, chips, stId);
          SmallVector<TV, 0> kpShards, vpShards;
          kpShards.reserve(P);
          vpShards.reserve(P);
          for (int64_t g = 0; g < P; ++g) {
            kpShards.push_back(getVal(cp.getOperand(1), sKp, meshName, P, g));
            vpShards.push_back(getVal(cp.getOperand(2), sKp, meshName, P, g));
          }
          std::optional<ShardedTV> extraStv;
          if (name == "paged_attention_masked") {
            ShardInfo sEx = operandShard(cp.getOperand(5), stId, sQ, fullOf(cp.getOperand(5)));
            extraStv = wrapSharded(cp.getOperand(5), sEx, meshName, chips, stId);
          }
          auto ar = attentionPerKvHeadCP(cp, chips, stId, meshName, Dp, Ep, Cp, T, qStv, kpShards, vpShards,
                                         extraStv ? &*extraStv : nullptr, ps[0], R, qs[1], ps[1], qs[2]);
          if (failed(ar))
            return failure();
          outStv = std::move(*ar);
          outStv.info = sOut;
        } else {
          for (int64_t g = 0; g < P; ++g) {
            ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
            MeshCoords mc = coordsOf(g, Ep, Cp, T);
            TV q = getVal(cp.getOperand(0), sQ, meshName, P, g);
            TV kp = getVal(cp.getOperand(1), sKp, meshName, P, g);
            TV vp = getVal(cp.getOperand(2), sKp, meshName, P, g);
            Shape qsLoc = localFullShape(qs, sQ, g);
            int64_t Rloc = qsLoc[0];
            int64_t rOffset = (Dp > 1 && sQ.dpDim == 0) ? mc.d * Rloc : 0;
            extraMask.clear();
            if (name == "paged_attention_masked") {
              ShardInfo sEx = operandShard(cp.getOperand(5), stId, sQ, fullOf(cp.getOperand(5)));
              auto ex = asLanes(&op, getVal(cp.getOperand(5), sEx, meshName, P, g));
              if (failed(ex) || ex->n() > vectorWidth())
                return op.emitOpError("paged_attention_masked: an extra mask of at most VL slots");
              int64_t exOff = (ex->lead() == R && Dp > 1) ? mc.d * Rloc : 0;
              for (int64_t rl = 0; rl < Rloc; ++rl)
                extraMask.push_back(to32(ex->v[exOff + rl][0]));
            }
            int64_t HkvLoc = int64_t(kp.kvPools.size());
            auto ar =
                attentionPerKvHead(cp, q, kp.kvPools, vp.kvPools, ps[0], qsLoc[1], HkvLoc, qsLoc[2], rOffset, Rloc);
            extraMask.clear();
            if (failed(ar))
              return failure();
            outStv.shards.push_back(*ar);
          }
        }
      } else if (name == "topk_mask") {
        ShardInfo sIn = shardOfVal(cp.getOperand(0), stId);
        Shape gX = fullOf(cp.getOperand(0));
        for (int64_t g = 0; g < P; ++g) {
          if (!activeChip(g))
            continue;
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          TV x = getVal(cp.getOperand(0), sIn, meshName, P, g);
          auto tr = topkTV(cp, x, localFullShape(gX, sIn, g));
          if (failed(tr))
            return failure();
          emitShard(g, *tr);
        }
      } else if (name == "rope_interleaved") {
        Shape gX = fullOf(cp.getOperand(0));
        ShardInfo s0 = shardOfVal(cp.getOperand(0), stId);
        ShardInfo s1 = operandShard(cp.getOperand(1), stId, s0, fullOf(cp.getOperand(1)));
        ShardInfo s2 = operandShard(cp.getOperand(2), stId, s0, fullOf(cp.getOperand(2)));
        for (int64_t g = 0; g < P; ++g) {
          if (!activeChip(g))
            continue;
          ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
          auto rr = ropeInterleavedTV(cp, getVal(cp.getOperand(0), s0, meshName, P, g),
                                      getVal(cp.getOperand(1), s1, meshName, P, g),
                                      getVal(cp.getOperand(2), s2, meshName, P, g), localFullShape(gX, s0, g));
          if (failed(rr))
            return failure();
          emitShard(g, *rr);
        }
      } else if (name == "moe_ffn") {
        ShardInfo s0 = shardOfVal(cp.getOperand(0), stId), s1 = shardOfVal(cp.getOperand(1), stId),
                  s2 = shardOfVal(cp.getOperand(2), stId), s3 = shardOfVal(cp.getOperand(3), stId);
        Shape xs = fullOf(cp.getOperand(0)), ws = fullOf(cp.getOperand(1));
        if (P > 1 || canonicalTp > 1 || Ep > 1 || T > 1 || Dp > 1 || Cp > 1) {
          ShardedTV xStv = wrapSharded(cp.getOperand(0), s0, meshName, chips, stId);
          ShardedTV wtsStv = wrapSharded(cp.getOperand(1), s1, meshName, chips, stId);
          TV w13Base = getVal(cp.getOperand(2), s2, meshName, P, 0);
          TV w2Base = getVal(cp.getOperand(3), s3, meshName, P, 0);
          auto mr = moeFfnSharded(cp, chips, stId, meshName, Dp, Ep, Cp, T, isDpAttn || sOut.dpAttn, xStv, wtsStv,
                                  w13Base, w2Base, xs, ws);
          if (failed(mr))
            return failure();
          outStv = std::move(*mr);
          outStv.info = sOut;
          outStv.info.moeFfn = true;
        } else {
          for (int64_t g = 0; g < P; ++g) {
            ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
            auto mr = moeFfnTV(cp, getVal(cp.getOperand(0), s0, meshName, P, g),
                               getVal(cp.getOperand(1), s1, meshName, P, g),
                               getVal(cp.getOperand(2), s2, meshName, P, g),
                               getVal(cp.getOperand(3), s3, meshName, P, g),
                               localFullShape(xs, s0, g), localFullShape(ws, s1, g));
            if (failed(mr))
              return failure();
            outStv.shards.push_back(*mr);
          }
        }
      } else if (name == "attn_pool_sink" || name == "dual_attn_pool_sink") {
        bool dual = name == "dual_attn_pool_sink";
        ShardInfo sQ = shardOfVal(cp.getOperand(0), stId), sP1 = shardOfVal(cp.getOperand(1), stId),
                  sM1 = operandShard(cp.getOperand(dual ? 2 : 3), stId, sQ, fullOf(cp.getOperand(dual ? 2 : 3))),
                  sSink = shardOfVal(cp.getOperand(dual ? 5 : 4), stId);
        Shape qs = fullOf(cp.getOperand(0)), p1 = fullOf(cp.getOperand(1));
        if (Cp > 1) {
          ShardedTV qStv = wrapSharded(cp.getOperand(0), sQ, meshName, chips, stId);
          ShardedTV m1Stv = wrapSharded(cp.getOperand(dual ? 2 : 3), sM1, meshName, chips, stId);
          ShardedTV sinkStv = wrapSharded(cp.getOperand(dual ? 5 : 4), sSink, meshName, chips, stId);
          SmallVector<TV, 0> kp1Shards, vp1Shards, kp2Shards, vp2Shards;
          for (int64_t g = 0; g < P; ++g) {
            TV kp1 = getVal(cp.getOperand(1), sP1, meshName, P, g);
            TV vp1 = dual ? kp1 : getVal(cp.getOperand(2), sP1, meshName, P, g);
            kp1Shards.push_back(std::move(kp1));
            vp1Shards.push_back(std::move(vp1));
          }
          std::optional<ShardedTV> m2Stv;
          int64_t S2 = 0;
          if (dual) {
            ShardInfo sP2 = shardOfVal(cp.getOperand(3), stId),
                      sM2 = operandShard(cp.getOperand(4), stId, sQ, fullOf(cp.getOperand(4)));
            S2 = fullOf(cp.getOperand(3))[0];
            for (int64_t g = 0; g < P; ++g) {
              TV kp2 = getVal(cp.getOperand(3), sP2, meshName, P, g);
              kp2Shards.push_back(kp2);
              vp2Shards.push_back(kp2);
            }
            m2Stv = wrapSharded(cp.getOperand(4), sM2, meshName, chips, stId);
          }
          auto ar = attnPoolSinkCP(cp, chips, stId, meshName, Dp, Ep, Cp, T, qStv, kp1Shards, vp1Shards, m1Stv, p1[0],
                                   kp2Shards, vp2Shards, m2Stv ? &*m2Stv : nullptr, S2, sinkStv, R, qs[1], qs[2]);
          if (failed(ar))
            return failure();
          outStv = std::move(*ar);
          outStv.info = sOut;
        } else {
          for (int64_t g = 0; g < P; ++g) {
            ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
            MeshCoords mc = coordsOf(g, Ep, Cp, T);
            TV q = getVal(cp.getOperand(0), sQ, meshName, P, g);
            TV kp1 = getVal(cp.getOperand(1), sP1, meshName, P, g);
            TV vp1 = dual ? kp1 : getVal(cp.getOperand(2), sP1, meshName, P, g);
            Shape qsLoc = localFullShape(qs, sQ, g);
            int64_t Rloc = qsLoc[0];
            auto sliceMaskIfNeeded = [&](TV m) -> TV {
              if (Dp > 1 && Rloc < R && !m.shape.empty() && m.shape[0] == R && (m.kind == TV::Lanes || m.kind == TV::Scal)) {
                int64_t perRow = m.lead() / R;
                SmallVector<SmallVector<Value>> sub(m.v.begin() + mc.d * Rloc * perRow,
                                                  m.v.begin() + (mc.d + 1) * Rloc * perRow);
                m.v = std::move(sub);
                m.shape[0] = Rloc;
              }
              return m;
            };
            TV m1 = sliceMaskIfNeeded(getVal(cp.getOperand(dual ? 2 : 3), sM1, meshName, P, g));
            TV sinkV = getVal(cp.getOperand(dual ? 5 : 4), sSink, meshName, P, g);
            SmallVector<std::string> ks2, vs2;
            int64_t S2 = 0;
            TV m2;
            if (dual) {
              ShardInfo sP2 = shardOfVal(cp.getOperand(3), stId),
                        sM2 = operandShard(cp.getOperand(4), stId, sQ, fullOf(cp.getOperand(4)));
              TV kp2 = getVal(cp.getOperand(3), sP2, meshName, P, g);
              ks2 = kp2.kvPools;
              vs2 = kp2.kvPools;
              S2 = fullOf(cp.getOperand(3))[0];
              m2 = sliceMaskIfNeeded(getVal(cp.getOperand(4), sM2, meshName, P, g));
            }
            int64_t HkvLoc = int64_t(kp1.kvPools.size());
            auto ar = attnPoolSinkTV(cp, q, kp1.kvPools, vp1.kvPools, p1[0], m1, ks2, vs2, S2, m2, sinkV,
                                     qsLoc[1], HkvLoc, qsLoc[2], Rloc);
            if (failed(ar))
              return failure();
            outStv.shards.push_back(*ar);
          }
        }
      } else {
        return op.emitOpError("unknown composite ") << name;
      }
    } else if (isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::MaxOp, shlo::MinOp, shlo::ExpOp,
                   shlo::LogisticOp, shlo::LogOp, shlo::RsqrtOp, shlo::SqrtOp, shlo::TanhOp, shlo::NegOp,
                   shlo::AbsOp>(op)) {
      Shape gOut = fullOf(op.getResult(0));
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        SmallVector<TV, 4> xs;
        for (Value v : op.getOperands())
          xs.push_back(getVal(v, operandShard(v, stId, sOut, gOut), meshName, P, g));
        Shape lOc = core(localFullShape(gOut, sOut, g));
        auto er = elementwiseTV(&op, std::move(xs), lOc);
        if (failed(er))
          return failure();
        emitShard(g, *er);
      }
    } else if (auto cmp = dyn_cast<shlo::CompareOp>(op)) {
      Shape gOut = fullOf(cmp.getResult());
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        SmallVector<TV, 4> xs;
        for (Value v : cmp.getOperands())
          xs.push_back(getVal(v, operandShard(v, stId, sOut, gOut), meshName, P, g));
        auto cr = compareTV(cmp, std::move(xs), core(localFullShape(gOut, sOut, g)));
        if (failed(cr))
          return failure();
        emitShard(g, *cr);
      }
    } else if (auto sel = dyn_cast<shlo::SelectOp>(op)) {
      Shape gOut = fullOf(sel.getResult());
      for (int64_t g = 0; g < P; ++g) {
        if (!activeChip(g))
          continue;
        ChipScope cs(*this, multiChipMode ? chips[g] : -1, stId);
        SmallVector<TV, 4> xs;
        for (Value v : sel.getOperands())
          xs.push_back(getVal(v, operandShard(v, stId, sOut, gOut), meshName, P, g));
        auto sr = selectTV(sel, std::move(xs), core(localFullShape(gOut, sOut, g)));
        if (failed(sr))
          return failure();
        emitShard(g, *sr);
      }
    } else {
      return op.emitOpError("not lowered by tspc-lower-general");
    }

    if (op.getNumResults() == 1)
      shardedEnv[op.getResult(0)] = std::move(outStv);
  }

  SmallVector<func::FuncOp> old;
  for (auto f : module.getOps<func::FuncOp>())
    if (f != fn)
      old.push_back(f);
  for (auto f : old)
    f.erase();
  return mlir::verify(module);
}

// ---- the function ------------------------------------------------------------------------------------------
LogicalResult Lowering::run() {
  auto main = module.lookupSymbol<func::FuncOp>("main");
  if (!main)
    return module.emitError("no @main");
  if (main.getBody().empty() || !llvm::hasSingleElement(main.getBody()) ||
      !isa<func::ReturnOp>(main.getBody().front().getTerminator()))
    return main.emitError("requires a single-block static function ending in func.return");
  for (Type result : main.getResultTypes()) {
    auto tensor = dyn_cast<RankedTensorType>(result);
    if (!tensor || !tensor.hasStaticShape() || llvm::any_of(tensor.getShape(), [](int64_t d) { return d < 1; }))
      return main.emitError("results require positive static ranked tensor shapes");
  }
  R = 1;
  llvm::StringSet<> argumentNames;
  for (auto [i, arg] : llvm::enumerate(main.getArguments())) {
    auto role = tspc::servingArgAttr(main, i, "role");
    auto name = tspc::servingArgAttr(main, i, "name");
    auto type = dyn_cast<RankedTensorType>(arg.getType());
    if (!role || !name || name.getValue().empty() || !argumentNames.insert(name.getValue()).second)
      return main.emitError("arguments require unique nonempty opentsp.name and opentsp.role");
    if (role.getValue() != "runtime" && role.getValue() != "weight" && role.getValue() != "state")
      return main.emitError("unsupported argument role ") << role.getValue();
    if (!type || !type.hasStaticShape() || llvm::any_of(type.getShape(), [](int64_t d) { return d < 1; }))
      return main.emitError("arguments require positive static ranked tensor shapes");
    if (role.getValue() == "weight") {
      if (type.getRank() < 1 || type.getRank() > 3)
        return main.emitError("weight arguments require rank 1 through 3");
      Type element = type.getElementType();
      if (!element.isF16() && !element.isF32() && !element.isInteger(8) && !isa<Float8E4M3FNType>(element))
        return main.emitError("weight arguments require f16, f32, i8 or f8E4M3FN elements");
    }
    auto stateKind = tspc::servingArgAttr(main, i, "state_kind");
    if (stateKind && (role.getValue() != "state" ||
                      (stateKind.getValue() != "kv_pool" && stateKind.getValue() != "sequence")))
      return main.emitError("opentsp.state_kind requires state role and kv_pool or sequence");
    if (role.getValue() == "state" &&
        (type.getRank() < 2 || (!type.getElementType().isF16() && !type.getElementType().isF32())))
      return main.emitError("state requires rank >= 2 and f16/f32 elements");
    if (stateKind && stateKind.getValue() == "kv_pool" &&
        (!type.getElementType().isF16() || type.getRank() != 3))
      return main.emitError("kv_pool state requires [slots, heads, head_dim] f16 storage");
  }
  auto rows = tspc::servingWaveRows(main);
  if (failed(rows)) return failure();
  R = *rows;
  tspc::part::PlanSpec modPlan;
  bool foundPlan = false;
  std::string planErr;
  if (!tspc::part::PlanSpec::extractFromModule(module, modPlan, foundPlan, planErr))
    return module.emitError(planErr);
  bool anyMeshGt1 = false, explicitStage = false, hasLineage = false;
  if (foundPlan) {
    for (const auto &m : modPlan.meshes) {
      int64_t prod = 1, mTp = 1, mEp = 1, mCp = 1, mDp = 1;
      for (const auto &a : m.axes) {
        prod *= a.size;
        if (a.name == "tp")
          mTp = a.size;
        else if (a.name == "ep")
          mEp = a.size;
        else if (a.name == "cp")
          mCp = a.size;
        else if (a.name == "dp")
          mDp = a.size;
      }
      if (prod > 1)
        anyMeshGt1 = true;
      MeshInfo mi;
      mi.name = m.name;
      mi.tp = mTp;
      mi.ep = mEp;
      mi.cp = mCp;
      mi.dp = mDp;
      if (!m.chips.empty())
        mi.chips.assign(m.chips.begin(), m.chips.end());
      else
        for (int64_t k = 0; k < prod; ++k)
          mi.chips.push_back(k);
      meshMap[mi.name] = std::move(mi);
    }
    int64_t maxStage = -1;
    for (const auto &st : modPlan.stages) {
      if (st.mode == "explicit")
        explicitStage = true;
      maxStage = std::max(maxStage, st.id);
    }
    if (maxStage >= 0) {
      stageMesh.resize(maxStage + 1, "m0");
      stageTemplate.assign(maxStage + 1, "");
    }
    for (const auto &st : modPlan.stages) {
      stageMesh[st.id] = st.mesh;
      stageTemplate[st.id] = st.templateName;
    }
  }
  for (unsigned i = 0; i < main.getNumArguments(); ++i)
    if (main.getArgAttr(i, "tsp_part.lineage"))
      hasLineage = true;
  for (Operation &op : main.getBody().front())
    if (op.hasAttr("tsp_part.lineage") || op.hasAttr("tsp_part.chip"))
      hasLineage = true;
  bool useSharded = anyMeshGt1 || meshMap.size() > 1 || explicitStage || hasLineage || canonicalTp > 1;
  multiChipMode = anyMeshGt1 || meshMap.size() > 1 || explicitStage;
  if (useSharded)
    return runSharded(main, foundPlan && !modPlan.stages.empty() ? modPlan.stages.front().id : 0);
  b.setInsertionPointToEnd(module.getBody());
  struct RowArg {
    unsigned arg;
    std::string name;
    Shape full;
  };
  SmallVector<RowArg> rowArgs;
  SmallVector<std::string> intRow; // runtime integer arguments [R] (not pos / lens: the host folds them into masks)
  for (auto [i, arg] : llvm::enumerate(main.getArguments())) {
    auto role = tspc::servingArgAttr(main, i, "role");
    auto name = tspc::servingArgAttr(main, i, "name");
    if (!role || !name)
      return main.emitError("argument ") << i << " lacks opentsp.role / opentsp.name";
    auto t = cast<RankedTensorType>(arg.getType());
    if (auto dtype = tspc::servingArgAttr(main, i, "dtype")) {
      Type storage = tspc::weightStorageType(dtype);
      if (role.getValue() != "weight" || !storage)
        return main.emitError("invalid opentsp.dtype on argument ") << i;
      t = RankedTensorType::get(t.getShape(), storage, t.getEncoding());
    }
    Shape full(t.getShape().begin(), t.getShape().end());
    if (role.getValue() == "runtime") {
      if (!t.getElementType().isF32() && !t.getElementType().isF16() && !t.getElementType().isInteger(32))
        return main.emitError("runtime argument ") << i
            << " requires f16/f32 tensor data or i32 data/metadata; got " << t.getElementType();
      if (t.getElementType().isF32() || t.getElementType().isF16()) {
        rowArgs.push_back({(unsigned)i, name.str(), full});
      } else {
        if (integerVectorUse(arg)) rowArgs.push_back({(unsigned)i, name.str(), full});
        TV it;
        it.kind = TV::Int;
        it.intName = name.str();
        it.shape = core(full);
        env[arg] = it;
        if (t.getRank() == 1 && t.getDimSize(0) == R && name.getValue() != "pos" && name.getValue() != "lens")
          intRow.push_back(name.str());
      }
      continue;
    }
    std::string sym = name.str();
    // residents are 1-D or 2-D: a pool [S, a, b, ...] is the matrix [S * rows-per-slot, VL-chunked inner] for state
    // pools, or [S, a * b] for KV pools (v2)
    Type rtype = t;
    TV tv;
    if (role.getValue() == "state") {
      Shape inner = core(Shape(full.begin() + 1, full.end()));
      auto stateKind = tspc::servingArgAttr(main, i, "state_kind");
      bool kv = stateKind ? stateKind.getValue() == "kv_pool"
                         : sym.find("pool") != std::string::npos && t.getElementType().isF16();
      if (kv) {
        rtype = RankedTensorType::get({full[0], prod(ArrayRef<int64_t>(full).drop_front())}, t.getElementType());
      } else {
        int64_t lead = inner.size() > 1 ? prod(ArrayRef<int64_t>(inner).drop_back()) : 1;
        int64_t perSlot = lead * chunks(inner.back());
        rtype = RankedTensorType::get({full[0] * perSlot, std::min(vectorWidth(), inner.back())}, t.getElementType());
        poolRows[sym] = perSlot;
      }
      auto resOp = tile::ResidentOp::create(b, loc, b.getStringAttr(sym), StringAttr(), TypeAttr::get(rtype), role,
                                              b.getI64IntegerAttr(i));
      if (auto stride = poolRows.find(sym); stride != poolRows.end())
        resOp->setAttr("tsp_tile.sequence_stride", b.getI64IntegerAttr(stride->second));
      if (Attribute sh = main.getArgAttr(i, "tsp_part.sharding"))
        resOp->setAttr("tsp_part.sharding", sh);
      {
        // Logical geometry is required even when legacy source arguments infer
        // their state kind. A flattened resident cannot reconstruct slot shape.
        NamedAttrList lineage;
        lineage.set("origin", b.getStringAttr(sym));
        lineage.set("kind", b.getStringAttr(kv ? "kv_pool" : "state_dim"));
        lineage.set("logical_shape", b.getDenseI64ArrayAttr(full));
        if (kv) {
          int64_t heads = full.size() == 3 ? full[1] : 1;
          int64_t headDim = full.size() == 3 ? full[2] : prod(ArrayRef<int64_t>(full).drop_front());
          lineage.set("head_start", b.getI64IntegerAttr(0));
          lineage.set("head_count", b.getI64IntegerAttr(heads));
          lineage.set("total_heads", b.getI64IntegerAttr(heads));
          lineage.set("head_dim", b.getI64IntegerAttr(headDim));
          lineage.set("slot_start", b.getI64IntegerAttr(0));
          lineage.set("slot_count", b.getI64IntegerAttr(full[0]));
          lineage.set("total_slots", b.getI64IntegerAttr(full[0]));
        } else {
          lineage.set("axis", b.getI64IntegerAttr(0));
          lineage.set("start", b.getI64IntegerAttr(0));
          lineage.set("size", b.getI64IntegerAttr(full[0]));
          lineage.set("total", b.getI64IntegerAttr(full[0]));
        }
        resOp->setAttr("tsp_part.lineage", b.getDictionaryAttr(lineage));
      }
      tv.kind = TV::Pool;
      tv.sym = sym;
      tv.shape = core(full);
      env[arg] = tv;
      continue;
    }
    if (t.getRank() > 3)
      return main.emitError("weights of rank > 3: ") << sym;
    if (t.getRank() == 3)
      rtype = RankedTensorType::get({t.getDimSize(0) * t.getDimSize(1), t.getDimSize(2)}, t.getElementType());
    auto resOp = tile::ResidentOp::create(b, loc, b.getStringAttr(sym), StringAttr(), TypeAttr::get(rtype), role,
                                            b.getI64IntegerAttr(i));
    if (Attribute sh = main.getArgAttr(i, "tsp_part.sharding"))
      resOp->setAttr("tsp_part.sharding", sh);
    tv.kind = TV::Res;
    tv.sym = sym;
    tv.f16 = t.getElementType().isF16();
    tv.fp8 = isa<Float8E4M3FNType>(t.getElementType());
    tv.is1d = t.getRank() == 1;
    if (t.getRank() == 3) {
      tv.experts = t.getDimSize(0);
      tv.rows = t.getDimSize(1);
      tv.cols = t.getDimSize(2);
    } else {
      tv.rows = tv.is1d ? 1 : t.getDimSize(0);
      tv.cols = tv.is1d ? t.getDimSize(0) : t.getDimSize(1);
    }
    tv.shape = core(full);
    env[arg] = tv;
  }
  // @tile's signature: per row r, each runtime f32 tensor's vectors of that row, then mask, slot, sslot
  SmallVector<Type> inTypes;
  SmallVector<Attribute> argDesc;
    for (int64_t r = 0; r < R; ++r) {
      for (size_t k = 0; k < rowArgs.size(); ++k) {
        Shape c = runtimeRowShape(rowArgs[k].full);
        int64_t lead = prod(ArrayRef<int64_t>(c).drop_back());
        int64_t lanes = c.back();
        for (int64_t i = 0; i < lead; ++i)
          for (int64_t j = 0; j < chunks(lanes); ++j) {
            auto element = cast<RankedTensorType>(main.getArgument(rowArgs[k].arg).getType()).getElementType();
            inTypes.push_back(VectorType::get({vectorWidth()}, element));
            argDesc.push_back(b.getStrArrayAttr({rowArgs[k].name, std::to_string(r), std::to_string(i), std::to_string(j)}));
          }
      }
      for (int64_t w = 0; w < window * pageSize; ++w) {
        inTypes.push_back(vt(true));
        argDesc.push_back(b.getStrArrayAttr({"oh", std::to_string(r), std::to_string(w)}));
      }
      for (int64_t w = 0; w < window * pageSize; ++w) {
        inTypes.push_back(b.getI32Type());
        argDesc.push_back(b.getStrArrayAttr({"wslot", std::to_string(r), std::to_string(w)}));
      }
      inTypes.push_back(vt(false));
      argDesc.push_back(b.getStrArrayAttr({"mask", std::to_string(r)}));
      for (auto &nm : intRow) {
        inTypes.push_back(b.getI32Type());
        argDesc.push_back(b.getStrArrayAttr({nm, std::to_string(r)}));
      }
    }
  // results: the f32 row results of @main (logits)
  auto ret = cast<func::ReturnOp>(main.getBody().front().getTerminator());
  SmallVector<Type> outTypes;
  SmallVector<unsigned> rowResults;
  for (auto [k, v] : llvm::enumerate(ret.getOperands())) {
    auto t = cast<RankedTensorType>(v.getType());
    if (t.getRank() == 2 && (t.getElementType().isF32() || t.getElementType().isF16() || t.getElementType().isInteger(32)) && t.getDimSize(0) == R) {
      rowResults.push_back(k);
      for (int64_t r = 0; r < R; ++r)
        for (int64_t j = 0; j < chunks(t.getDimSize(1)); ++j)
          outTypes.push_back(VectorType::get({vectorWidth()}, t.getElementType()));
    }
  }
  auto fn = func::FuncOp::create(b, loc, "tile", b.getFunctionType(inTypes, outTypes));
  fn->setAttr("tsp_tile.args", b.getArrayAttr(argDesc));
  Block *entry = fn.addEntryBlock();
  b.setInsertionPointToStart(entry);
  unsigned a = 0;
  SmallVector<SmallVector<SmallVector<Value>>> rowVecs(rowArgs.size()); // [arg][lead over all rows][chunk]
  onehots.assign(R, {});
  wslots.assign(R, {});
  for (int64_t r = 0; r < R; ++r) {
    for (size_t k = 0; k < rowArgs.size(); ++k) {
      Shape c = runtimeRowShape(rowArgs[k].full);
      int64_t lead = prod(ArrayRef<int64_t>(c).drop_back());
      int64_t lanes = c.back();
      for (int64_t i = 0; i < lead; ++i) {
        SmallVector<Value> row;
        for (int64_t j = 0; j < chunks(lanes); ++j)
          row.push_back(entry->getArgument(a++));
        rowVecs[k].push_back(row);
      }
    }
    for (int64_t w = 0; w < window * pageSize; ++w)
      onehots[r].push_back(entry->getArgument(a++));
    for (int64_t w = 0; w < window * pageSize; ++w)
      wslots[r].push_back(entry->getArgument(a++));
    masks.push_back(entry->getArgument(a++));
    for (auto &nm : intRow)
      rowInts[nm].push_back(entry->getArgument(a++));
  }
  {
    // the KV slot (v2's write_row rows) and the state slot under their usual names (a dummy when absent)

    if (rowInts.count("slots"))
      slots = rowInts["slots"];
    if (rowInts.count("sslots"))
      sslots = rowInts["sslots"];
  }
  for (size_t k = 0; k < rowArgs.size(); ++k) {
    Value arg = main.getArgument(rowArgs[k].arg);
    TV value = laneTV(rowArgs[k].full, rowVecs[k], true);
    if (cast<RankedTensorType>(arg.getType()).getElementType().isInteger(32)) {
      value.kind = TV::Int;
      value.intName = rowArgs[k].name;
    }
    env[arg] = std::move(value);
  }
  auto fullOf = [](Value v) {
    auto t = cast<RankedTensorType>(v.getType());
    return Shape(t.getShape().begin(), t.getShape().end());
  };
  for (Operation &op : main.getBody().front()) {
    Operation *before = entry->empty() ? nullptr : &entry->back();
    LogicalResult res = success();
    if (auto c = dyn_cast<shlo::ConstantOp>(op)) {
      auto value = constantTV(c);
      if (failed(value))
        return failure();
      env[c.getResult()] = *value;
    } else if (auto s = dyn_cast<shlo::SliceOp>(op)) {
      auto r = slice(&op, env.lookup(s.getOperand()), s.getStartIndices(), s.getLimitIndices(), fullOf(s.getOperand()),
                     fullOf(s.getResult()), s.getStrides());
      if (failed(r))
        return failure();
      env[s.getResult()] = *r;
    } else if (auto cv = dyn_cast<shlo::ConvertOp>(op)) {
      auto converted = convertTV(cv, env.lookup(cv.getOperand()), fullOf(cv.getResult()));
      if (failed(converted))
        return failure();
      env[cv.getResult()] = *converted;
    } else if (auto tr = dyn_cast<shlo::TransposeOp>(op)) {
      if (fusedReshapeChainOps.contains(&op))
        continue;
      auto result = transposeTV(&op, env.lookup(tr.getOperand()), fullOf(tr.getOperand()),
                                fullOf(tr.getResult()), tr.getPermutation());
      if (failed(result))
        return failure();
      env[tr.getResult()] = *result;
    } else if (auto rv = dyn_cast<shlo::ReverseOp>(op)) {
      auto result = reverseTV(rv, env.lookup(rv.getOperand()), fullOf(rv.getOperand()));
      if (failed(result)) return failure();
      env[rv.getResult()] = *result;
    } else if (auto bc = dyn_cast<shlo::BroadcastInDimOp>(op)) {
      auto r = broadcast(&op, env.lookup(bc.getOperand()), fullOf(bc.getOperand()), fullOf(bc.getResult()),
                         bc.getBroadcastDimensions());
      if (failed(r))
        return failure();
      env[bc.getResult()] = *r;
    } else if (auto rs = dyn_cast<shlo::ReshapeOp>(op)) {
      if (fusedReshapeChainOps.contains(&op)) {
        if (auto tr = rs.getOperand().getDefiningOp<shlo::TransposeOp>()) {
          if (auto rs1 = tr.getOperand().getDefiningOp<shlo::ReshapeOp>()) {
            TV origX = env.lookup(rs1.getOperand());
            Shape inFull = fullOf(rs1.getResult()), trOut = fullOf(tr.getResult()), outFull = fullOf(rs.getResult());
            auto fin = transposeReshapedTV(&op, origX, inFull, trOut, outFull, tr.getPermutation());
            if (failed(fin))
              return failure();
            env[rs.getResult()] = *fin;
            continue;
          }
        }
      }
      if (rs.getResult().hasOneUse()) {
        if (auto tr = dyn_cast<shlo::TransposeOp>(*rs.getResult().getUsers().begin());
            tr && tr.getResult().hasOneUse() && tr->getBlock() == op.getBlock()) {
          if (auto rs2 = dyn_cast<shlo::ReshapeOp>(*tr.getResult().getUsers().begin());
              rs2 && rs2->getBlock() == op.getBlock()) {
            Shape s0 = fullOf(rs.getOperand()), s1 = fullOf(rs.getResult()),
                  s2 = fullOf(tr.getResult()), s3 = fullOf(rs2.getResult());
            if (prod(s0) == prod(s1) && prod(s1) == prod(s2) && prod(s2) == prod(s3)) {
              fusedReshapeChainOps.insert(&op);
              fusedReshapeChainOps.insert(tr.getOperation());
              fusedReshapeChainOps.insert(rs2.getOperation());
              continue;
            }
          }
        }
      }
      auto r = reshape(&op, env.lookup(rs.getOperand()), core(fullOf(rs.getResult())));
      if (failed(r))
        return failure();
      env[rs.getResult()] = *r;
    } else if (auto cc = dyn_cast<shlo::ConcatenateOp>(op)) {
      Shape out = fullOf(cc.getResult());
      SmallVector<TV, 4> xs;
      SmallVector<Shape, 4> inFulls;
      for (Value v : cc.getInputs()) {
        xs.push_back(env.lookup(v));
        inFulls.push_back(fullOf(v));
      }
      auto cr = concatTV(cc, std::move(xs), inFulls, out);
      if (failed(cr))
        return failure();
      env[cc.getResult()] = *cr;
    } else if (auto d = dyn_cast<shlo::DotGeneralOp>(op)) {
      res = dot(d);
    } else if (auto rd = dyn_cast<shlo::ReduceOp>(op)) {
      res = reduce(rd);
    } else if (auto cp = dyn_cast<shlo::CompositeOp>(op)) {
      res = composite(cp);
    } else if (isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::MaxOp, shlo::MinOp, shlo::ExpOp,
                   shlo::LogisticOp, shlo::LogOp, shlo::RsqrtOp, shlo::SqrtOp, shlo::TanhOp, shlo::NegOp,
                   shlo::AbsOp>(op)) {
      res = elementwise(&op);
    } else if (auto cmp = dyn_cast<shlo::CompareOp>(op)) {
      auto cr = compareTV(cmp, {env.lookup(cmp.getLhs()), env.lookup(cmp.getRhs())}, core(fullOf(cmp.getResult())));
      if (failed(cr))
        return failure();
      env[cmp.getResult()] = *cr;
    } else if (auto sel = dyn_cast<shlo::SelectOp>(op)) {
      auto sr = selectTV(sel, {env.lookup(sel.getPred()), env.lookup(sel.getOnTrue()), env.lookup(sel.getOnFalse())},
                         core(fullOf(sel.getResult())));
      if (failed(sr))
        return failure();
      env[sel.getResult()] = *sr;
    } else if (isa<func::ReturnOp>(op)) {
      SmallVector<Value> outs;
      for (unsigned k : rowResults) {
        auto resultType = cast<RankedTensorType>(ret.getOperand(k).getType());
        auto x = resultRows(&op, env.lookup(ret.getOperand(k)), resultType.getDimSize(0), resultType.getDimSize(1));
        if (failed(x))
          return failure();
        TV rr = *x;
        cleanTV(rr);
        bool halfResult = cast<RankedTensorType>(ret.getOperand(k).getType()).getElementType().isF16();
        for (auto &row : rr.v)
          for (Value v : row)
            outs.push_back(halfResult ? to16(v) : to32(v));
      }
      func::ReturnOp::create(b, loc, outs);
    } else {
      return op.emitOpError("not lowered by tspc-lower-general");
    }
    if (failed(res))
      return failure();
    if (!isa<func::ReturnOp>(op)) {
      Attribute stAttr = op.getAttr("tsp_part.stage");
      Attribute chAttr = op.getAttr("tsp_part.chip");
      Attribute lnAttr = op.getAttr("tsp_part.lineage");
      if (stAttr || chAttr || lnAttr) {
        Operation *cur = before ? before->getNextNode() : (entry->empty() ? nullptr : &entry->front());
        for (; cur != nullptr; cur = cur->getNextNode()) {
          if (isa<func::ReturnOp>(cur))
            continue;
          if (stAttr && !cur->hasAttr("tsp_part.stage"))
            cur->setAttr("tsp_part.stage", stAttr);
          if (chAttr && !cur->hasAttr("tsp_part.chip"))
            cur->setAttr("tsp_part.chip", chAttr);
          if (lnAttr && !cur->hasAttr("tsp_part.lineage"))
            cur->setAttr("tsp_part.lineage", lnAttr);
        }
      }
    }
  }
  SmallVector<func::FuncOp> old;
  for (auto f : module.getOps<func::FuncOp>())
    if (f != fn)
      old.push_back(f);
  for (auto f : old)
    f.erase();
  // Outputs can materialize vectors or casts while lowering func.return, which
  // has no source stage attribute. In the plain, single-stage path those ops
  // belong to the same stage as the rest of @tile.
  Block &tileBody = fn.getBody().front();
  if (foundPlan && modPlan.stages.size() == 1 &&
      llvm::any_of(tileBody, [](Operation &op) { return op.hasAttr("tsp_part.stage"); })) {
    auto stage = b.getI64IntegerAttr(modPlan.stages.front().id);
    for (Operation &op : tileBody)
      if (!isa<func::ReturnOp>(op) && !op.hasAttr("tsp_part.stage"))
        op.setAttr("tsp_part.stage", stage);
  }
  // Clean dead bypassed fp8->f32/f16 casts inside @tile so L3 never schedules unreachable converts.
  for (auto it = tileBody.rbegin(); it != tileBody.rend();) {
    Operation *dead = &*it++;
    if (auto ext = dyn_cast<arith::ExtFOp>(dead))
      if (isFp8(ext.getIn()) && ext->use_empty())
        ext.erase();
  }
  return success();
}

struct LowerGeneralPass : PassWrapper<LowerGeneralPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerGeneralPass)
  LowerGeneralPass() = default;
  LowerGeneralPass(const LowerGeneralPass &o) : PassWrapper(o) {}
  Option<std::string> machine{*this, "machine", llvm::cl::desc("the OpenTSP machine description"), llvm::cl::init("ref")};
  Option<int> window{*this, "window", llvm::cl::desc("paged attention window in pages (0: the pool)"), llvm::cl::init(0)};
  Option<int> canonicalTp{*this, "canonical-tp",
                          llvm::cl::desc("canonical leaf count for row-parallel reductions (1: default)"),
                          llvm::cl::init(1)};
  Option<std::string> checkedIR{*this, "checked-ir",
                                llvm::cl::desc("digests of the checked programs, kept on the lowered module"),
                                llvm::cl::init("")};
  StringRef getArgument() const override { return "tspc-lower-general"; }
  StringRef getDescription() const override { return "lower any tspc.fx L0 step (StableHLO) to tsp_tile (L1)"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<tile::TileDialect, tspc::part::PartDialect, arith::ArithDialect, math::MathDialect, func::FuncDialect>();
  }
  void runOnOperation() override {
    std::string err;
    if (!tspc::sched::loadMachine(machine, err)) {
      getOperation().emitError(err);
      return signalPassFailure();
    }

    if (failed(tspc::legalizeStaticTensorOps(getOperation())))
      return signalPassFailure();
    tspc::part::PlanSpec precisionPlan;
    bool foundPlan = false;
    if (!tspc::part::PlanSpec::extractFromModule(getOperation(), precisionPlan, foundPlan, err)) {
      getOperation().emitError(err);
      return signalPassFailure();
    }
    int64_t quantizationVersion = 0, quantizationGroup = 0, quantizedProjections = 0;
    if (precisionPlan.weightDtype == "w4a8") {
      auto descriptor = llvm::json::parse(precisionPlan.quantizationJson);
      if (!descriptor) {
        consumeError(descriptor.takeError());
        getOperation().emitError("invalid quantization descriptor");
        return signalPassFailure();
      }
      quantizationVersion = *descriptor->getAsObject()->getInteger("version");
      quantizationGroup = *descriptor->getAsObject()->getInteger("group_size");
      getOperation()->setAttr("tsp_tile.quantization_json", StringAttr::get(&getContext(), precisionPlan.quantizationJson));
    }
    int64_t programPageSize = 0;
    WalkResult pages = getOperation().walk([&](shlo::CompositeOp op) {
      StringRef name = tspc::servingName(op.getName());
      if (failed(tspc::verifyServingComposite(op, name)))
        return WalkResult::interrupt();
      if (name == "quantized_linear" || name == "quantized_linear_dynamic" || name == "quantized_linear_groupwise") {
        ++quantizedProjections;
        int64_t sourceVersion = name == "quantized_linear" ? 1 : name == "quantized_linear_dynamic" ? 2 : 3;
        if (quantizationVersion && (sourceVersion != quantizationVersion ||
            op.getCompositeAttributes().getAs<IntegerAttr>("group_size").getInt() != quantizationGroup)) {
          op.emitOpError("source quantization policy/group disagrees with PlanSpec");
          return WalkResult::interrupt();
        }
      }
      if (name != "paged_attention" && name != "paged_attention_masked")
        return WalkResult::advance();
      int64_t page = 16;
      if (Attribute attr = op.getCompositeAttributes().get("page")) {
        auto v = dyn_cast<IntegerAttr>(attr);
        if (!v) {
          op.emitOpError("page must be an integer");
          return WalkResult::interrupt();
        }
        page = v.getInt();
      }
      if (page < 1 || (page & (page - 1)) || (programPageSize && page != programPageSize)) {
        op.emitOpError("page size must be a positive power of two shared by the program");
        return WalkResult::interrupt();
      }
      programPageSize = page;
      return WalkResult::advance();
    });
    if (pages.wasInterrupted())
      return signalPassFailure();
    getOperation()->setAttr("tsp_tile.quantized_projection_count", IntegerAttr::get(IntegerType::get(&getContext(), 64), quantizedProjections));
    if (auto plan = getOperation()->getAttrOfType<DictionaryAttr>("tsp_part.plan")) {
      if (auto page = plan.getAs<IntegerAttr>("page_size"); programPageSize && page && page.getInt() != programPageSize) {
        getOperation().emitError("PlanSpec page_size disagrees with the paged attention composites");
        return signalPassFailure();
      }
    }
    Lowering l(getOperation());
    l.pageSize = programPageSize ? programPageSize : 16;
    l.window = window;
    l.canonicalTp = canonicalTp;
    if (failed(l.run()))
      return signalPassFailure();
    if (!checkedIR.empty())
      getOperation()->setAttr("tsp_tile.checked_ir", StringAttr::get(&getContext(), checkedIR));
    getOperation()->setAttr("tsp_tile.machine_sha256", StringAttr::get(&getContext(), tspc::sched::machine().sha256));
  }
};
} // namespace

namespace tspc {
void registerLowerGeneral() { PassRegistration<LowerGeneralPass>(); }
} // namespace tspc
