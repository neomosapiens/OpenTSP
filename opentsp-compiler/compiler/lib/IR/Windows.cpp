// SPDX-License-Identifier: Apache-2.0
// Static vector windows for a single-rank machine with indexed external I/O.
// This pass consumes IR-2. It never opens the source model or an instruction file.
#include "Windows.h"
#include "DeviceParameters.h"
#include "DeviceShape.h"
#include "tspc/Sched/Machine.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>

using namespace mlir;
namespace tspc::ir {
namespace {
using Shape = ArrayRef<int64_t>;

RankedTensorType tensor(Value v) { return cast<RankedTensorType>(v.getType()); }
Shape shape(Value v) { return tensor(v).getShape(); }
Type elem(Value v) { return tensor(v).getElementType(); }
int64_t count(Value v) { return tensor(v).getNumElements(); }
StringRef step(Value v) { return v.getDefiningOp() ? singleStep(v.getDefiningOp()) : StringRef(); }
Value input(Value v, unsigned i = 0) { return v.getDefiningOp()->getOperand(i); }

struct Refusal {
  Location loc;
  std::string reason;
};

// Lossless conversion of an already narrow finite binary32. This also
// handles the signed zero and binary16 subnormal ranges without host FP.
bool exactHalf(uint32_t raw, uint16_t &out) {
  out = (raw >> 16) & 0x8000;
  if (!(raw & 0x7fffffff))
    return true;
  unsigned exp = (raw >> 23) & 255, frac = raw & 0x7fffff;
  if (exp < 103 || exp > 142)
    return false;
  if (exp < 113) {
    int shift = 126 - exp;
    if (frac & ((1u << shift) - 1))
      return false;
    out |= (0x800000 | frac) >> shift;
    return true;
  }
  out |= ((exp - 112) << 10) | (frac >> 13);
  return !(frac & 8191);
}

struct Windows {
  ModuleOp source;
  const GraphIndex &graph;
  func::FuncOp fn;
  OpBuilder b;
  int vl = sched::geometry().VL, block = sched::geometry().BlockRows;
  bool approx;
  int64_t positions = 0, symbols = 0, resultRange = 0;
  std::string data;
  DenseMap<Value, Value> converted;
  DenseMap<Value, int64_t> packed, packedT, stateBase;
  DenseSet<Value> transposed, normal, updating;
  SmallVector<Attribute> states;
  const Location loc;

  Windows(ModuleOp m, const GraphIndex &index, func::FuncOp entry, bool policy)
      : source(m), graph(index), fn(entry), b(m.getContext()), approx(policy), loc(m.getLoc()) {}

  void check(bool ok, Value v, Twine reason) {
    if (!ok)
      throw Refusal{v ? v.getLoc() : loc, reason.str()};
  }

  // Bound every loop before materializing constants, including validation
  // when a physical revision is reconstructed from its parent.
  int64_t cursor() { return int64_t(data.size()) / vl; }
  void room(int64_t bytes, Value v) {
    check(bytes >= 0 && bytes <= ((int64_t(1) << 25) - cursor()) * vl, v,
          "external image exceeds the DMA address space");
  }
  void domain(int which, int64_t size, Value v) {
    // Counter 0 indexes an input row and counter 1 is the invocation ordinal.
    int64_t &limit = which ? positions : symbols;
    limit = limit ? std::min(limit, size) : size;
    check(limit > 0 && limit <= 65535, v, "control domain exceeds the sequencer field");
  }

  int port(Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    check(arg && arg.getArgNumber() < 2 && count(v) == 1 && elem(v).isInteger(32), v,
          "expected an i32 indexed DMA control");
    return arg.getArgNumber();
  }

  SmallVector<uint64_t> bits(Value v) {
    auto raw = deviceLiteral(v);
    check(succeeded(raw) && int64_t(raw->size()) == count(v), v, "expected a dense literal");
    return std::move(*raw);
  }

  // A constant right operand [K,N] and a transposed [N,K]
  // describe the same dot products. Keep both views if an SSA literal
  // is also used for indexed row lookup.
  const DenseMap<Value, int64_t> &tiles(Value v) const { return storedRows(v) ? packed : packedT; }

  bool storedRows(Value v) const {
    return step(v) == "affine_product" && DeviceParameters(v.getDefiningOp()).integer("transB", 0);
  }

  bool matrixOp(Value v) { return step(v) == "affine_product" || (step(v) == "batch_product" && shape(v).size() == 2); }

  int64_t matrix(Value weight, bool rowMajor) {
    auto &layout = rowMajor ? packed : packedT;
    auto old = layout.find(weight);
    if (old != layout.end())
      return old->second;
    check(shape(weight).size() == 2 && elem(weight).isF32(), weight, "expected an f32 matrix");
    int64_t rows = shape(weight)[rowMajor ? 0 : 1], cols = shape(weight)[rowMajor ? 1 : 0];
    check(cols % vl == 0, weight, "matrix input has a partial vector");
    int64_t address = cursor();
    room(((rows + block - 1) / block) * block * cols * 2, weight);
    auto values = bits(weight);
    // Each physical tile is [output row][byte plane][lane]. Duplicate the
    // last valid row in a tail so first-index reductions ignore padding.
    for (int64_t i = 0; i < rows; i += block)
      for (int64_t j = 0; j < cols; j += vl)
        for (int64_t k = 0; k < block; ++k) {
          auto row = std::min(i + k, rows - 1);
          size_t dst = data.size();
          data.resize(dst + 2 * vl);
          for (int l = 0; l < vl; ++l) {
            uint16_t half;
            auto at = rowMajor ? row * cols + j + l : (j + l) * rows + row;
            if (!exactHalf(values[at], half))
              check(false, weight, "matrix constant does not round-trip through f16");
            data[dst + l] = char(half);
            data[dst + vl + l] = char(half >> 8);
          }
        }
    layout[weight] = address;
    return address;
  }

  // Vector columns are outermost in the tiled ALU. A gathered table
  // instead keeps whole rows contiguous so the DMA counter can index it.
  int64_t stripes(Value v) {
    auto s = shape(v);
    return !s.empty() && s.back() >= vl && s.back() % vl == 0 && count(v) > s.back() ? s.back() / vl : 1;
  }

  int64_t planar(Value v, bool table = false) {
    check(elem(v).isF32() && (count(v) == 1 || count(v) % vl == 0), v, "partial vector literal");
    int64_t pos = cursor(), n = std::max<int64_t>(vl, count(v));
    room(n * 4, v);
    auto values = bits(v);
    int64_t columns = table ? 1 : stripes(v), rows = n / vl / columns;
    for (int64_t i = 0; i < n / vl; ++i) {
      int64_t start = ((i % rows) * columns + i / rows) * vl;
      for (int plane = 0; plane < 4; ++plane)
        for (int lane = 0; lane < vl; ++lane)
          data.push_back(char(values[count(v) == 1 ? 0 : start + lane] >> (8 * plane)));
    }
    return pos;
  }

  VectorType physical(Value v, int64_t vectors = 0) {
    if (!vectors)
      vectors = (count(v) + vl - 1) / vl;
    return VectorType::get({vectors, vl}, elem(v));
  }

  Value emit(Value v, StringRef op, ArrayRef<Value> src, ArrayRef<int64_t> params = {}, int64_t n = 0) {
    auto batch = tile::WindowOp::create(b, v.getLoc(), physical(v, n), src, op, shape(v), graph.ids.at(v));
    if (!params.empty())
      batch->setAttr("window", b.getDenseI64ArrayAttr(params));
    return batch.getResult();
  }

  Value narrow(Value x) {
    check(step(x) == "cast" && elem(x).isF32() && elem(input(x)).isF16(), x,
          "MXM needs lossless f16 operands (explicit widening)");
    return input(x);
  }

  // Strip only a proven indexing view. Shape equality is checked by IR-1.
  Value unview(Value v) {
    while (step(v) == "linear") {
      check(count(v) == count(input(v)), v, "non-linear view");
      v = input(v);
    }
    return v;
  }

  void ramp(Value v) {
    check(elem(v).isInteger(32) && shape(v).size() == 1, v, "expected a 1-D i32 counter ramp");
    auto a = bits(v);
    for (auto [i, x] : llvm::enumerate(a))
      check(x == i, v, "nonconsecutive counter comparison");
  }

  void checkLast(Value v) {
    Value x = input(v);
    auto axis = bits(input(v, 1));
    int64_t rank = shape(x).size();
    check(rank && axis.size() == 1 && (int64_t(axis.front()) == -1 || int64_t(axis.front()) == rank - 1) &&
              count(v) * shape(x).back() == count(x),
          v, "expected a last-axis reduction");
  }

  // Determine each buffer's layout from the orientation of its individual
  // consumers. No relation between two different buffers is required.
  std::pair<Value, bool> rhs(Value v) {
    bool transpose = step(v) == "permute";
    if (transpose) {
      auto perm = DeviceParameters(v.getDefiningOp()).list("perm");
      check(perm && perm.asArrayRef() == Shape{0, 2, 1}, v, "unsupported batch permutation");
      v = input(v);
    }
    return {narrow(v), transpose};
  }

  void plan() {
    for (auto &op : fn.front()) {
      if (isa<func::ReturnOp>(op))
        continue;
      check(op.getNumResults() == 1 && !op.getNumRegions(), {}, "expected straight-line SSA");
      Value v = op.getResult(0);
      if (isa<kernel::LiteralOp>(op))
        continue;
      auto desc = op.getAttrOfType<DictionaryAttr>("program");
      auto steps = desc ? desc.getAs<ArrayAttr>("steps") : ArrayAttr();
      check(steps && steps.size() && desc.getAs<StringAttr>("guard") == "all", v, "unsupported guard");
      if (steps.size() > 1) {
        check(isa<kernel::MapOp>(op) && desc.getAs<StringAttr>("domain") == "broadcast" &&
                  desc.getAs<StringAttr>("projection") == "trailing",
              v, "unsupported compound operation");
        continue;
      }
      auto args = cast<DictionaryAttr>(steps[0]).getAs<DenseI64ArrayAttr>("args");
      check(args && args.size() == op.getNumOperands(), v, "invalid structured arity");
      for (auto [i, a] : llvm::enumerate(args.asArrayRef()))
        check(int64_t(i) == a, v, "permuted local arguments");
      StringRef what = step(v);
      if (matrixOp(v)) {
        check(approx && (op.getNumOperands() == 2 || (what == "affine_product" && op.getNumOperands() == 3)), v,
              "matrix contractions require approximate_f32_matmul");
        if (what == "affine_product") {
          DeviceParameters p(&op);
          int64_t transpose = p.integer("transB", 0);
          check(!p.integer("transA", 0) && (transpose == 0 || transpose == 1) && p.floating("alpha", 1) == 1 &&
                    p.floating("beta", 1) == 1,
                v, "unsupported transpose or scaled matrix operation");
        }
        matrix(input(v, 1), storedRows(v));
      }
      if (what == "batch_product" && shape(v).size() == 3) {
        auto [state, transpose] = rhs(input(v, 1));
        (transpose ? normal : transposed).insert(state);
        check(!(normal.count(state) && transposed.count(state)), v, "incompatible external layouts");
      }
    }
  }
  Value dot(Value v, Value contraction, bool reduce) {
    Value x = narrow(input(contraction)), w = input(contraction, 1);
    auto rows = shape(w)[storedRows(contraction) ? 0 : 1];
    auto cols = shape(w)[storedRows(contraction) ? 1 : 0] / vl;
    const auto &storage = tiles(contraction);
    check(shape(x) == Shape{1, cols * vl} && shape(contraction) == Shape{1, rows} && elem(contraction).isF32() &&
              storage.count(w),
          v, "invalid single-row contraction");
    int64_t groups = (rows + block - 1) / block;
    int64_t beats = sched::geometry().LwPerBlock * 16;
    auto &geo = sched::geometry();
    int64_t limit =
        std::min<int64_t>({geo.SliceWords, 65535 / (cols * geo.LwPerBlock),
                           ((1LL << 20) - geo.TAcc - geo.TAbc - geo.GapMxmIn - 2 * beats) / (cols * beats)});
    check(limit > 0 && cols <= geo.SliceWords, v, "contraction cannot fit one stream window");
    if (!reduce)
      check(rows % block == 0 && groups <= limit, v, "unconsumed matrix tail or oversized intermediate");
    Value result =
        emit(v, reduce ? "dot.argmax" : "dot", {visit(x)}, {storage.at(w), groups, cols, rows, limit, beats});
    if (contraction.getDefiningOp()->getNumOperands() == 3) {
      Value bias = input(contraction, 2);
      check(!reduce && elem(bias).isF32() && (count(bias) == 1 || count(bias) == rows), v, "unsupported affine bias");
      result = emit(v, "add.f32", {result, visit(bias)});
    }
    return result;
  }

  Value update(Value v) {
    auto gate = unview(input(v)), row = input(v, 1), old = input(v, 2);
    Shape s = shape(v);
    check(s.size() == 3 && elem(v).isF16() && stateBase.count(old) && old.getType() == v.getType() &&
              updating.insert(old).second,
          v, "a state buffer must have one ordered in-place update");
    check(shape(input(v)) == Shape{1, s[1], 1} && step(gate) == "eq" && count(gate) == s[1] &&
              port(input(gate, 1)) == 1 && shape(row) == Shape{s[0], 1, s[2]},
          v, "invalid update mask");
    ramp(input(gate));
    check(s[2] * 2 == vl && s[0] % 2 == 0 && s[1] % vl == 0, v, "unpaired state window");
    bool col = transposed.count(v);
    domain(1, s[1], v);
    return emit(v, col ? "store.column" : "store.row", {visit(old), visit(input(gate, 1)), visit(row)},
                {stateBase.at(old), s[0] / 2, s[1] / vl, s[2]});
  }

  Value batched(Value v) {
    auto [state, transpose] = rhs(input(v, 1));
    auto x = narrow(input(v));
    check(approx && step(state) == "select" && shape(state).size() == 3, v,
          "batched contraction needs an indexed matrix and approximate_f32_matmul");
    auto s = shape(state);
    check(shape(x) == Shape{s[0], 1, transpose ? s[2] : s[1]} && shape(v) == Shape{s[0], 1, transpose ? s[1] : s[2]}, v,
          "batched contraction shape");
    // Visit the independent state update first. Its producer can run
    // ahead of activation-only work, shortening the state-only prefix.
    Value table = visit(state), vec = visit(x);
    return emit(v, transpose ? "dot.rows" : "dot.columns", {vec, table},
                {stateBase.at(input(state, 2)), s[0] / 2, s[1] / vl, s[2]});
  }

  // The generic optimizer represents fused elementwise maps as a local
  // expression DAG. Keep its evaluation order and trailing-axis broadcasts.
  // Infer the shape of each subexpression before expanding it into windows;
  // a scalar subtree remains a scalar even when the root is a long vector.
  Value compound(Value v, DictionaryAttr desc) {
    auto steps = desc.getAs<ArrayAttr>("steps");
    Operation *op = v.getDefiningOp();
    int start = op->getNumOperands();
    SmallVector<Value> regs(start + steps.size());
    SmallVector<SmallVector<int64_t>> extents(regs.size());
    for (int i = 0; i < start; ++i)
      extents[i].assign(shape(op->getOperand(i)));
    auto read = [&](auto &&self, int reg) -> Value {
      check(reg >= 0 && reg < int(regs.size()), v, "invalid expression register");
      if (regs[reg])
        return regs[reg];
      if (reg < start)
        return regs[reg] = visit(op->getOperand(reg));
      auto step = cast<DictionaryAttr>(steps[reg - start]);
      StringRef code = step.getAs<StringAttr>("opcode").getValue();
      check(step.getAs<TypeAttr>("type").getValue().isF32(), v, "unsupported compound element type");
      auto args = step.getAs<DenseI64ArrayAttr>("args").asArrayRef();
      SmallVector<int64_t> refs(args);
      check(llvm::all_of(refs, [&](auto a) { return a >= 0 && a < reg; }), v, "noncausal expression");
      if (code == "div") {
        check(approx && refs.size() == 2 && refs[0] < start && refs[1] >= start, v, "strict or nonreciprocal division");
        auto one = op->getOperand(refs[0]);
        auto root = cast<DictionaryAttr>(steps[refs[1] - start]);
        auto inputs = root.getAs<DenseI64ArrayAttr>("args").asArrayRef();
        check(count(one) == 1 && elem(one).isF32() && bits(one).front() == 0x3f800000 &&
                  root.getAs<StringAttr>("opcode").getValue() == "sqrt" && inputs.size() == 1,
              v, "requires reciprocal square root");
        code = "rsqrt";
        refs.assign(inputs);
      } else {
        check(code == "add" || code == "mul" || code == "sub" || code == "max" || code == "min" || code == "neg" ||
                  code == "tanh" || code == "abs" || code == "exp",
              v, "unsupported scalar expression " + code);
      }
      auto &sizes = extents[reg];
      SmallVector<Value> operands;
      for (auto r : refs) {
        operands.push_back(self(self, r));
        auto &extent = extents[r];
        if (extent.size() > sizes.size())
          sizes.insert(sizes.begin(), extent.size() - sizes.size(), 1);
        for (unsigned i = 0; i < extent.size(); ++i) {
          auto &dim = sizes[sizes.size() - i - 1];
          auto d = extent[extent.size() - i - 1];
          check(dim == 1 || d == 1 || dim == d, v, "incompatible scalar broadcast");
          dim = std::max(dim, d);
        }
      }
      int64_t n = 1;
      for (auto x : sizes) {
        check(x > 0 && n <= count(v) / x, v, "compound result overflow");
        n *= x;
      }
      bool rows = !sizes.empty() && sizes.back() == 1;
      check(rows || n == 1 || n % vl == 0, v, "partial vector in scalar map");
      auto type = VectorType::get({rows ? n : (n + vl - 1) / vl, vl}, b.getF32Type());
      return regs[reg] =
                 tile::WindowOp::create(b, v.getLoc(), type, operands, (code + ".f32").str(), sizes, graph.ids.at(v))
                     .getResult();
    };
    int out = desc.getAs<IntegerAttr>("result").getInt();
    auto result = read(read, out);
    check(Shape(extents[out]) == shape(v) && elem(v).isF32(), v, "wrong compound result layout");
    return result;
  }

  Value select(Value v) {
    Operation *op = v.getDefiningOp();
    DeviceParameters fields(op);
    auto what = step(v);
    if (isa<kernel::LiteralOp>(op)) {
      check(elem(v).isF32(), v, "unconsumed non-f32 literal");
      return emit(v, "load", {}, {planar(v)});
    }
    auto desc = op->getAttrOfType<DictionaryAttr>("program");
    if (desc.getAs<ArrayAttr>("steps").size() > 1)
      return compound(v, desc);
    if (what == "linear") {
      auto x = input(v);
      check(count(v) == count(x) && elem(v) == elem(x) && stripes(v) == stripes(x), v,
            "reshape would change physical vector order");
      auto value = visit(x);
      return emit(v, "view", {value}, {}, cast<VectorType>(value.getType()).getShape().front());
    }
    if (what == "take") {
      auto w = input(v), i = input(v, 1);
      int index = port(i);
      check(fields.integer("axis", 0) == 0 && shape(w).size() == 2 && elem(w).isF32() && shape(w)[1] % vl == 0 &&
                count(v) == shape(w)[1],
            v, "indexed loads require a row of whole vectors");
      domain(index, shape(w)[0], v);
      const bool blocked = packed.count(w);
      return emit(v, blocked ? "gather.tile" : "gather.row", {visit(i)},
                  {blocked ? packed.at(w) : planar(w, true), index, shape(w)[1] / vl});
    }
    if (what == "le" || what == "eq") {
      int reg = port(input(v, 1));
      ramp(input(v));
      check(count(v) % vl == 0, v, "partial counter comparison");
      domain(reg, count(v), v);
      return emit(v, what == "le" ? "ramp.le" : "ramp.eq", {visit(input(v, 1))}, {reg, count(v) / vl});
    }
    if (what == "select" && elem(v).isF16() && stateBase.count(input(v, 2)))
      return update(v);
    if (matrixOp(v))
      return dot(v, v, false);
    if (what == "batch_product")
      return batched(v);
    if (what == "cast") {
      Value x = input(v);
      if (elem(v).isInteger(32) && step(x) == "arg_max") {
        DeviceParameters p(x.getDefiningOp());
        Value logits = input(x);
        int64_t axis = p.integer("axis", 0);
        check((axis == -1 || axis + 1 == int64_t(shape(logits).size())) && !p.integer("select_last_index", 0) &&
                  count(x) == 1 && elem(logits).isF32(),
              v, "requires a scalar first-index ArgMax on the last axis");
        resultRange = count(logits);
        check(resultRange > 0 && resultRange <= 65535, v, "result does not fit the output channel");
        if (matrixOp(logits) && logits.getDefiningOp()->getNumOperands() == 2 && logits.hasOneUse())
          return dot(v, logits, true);
        check(resultRange % vl == 0, v, "partial vector reduction");
        return emit(v, "argmax", {visit(logits)}, {resultRange / vl});
      }
      check((elem(v).isF16() && elem(x).isF32()) || (elem(v).isF32() && elem(x).isF16()), v,
            "unsupported vector conversion");
      return emit(v, elem(v).isF16() ? "convert.f32.f16" : "convert.f16.f32", {visit(x)});
    }
    if (what == "div") {
      Value x = input(v), y = input(v, 1);
      check(approx && elem(x).isF32() && count(x) == 1 && bits(x).front() == 0x3f800000 && step(y) == "sqrt" &&
                elem(v).isF32(),
            v, "unsupported division or strict inverse root");
      bool rows = !shape(v).empty() && shape(v).back() == 1;
      check(rows || count(v) == 1 || count(v) % vl == 0, v, "partial inverse root");
      return emit(v, "rsqrt.f32", {visit(input(y))}, {}, rows ? count(v) : 0);
    }
    if (what == "mean" || what == "maximum" || what == "sum") {
      checkLast(v);
      auto x = input(v);
      auto n = shape(x).back() / vl;
      check(n && (n & (n - 1)) == 0 && shape(x).back() == n * vl && elem(x).isF32(), v,
            "row fold requires a power of two full vectors");
      return emit(v, what, {visit(x)}, {count(v), n}, count(v));
    }
    if (what == "add" || what == "sub" || what == "mul" || what == "tanh" || what == "neg" || what == "abs" ||
        what == "exp" || what == "max" || what == "min" || what == "select") {
      check(elem(v).isF32(), v, "expected f32 vector result");
      SmallVector<Value> inputs;
      for (auto x : op->getOperands())
        inputs.push_back(visit(x));
      if (what == "select")
        std::rotate(inputs.begin(), inputs.begin() + 1, inputs.end());
      bool scalarRows = shape(v).size() && shape(v).back() == 1;
      check(scalarRows || count(v) == 1 || count(v) % vl == 0, v, "partial vector operation");
      return emit(v, (what + ".f32").str(), inputs, {}, scalarRows ? count(v) : 0);
    }
    check(false, v, "no indexed device instruction for " + what);
    return {};
  }

  Value visit(Value v) {
    if (auto value = converted.lookup(v))
      return value;
    check(v.getDefiningOp(), v, "unbound external input");
    auto result = select(v);
    converted[v] = result;
    return result;
  }

  OwningOpRef<ModuleOp> build(Program program) {
    auto dist = source->getAttrOfType<DictionaryAttr>("tsp.distribution");
    auto ranks = dist.getAs<DenseI64ArrayAttr>("ranks");
    check(ranks.size() == 1 && !dist.get("binding") && !dist.get("sharding"), {},
          "indexed I/O requires one physical rank");
    for (auto v : graph.values) {
      auto t = dyn_cast<RankedTensorType>(v.getType());
      check(t && t.hasStaticShape(), v, "stream windows must have static shapes");
      int64_t limit = int64_t(1) << 30;
      for (auto d : t.getShape()) {
        check(d > 0 && d <= limit, v, "invalid extent for indexed DMA");
        limit /= d;
      }
    }
    auto ret = dyn_cast<func::ReturnOp>(fn.front().back());
    check(ret && ret.getNumOperands() + 1 == fn.getNumArguments(), {}, "unpaired state arguments");
    plan();
    int64_t low = cursor();
    for (auto v : fn.getArguments().drop_front(2)) {
      check(shape(v).size() == 3 && elem(v).isF16() && count(v) % vl == 0, v, "invalid state shape");
      stateBase[v] = cursor();
      room(count(v) * 2, v);
      data.resize(data.size() + count(v) * 2);
    }
    int64_t high = cursor();

    OwningOpRef<ModuleOp> target(ModuleOp::create(loc));
    b.setInsertionPointToStart(target->getBody());
    auto sig = fn->getAttrOfType<DictionaryAttr>("tsp.signature");
    auto interface = [&](StringRef key, ValueRange values, SmallVectorImpl<Type> &types) {
      SmallVector<Attribute> ports;
      for (auto [ordinal, v] : llvm::enumerate(values)) {
        auto type = physical(v);
        NamedAttrList port(cast<DictionaryAttr>(sig.getAs<ArrayAttr>(key)[ordinal]));
        port.set("type", TypeAttr::get(type));
        ports.push_back(b.getDictionaryAttr(port));
        types.push_back(type);
      }
      return b.getArrayAttr(ports);
    };
    SmallVector<Type> ins, outs;
    auto in = interface("inputs", fn.getArguments(), ins);
    auto out = interface("outputs", ret.getOperands(), outs);
    auto tiled = func::FuncOp::create(b, loc, "tile", b.getFunctionType(ins, outs));
    tiled->setAttr("tsp.signature",
                   b.getDictionaryAttr({b.getNamedAttr("inputs", in), b.getNamedAttr("outputs", out)}));
    b.setInsertionPointToStart(tiled.addEntryBlock());
    for (auto [src, dst] : llvm::zip_equal(fn.getArguments(), tiled.getArguments()))
      converted[src] = dst;
    DenseSet<Value> outputs;
    int index = -1;
    for (auto [ordinal, v] : llvm::enumerate(ret.getOperands())) {
      if (elem(v).isInteger(32) && count(v) == 1) {
        check(index < 0, v, "expected one scalar result");
        index = ordinal;
        continue;
      }
      check(step(v) == "select" && stateBase.count(input(v, 2)), v, "unbound state output");
      Value old = input(v, 2);
      check(old.hasOneUse() && outputs.insert(old).second, v, "state updates need distinct, unaliased inputs");
      states.push_back(b.getDenseI64ArrayAttr(
          {cast<BlockArgument>(old).getArgNumber(), int64_t(ordinal), stateBase.at(old), count(v) * 2 / vl}));
    }
    check(index >= 0, {}, "no scalar index result");
    visit(ret.getOperand(index));
    SmallVector<Value> results;
    for (auto v : ret.getOperands())
      results.push_back(visit(v));
    check(updating.size() == stateBase.size() && states.size() == stateBase.size(), {}, "incomplete state mapping");
    check(resultRange > 0 && symbols > 0, {}, "unbound index domain");
    check(resultRange <= symbols, {}, "a result may address beyond an input table");
    func::ReturnOp::create(b, loc, results);

    auto revision = program.revision + 1;
    NamedAttrList desc(source->getAttrOfType<DictionaryAttr>("tsp.program"));
    desc.set("level", b.getI64IntegerAttr(int64_t(Level::Tile)));
    desc.set("entry", FlatSymbolRefAttr::get(tiled));
    desc.set("revision", b.getI64IntegerAttr(revision));
    auto lowered = GraphIndex::build(*target);
    if (failed(lowered))
      throw Refusal{loc, "invalid physical graph"};
    (*target)->setAttr("tsp.graph", lowered->encode(b.getContext(), revision));
    (*target)->setAttr("tsp.program", b.getDictionaryAttr(desc));
    (*target)->setAttr("tsp_tile.machine_sha256", b.getStringAttr(sched::machine().sha256));
    (*target)->setAttr(
        "tsp.layout",
        b.getDictionaryAttr(
            {b.getNamedAttr("revision", b.getI64IntegerAttr(revision)),
             b.getNamedAttr("rank", b.getI64IntegerAttr(ranks[0])),
             b.getNamedAttr("format", b.getStringAttr("indexed-dma-v1")), b.getNamedAttr("signature", sig),
             b.getNamedAttr("state", b.getArrayAttr(states)), b.getNamedAttr("state_begin", b.getI64IntegerAttr(low)),
             b.getNamedAttr("state_end", b.getI64IntegerAttr(high)), b.getNamedAttr("data", b.getStringAttr(data)),
             b.getNamedAttr("positions", b.getI64IntegerAttr(positions ? positions : 65535)),
             b.getNamedAttr("symbols", b.getI64IntegerAttr(symbols)),
             b.getNamedAttr("result_range", b.getI64IntegerAttr(resultRange)),
             b.getNamedAttr("index_result", b.getI64IntegerAttr(index)),
             b.getNamedAttr("approximate_f32_matmul", b.getBoolAttr(approx))}));
    if (auto stats = source->getAttr("tsp.opt_stats"))
      (*target)->setAttr("tsp.opt_stats", stats);
    return target;
  }
};
} // namespace

bool indexedABI(Program program) {
  // The transport exposes two i32 counters, an optional set of persistent
  // buffers and one i32 return port. Regular tensor calls use the resident ABI.
  if (!sched::machine().indexedDMA || program.entry.getNumArguments() < 2)
    return false;
  auto scalar = [](Type t) {
    auto a = dyn_cast<RankedTensorType>(t);
    return a && a.hasStaticShape() && a.getNumElements() == 1 && a.getElementType().isInteger(32);
  };
  auto types = program.entry.getArgumentTypes();
  if (!scalar(types[0]) || !scalar(types[1]) || !llvm::any_of(program.entry.getResultTypes(), scalar))
    return false;
  auto ret = dyn_cast<func::ReturnOp>(program.entry.front().back());
  if (!ret || !llvm::any_of(ret.getOperands(), [&](Value v) {
        return scalar(v.getType()) && step(v) == "cast" && step(input(v)) == "arg_max";
      }))
    return false;
  // Scalar arithmetic also has i32 ports. Only a real table lookup by
  // the data counter can request this sequencer ABI.
  for (auto *op : program.entry.getArgument(0).getUsers())
    if (op->getNumOperands() == 2 && op->getOperand(1) == program.entry.getArgument(0) && singleStep(op) == "take")
      return true;
  return false;
}

FailureOr<OwningOpRef<ModuleOp>> buildWindows(ModuleOp module, Program program, const GraphIndex &index, bool approx) {
  try {
    Windows generator(module, index, program.entry, approx);
    return generator.build(program);
  } catch (const Refusal &why) {
    return mlir::emitError(why.loc, "unsupported indexed I/O window: ") << why.reason;
  }
}
} // namespace tspc::ir
