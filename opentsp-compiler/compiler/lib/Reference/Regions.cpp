// Dynamic region observations. Only the selected body is entered.
#include "Reference.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/Import.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <functional>

using namespace mlir;
namespace tspc::reference {
namespace {
int64_t normalize(int64_t axis, int64_t rank) {
  if (axis < 0)
    axis += rank;
  if (axis < 0 || axis >= rank)
    throw Error("invalid Scan axis");
  return axis;
}

Tensor slice(const Tensor &input, int64_t axis, int64_t position) {
  auto dims = input.shape;
  int64_t width = dims[axis];
  dims.erase(dims.begin() + axis);
  Tensor result(input.element, dims);
  if (!result.count())
    return result;
  int64_t stride = elements(ArrayRef<int64_t>(dims).drop_front(axis));
  for (int64_t i = 0; i < result.count() / stride; ++i)
    result.copyFrom(i * stride, input, (i * width + position) * stride, stride);
  return result;
}

// Pure symbolic item shape reification for zero-trip Scan/Loop in Reference evaluator.
// Independent of DeviceRegions: never executes the body and never fabricates unknown dims.
static std::optional<Extents> reifyEmptyItemShape(
    Value root, Block &body, const DenseMap<Value, Tensor> &outerValues,
    llvm::function_ref<std::optional<Extents>(unsigned)> resolveArg) {
  auto staticShape = [](Type t) -> std::optional<Extents> {
    auto rt = dyn_cast_if_present<RankedTensorType>(t);
    if (!rt || !rt.hasStaticShape())
      return std::nullopt;
    Extents out(rt.getShape().begin(), rt.getShape().end());
    if (llvm::any_of(out, [](int64_t d) { return d < 0; }))
      return std::nullopt;
    return out;
  };
  auto getIntList = [](Operation *def, StringRef key) -> std::optional<SmallVector<int64_t, 8>> {
    if (auto prog = def->getAttrOfType<DictionaryAttr>("program"))
      if (auto params = prog.getAs<DictionaryAttr>("parameters"))
        if (auto arr = params.getAs<DenseI64ArrayAttr>(key))
          return SmallVector<int64_t, 8>(arr.asArrayRef().begin(), arr.asArrayRef().end());
    return std::nullopt;
  };
  auto getIntAttr = [](Operation *def, StringRef key, int64_t fallback) -> int64_t {
    if (auto prog = def->getAttrOfType<DictionaryAttr>("program"))
      if (auto params = prog.getAs<DictionaryAttr>("parameters"))
        if (auto v = params.getAs<IntegerAttr>(key))
          return v.getInt();
    return fallback;
  };
  auto getStepCode = [](Operation *def) -> StringRef {
    if (auto prog = def->getAttrOfType<DictionaryAttr>("program"))
      if (auto steps = prog.getAs<ArrayAttr>("steps"); steps && steps.size() == 1)
        if (auto st = dyn_cast<DictionaryAttr>(steps[0]))
          if (auto op = st.getAs<StringAttr>("opcode"))
            return op.getValue();
    return {};
  };
  DenseMap<Value, std::optional<Extents>> memo;
  SmallPtrSet<Value, 16> visiting;
  std::function<std::optional<Extents>(Value, unsigned)> go =
      [&](Value v, unsigned depth) -> std::optional<Extents> {
    if (!v || depth > 32)
      return std::nullopt;
    if (auto it = memo.find(v); it != memo.end())
      return it->second;
    if (!visiting.insert(v).second)
      return std::nullopt;
    auto finish = [&](std::optional<Extents> res) -> std::optional<Extents> {
      visiting.erase(v);
      memo[v] = res;
      return res;
    };
    if (auto arg = dyn_cast<BlockArgument>(v); arg && arg.getOwner() == &body)
      return finish(resolveArg(arg.getArgNumber()));
    if (auto it = outerValues.find(v); it != outerValues.end()) {
      if (llvm::any_of(it->second.shape, [](int64_t d) { return d < 0; }))
        return finish(std::nullopt);
      return finish(it->second.shape);
    }
    Operation *def = v.getDefiningOp();
    if (!def)
      return finish(std::nullopt);
    if (isa<kernel::LiteralOp, source::LiteralOp>(def))
      return finish(staticShape(v.getType()));
    if (def->getNumRegions() != 0 || def->getBlock() != &body)
      return finish(std::nullopt);
    StringRef opName = def->getName().getStringRef();
    StringRef code = getStepCode(def);
    if (opName == "tsp_struct.view" && def->getNumOperands() == 1)
      return finish(go(def->getOperand(0), depth + 1));
    if (isa<kernel::MapOp>(def) && def->getNumOperands() >= 1) {
      SmallVector<Extents, 4> opShapes;
      size_t outRank = 0;
      for (Value opnd : def->getOperands()) {
        auto sh = go(opnd, depth + 1);
        if (!sh)
          return finish(staticShape(v.getType()));
        outRank = std::max(outRank, sh->size());
        opShapes.push_back(std::move(*sh));
      }
      Extents out(outRank, 1);
      for (size_t d = 0; d < outRank; ++d) {
        int64_t cur = 1;
        for (const auto &sh : opShapes) {
          size_t skip = outRank - sh.size();
          if (d < skip)
            continue;
          int64_t x = sh[d - skip];
          if (x < 0)
            return finish(std::nullopt);
          if (x == 1)
            continue;
          if (cur == 1)
            cur = x;
          else if (cur != x)
            return finish(std::nullopt);
        }
        out[d] = cur;
      }
      return finish(out);
    }
    if (isa<kernel::ReindexOp>(def) && def->getNumOperands() >= 1) {
      if (code == "permute") {
        auto inSh = go(def->getOperand(0), depth + 1);
        if (!inSh)
          return finish(staticShape(v.getType()));
        int64_t r = int64_t(inSh->size());
        SmallVector<int64_t, 8> perm;
        if (auto p = getIntList(def, "perm"))
          perm = *p;
        else
          for (int64_t d = r - 1; d >= 0; --d)
            perm.push_back(d);
        if (int64_t(perm.size()) != r)
          return finish(std::nullopt);
        SmallVector<bool, 8> seen(r, false);
        Extents out;
        for (int64_t idx : perm) {
          if (idx < 0 || idx >= r || seen[idx])
            return finish(std::nullopt);
          seen[idx] = true;
          out.push_back((*inSh)[idx]);
        }
        return finish(out);
      }
      if (code == "insert_units" || code == "drop_units") {
        auto inSh = go(def->getOperand(0), depth + 1);
        auto axesOpt = getIntList(def, "axes");
        if (!inSh)
          return finish(staticShape(v.getType()));
        if (!axesOpt)
          return finish(staticShape(v.getType()));
        int64_t inRank = int64_t(inSh->size());
        if (code == "insert_units") {
          int64_t outRank = inRank + int64_t(axesOpt->size());
          SmallVector<bool, 8> unit(outRank, false);
          for (int64_t a : *axesOpt) {
            if (a < 0)
              a += outRank;
            if (a < 0 || a >= outRank || unit[a])
              return finish(std::nullopt);
            unit[a] = true;
          }
          Extents out;
          size_t j = 0;
          for (int64_t d = 0; d < outRank; ++d)
            out.push_back(unit[d] ? 1 : (*inSh)[j++]);
          return finish(out);
        }
        SmallVector<bool, 8> drop(inRank, false);
        if (axesOpt->empty()) {
          for (int64_t d = 0; d < inRank; ++d)
            drop[d] = ((*inSh)[d] == 1);
        } else {
          for (int64_t a : *axesOpt) {
            if (a < 0)
              a += inRank;
            if (a < 0 || a >= inRank || drop[a])
              return finish(std::nullopt);
            drop[a] = true;
          }
        }
        Extents out;
        for (int64_t d = 0; d < inRank; ++d)
          if (!drop[d])
            out.push_back((*inSh)[d]);
        return finish(out);
      }
      if (code == "segment") {
        SmallVector<Extents, 4> opShapes;
        for (Value opnd : def->getOperands()) {
          auto sh = go(opnd, depth + 1);
          if (!sh)
            return finish(staticShape(v.getType()));
          opShapes.push_back(std::move(*sh));
        }
        int64_t r = int64_t(opShapes[0].size());
        int64_t axis = getIntAttr(def, "axis", 0);
        if (axis < 0)
          axis += r;
        if (axis < 0 || axis >= r)
          return finish(std::nullopt);
        Extents out = opShapes[0];
        for (size_t k = 1; k < opShapes.size(); ++k) {
          if (int64_t(opShapes[k].size()) != r)
            return finish(std::nullopt);
          int64_t next = 0;
          if (llvm::AddOverflow(out[axis], opShapes[k][axis], next))
            return finish(std::nullopt);
          out[axis] = next;
        }
        return finish(out);
      }
      return finish(staticShape(v.getType()));
    }
    if (isa<kernel::FoldOp>(def) && def->getNumOperands() >= 1) {
      if (auto st = staticShape(v.getType()))
        return finish(st);
      auto inSh = go(def->getOperand(0), depth + 1);
      auto axesOpt = getIntList(def, "axes");
      if (!inSh || !axesOpt)
        return finish(std::nullopt);
      int64_t r = int64_t(inSh->size());
      SmallVector<bool, 8> isRed(r, false);
      for (int64_t a : *axesOpt) {
        if (a < 0)
          a += r;
        if (a < 0 || a >= r)
          return finish(std::nullopt);
        isRed[a] = true;
      }
      bool kd = getIntAttr(def, "keepdims", 1) != 0;
      Extents out;
      for (int64_t d = 0; d < r; ++d) {
        if (isRed[d]) {
          if (kd)
            out.push_back(1);
        } else {
          out.push_back((*inSh)[d]);
        }
      }
      return finish(out);
    }
    if (isa<kernel::GenerateOp>(def))
      return finish(staticShape(v.getType()));
    return finish(std::nullopt);
  };
  return go(root, 0);
}

Tensor stack(ArrayRef<Tensor> rows, const ir::ValueFacts &fact, Type element, int64_t axis, bool reverse,
             const std::optional<Extents> &reifiedShape = std::nullopt) {
  std::optional<Extents> emptyDims;
  if (rows.empty()) {
    if (fact.shape && llvm::all_of(*fact.shape, [](int64_t d) { return d >= 0; }))
      emptyDims = *fact.shape;
    else if (reifiedShape && llvm::all_of(*reifiedShape, [](int64_t d) { return d >= 0; }))
      emptyDims = *reifiedShape;
    else
      throw Error("missing empty scan item shape");
  }
  auto dims = rows.empty() ? *emptyDims : rows.front().shape;
  auto k = normalize(axis, dims.size() + 1);
  dims.insert(dims.begin() + k, rows.size());
  Tensor result(element, dims);
  if (!result.count())
    return result;
  int64_t inner = elements(ArrayRef<int64_t>(dims).drop_front(k + 1));
  int64_t outer = elements(ArrayRef<int64_t>(dims).take_front(k));
  for (auto [i, row] : llvm::enumerate(rows)) {
    if (row.shape != rows.front().shape)
      throw Error("inconsistent scan item dimensions");
    int64_t pos = reverse ? rows.size() - i - 1 : i;
    for (int64_t j = 0; j < outer; ++j)
      result.copyFrom((j * int64_t(rows.size()) + pos) * inner, row, j * inner, inner);
  }
  return result;
}

bool predicate(const Tensor &t) {
  if (!t.element.isInteger(1) || t.count() != 1)
    throw Error("expected a single boolean predicate");
  return t.read<uint8_t>(0);
}
} // namespace

Results Evaluator::control(Application op, ArrayRef<Tensor> inputs) {
  if (op.getKind() == "If") {
    StringRef branch = predicate(inputs[0]) ? "then_branch" : "else_branch";
    for (auto [i, name] : llvm::enumerate(op.getRegionNames()))
      if (cast<StringAttr>(name).getValue() == branch)
        return run(op.getRegion(i).front(), {});
    throw Error("missing selected branch");
  }
  if (op.getKind() == "Scan" && op.getSince() == 8) {
    auto &body = op.getRegion(0).front();
    auto slotDict = op->getAttrOfType<DictionaryAttr>("tsp.slots");
    auto slots = slotDict ? slotDict.getAs<DenseI64ArrayAttr>("inputs") : DenseI64ArrayAttr();
    if (!slots)
      throw Error("missing or malformed tsp.slots inputs");
    int64_t count = op.integer("num_scan_inputs").value_or(-1);
    int64_t carried = int64_t(slots.size()) - 1 - count;
    if (count < 1 || carried < 0 || carried > op.getNumResults())
      throw Error("invalid batched scan signature");
    auto &sample = inputs[slots[1 + carried]];
    auto reverse = op.array("directions").value_or(SmallVector<int64_t>(count, 0));
    if (sample.shape.size() < 2 || reverse.size() != size_t(count))
      throw Error("invalid batched scan dimensions");
    auto batches = sample.shape[0], length = sample.shape[1];
    Results result;
    for (auto [k, output] : llvm::enumerate(op->getResults())) {
      if (int64_t(k) < carried) {
        result.emplace_back(getElementTypeOrSelf(output), inputs[slots[1 + k]].shape);
      } else {
        auto item = body.back().getOperand(k);
        auto &fact = facts.values[index.ids.at(item)];
        Extents shape{batches, length};
        if (!fact.shape) throw Error("unresolved batched scan item");
        llvm::append_range(shape, *fact.shape);
        result.emplace_back(getElementTypeOrSelf(output), shape);
      }
    }
    for (int64_t b = 0; b < batches; ++b) {
      auto limit = slots[0] >= 0 ? inputs[slots[0]].read<int64_t>(b) : length;
      if (limit < 0 || limit > length) throw Error("invalid batched scan length");
      Results state;
      for (int64_t j = 0; j < carried; ++j)
        state.push_back(slice(inputs[slots[1 + j]], 0, b));
      for (int64_t t = 0; t < limit; ++t) {
        Results args(state);
        for (int64_t j = 0; j < count; ++j) {
          auto &values = inputs[slots[1 + carried + j]];
          args.push_back(slice(slice(values, 0, b), 0, reverse[j] ? limit - 1 - t : t));
        }
        auto next = run(body, args);
        if (next.size() != result.size()) throw Error("batched scan result count");
        state.assign(next.begin(), next.begin() + carried);
        for (size_t j = carried; j < next.size(); ++j) {
          auto n = next[j].count();
          result[j].copyFrom((b * length + t) * n, next[j], 0, n);
        }
      }
      for (int64_t j = 0; j < carried; ++j)
        result[j].copyFrom(b * state[j].count(), state[j], 0, state[j].count());
    }
    return result;
  }
  bool loop = op.getKind() == "Loop";
  if (!loop && (op.getKind() != "Scan" || op.getSince() < 9))
    throw Error("unhandled recurrent operation");
  Block &body = op.getRegion(0).front();
  auto slotDict = op->getAttrOfType<DictionaryAttr>("tsp.slots");
  auto slots = slotDict ? slotDict.getAs<DenseI64ArrayAttr>("inputs") : DenseI64ArrayAttr();
  if (!slots)
    throw Error("missing or malformed tsp.slots inputs");
  int64_t sequences = loop ? 0 : op.integer("num_scan_inputs").value_or(-1);
  int64_t carries = int64_t(slots.size()) - (loop ? 2 : sequences);
  if (carries < 0 || sequences < 0 || unsigned(carries) > op.getNumResults())
    throw Error("invalid carry signature");
  int64_t scans = op.getNumResults() - carries;
  Results state;
  for (int64_t i = 0; i < carries; ++i)
    state.push_back(inputs[slots[(loop ? 2 : 0) + i]]);
  auto axes = op.array("scan_input_axes").value_or(SmallVector<int64_t>(sequences, 0));
  auto reverse = op.array("scan_input_directions").value_or(SmallVector<int64_t>(sequences, 0));
  auto outputs = op.array("scan_output_axes").value_or(SmallVector<int64_t>(scans, 0));
  auto directions = op.array("scan_output_directions").value_or(SmallVector<int64_t>(scans, 0));
  bool active = true;
  bool condVal = true;
  bool hasCond = false;
  int64_t limit = INT64_MAX;
  if (loop) {
    if (slots[0] >= 0)
      limit = inputs[slots[0]].read<int64_t>(0);
    if (slots[1] >= 0) {
      hasCond = true;
      active = condVal = predicate(inputs[slots[1]]);
    }
  } else {
    if (sequences == 0)
      throw Error("expected at least one scan input");
    for (int64_t i = 0; i < sequences; ++i) {
      auto &shape = inputs[carries + i].shape;
      axes[i] = normalize(axes[i], shape.size());
      if (i && limit != shape[axes[i]])
        throw Error("incompatible Scan lengths");
      limit = shape[axes[i]];
    }
  }
  std::vector<Results> history(scans);
  Builder b(module);
  for (int64_t step = 0; active && step < limit; ++step) {
    Results args;
    if (loop) {
      Tensor iteration(b.getI64Type(), {}), condition(b.getI1Type(), {});
      iteration.write<int64_t>(0, step);
      condition.write<uint8_t>(0, condVal);
      args = {iteration, condition};
    }
    for (auto &item : state) {
      auto expected = body.getArgument(args.size()).getType();
      if (loop && isa<source::OptionalType>(expected) && !isa<source::OptionalType>(item.element)) {
        Tensor wrapper;
        wrapper.element = expected;
        wrapper.members = {item};
        args.push_back(std::move(wrapper));
      } else
        args.push_back(item);
    }
    for (int64_t i = 0; i < sequences; ++i)
      args.push_back(slice(inputs[carries + i], axes[i], reverse[i] ? limit - step - 1 : step));
    auto next = run(body, args);
    if (next.size() != op.getNumResults() + unsigned(loop))
      throw Error("wrong recurrent body arity");
    if (loop) {
      bool again = predicate(next.front());
      condVal = again;
      if (hasCond)
        active = again;
    }
    state.assign(next.begin() + unsigned(loop), next.begin() + unsigned(loop) + carries);
    for (int64_t i = 0; i < scans; ++i)
      history[i].push_back(next[unsigned(loop) + carries + i]);
  }
  for (int64_t i = 0; i < scans; ++i) {
    Value item = body.back().getOperand(unsigned(loop) + carries + i);
    std::optional<Extents> reified;
    if (history[i].empty()) {
      auto resolveArg = [&](unsigned argNo) -> std::optional<Extents> {
        if (loop) {
          if (argNo < 2 || argNo >= unsigned(2 + carries))
            return std::nullopt;
          const auto &s = inputs[slots[argNo]].shape;
          return llvm::all_of(s, [](int64_t d) { return d >= 0; }) ? std::optional<Extents>(s) : std::nullopt;
        }
        if (argNo < unsigned(carries)) {
          const auto &s = inputs[slots[argNo]].shape;
          return llvm::all_of(s, [](int64_t d) { return d >= 0; }) ? std::optional<Extents>(s) : std::nullopt;
        }
        unsigned si = argNo - unsigned(carries);
        if (si < unsigned(sequences)) {
          Extents s = inputs[slots[carries + si]].shape;
          if (axes[si] >= 0 && axes[si] < int64_t(s.size()))
            s.erase(s.begin() + axes[si]);
          return llvm::all_of(s, [](int64_t d) { return d >= 0; }) ? std::optional<Extents>(s) : std::nullopt;
        }
        return std::nullopt;
      };
      reified = reifyEmptyItemShape(item, body, values, resolveArg);
    }
    state.push_back(stack(history[i], facts.values[index.ids.at(item)], getElementTypeOrSelf(item),
                          outputs[i], directions[i], reified));
  }
  return state;
}
} // namespace tspc::reference

namespace tspc::reference {
Results Evaluator::conditional(Operation *op, ArrayRef<Tensor> inputs) {
  return run(op->getRegion(predicate(inputs.front()) ? 0 : 1).front(), inputs.drop_front());
}

Results Evaluator::loop(Operation *op, ArrayRef<Tensor> inputs) {
  Results actual(inputs);
  unsigned carried = op->getNumResults();
  for (;;) {
    auto condition = run(op->getRegion(0).front(), actual);
    if (condition.size() != 1)
      throw Error("expected a single while condition");
    if (!predicate(condition.front()))
      return Results(actual.begin(), actual.begin() + carried);
    auto next = run(op->getRegion(1).front(), actual);
    if (next.size() != carried)
      throw Error("while body returned incorrect carry count");
    std::copy(next.begin(), next.end(), actual.begin());
  }
}
} // namespace tspc::reference
