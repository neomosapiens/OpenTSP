#include "tspc/Sched/Images.h"
#include "tspc/Sched/LaneDemand.h"
#include "tspc/Sched/MemoryAccess.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <limits>
#include <set>
#include <vector>

using namespace mlir;
namespace tspc::sched {
ImageWalk::ImageWalk(ModuleOp module, Block &body, bool demandArgs, llvm::ArrayRef<int64_t> customOrder,
                     ImagePolicy policy)
    : module(module), body(body), policy(policy), demandArgs(demandArgs) {
  for (auto r : module.getOps<tile::ResidentOp>()) {
    hasResidents = true;
    if (r.getRole() == "state")
      hasStateResidents = true;
  }
  auto number = [&](Value value) {
    ids[value] = values.size();
    values.push_back(value);
    first.push_back(-1);
    last.push_back(-1);
  };
  for (Value arg : body.getArguments())
    number(arg);
  llvm::SmallVector<Operation *> rawOps;
  for (auto &op : body) {
    if (isa<tile::StateLoadOp, tile::StateStoreOp, tile::WriteRowOp, tile::LoadSlotOp>(op))
      hasStateOps = true;
    if (!isa<func::ReturnOp>(op))
      rawOps.push_back(&op);
    for (Value output : op.getResults())
      number(output);
  }
  if (customOrder.empty()) {
    operations.assign(rawOps.begin(), rawOps.end());
  } else {
    opOrder.assign(customOrder.begin(), customOrder.end());
    bool valid = customOrder.size() == rawOps.size();
    llvm::SmallVector<uint8_t> seen(rawOps.size(), 0);
    llvm::DenseSet<Operation *> emittedOps;
    if (valid) {
      operations.reserve(rawOps.size());
      for (int64_t idx : customOrder) {
        if (idx < 0 || idx >= int64_t(rawOps.size()) || seen[size_t(idx)]) {
          valid = false;
          break;
        }
        Operation *op = rawOps[size_t(idx)];
        for (Value input : op->getOperands()) {
          if (Operation *def = input.getDefiningOp();
              def && def->getBlock() == &body && !emittedOps.contains(def)) {
            valid = false;
            break;
          }
        }
        if (!valid)
          break;
        seen[size_t(idx)] = 1;
        emittedOps.insert(op);
        operations.push_back(op);
      }
    }
    if (!valid) {
      invalidOrder = true;
      operations.clear();
      return;
    }
  }
  const int64_t numArgs = int64_t(body.getNumArguments());
  for (int64_t pos = 0; pos < int64_t(operations.size()); ++pos) {
    Operation *op = operations[size_t(pos)];
    for (Value input : op->getOperands()) {
      int64_t id = ids.at(input);
      if (demandArgs && id < numArgs && first[id] < 0)
        first[id] = pos;
      last[id] = pos;
    }
    for (Value output : op->getResults()) {
      int64_t id = ids.at(output);
      first[id] = pos;
    }
  }
  if (auto ret = dyn_cast<func::ReturnOp>(body.back())) {
    const int64_t endPos = int64_t(operations.size());
    for (Value rv : ret.getOperands()) {
      int64_t id = ids.at(rv);
      if (demandArgs && id < numArgs && first[id] < 0)
        first[id] = endPos;
      last[id] = endPos;
    }
  }
  if (demandArgs) {
    argsAtPos.resize(operations.size() + 1);
    for (int64_t a = 0; a < numArgs; ++a)
      if (first[a] >= 0)
        argsAtPos[size_t(first[a])].push_back(a);
  }
  if (!hasResidents && !hasStateOps) {
    if (!demandArgs)
      argRows = waveArgumentRows(body);
    unobservedTails = unobservedMxmTails(body);
    snapshotLoads = mutableLoadSnapshots(body);
  }
}

bool ImageWalk::place(int64_t begin, int64_t end, const Retained &previous, Scheduler &s, Retained &next) const {
  if (invalidOrder || begin < 0 || end <= begin || end > size() || (begin == 0 && !previous.empty()) ||
      !isa<func::ReturnOp>(body.back()) || hasStateResidents || (demandArgs && (hasResidents || hasStateOps))) {
    s.error = "invalid image interval or continuation kind";
    return false;
  }
  s.reuse = true;
  s.chain |= policy.chain;
  // Static images pin every inherited word (live_in). If any inherited
  // word is in bank 0 / non-map quad, or half of any slice's bank 1
  // capacity is pinned, or boundary/demand-loaded inputs/outputs exceed the
  // narrow map-quad frontier, allow all quads and both banks.
  int64_t quads = 2LL * geometry().MapQuad;
  int64_t bank1Cap = geometry().TextBase - geometry().ValueBase;
  int64_t results = (end == size() || !demandArgs) ? body.back().getNumOperands() : 0;
  bool wideLive = false;
  SmallVector<int, 96> bank1Pinned(2 * geometry().SlicesPerHemi, 0);
  DenseMap<Value, HS> homes;
  std::set<std::pair<int, std::vector<int>>> inherited;
  for (const auto &[id, saved] : previous) {
    if (id < 0 || id >= int64_t(values.size()) || last[id] < begin || saved.patchArg >= 0) {
      s.error = "invalid image live-in";
      return false;
    }
    auto home = saved;
    home.id = 0;
    homes[values[id]] = {home, 0};
    s.alloc.pin(home);
    if (saved.bank() == 1)
      inherited.emplace(saved.addr, std::vector<int>(saved.slices.begin(), saved.slices.end()));
    if (saved.bank() == 0)
      wideLive = true;
    for (int sl : saved.slices) {
      if ((sl % geometry().SlicesPerHemi) / 4 >= geometry().MapQuad)
        wideLive = true;
      if (saved.bank() == 1 && sl >= 0 && sl < int(bank1Pinned.size()) && ++bank1Pinned[sl] * 2 >= bank1Cap)
        wideLive = true;
    }
  }
  // The cap bounds words, not images: what a predecessor left behind still occupies them.
  s.alloc.valueWordCap = int(policy.sramWords);
  s.alloc.valueSlotsUsed = int(inherited.size());
  if (policy.sramWords > 0 && int64_t(inherited.size()) > policy.sramWords) {
    s.error = "image live-in exceeds the SRAM word cap";
    return false;
  }
  llvm::SmallVector<int64_t, 64> frameArgs;
  if (demandArgs) {
    for (int64_t pos = begin; pos < end; ++pos) {
      const auto &vec = argsAtPos[size_t(pos)];
      frameArgs.append(vec.begin(), vec.end());
    }
    if (end == size()) {
      const auto &vec = argsAtPos[size_t(size())];
      frameArgs.append(vec.begin(), vec.end());
    }
    llvm::sort(frameArgs);
  }
  int64_t entryArgs = demandArgs ? int64_t(frameArgs.size()) : int64_t(body.getNumArguments());
  s.imageBanks = wideLive || entryArgs > quads * geometry().ValueBase || results > quads * bank1Cap ||
                 int64_t(previous.size()) > quads * bank1Cap;
  if (policy.wide)
    s.imageBanks = *policy.wide;
  mlir::ModuleOp mod = module;
  bool begun = false;
  if (demandArgs) {
    static const llvm::DenseMap<mlir::Value, int> emptyRows;
    begun = s.beginImage(body, emptyRows, unobservedTails, snapshotLoads, /*entry=*/false);
    if (begun) {
      for (int64_t a : frameArgs) {
        BlockArgument arg = body.getArgument(unsigned(a));
        if (isa<VectorType>(arg.getType())) {
          Home h = s.argHome(int(a), vectorDType(arg.getType()));
          if (s.alloc.overflow) {
            s.error = "image argument allocation failed";
            return false;
          }
          homes[arg] = {h, 0};
        } else {
          s.args.push_back({int(a), std::nullopt});
        }
      }
    }
  } else if (!hasResidents && !hasStateOps) {
    begun = s.beginImage(body, argRows, unobservedTails, snapshotLoads, begin == 0);
  } else if (hasResidents && !hasStateOps) {
    DenseSet<Operation *> sliceOps;
    for (int64_t i = begin; i < end; ++i)
      sliceOps.insert(operations[size_t(i)]);
    begun = s.begin(mod, body, [&](Operation *op) { return sliceOps.contains(op); }, begin == 0);
  } else {
    begun = s.begin(mod, body, [](Operation *) { return true; }, begin == 0);
  }
  if (!begun) {
    if (s.error.empty())
      s.error = "image argument allocation failed";
    return false;
  }
  if (!demandArgs) {
    for (const auto &[i, h] : s.args) {
      if (!h) {
        s.error = "expected vector argument at image entry";
        return false;
      }
      homes[body.getArgument(i)] = {*h, 0};
    }
  }
  auto release = [&](Value v, int64_t position) {
    auto it = homes.find(v);
    if (last[ids.find(v)->second] <= position && it != homes.end()) {
      s.release(it->second);
      homes.erase(it);
    }
  };
  for (int64_t i = begin; i < end; ++i) {
    Operation &op = *operations[i];
    for (auto v : op.getOperands())
      if (!homes.count(v)) {
        s.error = "missing operand at image boundary";
        return false;
      }
    if (!s.op(op, homes))
      return false;
    for (auto v : op.getOperands())
      release(v, i);
    for (auto v : op.getResults())
      release(v, i);
  }
  if (end == size() && !s.op(body.back(), homes))
    return false;
  next.clear();
  if (end < size())
    for (const auto &[value, location] : homes) {
      int64_t id = ids.find(value)->second;
      if (last[id] >= end)
        next.emplace(id, location.h);
    }
  return true;
}

bool ImageWalk::isEffectfulOp(int64_t opIdx) const {
  if (opIdx < 0 || opIdx >= size())
    return false;
  Operation *op = operations[opIdx];
  if (isa<tile::CommitOp, tile::StateLoadOp, tile::StateStoreOp, tile::WriteRowOp, tile::LoadSlotOp>(op))
    return true;
  StringRef sym;
  if (auto l = dyn_cast<tile::LoadOp>(op))
    sym = l.getTable();
  else if (auto m = dyn_cast<tile::MatvecOp>(op))
    sym = m.getWeight();
  else if (auto gm = dyn_cast<tile::GatherMatvecOp>(op))
    sym = gm.getWeight();
  if (!sym.empty()) {
    ModuleOp mod = module;
    if (auto res = mod.lookupSymbol<tile::ResidentOp>(sym))
      return res.getRole() == "state";
  }
  return false;
}

bool ImageWalk::placePlan(ArrayRef<PlanStep> plan, Scheduler &s, std::string &error) const {
  if (!isa<func::ReturnOp>(body.back())) {
    error = "missing tile return terminator";
    return false;
  }

  llvm::DenseSet<int64_t> liveIds;
  for (Value arg : body.getArguments())
    liveIds.insert(ids.at(arg));

  SmallVector<int64_t> effEmitCount(size_t(size()), 0);
  int64_t lastEffOp = -1;

  for (const PlanStep &step : plan) {
    if (step.isDrop) {
      if (step.target < int64_t(body.getNumArguments()) || step.target >= valueCount() ||
          !liveIds.erase(step.target)) {
        error = "invalid drop in execution plan";
        return false;
      }
      continue;
    }
    if (step.target < 0 || step.target >= size()) {
      error = "invalid operation index in execution plan";
      return false;
    }
    if (isEffectfulOp(step.target)) {
      if (effEmitCount[step.target] > 0) {
        error = "cannot replay effectful operation";
        return false;
      }
      if (step.target < lastEffOp) {
        error = "cannot reorder effectful operations";
        return false;
      }
      ++effEmitCount[step.target];
      lastEffOp = step.target;
    }
    Operation *op = operations[step.target];
    for (Value in : op->getOperands()) {
      auto it = ids.find(in);
      if (it == ids.end() || !liveIds.contains(it->second)) {
        error = "operand not live in execution plan";
        return false;
      }
    }
    for (Value res : op->getResults())
      liveIds.insert(ids.at(res));
  }

  for (int64_t i = 0; i < size(); ++i) {
    if (isEffectfulOp(i) && effEmitCount[i] != 1) {
      error = "missing effectful operation in execution plan";
      return false;
    }
  }
  for (Value rv : body.back().getOperands()) {
    auto it = ids.find(rv);
    if (it == ids.end() || !liveIds.contains(it->second)) {
      error = "missing return operand in execution plan";
      return false;
    }
  }

  ModuleOp mod = module;
  bool begun = (!hasResidents && !hasStateOps)
                   ? s.beginImage(body, argRows, unobservedTails, snapshotLoads, true)
                   : s.begin(mod, body, [](Operation *) { return true; }, true);
  if (!begun) {
    error = s.error.empty() ? "plan argument allocation failed" : s.error;
    return false;
  }
  DenseMap<Value, HS> homes;
  for (auto [i, a] : llvm::enumerate(body.getArguments()))
    for (const auto &[idx, h] : s.args)
      if (idx == int(i) && h)
        homes[a] = {*h, 0};

  // Precompute whether each operand/result of every non-drop step has a later
  // use or explicit drop before its next redefinition (or is a block arg,
  // constant, or return operand) in linear time instead of scanning plan suffixes.
  std::vector<size_t> stepOffset;
  std::vector<uint8_t> keepAfter;
  if (s.reuse) {
    stepOffset.resize(plan.size(), 0);
    size_t totalSlots = 0;
    for (size_t stepIdx = 0; stepIdx < plan.size(); ++stepIdx) {
      stepOffset[stepIdx] = totalSlots;
      if (!plan[stepIdx].isDrop) {
        Operation *op = operations[plan[stepIdx].target];
        totalSlots += op->getNumOperands() + op->getNumResults();
      }
    }
    keepAfter.assign(totalSlots, 1);
    std::vector<uint8_t> keep(size_t(valueCount()), 0);
    for (Value rv : body.back().getOperands())
      keep[size_t(ids.at(rv))] = 1;
    for (size_t stepIdx = plan.size(); stepIdx-- > 0;) {
      const PlanStep &step = plan[stepIdx];
      if (step.isDrop) {
        keep[size_t(step.target)] = 1; // explicit drop step handles release
        continue;
      }
      Operation *op = operations[step.target];
      size_t off = stepOffset[stepIdx];
      for (Value v : op->getOperands()) {
        Operation *def = v.getDefiningOp();
        if (def && !isa<arith::ConstantOp>(def))
          keepAfter[off] = keep[size_t(ids.at(v))];
        ++off;
      }
      for (Value r : op->getResults()) {
        Operation *def = r.getDefiningOp();
        if (def && !isa<arith::ConstantOp>(def))
          keepAfter[off] = keep[size_t(ids.at(r))];
        ++off;
      }
      // Match original forward scan order: operand uses win over opJ == defIdx.
      for (Value r : op->getResults())
        keep[size_t(ids.at(r))] = 0;
      for (Value v : op->getOperands())
        keep[size_t(ids.at(v))] = 1;
    }
  }

  for (size_t stepIdx = 0; stepIdx < plan.size(); ++stepIdx) {
    const PlanStep &step = plan[stepIdx];
    if (step.isDrop) {
      Value v = values[step.target];
      auto it = homes.find(v);
      if (it != homes.end()) {
        s.release(it->second);
        homes.erase(it);
      }
      continue;
    }
    Operation &op = *operations[step.target];
    if (!s.op(op, homes)) {
      error = s.error;
      return false;
    }
    if (s.reuse) {
      size_t off = stepOffset[stepIdx];
      for (Value v : op.getOperands()) {
        if (!keepAfter[off++]) {
          auto it = homes.find(v);
          if (it != homes.end()) {
            s.release(it->second);
            homes.erase(it);
          }
        }
      }
      for (Value r : op.getResults()) {
        if (!keepAfter[off++]) {
          auto it = homes.find(r);
          if (it != homes.end()) {
            s.release(it->second);
            homes.erase(it);
          }
        }
      }
    }
  }
  if (!s.op(body.back(), homes)) {
    error = s.error;
    return false;
  }
  if (s.alloc.overflow) {
    error = "SRAM bank " + std::to_string(s.alloc.overflowBank) + " full";
    return false;
  }
  return true;
}

DType vectorDType(mlir::Type type) {
  auto v = mlir::dyn_cast<mlir::VectorType>(type);
  if (!v)
    return DType::F32;
  mlir::Type e = v.getElementType();
  if (e.isInteger(8))
    return DType::I8;
  if (e.isInteger(32))
    return DType::I32;
  if (e.isF16())
    return DType::F16;
  if (mlir::isa<mlir::Float8E4M3FNType>(e))
    return DType::E4M3;
  return DType::F32;
}

bool parseImagePolicy(mlir::DictionaryAttr schedule, ImagePolicy &out) {
  out = {};
  if (mlir::Attribute words = schedule.get("sram_words")) {
    auto value = mlir::dyn_cast<mlir::IntegerAttr>(words);
    if (!value || !value.getType().isSignlessInteger(64) || value.getInt() <= 0 ||
        value.getInt() > std::numeric_limits<int>::max())
      return false;
    out.sramWords = value.getInt();
  }
  if (mlir::Attribute layout = schedule.get("layout_policy")) {
    auto name = mlir::dyn_cast<mlir::StringAttr>(layout);
    if (!name || (name.getValue() != "wide_banks" && name.getValue() != "narrow_banks"))
      return false;
    out.wide = name.getValue() == "wide_banks";
  }
  if (mlir::Attribute chain = schedule.get("chain")) {
    auto value = mlir::dyn_cast<mlir::BoolAttr>(chain);
    if (!value || !value.getValue())
      return false;
    out.chain = true;
  }
  return true;
}

bool parseRetained(mlir::ArrayAttr attr, const ImageWalk &walk, Retained &out) {
  out.clear();
  if (!attr)
    return false;
  for (mlir::Attribute item : attr) {
    auto arr = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(item);
    if (!arr || arr.size() < 3)
      return false;
    llvm::ArrayRef<int64_t> vals = arr.asArrayRef();
    int64_t id = vals[0];
    if (id < 0 || id >= walk.valueCount())
      return false;
    if (!out.empty() && out.rbegin()->first >= id)
      return false;
    Home h;
    h.addr = int(vals[1]);
    h.dtype = vectorDType(walk.valueType(id));
    for (int64_t slice : vals.drop_front(2))
      h.slices.push_back(int(slice));
    if (int(h.slices.size()) != widthOf(h.dtype))
      return false;
    out.emplace(id, std::move(h));
  }
  return true;
}
} // namespace tspc::sched
