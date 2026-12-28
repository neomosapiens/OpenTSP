//===- Walk.cpp - tspc L3: the walk of an L1 function -------------------------------------------------------===//
//
// sched.py Scheduler.run: residents and their uses, the pools, the arguments, then every op in program order.
// `begin` + `op` are the same walk in pieces, for the multi-chip driver (System.cpp); `run` is the single-chip
// walk and keeps the prototype's order exactly (tests/sched_diff.py).
//
//===--------------------------------------------------------------------------------------------------------===//
#include "tspc/Sched/Sched.h"
#include "tspc/Sched/LaneDemand.h"
#include "tspc/Sched/MemoryAccess.h"
#include "tspc/Tile/TileOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"

using namespace tspc::sched;
using namespace mlir;
namespace tt = tspc::tile;

llvm::DenseMap<Value, int> tspc::sched::waveArgumentRows(Block &body) {
  llvm::DenseMap<Value, int> rows;
  if (auto listing = body.getParentOp()->getAttrOfType<ArrayAttr>("tsp_tile.args")) {
    if (listing.size() == body.getNumArguments()) {
      for (auto [arg, attr] : llvm::zip(body.getArguments(), listing)) {
        auto desc = dyn_cast<ArrayAttr>(attr);
        auto rowAttr = desc && desc.size() >= 2 ? dyn_cast<StringAttr>(desc[1]) : StringAttr();
        int row;
        if (!rowAttr || rowAttr.getValue().getAsInteger(10, row) || row < 0)
          break;
        rows[arg] = row;
      }
      if (rows.size() == body.getNumArguments())
        return rows;
      rows.clear();
    }
  }
  // Hand-written L1 may omit tsp_tile.args. Its next row starts with vectors after a write address.
  llvm::DenseSet<Value> addresses;
  for (auto w : body.getOps<tt::WriteRowOp>())
    addresses.insert(w.getRow());
  for (auto w : body.getOps<tt::StateStoreOp>())
    addresses.insert(w.getSlot());
  int row = 0;
  bool seenAddress = false;
  for (BlockArgument arg : body.getArguments()) {
    if (seenAddress && isa<VectorType>(arg.getType())) {
      ++row;
      seenAddress = false;
    }
    rows[arg] = row;
    seenAddress |= addresses.contains(arg);
  }
  return rows;
}

namespace {
DType dtypeOf(Type t) {
  auto v = dyn_cast<VectorType>(t);
  if (!v)
    return DType::F32;
  Type e = v.getElementType();
  if (e.isInteger(8))
    return DType::I8;
  if (e.isInteger(32))
    return DType::I32;
  if (e.isF16())
    return DType::F16;
  if (isa<Float8E4M3FNType>(e))
    return DType::E4M3;
  return DType::F32;
}

const char *vxmText(Operation *op) {
  if (isa<arith::AddFOp, arith::AddIOp>(op))
    return "add";
  if (isa<arith::SubFOp, arith::SubIOp>(op))
    return "sub";
  if (isa<arith::MulFOp, arith::MulIOp>(op))
    return "mul";
  if (isa<arith::MaxNumFOp>(op))
    return "max";
  if (isa<arith::MinNumFOp>(op))
    return "min";
  if (isa<arith::NegFOp>(op))
    return "neg";
  if (isa<math::ExpOp>(op))
    return "exp";
  if (isa<math::RsqrtOp>(op))
    return "rsqrt";
  if (isa<math::TanhOp>(op))
    return "tanh";
  if (isa<math::LogOp>(op))
    return "log";
  if (isa<math::AbsFOp>(op))
    return "abs";
  if (isa<arith::SelectOp>(op))
    return "select";
  return nullptr;
}
} // namespace

Home Scheduler::argHome(int index, DType dt) {
  Home h = preloadVec(PreKind::Arg, dt);
  prog.preload.back().index = index;
  args.push_back({index, h});
  return h;
}

// Even if every operation used the same queue: two units for its instruction and one for the gap before it.
static bool fitsInitialImages(int64_t operations) {
  return 3 * operations <= machine().iqUnits;
}

bool Scheduler::begin(ModuleOp module, Block &body, llvm::function_ref<bool(Operation *)> mine, bool single) {
  resident = fitsInitialImages(llvm::count_if(body, [&](Operation &op) { return mine(&op); }));
  unobservedTails = unobservedMxmTails(body);
  snapshotLoads = mutableLoadSnapshots(body);
  for (auto r : module.getOps<tt::ResidentOp>()) {
    auto shaped = cast<ShapedType>(r.getType());
    auto shape = shaped.getShape();
    int rows = shape.size() == 2 ? shape[0] : 1, cols = shape.size() == 2 ? shape[1] : shape[0];
    auto stride = r->getAttrOfType<IntegerAttr>("tsp_tile.sequence_stride");
    residents.push_back({r.getSymName().str(), rows, cols, r.getRole().str(), stride ? int(stride.getInt()) : 0});
  }
  for (const auto &r : residents)
    if (r.role == "state") {
      Pool P;
      P.sym = r.sym;
      P.rows = r.rows;
      P.cols = r.cols;
      pools.push_back(P);
    }
  for (Operation &op : body) {
    if (!mine(&op))
      continue;
    if (auto l = dyn_cast<tt::LoadOp>(op)) {
      if (Pool *P = pool(l.getTable()))
        P->load = true;
    } else if (auto l = dyn_cast<tt::LoadSlotOp>(op)) {
      if (Pool *P = pool(l.getTable()))
        P->load = true;
    } else if (auto m = dyn_cast<tt::MatvecOp>(op)) {
      if (Pool *P = pool(m.getWeight()))
        P->matvec = true;
    } else if (auto w = dyn_cast<tt::WriteRowOp>(op)) {
      if (Pool *P = pool(w.getTable()))
        P->write = true;
    }
  }
  // state pools: the residents state_load / state_store address at a slot (a stride of rows per slot)
  std::map<std::string, int> strideOf;
  for (auto r : module.getOps<tt::ResidentOp>())
    if (r.getRole() == "state" && cast<ShapedType>(r.getType()).getElementType().isF32())
      if (Pool *P = pool(r.getSymName()); P && P->load) strideOf[r.getSymName().str()] = 1;
  for (Operation &op : body) {
    if (!mine(&op))
      continue;
    if (auto l = dyn_cast<tt::StateLoadOp>(op))
      strideOf[l.getTable().str()] = int(l.getStride());
    else if (auto st = dyn_cast<tt::StateStoreOp>(op))
      strideOf[st.getTable().str()] = int(st.getStride());
  }
  for (const auto &r : residents)
    if (r.sequenceStride > 0)
      if (Pool *P = pool(r.sym); P && (single || P->load || P->write || P->matvec || strideOf.count(r.sym)))
        strideOf[r.sym] = r.sequenceStride;
  for (auto &[sym, stride] : strideOf) {
    Pool *P = pool(sym);
    SPool sp;
    sp.sym = sym;
    sp.rows = P ? P->rows : 0;
    sp.cols = P ? P->cols : 0;
    sp.stride = stride;
    for (auto r : module.getOps<tt::ResidentOp>())
      if (r.getSymName() == sym)
        sp.dt = cast<ShapedType>(r.getType()).getElementType().isF16() ? DType::F16 : DType::F32;
    spools.push_back(sp);
    pools.erase(std::remove_if(pools.begin(), pools.end(), [&](const Pool &q) { return q.sym == sym; }), pools.end());
  }
  if (!single) // a chip holds the pools its ops use
    pools.erase(std::remove_if(pools.begin(), pools.end(), [](const Pool &P) { return !P.load && !P.matvec && !P.write; }),
                pools.end());
  poolSetup();
  for (auto &sp : spools)
    spoolAlloc(*this, sp, sp.rows / sp.stride);
  argRows = waveArgumentRows(body);
  if (single)
    for (auto [i, a] : llvm::enumerate(body.getArguments())) {
      if (isa<VectorType>(a.getType()))
        argHome(i, dtypeOf(a.getType()));
      else
        args.push_back({int(i), std::nullopt}); // runtime scalars (the KV write slot)
    }
  return !alloc.overflow;
}

bool Scheduler::beginPrepared(llvm::ArrayRef<Resident> allResidents,
                              const std::map<std::string, DType> &stateDtypes,
                              const llvm::DenseMap<mlir::Value, int> &waveRows,
                              llvm::ArrayRef<mlir::Operation *> myOps) {
  unobservedTails.clear();
  snapshotLoads.clear();
  resident = fitsInitialImages(myOps.size());
  if (!myOps.empty()) {
    unobservedTails = unobservedMxmTails(*myOps.front()->getBlock());
    snapshotLoads = mutableLoadSnapshots(*myOps.front()->getBlock());
  }
  residents.assign(allResidents.begin(), allResidents.end());
  llvm::StringMap<size_t> poolIdx;
  for (const auto &r : residents)
    if (r.role == "state") {
      Pool P;
      P.sym = r.sym;
      P.rows = r.rows;
      P.cols = r.cols;
      poolIdx[r.sym] = pools.size();
      pools.push_back(P);
    }
  std::map<std::string, int> strideOf;
  for (Operation *op : myOps) {
    if (auto l = dyn_cast<tt::LoadOp>(op)) {
      if (auto it = poolIdx.find(l.getTable()); it != poolIdx.end())
        pools[it->second].load = true;
    } else if (auto l = dyn_cast<tt::LoadSlotOp>(op)) {
      if (auto it = poolIdx.find(l.getTable()); it != poolIdx.end())
        pools[it->second].load = true;
    } else if (auto m = dyn_cast<tt::MatvecOp>(op)) {
      if (auto it = poolIdx.find(m.getWeight()); it != poolIdx.end())
        pools[it->second].matvec = true;
    } else if (auto w = dyn_cast<tt::WriteRowOp>(op)) {
      if (auto it = poolIdx.find(w.getTable()); it != poolIdx.end())
        pools[it->second].write = true;
    } else if (auto l = dyn_cast<tt::StateLoadOp>(op)) {
      strideOf[l.getTable().str()] = int(l.getStride());
    } else if (auto st = dyn_cast<tt::StateStoreOp>(op)) {
      strideOf[st.getTable().str()] = int(st.getStride());
    }
  }
  for (const Pool &P : pools)
    if (P.load && stateDtypes.at(P.sym) == DType::F32 && !strideOf.count(P.sym)) strideOf[P.sym] = 1;
  for (const auto &r : residents)
    if (r.sequenceStride > 0)
      if (Pool *P = pool(r.sym); P && (P->load || P->write || P->matvec || strideOf.count(r.sym)))
        strideOf[r.sym] = r.sequenceStride;
  for (auto &[sym, stride] : strideOf) {
    auto pit = poolIdx.find(sym);
    const Pool *P = pit != poolIdx.end() ? &pools[pit->second] : nullptr;
    SPool sp;
    sp.sym = sym;
    sp.rows = P ? P->rows : 0;
    sp.cols = P ? P->cols : 0;
    sp.stride = stride;
    auto dit = stateDtypes.find(sym);
    sp.dt = (dit != stateDtypes.end() && dit->second == DType::F16) ? DType::F16 : DType::F32;
    spools.push_back(sp);
  }
  if (!strideOf.empty())
    pools.erase(std::remove_if(pools.begin(), pools.end(), [&](const Pool &q) { return strideOf.count(q.sym) > 0; }),
                pools.end());
  pools.erase(std::remove_if(pools.begin(), pools.end(), [](const Pool &P) { return !P.load && !P.matvec && !P.write; }),
              pools.end());
  poolSetup();
  for (auto &sp : spools)
    spoolAlloc(*this, sp, sp.rows / sp.stride);
  argRows = waveRows;
  return !alloc.overflow;
}

bool Scheduler::beginImage(Block &body, const llvm::DenseMap<mlir::Value, int> &waveRows,
                           const llvm::DenseSet<mlir::Operation *> &tails,
                           const llvm::DenseSet<mlir::Operation *> &snapshots, bool entry) {
  unobservedTails = tails;
  snapshotLoads = snapshots;
  argRows = waveRows;
  if (entry)
    for (auto [i, a] : llvm::enumerate(body.getArguments())) {
      if (isa<VectorType>(a.getType()))
        argHome(i, dtypeOf(a.getType()));
      else
        args.push_back({int(i), std::nullopt}); // runtime scalars (the KV write slot)
    }
  return !alloc.overflow;
}

bool Scheduler::op(Operation &op, llvm::DenseMap<Value, HS> &homes) {
  // Bound lookback for long pipelines. The fence applies only to this
  // local operation. A later inter-chip transfer may still backfill a
  // reservation in an earlier cycle.
  int effWindow = searchWindow > 0 ? searchWindow : 0;
  struct RestoreFloor {
    Resources &res;
    long saved;
    ~RestoreFloor() { if (saved >= 0) res.notBefore = saved; }
  } restore{res, (effWindow || fetchPace) && !fetchGap ? res.notBefore : -1};
  if (effWindow && !fetchGap)
    res.notBefore = std::max(res.notBefore, long(prog.last()) - effWindow);
  const bool paced = fetchPace && !isa<arith::ConstantOp>(op);
  if (paced)
    res.notBefore = std::max(res.notBefore, paceFloor);
  struct Pace {
    Scheduler &s;
    size_t before;
    bool on;
    ~Pace() {
      if (!on || s.prog.insns.size() == before)
        return;
      long start = INT32_MAX;
      for (size_t i = before; i < s.prog.insns.size(); ++i)
        start = std::min(start, long(s.prog.insns[i].cycle));
      s.paceFloor = std::max(s.paceFloor, start - kPaceSlack) + s.fetchPace;
    }
  } pace{*this, prog.insns.size(), paced};
  if (fetchGap && !isa<arith::ConstantOp>(op)) {
    long next = long(prog.last()) + fetchGap;
    if (next > INT32_MAX - 65536) {
      error = "conservative fetch schedule exceeds the signed cycle domain";
      return false;
    }
    res.notBefore = next;
  }
  if (getenv("TSPC_SCHED_DEBUG"))
    llvm::errs() << "sched: begin " << op.getName() << " instructions=" << prog.insns.size() << "\n";
  SmallVector<HS, 3> ins;
  for (Value o : op.getOperands()) {
    auto it = homes.find(o);
    if (it != homes.end()) {
      // Template searches are relative to input readiness. The fetch fence
      // postpones this use of the value, so do not search from its old producer
      // cycle and exhaust a bounded resource-search window before the fence.
      if (fetchGap) it->second.safe = std::max(it->second.safe, int(res.notBefore));
      ins.push_back(it->second);
      if (effWindow || paced) ins.back().safe = std::max(ins.back().safe, int(res.notBefore));
    }
  }
  DType odt = op.getNumResults() ? dtypeOf(op.getResult(0).getType()) : DType::F32;
  auto setResult = [&](HS h) { homes[op.getResult(0)] = h; };
  auto mutableRead = [&](HS raw, int first, int lanes, int &ready, int &fence) {
    HS value = laneWindow(raw, first, lanes);
    if (snapshotLoads.contains(&op)) {
      if (value.h.id == 0) value = move(value);
      // Both the old contents and their SSA snapshot must be established before
      // scheduling an aliasing store. This also covers static (unpatched) reads.
      fence = std::max(fence, value.safe);
      ready = std::max(ready, value.safe);
    }
    return value;
  };
  auto poolRead = [&](Pool &P, int col, int lanes, auto rawAt) {
    int first = col % geometry().VL;
    int count = std::min(lanes, geometry().VL - first);
    HS value = mutableRead(rawAt(col), first, count, P.ready, P.readFence);
    if (count < lanes) {
      HS next = mutableRead(rawAt(col + count), 0, lanes - count, P.ready, P.readFence);
      HS shifted = shift(next, count);
      release(next);
      HS merged = selectPrefix(value, shifted, count);
      release(value);
      release(shifted);
      value = merged;
    }
    return value;
  };
  if (auto c = dyn_cast<arith::ConstantOp>(op)) {
    auto dense = dyn_cast<DenseElementsAttr>(c.getValue());
    if (!dense) {
      error = "a constant that is not dense";
      return false;
    }
    std::vector<uint8_t> bytes;
    if (dense.getElementType().isInteger(1)) {
      odt = DType::F32;
      for (bool b : dense.getValues<bool>()) {
        float f = b ? 1.0f : 0.0f;
        uint8_t raw[4];
        memcpy(raw, &f, 4);
        bytes.insert(bytes.end(), raw, raw + 4);
      }
    } else if (isa<IntegerType>(dense.getElementType())) {
      for (const APInt &value : dense.getValues<APInt>()) {
        uint64_t bits = value.getZExtValue();
        for (int k = 0; k < widthOf(odt); ++k)
          bytes.push_back((bits >> (8 * k)) & 0xff);
      }
    } else {
      for (const APFloat &f : dense.getValues<APFloat>()) {
        uint64_t bits = f.bitcastToAPInt().getZExtValue();
        for (int k = 0; k < widthOf(odt); ++k)
          bytes.push_back((bits >> (8 * k)) & 0xFF);
      }
    }
    if (reuse) {
      std::string key = std::string(dtypeName(odt)) + "|" + llvm::toHex(bytes);
      if (auto it = consts.find(key); it != consts.end()) {
        setResult({it->second.h, 0});
      } else {
        Home h = preloadVec(PreKind::Const, odt);
        prog.preload.back().payload = std::move(bytes);
        consts[key] = {h, 0};
        setResult({h, 0});
      }
    } else {
      Home h = preloadVec(PreKind::Const, odt);
      prog.preload.back().payload = std::move(bytes);
      setResult({h, 0});
    }
  } else if (auto l = dyn_cast<tt::LoadOp>(op)) {
    if (SPool *SP = spool(l.getTable())) {        // a state pool row at a static address (row = slot * stride + j)
      int row = int(l.getRow()), slot = row / SP->stride, j = row % SP->stride, q = j % SP->nq;
      Home h{SP->quads[q], SP->bases[q] + slot * (SP->stride / SP->nq) + j / SP->nq, SP->dt};
      int fence = 0;
      setResult(mutableRead({h, SP->ready}, l.getCol(), l.getLanes(), SP->ready, fence));
      SP->lastRead = std::max<long>(SP->lastRead, fence);
    } else if (Pool *P = pool(l.getTable())) {
      setResult(poolRead(*P, l.getCol(), l.getLanes(), [&](int col) { return poolLoad(*P, l.getRow(), col); }));
    } else {
      std::string key = (l.getTable() + "|" + std::to_string(l.getRow()) + "|" + std::to_string(l.getCol()) + "|" +
                         std::to_string(l.getLanes()) + "|" + dtypeName(odt))
                            .str();
      auto it = vecs.find(key);
      if (it == vecs.end()) {
        Home h = preloadVec(PreKind::Vec, odt);
        Preload &p = prog.preload.back();
        p.sym = l.getTable().str();
        p.row = l.getRow(), p.col = l.getCol(), p.lanes = l.getLanes();
        it = vecs.emplace(key, h).first;
      }
      setResult({it->second, 0});
    }
  } else if (auto l = dyn_cast<tt::LoadSlotOp>(op)) {
    Pool *P = pool(l.getTable());
    auto ba = dyn_cast<BlockArgument>(l.getRow());
    if (!P || !ba || !P->v.count(l.getCol() / geometry().VL)) {
      error = "load_slot: a pool in value layout at a row given by a function argument";
      return false;
    }
    setResult(poolRead(*P, l.getCol(), l.getLanes(), [&](int col) {
      const PoolV &v = P->v.at(col / geometry().VL);
      Home h{SmallVector<int, 4>(v.pair.begin(), v.pair.end()), v.base, DType::F16};
      h.patchArg = ba.getArgNumber();
      h.patchLimit = P->rows;
      return HS{h, std::max(P->ready, 2 * geometry().HolePeriod + 16)};
    }));
  } else if (auto l = dyn_cast<tt::StateLoadOp>(op)) {
    SPool *P = spool(l.getTable());
    auto ba = dyn_cast<BlockArgument>(l.getSlot());
    if (!P || !ba) {
      error = "state_load: a state pool at a slot given by a function argument";
      return false;
    }
    int fence = 0;
    setResult(mutableRead(stateLoad(*P, ba.getArgNumber(), int(l.getOffset())), 0, l.getLanes(), P->ready, fence));
    P->lastRead = std::max<long>(P->lastRead, fence);
  } else if (auto st = dyn_cast<tt::StateStoreOp>(op)) {
    SPool *P = spool(st.getTable());
    auto ba = dyn_cast<BlockArgument>(st.getSlot());
    if (!P || !ba) {
      error = "state_store: a state pool at a slot given by a function argument";
      return false;
    }
    stateStore(homes.at(st.getV()), *P, ba.getArgNumber(), int(st.getOffset()), int(st.getLanes()));
  } else if (auto w = dyn_cast<tt::WriteRowOp>(op)) {
    Pool *P = pool(w.getTable());
    if (!P) {
      error = "write_row to a resident that is not state";
      return false;
    }
    auto arg = dyn_cast<BlockArgument>(w.getRow());
    if (!arg) {
      error = "write_row: the address must be a function argument";
      return false;
    }
    writeRow(homes.at(w.getV()), *P, w.getCol(), arg.getArgNumber(), argRows.lookup(arg));
  } else if (auto m = dyn_cast<tt::MatvecOp>(op)) {
    DType wdt = dtypeOf(m.getX().getType());
    bool maskTail = !unobservedTails.contains(&op);
    if (Pool *P = pool(m.getWeight()))
      setResult(poolMatvec(*P, m.getRow(), m.getRows(), m.getCol(), m.getCols(), ins[0], maskTail));
    else
      setResult(matvecRes(m.getWeight().str(), m.getRow(), m.getRows(), m.getCol(), m.getCols(), ins[0], wdt, maskTail));
  } else if (auto mc = dyn_cast<tt::MatvecConstOp>(op)) {
    auto matrix = cast<DenseFPElementsAttr>(mc.getMatrix());
    std::vector<uint8_t> bytes;
    int rows = int(cast<ShapedType>(matrix.getType()).getDimSize(0));
    for (const APFloat &f : matrix.getValues<APFloat>()) {
      uint64_t bits = f.bitcastToAPInt().getZExtValue();
      bytes.push_back(bits & 0xFF);
      bytes.push_back((bits >> 8) & 0xFF);
    }
    setResult(matvecConst(matrix.getAsOpaquePointer(), bytes, rows, homes.at(mc.getX()), !unobservedTails.contains(&op)));
  } else if (auto d = dyn_cast<tt::MatvecDynOp>(op)) {
    SmallVector<HS, 16> rows;
    for (Value r : d.getRows())
      rows.push_back(homes.at(r));
    setResult(matvecDyn(rows, homes.at(d.getX()), !unobservedTails.contains(&op)));
  } else if (auto gm = dyn_cast<tt::GatherMatvecOp>(op)) {
    auto ba = dyn_cast<BlockArgument>(gm.getExpert());
    if (!ba) {
      error = "gather_matvec: expert index must be a function argument";
      return false;
    }
    DType wdt = dtypeOf(gm.getX().getType());
    setResult(gatherMatvec(gm.getWeight().str(), ba.getArgNumber(), int(gm.getExpertRows()), int(gm.getRow()),
                           int(gm.getRows()), int(gm.getCol()), int(gm.getCols()), homes.at(gm.getX()), wdt,
                           !unobservedTails.contains(&op)));
  } else if (isa<arith::AndIOp, arith::OrIOp>(op)) {
    Type elem = cast<VectorType>(op.getResult(0).getType()).getElementType();
    if (!elem.isInteger(32) && !elem.isInteger(1)) {
      error = "bitwise AND/OR requires 32-bit words or i1 masks";
      return false;
    }
    const char *mn = isa<arith::AndIOp>(op) ? "and.u32" : "or.u32";
    setResult(vxm(ins, elem.isInteger(1) ? DType::F32 : DType::I32, mn));
  } else if (isa<arith::XOrIOp>(op)) {
    Type elem = cast<VectorType>(op.getResult(0).getType()).getElementType();
    if (!elem.isInteger(32)) {
      error = "bitwise XOR requires 32-bit words";
      return false;
    }
    setResult(vxm(ins, DType::I32, "xor.u32"));
  } else if (isa<arith::MinSIOp, arith::MaxSIOp, math::AbsIOp>(op)) {
    if (odt != DType::I32) {
      error = "signed integer min/max/abs requires 32-bit words";
      return false;
    }
    const char *mn = isa<arith::MinSIOp>(op) ? "min.i32"
                     : isa<arith::MaxSIOp>(op) ? "max.i32"
                                               : "abs.i32";
    setResult(vxm(ins, DType::I32, mn));
  } else if (auto compare = dyn_cast<arith::CmpIOp>(op)) {
    const char *mode = nullptr;
    switch (compare.getPredicate()) {
    case arith::CmpIPredicate::eq: mode = "eq"; break;
    case arith::CmpIPredicate::ne: mode = "ne"; break;
    case arith::CmpIPredicate::slt: mode = "lt"; break;
    case arith::CmpIPredicate::sle: mode = "le"; break;
    case arith::CmpIPredicate::sgt: mode = "gt"; break;
    case arith::CmpIPredicate::sge: mode = "ge"; break;
    default: break;
    }
    if (!mode || dtypeOf(compare.getLhs().getType()) != DType::I32) {
      error = "cmpi supports signed I32 eq/ne/lt/le/gt/ge";
      return false;
    }
    setResult(vxm(ins, DType::F32, std::string("cmp.") + mode + ".i32"));
  } else if (auto cast = dyn_cast<arith::BitcastOp>(op)) {
    DType source = dtypeOf(cast.getIn().getType());
    if (widthOf(source) != 4 || widthOf(odt) != 4) {
      error = "bitcast requires equal four-byte vector storage";
      return false;
    }
    HS input = ins[0];
    input.h.dtype = DType::I32;
    HS zero = constHome(std::vector<float>(geometry().VL, 0.0f), DType::I32);
    HS bits = vxm({input, zero}, DType::I32, "or.u32");
    bits.h.dtype = odt;
    setResult(bits);
  } else if (auto cf = dyn_cast<arith::CmpFOp>(op)) {
    const char *mode = cf.getPredicate() == arith::CmpFPredicate::OEQ   ? "eq"
                       : cf.getPredicate() == arith::CmpFPredicate::OLT ? "lt"
                       : cf.getPredicate() == arith::CmpFPredicate::OGT ? "gt"
                                                                         : nullptr;
    if (!mode) {
      error = "cmpf: eq, lt and gt only";
      return false;
    }
    setResult(vxm(ins, DType::F32, std::string("cmp.") + mode + ".f32")); // all ones where true: a select mask
  } else if (const char *mn = vxmText(&op)) {
    if (isa<arith::SelectOp>(op)) { // select(cond, a, b) -> select a, b, mask=cond (i1 mask uses 4 slices = f32)
      if (odt != DType::F32 && odt != DType::F16 && odt != DType::I8 && odt != DType::I32) {
        error = "select arithmetic supports f16/f32/i8/i32 values";
        return false;
      }
      HS mask = ins[0];
      if (odt == DType::F16) mask = vxm({mask}, DType::F16, "conv_f32_f16.f32");
      if (odt == DType::I8 || odt == DType::I32) {
        // Constant predicates use f32 0/1; comparisons may use all-one
        // bits. Their high byte is nonzero in either true representation.
        // A low-byte view would turn the constant 1.0 (0x3f800000) false.
        if (odt == DType::I8) {
          mask.h.slices = {mask.h.slices.back()};
          mask.h.id = 0;
          // The original chain points at the low byte of a four-byte value.
          // This high-byte view must read its selected SRAM plane instead.
          mask.chain = {};
        }
        mask.h.dtype = odt;
      }
      ins = {ins[1], ins[2], mask};
      setResult(vxm(ins, odt, std::string(mn) + "." + dtypeName(odt)));
      if (odt == DType::F16) release(mask);
    } else {
      setResult(vxm(ins, odt, std::string(mn) + "." + dtypeName(odt)));
    }
  } else if (auto s = dyn_cast<tt::ShiftOp>(op)) {
    setResult(shift(ins[0], s.getBy()));
  } else if (auto r = dyn_cast<tt::ReduceOp>(op)) {
    setResult(vxm(ins, odt, ("reduce." + r.getKind() + "." + dtypeName(odt)).str()));
  } else if (auto r = dyn_cast<tt::ReduceBcastOp>(op)) {
    setResult(reduceBcast(r.getKind(), ins[0]));
  } else if (auto p = dyn_cast<tt::PermuteOp>(op)) {
    SmallVector<int, 320> map(p.getMap().begin(), p.getMap().end());
    setResult(permute(ins[0], map));
  } else if (isa<tt::DistributeFirstOp>(op)) {
    setResult(distributeFirst(ins[0]));
  } else if (isa<tt::FromBitsOp>(op)) {
    HS bits = ins[0];
    bits.h.slices.resize(widthOf(odt));
    bits.h.dtype = odt;
    bits.h.id = 0; // borrowed planes: move produces independently owned storage
    bits.chain = {};
    setResult(move(bits));
  } else if (auto narrowing = dyn_cast<arith::TruncIOp>(op)) {
    if (dtypeOf(narrowing.getIn().getType()) != DType::I32 || odt != DType::I8) {
      error = "integer narrowing supports i32 to i8";
      return false;
    }
    HS byte = ins[0];
    byte.h.slices.resize(1); // the least significant byte plane
    byte.h.dtype = DType::I8;
    byte.h.id = 0; // alias is borrowed; the original four-plane home stays owned
    byte.chain = {};
    setResult(move(byte));
  } else if (isa<tt::ConvertOp, arith::SIToFPOp>(op)) {
    DType source = dtypeOf(op.getOperand(0).getType());
    setResult(vxm(ins, odt, std::string("convert.") + dtypeName(source) + "." + dtypeName(odt)));
  } else if (auto tr = dyn_cast<arith::TruncFOp>(op)) {
    DType sdt = dtypeOf(tr.getIn().getType());
    if (odt == DType::F16 && sdt == DType::F32)
      setResult(vxm(ins, DType::F16, "conv_f32_f16.f32"));
    else if (odt == DType::E4M3)
      setResult(vxm(ins, DType::E4M3, std::string("convert.") + dtypeName(sdt) + ".e4m3"));
    else {
      error = "unsupported truncf conversion";
      return false;
    }
  } else if (auto ex = dyn_cast<arith::ExtFOp>(op)) {
    DType sdt = dtypeOf(ex.getIn().getType());
    if (odt == DType::F32 && sdt == DType::F16)
      setResult(vxm(ins, DType::F32, "conv_f16_f32.f16"));
    else if (sdt == DType::E4M3)
      setResult(vxm(ins, odt, std::string("convert.e4m3.") + dtypeName(odt)));
    else {
      error = "unsupported extf conversion";
      return false;
    }
  } else if (auto commit = dyn_cast<tt::CommitOp>(op)) {
    if (ins.size() != commit.getPairs().size()) {
      error = "state commit without all bound vectors";
      return false;
    }
    // Preserve old storage when exported as a snapshot or used as a
    // source by another update. No store may race any earlier reader.
    llvm::DenseSet<Value> targets;
    for (size_t i = 0; i < ins.size(); i += 2)
      targets.insert(op.getOperand(i));
    auto ret = mlir::cast<func::ReturnOp>(op.getBlock()->getTerminator());
    llvm::DenseMap<Value, HS> saved;
    auto snapshot = [&](Value v) {
      if (targets.contains(v) && !saved.count(v))
        saved[v] = move(homes.at(v));
    };
    for (Value v : ret.getOperands())
      snapshot(v);
    for (size_t i = 1; i < ins.size(); i += 2)
      snapshot(op.getOperand(i));
    for (auto &[v, location] : saved)
      homes[v] = location;
    long earliest = long(prog.last()) + 1;
    for (size_t i = 0; i < ins.size(); i += 2) {
      HS value = homes.at(op.getOperand(i + 1));
      if (storeVector(value, ins[i].h, earliest, value.h.id) < 0) {
        error = "cannot reach persistent argument home";
        return false;
      }
      ++stats["state_commit"];
    }
  } else if (auto ret = dyn_cast<func::ReturnOp>(op)) {
    for (Value o : ret.getOperands()) {
      HS value = homes.at(o);
      if (value.h.patchArg >= 0) value = move(value);
      results.push_back(value.h);
    }
  } else {
    error = ("sched v0: " + op.getName().getStringRef()).str();
    return false;
  }
  if (alloc.overflow) {
    error = "SRAM bank " + std::to_string(alloc.overflowBank) + " full";
    return false;
  }
  if (!error.empty())
    return false;
  if (trace) {
    TraceRec r{op.getName().getStringRef().str(), 0, 0, -1};
    for (Value o : op.getOperands()) {
      auto it = homes.find(o);
      if (it != homes.end() && it->second.safe >= r.ready) {
        r.ready = it->second.safe;
        auto t = traceOf.find(o);
        r.arg = t == traceOf.end() ? -1 : t->second;
      }
    }
    r.done = op.getNumResults() && homes.count(op.getResult(0)) ? homes[op.getResult(0)].safe : prog.last();
    if (op.getNumResults())
      traceOf[op.getResult(0)] = traceRecs.size();
    traceRecs.push_back(r);
  }
  return true;
}

bool Scheduler::run(ModuleOp module, llvm::StringRef funcName) {
  func::FuncOp fn;
  for (auto f : module.getOps<func::FuncOp>())
    if (f.getSymName() == funcName)
      fn = f;
  if (!fn) {
    error = ("no function @" + funcName).str();
    return false;
  }
  Block &body = fn.getBody().front();
  if (!begin(module, body, [](Operation *) { return true; }, true))
    return false;
  llvm::DenseMap<Value, HS> homes;
  for (auto [i, a] : llvm::enumerate(body.getArguments()))
    for (const auto &[idx, h] : args)
      if (idx == int(i) && h)
        homes[a] = {*h, 0};
  // with value reuse, a value's words are released once its last use is scheduled (not the results: the host reads
  // them after the run)
  llvm::DenseMap<Value, int> usesLeft;
  llvm::DenseSet<Value> resultVals;
  for (Operation &o : body)
    if (isa<func::ReturnOp>(o))
      for (Value v : o.getOperands())
        resultVals.insert(v);
    else
      for (Value v : o.getOperands())
        usesLeft[v]++;
  for (Operation &o : body) {
    if (!op(o, homes))
      return false;
    if (reuse && !isa<func::ReturnOp>(o))
      for (Value v : o.getOperands())
        if (--usesLeft[v] == 0 && !isa<BlockArgument>(v) && !resultVals.count(v)) {
          auto it = homes.find(v);
          if (it != homes.end()) {
            release(it->second);
            homes.erase(it);
          }
        }
  }
  return true;
}
