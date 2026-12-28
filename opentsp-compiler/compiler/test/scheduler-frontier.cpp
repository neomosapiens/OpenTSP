// Every template must start its resource search at the paging fence, even
// when its input is a preloaded value whose producer cycle is zero.
#include "tspc/Sched/Sched.h"
#include "llvm/Support/raw_ostream.h"

using namespace tspc::sched;

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  const std::string kind = argv[1];
  if (kind == "small-slices") {
    std::string err;
    if (!loadMachine(defaultMachinePath("test_mini_small"), err)) {
      llvm::errs() << err << '\n';
      return 1;
    }
    Scheduler sm;
    Home h0 = sm.argHome(0, DType::F32);
    Home h1 = sm.argHome(1, DType::F32);
    HS r = sm.vxm({{h0, 0}, {h1, 0}}, DType::F32, "add.f32");
    if (sm.alloc.overflow || r.h.slices.empty()) {
      llvm::errs() << "small-slices schedule failed unexpectedly\n";
      return 1;
    }
    return 0;
  }
  std::string error;
  if (!loadMachine(defaultMachinePath("mini"), error)) {
    llvm::errs() << error << '\n';
    return 1;
  }
  Scheduler s;
  s.chain = std::string(argv[2]) == "chain";
  const long fence = std::string(argv[3]) == "late" ? 300000 : 0;
  s.res.notBefore = fence;
  HS x{s.argHome(0, kind == "matvec-i8" ? DType::I8 : DType::F16), 0};
  if (kind == "abc-cap") {
    s.reuse = true;
    s.alloc.valueWordCap = 1;
    HS y0 = s.matvecRes("weight", 0, 3, 0, geometry().VL, x, x.h.dtype, false);
    if (s.alloc.overflow || y0.h.slices.empty()) {
      llvm::errs() << "first matvec unexpectedly overflowed\n";
      return 1;
    }
    HS y1 = s.matvecRes("weight", 0, 3, 0, geometry().VL, x, x.h.dtype, false);
    if (!s.alloc.overflow || !y1.h.slices.empty()) {
      llvm::errs() << "expected clean Bank-1 cap overflow in abcAcc\n";
      return 1;
    }
    return 0;
  }
  HS result;
  if (kind == "matvec-i8" || kind == "matvec-f16") {
    result = s.matvecRes("weight", 0, 3, 0, geometry().VL, x, x.h.dtype, false);
    if (s.stats["install"] != 1) return 1;
  } else if (kind == "vxm") {
    result = s.vxm({x}, DType::F16, "neg.f16");
  } else if (kind == "shift") {
    result = s.shift(x, 1);
  } else if (kind == "permute" || kind == "broadcast") {
    std::vector<int> map(geometry().VL);
    for (int i = 0; i < geometry().VL; ++i) map[i] = geometry().VL - 1 - i;
    result = kind == "permute" ? s.permute(x, map) : s.bcastTail(x, map);
  } else if (kind == "distribute") {
    result = s.distributeFirst(x);
  } else if (kind == "state-store") {
    auto dst = s.argHome(1, DType::F16);
    Scheduler::SPool pool;
    pool.sym = "state";
    pool.rows = 1;
    pool.cols = geometry().VL;
    pool.dt = DType::F16;
    pool.quads.push_back(dst.slices);
    pool.bases.push_back(dst.addr);
    s.stateStore(x, pool, 2, 0, geometry().VL);
    if (s.stats["state_store"] != 1) return 1;
    result = s.stateLoad(pool, 2, 0);
  } else return 2;
  if (result.safe < fence || s.prog.insns.empty()) return 1;
  for (const auto &instruction : s.prog.insns)
    if (instruction.cycle < fence) {
      llvm::errs() << "instruction before resource fence: " << instruction.text << '\n';
      return 1;
    }
  return 0;
}
