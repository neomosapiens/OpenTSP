// Planner-only queue-length regression: no ISS/numerical qualification.
#include "tspc/Sched/Sched.h"
#include "llvm/Support/raw_ostream.h"

using namespace tspc::sched;

int main(int argc, char **argv) {
  std::string error;
  if (!loadMachine(defaultMachinePath("test_w15"), error)) return 1;
  Scheduler s;
  int count = argc > 1 ? std::stoi(argv[1]) : 10000;
  int q = queueId("MXM[0].ABC");
  if (q < 0) {
    // Queue names are profile data, not an assumed instruction id.
    for (int i = 0; i < NumQueues; ++i)
      if (queueInfo(i) && llvm::StringRef(queueInfo(i)->name).contains("ABC")) { q = i; break; }
  }
  if (q < 0) return 2;
  for (int i = 0; i < count; ++i) {
    long cycle = 400+8L*i;
    s.prog.at(cycle, q, "abc.i8 E:0");
    s.res.qTake(q, cycle);
  }
  Pager pager(s);
  if (!pager.plan(error)) {
    llvm::errs() << "queue=" << q << " count=" << count << ": " << error << '\n';
    return 1;
  }
  if (pager.blocks() <= 0) return 1;
  return 0;
}
