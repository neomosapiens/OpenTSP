// Capacity regression: immutable vectors must not consume the only MXM slices
// while bank zero of the non-install slices remains unused.
#include "tspc/Sched/Sched.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <atomic>
#include <thread>

using namespace tspc::sched;

// Barrier at first use mirrors independent chip workers on an explicit plan.
// Cross group boundaries and wraparound for both slice policies.
static bool checkParallelGroups() {
  constexpr unsigned workers = 8;
  std::atomic<unsigned> ready{0};
  std::atomic<bool> failed{false};
  std::vector<std::thread> threads;
  for (unsigned n = 0; n < workers; ++n) {
    threads.emplace_back([&, n] {
      ++ready;
      while (ready.load() != workers)
        std::this_thread::yield();
      for (bool all : {true, false}) {
        std::vector<int> slices;
        for (int h = 0; h < 2; ++h)
          for (int s = 0; s < (all ? geometry().PresentPerHemi : geometry().PresentPerHemi / 16 * 16); ++s)
            slices.push_back(h * geometry().SlicesPerHemi + s);
        for (unsigned i = n; i < n + 64; ++i) {
          auto group = weightGroup(i, all);
          unsigned start = 16 * (i % (slices.size() / 16));
          if (group.size() != 16 || !std::equal(group.begin(), group.end(), slices.begin() + start))
            failed = true;
        }
      }
    });
  }
  for (auto &t : threads)
    t.join();
  return !failed.load();
}

int main() {
  Program program;
  std::vector<UndoRec> log;
  program.at(40, 0, "read 0x0, E:0");
  program.log = &log;
  program.at(3, 0, "read 0x0, E:0");
  program.at(90, 0, "read 0x0, E:0");
  if (program.last() != 90 || log[0].old != 40 || log[1].old != 40)
    return 1;
  std::string error;
  if (!loadMachine(defaultMachinePath("test_w15"), error)) {
    llvm::errs() << error << '\n';
    return 1;
  }
  if (!checkParallelGroups())
    return 1;
  Allocator alloc;
  // The aligned 2048-by-248320 I8 head uses 24832 words per install
  // slice. The scale table needs 49664 F32 vectors. They fit together
  // without overlapping the bank-one runtime map reservation.
  for (int g = 0; g < 2 * geometry().PresentPerHemi / 16; ++g) {
    alloc.words(weightGroup(g, true), 15360, 0);
    alloc.words(weightGroup(g, true), 9472, 1);
  }
  for (int i = 0; i < 49664; ++i) {
    auto home = alloc.immutableHome(DType::F32);
    for (int s : home.slices)
      if (!machine().present(s) || home.addr >= geometry().ValueBase) {
        llvm::errs() << "immutable vector exceeded present bank-zero capacity\n";
        return 1;
      }
  }
  if (alloc.overflow) {
    llvm::errs() << "head weights and scale vectors did not fit\n";
    return 1;
  }
  // Placement consumes immutable vectors before matrix blocks. Tail preference
  // must reserve the same headroom as placement rather than overflowing its
  // budget before the policy starts balancing over the other quads.
  Allocator vectorsFirst;
  int margin = std::max(2, 96 * geometry().SliceWords / 8192);
  for (int i = 0; i < 49664; ++i) {
    auto home = vectorsFirst.immutableHome(DType::F32);
    if (home.addr >= geometry().ValueBase - margin) {
      llvm::errs() << "immutable tail preference exceeded placement headroom\n";
      return 1;
    }
  }
  // Mini has no non-install tail. Allocation must fall back to present
  // install slices instead of assuming ref geometry or inventing SRAM.
  if (!loadMachine(defaultMachinePath("mini"), error))
    return 1;
  if (!checkParallelGroups())
    return 1;
  Allocator mini;
  for (int i = 0; i < 128; ++i) {
    auto home = mini.immutableHome(DType::F32);
    for (int s : home.slices)
      if (!machine().present(s))
        return 1;
  }
  return mini.overflow ? 1 : 0;
}
