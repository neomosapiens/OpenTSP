//===- LinkSchedule.h - Global C2C link-slot ledger & safety checker --------===//
//
// Tracks committed (sendExec, recvExec) transfers per directed physical link
// (srcChip, srcLink) to prevent C2C FIFO inversions and RX FIFO overruns during
// chunked overlap scheduling, and independently verifies every emitted C2C
// instruction across all chips in a scheduled system.
//
//===----------------------------------------------------------------------===//
#ifndef TSPC_SCHED_LINKSCHEDULE_H
#define TSPC_SCHED_LINKSCHEDULE_H

#include "tspc/Sched/Place.h"
#include "tspc/Sched/Sched.h"

#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tspc::sched {

class LinkLedger {
public:
  /// Earliest send execute cycle on (srcChip, srcLink) that preserves monotonic
  /// link order, TX spacing (cycles_per_vector), and worst-case RX FIFO depth
  /// bounds at minimum link latency (link_latency_min) for a `planes`-plane send.
  long minNextSend(int srcChip, int srcLink, int planes = 1, int linkLatMin = -1) const;

  /// Records a committed (sendExec, recvExec) plane transfer on directed link
  /// (srcChip, srcLink) -> (dstChip, dstLink), keeping entries sorted by send.
  void record(int srcChip, int srcLink, int dstChip, int dstLink, long sendCycle, long recvCycle);

  /// Independently parses all `send` / `receive` instructions from every chip's
  /// emitted program and verifies all 6 C2C hardware safety invariants:
  ///   1. Valid topology peer and link index (< c2c.links)
  ///   2. TX serialization spacing >= c2c.cycles_per_vector
  ///   3. Matched send/receive counts on every directed link (no deadlock/leak)
  ///   4. Latency bound: recv_k >= send_k + c2c.link_latency_max
  ///   5. Strict FIFO order: recv_k < recv_{k+1} and no send->recv swap
  ///   6. Worst-case RX FIFO occupancy at link_latency_min <= c2c.rx_depth
  static bool verify(const Topology &topo, const std::vector<std::unique_ptr<Scheduler>> &chips, std::string &error);

  /// Runs synthetic fault-injection self-tests covering clean schedules and all
  /// 6 injected link-schedule violations.
  static bool selfTest(std::string &error);

private:
  // (srcChip, srcLink) -> sorted list of (sendExec, recvExec)
  std::map<std::pair<int, int>, std::vector<std::pair<long, long>>> links_;
};

} // namespace tspc::sched

#endif
