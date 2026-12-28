//===- LinkSchedule.cpp - Global C2C link-slot ledger & safety checker ------===//
//
// See LinkSchedule.h for the invariants enforced by LinkLedger::verify and
// prevented by LinkLedger::minNextSend.
//
//===----------------------------------------------------------------------===//
#include "tspc/Sched/LinkSchedule.h"

#include "llvm/Support/raw_ostream.h"

#include <algorithm>

using namespace tspc::sched;
using llvm::StringRef;

namespace {

bool parseLinkInsn(const Insn &insn, bool &isSend, int &peer, int &link, std::string &why) {
  StringRef s = StringRef(insn.text).trim();
  if (s.consume_front("send "))
    isSend = true;
  else if (s.consume_front("receive "))
    isSend = false;
  else
    return false;

  auto [arg0, rest1] = s.split(',');
  auto [arg1, rest2] = rest1.split(',');
  arg0 = arg0.trim();
  arg1 = arg1.trim();
  rest2 = rest2.trim();
  if (arg0.empty() || arg1.empty() || rest2.empty()) {
    why = "malformed C2C instruction syntax: '" + insn.text + "'";
    return true;
  }
  if (arg0.getAsInteger(0, peer) || arg1.getAsInteger(0, link)) {
    why = "non-integer chip/link operand in '" + insn.text + "'";
    return true;
  }
  return true;
}

std::string edgeLabel(int srcChip, int srcLink, int dstChip, int dstLink) {
  return "link (" + std::to_string(srcChip) + ", l" + std::to_string(srcLink) + ") -> (" +
         std::to_string(dstChip) + ", l" + std::to_string(dstLink) + ")";
}

} // namespace

long LinkLedger::minNextSend(int srcChip, int srcLink, int planes, int linkLatMin) const {
  auto it = links_.find({srcChip, srcLink});
  if (it == links_.end() || it->second.empty())
    return 0;
  const auto &v = it->second;
  const auto &m = machine();
  const int lmin = linkLatMin > 0 ? linkLatMin : m.linkLatencyMin;
  long floor = v.back().first + m.cyclesPerVector;
  const int M = int(v.size());
  for (int p = 0; p < planes; ++p) {
    int idx = M + p - m.rxDepth;
    if (idx >= 0 && idx < M)
      floor = std::max(floor, v[idx].second + 1 - lmin - long(p) * m.cyclesPerVector);
  }
  return floor;
}

void LinkLedger::record(int srcChip, int srcLink, int dstChip, int dstLink, long sendCycle, long recvCycle) {
  (void)dstChip;
  (void)dstLink;
  auto &v = links_[{srcChip, srcLink}];
  auto pos = std::lower_bound(v.begin(), v.end(), std::pair<long, long>{sendCycle, recvCycle},
                              [](const auto &a, const auto &b) { return a.first < b.first; });
  v.insert(pos, {sendCycle, recvCycle});
}

bool LinkLedger::verify(const Topology &topo, const std::vector<std::unique_ptr<Scheduler>> &chips,
                        std::string &error) {
  const auto &m = machine();
  const int K = int(chips.size());
  const int sendSkew = m.time("send").second;
  const int recvSkew = m.time("receive").second;

  struct EdgeLog {
    std::vector<long> sends;
    std::vector<long> recvs;
  };
  // Keyed by (srcChip, srcLink, dstChip, dstLink).
  std::map<std::tuple<int, int, int, int>, EdgeLog> edges;

  for (int c = 0; c < K; ++c) {
    if (!chips[c])
      continue;
    for (const Insn &insn : chips[c]->prog.insns) {
      bool isSend = false;
      int peer = -1, link = -1;
      std::string parseErr;
      if (!parseLinkInsn(insn, isSend, peer, link, parseErr))
        continue;
      if (!parseErr.empty()) {
        error = "link-verify: chip " + std::to_string(c) + ": " + parseErr;
        return false;
      }
      // Invariant 1: valid link range and topology peer.
      if (link < 0 || link >= m.links) {
        error = "link-verify: chip " + std::to_string(c) + " uses out-of-range link " + std::to_string(link) +
                " (c2c.links=" + std::to_string(m.links) + ")";
        return false;
      }
      auto pit = topo.peer.find({c, link});
      if (pit == topo.peer.end()) {
        error = "link-verify: chip " + std::to_string(c) + " link " + std::to_string(link) +
                " is disconnected in topology";
        return false;
      }
      if (pit->second.first != peer) {
        error = "link-verify: chip " + std::to_string(c) + " link " + std::to_string(link) +
                " targets chip " + std::to_string(peer) + " but topology peer is chip " +
                std::to_string(pit->second.first);
        return false;
      }
      if (peer < 0 || peer >= K) {
        error = "link-verify: peer chip " + std::to_string(peer) + " out of system bounds (K=" +
                std::to_string(K) + ")";
        return false;
      }

      if (isSend) {
        long sExec = long(insn.cycle) + sendSkew;
        edges[{c, link, pit->second.first, pit->second.second}].sends.push_back(sExec);
      } else {
        long rExec = long(insn.cycle) + recvSkew;
        edges[{pit->second.first, pit->second.second, c, link}].recvs.push_back(rExec);
      }
    }
  }

  for (auto &[key, log] : edges) {
    auto [src, srcL, dst, dstL] = key;
    std::string label = edgeLabel(src, srcL, dst, dstL);
    std::sort(log.sends.begin(), log.sends.end());
    std::sort(log.recvs.begin(), log.recvs.end());

    // Invariant 2: TX spacing >= cycles_per_vector.
    for (size_t i = 1; i < log.sends.size(); ++i) {
      long gap = log.sends[i] - log.sends[i - 1];
      if (gap < m.cyclesPerVector) {
        error = "link-verify: " + label + " TX spacing violation (OTS-E-LNK-001): send " +
                std::to_string(log.sends[i - 1]) + " -> " + std::to_string(log.sends[i]) + " (gap " +
                std::to_string(gap) + " < " + std::to_string(m.cyclesPerVector) + ")";
        return false;
      }
    }

    // Invariant 3: matched send/receive counts (no leaked packet or hanging receive).
    if (log.sends.size() != log.recvs.size()) {
      error = "link-verify: " + label + " send/receive count mismatch (" + std::to_string(log.sends.size()) +
              " sends vs " + std::to_string(log.recvs.size()) + " receives)";
      return false;
    }

    // Invariant 5a: strict receive FIFO ordering (distinct receive cycles).
    for (size_t i = 1; i < log.recvs.size(); ++i) {
      if (log.recvs[i] <= log.recvs[i - 1]) {
        error = "link-verify: " + label + " non-increasing receive cycle (FIFO violation): " +
                std::to_string(log.recvs[i - 1]) + " then " + std::to_string(log.recvs[i]);
        return false;
      }
    }

    // Invariant 5b: check recorded linkPairs on receiver for logical send->recv FIFO inversion.
    if (chips[dst]) {
      auto lpit = chips[dst]->linkPairs.find(dstL);
      if (lpit != chips[dst]->linkPairs.end() && !lpit->second.empty()) {
        auto pairs = lpit->second;
        if (pairs.size() != log.sends.size()) {
          error = "link-verify: " + label + " linkPairs count (" + std::to_string(pairs.size()) +
                  ") disagrees with emitted instructions (" + std::to_string(log.sends.size()) + ")";
          return false;
        }
        std::sort(pairs.begin(), pairs.end(), [](const auto &a, const auto &b) {
          return a.first != b.first ? a.first < b.first : a.second < b.second;
        });
        for (size_t i = 1; i < pairs.size(); ++i) {
          if (pairs[i].second <= pairs[i - 1].second) {
            error = "link-verify: " + label + " FIFO inversion in linkPairs: send " +
                    std::to_string(pairs[i - 1].first) + "->recv " + std::to_string(pairs[i - 1].second) +
                    " vs send " + std::to_string(pairs[i].first) + "->recv " + std::to_string(pairs[i].second);
            return false;
          }
        }
        for (size_t i = 0; i < pairs.size(); ++i) {
          if (pairs[i].first != log.sends[i] || pairs[i].second + recvSkew != log.recvs[i]) {
            error = "link-verify: " + label + " linkPairs disagree with instruction trace at index " +
                    std::to_string(i);
            return false;
          }
        }
      }
    }

    // Invariant 4: receive >= send + link_latency_max.
    // Invariant 6: worst-case RX FIFO occupancy at link_latency_min <= rx_depth.
    // (OpenTSP microarchitecture.md §10: a Receive executing at cycle a takes *after* an arrival at a,
    // so packet j occupies a FIFO slot when packet k arrives iff recvs[j] >= sends[k] + link_latency_min.)
    const int edgeLatMax = topo.linkLatencyMaxFor(src, srcL);
    const int edgeLatMin = topo.linkLatencyMinFor(src, srcL);
    size_t drain = 0;
    for (size_t k = 0; k < log.sends.size(); ++k) {
      if (log.recvs[k] < log.sends[k] + edgeLatMax) {
        error = "link-verify: " + label + " premature receive (OTS-E-TIM-001): send " +
                std::to_string(log.sends[k]) + ", recv " + std::to_string(log.recvs[k]) + " < " +
                std::to_string(log.sends[k] + edgeLatMax);
        return false;
      }
      long arrMin = log.sends[k] + edgeLatMin;
      while (drain <= k && log.recvs[drain] < arrMin)
        ++drain;
      int occ = int(k - drain + 1);
      if (occ > m.rxDepth) {
        error = "link-verify: " + label + " RX FIFO overflow (OTS-E-LNK-002): occupancy " +
                std::to_string(occ) + " > rx_depth (" + std::to_string(m.rxDepth) + ") at send cycle " +
                std::to_string(log.sends[k]) + " (min arrival " + std::to_string(arrMin) + ", oldest buffered recv " +
                std::to_string(log.recvs[drain]) + ")";
        return false;
      }
    }
  }
  return true;
}

bool LinkLedger::selfTest(std::string &error) {
  const auto &m = machine();
  const int cpv = m.cyclesPerVector;
  const int lmin = m.linkLatencyMin;
  const int lmax = m.linkLatencyMax;
  const int rxd = m.rxDepth;
  const Topology topo = Topology::dragonfly(2);
  // In dragonfly(2): chip 0 link 0 -> chip 1 link 0.
  auto makeChips = [&]() {
    std::vector<std::unique_ptr<Scheduler>> chips;
    chips.push_back(std::make_unique<Scheduler>());
    chips.push_back(std::make_unique<Scheduler>());
    chips[0]->chipId = 0;
    chips[1]->chipId = 1;
    return chips;
  };
  auto expectFail = [&](const char *name, const std::vector<std::unique_ptr<Scheduler>> &chips) -> bool {
    std::string err;
    if (verify(topo, chips, err)) {
      error = std::string("selfTest '") + name + "' unexpectedly passed";
      return false;
    }
    llvm::outs() << "selftest-links PASS [" << name << "]: caught '" << err << "'\n";
    return true;
  };

  // 0. Clean 2-chip schedule (4 planes sent and received in order).
  {
    auto chips = makeChips();
    for (int p = 0; p < 4; ++p) {
      long s = 20 + long(p) * cpv;
      long r = s + lmax;
      chips[0]->prog.at(s, 140, "send 0x1, 0x0, E:0");
      chips[1]->prog.at(r, 128, "receive 0x0, 0x0, E:0");
      chips[1]->linkPairs[0].push_back({s, r});
    }
    std::string err;
    if (!verify(topo, chips, err)) {
      error = "selfTest 'clean' failed unexpectedly: " + err;
      return false;
    }
    llvm::outs() << "selftest-links PASS [clean]: valid 2-chip schedule accepted\n";
  }

  // 1. Fault: invalid topology peer / link.
  {
    auto chips = makeChips();
    chips[0]->prog.at(20, 140, "send 0x1, 0x3, E:0"); // link 3 not connected in 2-chip dragonfly
    if (!expectFail("invalid_peer_or_link", chips))
      return false;
  }

  // 2. Fault: TX double-booking (< cycles_per_vector).
  {
    auto chips = makeChips();
    long s0 = 20, s1 = 20 + std::max(1, cpv - 1);
    chips[0]->prog.at(s0, 140, "send 0x1, 0x0, E:0");
    chips[0]->prog.at(s1, 141, "send 0x1, 0x0, E:1");
    chips[1]->prog.at(s0 + lmax, 128, "receive 0x0, 0x0, E:0");
    chips[1]->prog.at(s1 + lmax, 129, "receive 0x0, 0x0, E:1");
    if (!expectFail("tx_double_booking", chips))
      return false;
  }

  // 3. Fault: unmatched send/receive count.
  {
    auto chips = makeChips();
    chips[0]->prog.at(20, 140, "send 0x1, 0x0, E:0");
    chips[0]->prog.at(20 + cpv, 140, "send 0x1, 0x0, E:1");
    chips[1]->prog.at(20 + lmax, 128, "receive 0x0, 0x0, E:0");
    if (!expectFail("unmatched_counts", chips))
      return false;
  }

  // 4. Fault: premature receive (< send + link_latency_max).
  {
    auto chips = makeChips();
    chips[0]->prog.at(20, 140, "send 0x1, 0x0, E:0");
    chips[1]->prog.at(20 + lmax - 1, 128, "receive 0x0, 0x0, E:0");
    if (!expectFail("premature_receive", chips))
      return false;
  }

  // 5a. Fault: FIFO same-cycle receive collision.
  {
    auto chips = makeChips();
    long s0 = 20, s1 = 20 + cpv;
    long r = s1 + lmax;
    chips[0]->prog.at(s0, 140, "send 0x1, 0x0, E:0");
    chips[0]->prog.at(s1, 140, "send 0x1, 0x0, E:1");
    chips[1]->prog.at(r, 128, "receive 0x0, 0x0, E:0");
    chips[1]->prog.at(r, 129, "receive 0x0, 0x0, E:1");
    if (!expectFail("fifo_same_cycle_recv", chips))
      return false;
  }

  // 5b. Fault: FIFO inversion recorded in linkPairs.
  {
    auto chips = makeChips();
    long s0 = 20, s1 = 20 + cpv;
    long r0 = s1 + lmax + 10; // inverted!
    long r1 = s1 + lmax;
    chips[0]->prog.at(s0, 140, "send 0x1, 0x0, E:0");
    chips[0]->prog.at(s1, 140, "send 0x1, 0x0, E:1");
    chips[1]->prog.at(r1, 128, "receive 0x0, 0x0, E:0");
    chips[1]->prog.at(r0, 129, "receive 0x0, 0x0, E:1");
    chips[1]->linkPairs[0].push_back({s0, r0});
    chips[1]->linkPairs[0].push_back({s1, r1});
    if (!expectFail("fifo_linkpairs_inversion", chips))
      return false;
  }

  // 6. Fault: RX FIFO overflow (> rx_depth buffered packets at link_latency_min).
  {
    auto chips = makeChips();
    long baseSend = 100;
    // Last send arrives at min-latency cycle arrMin; pick r_0 = arrMin so all rxd+1 packets are live in FIFO.
    long lastSend = baseSend + long(rxd) * cpv;
    long arrMin = lastSend + lmin;
    long firstRecv = std::max(arrMin, lastSend + lmax); // >= r_k requirement met if firstRecv == arrMin or >= s_k+lmax
    // Ensure arrMin <= firstRecv so r_0 >= arrMin AND r_k >= s_k + lmax.
    for (int p = 0; p <= rxd; ++p) {
      long s = baseSend + long(p) * cpv;
      long r = firstRecv + p;
      chips[0]->prog.at(s, 140, "send 0x1, 0x0, E:0");
      chips[1]->prog.at(r, 128, "receive 0x0, 0x0, E:0");
      chips[1]->linkPairs[0].push_back({s, r});
    }
    if (!expectFail("rx_fifo_overflow", chips))
      return false;
  }

  // 7. Clean multi-rack Dragonfly check (K = 272, rack 0 chip 0 link 11 <-> rack 1 chip 256 link 11).
  if (m.links > 11) {
    const Topology mrTopo = Topology::dragonfly(272, m.links);
    std::vector<std::unique_ptr<Scheduler>> mrChips(272);
    mrChips[0] = std::make_unique<Scheduler>();
    mrChips[256] = std::make_unique<Scheduler>();
    mrChips[0]->chipId = 0;
    mrChips[256]->chipId = 256;
    long s = 20;
    long r = s + lmax;
    mrChips[0]->prog.at(s, 140, "send 0x100, 0xb, E:0");
    mrChips[256]->prog.at(r, 128, "receive 0x0, 0xb, E:0");
    mrChips[256]->linkPairs[11].push_back({s, r});
    std::string err;
    if (!verify(mrTopo, mrChips, err)) {
      error = "selfTest 'multi_rack_dragonfly' failed unexpectedly: " + err;
      return false;
    }
    llvm::outs() << "selftest-links PASS [multi_rack_dragonfly]: valid 272-chip inter-rack link 11 schedule accepted\n";
  }

  llvm::outs() << "selftest-links: ALL 8 CHECKS PASSED\n";
  return true;
}
