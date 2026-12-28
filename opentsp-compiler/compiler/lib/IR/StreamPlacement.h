// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tspc/Sched/Machine.h"
#include "llvm/ADT/StringRef.h"
#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace tspc::ir::windows {
using llvm::StringRef;
using sched::geometry;
using sched::machine;

// Match a periodic I/O stream to the physical MXM install slices.
constexpr int Streams = 16; // IWS consumes 16 byte planes in one cycle.
constexpr int WordBits = 20;
constexpr int Hemisphere = 44;

struct Route {
  int west, east; // one free quad on each side
  int first, period;
  std::string rows;
  std::array<int, Streams> home, distance;
  int cost;
};

inline int gap(int q, int row, bool write) { return machine().queueById[q]->gap[row][write]; }

// One receive per clock. An IWS reads all the planes simultaneously.
// For each phase (not each word) find an injective mapping to slices.
// A single-slot ring has Countdown + Iterations, a two-slot ring also
// needs two Step records. The first load parcel must follow the store
// setup. AGT references on W can run while R is configured (spec §4).
// Never pair a read with a write to the same SRAM bank.
inline std::optional<Route> match(int west, int east, int first, StringRef rows) {
  const auto &g = geometry();
  const auto &m = machine();
  // Xlb3 exposes two east receive queues but one west queue. On a
  // four-cycle pattern west must occupy one residue class. Loading two
  // west queues would alias both programs in physical queue 5.
  if (rows.size() == 4 && rows.count('W') > 1 && rows.take_front(2) != rows.take_back(2))
    return std::nullopt;
  Route r{west, east, first, Streams, rows.str(), {}, {}, 0};
  int delta[Streams][2 * Hemisphere] = {};
  int owner[2 * Hemisphere];
  std::fill(std::begin(owner), std::end(owner), -1);
  std::vector<int> edges[Streams];
  for (int p = 0; p < Streams; ++p) {
    for (int q = 0; q < 2 * Hemisphere; ++q) {
      if (!m.present(q) || q / 4 == west / 4 || q / 4 == east / 4)
        continue;
      int row = rows[p % rows.size()] == 'W';
      int store = p + g.TRecv + gap(q, row, false) - g.GapRx;
      int load = first - g.TMem - (g.GapMxmIn - gap(q, 1, true));
      int d = load - store;
      int config = d < Streams ? 2 : 4;
      if (d <= config || d >= 2 * Streams || d % Streams == 0)
        continue;
      edges[p].push_back(q);
      delta[p][q] = d;
    }
    if (edges[p].empty())
      return std::nullopt;
    std::stable_sort(edges[p].begin(), edges[p].end(), [&](int a, int b) { return delta[p][a] < delta[p][b]; });
  }
  std::array<bool, 2 * Hemisphere> seen;
  std::function<bool(int)> assign = [&](int p) {
    for (int q : edges[p]) {
      if (seen[q])
        continue;
      seen[q] = true;
      if (owner[q] < 0 || assign(owner[q])) {
        owner[q] = p;
        r.home[p] = q;
        r.distance[p] = delta[p][q];
        return true;
      }
    }
    return false;
  };
  for (int p = 0; p < Streams; ++p) {
    seen.fill(false);
    if (!assign(p))
      return std::nullopt;
  }
  // Count same-date contenders within the four physical event generators.
  // This is only a static proxy; the optional RTL tuner measures actual
  // elapsed clocks including stream retirement and unit backpressure.
  int pressure = 0;
  for (int p = 0; p < Streams; ++p) {
    int q = r.home[p], t = (first - g.TMem - g.GapMxmIn + gap(q, 1, true)) % Streams;
    int row = rows[p % rows.size()] == 'W';
    int w = (p + g.TRecv + gap(q, row, false) - g.GapRx) % Streams;
    for (int j = 0; j < p; ++j) {
      int v = r.home[j], u = rows[j % rows.size()] == 'W';
      int a = (first - g.TMem - g.GapMxmIn + gap(v, 1, true)) % Streams;
      int b = (j + g.TRecv + gap(v, u, false) - g.GapRx) % Streams;
      // tang_core.sv load_mem selects the generator via load_queue[1:0].
      bool sameGen = (q % 4 == v % 4);
      if (sameGen)
        pressure += (t == a) + (w == b) + (t == b) + (w == a);
    }
  }
  r.cost = pressure;
  return r;
}

inline std::optional<Route> place() {
  const auto &g = geometry();
  std::optional<Route> best;
  const auto key = [](const Route &r) {
    return std::make_tuple(r.cost, r.first, std::accumulate(r.distance.begin(), r.distance.end(), 0), r.rows);
  };
  // Minimize pressure for uncalibrated machines. Each period
  // names a distinct residue class at the receiver.
  for (StringRef pattern : {"E", "W", "EW", "WE", "EEWW", "EWWE", "WEEW", "WWEE", "WEEE", "EWEE", "EEWE", "EEEW",
                            "EWWW", "WEWW", "WWEW", "WWWE"})
    for (int w = 0; w < g.PresentPerHemi; w += 4)
      for (int e = Hemisphere; e < Hemisphere + g.PresentPerHemi; e += 4)
        for (int t = g.TMem + g.GapMxmIn - g.GapRx + g.TRecv; t < g.TMem + g.GapMxmIn - g.GapRx + g.TRecv + 3 * Streams;
             ++t) {
          auto trial = match(w, e, t, pattern);
          if (!trial)
            continue;
          if (!best || key(*trial) < key(*best))
            best = trial;
        }
  return best;
}
} // namespace tspc::ir::windows
