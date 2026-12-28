//===- Place.h - tspc L2 v0: chip placement and the multi-chip system -----------------------------------------===//
#ifndef TSPC_SCHED_PLACE_H
#define TSPC_SCHED_PLACE_H

#include "tspc/Part/Plan.h"
#include "tspc/Sched/Sched.h"

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>

namespace tspc::sched {

// The wiring of `tsp_sim --chips K` (microarchitecture.md section 10, `gen_topology.py dragonfly K`) and multi-rack
// Dragonfly extension using links 11..links-1 for K > 264, plus external OpenTSP `topology.md section 7` JSON.
struct Topology {
  int K = 0;
  // Only the built-in constructor declares the eight-chip-node hierarchy.
  // Imported/custom wiring uses uniform routing costs and no node-ID hints.
  bool isDragonfly = false;
  std::map<std::pair<int, int>, std::pair<int, int>> peer; // (chip, link) -> (chip, link)
  std::map<std::pair<int, int>, int> linkLatency;          // optional per-(chip, link) latency from JSON
  int linkLatencyMaxFor(int chip, int link) const {
    auto it = linkLatency.find({chip, link});
    return (it != linkLatency.end() && it->second > 0) ? it->second : machine().linkLatencyMax;
  }
  int linkLatencyMinFor(int chip, int link) const {
    auto it = linkLatency.find({chip, link});
    return (it != linkLatency.end() && it->second > 0) ? it->second : machine().linkLatencyMin;
  }
  static Topology dragonfly(int K, int numLinks = 16);
  static bool loadFile(llvm::StringRef path, Topology &out, std::string &error);
  // the link of chip a that reaches chip b directly, or -1
  int linkTo(int a, int b) const;
  // all direct links of chip a that reach chip b
  std::vector<int> linksBetween(int a, int b) const;
  // the chips of a shortest path from a to b (a first, b last). avoidNodes
  // contains eight-chip node indices and applies only to built-in Dragonfly.
  std::vector<int> route(int a, int b, const std::set<int> &avoidNodes = {}, int activeLimit = -1) const;
  // physical chips for stages 0..K-1 so that consecutive stages are joined by a link where the wiring allows
  std::vector<int> order() const;
  std::string json() const;
  std::string opentspJson() const;
};

struct PlaceOptions {
  int margin = 96;                 // words per slice and bank kept free (maps, moves, replicas), per 8192 words
  double window = 0.75;            // a cut leaves its chip at least this share as full as the chip can get
  double wasteWeight = 64;         // (fallback) a cut's cost: planes it sends + wasteWeight x the chip's unused share
  int pipelineStages = 0;         // exact active contiguous partitions of one uncut graph (0: automatic)
  int maxChips = 4096;             // max chips in a placed system (multi-rack Dragonfly or --topology FILE)
  double budget = 1.0;             // scale of every chip's budget (tests: force more chips)
  std::vector<double> budgetScale; // per chip, < 1 after an overflow
  bool identityOrder = false;      // stage i on chip i (tests: makes transfers across nodes relay)
  bool reuse = true;               // value words reused after their last read (Scheduler::reuse)
  bool chain = true;               // VXM ALU chaining (Scheduler::chain)
  int searchWindow = -1;           // inter-op scheduling fence lookback (< 0: adaptive; 0: unlimited cursor-indexed)
  bool sinkStateWrites = false;  // retry after text exhaustion with shorter mutable resident intervals
  bool allowPreCutReorder = false; // system mode: min-live-width pre-cut reorder when beneficial
  std::function<void()> onReordered; // called once when that reorder changes the program, before placement
  std::string placeMode = "balanced"; // balanced: cost-weighted bottleneck split; legacy: unweighted op count
  int groups = 1;                  // row groups pipelined through the chips: each chip runs a wave's rows group by group
  int weightBanks = 1;             // SRAM banks for weight blocks (1: bank 0 only, 2: spill bank 0 -> bank 1)
  std::map<int, int> fetchPace;    // per chip: cycles between the starts of operations, which may still overlap
  int fetchGap = 0;                // functional fallback after dense schedules cannot be paged
  int valueWordCap = 0;            // optional per-chip Bank-1 value word cap for conflict feedback
  int minChips = 0;                // minimum chip count in system allocation
  std::vector<int> chipOverride;   // optional per-op physical chip assignment override
  std::vector<int> outputChips;    // optional per-return-slot physical chip owner
  std::map<int, std::vector<uint8_t>> dense; // chip -> Resources::dense (queues with a fetch hole every Hole / 2)
  std::optional<tspc::part::PlanSpec> plan;  // optional tsp_part placement plan
  std::optional<Topology> topology;          // optional external topology (topology.md section 7)
};

struct Placement {
  std::vector<int> chipOf; // per op of the body
  int chips = 0;
  std::vector<std::pair<int, long>> cuts; // (first op of the next chip, planes crossing the cut)
};

bool place(mlir::ModuleOp module, mlir::Block &body, const PlaceOptions &opt, Placement &out, std::string &error);
bool placeWithPlan(mlir::ModuleOp module, mlir::Block &body, const PlaceOptions &opt, Placement &out,
                   std::vector<int> &physicalOverride, bool &hasExplicitChips, std::string &error);

// The whole multi-chip schedule: placement, then every op on its chip in program order, with the C2C transfers
// of the values that cross chips; retried with a smaller budget for a chip whose allocation overflows.
struct System {
  Placement placement;
  std::vector<std::unique_ptr<Scheduler>> chips;
  std::vector<std::pair<int, Home>> results; // (chip, home) of each function result
  struct Hop {
    int fromChip = 0, fromLink = 0, toChip = 0, toLink = 0;
    std::vector<int64_t> sendCycles = {};
    std::vector<int64_t> recvCycles = {};
  };
  struct Transfer {
    int from, to, planes, hops;
    std::vector<int> path = {};
    int collectiveId = -1; // -1 for non-collective point-to-point moves
    std::vector<Hop> hopEvents = {};
  };
  struct CollectiveRecord {
    int id = 0;
    std::string op;
    std::string algorithm;
    std::vector<int64_t> ranks;
    std::vector<int64_t> counts;
    bool hasCounts = false;
    int64_t operands = 0;
    int64_t results = 0;
    std::string reduction;
    std::string tree;
  };
  Topology topology;
  std::vector<int> physical; // stage -> chip id
  std::vector<Transfer> transfers;
  std::vector<CollectiveRecord> collectives;
  int attempts = 0;
  int overflowChip = -1;
  bool hasExplicitChips = false;
  bool reordered = false; // allowPreCutReorder changed the order of the operations
  std::string error;
  bool run(mlir::ModuleOp module, llvm::StringRef func, PlaceOptions opt, int forceChips = 0);
};

} // namespace tspc::sched

#endif
