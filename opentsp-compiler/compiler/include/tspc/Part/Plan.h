//===- Plan.h - tspc cross-chip placement plan schema and MLIR bridge -----===//
//
// Defines the versioned plan.json placement schema
// and conversions between PlanSpec, MLIR module attributes/ops (tsp_part.*), and JSON.
//
//===----------------------------------------------------------------------===//
#ifndef TSPC_PART_PLAN_H
#define TSPC_PART_PLAN_H

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tspc::part {

struct AxisSpec {
  std::string name;
  int64_t size = 1;
};

struct MeshSpec {
  std::string name;
  std::vector<AxisSpec> axes;
  std::vector<int64_t> chips; // optional physical chip mapping; empty = unbound
};

struct DimSharding {
  std::vector<std::string> axes;
  bool isOpen = false;
};

struct PartialSpec {
  std::string axis;
  std::string kind; // "sum" | "max" | "lse"
};

struct TensorSharding {
  std::string mesh;
  std::vector<DimSharding> dims;
  std::vector<PartialSpec> partials;
  int64_t shardHint = -1; // optional priority; < 0 = unset
};

struct StageSpec {
  int64_t id = 0;
  std::string mesh = "m0";
  std::string mode = "cutter"; // "cutter" | "explicit"
  std::string templateName;    // optional template name, e.g. "identity"
  std::vector<int64_t> chips;  // optional explicit chip ids for this stage
  int64_t firstOp = -1;        // optional op-index span [firstOp, endOp)
  int64_t endOp = -1;
  int64_t firstLayer = -1;     // optional decoder layer span [firstLayer, endLayer)
  int64_t endLayer = -1;
};

struct PlanSpec {
  int64_t version = 1;
  std::string profile = "ref";
  std::string objective = "latency";
  int64_t rows = 1;
  int64_t groups = 1;
  int64_t weightBanks = 1;
  std::string weightDtype;
  std::string quantizationJson; // canonical external descriptor; empty for f16/fp8
  std::string inputMode;
  std::string outputMode;
  std::vector<std::string> executes;
  int64_t pageSize = 0; // omitted in legacy plans
  double budget = 1.0;
  bool identityOrder = false;
  std::vector<MeshSpec> meshes;
  std::vector<StageSpec> stages;

  // Optional realized execution metadata populated by tspc-sched --emit-plan.
  int64_t chips = 0;
  int64_t scheduleEnd = 0;
  std::vector<std::pair<int64_t, int64_t>> cuts; // (op, crossing_planes)
  std::vector<int64_t> stageChips;

  /// Returns the canonical all-axes-1 identity plan using Place.cpp's cutter.
  static PlanSpec identity(llvm::StringRef profile = "ref", int64_t rows = 1, int64_t groups = 1,
                           double budget = 1.0, bool identityOrder = false);

  /// True iff every mesh axis has size 1, there is one cutter stage, and no chips are forced.
  bool isIdentity() const;

  bool validate(std::string &error) const;
  llvm::json::Object toJSON() const;

  static bool fromJSON(llvm::StringRef text, PlanSpec &out, std::string &error);
  static bool loadFile(llvm::StringRef path, PlanSpec &out, std::string &error);

  /// Inserts/replaces tsp_part.mesh ops and module-level tsp_part.plan / tsp_part.stages attrs.
  bool applyToModule(mlir::ModuleOp module, std::string &error) const;

  /// Reads tsp_part.mesh ops and tsp_part.plan / tsp_part.stages from `module` if present.
  /// Returns true with `found=false` when the module carries no tsp_part plan metadata.
  static bool extractFromModule(mlir::ModuleOp module, PlanSpec &out, bool &found, std::string &error);
};

} // namespace tspc::part

#endif
