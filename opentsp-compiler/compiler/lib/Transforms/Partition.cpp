//===- Partition.cpp - L0 automatic sharding & stage assignment pass ----------------------------------------===//
//
// --tspc-partition: analyzes a tspc.fx StableHLO @main module structurally (residual spine, serving composites,
// contiguous multi-segment slices, vocab-parallel LM head) with zero hardcoded layer/weight names, creates
// tsp_part.mesh / tsp_part.plan / tsp_part.stages metadata, assigns tsp_part.stage on every op, and propagates
// tsp_part.sharding + tsp_part.lineage attributes across @main args, ops, and results.
//
//===--------------------------------------------------------------------------------------------------------===//
#include "tspc/ServingABI.h"
#include "tspc/Transforms/TensorLegalize.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "tspc/Part/PartOps.h"
#include "tspc/Part/Plan.h"
#include "tspc/Sched/Machine.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <deque>
#include <numeric>
#include <set>

using namespace mlir;
namespace shlo = mlir::stablehlo;
namespace tp = tspc::part;

namespace {

using Shape = SmallVector<int64_t, 6>;

static int64_t prodOf(ArrayRef<int64_t> s) {
  int64_t p = 1;
  for (int64_t d : s)
    p *= d;
  return p;
}

static bool isPow2(int64_t x) { return x >= 1 && (x & (x - 1)) == 0; }

// Op spans at this boundary index the incoming @main, excluding func.return.
// Attach ownership before source expansion so every replacement keeps its stage.
static LogicalResult seedSourceOpSpans(func::FuncOp main, const tp::PlanSpec &plan, bool &present) {
  present = llvm::any_of(plan.stages, [](const tp::StageSpec &stage) { return stage.firstOp >= 0; });
  if (!present) return success();
  SmallVector<Operation *> ops;
  for (Operation &op : main.getBody().front())
    if (!isa<func::ReturnOp>(op)) ops.push_back(&op);
  SmallVector<int64_t> owner(ops.size(), -1);
  for (const auto &stage : plan.stages) {
    if (stage.firstOp < 0 || stage.endOp <= stage.firstOp || stage.endOp > int64_t(ops.size()) || stage.firstLayer >= 0)
      return main.emitError("source op spans require nonempty in-bounds coverage for every stage, without layer spans");
    for (int64_t i = stage.firstOp; i < stage.endOp; ++i) {
      if (owner[i] >= 0) return main.emitError("source op spans overlap");
      owner[i] = stage.id;
    }
  }
  OpBuilder builder(main.getContext());
  for (size_t i = 0; i < ops.size(); ++i) {
    if (owner[i] < 0) return main.emitError("source op spans must cover every non-return operation");
    if (i && owner[i] < owner[i - 1]) return main.emitError("source op spans must follow forward stage order");
    if (auto old = ops[i]->getAttrOfType<IntegerAttr>("tsp_part.stage"); old && old.getInt() != owner[i])
      return ops[i]->emitError("source op spans conflict with existing stage ownership");
    ops[i]->setAttr("tsp_part.stage", builder.getI64IntegerAttr(owner[i]));
  }
  return success();
}

struct ShardSpec {
  enum Kind {
    Unset = 0,
    Replicated,
    Sharded,
    HeadRep,
    Segmented,
    VocabSplits,
    RatioSplit,
    PartialSum,
  } kind = Unset;

  std::string mesh;
  int64_t P = 1;  // tp degree for tp-sharded ops (or full head stage size for VocabSplits)
  int64_t ep = 1; // ep degree of owning stage mesh
  int64_t cp = 1; // cp degree of owning stage mesh
  int64_t dp = 1; // dp degree of owning stage mesh
  int64_t dim = -1;
  int64_t epDim = -1;
  int64_t cpDim = -1;
  int64_t dpDim = -1;
  bool partialEp = false;
  bool partialTp = false;
  bool partialLse = false;
  bool dpAttn = false;
  bool prefillCp = false;
  int64_t ownerTpRank = -1;
  int64_t ownerDpRank = -1;
  bool branchConcat = false;
  // HeadRep: whole head owned by (g / rep), dim total has `heads` logical heads; local size = dimSize / heads
  int64_t heads = 0, rep = 1;
  // Segmented: 3 contiguous segments (for example, [Q | K | V]) along `dim`
  SmallVector<int64_t, 3> segs, segHeads, segReps;
  // VocabSplits: per-chip [offset, offset + size) along `dim`
  SmallVector<int64_t> offsets, sizes;
  // RatioSplit: [Hk, ratio, Dk] intermediate when expanding query and key heads
  int64_t localDim0 = 1, localDim1 = 1;
};

static bool sameSpec(const ShardSpec &a, const ShardSpec &b) {
  return a.kind == b.kind && a.mesh == b.mesh && a.P == b.P && a.ep == b.ep && a.cp == b.cp && a.dp == b.dp &&
         a.dim == b.dim && a.epDim == b.epDim && a.cpDim == b.cpDim && a.dpDim == b.dpDim &&
         a.partialEp == b.partialEp && a.partialTp == b.partialTp && a.partialLse == b.partialLse &&
         a.dpAttn == b.dpAttn && a.prefillCp == b.prefillCp && a.ownerTpRank == b.ownerTpRank &&
         a.ownerDpRank == b.ownerDpRank && a.branchConcat == b.branchConcat && a.heads == b.heads && a.rep == b.rep &&
         a.segs == b.segs && a.segHeads == b.segHeads && a.offsets == b.offsets && a.sizes == b.sizes &&
         a.localDim0 == b.localDim0 && a.localDim1 == b.localDim1;
}

static ShardSpec makeHeadOrRep(StringRef mesh, int64_t P, int64_t dim, int64_t dimSize, int64_t logicalHeads) {
  ShardSpec s;
  s.mesh = mesh.str();
  s.P = P;
  s.dim = dim;
  if (P <= 1) {
    s.kind = ShardSpec::Replicated;
    return s;
  }
  if (P <= logicalHeads) {
    s.kind = ShardSpec::Sharded;
    s.heads = logicalHeads;
    s.rep = 1;
  } else {
    s.kind = ShardSpec::HeadRep;
    s.heads = logicalHeads;
    s.rep = P / logicalHeads;
  }
  (void)dimSize;
  return s;
}

static bool hasWeightRole(func::FuncOp fn, Value v) {
  while (auto cv = v.getDefiningOp<shlo::ConvertOp>())
    v = cv.getOperand();
  if (auto ba = dyn_cast<BlockArgument>(v))
    if (auto role = tspc::servingArgAttr(fn, ba.getArgNumber(), "role"))
      return role.getValue() == "weight";
  return false;
}

static bool isStateArg(func::FuncOp fn, Value v) {
  if (auto ba = dyn_cast<BlockArgument>(v))
    if (auto role = tspc::servingArgAttr(fn, ba.getArgNumber(), "role"))
      return role.getValue() == "state";
  return false;
}

static bool isQuantizedProjection(StringRef name) {
  return name == "quantized_linear" || name == "quantized_linear_dynamic" || name == "quantized_linear_groupwise";
}

struct PartitionPass : PassWrapper<PartitionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PartitionPass)
  PartitionPass() = default;
  PartitionPass(const PartitionPass &o) : PassWrapper(o) {}

  Option<int> tp{*this, "tp", llvm::cl::desc("tensor parallel degree per stage mesh (power of 2)"), llvm::cl::init(1)};
  Option<int> ep{*this, "ep", llvm::cl::desc("expert parallel degree per stage mesh (>= 1)"), llvm::cl::init(1)};
  Option<int> cp{*this, "cp", llvm::cl::desc("context parallel degree per stage mesh (power of 2)"), llvm::cl::init(1)};
  Option<int> dp{*this, "dp", llvm::cl::desc("data parallel degree per stage mesh (>= 1)"), llvm::cl::init(1)};
  Option<bool> dpAttn{*this, "dp-attn", llvm::cl::desc("use DP-attention + EP-MoE stage template when dp > 1"),
                      llvm::cl::init(false)};
  Option<bool> prefillCp{*this, "prefill-cp",
                         llvm::cl::desc("use static ring pass-KV prefill CP stage template when cp > 1"),
                         llvm::cl::init(false)};
  Option<int> stages{*this, "stages", llvm::cl::desc("number of pipeline stages across decoder layers"), llvm::cl::init(1)};
  Option<int> headChips{*this, "head-chips",
                        llvm::cl::desc("dedicated chips for LM head vocab parallelism (0: reuse last stage)"),
                        llvm::cl::init(0)};
  Option<std::string> machine{*this, "machine", llvm::cl::desc("OpenTSP machine profile name or JSON"),
                              llvm::cl::init("ref")};
  Option<std::string> planPath{*this, "plan",
                               llvm::cl::desc("input PlanSpec JSON (overrides tp/ep/cp/dp/stages/head-chips)"),
                               llvm::cl::init("")};

  StringRef getArgument() const override { return "tspc-partition"; }
  StringRef getDescription() const override {
    return "structurally partition L0 StableHLO step graph with tsp_part meshes, stages, and shardings";
  }

  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<tp::PartDialect, func::FuncDialect, shlo::StablehloDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    // A checked IR-0 program leaves the checked levels here: neither the partition nor L1 below is one of them.
    if (auto program = module->getAttrOfType<DictionaryAttr>("tsp.program")) {
      if (auto level = program.getAs<IntegerAttr>("level"); !level || level.getInt() != 0) {
        module.emitError("tspc-partition: only an IR-0 program can be partitioned");
        return signalPassFailure();
      }
      module->removeAttr("tsp.program");
      module->removeAttr("tsp.graph");
    }
    WalkResult signatures = module.walk([&](shlo::CompositeOp op) {
      return failed(tspc::verifyServingComposite(op, tspc::servingName(op.getName())))
                 ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (signatures.wasInterrupted())
      return signalPassFailure();
    std::string err;
    if (!tspc::sched::loadMachine(machine, err)) {
      module.emitError(err);
      return signalPassFailure();
    }
    if (!isPow2(tp)) {
      module.emitError("tspc-partition: tp must be a power of 2 >= 1");
      return signalPassFailure();
    }
    if (ep < 1) {
      module.emitError("tspc-partition: ep must be >= 1");
      return signalPassFailure();
    }
    if (!isPow2(cp)) {
      module.emitError("tspc-partition: cp must be a power of 2 >= 1");
      return signalPassFailure();
    }
    if (dp < 1) {
      module.emitError("tspc-partition: dp must be >= 1");
      return signalPassFailure();
    }
    if (dpAttn && dp <= 1) {
      module.emitError("tspc-partition: dp-attn requires dp > 1");
      return signalPassFailure();
    }
    if (prefillCp && cp <= 1) {
      module.emitError("tspc-partition: prefill-cp requires cp > 1");
      return signalPassFailure();
    }
    if (prefillCp && dp > 1) {
      module.emitError("tspc-partition: prefill-cp with dp > 1 in the same stage is not supported");
      return signalPassFailure();
    }
    if (stages < 1) {
      module.emitError("tspc-partition: stages must be >= 1");
      return signalPassFailure();
    }
    if (headChips < 0) {
      module.emitError("tspc-partition: head-chips must be >= 0");
      return signalPassFailure();
    }
    func::FuncOp mainFn = module.lookupSymbol<func::FuncOp>("main");
    if (!mainFn || mainFn.getBody().empty()) {
      module.emitError("tspc-partition: module lacks non-empty @main");
      return signalPassFailure();
    }

    const int64_t VL = tspc::sched::geometry().VL;
    Block &body = mainFn.getBody().front();
    auto retOp = dyn_cast<func::ReturnOp>(body.getTerminator());
    if (!retOp) {
      mainFn.emitError("tspc-partition: @main lacks func.return");
      return signalPassFailure();
    }

    // ------------------------------------------------------------------ 1. Build PlanSpec & meshes
    tp::PlanSpec plan;
    bool hasExplicitPlan = !planPath.empty();
    if (hasExplicitPlan) {
      if (!tp::PlanSpec::loadFile(planPath, plan, err)) {
        module.emitError(err);
        return signalPassFailure();
      }
      if (!plan.profile.empty() && plan.profile != tspc::sched::machine().profile) {
        module.emitError("tspc-partition: plan profile '") << plan.profile << "' does not match machine '"
                                                           << tspc::sched::machine().profile << "'";
        return signalPassFailure();
      }
      if (plan.profile.empty())
        plan.profile = tspc::sched::machine().profile;
    } else if (tp == 1 && ep == 1 && cp == 1 && dp == 1 && !dpAttn && !prefillCp && stages == 1 && headChips == 0) {
      tp::PlanSpec modPlan;
      bool foundPlan = false;
      if (!tp::PlanSpec::extractFromModule(module, modPlan, foundPlan, err)) {
        module.emitError(err);
        return signalPassFailure();
      }
      if (foundPlan && !modPlan.isIdentity()) {
        plan = std::move(modPlan);
        hasExplicitPlan = true;
      }
    }

    bool sourceOpSpans = false;
    if (hasExplicitPlan && failed(seedSourceOpSpans(mainFn, plan, sourceOpSpans))) return signalPassFailure();
    if (failed(tspc::legalizeStaticTensorOps(module))) return signalPassFailure();

    auto rows = tspc::servingWaveRows(mainFn);
    if (failed(rows)) return signalPassFailure();
    int64_t Rrows = *rows;

    SmallVector<std::string> stageMeshes, stageTemplates;
    SmallVector<int64_t> stageSizes, stageTp, stageEp, stageCp, stageDp;
    int headStageId = -1;
    int lastLayerStageId = 0;
    SmallVector<tp::StageSpec> decoderStages;

    if (hasExplicitPlan) {
      plan.rows = Rrows;
      if (plan.profile.empty())
        plan.profile = tspc::sched::machine().profile;
      llvm::StringMap<int64_t> meshProd, meshTpMap, meshEpMap, meshCpMap, meshDpMap;
      for (const auto &m : plan.meshes) {
        int64_t prod = 1, mTp = 1, mEp = 1, mCp = 1, mDp = 1;
        for (const auto &a : m.axes) {
          prod *= a.size;
          if (a.name == "tp")
            mTp = a.size;
          else if (a.name == "ep")
            mEp = a.size;
          else if (a.name == "cp")
            mCp = a.size;
          else if (a.name == "dp")
            mDp = a.size;
        }
        meshProd[m.name] = prod;
        meshTpMap[m.name] = mTp;
        meshEpMap[m.name] = mEp;
        meshCpMap[m.name] = mCp;
        meshDpMap[m.name] = mDp;
      }
      int64_t maxStageId = 0;
      for (const auto &st : plan.stages)
        maxStageId = std::max(maxStageId, st.id);
      stageMeshes.resize(maxStageId + 1, "m0");
      stageTemplates.resize(maxStageId + 1);
      stageSizes.resize(maxStageId + 1, 1);
      stageTp.resize(maxStageId + 1, 1);
      stageEp.resize(maxStageId + 1, 1);
      stageCp.resize(maxStageId + 1, 1);
      stageDp.resize(maxStageId + 1, 1);
      for (const auto &st : plan.stages) {
        stageMeshes[st.id] = st.mesh;
        stageTemplates[st.id] = st.templateName;
        stageSizes[st.id] = meshProd.lookup(st.mesh);
        stageTp[st.id] = meshTpMap.contains(st.mesh) ? meshTpMap.lookup(st.mesh) : 1;
        stageEp[st.id] = meshEpMap.contains(st.mesh) ? meshEpMap.lookup(st.mesh) : 1;
        stageCp[st.id] = meshCpMap.contains(st.mesh) ? meshCpMap.lookup(st.mesh) : 1;
        stageDp[st.id] = meshDpMap.contains(st.mesh) ? meshDpMap.lookup(st.mesh) : 1;
        if (!isPow2(stageCp[st.id])) {
          module.emitError("tspc-partition: stage ") << st.id << " mesh '" << st.mesh << "' cp size ("
                                                     << stageCp[st.id] << ") must be a power of 2";
          return signalPassFailure();
        }
        if (stageDp[st.id] > 1 && Rrows % stageDp[st.id] != 0) {
          module.emitError("tspc-partition: stage ") << st.id << " dp=" << stageDp[st.id]
                                                     << " must divide rows=" << Rrows;
          return signalPassFailure();
        }
        if (st.templateName == "dp_attn" && stageDp[st.id] <= 1) {
          module.emitError("tspc-partition: stage ") << st.id << " template 'dp_attn' requires dp > 1";
          return signalPassFailure();
        }
        if (st.templateName == "prefill_cp" &&
            (stageCp[st.id] <= 1 || Rrows % stageCp[st.id] != 0 || stageDp[st.id] > 1)) {
          module.emitError("tspc-partition: stage ") << st.id
                                                     << " template 'prefill_cp' requires cp > 1, dp == 1, and rows % cp == 0";
          return signalPassFailure();
        }
        if (st.templateName == "head") {
          headStageId = int(st.id);
        } else {
          if (!isPow2(stageTp[st.id])) {
            module.emitError("tspc-partition: decoder stage ") << st.id << " mesh '" << st.mesh
                                                               << "' tp size (" << stageTp[st.id]
                                                               << ") must be a power of 2";
            return signalPassFailure();
          }
          decoderStages.push_back(st);
        }
      }
      llvm::sort(decoderStages, [](const tp::StageSpec &a, const tp::StageSpec &b) {
        if (a.firstLayer >= 0 && b.firstLayer >= 0 && a.firstLayer != b.firstLayer)
          return a.firstLayer < b.firstLayer;
        return a.id < b.id;
      });
      if (!decoderStages.empty())
        lastLayerStageId = int(decoderStages.back().id);
      else if (headStageId >= 0)
        lastLayerStageId = headStageId;
      if (headStageId < 0)
        headStageId = lastLayerStageId;
    } else {
      if (dp > 1 && Rrows % dp != 0) {
        module.emitError("tspc-partition: dp=") << dp << " must divide rows=" << Rrows;
        return signalPassFailure();
      }
      if (prefillCp && Rrows % cp != 0) {
        module.emitError("tspc-partition: prefill-cp requires rows=") << Rrows << " divisible by cp=" << cp;
        return signalPassFailure();
      }
      plan.version = 1;
      plan.profile = tspc::sched::machine().profile;
      plan.objective = "latency";
      plan.rows = Rrows;
      plan.groups = 1;
      plan.budget = 1.0;
      plan.identityOrder = false;

      int64_t P = int64_t(dp) * int64_t(ep) * int64_t(cp) * int64_t(tp);
      bool explicitPlacement = (tp > 1 || ep > 1 || cp > 1 || dp > 1 || dpAttn || prefillCp || stages > 1 || headChips > 0);
      for (int s = 0; s < stages; ++s) {
        tp::MeshSpec m;
        m.name = "m" + std::to_string(s);
        if (dp > 1)
          m.axes.push_back({"dp", dp});
        if (ep > 1)
          m.axes.push_back({"ep", ep});
        if (cp > 1)
          m.axes.push_back({"cp", cp});
        if (tp > 1 || m.axes.empty())
          m.axes.push_back({"tp", tp});
        if (explicitPlacement)
          for (int64_t k = 0; k < P; ++k)
            m.chips.push_back(s * P + k);
        stageMeshes.push_back(m.name);
        stageSizes.push_back(P);
        stageTp.push_back(tp);
        stageEp.push_back(ep);
        stageCp.push_back(cp);
        stageDp.push_back(dp);
        tp::StageSpec st;
        st.id = s;
        st.mesh = m.name;
        st.mode = explicitPlacement ? "explicit" : "cutter";
        if (dpAttn && dp > 1)
          st.templateName = "dp_attn";
        else if (prefillCp && cp > 1)
          st.templateName = "prefill_cp";
        st.chips = m.chips;
        stageTemplates.push_back(st.templateName);
        plan.meshes.push_back(std::move(m));
        plan.stages.push_back(std::move(st));
        decoderStages.push_back(plan.stages.back());
      }
      lastLayerStageId = stages - 1;
      headStageId = stages - 1;
      if (headChips > 0) {
        tp::MeshSpec mh;
        mh.name = "m_head";
        mh.axes = {{"tp", headChips}};
        for (int k = 0; k < headChips; ++k)
          mh.chips.push_back(stages * P + k);
        headStageId = stages;
        stageMeshes.push_back(mh.name);
        stageTemplates.push_back("head");
        stageSizes.push_back(headChips);
        stageTp.push_back(headChips);
        stageEp.push_back(1);
        stageCp.push_back(1);
        stageDp.push_back(1);
        tp::StageSpec st;
        st.id = headStageId;
        st.mesh = mh.name;
        st.mode = "explicit";
        st.templateName = "head";
        st.chips = mh.chips;
        plan.meshes.push_back(std::move(mh));
        plan.stages.push_back(std::move(st));
      }
    }
    if (!plan.applyToModule(module, err)) {
      module.emitError(err);
      return signalPassFailure();
    }

    // Identify LM head dot_general (optionally followed by trailing elementwise ops and/or opentsp.vocab_argmax)
    shlo::DotGeneralOp headDot = nullptr;
    shlo::CompositeOp vocabArgmax = nullptr;
    SmallVector<Operation *> postHeadOps;

    auto isRank2WeightDotBase = [&](Operation *op, shlo::DotGeneralOp *out = nullptr) -> bool {
      auto dg = dyn_cast_or_null<shlo::DotGeneralOp>(op);
      if (!dg || !hasWeightRole(mainFn, dg.getRhs()))
        return false;
      auto dn = dg.getDotDimensionNumbers();
      auto rt = dyn_cast<RankedTensorType>(dg.getRhs().getType());
      if (!dn.getLhsBatchingDimensions().empty() || !dn.getRhsBatchingDimensions().empty() ||
          dn.getLhsContractingDimensions().size() != 1 || dn.getRhsContractingDimensions().size() != 1 ||
          !rt || rt.getRank() != 2 || dn.getRhsContractingDimensions()[0] != 1)
        return false;
      if (out)
        *out = dg;
      return true;
    };

    auto traceHeadDot = [&](Value root, SmallVectorImpl<Operation *> &postOps) -> shlo::DotGeneralOp {
      postOps.clear();
      auto rootTy = dyn_cast<RankedTensorType>(root.getType());
      if (!rootTy || rootTy.getRank() != 2 || !rootTy.getElementType().isF32())
        return nullptr;
      shlo::DotGeneralOp found = nullptr;
      llvm::DenseSet<Value> seen;
      SmallVector<Value> stack{root};
      int budget = 24;
      while (!stack.empty() && budget-- > 0) {
        Value cur = stack.pop_back_val();
        if (!seen.insert(cur).second)
          continue;
        Operation *def = cur.getDefiningOp();
        if (!def)
          return nullptr;
        if (isa<shlo::ConstantOp>(def))
          continue;
        if (auto bc = dyn_cast<shlo::BroadcastInDimOp>(def)) {
          if (bc.getOperand().getDefiningOp<shlo::ConstantOp>() || hasWeightRole(mainFn, bc.getOperand())) {
            postOps.push_back(def);
            continue;
          }
          return nullptr;
        }
        shlo::DotGeneralOp dg = nullptr;
        if (isRank2WeightDotBase(def, &dg)) {
          auto dgTy = dyn_cast<RankedTensorType>(dg.getType());
          if (!dgTy || dgTy.getShape() != rootTy.getShape())
            return nullptr;
          if (found && found != dg)
            return nullptr;
          found = dg;
          continue;
        }
        if (isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::MaxOp, shlo::MinOp, shlo::ExpOp,
                shlo::LogisticOp, shlo::LogOp, shlo::RsqrtOp, shlo::SqrtOp, shlo::TanhOp, shlo::NegOp, shlo::AbsOp,
                shlo::ConvertOp, shlo::CompareOp, shlo::SelectOp>(def)) {
          if (def->getNumResults() != 1)
            return nullptr;
          auto defTy = dyn_cast<RankedTensorType>(def->getResult(0).getType());
          if (!defTy || defTy.getShape() != rootTy.getShape())
            return nullptr;
          postOps.push_back(def);
          for (Value in : def->getOperands())
            stack.push_back(in);
          continue;
        }
        return nullptr;
      }
      return stack.empty() ? found : nullptr;
    };

    for (Value rv : retOp.getOperands()) {
      auto rt = dyn_cast<RankedTensorType>(rv.getType());
      if (!rt || rt.getRank() != 2 || !rt.getElementType().isF32())
        continue;
      SmallVector<Operation *> tmpPost;
      if (auto cp = rv.getDefiningOp<shlo::CompositeOp>(); cp && tspc::servingName(cp.getName()) == "vocab_argmax") {
        if (auto dg = traceHeadDot(cp.getOperand(0), tmpPost)) {
          vocabArgmax = cp;
          headDot = dg;
          postHeadOps = std::move(tmpPost);
          break;
        }
      } else if (auto dg = traceHeadDot(rv, tmpPost)) {
        headDot = dg;
        postHeadOps = std::move(tmpPost);
        break;
      }
    }

    auto isRank2WeightDot = [&](Operation *op, shlo::DotGeneralOp *out = nullptr) -> bool {
      if (!isRank2WeightDotBase(op, out))
        return false;
      return !headDot || op != headDot.getOperation();
    };

    auto tracePureEwToWeightDot = [&](Value root, bool allowSlice = false, bool *sawNonLinear = nullptr,
                                      shlo::SliceOp *foundSlice = nullptr) -> shlo::DotGeneralOp {
      shlo::DotGeneralOp found = nullptr;
      shlo::SliceOp seenSlice = nullptr;
      bool nonLinear = false;
      llvm::DenseSet<Value> seen;
      SmallVector<Value> stack{root};
      int budget = 48;
      auto isConstOrWeightBc = [&](Value v) -> bool {
        if (v.getDefiningOp<shlo::ConstantOp>() || hasWeightRole(mainFn, v))
          return true;
        if (auto bc = v.getDefiningOp<shlo::BroadcastInDimOp>())
          return hasWeightRole(mainFn, bc.getOperand()) || bool(bc.getOperand().getDefiningOp<shlo::ConstantOp>());
        return false;
      };
      while (!stack.empty() && budget-- > 0) {
        Value cur = stack.pop_back_val();
        if (!seen.insert(cur).second)
          continue;
        Operation *def = cur.getDefiningOp();
        if (!def)
          return nullptr;
        if (isa<shlo::ConstantOp>(def))
          continue;
        if (auto bc = dyn_cast<shlo::BroadcastInDimOp>(def)) {
          if (bc.getOperand().getDefiningOp<shlo::ConstantOp>() || hasWeightRole(mainFn, bc.getOperand()))
            continue;
          stack.push_back(bc.getOperand());
          continue;
        }
        if (allowSlice) {
          if (auto sl = dyn_cast<shlo::SliceOp>(def)) {
            auto inTy = cast<RankedTensorType>(sl.getOperand().getType());
            auto outTy = cast<RankedTensorType>(sl.getType());
            if (inTy.getRank() != 2 || outTy.getRank() != 2 || sl.getStartIndices()[0] != 0 ||
                sl.getLimitIndices()[0] != inTy.getDimSize(0) || sl.getStrides()[0] != 1 || sl.getStrides()[1] != 1)
              return nullptr;
            if (seenSlice && seenSlice != sl)
              return nullptr;
            seenSlice = sl;
            stack.push_back(sl.getOperand());
            continue;
          }
        }
        shlo::DotGeneralOp dg = nullptr;
        if (isRank2WeightDot(def, &dg)) {
          if (found && found != dg)
            return nullptr;
          found = dg;
          continue;
        }
        if (isa<shlo::MaxOp, shlo::MinOp, shlo::ExpOp, shlo::LogisticOp, shlo::LogOp, shlo::RsqrtOp, shlo::SqrtOp,
                shlo::TanhOp, shlo::AbsOp, shlo::CompareOp, shlo::SelectOp>(def))
          nonLinear = true;
        else if (auto mul = dyn_cast<shlo::MulOp>(def))
          if (!isConstOrWeightBc(mul.getLhs()) && !isConstOrWeightBc(mul.getRhs()))
            nonLinear = true;
        if (isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::MaxOp, shlo::MinOp, shlo::ExpOp,
                shlo::LogisticOp, shlo::LogOp, shlo::RsqrtOp, shlo::SqrtOp, shlo::TanhOp, shlo::NegOp, shlo::AbsOp,
                shlo::ConvertOp, shlo::CompareOp, shlo::SelectOp>(def)) {
          for (Value in : def->getOperands())
            stack.push_back(in);
          continue;
        }
        return nullptr;
      }
      if (!stack.empty())
        return nullptr;
      if (sawNonLinear)
        *sawNonLinear = nonLinear;
      if (foundSlice)
        *foundSlice = seenSlice;
      return found;
    };

    auto matchGatedMlpDown = [&](shlo::DotGeneralOp dg) -> bool {
      if (!isRank2WeightDot(dg))
        return false;
      Value lhs = dg.getLhs();
      while (auto cv = lhs.getDefiningOp<shlo::ConvertOp>())
        lhs = cv.getOperand();
      auto mul = lhs.getDefiningOp<shlo::MulOp>();
      if (!mul)
        return false;
      shlo::SliceOp sl1 = nullptr, sl2 = nullptr;
      shlo::DotGeneralOp d1 = tracePureEwToWeightDot(mul.getLhs(), /*allowSlice=*/true, nullptr, &sl1);
      shlo::DotGeneralOp d2 = tracePureEwToWeightDot(mul.getRhs(), /*allowSlice=*/true, nullptr, &sl2);
      if (!d1 || !d2)
        return false;
      if (d1 != d2)
        return !sl1 && !sl2 && d1.getLhs() == d2.getLhs();
      if (!sl1 || !sl2 || sl1 == sl2)
        return false;
      if (sl1.getStartIndices()[1] == sl2.getStartIndices()[1])
        return false;
      auto t1 = cast<RankedTensorType>(sl1.getType());
      auto t2 = cast<RankedTensorType>(sl2.getType());
      return t1.getDimSize(1) == t2.getDimSize(1);
    };

    auto matchNonGatedMlpDown = [&](shlo::DotGeneralOp dg, const llvm::DenseSet<Operation *> &rowParallel) -> bool {
      if (!isRank2WeightDot(dg))
        return false;
      Value lhs = dg.getLhs();
      while (auto cv = lhs.getDefiningOp<shlo::ConvertOp>())
        lhs = cv.getOperand();
      bool sawNonLinear = false;
      shlo::DotGeneralOp fc1 = tracePureEwToWeightDot(lhs, /*allowSlice=*/false, &sawNonLinear, nullptr);
      if (!fc1 || fc1 == dg || !sawNonLinear || rowParallel.count(fc1))
        return false;
      auto fc1InTy = dyn_cast<RankedTensorType>(fc1.getLhs().getType());
      auto fc1OutTy = dyn_cast<RankedTensorType>(fc1.getResult().getType());
      auto dgInTy = dyn_cast<RankedTensorType>(dg.getLhs().getType());
      int64_t lContract = dg.getDotDimensionNumbers().getLhsContractingDimensions()[0];
      if (!fc1InTy || !fc1OutTy || !dgInTy || fc1InTy.getRank() != 2 || fc1OutTy.getRank() != 2 ||
          fc1OutTy.getDimSize(1) != dgInTy.getDimSize(lContract))
        return false;
      for (Operation *u : fc1.getResult().getUsers())
        if (isa<shlo::ReshapeOp, shlo::CompositeOp>(u))
          return false;
      return true;
    };

    auto isBiasBroadcast = [&](Value v) {
      if (auto bc = v.getDefiningOp<shlo::BroadcastInDimOp>())
        return hasWeightRole(mainFn, bc.getOperand()) || bool(bc.getOperand().getDefiningOp<shlo::ConstantOp>());
      return false;
    };

    // ------------------------------------------------------------------ 2. Structural spine & stage assignment
    Value spineVal;
    for (auto [i, arg] : llvm::enumerate(mainFn.getArguments())) {
      auto role = tspc::servingArgAttr(mainFn, i, "role");
      auto type = dyn_cast<RankedTensorType>(arg.getType());
      if (role && role.getValue() == "runtime" && type && type.getElementType().isF32()) {
        spineVal = arg;
        break;
      }
    }
    auto spineTy = spineVal ? dyn_cast<RankedTensorType>(spineVal.getType()) : RankedTensorType{};
    SmallVector<Operation *> spineAdds;
    SmallVector<Value> spineInputs;
    if (spineTy && spineTy.getRank() == 2) {
      auto findDirectResidualAdd = [&](Value v, const llvm::DenseSet<Value> *exclude = nullptr) -> shlo::AddOp {
        for (Operation *u : v.getUsers()) {
          auto add = dyn_cast<shlo::AddOp>(u);
          if (!add || add.getType() != spineTy)
            continue;
          Value other = add.getLhs() == v ? add.getRhs() : add.getLhs();
          if (other == v || other.getDefiningOp<shlo::ConstantOp>() || isBiasBroadcast(other) ||
              (exclude && exclude->count(other)))
            continue;
          return add;
        }
        return nullptr;
      };
      while (true) {
        Value nextSpineIn = spineVal;
        shlo::AddOp nextAdd = findDirectResidualAdd(spineVal);
        if (!nextAdd) {
          // Post-LN/RMSNorm step: traverse bounded inline norm ops between residual Add and next sublayer branch.
          int budget = 64;
          std::deque<Value> q{spineVal};
          llvm::DenseSet<Value> vis{spineVal};
          while (!q.empty() && budget-- > 0) {
            Value cur = q.front();
            q.pop_front();
            if (cur != spineVal && cur.getType() == spineTy) {
              if (auto add = findDirectResidualAdd(cur, &vis)) {
                nextSpineIn = cur;
                nextAdd = add;
                break;
              }
            }
            for (Operation *u : cur.getUsers()) {
              if (isa<shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::RsqrtOp, shlo::SqrtOp, shlo::ReduceOp,
                      shlo::ReshapeOp, shlo::BroadcastInDimOp, shlo::ConvertOp>(u)) {
                for (Value res : u->getResults())
                  if (vis.insert(res).second)
                    q.push_back(res);
              } else if (auto a = dyn_cast<shlo::AddOp>(u)) {
                Value other = a.getLhs() == cur ? a.getRhs() : a.getLhs();
                if (other.getDefiningOp<shlo::ConstantOp>() || isBiasBroadcast(other))
                  if (vis.insert(a.getResult()).second)
                    q.push_back(a.getResult());
              }
            }
          }
        }
        if (!nextAdd)
          break;
        spineInputs.push_back(nextSpineIn);
        spineAdds.push_back(nextAdd);
        spineVal = nextAdd.getResult();
      }
    }

    llvm::DenseMap<Operation *, int> opStage;
    int numLayers = 0;
    bool hasLayerSpans = hasExplicitPlan && !decoderStages.empty() && decoderStages[0].firstLayer >= 0;
    auto stageForLayer = [&](int layerIdx) -> int {
      if (hasLayerSpans) {
        for (const auto &st : decoderStages)
          if (st.firstLayer <= layerIdx && layerIdx < st.endLayer)
            return int(st.id);
        return -1;
      }
      int nDec = std::max<int>(1, int(decoderStages.size()));
      int idx = std::min(nDec - 1, (layerIdx * nDec) / std::max(1, numLayers));
      return decoderStages.empty() ? lastLayerStageId : int(decoderStages[idx].id);
    };

    auto isParallelBranchAdd = [&](Operation *op) -> bool {
      auto badd = dyn_cast_or_null<shlo::AddOp>(op);
      if (!badd || (spineTy && badd.getType() != spineTy))
        return false;
      Value lhs = badd.getLhs(), rhs = badd.getRhs();
      if (llvm::is_contained(spineInputs, lhs) || llvm::is_contained(spineInputs, rhs) ||
          isa<BlockArgument>(lhs) || isa<BlockArgument>(rhs))
        return false;
      return !isBiasBroadcast(lhs) && !isBiasBroadcast(rhs);
    };

    SmallVector<int> addToLayer(spineAdds.size(), 0);
    if (!spineAdds.empty()) {
      bool allParallel = true;
      for (size_t i = 0; i < spineAdds.size() && allParallel; ++i) {
        auto add = cast<shlo::AddOp>(spineAdds[i]);
        Value branch = (add.getLhs() == spineInputs[i]) ? add.getRhs() : add.getLhs();
        allParallel &= isParallelBranchAdd(branch.getDefiningOp());
      }
      if (!allParallel && spineAdds.size() % 2 == 0) {
        numLayers = int(spineAdds.size() / 2);
        for (size_t i = 0; i < spineAdds.size(); ++i)
          addToLayer[i] = int(i / 2);
      } else {
        numLayers = int(spineAdds.size());
        for (size_t i = 0; i < spineAdds.size(); ++i)
          addToLayer[i] = int(i);
      }
      for (size_t i = 0; i < spineAdds.size(); ++i) {
        int st = stageForLayer(addToLayer[i]);
        if (st < 0) {
          spineAdds[i]->emitError("tspc-partition: layer ") << addToLayer[i] << " is not covered by any plan stage";
          return signalPassFailure();
        }
        std::deque<Operation *> q{spineAdds[i]};
        while (!q.empty()) {
          Operation *cur = q.front();
          q.pop_front();
          if (opStage.count(cur))
            continue;
          opStage[cur] = st;
          for (Value in : cur->getOperands())
            if (Operation *def = in.getDefiningOp())
              if (!opStage.count(def))
                q.push_back(def);
        }
      }
    } else if (decoderStages.size() > 1 || hasLayerSpans) {
      // Generalized fallback for models whose residual spine uses hyper-connections or block-prefixed AttnRes.
      llvm::DenseMap<Operation *, int> opOrder;
      int ord = 0;
      for (Operation &op : body)
        opOrder[&op] = ord++;
      SmallVector<shlo::CompositeOp> moeComps;
      llvm::DenseSet<Operation *> gatedDowns;
      for (Operation &op : body) {
        if (auto cp = dyn_cast<shlo::CompositeOp>(op); cp && tspc::servingName(cp.getName()) == "moe_ffn")
          moeComps.push_back(cp);
        else if (auto dg = dyn_cast<shlo::DotGeneralOp>(op); dg && matchGatedMlpDown(dg))
          gatedDowns.insert(dg);
      }
      auto dependsOnSet = [&](Value root, const llvm::DenseSet<Operation *> &targets) -> Operation * {
        llvm::DenseSet<Operation *> vis;
        SmallVector<Operation *> st;
        if (Operation *d = root.getDefiningOp())
          st.push_back(d);
        int budget = 16;
        while (!st.empty() && budget-- > 0) {
          Operation *cur = st.pop_back_val();
          if (!vis.insert(cur).second)
            continue;
          if (targets.count(cur))
            return cur;
          for (Value in : cur->getOperands())
            if (Operation *def = in.getDefiningOp(); def && !isa<shlo::ConstantOp>(def))
              st.push_back(def);
        }
        return nullptr;
      };
      auto findResidualEnd = [&](Operation *seed, bool skipPairAdd) -> Operation * {
        llvm::DenseSet<Operation *> vis;
        std::deque<Operation *> q{seed};
        Operation *pairAdd = nullptr;
        int budget = 32;
        while (!q.empty() && budget-- > 0) {
          Operation *cur = q.front();
          q.pop_front();
          if (!vis.insert(cur).second)
            continue;
          if (auto add = dyn_cast<shlo::AddOp>(cur)) {
            bool isCombine = skipPairAdd && !pairAdd &&
                             (dependsOnSet(add.getLhs(), gatedDowns) || dependsOnSet(add.getRhs(), gatedDowns));
            if (isCombine) {
              pairAdd = add;
              for (Operation *u : add.getResult().getUsers())
                if (!isa<func::ReturnOp>(u))
                  q.push_back(u);
              continue;
            }
            return add;
          }
          for (Value res : cur->getResults())
            for (Operation *u : res.getUsers())
              if (!isa<func::ReturnOp>(u))
                q.push_back(u);
        }
        return pairAdd ? pairAdd : seed;
      };
      llvm::DenseSet<Operation *> pairedGated;
      SmallVector<Operation *> layerAnchors;
      for (shlo::CompositeOp cp : moeComps) {
        Operation *endOp = findResidualEnd(cp, true);
        layerAnchors.push_back(endOp);
        // Mark any gated-MLP down-projection feeding the combine before endOp so we don't double-count layers.
        for (Operation *gdOp : gatedDowns) {
          if (opOrder[gdOp] > opOrder[cp] && opOrder[gdOp] < opOrder[endOp])
            pairedGated.insert(gdOp);
        }
      }
      for (Operation *gdOp : gatedDowns) {
        if (!pairedGated.count(gdOp))
          layerAnchors.push_back(findResidualEnd(gdOp, false));
      }
      llvm::sort(layerAnchors, [&](Operation *a, Operation *b) { return opOrder[a] < opOrder[b]; });
      layerAnchors.erase(std::unique(layerAnchors.begin(), layerAnchors.end()), layerAnchors.end());
      numLayers = int(layerAnchors.size());
      for (int i = 0; i < numLayers; ++i) {
        int st = stageForLayer(i);
        if (st < 0) {
          layerAnchors[i]->emitError("tspc-partition: layer ") << i << " is not covered by any plan stage";
          return signalPassFailure();
        }
        std::deque<Operation *> q{layerAnchors[i]};
        while (!q.empty()) {
          Operation *cur = q.front();
          q.pop_front();
          if (opStage.count(cur))
            continue;
          opStage[cur] = st;
          for (Value in : cur->getOperands())
            if (Operation *def = in.getDefiningOp())
              if (!opStage.count(def))
                q.push_back(def);
        }
      }
    }

    if (headDot) {
      // Assign final norm (between spineAdds.back() and headDot) to last decoder stage
      std::deque<Operation *> q;
      if (Operation *lhsDef = headDot.getLhs().getDefiningOp())
        if (!opStage.count(lhsDef))
          q.push_back(lhsDef);
      while (!q.empty()) {
        Operation *cur = q.front();
        q.pop_front();
        if (opStage.count(cur))
          continue;
        opStage[cur] = lastLayerStageId;
        for (Value in : cur->getOperands())
          if (Operation *def = in.getDefiningOp())
            if (!opStage.count(def))
              q.push_back(def);
      }
      opStage[headDot] = headStageId;
      for (Operation *po : postHeadOps)
        opStage[po] = headStageId;
      if (vocabArgmax)
        opStage[vocabArgmax] = headStageId;
    }

    if (sourceOpSpans) {
      for (Operation &op : body) {
        if (isa<func::ReturnOp>(op)) continue;
        auto owner = op.getAttrOfType<IntegerAttr>("tsp_part.stage");
        if (!owner) {
          op.emitError("source op spans lost ownership during legalization");
          return signalPassFailure();
        }
        opStage[&op] = int(owner.getInt());
      }
    }

    // Any remaining unassigned ops (e.g., state_write whose result goes only to func.return) inherit forward from
    // non-constant producers first, then backward from users, or default to last decoder stage.
    SmallVector<Operation *> bodyOps;
    for (Operation &op : body)
      if (!isa<func::ReturnOp>(op))
        bodyOps.push_back(&op);
    for (Operation *op : bodyOps) {
      if (opStage.count(op) || isa<shlo::ConstantOp>(op))
        continue;
      int st = -1;
      for (Value in : op->getOperands())
        if (Operation *def = in.getDefiningOp(); def && !isa<shlo::ConstantOp>(def))
          if (auto it = opStage.find(def); it != opStage.end())
            st = std::max(st, it->second);
      if (st >= 0)
        opStage[op] = st;
    }
    for (int i = int(bodyOps.size()) - 1; i >= 0; --i) {
      Operation *op = bodyOps[i];
      if (opStage.count(op))
        continue;
      int st = -1;
      for (Value res : op->getResults())
        for (Operation *u : res.getUsers())
          if (auto it = opStage.find(u); it != opStage.end())
            st = (st < 0) ? it->second : std::min(st, it->second);
      opStage[op] = (st >= 0) ? st : lastLayerStageId;
    }

    auto stageOfVal = [&](Value v) -> int {
      if (Operation *def = v.getDefiningOp())
        return opStage.lookup(def);
      for (Operation *u : v.getUsers())
        if (auto it = opStage.find(u); it != opStage.end())
          return it->second;
      return 0;
    };

    // ------------------------------------------------------------------ 3. Seed shardings & metadata
    llvm::DenseMap<Value, ShardSpec> specs;
    llvm::DenseSet<Operation *> rowParallelDots;
    llvm::DenseSet<Operation *> canonicalKvPools;
    llvm::DenseSet<Value> canonicalKvVals;
    llvm::DenseSet<Operation *> moeFfnOps;
    llvm::DenseSet<Operation *> ownedBranchSlices;
    llvm::DenseMap<Value, int64_t> cpKvVals;
    llvm::DenseMap<Operation *, int64_t> opOwnerDpRank;
    std::deque<Operation *> worklist;
    llvm::DenseSet<Operation *> inWork;

    auto pushOp = [&](Operation *op) {
      if (op && !isa<func::ReturnOp>(op) && inWork.insert(op).second)
        worklist.push_back(op);
    };
    auto pushDownstreamConcats = [&](Value v) {
      llvm::DenseSet<Operation *> vis;
      SmallVector<std::pair<Operation *, int>> st;
      for (Operation *u : v.getUsers())
        if (!isa<func::ReturnOp>(u))
          st.push_back({u, 0});
      while (!st.empty()) {
        auto [cur, dep] = st.pop_back_val();
        if (!vis.insert(cur).second || dep > 6)
          continue;
        if (isa<shlo::ConcatenateOp>(cur))
          pushOp(cur);
        for (Value res : cur->getResults())
          for (Operation *u : res.getUsers())
            if (!isa<func::ReturnOp>(u))
              st.push_back({u, dep + 1});
      }
    };
    auto enqueueVal = [&](Value v) {
      if (Operation *def = v.getDefiningOp())
        pushOp(def);
      for (Operation *u : v.getUsers()) {
        pushOp(u);
        if (isa<shlo::SliceOp>(u))
          pushDownstreamConcats(v);
      }
    };
    auto setSpec = [&](Value v, const ShardSpec &s, bool overwrite = false) -> bool {
      if (Operation *def = v.getDefiningOp())
        if (!s.mesh.empty() && stageMeshes[opStage.lookup(def)] != s.mesh)
          return false;
      auto it = specs.find(v);
      if (it != specs.end() && it->second.kind != ShardSpec::Unset && !overwrite) {
        if (it->second.kind != ShardSpec::Replicated && !sameSpec(it->second, s))
          return false;
        if (it->second.kind == ShardSpec::Replicated && s.kind == ShardSpec::Replicated)
          return false;
        if (it->second.kind != ShardSpec::Replicated)
          return false;
      }
      if (it != specs.end() && sameSpec(it->second, s))
        return false;
      specs[v] = s;
      enqueueVal(v);
      return true;
    };

    // Seed 2b: opentsp.moe_ffn (MoE-TP / EP / hybrid) — run before Seed 1 so latent rupDot keeps replicated LHS.
    for (Operation &op : body) {
      auto cp = dyn_cast<shlo::CompositeOp>(op);
      if (!cp || tspc::servingName(cp.getName()) != "moe_ffn")
        continue;
      int st = opStage[&op];
      StringRef mesh = stageMeshes[st];
      int64_t P = stageTp[st];
      int64_t Ep = stageEp[st];
      int64_t Cp = stageCp[st];
      int64_t Dp = stageDp[st];
      bool isDpAttn = (stageTemplates[st] == "dp_attn");
      int64_t EpEff = isDpAttn ? (Dp * Ep) : Ep;

      auto wt = cast<RankedTensorType>(cp.getOperand(1).getType());
      auto w2t = cast<RankedTensorType>(cp.getOperand(3).getType());
      int64_t E = wt.getDimSize(1), I = w2t.getDimSize(2);
      if (EpEff > 1 && E % EpEff != 0) {
        cp.emitError("tspc-partition: moe_ffn experts (")
            << E << ") not divisible by ep=" << EpEff << (isDpAttn ? " (dp_attn)" : "");
        return signalPassFailure();
      }
      if (P > 1 && I % P != 0) {
        cp.emitError("tspc-partition: moe_ffn intermediate (") << I << ") not divisible by tp=" << P;
        return signalPassFailure();
      }
      moeFfnOps.insert(cp);
      if (Ep > 1 || P > 1 || isDpAttn) {
        ShardSpec w13S;
        w13S.kind = (EpEff > 1 || P > 1) ? ShardSpec::Sharded : ShardSpec::Replicated;
        w13S.mesh = mesh.str();
        w13S.ep = Ep;
        w13S.dp = isDpAttn ? Dp : 1;
        w13S.P = P;
        w13S.epDim = Ep > 1 ? 0 : -1;
        w13S.dpDim = isDpAttn ? 0 : -1;
        w13S.dim = P > 1 ? 1 : -1;
        setSpec(cp.getOperand(2), w13S, true);

        ShardSpec w2S = w13S;
        w2S.dim = P > 1 ? 2 : -1;
        setSpec(cp.getOperand(3), w2S, true);

        ShardSpec outS;
        outS.kind = (Ep > 1 || P > 1) ? ShardSpec::PartialSum : (Dp > 1 ? ShardSpec::Sharded : ShardSpec::Replicated);
        outS.mesh = mesh.str();
        outS.ep = Ep;
        outS.P = P;
        outS.dp = Dp;
        outS.cp = Cp;
        outS.partialEp = Ep > 1;
        outS.partialTp = P > 1;
        outS.dpAttn = isDpAttn;
        outS.dpDim = Dp > 1 ? 0 : -1;
        setSpec(cp.getResult(0), outS, true);

        // If moe_ffn takes a single-use upstream rank-2 projection (latent rdown) or flows linearly through
        // post-norm into a single downstream rank-2 projection (latent rup), mark those projections row-parallel
        // with replicated LHS (sliced inside LowerGeneral::linearCanonical).
        if (P > 1) {
          auto seedLatentRowPar = [&](shlo::DotGeneralOp dg) {
            if (!dg || rowParallelDots.count(dg))
              return;
            auto lContract = dg.getDotDimensionNumbers().getLhsContractingDimensions()[0];
            auto lTy = cast<RankedTensorType>(dg.getLhs().getType());
            if (lTy.getDimSize(lContract) % P != 0)
              return;
            rowParallelDots.insert(dg);
            ShardSpec dOut;
            dOut.kind = ShardSpec::PartialSum;
            dOut.mesh = mesh.str();
            dOut.P = P;
            dOut.ep = Ep;
            dOut.cp = Cp;
            dOut.dp = Dp;
            dOut.partialTp = true;
            setSpec(dg.getResult(), dOut, true);
            ShardSpec dW;
            dW.kind = ShardSpec::Sharded;
            dW.mesh = mesh.str();
            dW.P = P;
            dW.ep = Ep;
            dW.cp = Cp;
            dW.dp = Dp;
            dW.dim = 1;
            setSpec(dg.getRhs(), dW, true);
          };

          bool singleChain = true;
          Value in0 = cp.getOperand(0);
          while (auto cv = in0.getDefiningOp<shlo::ConvertOp>()) {
            if (!in0.hasOneUse()) {
              singleChain = false;
              break;
            }
            in0 = cv.getOperand();
          }
          shlo::DotGeneralOp rdownDot = nullptr;
          if (singleChain && in0.hasOneUse() && isRank2WeightDot(in0.getDefiningOp(), &rdownDot) &&
              opStage.lookup(rdownDot) == st)
            seedLatentRowPar(rdownDot);

          llvm::DenseSet<Value> derived{cp.getResult(0)};
          std::deque<Value> fq{cp.getResult(0)};
          int budget = 48;
          shlo::DotGeneralOp rupDot = nullptr;
          bool ambiguous = false;
          auto isConstOrWeight = [&](Value v) -> bool {
            if (v.getDefiningOp<shlo::ConstantOp>() || hasWeightRole(mainFn, v))
              return true;
            if (auto bc = v.getDefiningOp<shlo::BroadcastInDimOp>())
              return bc.getOperand().getDefiningOp<shlo::ConstantOp>() || hasWeightRole(mainFn, bc.getOperand());
            return false;
          };
          while (!fq.empty() && budget-- > 0 && !ambiguous) {
            Value cur = fq.front();
            fq.pop_front();
            for (Operation *u : cur.getUsers()) {
              if (isa<func::ReturnOp>(u))
                continue;
              shlo::DotGeneralOp dg = nullptr;
              if (isRank2WeightDot(u, &dg)) {
                if (rupDot && rupDot != dg) {
                  ambiguous = true;
                  break;
                }
                rupDot = dg;
                continue;
              }
              if (u->getNumResults() == 1 && !derived.count(u->getResult(0)) &&
                  isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::ReduceOp, shlo::ReshapeOp,
                      shlo::BroadcastInDimOp, shlo::RsqrtOp, shlo::SqrtOp, shlo::ConvertOp>(u)) {
                bool allOk = true;
                for (Value opIn : u->getOperands())
                  if (!derived.count(opIn) && !isConstOrWeight(opIn)) {
                    allOk = false;
                    break;
                  }
                if (allOk) {
                  derived.insert(u->getResult(0));
                  fq.push_back(u->getResult(0));
                }
              }
            }
          }
          if (rupDot && !ambiguous)
            seedLatentRowPar(rupDot);
        }
      }
    }

    // Seed 1: Row-parallel dot_general projections feeding residual spine Adds (unwrap parallel residual & bias add)
    for (Operation *addOp : spineAdds) {
      auto add = cast<shlo::AddOp>(addOp);
      int st = opStage[addOp];
      StringRef mesh = stageMeshes[st];
      int64_t P = stageTp[st];
      SmallVector<std::pair<Value, int>> pending{{add.getLhs(), 0}, {add.getRhs(), 0}};
      while (!pending.empty()) {
        auto [branch, depth] = pending.pop_back_val();
        if (llvm::is_contained(spineInputs, branch) || isa<BlockArgument>(branch))
          continue;
        Operation *def = branch.getDefiningOp();
        if (depth < 4 && isParallelBranchAdd(def)) {
          auto badd = cast<shlo::AddOp>(def);
          pending.push_back({badd.getLhs(), depth + 1});
          pending.push_back({badd.getRhs(), depth + 1});
          continue;
        }
        if (auto badd = dyn_cast_or_null<shlo::AddOp>(def)) {
          auto unwrapBias = [&](Value a, Value b) -> shlo::DotGeneralOp {
            if (auto dg = a.getDefiningOp<shlo::DotGeneralOp>())
              if (auto bc = b.getDefiningOp<shlo::BroadcastInDimOp>())
                if (hasWeightRole(mainFn, bc.getOperand()) || bc.getOperand().getDefiningOp<shlo::ConstantOp>())
                  return dg;
            return nullptr;
          };
          if (auto dg = unwrapBias(badd.getLhs(), badd.getRhs()))
            def = dg;
          else if (auto dg = unwrapBias(badd.getRhs(), badd.getLhs()))
            def = dg;
        }
        if (auto smul = dyn_cast_or_null<shlo::MulOp>(def)) {
          auto unwrapScale = [&](Value a, Value b) -> shlo::DotGeneralOp {
            if (auto dg = a.getDefiningOp<shlo::DotGeneralOp>())
              if (auto bc = b.getDefiningOp<shlo::BroadcastInDimOp>())
                if (hasWeightRole(mainFn, bc.getOperand()) || bc.getOperand().getDefiningOp<shlo::ConstantOp>())
                  return dg;
            return nullptr;
          };
          if (auto dg = unwrapScale(smul.getLhs(), smul.getRhs()))
            def = dg;
          else if (auto dg = unwrapScale(smul.getRhs(), smul.getLhs()))
            def = dg;
        }
        auto dg = dyn_cast_or_null<shlo::DotGeneralOp>(def);
        if (!dg || rowParallelDots.count(dg))
          continue;
        auto dn = dg.getDotDimensionNumbers();
        auto rt = cast<RankedTensorType>(dg.getRhs().getType());
        if (!dn.getLhsBatchingDimensions().empty() || !dn.getRhsBatchingDimensions().empty() ||
            dn.getLhsContractingDimensions().size() != 1 || dn.getRhsContractingDimensions().size() != 1 ||
            rt.getRank() != 2 || dn.getRhsContractingDimensions()[0] != 1)
          continue;
        int64_t lContract = dn.getLhsContractingDimensions()[0];
        auto lt = cast<RankedTensorType>(dg.getLhs().getType());
        if (P > 1 && lt.getDimSize(lContract) % P != 0)
          continue;
        rowParallelDots.insert(dg);
        if (P > 1) {
          ShardSpec part;
          part.kind = ShardSpec::PartialSum;
          part.mesh = mesh.str();
          part.P = P;
          part.partialTp = true;
          setSpec(dg.getResult(), part, true);

          ShardSpec actS;
          actS.kind = ShardSpec::Sharded;
          actS.mesh = mesh.str();
          actS.P = P;
          actS.dim = lContract;
          setSpec(dg.getLhs(), actS);

          ShardSpec wS;
          wS.kind = ShardSpec::Sharded;
          wS.mesh = mesh.str();
          wS.P = P;
          wS.dim = 1;
          setSpec(dg.getRhs(), wS);
        }
      }
    }

    // Seed 5: Structural gated / non-gated MLP & shared-expert down projections
    for (Operation &op : body) {
      auto dg = dyn_cast<shlo::DotGeneralOp>(op);
      if (!dg || rowParallelDots.count(dg))
        continue;
      bool isGated = matchGatedMlpDown(dg);
      bool isNonGated = !isGated && matchNonGatedMlpDown(dg, rowParallelDots);
      if (!isGated && !isNonGated)
        continue;
      int st = opStage[&op];
      StringRef mesh = stageMeshes[st];
      int64_t T = stageTp[st];
      if (T <= 1)
        continue;
      auto dn = dg.getDotDimensionNumbers();
      int64_t lContract = dn.getLhsContractingDimensions()[0];
      auto lt = cast<RankedTensorType>(dg.getLhs().getType());
      if (lt.getDimSize(lContract) % T != 0) {
        if (isGated) {
          dg.emitError("tspc-partition: gated MLP contracting dim (")
              << lt.getDimSize(lContract) << ") not divisible by tp=" << T;
          return signalPassFailure();
        }
        continue;
      }
      rowParallelDots.insert(dg);
      ShardSpec part;
      part.kind = ShardSpec::PartialSum;
      part.mesh = mesh.str();
      part.P = T;
      part.partialTp = true;
      setSpec(dg.getResult(), part, true);

      ShardSpec actS;
      actS.kind = ShardSpec::Sharded;
      actS.mesh = mesh.str();
      actS.P = T;
      actS.dim = lContract;
      setSpec(dg.getLhs(), actS);

      ShardSpec wS;
      wS.kind = ShardSpec::Sharded;
      wS.mesh = mesh.str();
      wS.P = T;
      wS.dim = 1;
      setSpec(dg.getRhs(), wS);
    }

    // Seed 2: Attention composites (paged_attention / paged_attention_masked / kv_write),
    // and Seed 3: four-dimensional recurrent state pools
    for (Operation &op : body) {
      auto cp = dyn_cast<shlo::CompositeOp>(op);
      if (!cp)
        continue;
      int st = opStage[&op];
      StringRef mesh = stageMeshes[st];
      int64_t P = stageTp[st];
      int64_t Ep = stageEp[st];
      int64_t Cp = stageCp[st];
      int64_t Dp = stageDp[st];
      bool isPrefillCp = (stageTemplates[st] == "prefill_cp");
      StringRef name = tspc::servingName(cp.getName());

      if (name == "paged_attention" || name == "paged_attention_masked") {
        auto qt = cast<RankedTensorType>(cp.getOperand(0).getType());
        auto pt = cast<RankedTensorType>(cp.getOperand(1).getType());
        int64_t H = qt.getDimSize(1), D = qt.getDimSize(2), Hkv = pt.getDimSize(1), S = pt.getDimSize(0);
        if (P > 1 && H % P != 0 && (P % H != 0 || (H * D) % P != 0)) {
          cp.emitError("tspc-partition: attention heads (") << H << ") and dim (" << D
                                                             << ") not partitionable across tp=" << P;
          return signalPassFailure();
        }
        if (P > 1 && Hkv % P != 0 && P % Hkv != 0) {
          cp.emitError("tspc-partition: KV heads (") << Hkv << ") not divisible by or dividing tp=" << P;
          return signalPassFailure();
        }
        if (Cp > 1 && ((S + Cp - 1) / Cp) > VL) {
          cp.emitError("tspc-partition: attention KV slots per cp rank (")
              << ((S + Cp - 1) / Cp) << ") exceed VL (" << VL << ") for S=" << S << ", cp=" << Cp;
          return signalPassFailure();
        }
        for (Value poolVal : {cp.getOperand(1), cp.getOperand(2)}) {
          canonicalKvVals.insert(poolVal);
          if (Operation *def = poolVal.getDefiningOp())
            canonicalKvPools.insert(def);
        }
        if (P > 1 || Cp > 1) {
          ShardSpec qS = makeHeadOrRep(mesh, P, 1, H, H);
          qS.cp = Cp;
          qS.dp = Dp;
          qS.ep = Ep;
          setSpec(cp.getOperand(0), qS);

          ShardSpec outS = qS;
          if (isPrefillCp) {
            if (outS.kind == ShardSpec::Replicated)
              outS.kind = ShardSpec::Sharded;
            outS.cpDim = 0;
            outS.prefillCp = true;
          } else if (Cp > 1) {
            outS.partialLse = true;
          }
          setSpec(cp.getResult(0), outS);

          ShardSpec kvS = makeHeadOrRep(mesh, P, 1, Hkv, Hkv);
          kvS.cp = Cp;
          kvS.dp = Dp;
          kvS.ep = Ep;
          if (Cp > 1) {
            if (kvS.kind == ShardSpec::Replicated)
              kvS.kind = ShardSpec::Sharded;
            kvS.cpDim = 0;
            cpKvVals[cp.getOperand(1)] = Cp;
            cpKvVals[cp.getOperand(2)] = Cp;
          }
          setSpec(cp.getOperand(1), kvS);
          setSpec(cp.getOperand(2), kvS);
        }
      } else if (name == "attn_pool_sink" || name == "dual_attn_pool_sink") {
        bool dual = name == "dual_attn_pool_sink";
        auto qt = cast<RankedTensorType>(cp.getOperand(0).getType());
        auto pt = cast<RankedTensorType>(cp.getOperand(1).getType());
        int64_t H = qt.getDimSize(1), D = qt.getDimSize(2), Hkv = pt.getDimSize(1), S1 = pt.getDimSize(0);
        int64_t S2 = dual ? cast<RankedTensorType>(cp.getOperand(3).getType()).getDimSize(0) : 0;
        if (P > 1 && H % P != 0 && (P % H != 0 || (H * D) % P != 0)) {
          cp.emitError("tspc-partition: attention heads (") << H << ") and dim (" << D
                                                             << ") not partitionable across tp=" << P;
          return signalPassFailure();
        }
        if (P > 1 && Hkv % P != 0 && P % Hkv != 0) {
          cp.emitError("tspc-partition: KV heads (") << Hkv << ") not divisible by or dividing tp=" << P;
          return signalPassFailure();
        }
        if (Cp > 1 && (((S1 + Cp - 1) / Cp) > VL || (dual && ((S2 + Cp - 1) / Cp) > VL))) {
          cp.emitError("tspc-partition: attn_pool_sink KV slots per cp rank exceed VL (") << VL << ")";
          return signalPassFailure();
        }
        for (Value poolVal : {cp.getOperand(1), dual ? cp.getOperand(3) : cp.getOperand(2)}) {
          canonicalKvVals.insert(poolVal);
          if (Operation *def = poolVal.getDefiningOp())
            canonicalKvPools.insert(def);
        }
        if (P > 1 || Cp > 1) {
          ShardSpec qS = makeHeadOrRep(mesh, P, 1, H, H);
          qS.cp = Cp;
          qS.dp = Dp;
          qS.ep = Ep;
          setSpec(cp.getOperand(0), qS);

          ShardSpec outS = qS;
          if (isPrefillCp) {
            if (outS.kind == ShardSpec::Replicated)
              outS.kind = ShardSpec::Sharded;
            outS.cpDim = 0;
            outS.prefillCp = true;
          } else if (Cp > 1) {
            outS.partialLse = true;
          }
          setSpec(cp.getResult(0), outS);

          ShardSpec kvS = makeHeadOrRep(mesh, P, 1, Hkv, Hkv);
          kvS.cp = Cp;
          kvS.dp = Dp;
          kvS.ep = Ep;
          if (Cp > 1) {
            if (kvS.kind == ShardSpec::Replicated)
              kvS.kind = ShardSpec::Sharded;
            kvS.cpDim = 0;
            cpKvVals[cp.getOperand(1)] = Cp;
            if (!dual)
              cpKvVals[cp.getOperand(2)] = Cp;
            else
              cpKvVals[cp.getOperand(3)] = Cp;
          }
          setSpec(cp.getOperand(1), kvS);
          if (!dual) {
            setSpec(cp.getOperand(2), kvS);
          } else {
            setSpec(cp.getOperand(3), kvS);
          }
          if (P > 1)
            setSpec(cp.getOperand(dual ? 5 : 4), makeHeadOrRep(mesh, P, 0, H, H));
        }
      } else if (name == "kv_write") {
        auto pt = cast<RankedTensorType>(cp.getOperand(0).getType());
        int64_t Hkv = pt.getDimSize(1);
        canonicalKvPools.insert(cp);
        canonicalKvVals.insert(cp.getOperand(0));
        canonicalKvVals.insert(cp.getResult(0));
        if (P > 1 || Cp > 1) {
          ShardSpec kvS = makeHeadOrRep(mesh, P, 1, Hkv, Hkv);
          kvS.cp = Cp;
          kvS.dp = Dp;
          kvS.ep = Ep;
          if (Cp > 1) {
            if (kvS.kind == ShardSpec::Replicated)
              kvS.kind = ShardSpec::Sharded;
            kvS.cpDim = 0;
            kvS.prefillCp = isPrefillCp;
          }
          setSpec(cp.getOperand(0), kvS);
          if (P > 1)
            setSpec(cp.getOperand(1), makeHeadOrRep(mesh, P, 1, Hkv, Hkv));
          setSpec(cp.getResult(0), kvS);
        }
      } else if (name == "state_read" || name == "state_write") {
        auto pt = cast<RankedTensorType>(cp.getOperand(0).getType());
        if (pt.getRank() == 4 && P > 1) {
          int64_t Hv = pt.getDimSize(1);
          if (Hv % P != 0 && P % Hv != 0) {
            cp.emitError("tspc-partition: state pool dim 1 (") << Hv << ") incompatible with tp=" << P;
            return signalPassFailure();
          }
          ShardSpec pS = makeHeadOrRep(mesh, P, 1, Hv, Hv);
          setSpec(cp.getOperand(0), pS);
          if (name == "state_read") {
            setSpec(cp.getResult(0), pS);
          } else {
            setSpec(cp.getResult(0), pS);
            ShardSpec inS = makeHeadOrRep(mesh, P, 1, Hv, Hv); // write val has shape [1, Hv, Dv, Dk]
            setSpec(cp.getOperand(2), inS);
          }
        }
      }
    }

    // Seed 3b: Contiguous disjoint multi-segment slicing on 1D vector (e.g. recurrent conv output [Q | K | V]).
    for (Operation &op : body) {
      for (Value val : op.getResults()) {
        auto vt = dyn_cast<RankedTensorType>(val.getType());
        if (!vt || vt.getRank() != 1)
          continue;
        int st = opStage[&op];
        int64_t P = stageTp[st];
        if (P <= 1)
          continue;
        SmallVector<shlo::SliceOp> slices;
        for (Operation *u : val.getUsers())
          if (auto sl = dyn_cast<shlo::SliceOp>(u))
            slices.push_back(sl);
        if (slices.size() < 2 || slices.size() > 3)
          continue;
        llvm::sort(slices, [&](shlo::SliceOp a, shlo::SliceOp b) {
          return a.getStartIndices()[0] < b.getStartIndices()[0];
        });
        int64_t cur = 0;
        bool contig = true;
        SmallVector<int64_t, 3> segLens;
        for (shlo::SliceOp sl : slices) {
          int64_t s0 = sl.getStartIndices()[0], s1 = sl.getLimitIndices()[0];
          if (s0 != cur || s1 <= s0) {
            contig = false;
            break;
          }
          segLens.push_back(s1 - s0);
          cur = s1;
        }
        if (!contig || cur != vt.getDimSize(0))
          continue;
        // Extract head count per segment from ReshapeOp users [seg_dim] -> [heads, head_dim]
        SmallVector<int64_t, 3> segHeads, segReps;
        bool okSegs = true;
        for (size_t k = 0; k < slices.size(); ++k) {
          int64_t h = 0;
          for (Operation *u : slices[k].getResult().getUsers())
            if (auto rs = dyn_cast<shlo::ReshapeOp>(u)) {
              auto rt = cast<RankedTensorType>(rs.getType());
              if (rt.getRank() == 2)
                h = rt.getDimSize(0);
            }
          if (h <= 0 || (h % P != 0 && P % h != 0)) {
            okSegs = false;
            break;
          }
          segHeads.push_back(h);
          segReps.push_back(std::max<int64_t>(1, P / h));
        }
        if (!okSegs)
          continue;
        ShardSpec segS;
        segS.kind = ShardSpec::Segmented;
        segS.mesh = stageMeshes[st];
        segS.P = P;
        segS.dim = 0;
        segS.segs = segLens;
        segS.segHeads = segHeads;
        segS.segReps = segReps;
        setSpec(val, segS, true);
        for (size_t k = 0; k < slices.size(); ++k) {
          ShardSpec partS = makeHeadOrRep(stageMeshes[st], P, 0, segLens[k], segHeads[k]);
          setSpec(slices[k].getResult(), partS, true);
        }
      }
    }

    // Seed 4: Vocab-parallel LM head
    if (headDot) {
      int hSt = opStage[headDot];
      StringRef hMesh = stageMeshes[hSt];
      int64_t Ph = stageTp[hSt];
      if (Ph > 1) {
        auto ht = cast<RankedTensorType>(headDot.getType());
        int64_t V = ht.getDimSize(1);
        SmallVector<int64_t> offs(Ph), szs(Ph);
        if (V % Ph == 0 && (V / Ph) % VL == 0) {
          for (int64_t g = 0; g < Ph; ++g) {
            szs[g] = V / Ph;
            offs[g] = g * (V / Ph);
          }
        } else if ((V + VL - 1) / VL >= Ph) {
          int64_t C = (V + VL - 1) / VL;
          int64_t cur = 0;
          for (int64_t g = 0; g < Ph; ++g) {
            int64_t ch = C / Ph + (g < (C % Ph) ? 1 : 0);
            offs[g] = cur;
            szs[g] = std::min(V - cur, ch * VL);
            cur += szs[g];
          }
        } else {
          if (V % Ph != 0) {
            headDot.emitError("tspc-partition: vocab size ") << V << " not divisible by head-chips=" << Ph;
            return signalPassFailure();
          }
          for (int64_t g = 0; g < Ph; ++g) {
            szs[g] = V / Ph;
            offs[g] = g * (V / Ph);
          }
        }
        ShardSpec logS;
        logS.kind = ShardSpec::VocabSplits;
        logS.mesh = hMesh.str();
        logS.P = Ph;
        logS.dim = 1;
        logS.offsets = offs;
        logS.sizes = szs;
        setSpec(headDot.getResult(), logS, true);

        ShardSpec wS = logS;
        wS.dim = 0;
        setSpec(headDot.getRhs(), wS, true);

        if (vocabArgmax) {
          ShardSpec repS;
          repS.kind = ShardSpec::Replicated;
          repS.mesh = hMesh.str();
          repS.P = Ph;
          setSpec(vocabArgmax.getResult(0), repS, true);
        }
      }
    }

    // ------------------------------------------------------------------ 4. Fixed-point propagation
    auto reDim = [](ShardSpec s, int64_t newDim) {
      s.dim = newDim;
      s.partialLse = false;
      return s;
    };

    bool branchMatchFailed = false;
    auto tryMatchBranchConcat = [&](shlo::ConcatenateOp cc, StringRef mesh, int64_t T) -> bool {
      if (T <= 1 || cc.getInputs().size() < 2)
        return false;
      int64_t cdim = cc.getDimension();
      ShardSpec ccResS = specs.lookup(cc.getResult());
      if (ccResS.kind == ShardSpec::Segmented || ccResS.ownerTpRank >= 0 || ccResS.branchConcat)
        return false;
      int64_t K = int64_t(cc.getInputs().size());
      auto outTy = cast<RankedTensorType>(cc.getType());
      if (outTy.getDimSize(cdim) % K != 0)
        return false;
      int64_t perDim = outTy.getDimSize(cdim) / K;
      for (Value inV : cc.getInputs()) {
        auto it = cast<RankedTensorType>(inV.getType());
        if (it.getDimSize(cdim) != perDim)
          return false;
      }

      struct RootSliceRef {
        shlo::SliceOp slice;
        Value root;
        int64_t sDim;
      };
      SmallVector<SmallVector<Operation *>> branchOps(K);
      SmallVector<SmallVector<RootSliceRef>> branchRoots(K);
      llvm::DenseMap<Value, SmallVector<std::pair<int64_t, int64_t>>> rootRanges; // root -> [(k, sDim), ...]
      bool resIsSharded = (ccResS.kind == ShardSpec::Sharded && ccResS.dim == cdim);
      bool anyRootSharded = false;

      for (int64_t k = 0; k < K; ++k) {
        llvm::DenseSet<Operation *> visOps;
        SmallVector<Value> stack{cc.getOperand(k)};
        while (!stack.empty()) {
          Value cur = stack.pop_back_val();
          Operation *def = cur.getDefiningOp();
          if (!def) {
            if (!hasWeightRole(mainFn, cur))
              return false;
            continue;
          }
          if (isa<shlo::ConstantOp>(def))
            continue;
          // Ensure op belongs solely to branches / private chain (check single result)
          if (def->getNumResults() != 1)
            return false;
          if (!visOps.insert(def).second)
            continue;
          if (auto sl = dyn_cast<shlo::SliceOp>(def)) {
            Value src = sl.getOperand();
            auto srcTy = cast<RankedTensorType>(src.getType());
            ArrayRef<int64_t> sts = sl.getStartIndices(), lims = sl.getLimitIndices();
            int64_t matchedDim = -1;
            for (int64_t d = 0; d < srcTy.getRank(); ++d) {
              int64_t full = srcTy.getDimSize(d);
              int64_t step = full / K;
              if (full % K == 0 && (lims[d] - sts[d]) == step && sts[d] == k * step && full > step) {
                llvm::SmallDenseSet<int64_t> covered;
                for (Operation *u : src.getUsers()) {
                  if (auto usl = dyn_cast<shlo::SliceOp>(u)) {
                    ArrayRef<int64_t> usts = usl.getStartIndices(), ulims = usl.getLimitIndices();
                    if (ulims[d] - usts[d] == step && usts[d] % step == 0) {
                      int64_t j = usts[d] / step;
                      if (j >= 0 && j < K)
                        covered.insert(j);
                    }
                  }
                }
                if (int64_t(covered.size()) == K) {
                  matchedDim = d;
                  break;
                }
              }
            }
            if (matchedDim >= 0) {
              ShardSpec srcS = specs.lookup(src);
              if (srcS.kind == ShardSpec::Segmented)
                return false;
              if (srcS.kind == ShardSpec::Sharded && srcS.dim == matchedDim)
                anyRootSharded = true;
              branchOps[k].push_back(sl);
              branchRoots[k].push_back({sl, src, matchedDim});
              rootRanges[src].push_back({k, matchedDim});
              continue;
            }
          }
          bool okOp = isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::MaxOp, shlo::MinOp,
                          shlo::ExpOp, shlo::LogisticOp, shlo::LogOp, shlo::RsqrtOp, shlo::SqrtOp, shlo::TanhOp,
                          shlo::NegOp, shlo::AbsOp, shlo::ConvertOp, shlo::CompareOp, shlo::SelectOp,
                          shlo::BroadcastInDimOp, shlo::ReshapeOp, shlo::ConcatenateOp, shlo::SliceOp>(def);
          if (!okOp) {
            if (isRank2WeightDot(def))
              okOp = true;
          }
          if (!okOp)
            return false;
          branchOps[k].push_back(def);
          for (Value in : def->getOperands())
            stack.push_back(in);
        }
        if (branchRoots[k].empty())
          return false;
        // Verify all users of every private op stay within branchOps[k] or cc itself
        for (Operation *bo : branchOps[k]) {
          for (Operation *u : bo->getResult(0).getUsers()) {
            if (u == cc.getOperation())
              continue;
            if (!visOps.count(u))
              return false;
          }
        }
      }

      if (!resIsSharded && !anyRootSharded)
        return false;
      // Confirm every branch slices a common root tensor consistently across all 0..K-1
      bool hasConsistentRoot = false;
      for (const auto &kv : branchRoots[0]) {
        Value root = kv.root;
        int64_t sDim = kv.sDim;
        bool allHave = true;
        for (int64_t k = 0; k < K; ++k) {
          bool found = llvm::any_of(branchRoots[k],
                                    [&](const RootSliceRef &r) { return r.root == root && r.sDim == sDim; });
          if (!found) {
            allHave = false;
            break;
          }
        }
        if (allHave) {
          hasConsistentRoot = true;
          break;
        }
      }
      if (!hasConsistentRoot)
        return false;

      if (K % T != 0) {
        cc.emitError("tspc-partition: per-head/group branch count (") << K << ") not divisible by tp=" << T;
        branchMatchFailed = true;
        return false;
      }

      // Commit 1/T branch ownership and sharded root/concat specs
      for (int64_t k = 0; k < K; ++k) {
        for (const auto &rr : branchRoots[k]) {
          ownedBranchSlices.insert(rr.slice);
          ShardSpec rS;
          rS.kind = ShardSpec::Sharded;
          rS.mesh = mesh.str();
          rS.P = T;
          rS.dim = rr.sDim;
          setSpec(rr.root, rS);
        }
        int64_t ownerRank = k / (K / T);
        for (Operation *bo : branchOps[k]) {
          ShardSpec oS;
          oS.kind = ShardSpec::Replicated;
          oS.mesh = mesh.str();
          oS.P = T;
          oS.ownerTpRank = ownerRank;
          setSpec(bo->getResult(0), oS, true);
        }
      }
      ShardSpec ccOut;
      ccOut.kind = ShardSpec::Sharded;
      ccOut.mesh = mesh.str();
      ccOut.P = T;
      ccOut.dim = cdim;
      ccOut.branchConcat = true;
      setSpec(cc.getResult(), ccOut, true);
      return true;
    };

    while (!worklist.empty()) {
      Operation *op = worklist.front();
      worklist.pop_front();
      inWork.erase(op);
      int st = opStage[op];
      StringRef mesh = stageMeshes[st];
      int64_t P = stageTp[st];
      if (P <= 1)
        continue;
      if (op->getNumResults() == 1 && specs.lookup(op->getResult(0)).ownerTpRank >= 0)
        continue;

      if (isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::MaxOp, shlo::MinOp, shlo::ExpOp,
              shlo::LogisticOp, shlo::LogOp, shlo::RsqrtOp, shlo::SqrtOp, shlo::TanhOp, shlo::NegOp, shlo::AbsOp,
              shlo::ConvertOp, shlo::CompareOp, shlo::SelectOp>(op)) {
        Value res = op->getResult(0);
        ShardSpec best = specs.lookup(res);
        if (best.kind == ShardSpec::Unset || best.kind == ShardSpec::Replicated) {
          for (Value in : op->getOperands()) {
            ShardSpec s = specs.lookup(in);
            if (s.kind != ShardSpec::Unset && s.kind != ShardSpec::Replicated && s.kind != ShardSpec::PartialSum) {
              best = s;
              break;
            }
          }
        }
        if (best.kind != ShardSpec::Unset && best.kind != ShardSpec::Replicated && best.kind != ShardSpec::PartialSum) {
          best.branchConcat = false;
          best.partialLse = false;
          setSpec(res, best);
          for (Value in : op->getOperands())
            if (!in.getDefiningOp<shlo::ConstantOp>())
              setSpec(in, best);
        }
        continue;
      }

      if (auto bc = dyn_cast<shlo::BroadcastInDimOp>(op)) {
        if (bc.getOperand().getDefiningOp<shlo::ConstantOp>())
          continue;
        auto inTy = cast<RankedTensorType>(bc.getOperand().getType());
        auto outTy = cast<RankedTensorType>(bc.getType());
        ArrayRef<int64_t> bdims = bc.getBroadcastDimensions();
        ShardSpec inS = specs.lookup(bc.getOperand());
        ShardSpec outS = specs.lookup(bc.getResult());

        // Head expansion Hk -> Hv: [Hk, Dk] or [Hk, 1, Dk] -> [Hk, ratio, Dk] -> reshape [Hv, Dk]
        bool hasFlattenUser = false;
        if (outTy.getRank() == 3 && outTy.getDimSize(1) > 1) {
          for (Operation *u : bc.getResult().getUsers())
            if (auto rs = dyn_cast<shlo::ReshapeOp>(u)) {
              auto rt = cast<RankedTensorType>(rs.getType());
              if (rt.getRank() == 2 && rt.getDimSize(0) == outTy.getDimSize(0) * outTy.getDimSize(1) &&
                  rt.getDimSize(1) == outTy.getDimSize(2))
                hasFlattenUser = true;
            }
        }
        bool isRatioExpand = hasFlattenUser &&
                             ((inTy.getRank() == 2 && bdims == ArrayRef<int64_t>{0, 2}) ||
                              (inTy.getRank() == 3 && inTy.getDimSize(1) == 1 &&
                               (bdims == ArrayRef<int64_t>{0, 1, 2} || bdims == ArrayRef<int64_t>{0, 2})));
        if (isRatioExpand && inS.kind == ShardSpec::HeadRep && inS.dim == 0) {
          int64_t Hk = inS.heads, ratio = outTy.getDimSize(1), Hv = Hk * ratio;
          ShardSpec rs;
          rs.kind = ShardSpec::RatioSplit;
          rs.mesh = mesh.str();
          rs.P = P;
          rs.dim = 0;
          rs.heads = Hk;
          rs.rep = inS.rep;
          rs.localDim0 = P <= Hk ? (Hk / P) : 1;
          int64_t localHv = std::max<int64_t>(1, Hv / std::min(P, Hv));
          rs.localDim1 = localHv / rs.localDim0;
          setSpec(bc.getResult(), rs, true);
          continue;
        }

        if (outS.kind != ShardSpec::Unset && outS.kind != ShardSpec::Replicated && outS.dim >= 0) {
          for (size_t id = 0; id < bdims.size(); ++id)
            if (bdims[id] == outS.dim && inTy.getDimSize(id) == outTy.getDimSize(outS.dim))
              setSpec(bc.getOperand(), reDim(outS, int64_t(id)));
        }
        inS = specs.lookup(bc.getOperand());
        if (inS.kind != ShardSpec::Unset && inS.kind != ShardSpec::Replicated && inS.dim >= 0 &&
            inS.dim < int64_t(bdims.size())) {
          int64_t od = bdims[inS.dim];
          if (outTy.getDimSize(od) == inTy.getDimSize(inS.dim))
            setSpec(bc.getResult(), reDim(inS, od));
        }
        continue;
      }

      if (auto rd = dyn_cast<shlo::ReduceOp>(op)) {
        auto inTy = cast<RankedTensorType>(rd.getInputs()[0].getType());
        auto outTy = cast<RankedTensorType>(rd.getResult(0).getType());
        int64_t rdim = rd.getDimensions()[0];
        ShardSpec inS = specs.lookup(rd.getInputs()[0]);
        ShardSpec outS = specs.lookup(rd.getResult(0));
        auto mapOutToIn = [&](int64_t od) { return od >= rdim ? od + 1 : od; };
        auto mapInToOut = [&](int64_t id) -> int64_t {
          if (id == rdim)
            return -1;
          return id > rdim ? id - 1 : id;
        };
        if (inS.kind != ShardSpec::Unset && inS.kind != ShardSpec::Replicated && inS.dim >= 0) {
          int64_t od = mapInToOut(inS.dim);
          if (od >= 0 && od < outTy.getRank())
            setSpec(rd.getResult(0), reDim(inS, od));
        }
        if (outS.kind != ShardSpec::Unset && outS.kind != ShardSpec::Replicated && outS.dim >= 0) {
          int64_t id = mapOutToIn(outS.dim);
          if (id < inTy.getRank())
            setSpec(rd.getInputs()[0], reDim(outS, id));
        }
        continue;
      }

      if (auto sl = dyn_cast<shlo::SliceOp>(op)) {
        auto inTy = cast<RankedTensorType>(sl.getOperand().getType());
        auto outTy = cast<RankedTensorType>(sl.getType());
        ArrayRef<int64_t> starts = sl.getStartIndices(), lims = sl.getLimitIndices();
        ShardSpec inS = specs.lookup(sl.getOperand());
        ShardSpec outS = specs.lookup(sl.getResult());
        if (inS.kind == ShardSpec::Segmented && inS.dim >= 0 && starts[inS.dim] != lims[inS.dim]) {
          int64_t s0 = starts[inS.dim], s1 = lims[inS.dim];
          if (s0 == 0 && s1 == inTy.getDimSize(inS.dim)) {
            setSpec(sl.getResult(), inS);
          } else {
            int64_t off = 0;
            for (size_t k = 0; k < inS.segs.size(); ++k) {
              if (s0 == off && s1 == off + inS.segs[k]) {
                ShardSpec ps = makeHeadOrRep(mesh, P, inS.dim, inS.segs[k], inS.segHeads[k]);
                setSpec(sl.getResult(), ps, true);
                break;
              }
              off += inS.segs[k];
            }
          }
        } else {
          if (inS.kind != ShardSpec::Unset && inS.kind != ShardSpec::Replicated && inS.dim >= 0) {
            if (starts[inS.dim] == 0 && lims[inS.dim] == inTy.getDimSize(inS.dim)) {
              setSpec(sl.getResult(), inS);
            } else {
              SmallVector<Value> fq{sl.getResult()};
              llvm::DenseSet<Operation *> fseen;
              int budget = 32;
              while (!fq.empty() && budget-- > 0) {
                Value cur = fq.pop_back_val();
                for (Operation *u : cur.getUsers()) {
                  if (!fseen.insert(u).second)
                    continue;
                  if (auto cc = dyn_cast<shlo::ConcatenateOp>(u)) {
                    pushOp(cc);
                    continue;
                  }
                  if (u->getNumResults() == 1 &&
                      isa<shlo::ReshapeOp, shlo::SliceOp, shlo::ConvertOp, shlo::DotGeneralOp, shlo::BroadcastInDimOp,
                          shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::MaxOp, shlo::MinOp,
                          shlo::ExpOp, shlo::LogisticOp, shlo::LogOp, shlo::RsqrtOp, shlo::SqrtOp, shlo::TanhOp,
                          shlo::NegOp, shlo::AbsOp, shlo::CompareOp, shlo::SelectOp>(u))
                    fq.push_back(u->getResult(0));
                }
              }
            }
          }
          if (outS.kind != ShardSpec::Unset && outS.kind != ShardSpec::Replicated && outS.dim >= 0 &&
              starts[outS.dim] == 0 && lims[outS.dim] == inTy.getDimSize(outS.dim)) {
            bool slicedWeight = hasWeightRole(mainFn, sl.getOperand()) &&
                                [&] {
                                  for (int64_t d = 0; d < inTy.getRank(); ++d)
                                    if (starts[d] != 0 || lims[d] != outTy.getDimSize(d) + starts[d] ||
                                        lims[d] - starts[d] != inTy.getDimSize(d))
                                      return true;
                                  return false;
                                }();
            if (!slicedWeight)
              setSpec(sl.getOperand(), outS);
          } else if (P > 1 && (inS.kind == ShardSpec::Unset || inS.kind == ShardSpec::Replicated) &&
                     inS.ownerTpRank < 0 && !hasWeightRole(mainFn, sl.getOperand()) &&
                     (inTy.getRank() == 1 || inTy.getRank() == 2)) {
            int64_t sDim = inTy.getRank() - 1;
            if ((outS.kind == ShardSpec::Sharded || outS.kind == ShardSpec::HeadRep) && outS.dim == sDim &&
                (starts[sDim] != 0 || lims[sDim] != inTy.getDimSize(sDim))) {
              SmallVector<shlo::SliceOp> slices;
              bool allSliceUsers = true, rowsFull = true;
              for (Operation *u : sl.getOperand().getUsers()) {
                if (auto uSl = dyn_cast<shlo::SliceOp>(u)) {
                  slices.push_back(uSl);
                  if (inTy.getRank() == 2 &&
                      (uSl.getStartIndices()[0] != 0 || uSl.getLimitIndices()[0] != inTy.getDimSize(0)))
                    rowsFull = false;
                } else {
                  allSliceUsers = false;
                }
              }
              if ((inTy.getRank() == 1 || allSliceUsers) && rowsFull && slices.size() >= 2 && slices.size() <= 3) {
                llvm::sort(slices, [&](shlo::SliceOp a, shlo::SliceOp b) {
                  return a.getStartIndices()[sDim] < b.getStartIndices()[sDim];
                });
                int64_t cur = 0;
                bool contig = true;
                SmallVector<int64_t, 3> segLens, segHeads, segReps;
                for (shlo::SliceOp uSl : slices) {
                  int64_t s0 = uSl.getStartIndices()[sDim], s1 = uSl.getLimitIndices()[sDim];
                  if (s0 != cur || s1 <= s0) {
                    contig = false;
                    break;
                  }
                  int64_t len = s1 - s0;
                  ShardSpec sk = specs.lookup(uSl.getResult());
                  if (sk.dim != sDim || sk.P != P || sk.mesh != mesh) {
                    contig = false;
                    break;
                  }
                  if (sk.kind == ShardSpec::Sharded && len % P == 0) {
                    segHeads.push_back(sk.heads >= P ? sk.heads : P);
                    segReps.push_back(1);
                  } else if (sk.kind == ShardSpec::HeadRep && sk.heads > 0 &&
                             (sk.heads % P == 0 || P % sk.heads == 0)) {
                    segHeads.push_back(sk.heads);
                    segReps.push_back(std::max<int64_t>(1, P / sk.heads));
                  } else {
                    contig = false;
                    break;
                  }
                  segLens.push_back(len);
                  cur = s1;
                }
                if (contig && cur == inTy.getDimSize(sDim)) {
                  ShardSpec segS;
                  segS.kind = ShardSpec::Segmented;
                  segS.mesh = mesh.str();
                  segS.P = P;
                  segS.dim = sDim;
                  segS.segs = segLens;
                  segS.segHeads = segHeads;
                  segS.segReps = segReps;
                  setSpec(sl.getOperand(), segS, true);
                }
              }
            }
          }
        }
        continue;
      }

      if (auto cc = dyn_cast<shlo::ConcatenateOp>(op)) {
        int64_t cdim = cc.getDimension();
        ShardSpec best = specs.lookup(cc.getResult());
        if (best.kind == ShardSpec::Segmented && best.dim == cdim && cc.getInputs().size() == best.segs.size()) {
          bool okSegCat = true;
          for (size_t k = 0; k < best.segs.size(); ++k) {
            auto it = cast<RankedTensorType>(cc.getInputs()[k].getType());
            if (it.getDimSize(cdim) != best.segs[k]) {
              okSegCat = false;
              break;
            }
          }
          if (okSegCat) {
            for (size_t k = 0; k < best.segs.size(); ++k)
              setSpec(cc.getInputs()[k], makeHeadOrRep(mesh, P, cdim, best.segs[k], best.segHeads[k]), true);
            continue;
          }
        }
        if (tryMatchBranchConcat(cc, mesh, P))
          continue;
        if (branchMatchFailed)
          return signalPassFailure();
        if (best.kind == ShardSpec::Unset || best.kind == ShardSpec::Replicated)
          for (Value v : cc.getInputs()) {
            ShardSpec s = specs.lookup(v);
            if (s.kind != ShardSpec::Unset && s.kind != ShardSpec::Replicated) {
              best = s;
              break;
            }
          }
        if (best.kind != ShardSpec::Unset && best.kind != ShardSpec::Replicated && best.dim != cdim) {
          setSpec(cc.getResult(), best);
          for (Value v : cc.getInputs())
            setSpec(v, best);
        }
        continue;
      }

      if (auto rs = dyn_cast<shlo::ReshapeOp>(op)) {
        Shape inS(cast<RankedTensorType>(rs.getOperand().getType()).getShape());
        Shape outS(cast<RankedTensorType>(rs.getType()).getShape());
        ShardSpec ispec = specs.lookup(rs.getOperand());
        ShardSpec ospec = specs.lookup(rs.getResult());

        auto tryMatchDim = [&](ArrayRef<int64_t> a, int64_t da, ArrayRef<int64_t> b) -> int64_t {
          int64_t apref = prodOf(a.take_front(da)), asuf = prodOf(a.drop_front(da + 1));
          for (int64_t db = 0; db < int64_t(b.size()); ++db) {
            if (b[db] == a[da] && prodOf(b.take_front(db)) == apref && prodOf(b.drop_front(db + 1)) == asuf)
              return db;
          }
          return -1;
        };

        if (ispec.kind != ShardSpec::Unset && ispec.kind != ShardSpec::Replicated && ispec.dim >= 0) {
          int64_t db = tryMatchDim(inS, ispec.dim, outS);
          if (db >= 0)
            setSpec(rs.getResult(), reDim(ispec, db));
        }
        if (ospec.kind != ShardSpec::Unset && ospec.kind != ShardSpec::Replicated && ospec.dim >= 0 &&
            !(ospec.kind == ShardSpec::HeadRep && outS[ospec.dim] == 1 && inS.size() < outS.size())) {
          int64_t da = tryMatchDim(outS, ospec.dim, inS);
          if (da >= 0)
            setSpec(rs.getOperand(), reDim(ospec, da));
        }

        ispec = specs.lookup(rs.getOperand());
        ospec = specs.lookup(rs.getResult());

        if (ispec.kind == ShardSpec::RatioSplit && inS.size() == 3 && outS.size() == 2) {
          int64_t Hv = outS[0];
          setSpec(rs.getResult(), makeHeadOrRep(mesh, P, 0, Hv, Hv));
        }

        auto matchSplit = [&](ArrayRef<int64_t> flat, int64_t df, ArrayRef<int64_t> split) -> int64_t {
          int64_t pref = prodOf(flat.take_front(df)), suf = prodOf(flat.drop_front(df + 1));
          for (size_t ds = 0; ds + 1 < split.size(); ++ds) {
            if (split[ds] * split[ds + 1] == flat[df] && prodOf(split.take_front(ds)) == pref &&
                prodOf(split.drop_front(ds + 2)) == suf)
              return int64_t(ds);
          }
          return -1;
        };

        // Case 3a: in is [..., H, D] (`HeadRep` or `Sharded`) -> out is [..., H*D]
        if (ispec.kind != ShardSpec::Unset && ispec.kind != ShardSpec::Replicated && ispec.dim >= 0) {
          int64_t df = -1;
          for (int64_t cand = 0; cand < int64_t(outS.size()); ++cand)
            if (matchSplit(outS, cand, inS) == ispec.dim) {
              df = cand;
              break;
            }
          if (df >= 0) {
            if (ospec.kind == ShardSpec::Unset || ospec.kind == ShardSpec::Replicated) {
              if (outS[df] % P == 0) {
                ShardSpec ns;
                ns.kind = ShardSpec::Sharded;
                ns.mesh = mesh.str();
                ns.P = P;
                ns.dim = df;
                setSpec(rs.getResult(), ns);
              }
            }
          }
        }
        // Case 3b: out is [..., H, D] (`HeadRep` or `Sharded`) <- in is [..., H*D]
        if (ospec.kind != ShardSpec::Unset && ospec.kind != ShardSpec::Replicated && ospec.dim >= 0) {
          for (int64_t df = 0; df < int64_t(inS.size()); ++df) {
            if (matchSplit(inS, df, outS) == ospec.dim) {
              if (ospec.kind == ShardSpec::HeadRep) {
                ShardSpec ns = makeHeadOrRep(mesh, P, df, inS[df], ospec.heads);
                setSpec(rs.getOperand(), ns, true);
              } else if (ospec.kind == ShardSpec::Sharded) {
                ShardSpec ns = reDim(ospec, df);
                setSpec(rs.getOperand(), ns);
              }
              break;
            }
          }
        }
        // Case 3c: out is [..., H*D] (`Sharded` or `HeadRep`) -> in is [..., H, D]
        if (ospec.kind != ShardSpec::Unset && ospec.kind != ShardSpec::Replicated && ospec.dim >= 0) {
          int64_t ds = matchSplit(outS, ospec.dim, inS);
          if (ds >= 0) {
            if (ispec.kind == ShardSpec::Unset || ispec.kind == ShardSpec::Replicated)
              setSpec(rs.getOperand(), makeHeadOrRep(mesh, P, ds, inS[ds], inS[ds]));
          }
        }
        continue;
      }

      if (auto dg = dyn_cast<shlo::DotGeneralOp>(op)) {
        auto dn = dg.getDotDimensionNumbers();
        auto rt = cast<RankedTensorType>(dg.getRhs().getType());
        auto ot = cast<RankedTensorType>(dg.getType());
        if (!dn.getLhsBatchingDimensions().empty() && dn.getLhsBatchingDimensions()[0] == 0 &&
            dn.getRhsBatchingDimensions().size() == 1 && dn.getRhsBatchingDimensions()[0] == 0) {
          ShardSpec best = specs.lookup(dg.getResult());
          for (Value v : {dg.getLhs(), dg.getRhs()}) {
            ShardSpec s = specs.lookup(v);
            if (s.kind != ShardSpec::Unset && s.kind != ShardSpec::Replicated) {
              best = s;
              break;
            }
          }
          if (best.kind != ShardSpec::Unset && best.kind != ShardSpec::Replicated && best.dim == 0) {
            setSpec(dg.getLhs(), best);
            setSpec(dg.getRhs(), best);
            setSpec(dg.getResult(), best);
          }
          continue;
        }
        if (dn.getLhsBatchingDimensions().empty() && dn.getRhsBatchingDimensions().empty() && rt.getRank() == 2 &&
            dn.getRhsContractingDimensions()[0] == 1) {
          int64_t lContract = dn.getLhsContractingDimensions()[0];
          int64_t oFree = ot.getRank() - 1;
          ShardSpec lhsS = specs.lookup(dg.getLhs());
          ShardSpec outS = specs.lookup(dg.getResult());
          if (lhsS.kind == ShardSpec::Sharded && lhsS.dim == lContract && dg != headDot &&
              hasWeightRole(mainFn, dg.getRhs())) {
            rowParallelDots.insert(dg);
            ShardSpec part;
            part.kind = ShardSpec::PartialSum;
            part.mesh = mesh.str();
            part.P = P;
            part.partialTp = true;
            setSpec(dg.getResult(), part, true);

            ShardSpec wS;
            wS.kind = ShardSpec::Sharded;
            wS.mesh = mesh.str();
            wS.P = P;
            wS.dim = 1;
            setSpec(dg.getRhs(), wS, true);
            continue;
          }
          if (outS.kind != ShardSpec::Unset && outS.kind != ShardSpec::Replicated &&
              outS.kind != ShardSpec::PartialSum && outS.dim == oFree) {
            setSpec(dg.getRhs(), reDim(outS, 0), true);
          }
          ShardSpec wS = specs.lookup(dg.getRhs());
          if (wS.kind != ShardSpec::Unset && wS.kind != ShardSpec::Replicated && wS.dim == 0 &&
              specs.lookup(dg.getResult()).kind != ShardSpec::PartialSum) {
            setSpec(dg.getResult(), reDim(wS, oFree));
          }
        }
        continue;
      }

      if (auto cp = dyn_cast<shlo::CompositeOp>(op)) {
        StringRef name = tspc::servingName(cp.getName());
        if (name == "rope" || name == "rope_partial" || name == "rope_interleaved") {
          ShardSpec s = specs.lookup(cp.getOperand(0));
          if (s.kind == ShardSpec::Unset || s.kind == ShardSpec::Replicated)
            s = specs.lookup(cp.getResult(0));
          if (s.kind != ShardSpec::Unset && s.kind != ShardSpec::Replicated) {
            setSpec(cp.getOperand(0), s);
            setSpec(cp.getOperand(1), s);
            setSpec(cp.getOperand(2), s);
            setSpec(cp.getResult(0), s);
          }
        } else if (name == "state_read") {
          ShardSpec s = specs.lookup(cp.getResult(0));
          if (s.kind == ShardSpec::Unset || s.kind == ShardSpec::Replicated)
            s = specs.lookup(cp.getOperand(0));
          if (s.kind != ShardSpec::Unset && s.kind != ShardSpec::Replicated) {
            setSpec(cp.getOperand(0), s);
            setSpec(cp.getResult(0), s);
          }
        } else if (name == "state_write") {
          ShardSpec s = specs.lookup(cp.getOperand(2));
          if (s.kind == ShardSpec::Unset || s.kind == ShardSpec::Replicated)
            s = specs.lookup(cp.getOperand(0));
          if (s.kind != ShardSpec::Unset && s.kind != ShardSpec::Replicated) {
            setSpec(cp.getOperand(0), s);
            setSpec(cp.getOperand(2), s);
            setSpec(cp.getResult(0), s);
          }
        } else if (isQuantizedProjection(name)) {
          int64_t lane = cast<RankedTensorType>(cp.getResult(0).getType()).getRank() - 1;
          ShardSpec s = specs.lookup(cp.getResult(0));
          if (s.kind != ShardSpec::Unset && s.kind != ShardSpec::Replicated && s.kind != ShardSpec::PartialSum &&
              s.dim == lane) {
            setSpec(cp.getOperand(1), reDim(s, 0), true);
            setSpec(cp.getOperand(2), reDim(s, 1), true);
          }
        } else if (name == "kv_write") {
          ShardSpec s = specs.lookup(cp.getOperand(1));
          if (s.kind != ShardSpec::Unset && s.kind != ShardSpec::Replicated) {
            setSpec(cp.getOperand(0), s);
            setSpec(cp.getResult(0), s);
          }
        }
      }
    }

    // A quantized projection whose result every chip needs still has the rows of its weight split; the lowering gathers
    // the result. (The input cannot be split: its scale and the order of its groups cover the whole row.)
    for (Operation &op : body) {
      auto cp = dyn_cast<shlo::CompositeOp>(op);
      if (!cp || !isQuantizedProjection(tspc::servingName(cp.getName())))
        continue;
      int64_t P = stageTp[opStage[&op]];
      Value weight = cp.getOperand(1), scales = cp.getOperand(2);
      ShardSpec s = specs.lookup(cp.getResult(0));
      if (P <= 1 || (s.kind != ShardSpec::Unset && s.kind != ShardSpec::Replicated) || s.ownerTpRank >= 0 ||
          cast<RankedTensorType>(weight.getType()).getDimSize(0) % P != 0 || !hasWeightRole(mainFn, weight) ||
          !hasWeightRole(mainFn, scales) || !weight.hasOneUse() || !scales.hasOneUse())
        continue;
      ShardSpec rows;
      rows.kind = ShardSpec::Sharded;
      rows.mesh = stageMeshes[opStage[&op]];
      rows.P = P;
      rows.dim = 0;
      specs[weight] = rows;
      specs[scales] = reDim(rows, 1);
    }

    // Guard against unhandled partial-dim slices on sharded tensors (e.g. non-branch per-head slicing).
    for (Operation &op : body) {
      auto sl = dyn_cast<shlo::SliceOp>(op);
      if (!sl || ownedBranchSlices.count(sl))
        continue;
      int st = opStage[&op];
      if (stageTp[st] <= 1)
        continue;
      ShardSpec inS = specs.lookup(sl.getOperand());
      if ((inS.kind == ShardSpec::Sharded || inS.kind == ShardSpec::HeadRep) && inS.dim >= 0) {
        auto inTy = cast<RankedTensorType>(sl.getOperand().getType());
        if (sl.getStartIndices()[inS.dim] != 0 || sl.getLimitIndices()[inS.dim] != inTy.getDimSize(inS.dim)) {
          sl.emitError("tspc-partition: unhandled partial slice along sharded dim ") << inS.dim;
          return signalPassFailure();
        }
      }
    }

    // Propagate canonical_kv across all KV pool chains (any Hkv >= 1)
    for (Operation *op : canonicalKvPools)
      for (Value v : op->getOperands())
        if (isStateArg(mainFn, v) || v.getDefiningOp<shlo::CompositeOp>())
          canonicalKvVals.insert(v);
    for (Operation &op : body)
      if (auto cp = dyn_cast<shlo::CompositeOp>(op); cp && tspc::servingName(cp.getName()) == "kv_write")
        if (canonicalKvVals.count(cp.getOperand(0)) || canonicalKvVals.count(cp.getResult(0))) {
          canonicalKvPools.insert(cp);
          canonicalKvVals.insert(cp.getOperand(0));
          canonicalKvVals.insert(cp.getResult(0));
        }

    // Propagate cp KV-pool sharding across connected kv_write -> attention chains
    for (int pass = 0; pass < 4 && !cpKvVals.empty(); ++pass) {
      for (Operation &op : body) {
        auto cpOp = dyn_cast<shlo::CompositeOp>(op);
        if (!cpOp || tspc::servingName(cpOp.getName()) != "kv_write")
          continue;
        int64_t Cp = 0;
        if (auto it = cpKvVals.find(cpOp.getResult(0)); it != cpKvVals.end())
          Cp = it->second;
        else if (auto it = cpKvVals.find(cpOp.getOperand(0)); it != cpKvVals.end())
          Cp = it->second;
        if (Cp > 1) {
          cpKvVals[cpOp.getOperand(0)] = Cp;
          cpKvVals[cpOp.getResult(0)] = Cp;
        }
      }
    }
    for (auto &[val, Cp] : cpKvVals) {
      int st = stageOfVal(val);
      ShardSpec &s = specs[val];
      if (s.kind == ShardSpec::Unset || s.kind == ShardSpec::Replicated)
        s.kind = ShardSpec::Sharded;
      if (s.mesh.empty())
        s.mesh = stageMeshes[st];
      if (s.P <= 1)
        s.P = stageTp[st];
      s.ep = stageEp[st];
      s.dp = stageDp[st];
      s.cp = Cp;
      s.cpDim = 0;
    }

    // Phase B: Orthogonal row-dim sharding (dp > 1 and prefill_cp) + per-rank state pools
    llvm::DenseSet<Value> rowShardedVals;
    llvm::DenseMap<Value, int64_t> ownerRowRank;
    llvm::DenseMap<Value, int64_t> dpStatePoolVals;

    auto markRowDim0 = [&](Value v, int64_t st) {
      int64_t Cp = stageCp[st], Dp = stageDp[st];
      bool isPrefillCp = (stageTemplates[st] == "prefill_cp");
      ShardSpec &s = specs[v];
      if (s.mesh.empty())
        s.mesh = stageMeshes[st];
      if (s.P <= 1)
        s.P = stageTp[st];
      s.ep = stageEp[st];
      s.dp = Dp;
      s.cp = Cp;
      if (isPrefillCp) {
        if (s.kind == ShardSpec::Unset || s.kind == ShardSpec::Replicated)
          s.kind = ShardSpec::Sharded;
        s.cpDim = 0;
        s.prefillCp = true;
      } else if (Dp > 1) {
        if (s.kind == ShardSpec::Unset || s.kind == ShardSpec::Replicated)
          s.kind = ShardSpec::Sharded;
        s.dpDim = 0;
      }
      rowShardedVals.insert(v);
    };

    auto stageRowPar = [&](int st) -> int64_t {
      return stageTemplates[st] == "prefill_cp" ? stageCp[st] : stageDp[st];
    };

    for (BlockArgument ba : mainFn.getArguments()) {
      auto role = tspc::servingArgAttr(mainFn, ba.getArgNumber(), "role");
      if (!role || role.getValue() != "runtime")
        continue;
      auto rt = dyn_cast<RankedTensorType>(ba.getType());
      if (!rt || rt.getRank() < 1 || rt.getDimSize(0) != Rrows)
        continue;
      rowShardedVals.insert(ba);
      int firstSt = stageOfVal(ba);
      if (stageRowPar(firstSt) > 1) {
        bool sameMesh = true;
        for (Operation *u : ba.getUsers())
          if (!isa<func::ReturnOp>(u) && stageMeshes[opStage[u]] != stageMeshes[firstSt]) {
            sameMesh = false;
            break;
          }
        if (sameMesh)
          markRowDim0(ba, firstSt);
      }
    }

    for (Operation &op : body) {
      if (isa<func::ReturnOp>(op))
        continue;
      int st = opStage[&op];
      int64_t Dp = stageDp[st], Cp = stageCp[st];
      bool isPrefillCp = (stageTemplates[st] == "prefill_cp");
      bool isDpAttn = (stageTemplates[st] == "dp_attn");
      int64_t rowPar = isPrefillCp ? Cp : Dp;
      if (rowPar <= 1)
        continue;

      auto propagateOwnerRank = [&](Value v, int64_t rk, Operation *ownerOp = nullptr) {
        ownerRowRank[v] = rk;
        if (ownerOp)
          opOwnerDpRank[ownerOp] = rk;
        ShardSpec &s = specs[v];
        if (s.kind == ShardSpec::Unset)
          s.kind = ShardSpec::Replicated;
        if (s.mesh.empty())
          s.mesh = stageMeshes[st];
        if (s.P <= 1)
          s.P = stageTp[st];
        s.ep = stageEp[st];
        s.dp = Dp;
        s.cp = Cp;
        s.ownerDpRank = rk;
        if (isPrefillCp) {
          s.prefillCp = true;
          if (s.cpDim == 0)
            s.cpDim = -1;
        } else if (s.dpDim == 0) {
          s.dpDim = -1;
        }
      };

      if (auto sl = dyn_cast<shlo::SliceOp>(op)) {
        Value in = sl.getOperand();
        auto inTy = cast<RankedTensorType>(in.getType());
        auto outTy = cast<RankedTensorType>(sl.getType());
        ArrayRef<int64_t> sts = sl.getStartIndices(), lims = sl.getLimitIndices();
        if (auto it = ownerRowRank.find(in); it != ownerRowRank.end()) {
          propagateOwnerRank(sl.getResult(), it->second, &op);
        } else if (rowShardedVals.count(in) && !isStateArg(mainFn, in)) {
          if (sts[0] == 0 && lims[0] == inTy.getDimSize(0)) {
            markRowDim0(sl.getResult(), st);
          } else if (inTy.getDimSize(0) == Rrows && (lims[0] - sts[0]) == 1) {
            int64_t rk = sts[0] / (Rrows / rowPar);
            propagateOwnerRank(sl.getResult(), rk, &op);
          } else if (inTy.getDimSize(0) % rowPar == 0 && (lims[0] - sts[0]) == outTy.getDimSize(0) &&
                     outTy.getDimSize(0) == Rrows) {
            markRowDim0(sl.getResult(), st);
          }
        }
      } else if (auto cc = dyn_cast<shlo::ConcatenateOp>(op)) {
        int64_t cdim = cc.getDimension();
        auto outTy = cast<RankedTensorType>(cc.getType());
        int64_t rk = -1;
        bool anyOwner = false, mixedOwner = false, anyRowSharded = false;
        for (Value v : cc.getInputs()) {
          if (auto it = ownerRowRank.find(v); it != ownerRowRank.end()) {
            if (!anyOwner) {
              rk = it->second;
              anyOwner = true;
            } else if (rk != it->second) {
              mixedOwner = true;
            }
          }
          if (rowShardedVals.count(v))
            anyRowSharded = true;
        }
        if (cdim == 0 && anyOwner && (mixedOwner || outTy.getDimSize(0) == Rrows)) {
          markRowDim0(cc.getResult(), st);
        } else if (anyOwner && !mixedOwner) {
          propagateOwnerRank(cc.getResult(), rk, &op);
        } else if (anyRowSharded) {
          markRowDim0(cc.getResult(), st);
        }
      } else if (auto cpOp = dyn_cast<shlo::CompositeOp>(op)) {
        StringRef cname = tspc::servingName(cpOp.getName());
        if (cname == "read_rows") {
          if (auto it = ownerRowRank.find(cpOp.getOperand(1)); it != ownerRowRank.end())
            propagateOwnerRank(cpOp.getResult(0), it->second, &op);
          else if (rowShardedVals.count(cpOp.getOperand(1)))
            markRowDim0(cpOp.getResult(0), st);
        } else if (cname == "state_read") {
          if (auto it = ownerRowRank.find(cpOp.getOperand(1)); it != ownerRowRank.end()) {
            dpStatePoolVals[cpOp.getOperand(0)] = Dp;
            propagateOwnerRank(cpOp.getResult(0), it->second, &op);
          }
        } else if (cname == "state_write") {
          if (auto it = ownerRowRank.find(cpOp.getOperand(1)); it != ownerRowRank.end()) {
            dpStatePoolVals[cpOp.getOperand(0)] = Dp;
            dpStatePoolVals[cpOp.getResult(0)] = Dp;
            opOwnerDpRank[&op] = it->second;
          }
        } else if (cname == "kv_write") {
          if (rowShardedVals.count(cpOp.getOperand(1)) && !isPrefillCp) {
            dpStatePoolVals[cpOp.getOperand(0)] = Dp;
            dpStatePoolVals[cpOp.getResult(0)] = Dp;
          }
        } else if (cname == "moe_ffn") {
          if (rowShardedVals.count(cpOp.getOperand(0))) {
            markRowDim0(cpOp.getResult(0), st);
            if (isDpAttn)
              specs[cpOp.getResult(0)].dpAttn = true;
          }
        } else if (cname == "paged_attention" || cname == "paged_attention_masked" ||
                   cname == "attn_pool_sink" || cname == "dual_attn_pool_sink") {
          if (rowShardedVals.count(cpOp.getOperand(0)) || isPrefillCp) {
            markRowDim0(cpOp.getResult(0), st);
            if (!isPrefillCp && Cp > 1)
              specs[cpOp.getResult(0)].partialLse = true;
          }
          if (!isPrefillCp && Dp > 1) {
            dpStatePoolVals[cpOp.getOperand(1)] = Dp;
            if (cname != "dual_attn_pool_sink")
              dpStatePoolVals[cpOp.getOperand(2)] = Dp;
            else
              dpStatePoolVals[cpOp.getOperand(3)] = Dp;
          }
        } else if (cname == "rope" || cname == "rope_partial" ||
                   cname == "rope_interleaved" || cname == "topk_mask" || isQuantizedProjection(cname) ||
                   cname == "vocab_argmax") {
          if (auto it = ownerRowRank.find(cpOp.getOperand(0)); it != ownerRowRank.end()) {
            propagateOwnerRank(cpOp.getResult(0), it->second, &op);
          } else if (rowShardedVals.count(cpOp.getOperand(0))) {
            markRowDim0(cpOp.getResult(0), st);
          }
        }
      } else if (auto dg = dyn_cast<shlo::DotGeneralOp>(op)) {
        if (auto it = ownerRowRank.find(dg.getLhs()); it != ownerRowRank.end()) {
          propagateOwnerRank(dg.getResult(), it->second, &op);
        } else if (rowShardedVals.count(dg.getLhs())) {
          auto dn = dg.getDotDimensionNumbers();
          if (!llvm::is_contained(dn.getLhsContractingDimensions(), 0))
            markRowDim0(dg.getResult(), st);
        }
      } else if (auto rs = dyn_cast<shlo::ReshapeOp>(op)) {
        auto outTy = cast<RankedTensorType>(rs.getType());
        if (auto it = ownerRowRank.find(rs.getOperand()); it != ownerRowRank.end()) {
          propagateOwnerRank(rs.getResult(), it->second, &op);
        } else if (rowShardedVals.count(rs.getOperand()) && outTy.getRank() >= 1 &&
                   outTy.getDimSize(0) >= rowPar && outTy.getDimSize(0) % rowPar == 0) {
          markRowDim0(rs.getResult(), st);
        }
      } else if (auto bc = dyn_cast<shlo::BroadcastInDimOp>(op)) {
        auto outTy = cast<RankedTensorType>(bc.getType());
        auto inTy = cast<RankedTensorType>(bc.getOperand().getType());
        ArrayRef<int64_t> bdims = bc.getBroadcastDimensions();
        if (auto it = ownerRowRank.find(bc.getOperand()); it != ownerRowRank.end()) {
          propagateOwnerRank(bc.getResult(), it->second, &op);
        } else if (rowShardedVals.count(bc.getOperand()) && !bdims.empty() && bdims[0] == 0 &&
                   outTy.getDimSize(0) == inTy.getDimSize(0)) {
          markRowDim0(bc.getResult(), st);
        }
      } else if (auto rd = dyn_cast<shlo::ReduceOp>(op)) {
        if (auto it = ownerRowRank.find(rd.getInputs()[0]); it != ownerRowRank.end()) {
          propagateOwnerRank(rd.getResult(0), it->second, &op);
        } else if (rowShardedVals.count(rd.getInputs()[0]) && rd.getDimensions()[0] != 0) {
          markRowDim0(rd.getResult(0), st);
        }
      } else if (op.getNumResults() == 1) {
        Value res = op.getResult(0);
        auto outTy = dyn_cast<RankedTensorType>(res.getType());
        int64_t rk = -1;
        bool anyOwner = false, anyRowSharded = false;
        for (Value in : op.getOperands()) {
          if (auto it = ownerRowRank.find(in); it != ownerRowRank.end()) {
            rk = it->second;
            anyOwner = true;
          }
          if (rowShardedVals.count(in))
            anyRowSharded = true;
        }
        if (anyOwner) {
          propagateOwnerRank(res, rk, &op);
        } else if (anyRowSharded && outTy && outTy.getRank() >= 1 && outTy.getDimSize(0) >= rowPar &&
                   outTy.getDimSize(0) % rowPar == 0) {
          markRowDim0(res, st);
        }
      }
    }

    // Backward DP/prefill-CP pass for newly-broadcast operands (e.g. 1D weight/bias broadcast to [R, H])
    for (int pass = 0; pass < 4; ++pass) {
      bool changedBwd = false;
      for (auto it = body.rbegin(); it != body.rend(); ++it) {
        Operation &op = *it;
        if (isa<func::ReturnOp>(op))
          continue;
        int st = opStage[&op];
        if (stageRowPar(st) <= 1 || op.getNumResults() != 1)
          continue;
        if (!isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::DivOp, shlo::MaxOp, shlo::MinOp,
                 shlo::CompareOp, shlo::SelectOp>(op))
          continue;
        Value res = op.getResult(0);
        if (!rowShardedVals.count(res) || ownerRowRank.count(res))
          continue;
        for (Value in : op.getOperands()) {
          if (rowShardedVals.count(in) || ownerRowRank.count(in))
            continue;
          if (auto bc = in.getDefiningOp<shlo::BroadcastInDimOp>()) {
            if (opStage[bc] != st)
              continue;
            auto outTy = dyn_cast<RankedTensorType>(bc.getType());
            if (!outTy || outTy.getRank() < 1 || outTy.getDimSize(0) != Rrows)
              continue;
            if (llvm::is_contained(bc.getBroadcastDimensions(), int64_t(0)))
              continue;
            bool allUsersRowSharded = true;
            for (Operation *u : bc.getResult().getUsers()) {
              if (isa<func::ReturnOp>(u) || opStage[u] != st || u->getNumResults() != 1 ||
                  !rowShardedVals.count(u->getResult(0)) || ownerRowRank.count(u->getResult(0))) {
                allUsersRowSharded = false;
                break;
              }
            }
            if (allUsersRowSharded) {
              markRowDim0(bc.getResult(), st);
              changedBwd = true;
            }
          }
        }
      }
      if (!changedBwd)
        break;
    }

    // Propagate dp pool ownership across connected state_read / state_write / kv_write chains
    for (int pass = 0; pass < 4 && !dpStatePoolVals.empty(); ++pass) {
      for (Operation &op : body) {
        auto cpOp = dyn_cast<shlo::CompositeOp>(op);
        if (!cpOp)
          continue;
        StringRef cname = tspc::servingName(cpOp.getName());
        if (cname != "state_write" && cname != "kv_write")
          continue;
        int64_t Dp = 0;
        if (auto it = dpStatePoolVals.find(cpOp.getResult(0)); it != dpStatePoolVals.end())
          Dp = it->second;
        else if (auto it = dpStatePoolVals.find(cpOp.getOperand(0)); it != dpStatePoolVals.end())
          Dp = it->second;
        if (Dp > 1) {
          dpStatePoolVals[cpOp.getOperand(0)] = Dp;
          dpStatePoolVals[cpOp.getResult(0)] = Dp;
        }
      }
    }
    for (auto &[val, Dp] : dpStatePoolVals) {
      int st = stageOfVal(val);
      ShardSpec &s = specs[val];
      if (s.kind == ShardSpec::Unset)
        s.kind = ShardSpec::Replicated;
      if (s.mesh.empty())
        s.mesh = stageMeshes[st];
      if (s.P <= 1)
        s.P = stageTp[st];
      s.ep = stageEp[st];
      s.cp = stageCp[st];
      s.dp = Dp;
    }

    // Clear specs on stage-shared runtime BlockArguments used across heterogeneous meshes
    // (e.g. rope_cos_q used by stages with different TP degrees); LowerGeneral reads op's own sharding.
    for (BlockArgument ba : mainFn.getArguments()) {
      auto role = tspc::servingArgAttr(mainFn, ba.getArgNumber(), "role");
      if (!role || role.getValue() != "runtime")
        continue;
      std::string firstMesh;
      bool diffMesh = false;
      for (Operation *u : ba.getUsers()) {
        if (isa<func::ReturnOp>(u))
          continue;
        std::string m = stageMeshes[opStage[u]];
        if (firstMesh.empty())
          firstMesh = m;
        else if (m != firstMesh) {
          diffMesh = true;
          break;
        }
      }
      if (diffMesh)
        specs.erase(ba);
    }

    // ------------------------------------------------------------------ 6. Serialize tsp_part.* attrs
    OpBuilder b(module.getContext());

    auto buildShardingAttr = [&](Type ty, const ShardSpec &s, StringRef defaultMesh, int64_t defaultP) -> DictionaryAttr {
      auto rt = dyn_cast<RankedTensorType>(ty);
      int64_t rank = rt ? rt.getRank() : 0;
      StringRef mesh = s.mesh.empty() ? defaultMesh : StringRef(s.mesh);
      SmallVector<Attribute> dims;
      bool canShardTp = (s.kind == ShardSpec::Sharded || s.kind == ShardSpec::HeadRep ||
                         s.kind == ShardSpec::Segmented || s.kind == ShardSpec::VocabSplits ||
                         s.kind == ShardSpec::RatioSplit);
      bool canShardOrtho = (canShardTp || s.kind == ShardSpec::PartialSum || s.kind == ShardSpec::Replicated);
      for (int64_t d = 0; d < rank; ++d) {
        SmallVector<Attribute> ax;
        if (canShardOrtho && s.dp > 1 && s.dpDim == d)
          ax.push_back(b.getStringAttr("dp"));
        if (canShardTp && s.ep > 1 && s.epDim == d)
          ax.push_back(b.getStringAttr("ep"));
        if (canShardOrtho && s.cp > 1 && s.cpDim == d && !s.partialLse)
          ax.push_back(b.getStringAttr("cp"));
        if (canShardTp && s.P > 1 && s.dim == d)
          ax.push_back(b.getStringAttr("tp"));
        NamedAttribute df[] = {b.getNamedAttr("axes", b.getArrayAttr(ax)), b.getNamedAttr("open", b.getBoolAttr(false))};
        dims.push_back(b.getDictionaryAttr(df));
      }
      SmallVector<NamedAttribute> fields;
      fields.push_back(b.getNamedAttr("mesh", FlatSymbolRefAttr::get(b.getContext(), mesh)));
      fields.push_back(b.getNamedAttr("dims", b.getArrayAttr(dims)));
      SmallVector<Attribute> partials;
      if (s.kind == ShardSpec::PartialSum) {
        if (s.partialEp && s.ep > 1) {
          NamedAttribute pf[] = {b.getNamedAttr("axis", b.getStringAttr("ep")),
                                 b.getNamedAttr("kind", b.getStringAttr("sum"))};
          partials.push_back(b.getDictionaryAttr(pf));
        }
        if ((s.partialTp || !s.partialEp) && s.P > 1) {
          NamedAttribute pf[] = {b.getNamedAttr("axis", b.getStringAttr("tp")),
                                 b.getNamedAttr("kind", b.getStringAttr("sum"))};
          partials.push_back(b.getDictionaryAttr(pf));
        }
      }
      if (s.partialLse && s.cp > 1) {
        NamedAttribute pf[] = {b.getNamedAttr("axis", b.getStringAttr("cp")),
                               b.getNamedAttr("kind", b.getStringAttr("lse"))};
        partials.push_back(b.getDictionaryAttr(pf));
      }
      if (!partials.empty())
        fields.push_back(b.getNamedAttr("partial", b.getArrayAttr(partials)));
      (void)defaultP;
      return b.getDictionaryAttr(fields);
    };

    auto buildLineageAttr = [&](const ShardSpec &s, bool isRowPar, bool isCanonKv, bool isMoeFfn,
                                int64_t ownerDpOverride = -1) -> DictionaryAttr {
      SmallVector<NamedAttribute> fields;
      if (s.kind == ShardSpec::HeadRep) {
        fields.push_back(b.getNamedAttr("kind", b.getStringAttr("head_rep")));
        fields.push_back(b.getNamedAttr("dim", b.getI64IntegerAttr(s.dim)));
        fields.push_back(b.getNamedAttr("heads", b.getI64IntegerAttr(s.heads)));
        fields.push_back(b.getNamedAttr("rep", b.getI64IntegerAttr(s.rep)));
      } else if (s.kind == ShardSpec::Segmented) {
        fields.push_back(b.getNamedAttr("kind", b.getStringAttr("segmented")));
        fields.push_back(b.getNamedAttr("dim", b.getI64IntegerAttr(s.dim)));
        fields.push_back(b.getNamedAttr("segs", b.getDenseI64ArrayAttr(s.segs)));
        fields.push_back(b.getNamedAttr("seg_heads", b.getDenseI64ArrayAttr(s.segHeads)));
        fields.push_back(b.getNamedAttr("seg_reps", b.getDenseI64ArrayAttr(s.segReps)));
      } else if (s.kind == ShardSpec::VocabSplits) {
        fields.push_back(b.getNamedAttr("kind", b.getStringAttr("vocab_splits")));
        fields.push_back(b.getNamedAttr("dim", b.getI64IntegerAttr(s.dim)));
        fields.push_back(b.getNamedAttr("offsets", b.getDenseI64ArrayAttr(s.offsets)));
        fields.push_back(b.getNamedAttr("sizes", b.getDenseI64ArrayAttr(s.sizes)));
      } else if (s.kind == ShardSpec::RatioSplit) {
        fields.push_back(b.getNamedAttr("kind", b.getStringAttr("ratio_split")));
        fields.push_back(b.getNamedAttr("heads", b.getI64IntegerAttr(s.heads)));
        fields.push_back(b.getNamedAttr("rep", b.getI64IntegerAttr(s.rep)));
        fields.push_back(b.getNamedAttr("local_dim0", b.getI64IntegerAttr(s.localDim0)));
        fields.push_back(b.getNamedAttr("local_dim1", b.getI64IntegerAttr(s.localDim1)));
      }
      if (isRowPar)
        fields.push_back(b.getNamedAttr("row_parallel", b.getBoolAttr(true)));
      if (isCanonKv)
        fields.push_back(b.getNamedAttr("canonical_kv", b.getBoolAttr(true)));
      if (isMoeFfn)
        fields.push_back(b.getNamedAttr("moe_ffn", b.getBoolAttr(true)));
      if (s.dpAttn)
        fields.push_back(b.getNamedAttr("dp_attn", b.getBoolAttr(true)));
      if (s.prefillCp)
        fields.push_back(b.getNamedAttr("prefill_cp", b.getBoolAttr(true)));
      if (s.cpDim >= 0)
        fields.push_back(b.getNamedAttr("cp_dim", b.getI64IntegerAttr(s.cpDim)));
      if (s.dpDim >= 0)
        fields.push_back(b.getNamedAttr("dp_dim", b.getI64IntegerAttr(s.dpDim)));
      if (s.ownerTpRank >= 0)
        fields.push_back(b.getNamedAttr("owner_tp_rank", b.getI64IntegerAttr(s.ownerTpRank)));
      int64_t effOwnerDp = ownerDpOverride >= 0 ? ownerDpOverride : s.ownerDpRank;
      if (effOwnerDp >= 0)
        fields.push_back(b.getNamedAttr("owner_dp_rank", b.getI64IntegerAttr(effOwnerDp)));
      if (s.branchConcat)
        fields.push_back(b.getNamedAttr("branch_concat", b.getBoolAttr(true)));
      if (fields.empty())
        return nullptr;
      return b.getDictionaryAttr(fields);
    };

    for (auto [i, arg] : llvm::enumerate(mainFn.getArguments())) {
      int st = stageOfVal(arg);
      ShardSpec s = specs.lookup(arg);
      if (s.kind == ShardSpec::Unset) {
        s.kind = ShardSpec::Replicated;
        s.mesh = stageMeshes[st];
        s.ep = stageEp[st];
        s.P = stageTp[st];
        s.cp = stageCp[st];
        s.dp = stageDp[st];
      }
      mainFn.setArgAttr(i, "tsp_part.sharding", buildShardingAttr(arg.getType(), s, stageMeshes[st], stageSizes[st]));
      bool isCanon = canonicalKvVals.count(arg);
      if (DictionaryAttr ln = buildLineageAttr(s, false, isCanon, false))
        mainFn.setArgAttr(i, "tsp_part.lineage", ln);
    }

    for (auto [i, rv] : llvm::enumerate(retOp.getOperands())) {
      int st = stageOfVal(rv);
      ShardSpec s = specs.lookup(rv);
      if (s.kind == ShardSpec::Unset) {
        s.kind = ShardSpec::Replicated;
        s.mesh = stageMeshes[st];
        s.ep = stageEp[st];
        s.P = stageTp[st];
        s.cp = stageCp[st];
        s.dp = stageDp[st];
      }
      mainFn.setResultAttr(i, "tsp_part.sharding", buildShardingAttr(rv.getType(), s, stageMeshes[st], stageSizes[st]));
      bool isCanon = canonicalKvVals.count(rv);
      if (DictionaryAttr ln = buildLineageAttr(s, false, isCanon, false))
        mainFn.setResultAttr(i, "tsp_part.lineage", ln);
    }

    for (Operation &op : body) {
      if (isa<func::ReturnOp>(op))
        continue;
      int st = opStage[&op];
      op.setAttr("tsp_part.stage", b.getI64IntegerAttr(st));
      if (op.getNumResults() == 1) {
        Value r = op.getResult(0);
        ShardSpec s = specs.lookup(r);
        if (s.kind == ShardSpec::Unset) {
          s.kind = ShardSpec::Replicated;
          s.mesh = stageMeshes[st];
          s.ep = stageEp[st];
          s.P = stageTp[st];
          s.cp = stageCp[st];
          s.dp = stageDp[st];
        }
        op.setAttr("tsp_part.sharding", buildShardingAttr(r.getType(), s, stageMeshes[st], stageSizes[st]));
        bool isRowPar = rowParallelDots.count(&op);
        bool isCanon = canonicalKvPools.count(&op);
        bool isMoeFfn = moeFfnOps.count(&op);
        int64_t ownerDpOvr = opOwnerDpRank.count(&op) ? opOwnerDpRank.lookup(&op) : -1;
        if (DictionaryAttr ln = buildLineageAttr(s, isRowPar, isCanon, isMoeFfn, ownerDpOvr))
          op.setAttr("tsp_part.lineage", ln);
      }
    }

    if (failed(mlir::verify(module))) {
      signalPassFailure();
      return;
    }
  }
};

} // namespace

namespace tspc {
void registerPartition() { PassRegistration<PartitionPass>(); }
} // namespace tspc
