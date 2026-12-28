//===- AttachPlan.cpp - attach a tsp_part placement plan to L0/L1 modules -===//
#include "tspc/Part/PartOps.h"
#include "tspc/Part/Plan.h"
#include "tspc/Sched/Machine.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
namespace tp = tspc::part;

namespace {

DictionaryAttr makeIdentitySharding(OpBuilder &b, StringRef meshName, int64_t rank) {
  SmallVector<Attribute> dims;
  NamedAttribute dimFields[] = {b.getNamedAttr("axes", b.getArrayAttr({})),
                                b.getNamedAttr("open", b.getBoolAttr(false))};
  Attribute emptyDim = b.getDictionaryAttr(dimFields);
  for (int64_t d = 0; d < rank; ++d)
    dims.push_back(emptyDim);
  NamedAttribute fields[] = {b.getNamedAttr("mesh", FlatSymbolRefAttr::get(b.getContext(), meshName)),
                             b.getNamedAttr("dims", b.getArrayAttr(dims))};
  return b.getDictionaryAttr(fields);
}

struct AttachPlanPass : PassWrapper<AttachPlanPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AttachPlanPass)
  AttachPlanPass() = default;
  AttachPlanPass(const AttachPlanPass &o) : PassWrapper(o) {}

  Option<std::string> planPath{*this, "plan", llvm::cl::desc("input plan JSON file (default: identity plan)"),
                               llvm::cl::init("")};
  Option<std::string> machine{*this, "machine", llvm::cl::desc("target OpenTSP profile name or JSON"),
                              llvm::cl::init("ref")};
  Option<std::string> emitPlanPath{*this, "emit-plan",
                                   llvm::cl::desc("write the normalized plan JSON to this file"),
                                   llvm::cl::init("")};
  Option<bool> annotateOps{*this, "annotate-ops",
                           llvm::cl::desc("attach default stage=0 and identity sharding attrs to @main/@tile ops"),
                           llvm::cl::init(false)};

  StringRef getArgument() const override { return "tspc-attach-plan"; }
  StringRef getDescription() const override {
    return "attach a tsp_part placement plan (meshes, stages, optional sharding attrs) to a module";
  }

  void getDependentDialects(DialectRegistry &r) const override { r.insert<tp::PartDialect>(); }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::string err;
    if (!tspc::sched::loadMachine(machine, err)) {
      module.emitError(err);
      return signalPassFailure();
    }

    tp::PlanSpec spec;
    if (planPath.empty()) {
      spec = tp::PlanSpec::identity(tspc::sched::machine().profile);
    } else {
      if (!tp::PlanSpec::loadFile(planPath, spec, err)) {
        module.emitError(err);
        return signalPassFailure();
      }
      if (spec.profile.empty())
        spec.profile = tspc::sched::machine().profile;
    }

    if (!spec.applyToModule(module, err)) {
      module.emitError(err);
      return signalPassFailure();
    }

    if (annotateOps) {
      OpBuilder b(module.getContext());
      int64_t defaultStage = spec.stages.front().id;
      StringRef defaultMesh = spec.stages.front().mesh;
      auto stageAttr = b.getI64IntegerAttr(defaultStage);
      for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
        if (fn.isExternal())
          continue;
        for (auto [i, arg] : llvm::enumerate(fn.getArguments())) {
          if (fn.getArgAttr(i, "tsp_part.sharding"))
            continue;
          if (auto rt = dyn_cast<RankedTensorType>(arg.getType()))
            fn.setArgAttr(i, "tsp_part.sharding", makeIdentitySharding(b, defaultMesh, rt.getRank()));
        }
        FunctionType fnTy = fn.getFunctionType();
        for (unsigned r = 0; r < fnTy.getNumResults(); ++r) {
          if (fn.getResultAttr(r, "tsp_part.sharding"))
            continue;
          if (auto rt = dyn_cast<RankedTensorType>(fnTy.getResult(r)))
            fn.setResultAttr(r, "tsp_part.sharding", makeIdentitySharding(b, defaultMesh, rt.getRank()));
        }
        if (!fn.getBody().empty()) {
          for (Operation &op : fn.getBody().front()) {
            if (isa<func::ReturnOp>(op))
              continue;
            if (!op.hasAttr("tsp_part.stage"))
              op.setAttr("tsp_part.stage", stageAttr);
            if (!op.hasAttr("tsp_part.sharding") && op.getNumResults() == 1) {
              if (auto rt = dyn_cast<RankedTensorType>(op.getResult(0).getType()))
                op.setAttr("tsp_part.sharding", makeIdentitySharding(b, defaultMesh, rt.getRank()));
            }
          }
        }
      }
    }

    if (failed(mlir::verify(module))) {
      signalPassFailure();
      return;
    }

    if (!emitPlanPath.empty()) {
      std::error_code ec;
      llvm::raw_fd_ostream os(emitPlanPath, ec, llvm::sys::fs::OF_Text);
      if (ec) {
        module.emitError("cannot write plan file '") << emitPlanPath << "': " << ec.message();
        return signalPassFailure();
      }
      os << llvm::json::Value(spec.toJSON()) << "\n";
    }
  }
};

} // namespace

namespace tspc {
void registerAttachPlan() { PassRegistration<AttachPlanPass>(); }
} // namespace tspc
