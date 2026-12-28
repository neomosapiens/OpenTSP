//===- ExtractStage.cpp - extract one tsp_part.stage from L0 @main ------------------------------------------===//
//
// --tspc-extract-stage=stage=K: outlines stage K of L0 @main into a standalone single-stage L0 module with
// tsp_part.stage_io metadata on @main and a rebased single-stage PlanSpec (if present on the input module).
//
//===--------------------------------------------------------------------------------------------------------===//
#include "tspc/ServingABI.h"
#include "tspc/Part/PartOps.h"
#include "tspc/Part/Plan.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"

#include <algorithm>
#include <string>

using namespace mlir;
namespace shlo = mlir::stablehlo;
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

DictionaryAttr rebaseShardingMesh(OpBuilder &b, Attribute shardingAttr, Type ty, StringRef targetMesh,
                                  const llvm::StringSet<> &targetAxes) {
  auto rt = dyn_cast<RankedTensorType>(ty);
  int64_t rank = rt ? rt.getRank() : 0;
  auto dict = dyn_cast_or_null<DictionaryAttr>(shardingAttr);
  if (!dict)
    return makeIdentitySharding(b, targetMesh, rank);
  if (auto meshRef = dict.getAs<FlatSymbolRefAttr>("mesh"); meshRef && meshRef.getValue() == targetMesh)
    return dict;

  // Preserve dims/partial only if all referenced axes exist on targetMesh; otherwise fall back to identity.
  auto dimsAttr = dict.getAs<ArrayAttr>("dims");
  if (!dimsAttr || (rt && int64_t(dimsAttr.size()) != rank))
    return makeIdentitySharding(b, targetMesh, rank);
  for (Attribute el : dimsAttr) {
    auto dd = dyn_cast<DictionaryAttr>(el);
    auto axArr = dd ? dd.getAs<ArrayAttr>("axes") : ArrayAttr();
    if (!axArr)
      return makeIdentitySharding(b, targetMesh, rank);
    for (Attribute ax : axArr) {
      auto s = dyn_cast<StringAttr>(ax);
      if (!s || !targetAxes.contains(s.getValue()))
        return makeIdentitySharding(b, targetMesh, rank);
    }
  }
  if (auto partArr = dict.getAs<ArrayAttr>("partial")) {
    for (Attribute el : partArr) {
      auto pd = dyn_cast<DictionaryAttr>(el);
      auto ax = pd ? pd.getAs<StringAttr>("axis") : StringAttr();
      if (!ax || !targetAxes.contains(ax.getValue()))
        return makeIdentitySharding(b, targetMesh, rank);
    }
  }

  SmallVector<NamedAttribute> fields;
  fields.push_back(b.getNamedAttr("mesh", FlatSymbolRefAttr::get(b.getContext(), targetMesh)));
  for (NamedAttribute kv : dict) {
    if (kv.getName().getValue() == "mesh")
      continue;
    fields.push_back(kv);
  }
  return b.getDictionaryAttr(fields);
}

Value traceRootStateArg(func::FuncOp mainFn, Value v) {
  Block *entry = &mainFn.getBody().front();
  while (auto cp = v.getDefiningOp<shlo::CompositeOp>()) {
    StringRef name = tspc::servingName(cp.getName());
    if (name != "kv_write" && name != "state_write")
      break;
    v = cp.getOperand(0);
  }
  if (auto ba = dyn_cast<BlockArgument>(v); ba && ba.getOwner() == entry) {
    if (auto role = tspc::servingArgAttr(mainFn, ba.getArgNumber(), "role"))
      if (role.getValue() == "state")
        return ba;
  }
  return Value();
}

struct ExtractStagePass : PassWrapper<ExtractStagePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExtractStagePass)
  ExtractStagePass() = default;
  ExtractStagePass(const ExtractStagePass &o) : PassWrapper(o) {}

  Option<int> stage{*this, "stage", llvm::cl::desc("pipeline stage id to extract from @main"), llvm::cl::init(0)};

  StringRef getArgument() const override { return "tspc-extract-stage"; }
  StringRef getDescription() const override {
    return "extract a single tsp_part.stage from L0 @main into a standalone stage module";
  }

  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<tp::PartDialect, func::FuncDialect, shlo::StablehloDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (stage < 0) {
      module.emitError("tspc-extract-stage: stage must be >= 0");
      return signalPassFailure();
    }

    func::FuncOp mainFn = module.lookupSymbol<func::FuncOp>("main");
    if (!mainFn || mainFn.getBody().empty() || !mainFn.getBody().hasOneBlock()) {
      module.emitError("tspc-extract-stage: module lacks single-block @main");
      return signalPassFailure();
    }
    Block &body = mainFn.getBody().front();
    auto retOp = dyn_cast<func::ReturnOp>(body.getTerminator());
    if (!retOp) {
      mainFn.emitError("tspc-extract-stage: @main lacks func.return");
      return signalPassFailure();
    }

    tp::PlanSpec modPlan;
    bool foundPlan = false;
    std::string planErr;
    if (!tp::PlanSpec::extractFromModule(module, modPlan, foundPlan, planErr)) {
      module.emitError(planErr);
      return signalPassFailure();
    }

    tp::StageSpec origStage;
    tp::MeshSpec origMesh;
    llvm::StringSet<> targetAxes;
    if (foundPlan) {
      bool stageFound = false;
      for (const auto &st : modPlan.stages) {
        if (st.id == stage) {
          origStage = st;
          stageFound = true;
          break;
        }
      }
      if (!stageFound) {
        module.emitError("tspc-extract-stage: stage ") << int(stage) << " not found in tsp_part.stages";
        return signalPassFailure();
      }
      bool meshFound = false;
      for (const auto &m : modPlan.meshes) {
        if (m.name == origStage.mesh) {
          origMesh = m;
          for (const auto &ax : m.axes)
            targetAxes.insert(ax.name);
          meshFound = true;
          break;
        }
      }
      if (!meshFound) {
        module.emitError("tspc-extract-stage: mesh '") << origStage.mesh << "' not found in tsp_part.mesh";
        return signalPassFailure();
      }
    }

    // 1. Index every non-return op and read its tsp_part.stage.
    llvm::DenseMap<Operation *, int64_t> opIdx;
    llvm::DenseMap<Operation *, int64_t> opStage;
    int64_t nextOpIdx = 0;
    for (Operation &op : body) {
      if (isa<func::ReturnOp>(op))
        continue;
      opIdx[&op] = nextOpIdx++;
      int64_t st = 0;
      if (auto sa = op.getAttrOfType<IntegerAttr>("tsp_part.stage"))
        st = sa.getInt();
      opStage[&op] = st;
    }

    // 2. Collect stage K ops and any stablehlo.constant ops needed by stage K (directly or across constants).
    SmallVector<Operation *> stageOps;
    for (Operation &op : body) {
      if (isa<func::ReturnOp>(op))
        continue;
      if (opStage[&op] == stage)
        stageOps.push_back(&op);
    }
    if (stageOps.empty()) {
      mainFn.emitError("tspc-extract-stage: no ops found for stage ") << int(stage);
      return signalPassFailure();
    }

    llvm::DenseSet<Operation *> toCloneSet(stageOps.begin(), stageOps.end());
    SmallVector<Operation *> worklist(stageOps.begin(), stageOps.end());
    while (!worklist.empty()) {
      Operation *cur = worklist.pop_back_val();
      for (Value operand : cur->getOperands()) {
        if (auto c = operand.getDefiningOp<shlo::ConstantOp>()) {
          if (toCloneSet.insert(c).second)
            worklist.push_back(c);
        }
      }
    }

    SmallVector<Operation *> opsToClone;
    for (Operation &op : body) {
      if (toCloneSet.count(&op))
        opsToClone.push_back(&op);
    }

    // 3. Collect external inputs of opsToClone.
    OpBuilder b(module.getContext());
    struct InputSlot {
      Type type;
      std::string role;
      std::string name;
      std::string inKey;
      StringAttr dtype;
      DictionaryAttr abiAttrs;
      Attribute sharding;
      Attribute lineage;
      SmallVector<Value> mappedValues;
      int bucket = 4; // 0: runtime f32 rank>=2, 1: runtime f32, 2: other runtime, 3: state, 4: weight
    };

    SmallVector<InputSlot> inputSlots;
    llvm::DenseMap<Value, size_t> extValToSlot;
    llvm::DenseMap<Value, size_t> origArgToSlot;
    int64_t inCounter = 0;

    auto classifyBucket = [](StringRef role, Type ty) -> int {
      if (role == "runtime") {
        auto rt = dyn_cast<RankedTensorType>(ty);
        if (rt && rt.getElementType().isF32())
          return rt.getRank() >= 2 ? 0 : 1;
        return 2;
      }
      if (role == "state")
        return 3;
      return 4;
    };

    auto addOrReuseOrigArg = [&](BlockArgument ba, Value mappedVal, StringRef keyPrefix) {
      if (auto it = origArgToSlot.find(ba); it != origArgToSlot.end()) {
        inputSlots[it->second].mappedValues.push_back(mappedVal);
        extValToSlot[mappedVal] = it->second;
        return;
      }
      unsigned argNo = ba.getArgNumber();
      auto roleAttr = tspc::servingArgAttr(mainFn, argNo, "role");
      auto nameAttr = tspc::servingArgAttr(mainFn, argNo, "name");
      std::string role = roleAttr ? roleAttr.getValue().str() : "runtime";
      std::string name = nameAttr ? nameAttr.getValue().str() : ("arg_" + std::to_string(argNo));

      InputSlot slot;
      slot.type = ba.getType();
      slot.role = role;
      slot.dtype = tspc::servingArgAttr(mainFn, argNo, "dtype");
      slot.abiAttrs = mainFn.getArgAttrDict(argNo);
      slot.name = name;
      slot.inKey = (keyPrefix + name).str();
      if (foundPlan)
        slot.sharding = rebaseShardingMesh(b, mainFn.getArgAttr(argNo, "tsp_part.sharding"), ba.getType(),
                                           origMesh.name, targetAxes);
      else
        slot.sharding = mainFn.getArgAttr(argNo, "tsp_part.sharding");
      slot.lineage = mainFn.getArgAttr(argNo, "tsp_part.lineage");
      slot.mappedValues.push_back(mappedVal);
      slot.bucket = classifyBucket(role, ba.getType());

      size_t idx = inputSlots.size();
      inputSlots.push_back(std::move(slot));
      origArgToSlot[ba] = idx;
      extValToSlot[mappedVal] = idx;
    };

    for (Operation *op : opsToClone) {
      for (Value v : op->getOperands()) {
        if (Operation *def = v.getDefiningOp(); def && toCloneSet.count(def))
          continue;
        if (extValToSlot.count(v))
          continue;

        if (auto ba = dyn_cast<BlockArgument>(v); ba && ba.getOwner() == &body) {
          addOrReuseOrigArg(ba, v, "arg:");
        } else if (auto stateRoot = dyn_cast_or_null<BlockArgument>(traceRootStateArg(mainFn, v))) {
          addOrReuseOrigArg(stateRoot, v, "state:");
        } else {
          Operation *def = v.getDefiningOp();
          if (!def) {
            op->emitOpError("tspc-extract-stage: unexpected non-main block argument operand");
            return signalPassFailure();
          }
          unsigned resIdx = cast<OpResult>(v).getResultNumber();

          InputSlot slot;
          slot.type = v.getType();
          slot.role = "runtime";
          slot.name = "stage_in_" + std::to_string(inCounter++);
          slot.inKey = "ssa:" + std::to_string(opIdx[def]) + ":" + std::to_string(resIdx);
          if (foundPlan) {
            Attribute defShard = def->getNumResults() == 1 ? def->getAttr("tsp_part.sharding") : Attribute();
            auto defDict = dyn_cast_or_null<DictionaryAttr>(defShard);
            auto defMesh = defDict ? defDict.getAs<FlatSymbolRefAttr>("mesh") : FlatSymbolRefAttr();
            if (defShard && defMesh && defMesh.getValue() == origMesh.name) {
              slot.sharding = defShard;
            } else if (auto rt = dyn_cast<RankedTensorType>(v.getType())) {
              slot.sharding = makeIdentitySharding(b, origMesh.name, rt.getRank());
            }
          }
          slot.mappedValues.push_back(v);
          slot.bucket = classifyBucket(slot.role, v.getType());

          size_t idx = inputSlots.size();
          inputSlots.push_back(std::move(slot));
          extValToSlot[v] = idx;
        }
      }
    }

    // Keep runtime f32 rank>=2 inputs first so LowerGeneral's main.getArgument(0) dim0 == R invariant holds.
    std::stable_sort(inputSlots.begin(), inputSlots.end(),
                     [](const InputSlot &a, const InputSlot &c) { return a.bucket < c.bucket; });

    // 4. Collect outputs of stage K: non-constant results returned by @main or used in stage != K.
    // CSE can merge producers without merging public result positions. Keep
    // every return ordinal while retaining a single inter-stage SSA identity.
    llvm::DenseMap<Value, SmallVector<int64_t, 1>> returnsOf;
    for (auto [rIdx, rv] : llvm::enumerate(retOp.getOperands()))
      returnsOf[rv].push_back(int64_t(rIdx));

    struct OutputSlot {
      Value val;
      std::string outKey;
      int64_t retIdx;
      Attribute sharding;
      Attribute lineage;
    };
    SmallVector<OutputSlot> rank2F32Outs;
    SmallVector<OutputSlot> otherOuts;

    for (Operation *op : stageOps) {
      if (isa<shlo::ConstantOp>(op))
        continue;
      for (OpResult res : op->getResults()) {
        auto retIt = returnsOf.find(res);
        bool isRet = retIt != returnsOf.end();
        bool usedOutside = false;
        for (Operation *u : res.getUsers()) {
          if (isa<func::ReturnOp>(u))
            continue;
          if (opStage.lookup(u) != stage) {
            usedOutside = true;
            break;
          }
        }
        if (!isRet && !usedOutside)
          continue;

        OutputSlot outSlot;
        outSlot.val = res;
        outSlot.outKey = "ssa:" + std::to_string(opIdx[op]) + ":" + std::to_string(res.getResultNumber());
        outSlot.retIdx = isRet ? retIt->second.front() : int64_t(-1);
        if (op->getNumResults() == 1) {
          outSlot.sharding = op->getAttr("tsp_part.sharding");
          outSlot.lineage = op->getAttr("tsp_part.lineage");
        }
        if (foundPlan && !outSlot.sharding) {
          if (auto rt = dyn_cast<RankedTensorType>(res.getType()))
            outSlot.sharding = makeIdentitySharding(b, origMesh.name, rt.getRank());
        } else if (foundPlan && outSlot.sharding) {
          outSlot.sharding = rebaseShardingMesh(b, outSlot.sharding, res.getType(), origMesh.name, targetAxes);
        }

        auto rt = dyn_cast<RankedTensorType>(res.getType());
        bool isRank2F32 = rt && rt.getRank() == 2 && rt.getElementType().isF32();
        bool isState = static_cast<bool>(traceRootStateArg(mainFn, res));
        auto &slots = isRank2F32 && !isState ? rank2F32Outs : otherOuts;
        slots.push_back(outSlot);
        if (isRet) {
          for (int64_t ordinal : ArrayRef<int64_t>(retIt->second).drop_front()) {
            outSlot.retIdx = ordinal;
            outSlot.outKey = "return:" + std::to_string(ordinal);
            slots.push_back(outSlot);
          }
        }
      }
    }

    SmallVector<OutputSlot> outputSlots;
    outputSlots.reserve(rank2F32Outs.size() + otherOuts.size());
    outputSlots.append(rank2F32Outs.begin(), rank2F32Outs.end());
    outputSlots.append(otherOuts.begin(), otherOuts.end());

    // 5. Preserve only the private decomposition func.funcs referenced by composites in opsToClone.
    llvm::DenseSet<Operation *> keepFuncs;
    for (Operation *op : opsToClone) {
      if (auto cp = dyn_cast<shlo::CompositeOp>(op)) {
        if (auto decRef = cp->getAttrOfType<FlatSymbolRefAttr>("decomposition")) {
          if (auto decFn = module.lookupSymbol<func::FuncOp>(decRef))
            keepFuncs.insert(decFn.getOperation());
        }
      }
    }

    // 6. Build the extracted function and clone stage K ops.
    SmallVector<Type> inTypes;
    SmallVector<StringRef> inKeys;
    for (const auto &s : inputSlots) {
      inTypes.push_back(s.type);
      inKeys.push_back(s.inKey);
    }
    SmallVector<Type> outTypes;
    SmallVector<StringRef> outKeys;
    SmallVector<int64_t> outReturns;
    for (const auto &o : outputSlots) {
      outTypes.push_back(o.val.getType());
      outKeys.push_back(o.outKey);
      outReturns.push_back(o.retIdx);
    }

    b.setInsertionPointToEnd(module.getBody());
    auto newMain = func::FuncOp::create(b, mainFn.getLoc(), "__tspc_extracted_main",
                                        b.getFunctionType(inTypes, outTypes));
    newMain.setPublic();

    Block *newEntry = newMain.addEntryBlock();
    IRMapping mapping;
    for (size_t i = 0; i < inputSlots.size(); ++i) {
      const InputSlot &s = inputSlots[i];
      if (s.abiAttrs)
        for (NamedAttribute field : s.abiAttrs)
          if (field.getName().getValue().starts_with("opentsp.") ||
              field.getName().getValue().starts_with("porbeagle."))
            newMain.setArgAttr(i, field.getName(), field.getValue());
      newMain.setArgAttr(i, "opentsp.role", b.getStringAttr(s.role));
      newMain.setArgAttr(i, "opentsp.name", b.getStringAttr(s.name));
      if (s.dtype)
        newMain.setArgAttr(i, "opentsp.dtype", s.dtype);
      if (s.sharding)
        newMain.setArgAttr(i, "tsp_part.sharding", s.sharding);
      if (s.lineage)
        newMain.setArgAttr(i, "tsp_part.lineage", s.lineage);
      for (Value origVal : s.mappedValues)
        mapping.map(origVal, newEntry->getArgument(i));
    }
    for (size_t i = 0; i < outputSlots.size(); ++i) {
      if (outputSlots[i].sharding)
        newMain.setResultAttr(i, "tsp_part.sharding", outputSlots[i].sharding);
      if (outputSlots[i].lineage)
        newMain.setResultAttr(i, "tsp_part.lineage", outputSlots[i].lineage);
    }

    b.setInsertionPointToStart(newEntry);
    auto zeroStageAttr = b.getI64IntegerAttr(0);
    for (Operation *op : opsToClone) {
      Operation *cloned = b.clone(*op, mapping);
      cloned->setAttr("tsp_part.stage", zeroStageAttr);
      if (foundPlan && cloned->hasAttr("tsp_part.sharding") && cloned->getNumResults() == 1) {
        cloned->setAttr("tsp_part.sharding",
                        rebaseShardingMesh(b, cloned->getAttr("tsp_part.sharding"), cloned->getResult(0).getType(),
                                           origMesh.name, targetAxes));
      }
    }

    SmallVector<Value> mappedOuts;
    mappedOuts.reserve(outputSlots.size());
    for (const auto &o : outputSlots)
      mappedOuts.push_back(mapping.lookup(o.val));
    func::ReturnOp::create(b, retOp.getLoc(), mappedOuts);

    NamedAttribute ioFields[] = {b.getNamedAttr("stage", b.getI64IntegerAttr(stage)),
                                 b.getNamedAttr("in_keys", b.getStrArrayAttr(inKeys)),
                                 b.getNamedAttr("out_keys", b.getStrArrayAttr(outKeys)),
                                 b.getNamedAttr("out_returns", b.getDenseI64ArrayAttr(outReturns))};
    newMain->setAttr("tsp_part.stage_io", b.getDictionaryAttr(ioFields));

    // 7. Erase old @main and unreferenced functions, then rename extracted function to @main.
    SmallVector<func::FuncOp> oldFuncs;
    for (auto fn : module.getOps<func::FuncOp>()) {
      if (fn != newMain && !keepFuncs.count(fn.getOperation()))
        oldFuncs.push_back(fn);
    }
    for (auto fn : oldFuncs)
      fn.erase();
    newMain.setSymName("main");

    // 8. Rebase PlanSpec to this single stage (stage 0 on origMesh, chip ids rebased to 0..P-1)
    // and re-mesh any tsp_part.* annotations on preserved composite decomposition functions.
    if (foundPlan) {
      std::string targetMeshName = origMesh.name;
      for (Operation *op : keepFuncs) {
        auto fn = cast<func::FuncOp>(op);
        for (auto [i, arg] : llvm::enumerate(fn.getArguments())) {
          if (Attribute sh = fn.getArgAttr(i, "tsp_part.sharding"))
            fn.setArgAttr(i, "tsp_part.sharding",
                          rebaseShardingMesh(b, sh, arg.getType(), targetMeshName, targetAxes));
        }
        FunctionType fnTy = fn.getFunctionType();
        for (unsigned r = 0; r < fnTy.getNumResults(); ++r) {
          if (Attribute sh = fn.getResultAttr(r, "tsp_part.sharding"))
            fn.setResultAttr(r, "tsp_part.sharding",
                             rebaseShardingMesh(b, sh, fnTy.getResult(r), targetMeshName, targetAxes));
        }
        fn.walk([&](Operation *inner) {
          if (inner == fn.getOperation())
            return;
          if (inner->hasAttr("tsp_part.stage"))
            inner->setAttr("tsp_part.stage", zeroStageAttr);
          if (Attribute sh = inner->getAttr("tsp_part.sharding")) {
            Type ty = inner->getNumResults() == 1 ? inner->getResult(0).getType() : Type();
            inner->setAttr("tsp_part.sharding", rebaseShardingMesh(b, sh, ty, targetMeshName, targetAxes));
          }
        });
      }

      if (!origMesh.chips.empty()) {
        for (size_t i = 0; i < origMesh.chips.size(); ++i)
          origMesh.chips[i] = int64_t(i);
      }
      tp::StageSpec newSt;
      newSt.id = 0;
      newSt.mesh = origStage.mesh;
      newSt.mode = origStage.mode;
      newSt.templateName = origStage.templateName;
      if (!origStage.chips.empty()) {
        newSt.chips.resize(origStage.chips.size());
        for (size_t i = 0; i < newSt.chips.size(); ++i)
          newSt.chips[i] = int64_t(i);
      }
      modPlan.meshes = {std::move(origMesh)};
      modPlan.stages = {std::move(newSt)};
      modPlan.chips = 0;
      modPlan.scheduleEnd = 0;
      modPlan.cuts.clear();
      modPlan.stageChips.clear();
      if (!modPlan.applyToModule(module, planErr)) {
        module.emitError(planErr);
        return signalPassFailure();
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
void registerExtractStage() { PassRegistration<ExtractStagePass>(); }
} // namespace tspc
