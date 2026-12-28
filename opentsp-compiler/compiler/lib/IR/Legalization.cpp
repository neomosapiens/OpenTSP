// Construct a separate structured graph. Check the transition against the
// predecessor, including actual SSA operands, captures and unused positions.
#include "tspc/IR/Legalization.h"
#include "tspc/IR/Semantics.h"
#include "DeviceParameters.h"
#include "KernelBuilder.h"
#include "tspc/Source/SourceOps.h"
#include "mlir/Bytecode/BytecodeReader.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Verifier.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/Support/MemoryBufferRef.h"
#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;
namespace tspc::ir {
LogicalResult bindUse(OpOperand &input, Value replacement) {
  if (!replacement || !input.get() || input.get().getType() != replacement.getType())
    return input.getOwner()->emitOpError("structured edge changes type at operand ") << input.getOperandNumber();
  input.set(replacement);
  return success();
}

FailureOr<Operation *> lowerApplication(OpBuilder &b, Operation *op) {
  b.setInsertionPoint(op);
  if (auto literal = dyn_cast<source::LiteralOp>(op))
    return kernel::LiteralOp::create(b, op->getLoc(), literal.getResult().getType(),
                                     literal.getIdentifier(), literal.getValue(), literal.getSparse()).getOperation();
  if (auto end = dyn_cast<source::YieldOp>(op))
    return kernel::YieldOp::create(b, op->getLoc(), end.getValues()).getOperation();
  auto call = dyn_cast<source::OnnxOp>(op);
  if (!call)
    return lowerFramework(b, op);
  return lowerTensor(b, call);
}

namespace {
LogicalResult convert(ModuleOp draft) {
  draft.getContext()->getOrLoadDialect<kernel::KernelDialect>();
  OpBuilder builder(draft);
  SmallVector<Operation *> work;
  draft.walk<WalkOrder::PostOrder>([&](Operation *op) {
    if (op->getName().getDialectNamespace() == "tsp_source" || op->getName().getStringRef() == "stablehlo.composite")
      work.push_back(op);
  });
  for (Operation *op : work) {
    auto replacement = lowerApplication(builder, op);
    if (failed(replacement))
      return failure();
    // Diagnostic identity for differential observations. Dispatch uses
    // the structured program and never consults this label.
    if (auto call = dyn_cast<source::OnnxOp>(op))
      (*replacement)->setAttr("tsp_struct.origin", builder.getStringAttr(call.getKind()));
    if (auto slots = op->getAttr("tsp.slots"))
      (*replacement)->setAttr("tsp.slots", slots);
    if (op->getResultTypes() != (*replacement)->getResultTypes())
      return op->emitOpError("structured result arity or type changed");
    for (auto [old, value] : llvm::zip(op->getResults(), (*replacement)->getResults()))
      for (auto &use : llvm::make_early_inc_range(old.getUses()))
        if (failed(bindUse(use, value)))
          return failure();
    op->erase();
  }
  return success();
}

FailureOr<DictionaryAttr> contract(ModuleOp input, const GraphIndex &index) {
  if (auto existing = input->getAttrOfType<DictionaryAttr>("tsp.semantics"))
    return existing;
  auto program = Program::read(input);
  auto facts = SemanticFacts::infer(input, index, {});
  if (failed(program) || failed(facts))
    return failure();
  return facts->encode(input.getContext(), program->revision);
}
} // namespace

OwningOpRef<ModuleOp> legalize(ModuleOp input, const GraphIndex &index) {
  bool convertSource = input->hasAttr("tsp.semantics") ||
      llvm::any_of(index.operations, [](Operation *op) {
        return op->getName().getDialectNamespace() == "tsp_source" || op->getName().getStringRef() == "stablehlo.composite";
      });
  OwningOpRef<ModuleOp> next = input.clone();
  if (!convertSource) {
    if (failed(closure(input, index)))
      return {};
    return next;
  }
  auto facts = contract(input, index);
  if (failed(facts) || failed(convert(*next)))
    return {};
  auto numbered = GraphIndex::build(*next);
  if (failed(numbered))
    return {};
  auto checked = closure(*next, *numbered, *facts);
  if (failed(checked))
    return {};
  std::string bytes;
  llvm::raw_string_ostream stream(bytes);
  if (failed(writeBytecodeToFile(input, stream))) {
    input.emitError("cannot retain IR-0 transition witness");
    return {};
  }
  Builder b(input);
  (*next)->removeAttr("tsp.semantics");
  (*next)->setAttr("tsp.lowering", b.getDictionaryAttr({
      b.getNamedAttr("version", b.getI64IntegerAttr(1)),
      b.getNamedAttr("contract", *facts),
      b.getNamedAttr("closure", *checked),
      b.getNamedAttr("parent", b.getStringAttr(bytes))}));
  return next;
}

static thread_local int costTrials = 0;
CostTrialScope::CostTrialScope() { ++costTrials; }
CostTrialScope::~CostTrialScope() { --costTrials; }
bool CostTrialScope::active() { return costTrials > 0; }

LogicalResult verifyLegalization(ModuleOp module, const GraphIndex &index) {
  if (!module->hasAttr("tsp.lowering")) {
    if (CostTrialScope::active())
      return success();
    for (auto *op : index.operations)
      if (op->getName().getDialectNamespace() == "tsp_struct")
        return op->emitOpError("missing structured lowering predecessor");
    return success(succeeded(closure(module, index)));
  }
  auto record = module->getAttrOfType<DictionaryAttr>("tsp.lowering");
  auto bytes = record ? record.getAs<StringAttr>("parent") : StringAttr();
  if (!bytes || record.size() != 4 || record.get("version") != Builder(module).getI64IntegerAttr(1))
    return module.emitError("malformed structured lowering witness");
  // The lowering witness describes the unmerged graph. verifyTransform
  // verifies that graph (which recursively validates tsp.opt_parent via verify(oldModule)),
  // checks exact witness + tsp.opt_parent equality, and validates the many-to-one merge map.
  if (module->hasAttr("tsp.transform"))
    return success();
  auto checked = closure(module, index, record.getAs<DictionaryAttr>("contract"));
  if (failed(checked))
    return failure();
  if (record.get("closure") != *checked)
    return module.emitError("invalid structured closure for the active program");
  auto program = Program::read(module);
  if (failed(program))
    return failure();
  if (auto optParent = module->getAttrOfType<StringAttr>("tsp.opt_parent")) {
    auto optStats = module->getAttrOfType<DictionaryAttr>("tsp.opt_stats");
    if (!optStats)
      return module.emitError("optimized IR-1 witness missing tsp.opt_stats");
    auto rb = optStats.getAs<IntegerAttr>("revision_before");
    auto ra = optStats.getAs<IntegerAttr>("revision_after");
    if (!rb || !ra || ra.getInt() <= rb.getInt())
      return module.emitError("invalid tsp.opt_stats revision bounds");
    int64_t expectedRev = program->level == Level::Distributed ? program->revision - 1 : program->revision;
    if (ra.getInt() != expectedRev && !(module->hasAttr("tsp.transform") && ra.getInt() < expectedRev))
      return module.emitError("stale tsp.opt_stats revision");
    Block contents;
    llvm::MemoryBufferRef buffer(optParent.getValue(), "pre-optimization predecessor");
    ParserConfig config(module.getContext(), /*verifyAfterParse=*/false);
    if (!isBytecode(buffer) || failed(readBytecodeFile(buffer, &contents, config)) ||
        !llvm::hasSingleElement(contents) || !isa<ModuleOp>(contents.front()))
      return module.emitError("invalid tsp.opt_parent predecessor");
    auto preOpt = cast<ModuleOp>(contents.front());
    if (preOpt->hasAttr("tsp.opt_parent") || preOpt->hasAttr("tsp.transform"))
      return module.emitError("chained tsp.opt_parent predecessor is not permitted");
    auto preProg = Program::read(preOpt);
    if (failed(preProg) || preProg->level != Level::Structured || preProg->source != program->source ||
        preProg->entry.getSymName() != program->entry.getSymName() || preProg->revision != rb.getInt() ||
        failed(verify(preOpt)))
      return module.emitError("stale tsp.opt_parent predecessor");
    auto preLowering = preOpt->getAttrOfType<DictionaryAttr>("tsp.lowering");
    if (!preLowering || preLowering.get("parent") != record.get("parent"))
      return module.emitError("tsp.opt_parent changed original semantic predecessor");
    for (NamedAttribute attr : preOpt->getAttrs()) {
      StringRef key = attr.getName().getValue();
      if ((key.starts_with("tsp_source.") || key == "tsp.constraints") && module->getAttr(key) != attr.getValue())
        return module.emitError("changed optimized structured source binding ") << key;
    }
    auto preIdx = GraphIndex::build(preOpt);
    if (failed(preIdx))
      return failure();

    // Verify all functions (names, types, signatures, and non-entry body equivalence).
    auto preFuncs = preOpt.getOps<func::FuncOp>(), curFuncs = module.getOps<func::FuncOp>();
    if (std::distance(preFuncs.begin(), preFuncs.end()) != std::distance(curFuncs.begin(), curFuncs.end()))
      return module.emitError("optimization changed structured function count");
    for (auto [fA, fB] : llvm::zip(preFuncs, curFuncs)) {
      if (fA.getSymName() != fB.getSymName() || fA.getFunctionType() != fB.getFunctionType() ||
          fA->getAttr("tsp.signature") != fB->getAttr("tsp.signature"))
        return module.emitError("optimization changed structured function contract");
      if (fA != preProg->entry &&
          !OperationEquivalence::isEquivalentTo(fA, fB, OperationEquivalence::Flags::IgnoreLocations))
        return module.emitError("optimization altered non-entry structured function ") << fB.getSymName();
    }
    if (!preProg->entry.getBody().hasOneBlock() || !program->entry.getBody().hasOneBlock())
      return module.emitError("optimized structured entry must have a single block");

    // Hash-consed semantic DAG verifier covering valid IR-1 optimizations while rejecting body/contract mutations.
    using TensorId = int64_t;
    using ScalarId = int64_t;
    struct ScalarNode {
      enum Kind { Leaf, Op } kind = Leaf;
      TensorId leaf = -1;
      std::string opcode;
      Type type;
      SmallVector<ScalarId, 3> args;
      bool operator==(const ScalarNode &o) const {
        return kind == o.kind && leaf == o.leaf && opcode == o.opcode && type == o.type && args == o.args;
      }
    };
    struct TensorNode {
      enum Kind { Arg, Const, Reshape, Permute, EffectRes, ScalarMap, PureOp } kind = Arg;
      int64_t index = -1;
      int64_t subIndex = -1;
      Type type;
      SmallVector<uint64_t> bits;
      TensorId operand = -1;
      SmallVector<int64_t> perm;
      std::string proj;
      ScalarId scalarRoot = -1;
      std::string opName;
      DictionaryAttr attrs;
      SmallVector<Type> resultTypes;
      SmallVector<TensorId> operands;
      bool operator==(const TensorNode &o) const {
        return kind == o.kind && index == o.index && subIndex == o.subIndex && type == o.type && bits == o.bits &&
               operand == o.operand && perm == o.perm && proj == o.proj && scalarRoot == o.scalarRoot &&
               opName == o.opName && attrs == o.attrs && resultTypes == o.resultTypes && operands == o.operands;
      }
    };
    struct CanonicalDAG {
      std::vector<TensorNode> tNodes;
      std::vector<ScalarNode> sNodes;
      llvm::DenseMap<size_t, SmallVector<TensorId, 2>> tBuckets;
      llvm::DenseMap<size_t, SmallVector<ScalarId, 2>> sBuckets;

      TensorId internT(TensorNode n) {
        llvm::hash_code h = llvm::hash_combine(int(n.kind), n.index, n.subIndex, n.type, n.operand, n.proj,
                                               n.scalarRoot, n.opName, n.attrs, llvm::hash_combine_range(n.bits.begin(), n.bits.end()),
                                               llvm::hash_combine_range(n.perm.begin(), n.perm.end()),
                                               llvm::hash_combine_range(n.resultTypes.begin(), n.resultTypes.end()),
                                               llvm::hash_combine_range(n.operands.begin(), n.operands.end()));
        auto &vec = tBuckets[size_t(h)];
        for (TensorId id : vec)
          if (tNodes[id] == n)
            return id;
        TensorId id = tNodes.size();
        tNodes.push_back(std::move(n));
        vec.push_back(id);
        return id;
      }

      ScalarId internS(ScalarNode n) {
        llvm::hash_code h = llvm::hash_combine(int(n.kind), n.leaf, n.opcode, n.type,
                                               llvm::hash_combine_range(n.args.begin(), n.args.end()));
        auto &vec = sBuckets[size_t(h)];
        for (ScalarId id : vec)
          if (sNodes[id] == n)
            return id;
        ScalarId id = sNodes.size();
        sNodes.push_back(std::move(n));
        vec.push_back(id);
        return id;
      }
    } dag;

    auto isZeroConst = [&](const TensorNode &tn, bool wantNegZero) -> bool {
      if (tn.kind != TensorNode::Const || tn.bits.empty())
        return false;
      auto rt = dyn_cast<RankedTensorType>(tn.type);
      if (!rt)
        return false;
      Type elem = rt.getElementType();
      if (auto ft = dyn_cast<FloatType>(elem)) {
        const llvm::fltSemantics &sem = ft.getFloatSemantics();
        unsigned bw = ft.getIntOrFloatBitWidth();
        return llvm::all_of(tn.bits, [&](uint64_t b) {
          APFloat ap(sem, APInt(bw, b));
          return wantNegZero ? ap.isNegZero() : ap.isPosZero();
        });
      }
      if (isa<IntegerType>(elem))
        return llvm::all_of(tn.bits, [](uint64_t b) { return b == 0; });
      return false;
    };
    auto isOneConst = [&](const TensorNode &tn) -> bool {
      if (tn.kind != TensorNode::Const || tn.bits.empty())
        return false;
      auto rt = dyn_cast<RankedTensorType>(tn.type);
      if (!rt)
        return false;
      Type elem = rt.getElementType();
      if (auto ft = dyn_cast<FloatType>(elem)) {
        return llvm::all_of(tn.bits, [&](uint64_t b) {
          return APFloat(ft.getFloatSemantics(), APInt(ft.getIntOrFloatBitWidth(), b)) ==
                 APFloat(ft.getFloatSemantics(), 1);
        });
      }
      if (isa<IntegerType>(elem))
        return llvm::all_of(tn.bits, [](uint64_t b) { return b == 1; });
      return false;
    };

    auto makeScalarStep = [&](StringRef opcode, Type elemType, ArrayRef<ScalarId> args, RankedTensorType outTy) -> ScalarId {
      if (opcode == "copy" && args.size() == 1 && dag.sNodes[args[0]].type == elemType)
        return args[0];
      if ((opcode == "add" || opcode == "sub" || opcode == "mul" || opcode == "div") && args.size() == 2) {
        const ScalarNode &sn0 = dag.sNodes[args[0]];
        const ScalarNode &sn1 = dag.sNodes[args[1]];
        if (sn0.kind == ScalarNode::Leaf && sn1.kind == ScalarNode::Leaf) {
          const TensorNode &t0 = dag.tNodes[sn0.leaf];
          const TensorNode &t1 = dag.tNodes[sn1.leaf];
          if (t0.kind == TensorNode::Const && t1.kind == TensorNode::Const && t0.type == outTy && t1.type == outTy &&
              t0.bits.size() == size_t(outTy.getNumElements()) && t1.bits.size() == size_t(outTy.getNumElements()) &&
              outTy.hasStaticShape() && outTy.getNumElements() > 0 && outTy.getNumElements() <= 4096) {
            bool ok = true;
            SmallVector<uint64_t> outBits;
            outBits.reserve(t0.bits.size());
            if (auto ft = dyn_cast<FloatType>(elemType); ft && (ft.isF32() || ft.isF16())) {
              const llvm::fltSemantics &sem = ft.getFloatSemantics();
              unsigned bw = ft.getWidth();
              for (size_t i = 0; i < t0.bits.size(); ++i) {
                APFloat a(sem, APInt(bw, t0.bits[i])), bv(sem, APInt(bw, t1.bits[i]));
                if (opcode == "div" && bv.isZero()) { ok = false; break; }
                if (opcode == "add") a.add(bv, APFloat::rmNearestTiesToEven);
                else if (opcode == "sub") a.subtract(bv, APFloat::rmNearestTiesToEven);
                else if (opcode == "mul") a.multiply(bv, APFloat::rmNearestTiesToEven);
                else a.divide(bv, APFloat::rmNearestTiesToEven);
                outBits.push_back(a.bitcastToAPInt().getZExtValue());
              }
            } else if (auto it = dyn_cast<IntegerType>(elemType);
                       it && (it.isSignlessInteger(32) || it.isSignlessInteger(64))) {
              unsigned bw = it.getWidth();
              for (size_t i = 0; i < t0.bits.size(); ++i) {
                APInt a(bw, t0.bits[i]), bv(bw, t1.bits[i]);
                if (opcode == "div" && (bv.isZero() || (a.isMinSignedValue() && bv.isAllOnes()))) {
                  ok = false;
                  break;
                }
                APInt res(bw, 0);
                if (opcode == "add") res = a + bv;
                else if (opcode == "sub") res = a - bv;
                else if (opcode == "mul") res = a * bv;
                else res = a.sdiv(bv);
                outBits.push_back(res.getZExtValue());
              }
            } else {
              ok = false;
            }
            if (ok) {
              TensorNode cn;
              cn.kind = TensorNode::Const;
              cn.type = outTy;
              cn.bits = std::move(outBits);
              TensorId cid = dag.internT(std::move(cn));
              return dag.internS({ScalarNode::Leaf, cid, "", elemType, {}});
            }
          }
        }
        auto matchesOutConst = [&](ScalarId sid) -> const TensorNode * {
          const ScalarNode &sn = dag.sNodes[sid];
          if (sn.kind != ScalarNode::Leaf)
            return nullptr;
          const TensorNode &tn = dag.tNodes[sn.leaf];
          return (tn.kind == TensorNode::Const && tn.type == outTy) ? &tn : nullptr;
        };
        if (opcode == "add") {
          if (const TensorNode *c1 = matchesOutConst(args[1]);
              c1 && isZeroConst(*c1, true) && dag.sNodes[args[0]].type == elemType)
            return args[0];
          if (const TensorNode *c0 = matchesOutConst(args[0]);
              c0 && isZeroConst(*c0, true) && dag.sNodes[args[1]].type == elemType)
            return args[1];
          if (isa<IntegerType>(elemType)) {
            const ScalarNode sn1 = dag.sNodes[args[1]];
            if (sn1.kind == ScalarNode::Op && sn1.opcode == "neg" && sn1.args.size() == 1)
              return dag.internS({ScalarNode::Op, -1, "sub", elemType, {args[0], sn1.args[0]}});
          }
        } else if (opcode == "sub") {
          if (const TensorNode *c1 = matchesOutConst(args[1]);
              c1 && isZeroConst(*c1, false) && dag.sNodes[args[0]].type == elemType)
            return args[0];
          if (isa<IntegerType>(elemType)) {
            const ScalarNode sn1 = dag.sNodes[args[1]];
            if (sn1.kind == ScalarNode::Op && sn1.opcode == "neg" && sn1.args.size() == 1)
              return dag.internS({ScalarNode::Op, -1, "add", elemType, {args[0], sn1.args[0]}});
          }
        } else if (opcode == "mul") {
          if (const TensorNode *c1 = matchesOutConst(args[1]);
              c1 && isOneConst(*c1) && dag.sNodes[args[0]].type == elemType)
            return args[0];
          if (const TensorNode *c0 = matchesOutConst(args[0]);
              c0 && isOneConst(*c0) && dag.sNodes[args[1]].type == elemType)
            return args[1];
        }
      }
      return dag.internS({ScalarNode::Op, -1, opcode.str(), elemType, SmallVector<ScalarId, 3>(args.begin(), args.end())});
    };

    auto isRounding = [&](Operation *op) -> bool {
      StringRef name = op->getName().getStringRef();
      if (name == "stablehlo.convert" || name == "arith.extf" || name == "arith.truncf" ||
          name == "arith.sitofp" || name == "arith.fptosi" || isa<kernel::QuantizeOp>(op))
        return true;
      if (op->getNumResults() == 1 && op->getNumOperands() >= 1) {
        Type outElem = getElementTypeOrSelf(op->getResult(0).getType());
        for (Value in : op->getOperands())
          if (getElementTypeOrSelf(in.getType()) != outElem)
            return true;
      }
      return false;
    };

    auto getPermute = [&](Operation *op) -> std::optional<SmallVector<int64_t>> {
      if (auto tr = dyn_cast<stablehlo::TransposeOp>(op))
        return SmallVector<int64_t>(tr.getPermutation());
      if (isa<kernel::ReindexOp>(op)) {
        auto prog = op->getAttrOfType<DictionaryAttr>("program");
        auto steps = prog ? prog.getAs<ArrayAttr>("steps") : ArrayAttr();
        if (!steps || steps.size() != 1)
          return std::nullopt;
        auto st = dyn_cast<DictionaryAttr>(steps[0]);
        auto code = st ? st.getAs<StringAttr>("opcode") : StringAttr();
        if (!code || code.getValue() != "permute" || op->getNumOperands() != 1)
          return std::nullopt;
        auto rt = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        if (!rt || !rt.hasRank())
          return std::nullopt;
        int64_t rank = rt.getRank();
        auto params = prog.getAs<DictionaryAttr>("parameters");
        SmallVector<int64_t> perm;
        if (params)
          if (auto p = params.getAs<DenseI64ArrayAttr>("perm"))
            perm.assign(p.asArrayRef().begin(), p.asArrayRef().end());
        if (perm.empty()) {
          perm.resize(rank);
          for (int64_t i = 0; i < rank; ++i)
            perm[i] = rank - 1 - i;
        }
        if (int64_t(perm.size()) != rank)
          return std::nullopt;
        for (int64_t &ax : perm) {
          if (ax < 0)
            ax += rank;
          if (ax < 0 || ax >= rank)
            return std::nullopt;
        }
        return perm;
      }
      return std::nullopt;
    };

    auto isReindexLinear = [&](Operation *op) -> bool {
      if (!isa<kernel::ReindexOp>(op) || op->getNumResults() != 1)
        return false;
      auto prog = op->getAttrOfType<DictionaryAttr>("program");
      auto steps = prog ? prog.getAs<ArrayAttr>("steps") : ArrayAttr();
      if (!steps || steps.size() != 1)
        return false;
      auto st = dyn_cast<DictionaryAttr>(steps[0]);
      auto code = st ? st.getAs<StringAttr>("opcode") : StringAttr();
      if (!code || code.getValue() != "linear")
        return false;
      auto resTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (!resTy || !resTy.hasStaticShape())
        return false;
      if (op->getNumOperands() == 1)
        return true;
      if (op->getNumOperands() == 2) {
        auto dims = deviceLiteral(op->getOperand(1));
        auto sTy = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
        if (failed(dims) || !sTy || !sTy.hasStaticShape() || dims->size() != size_t(resTy.getRank()))
          return false;
        for (int64_t i = 0; i < resTy.getRank(); ++i)
          if (int64_t((*dims)[i]) != resTy.getDimSize(i))
            return false;
        return true;
      }
      return false;
    };

    struct AnalyzedProgram {
      SmallVector<TensorId> valExpr;
      SmallVector<int64_t> opToEffect;
      SmallVector<Operation *> effectOps;
      Operation *terminator = nullptr;
    };

    auto analyzeModule = [&](ModuleOp m, Program pr, const GraphIndex &idx, DictionaryAttr contractDict,
                             AnalyzedProgram &out) -> LogicalResult {
      out.valExpr.assign(idx.values.size(), -1);
      out.opToEffect.assign(idx.operations.size(), -1);
      llvm::DenseSet<Operation *> pinned;
      auto rules = m->getAttrOfType<ArrayAttr>("tsp.rules");
      if (!rules || rules.size() != idx.operations.size())
        return m.emitError("missing tsp.rules for optimization equivalence check");
      for (auto [i, op] : llvm::enumerate(idx.operations)) {
        if (auto r = dyn_cast<DictionaryAttr>(rules[i])) {
          auto effs = r.getAs<ArrayAttr>("effects");
          auto toks = r.getAs<ArrayAttr>("tokens");
          auto strat = r.getAs<StringAttr>("strategy");
          if ((effs && !effs.empty()) || (toks && !toks.empty()) || (strat && (strat == "read" || strat == "update")))
            pinned.insert(op);
        }
        StringRef n = op->getName().getStringRef();
        if (n == "tensor.extract" || n == "tensor.insert" || n == "tsp_struct.collective" ||
            n == "tsp_struct.serving" || n == "tsp_struct.random" || n == "tsp_struct.iterate" ||
            op->getNumRegions() > 0 || op->hasTrait<OpTrait::IsTerminator>())
          pinned.insert(op);
      }
      if (contractDict) {
        for (StringRef k : {"decisions", "guards"}) {
          if (auto arr = contractDict.getAs<ArrayAttr>(k)) {
            for (Attribute a : arr) {
              if (auto d = dyn_cast<DictionaryAttr>(a)) {
                if (auto nAttr = d.getAs<IntegerAttr>("node")) {
                  int64_t nid = nAttr.getInt();
                  if (nid < 0 || size_t(nid) >= idx.operations.size())
                    return m.emitError("out-of-bounds ") << k << " node id in lowering contract";
                  pinned.insert(idx.operations[nid]);
                }
              }
            }
          }
        }
        for (StringRef k : {"state_accesses", "communicator_accesses", "random_streams"}) {
          if (auto arr = contractDict.getAs<ArrayAttr>(k)) {
            for (Attribute a : arr) {
              if (auto row = dyn_cast<DenseI64ArrayAttr>(a); row && !row.empty()) {
                int64_t nid = row[0];
                if (nid < 0 || size_t(nid) >= idx.operations.size())
                  return m.emitError("out-of-bounds ") << k << " node id in lowering contract";
                pinned.insert(idx.operations[nid]);
              }
            }
          }
        }
      }

      for (BlockArgument arg : pr.entry.getArguments()) {
        TensorNode an;
        an.kind = TensorNode::Arg;
        an.index = arg.getArgNumber();
        an.type = arg.getType();
        out.valExpr[idx.ids.at(arg)] = dag.internT(std::move(an));
      }

      for (Operation &opRef : pr.entry.front()) {
        Operation *op = &opRef;
        int64_t opId = idx.nodes.at(op);
        if (op->hasTrait<OpTrait::IsTerminator>())
          out.terminator = op;
        if (pinned.contains(op)) {
          int64_t effIdx = out.effectOps.size();
          out.effectOps.push_back(op);
          out.opToEffect[opId] = effIdx;
          for (auto [ri, r] : llvm::enumerate(op->getResults())) {
            TensorNode en;
            en.kind = TensorNode::EffectRes;
            en.index = effIdx;
            en.subIndex = ri;
            en.type = r.getType();
            out.valExpr[idx.ids.at(r)] = dag.internT(std::move(en));
          }
          continue;
        }

        if (op->getNumResults() == 1) {
          Value res = op->getResult(0);
          StringRef opName = op->getName().getStringRef();
          auto resRt = dyn_cast<RankedTensorType>(res.getType());

          // 1. Constants (up to 4096 elems)
          if ((opName == "stablehlo.constant" || opName == "arith.constant" || isa<kernel::LiteralOp>(op)) &&
              resRt && resRt.hasStaticShape() && resRt.getNumElements() > 0 && resRt.getNumElements() <= 4096) {
            if (auto bits = deviceLiteral(res); succeeded(bits) && bits->size() == size_t(resRt.getNumElements())) {
              TensorNode cn;
              cn.kind = TensorNode::Const;
              cn.type = resRt;
              cn.bits = std::move(*bits);
              out.valExpr[idx.ids.at(res)] = dag.internT(std::move(cn));
              continue;
            }
          }

          // 2. Identity wrappers / static reshape / permute
          if (!isRounding(op)) {
            if ((opName == "stablehlo.reshape" && resRt && resRt.hasStaticShape() && op->getNumOperands() == 1) ||
                isReindexLinear(op)) {
              TensorId cur = out.valExpr[idx.ids.at(op->getOperand(0))];
              while (cur >= 0 && dag.tNodes[cur].kind == TensorNode::Reshape)
                cur = dag.tNodes[cur].operand;
              if (cur >= 0 && dag.tNodes[cur].type == res.getType()) {
                out.valExpr[idx.ids.at(res)] = cur;
              } else {
                TensorNode rn;
                rn.kind = TensorNode::Reshape;
                rn.operand = cur;
                rn.type = res.getType();
                out.valExpr[idx.ids.at(res)] = dag.internT(std::move(rn));
              }
              continue;
            }
            if (auto perm = getPermute(op)) {
              TensorId cur = out.valExpr[idx.ids.at(op->getOperand(0))];
              SmallVector<int64_t> comp(*perm);
              if (cur >= 0 && dag.tNodes[cur].kind == TensorNode::Permute &&
                  dag.tNodes[cur].perm.size() == comp.size()) {
                const auto &parentP = dag.tNodes[cur].perm;
                for (size_t i = 0; i < comp.size(); ++i)
                  comp[i] = parentP[comp[i]];
                cur = dag.tNodes[cur].operand;
              }
              bool id = true;
              for (int64_t i = 0; i < int64_t(comp.size()); ++i)
                id &= (comp[i] == i);
              if (id && cur >= 0 && dag.tNodes[cur].type == res.getType()) {
                out.valExpr[idx.ids.at(res)] = cur;
              } else {
                TensorNode pn;
                pn.kind = TensorNode::Permute;
                pn.operand = cur;
                pn.perm = std::move(comp);
                pn.type = res.getType();
                out.valExpr[idx.ids.at(res)] = dag.internT(std::move(pn));
              }
              continue;
            }
            if (auto bc = dyn_cast<stablehlo::BroadcastInDimOp>(op);
                bc && resRt && resRt.hasStaticShape() && bc.getOperand().getType() == res.getType()) {
              auto dims = bc.getBroadcastDimensions();
              bool id = true;
              for (size_t i = 0; i < dims.size(); ++i)
                id &= (dims[i] == int64_t(i));
              if (id) {
                out.valExpr[idx.ids.at(res)] = out.valExpr[idx.ids.at(bc.getOperand())];
                continue;
              }
            }
            if (opName == "stablehlo.convert" && op->getOperand(0).getType() == res.getType()) {
              out.valExpr[idx.ids.at(res)] = out.valExpr[idx.ids.at(op->getOperand(0))];
              continue;
            }
          }

          // 3. Static non-rounding scalar MapOp & elementwise StableHLO ops
          auto mapOp = dyn_cast<kernel::MapOp>(op);
          bool staticSimpleMap = false;
          StringRef mapProj;
          if (mapOp && !isRounding(op) && resRt && resRt.hasStaticShape() && resRt.getNumElements() > 0) {
            auto p = mapOp.getProgram();
            auto pj = p.getAs<StringAttr>("projection");
            auto pm = p.getAs<DictionaryAttr>("parameters");
            if (pj && (pj.getValue() == "trailing" || pj.getValue() == "equal") && (!pm || pm.empty())) {
              staticSimpleMap = true;
              mapProj = pj.getValue();
              Type resElem = resRt.getElementType();
              for (Value in : op->getOperands()) {
                auto iRt = dyn_cast<RankedTensorType>(in.getType());
                if (!iRt || !iRt.hasStaticShape() || iRt.getNumElements() <= 0 || iRt.getRank() > resRt.getRank() ||
                    iRt.getElementType() != resElem || (mapProj == "equal" && iRt.getShape() != resRt.getShape())) {
                  staticSimpleMap = false;
                  break;
                }
              }
              for (Attribute sa : p.getAs<ArrayAttr>("steps")) {
                auto sd = cast<DictionaryAttr>(sa);
                if (sd.getAs<StringAttr>("opcode") == "cast" || sd.getAs<TypeAttr>("type").getValue() != resElem) {
                  staticSimpleMap = false;
                  break;
                }
              }
            }
          }
          if (staticSimpleMap) {
            Type resElem = resRt.getElementType();
            SmallVector<ScalarId> terms;
            for (Value in : op->getOperands()) {
              TensorId tid = out.valExpr[idx.ids.at(in)];
              const TensorNode &tn = dag.tNodes[tid];
              if (tn.kind == TensorNode::ScalarMap &&
                  ((mapProj == "trailing" && tn.proj == "trailing") || tn.type == resRt)) {
                terms.push_back(tn.scalarRoot);
              } else {
                terms.push_back(dag.internS({ScalarNode::Leaf, tid, "", resElem, {}}));
              }
            }
            for (Attribute sa : mapOp.getProgram().getAs<ArrayAttr>("steps")) {
              auto sd = cast<DictionaryAttr>(sa);
              SmallVector<ScalarId, 3> stepArgs;
              for (int64_t r : sd.getAs<DenseI64ArrayAttr>("args").asArrayRef())
                stepArgs.push_back(terms[r]);
              terms.push_back(makeScalarStep(sd.getAs<StringAttr>("opcode").getValue(),
                                             sd.getAs<TypeAttr>("type").getValue(), stepArgs, resRt));
            }
            ScalarId root = terms[mapOp.getProgram().getAs<IntegerAttr>("result").getInt()];
            const ScalarNode &rn = dag.sNodes[root];
            if (rn.kind == ScalarNode::Leaf && dag.tNodes[rn.leaf].type == res.getType()) {
              out.valExpr[idx.ids.at(res)] = rn.leaf;
            } else {
              TensorNode mn;
              mn.kind = TensorNode::ScalarMap;
              mn.type = resRt;
              mn.proj = mapProj.str();
              mn.scalarRoot = root;
              out.valExpr[idx.ids.at(res)] = dag.internT(std::move(mn));
            }
            continue;
          }

          StringRef shloScalar;
          if (opName == "stablehlo.add") shloScalar = "add";
          else if (opName == "stablehlo.subtract") shloScalar = "sub";
          else if (opName == "stablehlo.multiply") shloScalar = "mul";
          else if (opName == "stablehlo.divide") shloScalar = "div";
          else if (opName == "stablehlo.negate") shloScalar = "neg";
          else if (opName == "stablehlo.logistic") shloScalar = "sigmoid";
          if (!shloScalar.empty() && !isRounding(op) && resRt && resRt.hasStaticShape() &&
              resRt.getNumElements() > 0 && llvm::all_of(op->getOperandTypes(), [&](Type t) { return t == resRt; })) {
            Type resElem = resRt.getElementType();
            SmallVector<ScalarId, 3> sArgs;
            for (Value in : op->getOperands()) {
              TensorId tid = out.valExpr[idx.ids.at(in)];
              const TensorNode &tn = dag.tNodes[tid];
              if (tn.kind == TensorNode::ScalarMap && tn.type == resRt)
                sArgs.push_back(tn.scalarRoot);
              else
                sArgs.push_back(dag.internS({ScalarNode::Leaf, tid, "", resElem, {}}));
            }
            ScalarId root = makeScalarStep(shloScalar, resElem, sArgs, resRt);
            const ScalarNode &rn = dag.sNodes[root];
            if (rn.kind == ScalarNode::Leaf && dag.tNodes[rn.leaf].type == res.getType()) {
              out.valExpr[idx.ids.at(res)] = rn.leaf;
            } else {
              TensorNode mn;
              mn.kind = TensorNode::ScalarMap;
              mn.type = resRt;
              mn.proj = "equal";
              mn.scalarRoot = root;
              out.valExpr[idx.ids.at(res)] = dag.internT(std::move(mn));
            }
            continue;
          }
        }

        // 4. Generic pure op fallback (exact op + attrs + resultTypes + operand ExprIds)
        TensorNode base;
        base.kind = TensorNode::PureOp;
        base.opName = op->getName().getStringRef().str();
        base.attrs = op->getAttrDictionary();
        base.resultTypes.assign(op->getResultTypes().begin(), op->getResultTypes().end());
        for (Value in : op->getOperands())
          base.operands.push_back(out.valExpr[idx.ids.at(in)]);
        for (auto [ri, r] : llvm::enumerate(op->getResults())) {
          TensorNode item = base;
          item.subIndex = ri;
          item.type = r.getType();
          out.valExpr[idx.ids.at(r)] = dag.internT(std::move(item));
        }
      }
      return success();
    };

    AnalyzedProgram preAn, curAn;
    auto preContract = preLowering.getAs<DictionaryAttr>("contract");
    auto curContract = record.getAs<DictionaryAttr>("contract");
    if (!preContract || !curContract)
      return module.emitError("missing lowering contract during opt_parent verification");
    if (failed(analyzeModule(preOpt, *preProg, *preIdx, preContract, preAn)) ||
        failed(analyzeModule(module, *program, index, curContract, curAn)))
      return failure();

    int64_t nextNestedSub = 0;
    int64_t nextNestedOp = 0;
    const int64_t nestedOpBase = int64_t(preAn.effectOps.size());
    auto regionsEquivalent = [&](Operation *preRoot, Operation *curRoot) -> bool {
      // Compare region bodies recursively using an explicit bijective SSA map for region-local values,
      // block arguments, and block successors, seeded by proved outer-value TensorId correspondence.
      llvm::DenseMap<Value, Value> preToCur;
      llvm::DenseMap<Value, Value> curToPre;
      llvm::DenseMap<Block *, Block *> blkPreToCur;
      llvm::DenseMap<Block *, Block *> blkCurToPre;
      SmallVector<std::pair<Value, Value>> nestedPairs;
      SmallVector<std::pair<Operation *, Operation *>> nestedOps;

      auto bindVal = [&](Value pv, Value cv) -> bool {
        if (pv.getType() != cv.getType())
          return false;
        auto itP = preToCur.find(pv);
        auto itC = curToPre.find(cv);
        if (itP != preToCur.end() || itC != curToPre.end())
          return itP != preToCur.end() && itC != curToPre.end() && itP->second == cv && itC->second == pv;
        preToCur[pv] = cv;
        curToPre[cv] = pv;
        nestedPairs.emplace_back(pv, cv);
        return true;
      };

      auto valuesMatch = [&](Value pv, Value cv) -> bool {
        if (pv.getType() != cv.getType())
          return false;
        auto itP = preToCur.find(pv);
        auto itC = curToPre.find(cv);
        if (itP != preToCur.end() || itC != curToPre.end())
          return itP != preToCur.end() && itC != curToPre.end() && itP->second == cv && itC->second == pv;
        auto pidIt = preIdx->ids.find(pv);
        auto cidIt = index.ids.find(cv);
        if (pidIt == preIdx->ids.end() || cidIt == index.ids.end())
          return false;
        TensorId preEid = preAn.valExpr[pidIt->second];
        TensorId curEid = curAn.valExpr[cidIt->second];
        return preEid >= 0 && curEid >= 0 && preEid == curEid;
      };

      auto checkRegion = [&](auto &&self, Region &pReg, Region &cReg) -> bool {
        if (pReg.getBlocks().size() != cReg.getBlocks().size())
          return false;
        SmallVector<Block *> addedBlocks;
        SmallVector<Value> addedVals;
        for (auto pIt = pReg.begin(), cIt = cReg.begin(); pIt != pReg.end(); ++pIt, ++cIt) {
          Block &pBlk = *pIt;
          Block &cBlk = *cIt;
          if (pBlk.getNumArguments() != cBlk.getNumArguments())
            return false;
          if (!blkPreToCur.try_emplace(&pBlk, &cBlk).second || !blkCurToPre.try_emplace(&cBlk, &pBlk).second)
            return false;
          addedBlocks.push_back(&pBlk);
          for (unsigned a = 0; a < pBlk.getNumArguments(); ++a) {
            if (!bindVal(pBlk.getArgument(a), cBlk.getArgument(a)))
              return false;
            addedVals.push_back(pBlk.getArgument(a));
          }
        }
        bool ok = true;
        for (auto pIt = pReg.begin(), cIt = cReg.begin(); pIt != pReg.end() && ok; ++pIt, ++cIt) {
          auto &pOps = pIt->getOperations();
          auto &cOps = cIt->getOperations();
          if (pOps.size() != cOps.size()) {
            ok = false;
            break;
          }
          for (auto poIt = pOps.begin(), coIt = cOps.begin(); poIt != pOps.end(); ++poIt, ++coIt) {
            Operation &pOp = *poIt;
            Operation &cOp = *coIt;
            if (pOp.getName() != cOp.getName() || pOp.getAttrDictionary() != cOp.getAttrDictionary() ||
                pOp.getResultTypes() != cOp.getResultTypes() || pOp.getNumOperands() != cOp.getNumOperands() ||
                pOp.getNumRegions() != cOp.getNumRegions() || pOp.getNumSuccessors() != cOp.getNumSuccessors()) {
              ok = false;
              break;
            }
            for (unsigned oi = 0; oi < pOp.getNumOperands(); ++oi) {
              if (!valuesMatch(pOp.getOperand(oi), cOp.getOperand(oi))) {
                ok = false;
                break;
              }
            }
            if (!ok)
              break;
            for (unsigned si = 0; si < pOp.getNumSuccessors(); ++si) {
              auto it = blkPreToCur.find(pOp.getSuccessor(si));
              if (it == blkPreToCur.end() || it->second != cOp.getSuccessor(si)) {
                ok = false;
                break;
              }
            }
            if (!ok)
              break;
            for (unsigned ri = 0; ri < pOp.getNumRegions(); ++ri) {
              if (!self(self, pOp.getRegion(ri), cOp.getRegion(ri))) {
                ok = false;
                break;
              }
            }
            if (!ok)
              break;
            nestedOps.emplace_back(&pOp, &cOp);
            for (unsigned vi = 0; vi < pOp.getNumResults(); ++vi) {
              if (!bindVal(pOp.getResult(vi), cOp.getResult(vi))) {
                ok = false;
                break;
              }
              addedVals.push_back(pOp.getResult(vi));
            }
            if (!ok)
              break;
          }
        }
        for (Value pv : llvm::reverse(addedVals)) {
          Value cv = preToCur.lookup(pv);
          preToCur.erase(pv);
          curToPre.erase(cv);
        }
        for (Block *pBlk : llvm::reverse(addedBlocks)) {
          Block *cBlk = blkPreToCur.lookup(pBlk);
          blkPreToCur.erase(pBlk);
          blkCurToPre.erase(cBlk);
        }
        return ok;
      };

      for (unsigned ri = 0; ri < preRoot->getNumRegions(); ++ri) {
        if (!checkRegion(checkRegion, preRoot->getRegion(ri), curRoot->getRegion(ri)))
          return false;
      }
      // Assign a globally unique matching TensorId to each verified nested value pair so downstream
      // precision/shape/bound contract checks cannot alias distinct nested values at -1.
      for (auto [pv, cv] : nestedPairs) {
        auto pidIt = preIdx->ids.find(pv);
        auto cidIt = index.ids.find(cv);
        if (pidIt == preIdx->ids.end() || cidIt == index.ids.end())
          continue;
        if (preAn.valExpr[pidIt->second] >= 0 || curAn.valExpr[cidIt->second] >= 0)
          continue;
        TensorNode nn;
        nn.kind = TensorNode::EffectRes;
        nn.index = -2 - nextNestedSub;
        nn.subIndex = nextNestedSub++;
        nn.type = pv.getType();
        TensorId nid = dag.internT(std::move(nn));
        preAn.valExpr[pidIt->second] = nid;
        curAn.valExpr[cidIt->second] = nid;
      }
      // Assign a globally unique matching effect/node id to each verified nested operation pair so
      // contract decision/guard/access checks referencing nested region ops resolve identically without
      // aliasing top-level pinned ops or unverified ops at -1.
      for (auto [pNested, cNested] : nestedOps) {
        auto pit = preIdx->nodes.find(pNested);
        auto cit = index.nodes.find(cNested);
        if (pit == preIdx->nodes.end() || cit == index.nodes.end())
          continue;
        if (preAn.opToEffect[pit->second] >= 0 || curAn.opToEffect[cit->second] >= 0)
          continue;
        int64_t nid = nestedOpBase + nextNestedOp++;
        preAn.opToEffect[pit->second] = nid;
        curAn.opToEffect[cit->second] = nid;
      }
      return true;
    };

    if (preAn.effectOps.size() != curAn.effectOps.size())
      return module.emitError("optimization changed effectful/pinned operation count");
    for (size_t k = 0; k < preAn.effectOps.size(); ++k) {
      Operation *pOp = preAn.effectOps[k], *cOp = curAn.effectOps[k];
      if (pOp->getName() != cOp->getName() || pOp->getAttrDictionary() != cOp->getAttrDictionary() ||
          pOp->getResultTypes() != cOp->getResultTypes() || pOp->getNumOperands() != cOp->getNumOperands() ||
          pOp->getNumRegions() != cOp->getNumRegions())
        return module.emitError("optimization changed effectful/pinned operation signature at effect ") << k;
      for (auto [pa, ca] : llvm::zip(pOp->getOperands(), cOp->getOperands())) {
        TensorId preEid = preAn.valExpr[preIdx->ids.at(pa)];
        TensorId curEid = curAn.valExpr[index.ids.at(ca)];
        if (preEid < 0 || curEid < 0 || preEid != curEid)
          return module.emitError("optimization changed operand of effectful/pinned operation ")
                 << cOp->getName().getStringRef();
      }
      if (pOp->getNumRegions() > 0 && !regionsEquivalent(pOp, cOp))
        return module.emitError("optimization altered region operation body ") << cOp->getName().getStringRef();
    }
    if (!preAn.terminator || !curAn.terminator ||
        preAn.terminator->getNumOperands() != curAn.terminator->getNumOperands())
      return module.emitError("optimization altered entry terminator");
    for (auto [pa, ca] : llvm::zip(preAn.terminator->getOperands(), curAn.terminator->getOperands())) {
      TensorId preEid = preAn.valExpr[preIdx->ids.at(pa)];
      TensorId curEid = curAn.valExpr[index.ids.at(ca)];
      if (preEid < 0 || curEid < 0 || preEid != curEid)
        return module.emitError("optimization changed entry output semantics relative to tsp.opt_parent");
    }

    // Verify tsp.lowering.contract preservation under value/node correspondence.
    if (curContract.get("revision") != preContract.get("revision") ||
        curContract.get("bindings") != preContract.get("bindings") ||
        (curContract.get("random_streams") != nullptr) != (preContract.get("random_streams") != nullptr))
      return module.emitError("optimization forged revision, bindings, or random stream presence in lowering contract");

    auto normalizeOpRows = [&](ArrayAttr arr, const AnalyzedProgram &an, const GraphIndex &idx, int64_t argCount,
                               bool isState, std::vector<std::vector<int64_t>> &outRows) -> LogicalResult {
      if (!arr)
        return success();
      for (Attribute a : arr) {
        auto d = dyn_cast<DenseI64ArrayAttr>(a);
        if (!d || d.empty())
          return module.emitError("malformed access tuple in lowering contract");
        int64_t rawNode = d[0];
        int64_t effIdx = (rawNode >= 0 && size_t(rawNode) < an.opToEffect.size()) ? an.opToEffect[rawNode] : -1;
        if (effIdx < 0)
          return module.emitError("access row references unpinned or out-of-bounds node ") << rawNode;
        std::vector<int64_t> row(d.asArrayRef().begin(), d.asArrayRef().end());
        row[0] = effIdx;
        if (isState && row.size() >= 3) {
          if (row[2] >= argCount) {
            int64_t localId = row[2] - argCount;
            if (localId < 0 || size_t(localId) >= an.valExpr.size())
              return module.emitError("out-of-bounds state resource value id in lowering contract");
            row[2] = argCount + an.valExpr[localId];
          }
        }
        outRows.push_back(std::move(row));
      }
      std::sort(outRows.begin(), outRows.end());
      return success();
    };
    for (auto [k, isState] : std::array<std::pair<StringRef, bool>, 3>{
             {{"state_accesses", true}, {"communicator_accesses", false}, {"random_streams", false}}}) {
      std::vector<std::vector<int64_t>> preRows, curRows;
      if (failed(normalizeOpRows(preContract.getAs<ArrayAttr>(k), preAn, *preIdx, preProg->entry.getNumArguments(),
                                 isState, preRows)) ||
          failed(normalizeOpRows(curContract.getAs<ArrayAttr>(k), curAn, index, program->entry.getNumArguments(),
                                 isState, curRows)))
        return failure();
      if (preRows != curRows)
        return module.emitError("optimization forged lowering contract ") << k;
    }

    auto normalizeDicts = [&](ArrayAttr arr, const AnalyzedProgram &an, const GraphIndex &idx,
                              std::vector<std::string> &outStrs) -> LogicalResult {
      if (!arr)
        return success();
      Builder b(module);
      for (Attribute a : arr) {
        auto d = dyn_cast<DictionaryAttr>(a);
        if (!d)
          return module.emitError("malformed dictionary entry in lowering contract");
        NamedAttrList norm(d);
        if (auto nAttr = d.getAs<IntegerAttr>("node")) {
          int64_t nid = nAttr.getInt();
          int64_t eff = (nid >= 0 && size_t(nid) < an.opToEffect.size()) ? an.opToEffect[nid] : -1;
          if (eff < 0)
            return module.emitError("contract decision/guard references invalid node ") << nid;
          norm.set("node", b.getI64IntegerAttr(eff));
        }
        for (StringRef vk : {"scale", "zero_point", "value", "predicate"}) {
          if (auto vAttr = d.getAs<IntegerAttr>(vk)) {
            int64_t vid = vAttr.getInt();
            if (vk == "zero_point" && vid == -1)
              continue;
            if (vid < 0 || size_t(vid) >= an.valExpr.size())
              return module.emitError("contract decision/guard references invalid value id ") << vid;
            norm.set(vk, b.getI64IntegerAttr(an.valExpr[vid]));
          }
        }
        std::string s;
        llvm::raw_string_ostream os(s);
        norm.getDictionary(module.getContext()).print(os);
        outStrs.push_back(std::move(s));
      }
      std::sort(outStrs.begin(), outStrs.end());
      return success();
    };
    for (StringRef k : {"decisions", "guards"}) {
      std::vector<std::string> preStrs, curStrs;
      if (failed(normalizeDicts(preContract.getAs<ArrayAttr>(k), preAn, *preIdx, preStrs)) ||
          failed(normalizeDicts(curContract.getAs<ArrayAttr>(k), curAn, index, curStrs)))
        return failure();
      if (preStrs != curStrs)
        return module.emitError("optimization forged lowering contract ") << k;
    }

    // Verify precision preservation (reject forged sensitive flags / modes / dropped entries).
    auto prePrec = preContract.getAs<ArrayAttr>("precision");
    auto curPrec = curContract.getAs<ArrayAttr>("precision");
    if (bool(prePrec) != bool(curPrec))
      return module.emitError("optimization altered precision contract presence");
    if (prePrec && curPrec) {
      std::map<TensorId, std::set<std::pair<std::string, bool>>> allowedPrecByExpr;
      std::set<TensorId> prePrecExprs;
      std::map<unsigned, std::pair<std::string, bool>> argPrec;
      for (Attribute a : prePrec) {
        auto d = dyn_cast<DictionaryAttr>(a);
        auto vAttr = d ? d.getAs<IntegerAttr>("value") : IntegerAttr();
        auto mAttr = d ? d.getAs<StringAttr>("mode") : StringAttr();
        auto sAttr = d ? d.getAs<BoolAttr>("sensitive") : BoolAttr();
        if (!d || d.size() != 3 || !vAttr || !mAttr || !sAttr || vAttr.getInt() < 0 ||
            size_t(vAttr.getInt()) >= preIdx->values.size())
          return module.emitError("malformed pre-opt precision record");
        TensorId eid = preAn.valExpr[vAttr.getInt()];
        auto spec = std::make_pair(mAttr.getValue().str(), sAttr.getValue());
        allowedPrecByExpr[eid].insert(spec);
        prePrecExprs.insert(eid);
        if (auto ba = dyn_cast<BlockArgument>(preIdx->values[vAttr.getInt()]);
            ba && ba.getOwner() == &preProg->entry.front())
          argPrec[ba.getArgNumber()] = spec;
      }
      llvm::DenseSet<int64_t> seenCurPrec;
      for (Attribute a : curPrec) {
        auto d = dyn_cast<DictionaryAttr>(a);
        auto vAttr = d ? d.getAs<IntegerAttr>("value") : IntegerAttr();
        auto mAttr = d ? d.getAs<StringAttr>("mode") : StringAttr();
        auto sAttr = d ? d.getAs<BoolAttr>("sensitive") : BoolAttr();
        if (!d || d.size() != 3 || !vAttr || !mAttr || !sAttr || vAttr.getInt() < 0 ||
            size_t(vAttr.getInt()) >= index.values.size() || !seenCurPrec.insert(vAttr.getInt()).second)
          return module.emitError("malformed or duplicate post-opt precision record");
        TensorId eid = curAn.valExpr[vAttr.getInt()];
        auto spec = std::make_pair(mAttr.getValue().str(), sAttr.getValue());
        auto it = allowedPrecByExpr.find(eid);
        if (it == allowedPrecByExpr.end() || !it->second.count(spec))
          return module.emitError("optimization forged precision contract for value ") << vAttr.getInt();
        if (auto ba = dyn_cast<BlockArgument>(index.values[vAttr.getInt()]);
            ba && ba.getOwner() == &program->entry.front()) {
          auto ait = argPrec.find(ba.getArgNumber());
          if (ait == argPrec.end() || ait->second != spec)
            return module.emitError("optimization forged precision contract on argument ") << ba.getArgNumber();
        }
      }
      for (size_t vid = 0; vid < index.values.size(); ++vid)
        if (prePrecExprs.count(curAn.valExpr[vid]) && !seenCurPrec.contains(int64_t(vid)))
          return module.emitError("optimization dropped precision contract entry for value ") << vid;
    }

    for (StringRef k : {"shapes", "integer_bounds", "container_values", "integer_values"}) {
      auto preArr = preContract.getAs<ArrayAttr>(k);
      auto curArr = curContract.getAs<ArrayAttr>(k);
      if (!preArr && !curArr)
        continue;
      if (!preArr || !curArr)
        return module.emitError("optimization altered lowering contract ") << k;
      std::map<TensorId, std::set<std::vector<int64_t>>> allowed;
      std::set<TensorId> covered;
      for (Attribute a : preArr) {
        auto d = dyn_cast<DenseI64ArrayAttr>(a);
        if (!d || d.empty() || d[0] < 0 || size_t(d[0]) >= preIdx->values.size())
          return module.emitError("malformed pre-opt contract ") << k;
        TensorId eid = preAn.valExpr[d[0]];
        std::vector<int64_t> tail(d.asArrayRef().begin() + 1, d.asArrayRef().end());
        allowed[eid].insert(std::move(tail));
        covered.insert(eid);
      }
      llvm::DenseSet<int64_t> seenCur;
      for (Attribute a : curArr) {
        auto d = dyn_cast<DenseI64ArrayAttr>(a);
        if (!d || d.empty() || d[0] < 0 || size_t(d[0]) >= index.values.size() || !seenCur.insert(d[0]).second)
          return module.emitError("malformed or duplicate post-opt contract ") << k;
        TensorId eid = curAn.valExpr[d[0]];
        std::vector<int64_t> tail(d.asArrayRef().begin() + 1, d.asArrayRef().end());
        auto it = allowed.find(eid);
        if (it == allowed.end() || !it->second.count(tail))
          return module.emitError("optimization forged contract ") << k << " for value " << d[0];
      }
      for (size_t vid = 0; vid < index.values.size(); ++vid)
        if (covered.count(curAn.valExpr[vid]) && !seenCur.contains(int64_t(vid)))
          return module.emitError("optimization dropped contract ") << k << " for surviving value " << vid;
    }

    return success();
  }
  Block contents;
  llvm::MemoryBufferRef buffer(bytes.getValue(), "semantic predecessor");
  ParserConfig config(module.getContext(), /*verifyAfterParse=*/false);
  if (!isBytecode(buffer) || failed(readBytecodeFile(buffer, &contents, config)) ||
      !llvm::hasSingleElement(contents) || !isa<ModuleOp>(contents.front()))
    return module.emitError("invalid structured lowering predecessor");
  auto parent = cast<ModuleOp>(contents.front());
  auto old = Program::read(parent);
  int64_t distance = program->level == Level::Distributed ? 2 : 1;
  if (failed(old) || old->level != Level::Semantic || old->source != program->source ||
      old->entry.getSymName() != program->entry.getSymName() || old->revision != program->revision - distance ||
      failed(verify(parent)))
    return module.emitError("stale structured lowering predecessor");
  auto source = GraphIndex::build(parent);
  if (failed(source))
    return failure();
  auto facts = contract(parent, *source);
  if (failed(facts) || *facts != record.get("contract"))
    return module.emitError("inconsistent structured semantic obligations");
  for (NamedAttribute attr : parent->getAttrs()) {
    StringRef key = attr.getName().getValue();
    if ((key.starts_with("tsp_source.") || key == "tsp.constraints") && module->getAttr(key) != attr.getValue())
      return module.emitError("changed structured source binding ") << key;
  }
  if (failed(convert(parent)))
    return failure();
  auto prior = parent.getOps<func::FuncOp>(), current = module.getOps<func::FuncOp>();
  if (std::distance(prior.begin(), prior.end()) != std::distance(current.begin(), current.end()))
    return module.emitError("changed structured function count");
  for (auto [a, b] : llvm::zip(prior, current))
    if (!OperationEquivalence::isEquivalentTo(a, b, OperationEquivalence::Flags::IgnoreLocations))
      return b.emitOpError("structured operation, dependency or result differs from the checked source");
  return success();
}
} // namespace tspc::ir
