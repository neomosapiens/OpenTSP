#include "tspc/IR/DistributedFeasibility.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace tspc::ir;

namespace {

std::optional<TensorShardingSpec> parseSharding(const json::Object *obj) {
  if (!obj)
    return std::nullopt;
  TensorShardingSpec sh;
  if (auto k = obj->getString("kind")) {
    if (*k == "replica")
      sh.kind = ShardingKind::Replica;
    else if (*k == "partial")
      sh.kind = ShardingKind::Partial;
    else
      sh.kind = ShardingKind::Complete;
  }
  if (auto rks = obj->getArray("ranks"))
    for (const json::Value &v : *rks)
      sh.ranks.push_back(v.getAsInteger().value_or(0));
  if (auto cnts = obj->getArray("counts"))
    for (const json::Value &v : *cnts)
      sh.counts.push_back(v.getAsInteger().value_or(0));
  sh.total = obj->getInteger("total").value_or(0);
  sh.replicaEqual = obj->getBoolean("equal").value_or(false);
  if (auto c = obj->getString("combine"))
    sh.partialCombine = c->str();
  if (auto t = obj->getString("tree"))
    sh.partialTree = t->str();
  if (auto rem = obj->getArray("remaining_axes"))
    for (const json::Value &v : *rem)
      if (auto s = v.getAsString())
        sh.remainingAxes.push_back(s->str());
  return sh;
}

CollectiveOpSpec parseCollective(const json::Object &obj) {
  CollectiveOpSpec c;
  if (auto op = obj.getString("op"))
    c.op = op->str();
  c.communicator = obj.getInteger("communicator").value_or(0);
  c.sequence = obj.getInteger("sequence").value_or(0);
  if (auto rks = obj.getArray("ranks"))
    for (const json::Value &v : *rks)
      c.ranks.push_back(v.getAsInteger().value_or(0));
  if (auto cnts = obj.getArray("counts"))
    for (const json::Value &v : *cnts)
      c.counts.push_back(v.getAsInteger().value_or(0));
  if (auto k = obj.getString("kind"))
    c.kind = k->str();
  if (auto t = obj.getString("tree"))
    c.tree = t->str();
  if (auto a = obj.getString("algo"))
    c.algo = a->str();
  return c;
}

DistributedGraphSpec parseGraphSpec(const json::Object &obj) {
  DistributedGraphSpec spec;
  if (auto meshObj = obj.getObject("mesh")) {
    if (auto axes = meshObj->getArray("axes")) {
      for (const json::Value &av : *axes) {
        if (auto ao = av.getAsObject()) {
          MeshAxisSpec ax;
          if (auto nm = ao->getString("name"))
            ax.name = nm->str();
          ax.size = ao->getInteger("size").value_or(1);
          spec.mesh.axes.push_back(std::move(ax));
        }
      }
    }
    if (auto bind = meshObj->getArray("binding")) {
      for (const json::Value &bv : *bind)
        spec.mesh.binding.push_back(bv.getAsInteger().value_or(0));
    }
  }
  if (auto ins = obj.getArray("inputs")) {
    for (const json::Value &iv : *ins) {
      if (auto io = iv.getAsObject()) {
        DistInputSpec in;
        in.id = io->getInteger("id").value_or(0);
        in.bytes = io->getInteger("bytes").value_or(0);
        in.owner = io->getInteger("owner").value_or(0);
        in.replica = io->getBoolean("replica").value_or(false);
        in.sharding = parseSharding(io->getObject("sharding"));
        spec.inputs.push_back(std::move(in));
      }
    }
  }
  if (auto ops = obj.getArray("ops")) {
    for (const json::Value &ov : *ops) {
      if (auto oo = ov.getAsObject()) {
        DistOpSpec op;
        op.id = oo->getInteger("id").value_or(0);
        if (auto k = oo->getString("kind"))
          op.kind = k->str();
        if (auto oprs = oo->getArray("operands"))
          for (const json::Value &v : *oprs)
            op.operands.push_back(v.getAsInteger().value_or(0));
        if (auto ress = oo->getArray("results")) {
          for (const json::Value &rv : *ress) {
            if (auto ro = rv.getAsObject()) {
              DistResultSpec r;
              r.id = ro->getInteger("id").value_or(0);
              r.bytes = ro->getInteger("bytes").value_or(0);
              r.sharding = parseSharding(ro->getObject("sharding"));
              op.results.push_back(std::move(r));
            }
          }
        }
        op.pinnedRank = oo->getInteger("pinned_rank").value_or(-1);
        op.nonlinear = oo->getBoolean("nonlinear").value_or(false);
        op.softmaxAxis = oo->getInteger("softmax_axis").value_or(-1);
        op.globalSoftmaxReduced = oo->getBoolean("global_softmax_reduced").value_or(false);
        op.stateResource = oo->getInteger("state_resource").value_or(-1);
        op.stateVersion = oo->getInteger("state_version").value_or(-1);
        if (auto co = oo->getObject("collective"))
          op.collective = parseCollective(*co);
        spec.ops.push_back(std::move(op));
      }
    }
  }
  if (auto outs = obj.getArray("outputs")) {
    for (const json::Value &ov : *outs) {
      if (auto oo = ov.getAsObject())
        spec.outputs.push_back({oo->getInteger("val_id").value_or(0), oo->getInteger("rank").value_or(0)});
    }
  }
  if (auto pins = obj.getArray("hard_pins")) {
    for (const json::Value &pv : *pins) {
      if (auto pa = pv.getAsArray(); pa && pa->size() == 2)
        spec.hardPins.push_back({(*pa)[0].getAsInteger().value_or(0), (*pa)[1].getAsInteger().value_or(0)});
    }
  }
  spec.stages = obj.getInteger("stages").value_or(1);
  if (auto cs = obj.getArray("call_schedule")) {
    for (const json::Value &cv : *cs) {
      if (auto co = cv.getAsObject()) {
        CallScheduleEntry e;
        e.callId = co->getInteger("call_id").value_or(0);
        if (auto reg = co->getString("region"))
          e.region = reg->str();
        e.allocId = co->getInteger("alloc_id").value_or(0);
        e.stateGen = co->getInteger("state_gen").value_or(0);
        if (auto preds = co->getArray("predecessor_calls"))
          for (const json::Value &p : *preds)
            e.predecessorCalls.push_back(p.getAsInteger().value_or(0));
        spec.callSchedule.push_back(std::move(e));
      }
    }
  }
  return spec;
}

json::Value collectiveToJson(const CollectiveOpSpec &c) {
  json::Array rks, cnts;
  for (int64_t r : c.ranks)
    rks.push_back(r);
  for (int64_t n : c.counts)
    cnts.push_back(n);
  return json::Object{
      {"op", c.op},           {"communicator", c.communicator}, {"sequence", c.sequence},
      {"ranks", std::move(rks)}, {"counts", std::move(cnts)},      {"kind", c.kind},
      {"tree", c.tree},       {"algo", c.algo},
  };
}

} // namespace

int main() {
  auto inputOrErr = MemoryBuffer::getSTDIN();
  if (!inputOrErr) {
    errs() << "tspc-dist-check: cannot read stdin\n";
    return 1;
  }
  auto parsed = json::parse((*inputOrErr)->getBuffer());
  if (!parsed) {
    errs() << "tspc-dist-check: invalid JSON: " << toString(parsed.takeError()) << "\n";
    return 1;
  }
  auto *root = parsed->getAsObject();
  if (!root)
    return 1;
  StringRef mode = root->getString("mode").value_or("");

  if (mode == "plan_and_verify") {
    DistributedGraphSpec spec = parseGraphSpec(*root);
    DistributedPlanResult res = planDistributedGraph(spec);
    json::Array placeArr, txArr, collArr, csArr;
    for (int64_t r : res.placement)
      placeArr.push_back(r);
    for (const auto &t : res.transfers) {
      txArr.push_back(json::Object{
          {"val_id", t.valId},
          {"from_rank", t.fromRank},
          {"to_rank", t.toRank},
          {"dst_op", t.dstOp},
          {"dst_slot", t.dstSlot},
          {"bytes", t.bytes},
      });
    }
    for (const auto &c : res.collectives)
      collArr.push_back(collectiveToJson(c));
    for (const auto &cs : res.callSchedule) {
      json::Array preds;
      for (int64_t p : cs.predecessorCalls)
        preds.push_back(p);
      csArr.push_back(json::Object{
          {"call_id", cs.callId},
          {"region", cs.region},
          {"alloc_id", cs.allocId},
          {"state_gen", cs.stateGen},
          {"predecessor_calls", std::move(preds)},
      });
    }
    json::Object out{
        {"verdict", verdictName(res.verdict)},
        {"diagnostic", res.diagnostic},
        {"used_chips", res.usedChips},
        {"placement", std::move(placeArr)},
        {"transfers", std::move(txArr)},
        {"collectives", std::move(collArr)},
        {"call_schedule", std::move(csArr)},
        {"reconstruction_verified", res.reconstructionVerified},
        {"communicator_verified", res.communicatorVerified},
    };
    outs() << json::Value(std::move(out)) << "\n";
    return 0;
  }

  if (mode == "verify_reconstruction") {
    auto *specObj = root->getObject("spec");
    auto *candObj = root->getObject("candidate");
    if (!specObj || !candObj)
      return 1;
    DistributedGraphSpec spec = parseGraphSpec(*specObj);
    DistributedPlanResult cand;
    cand.usedChips = candObj->getInteger("used_chips").value_or(0);
    if (auto pl = candObj->getArray("placement"))
      for (const json::Value &v : *pl)
        cand.placement.push_back(v.getAsInteger().value_or(0));
    if (auto txs = candObj->getArray("transfers")) {
      for (const json::Value &tv : *txs) {
        if (auto to = tv.getAsObject()) {
          cand.transfers.push_back({
              to->getInteger("val_id").value_or(0),
              to->getInteger("from_rank").value_or(0),
              to->getInteger("to_rank").value_or(0),
              to->getInteger("dst_op").value_or(-1),
              to->getInteger("dst_slot").value_or(-1),
              to->getInteger("bytes").value_or(0),
          });
        }
      }
    }
    if (auto colls = candObj->getArray("collectives")) {
      for (const json::Value &cv : *colls)
        if (auto co = cv.getAsObject())
          cand.collectives.push_back(parseCollective(*co));
    } else {
      for (const auto &op : spec.ops)
        if (op.collective)
          cand.collectives.push_back(*op.collective);
    }
    cand.callSchedule = spec.callSchedule;
    std::string reason;
    bool ok = verifyDistributedReconstruction(spec, cand, reason);
    outs() << json::Value(json::Object{{"valid", ok}, {"reason", reason}}) << "\n";
    return 0;
  }

  if (mode == "verify_deadlock") {
    int64_t numRanks = root->getInteger("ranks").value_or(0);
    std::vector<std::vector<CommunicatorCallSpec>> progs;
    if (auto pa = root->getArray("programs")) {
      for (const json::Value &rv : *pa) {
        std::vector<CommunicatorCallSpec> rprog;
        if (auto ra = rv.getAsArray()) {
          for (const json::Value &cv : *ra) {
            if (auto co = cv.getAsObject()) {
              CommunicatorCallSpec cs;
              cs.communicator = co->getInteger("communicator").value_or(0);
              cs.sequence = co->getInteger("sequence").value_or(0);
              if (auto op = co->getString("op"))
                cs.op = op->str();
              if (auto rks = co->getArray("ranks"))
                for (const json::Value &v : *rks)
                  cs.ranks.push_back(v.getAsInteger().value_or(0));
              cs.creditsNeeded = co->getInteger("credits_needed").value_or(0);
              cs.creditPool = co->getInteger("credit_pool").value_or(-1);
              cs.creditCap = co->getInteger("credit_cap").value_or(0);
              rprog.push_back(std::move(cs));
            }
          }
        }
        progs.push_back(std::move(rprog));
      }
    }
    std::string reason;
    bool ok = verifyCommunicatorProgress(numRanks, progs, reason);
    outs() << json::Value(json::Object{{"valid", ok}, {"reason", reason}}) << "\n";
    return 0;
  }

  if (mode == "solve_feedback") {
    DistributedFeasibilityQuery q;
    if (auto ops = root->getArray("ops")) {
      for (const json::Value &ov : *ops) {
        if (auto oo = ov.getAsObject()) {
          FeedbackOpSpec op;
          op.id = oo->getInteger("id").value_or(0);
          if (auto oprs = oo->getArray("operands"))
            for (const json::Value &v : *oprs)
              op.operands.push_back(v.getAsInteger().value_or(0));
          op.resultBytes = oo->getInteger("result_bytes").value_or(0);
          op.weightBytes = oo->getInteger("weight_bytes").value_or(0);
          op.pinnedRank = oo->getInteger("pinned_rank").value_or(-1);
          q.ops.push_back(std::move(op));
        }
      }
    }
    q.numRanks = root->getInteger("num_ranks").value_or(1);
    if (auto ip = root->getArray("initial_placement"))
      for (const json::Value &v : *ip)
        q.initialPlacement.push_back(v.getAsInteger().value_or(0));
    q.chipSramBytes = root->getInteger("chip_sram_bytes").value_or(0);
    q.rxDepth = root->getInteger("rx_depth").value_or(4);
    if (auto pins = root->getArray("hard_pins"))
      for (const json::Value &pv : *pins)
        if (auto pa = pv.getAsArray(); pa && pa->size() == 2)
          q.hardPins.push_back({(*pa)[0].getAsInteger().value_or(0), (*pa)[1].getAsInteger().value_or(0)});
    if (auto conf = root->getArray("same_chip_conflicts"))
      for (const json::Value &cv : *conf)
        if (auto ca = cv.getAsArray(); ca && ca->size() == 2)
          q.sameChipConflicts.push_back({(*ca)[0].getAsInteger().value_or(0), (*ca)[1].getAsInteger().value_or(0)});
    q.mandatoryOnly = root->getBoolean("mandatory_only").value_or(false);
    q.searchBudget = root->getInteger("search_budget").value_or(0);

    DistributedFeasibilityResult res = solveDistributedFeasibility(q);
    json::Array plArr, fbArr;
    for (int64_t r : res.placement)
      plArr.push_back(r);
    for (const auto &fb : res.feedbackHistory) {
      fbArr.push_back(json::Object{
          {"attempt", fb.attempt},
          {"owner", fb.owner},
          {"reason", fb.reason},
          {"violated_limit", fb.violatedChip},
          {"needed", fb.needed},
          {"available", fb.available},
      });
    }
    json::Value certVal(nullptr);
    if (res.certificate) {
      certVal = json::Object{
          {"kind", res.certificate->kind},
          {"required_bytes", res.certificate->requiredBytes},
          {"available_bytes", res.certificate->availableBytes},
          {"explored_states", res.certificate->exploredStates},
          {"detail", res.certificate->detail},
      };
    }
    outs() << json::Value(json::Object{
                  {"verdict", verdictName(res.verdict)},
                  {"placement", std::move(plArr)},
                  {"repartition_rounds", res.repartitionRounds},
                  {"memoized_conflicts", res.memoizedConflicts},
                  {"feedback_history", std::move(fbArr)},
                  {"used_mandatory", res.usedMandatory},
                  {"budget_exhausted", res.budgetExhausted},
                  {"certificate", std::move(certVal)},
                  {"reason", res.reason},
              })
           << "\n";
    return 0;
  }

  errs() << "tspc-dist-check: unknown mode '" << mode << "'\n";
  return 1;
}
