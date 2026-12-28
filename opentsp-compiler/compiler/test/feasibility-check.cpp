#include "tspc/IR/Feasibility.h"
#include "tspc/Sched/Machine.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace tspc::ir;

namespace {

std::optional<ImpossibilityCertificate> parseCert(const json::Object *obj) {
  if (!obj)
    return std::nullopt;
  ImpossibilityCertificate cert;
  if (auto k = obj->getString("kind"))
    cert.kind = k->str();
  cert.requiredBytes = obj->getInteger("required_bytes").value_or(0);
  cert.availableBytes = obj->getInteger("available_bytes").value_or(0);
  cert.exploredStates = obj->getInteger("explored_states").value_or(0);
  if (auto d = obj->getString("detail"))
    cert.detail = d->str();
  return cert;
}

json::Value certToJson(const std::optional<ImpossibilityCertificate> &cert) {
  if (!cert)
    return json::Value(nullptr);
  return json::Object{
      {"kind", cert->kind},
      {"required_bytes", cert->requiredBytes},
      {"available_bytes", cert->availableBytes},
      {"explored_states", cert->exploredStates},
      {"detail", cert->detail},
  };
}

SlotQuery parseSlotQuery(const json::Object &obj) {
  SlotQuery q;
  if (auto deps = obj.getArray("deps")) {
    for (const json::Value &rowVal : *deps) {
      std::vector<int64_t> row;
      if (auto arr = rowVal.getAsArray())
        for (const json::Value &v : *arr)
          row.push_back(v.getAsInteger().value_or(0));
      q.deps.push_back(std::move(row));
    }
  }
  q.slots = obj.getInteger("slots").value_or(0);
  if (auto masks = obj.getArray("masks"))
    for (const json::Value &v : *masks)
      q.masks.push_back(uint64_t(v.getAsInteger().value_or(0)));
  if (auto eff = obj.getArray("effectful"))
    for (const json::Value &v : *eff)
      q.effectful.push_back(v.getAsBoolean().value_or(false));
  if (auto outs = obj.getArray("outputs"))
    for (const json::Value &v : *outs)
      q.outputs.push_back(v.getAsInteger().value_or(0));
  if (auto wts = obj.getArray("weights"))
    for (const json::Value &v : *wts)
      q.weights.push_back(v.getAsInteger().value_or(0));
  q.allowReplay = obj.getBoolean("allow_replay").value_or(true);
  q.useMandatory = obj.getBoolean("use_mandatory").value_or(true);
  q.optionalBudget = obj.getInteger("optional_budget").value_or(0);
  q.hardBudget = obj.getInteger("hard_budget").value_or(0);
  return q;
}

std::vector<SlotStep> parseSteps(const json::Object &obj) {
  std::vector<SlotStep> steps;
  if (auto arr = obj.getArray("steps")) {
    for (const json::Value &item : *arr) {
      if (auto o = item.getAsObject()) {
        SlotStep st;
        st.isDrop = o->getString("op").value_or("") == "drop";
        st.node = o->getInteger("node").value_or(-1);
        st.slot = o->getInteger("slot").value_or(-1);
        steps.push_back(st);
      }
    }
  }
  return steps;
}

json::Object slotSolToJson(const SlotSolution &sol) {
  json::Array stepsArr;
  for (const SlotStep &st : sol.steps) {
    stepsArr.push_back(json::Object{
        {"op", st.isDrop ? "drop" : "emit"},
        {"node", st.node},
        {"slot", st.slot},
    });
  }
  return json::Object{
      {"verdict", verdictName(sol.verdict)},
      {"steps", std::move(stepsArr)},
      {"certificate", certToJson(sol.certificate)},
      {"explored_states", sol.exploredStates},
      {"optional_stalled", sol.optionalStalled},
      {"used_mandatory", sol.usedMandatory},
      {"used_replay", sol.usedReplay},
      {"budget_exhausted", sol.budgetExhausted},
      {"reason", sol.reason},
  };
}

CausalQuery parseCausalQuery(const json::Object &obj) {
  CausalQuery q;
  q.revealStep = obj.getInteger("reveal_step").value_or(1);
  if (auto branches = obj.getArray("branches")) {
    for (const json::Value &bv : *branches) {
      if (auto bo = bv.getAsObject()) {
        CausalBranch b;
        b.name = bo->getString("name").value_or("").str();
        if (auto masks = bo->getArray("offline_masks"))
          for (const json::Value &mv : *masks)
            b.offlineMasks.push_back(mv.getAsInteger().value_or(0));
        if (auto avail = bo->getArray("input_available_step"))
          for (const json::Value &av : *avail)
            b.inputAvailableStep.push_back(av.getAsInteger().value_or(0));
        if (auto acts = bo->getArray("actions")) {
          for (const json::Value &actv : *acts) {
            if (auto ao = actv.getAsObject()) {
              CausalAction a;
              a.step = ao->getInteger("step").value_or(0);
              if (auto reqs = ao->getArray("required_inputs"))
                for (const json::Value &rv : *reqs)
                  a.requiredInputs.push_back(rv.getAsInteger().value_or(-1));
              b.actions.push_back(std::move(a));
            }
          }
        }
        q.branches.push_back(std::move(b));
      }
    }
  }
  return q;
}

} // namespace

int main() {
  auto buf = MemoryBuffer::getSTDIN();
  if (!buf) {
    errs() << "tspc-feasibility-check: cannot read stdin\n";
    return 1;
  }
  Expected<json::Value> parsed = json::parse((*buf)->getBuffer());
  if (!parsed) {
    errs() << "tspc-feasibility-check: invalid JSON: " << toString(parsed.takeError()) << "\n";
    return 1;
  }
  auto *root = parsed->getAsObject();
  if (!root) {
    errs() << "tspc-feasibility-check: expected JSON object\n";
    return 1;
  }
  StringRef mode = root->getString("mode").value_or("");
  json::Object out;

  if (mode == "slot") {
    out = slotSolToJson(solveSlotModel(parseSlotQuery(*root)));
  } else if (mode == "slot_batch") {
    json::Array results;
    if (auto cases = root->getArray("cases")) {
      for (const json::Value &c : *cases) {
        if (auto co = c.getAsObject())
          results.push_back(slotSolToJson(solveSlotModel(parseSlotQuery(*co))));
      }
    }
    out["results"] = std::move(results);
  } else if (mode == "verify_slot") {
    std::string err;
    bool ok = verifySlotWitness(parseSlotQuery(*root), parseSteps(*root), err);
    out["valid"] = ok;
    out["error"] = err;
  } else if (mode == "causal") {
    CausalSolution sol = solveCausalStrategy(parseCausalQuery(*root));
    out["verdict"] = verdictName(sol.verdict);
    out["common_offline_layout"] = sol.commonOfflineLayout;
    json::Array chosen;
    for (int64_t l : sol.chosenOfflineLayouts)
      chosen.push_back(l);
    out["chosen_offline_layouts"] = std::move(chosen);
    out["certificate"] = certToJson(sol.certificate);
    out["reason"] = sol.reason;
  } else if (mode == "verify_causal") {
    CausalQuery q = parseCausalQuery(*root);
    CausalSolution cand;
    if (auto arr = root->getArray("chosen_offline_layouts"))
      for (const json::Value &v : *arr)
        cand.chosenOfflineLayouts.push_back(v.getAsInteger().value_or(-1));
    std::string err;
    bool ok = verifyCausalStrategy(q, cand, err);
    out["valid"] = ok;
    out["error"] = err;
  } else if (mode == "validate_certificate") {
    bool budgetExhausted = root->getBoolean("budget_exhausted").value_or(false);
    auto cert = parseCert(root->getObject("certificate"));
    std::optional<SlotQuery> sq;
    if (auto *sqObj = root->getObject("slot_query"))
      sq = parseSlotQuery(*sqObj);
    std::optional<CausalQuery> cq;
    if (auto *cqObj = root->getObject("causal_query"))
      cq = parseCausalQuery(*cqObj);
    std::optional<ByteQuery> bq;
    if (auto *bqObj = root->getObject("byte_query")) {
      // The capacity is the named machine's own, never a figure from the request.
      std::string machineError;
      StringRef machine = bqObj->getString("machine").value_or("");
      if (machine.empty() || !tspc::sched::loadMachine(tspc::sched::defaultMachinePath(machine), machineError)) {
        errs() << "tspc-feasibility-check: byte_query needs a known machine: " << machineError << "\n";
        return 1;
      }
      const auto &g = tspc::sched::geometry();
      bq.emplace();
      bq->capacityBytes = 2LL * g.PresentPerHemi * g.SliceWords * g.VL;
      if (auto *items = bqObj->getArray("pinned_bytes"))
        for (const json::Value &v : *items)
          bq->pinnedBytes.push_back(v.getAsInteger().value_or(0));
    }
    std::string err;
    bool ok = cert.has_value() && validateCertificate(*cert, budgetExhausted, err, sq ? &*sq : nullptr,
                                                      cq ? &*cq : nullptr, bq ? &*bq : nullptr);
    out["valid"] = ok;
    out["error"] = cert.has_value() ? err : "missing certificate";
  } else {
    errs() << "tspc-feasibility-check: unknown mode '" << mode << "'\n";
    return 1;
  }

  outs() << json::Value(std::move(out)) << "\n";
  return 0;
}
