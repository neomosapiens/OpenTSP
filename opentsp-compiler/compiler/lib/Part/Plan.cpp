//===- Plan.cpp - tspc cross-chip placement plan schema and MLIR bridge ---===//
#include "tspc/Part/Plan.h"
#include "tspc/Part/PartOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <set>

using namespace mlir;
using namespace tspc::part;
namespace json = llvm::json;

namespace {
bool isValidAxisName(llvm::StringRef s) { return s == "tp" || s == "ep" || s == "cp" || s == "dp"; }
bool isValidStageMode(llvm::StringRef s) { return s == "cutter" || s == "explicit"; }

bool validQuantization(llvm::StringRef text) {
  auto parsed = json::parse(text);
  if (!parsed) { consumeError(parsed.takeError()); return false; }
  auto object = parsed->getAsObject();
  if (!object || object->size() != 13) return false;
  auto version = object->getInteger("version"), group = object->getInteger("group_size");
  if (!version || (*version != 1 && *version != 2 && *version != 3) || !group || *group <= 0) return false;
  for (auto [name, expected] : {std::pair<llvm::StringRef, int64_t>{"weight_bits", 4},
       {"activation_bits", 8}, {"resident_weight_bits", 8}, {"accumulator_bits", 32}, {"group_axis", 1}}) {
    auto value = object->getInteger(name);
    if (!value || *value != expected) return false;
  }
  for (auto [name, expected] : {std::pair<llvm::StringRef, llvm::StringRef>{"scheme", "symmetric"},
       {"rounding", "nearest_even"}, {"packing", "signed_low_even_nibble_v1"}, {"scale_dtype", "f32"},
       {"activation", *version == 1 ? "static_symmetric" : *version == 2 ? "dynamic_symmetric_per_row" : "dynamic_symmetric_per_input_group"},
       {"activation_scaling", *version == 1 ? "multiply_f32_reciprocal" : "square_rsqrt_f32"}}) {
    auto value = object->getString(name);
    if (!value || *value != expected) return false;
  }
  return true;
}
} // namespace

PlanSpec PlanSpec::identity(llvm::StringRef profile, int64_t rows, int64_t groups, double budget,
                            bool identityOrder) {
  PlanSpec p;
  p.version = 1;
  p.profile = profile.str();
  p.objective = "latency";
  p.rows = rows;
  p.groups = groups;
  p.budget = budget;
  p.identityOrder = identityOrder;
  MeshSpec m;
  m.name = "m0";
  m.axes = {{"tp", 1}, {"ep", 1}, {"cp", 1}, {"dp", 1}};
  p.meshes.push_back(std::move(m));
  StageSpec st;
  st.id = 0;
  st.mesh = "m0";
  st.mode = "cutter";
  st.templateName = "identity";
  p.stages.push_back(std::move(st));
  return p;
}

bool PlanSpec::isIdentity() const {
  if (stages.size() != 1 || stages[0].mode != "cutter" || !stages[0].chips.empty())
    return false;
  if (stages[0].firstOp >= 0 || stages[0].endOp >= 0 || stages[0].firstLayer >= 0 || stages[0].endLayer >= 0)
    return false;
  for (const auto &m : meshes) {
    if (!m.chips.empty())
      return false;
    for (const auto &a : m.axes)
      if (a.size != 1)
        return false;
  }
  return !meshes.empty();
}

bool PlanSpec::validate(std::string &error) const {
  if (version != 1) {
    error = "plan: unsupported version " + std::to_string(version) + " (expected 1)";
    return false;
  }
  if (objective != "latency" && objective != "throughput") {
    error = "plan: invalid objective '" + objective + "' (expected 'latency' or 'throughput')";
    return false;
  }
  if (rows < 1 || groups < 1) {
    error = "plan: rows and groups must be >= 1";
    return false;
  }
  if (weightBanks != 1 && weightBanks != 2) {
    error = "plan: weight_banks must be 1 or 2";
    return false;
  }
  if ((!weightDtype.empty() && weightDtype != "f16" && weightDtype != "fp8" && weightDtype != "w4a8") ||
      (!inputMode.empty() && inputMode != "hidden_states" && inputMode != "token_ids") ||
      (!outputMode.empty() && outputMode != "full_logits" && outputMode != "top_k" && outputMode != "greedy_id") ||
      (pageSize < 0 || (pageSize && (pageSize & (pageSize - 1))))) {
    error = "plan: invalid weight_dtype, input_mode, output_mode, or page_size";
    return false;
  }
  if ((weightDtype == "w4a8" && !validQuantization(quantizationJson)) ||
      (weightDtype != "w4a8" && !quantizationJson.empty())) {
    error = "plan: quantization requires weight_dtype w4a8 and a complete supported descriptor";
    return false;
  }
  if (!(budget > 0.0)) {
    error = "plan: budget must be > 0";
    return false;
  }
  if (meshes.empty()) {
    error = "plan: meshes must be non-empty";
    return false;
  }
  llvm::StringSet<> meshNames;
  for (const auto &m : meshes) {
    if (m.name.empty()) {
      error = "plan: mesh name cannot be empty";
      return false;
    }
    if (!meshNames.insert(m.name).second) {
      error = "plan: duplicate mesh '" + m.name + "'";
      return false;
    }
    if (m.axes.empty()) {
      error = "plan: mesh '" + m.name + "' must have at least one axis";
      return false;
    }
    llvm::StringSet<> axNames;
    int64_t prod = 1;
    for (const auto &a : m.axes) {
      if (!isValidAxisName(a.name)) {
        error = "plan: invalid mesh axis '" + a.name + "' in mesh '" + m.name + "'";
        return false;
      }
      if (!axNames.insert(a.name).second) {
        error = "plan: duplicate axis '" + a.name + "' in mesh '" + m.name + "'";
        return false;
      }
      if (a.size < 1) {
        error = "plan: axis '" + a.name + "' size must be >= 1";
        return false;
      }
      prod *= a.size;
    }
    if (!m.chips.empty()) {
      if (int64_t(m.chips.size()) != prod) {
        error = "plan: mesh '" + m.name + "' chips length (" + std::to_string(m.chips.size()) +
                ") does not equal product of axis sizes (" + std::to_string(prod) + ")";
        return false;
      }
      std::set<int64_t> seen;
      for (int64_t c : m.chips) {
        if (c < 0 || !seen.insert(c).second) {
          error = "plan: mesh '" + m.name + "' chips must be non-negative and distinct";
          return false;
        }
      }
    }
  }
  if (stages.empty()) {
    error = "plan: stages must be non-empty";
    return false;
  }
  std::set<int64_t> stageIds;
  for (const auto &st : stages) {
    if (st.id < 0 || !stageIds.insert(st.id).second) {
      error = "plan: stage ids must be non-negative and distinct";
      return false;
    }
    if (!meshNames.contains(st.mesh)) {
      error = "plan: stage " + std::to_string(st.id) + " references unknown mesh '" + st.mesh + "'";
      return false;
    }
    if (!isValidStageMode(st.mode)) {
      error = "plan: stage " + std::to_string(st.id) + " invalid mode '" + st.mode + "'";
      return false;
    }
    std::set<int64_t> seenChips;
    for (int64_t c : st.chips) {
      if (c < 0 || !seenChips.insert(c).second) {
        error = "plan: stage " + std::to_string(st.id) + " chips must be non-negative and distinct";
        return false;
      }
    }
    if ((st.firstOp >= 0) != (st.endOp >= 0) || (st.firstOp >= 0 && st.endOp < st.firstOp)) {
      error = "plan: stage " + std::to_string(st.id) + " invalid op span";
      return false;
    }
    if ((st.firstLayer >= 0) != (st.endLayer >= 0) || (st.firstLayer >= 0 && st.endLayer < st.firstLayer)) {
      error = "plan: stage " + std::to_string(st.id) + " invalid layer span";
      return false;
    }
  }
  return true;
}

json::Object PlanSpec::toJSON() const {
  json::Array mArr;
  for (const auto &m : meshes) {
    json::Array axArr;
    for (const auto &a : m.axes)
      axArr.push_back(json::Object{{"name", a.name}, {"size", a.size}});
    json::Object mo{{"name", m.name}, {"axes", std::move(axArr)}};
    if (!m.chips.empty()) {
      json::Array chArr;
      for (int64_t c : m.chips)
        chArr.push_back(c);
      mo["chips"] = std::move(chArr);
    }
    mArr.push_back(std::move(mo));
  }
  json::Array sArr;
  for (const auto &st : stages) {
    json::Object so{{"id", st.id}, {"mesh", st.mesh}, {"mode", st.mode}};
    if (!st.templateName.empty())
      so["template"] = st.templateName;
    if (!st.chips.empty()) {
      json::Array chArr;
      for (int64_t c : st.chips)
        chArr.push_back(c);
      so["chips"] = std::move(chArr);
    }
    if (st.firstOp >= 0) {
      so["first_op"] = st.firstOp;
      so["end_op"] = st.endOp;
    }
    if (st.firstLayer >= 0) {
      so["first_layer"] = st.firstLayer;
      so["end_layer"] = st.endLayer;
    }
    sArr.push_back(std::move(so));
  }
  json::Object out{{"version", version},
                   {"profile", profile},
                   {"objective", objective},
                   {"rows", rows},
                   {"groups", groups},
                   {"budget", budget},
                   {"identity_order", identityOrder},
                   {"meshes", std::move(mArr)},
                   {"stages", std::move(sArr)}};
  if (weightBanks != 1)
    out["weight_banks"] = weightBanks;
  if (!weightDtype.empty())
    out["weight_dtype"] = weightDtype;
  if (!quantizationJson.empty()) {
    auto parsed = json::parse(quantizationJson);
    if (parsed) out["quantization"] = std::move(*parsed);
    else consumeError(parsed.takeError());
  }
  if (!inputMode.empty())
    out["input_mode"] = inputMode;
  if (!outputMode.empty())
    out["output_mode"] = outputMode;
  if (pageSize)
    out["page_size"] = pageSize;
  if (!executes.empty()) {
    json::Array ops;
    for (const auto &op : executes)
      ops.push_back(op);
    out["executes"] = std::move(ops);
  }
  if (chips > 0 || scheduleEnd > 0 || !cuts.empty() || !stageChips.empty()) {
    json::Array scArr, cutArr;
    for (int64_t c : stageChips)
      scArr.push_back(c);
    for (const auto &[op, planes] : cuts)
      cutArr.push_back(json::Array{op, planes});
    out["realized"] = json::Object{{"chips", chips},
                                   {"schedule_end", scheduleEnd},
                                   {"stage_chips", std::move(scArr)},
                                   {"cuts", std::move(cutArr)}};
  }
  return out;
}

bool PlanSpec::fromJSON(llvm::StringRef text, PlanSpec &out, std::string &error) {
  auto parsed = json::parse(text);
  if (!parsed) {
    error = "plan JSON parse error: " + llvm::toString(parsed.takeError());
    return false;
  }
  const json::Object *o = parsed->getAsObject();
  if (!o) {
    error = "plan JSON must be an object";
    return false;
  }
  PlanSpec p;
  if (auto v = o->getInteger("version"))
    p.version = *v;
  else {
    error = "plan JSON missing integer 'version'";
    return false;
  }
  if (auto s = o->getString("profile"))
    p.profile = s->str();
  else
    p.profile.clear();
  if (auto s = o->getString("objective"))
    p.objective = s->str();
  if (auto v = o->getInteger("rows"))
    p.rows = *v;
  if (auto v = o->getInteger("groups"))
    p.groups = *v;
  if (auto v = o->getInteger("weight_banks"))
    p.weightBanks = *v;
  if (o->get("weight_dtype")) {
    auto value = o->getString("weight_dtype");
    if (!value || value->empty()) {
      error = "plan: weight_dtype must be a nonempty string";
      return false;
    }
    p.weightDtype = value->str();
  }
  if (auto value = o->get("quantization")) {
    if (!value->getAsObject()) { error = "plan: quantization must be an object"; return false; }
    llvm::raw_string_ostream stream(p.quantizationJson);
    stream << *value;
  }
  if (o->get("input_mode")) {
    auto value = o->getString("input_mode");
    if (!value || value->empty()) {
      error = "plan: input_mode must be a nonempty string";
      return false;
    }
    p.inputMode = value->str();
  }
  if (o->get("output_mode")) {
    auto value = o->getString("output_mode");
    if (!value || value->empty()) {
      error = "plan: output_mode must be a nonempty string";
      return false;
    }
    p.outputMode = value->str();
  }
  if (o->get("page_size")) {
    auto v = o->getInteger("page_size");
    if (!v || *v < 1) {
      error = "plan: page_size must be a positive integer";
      return false;
    }
    p.pageSize = *v;
  }
  if (o->get("executes")) {
    auto *ops = o->getArray("executes");
    if (!ops) {
      error = "plan: executes must be an array of strings";
      return false;
    }
    for (const auto &op : *ops) {
      auto name = op.getAsString();
      if (!name || name->empty()) {
        error = "plan: executes entries must be nonempty strings";
        return false;
      }
      p.executes.push_back(name->str());
    }
  }
  if (auto v = o->getNumber("budget"))
    p.budget = *v;
  if (auto v = o->getBoolean("identity_order"))
    p.identityOrder = *v;

  const json::Array *mArr = o->getArray("meshes");
  if (!mArr) {
    error = "plan JSON missing 'meshes' array";
    return false;
  }
  for (const json::Value &mv : *mArr) {
    const json::Object *mo = mv.getAsObject();
    if (!mo) {
      error = "plan JSON mesh entry must be an object";
      return false;
    }
    MeshSpec m;
    if (auto s = mo->getString("name"))
      m.name = s->str();
    const json::Array *axArr = mo->getArray("axes");
    if (!axArr) {
      error = "plan JSON mesh '" + m.name + "' missing 'axes' array";
      return false;
    }
    for (const json::Value &av : *axArr) {
      const json::Object *ao = av.getAsObject();
      if (!ao) {
        error = "plan JSON axis entry must be an object";
        return false;
      }
      AxisSpec ax;
      if (auto s = ao->getString("name"))
        ax.name = s->str();
      if (auto sz = ao->getInteger("size"))
        ax.size = *sz;
      else
        ax.size = 0;
      m.axes.push_back(std::move(ax));
    }
    if (const json::Array *chArr = mo->getArray("chips")) {
      for (const json::Value &cv : *chArr) {
        auto ci = cv.getAsInteger();
        if (!ci) {
          error = "plan JSON mesh chips must be integers";
          return false;
        }
        m.chips.push_back(*ci);
      }
    }
    p.meshes.push_back(std::move(m));
  }

  const json::Array *sArr = o->getArray("stages");
  if (!sArr) {
    error = "plan JSON missing 'stages' array";
    return false;
  }
  for (const json::Value &sv : *sArr) {
    const json::Object *so = sv.getAsObject();
    if (!so) {
      error = "plan JSON stage entry must be an object";
      return false;
    }
    StageSpec st;
    if (auto id = so->getInteger("id"))
      st.id = *id;
    else {
      error = "plan JSON stage missing integer 'id'";
      return false;
    }
    if (auto ms = so->getString("mesh"))
      st.mesh = ms->str();
    if (auto md = so->getString("mode"))
      st.mode = md->str();
    if (auto tm = so->getString("template"))
      st.templateName = tm->str();
    if (const json::Array *chArr = so->getArray("chips")) {
      for (const json::Value &cv : *chArr) {
        auto ci = cv.getAsInteger();
        if (!ci) {
          error = "plan JSON stage chips must be integers";
          return false;
        }
        st.chips.push_back(*ci);
      }
    }
    if (auto fo = so->getInteger("first_op"))
      st.firstOp = *fo;
    if (auto eo = so->getInteger("end_op"))
      st.endOp = *eo;
    if (auto fl = so->getInteger("first_layer"))
      st.firstLayer = *fl;
    if (auto el = so->getInteger("end_layer"))
      st.endLayer = *el;
    p.stages.push_back(std::move(st));
  }

  if (const json::Object *ro = o->getObject("realized")) {
    if (auto c = ro->getInteger("chips"))
      p.chips = *c;
    if (auto se = ro->getInteger("schedule_end"))
      p.scheduleEnd = *se;
    if (const json::Array *sc = ro->getArray("stage_chips"))
      for (const json::Value &cv : *sc)
        if (auto ci = cv.getAsInteger())
          p.stageChips.push_back(*ci);
    if (const json::Array *ct = ro->getArray("cuts"))
      for (const json::Value &ce : *ct)
        if (const json::Array *pair = ce.getAsArray(); pair && pair->size() == 2)
          if (auto a = (*pair)[0].getAsInteger(), b = (*pair)[1].getAsInteger(); a && b)
            p.cuts.push_back({*a, *b});
  }

  if (!p.validate(error))
    return false;
  out = std::move(p);
  return true;
}

bool PlanSpec::loadFile(llvm::StringRef path, PlanSpec &out, std::string &error) {
  auto buf = llvm::MemoryBuffer::getFile(path);
  if (!buf) {
    error = "cannot read plan file '" + path.str() + "'";
    return false;
  }
  return fromJSON((*buf)->getBuffer(), out, error);
}

bool PlanSpec::applyToModule(ModuleOp module, std::string &error) const {
  if (!validate(error))
    return false;

  SmallVector<MeshOp> oldMeshes;
  for (auto m : module.getOps<MeshOp>())
    oldMeshes.push_back(m);
  for (auto m : oldMeshes)
    m.erase();

  OpBuilder b(module.getContext());
  b.setInsertionPointToStart(module.getBody());
  Location loc = module.getLoc();
  for (const auto &m : meshes) {
    SmallVector<Attribute> axAttrs;
    for (const auto &a : m.axes) {
      NamedAttribute fields[] = {b.getNamedAttr("name", b.getStringAttr(a.name)),
                                 b.getNamedAttr("size", b.getI64IntegerAttr(a.size))};
      axAttrs.push_back(b.getDictionaryAttr(fields));
    }
    DenseI64ArrayAttr chipsAttr;
    if (!m.chips.empty())
      chipsAttr = b.getDenseI64ArrayAttr(m.chips);
    MeshOp::create(b, loc, b.getStringAttr(m.name), StringAttr(), b.getArrayAttr(axAttrs), chipsAttr);
  }

  SmallVector<NamedAttribute> planFields;
  planFields.push_back(b.getNamedAttr("version", b.getI64IntegerAttr(version)));
  if (!profile.empty())
    planFields.push_back(b.getNamedAttr("profile", b.getStringAttr(profile)));
  planFields.push_back(b.getNamedAttr("objective", b.getStringAttr(objective)));
  planFields.push_back(b.getNamedAttr("rows", b.getI64IntegerAttr(rows)));
  planFields.push_back(b.getNamedAttr("groups", b.getI64IntegerAttr(groups)));
  if (weightBanks != 1)
    planFields.push_back(b.getNamedAttr("weight_banks", b.getI64IntegerAttr(weightBanks)));
  if (!weightDtype.empty())
    planFields.push_back(b.getNamedAttr("weight_dtype", b.getStringAttr(weightDtype)));
  if (!quantizationJson.empty())
    planFields.push_back(b.getNamedAttr("quantization_json", b.getStringAttr(quantizationJson)));
  if (!inputMode.empty())
    planFields.push_back(b.getNamedAttr("input_mode", b.getStringAttr(inputMode)));
  if (!outputMode.empty())
    planFields.push_back(b.getNamedAttr("output_mode", b.getStringAttr(outputMode)));
  if (pageSize)
    planFields.push_back(b.getNamedAttr("page_size", b.getI64IntegerAttr(pageSize)));
  if (!executes.empty()) {
    SmallVector<Attribute> ops;
    for (const auto &op : executes)
      ops.push_back(b.getStringAttr(op));
    planFields.push_back(b.getNamedAttr("executes", b.getArrayAttr(ops)));
  }
  planFields.push_back(b.getNamedAttr("budget", b.getF64FloatAttr(budget)));
  planFields.push_back(b.getNamedAttr("identity_order", b.getBoolAttr(identityOrder)));
  module->setAttr("tsp_part.plan", b.getDictionaryAttr(planFields));

  SmallVector<Attribute> stAttrs;
  for (const auto &st : stages) {
    SmallVector<NamedAttribute> sf;
    sf.push_back(b.getNamedAttr("id", b.getI64IntegerAttr(st.id)));
    sf.push_back(b.getNamedAttr("mesh", FlatSymbolRefAttr::get(b.getContext(), st.mesh)));
    sf.push_back(b.getNamedAttr("mode", b.getStringAttr(st.mode)));
    if (!st.templateName.empty())
      sf.push_back(b.getNamedAttr("template", b.getStringAttr(st.templateName)));
    if (!st.chips.empty())
      sf.push_back(b.getNamedAttr("chips", b.getDenseI64ArrayAttr(st.chips)));
    if (st.firstOp >= 0) {
      sf.push_back(b.getNamedAttr("first_op", b.getI64IntegerAttr(st.firstOp)));
      sf.push_back(b.getNamedAttr("end_op", b.getI64IntegerAttr(st.endOp)));
    }
    if (st.firstLayer >= 0) {
      sf.push_back(b.getNamedAttr("first_layer", b.getI64IntegerAttr(st.firstLayer)));
      sf.push_back(b.getNamedAttr("end_layer", b.getI64IntegerAttr(st.endLayer)));
    }
    stAttrs.push_back(b.getDictionaryAttr(sf));
  }
  module->setAttr("tsp_part.stages", b.getArrayAttr(stAttrs));
  return true;
}

bool PlanSpec::extractFromModule(ModuleOp module, PlanSpec &out, bool &found, std::string &error) {
  auto planDict = module->getAttrOfType<DictionaryAttr>("tsp_part.plan");
  auto stagesArr = module->getAttrOfType<ArrayAttr>("tsp_part.stages");
  bool hasMeshes = !module.getOps<MeshOp>().empty();
  if (!planDict && !stagesArr && !hasMeshes) {
    found = false;
    return true;
  }

  PlanSpec p;
  p.version = 1;
  p.profile.clear();
  if (planDict) {
    if (auto v = planDict.getAs<IntegerAttr>("version"))
      p.version = v.getInt();
    if (auto s = planDict.getAs<StringAttr>("profile"))
      p.profile = s.getValue().str();
    if (auto s = planDict.getAs<StringAttr>("objective"))
      p.objective = s.getValue().str();
    if (auto v = planDict.getAs<IntegerAttr>("rows"))
      p.rows = v.getInt();
    if (auto v = planDict.getAs<IntegerAttr>("groups"))
      p.groups = v.getInt();
    if (auto v = planDict.getAs<IntegerAttr>("weight_banks"))
      p.weightBanks = v.getInt();
    if (auto v = planDict.getAs<StringAttr>("weight_dtype"))
      p.weightDtype = v.getValue().str();
    if (auto v = planDict.getAs<StringAttr>("quantization_json"))
      p.quantizationJson = v.getValue().str();
    if (auto v = planDict.getAs<StringAttr>("input_mode"))
      p.inputMode = v.getValue().str();
    if (auto v = planDict.getAs<StringAttr>("output_mode"))
      p.outputMode = v.getValue().str();
    if (auto v = planDict.getAs<IntegerAttr>("page_size"))
      p.pageSize = v.getInt();
    if (auto ops = planDict.getAs<ArrayAttr>("executes")) {
      for (auto op : ops) {
        auto name = dyn_cast<StringAttr>(op);
        if (!name || name.getValue().empty()) {
          error = "plan: executes entries must be nonempty strings";
          return false;
        }
        p.executes.push_back(name.getValue().str());
      }
    }
    if (auto v = planDict.getAs<FloatAttr>("budget"))
      p.budget = v.getValueAsDouble();
    if (auto v = planDict.getAs<BoolAttr>("identity_order"))
      p.identityOrder = v.getValue();
  }

  for (auto mOp : module.getOps<MeshOp>()) {
    MeshSpec m;
    m.name = mOp.getSymName().str();
    for (Attribute el : mOp.getAxes()) {
      auto d = dyn_cast<DictionaryAttr>(el);
      if (!d)
        continue;
      AxisSpec ax;
      if (auto s = d.getAs<StringAttr>("name"))
        ax.name = s.getValue().str();
      if (auto i = d.getAs<IntegerAttr>("size"))
        ax.size = i.getInt();
      m.axes.push_back(std::move(ax));
    }
    if (auto ch = mOp.getChips())
      m.chips.assign(ch->begin(), ch->end());
    p.meshes.push_back(std::move(m));
  }

  if (stagesArr) {
    for (Attribute el : stagesArr) {
      auto d = dyn_cast<DictionaryAttr>(el);
      if (!d)
        continue;
      StageSpec st;
      if (auto id = d.getAs<IntegerAttr>("id"))
        st.id = id.getInt();
      if (auto mr = d.getAs<FlatSymbolRefAttr>("mesh"))
        st.mesh = mr.getValue().str();
      else if (auto ms = d.getAs<StringAttr>("mesh"))
        st.mesh = ms.getValue().str();
      if (auto md = d.getAs<StringAttr>("mode"))
        st.mode = md.getValue().str();
      if (auto tm = d.getAs<StringAttr>("template"))
        st.templateName = tm.getValue().str();
      if (auto ch = d.getAs<DenseI64ArrayAttr>("chips"))
        st.chips.assign(ch.asArrayRef().begin(), ch.asArrayRef().end());
      if (auto fo = d.getAs<IntegerAttr>("first_op"))
        st.firstOp = fo.getInt();
      if (auto eo = d.getAs<IntegerAttr>("end_op"))
        st.endOp = eo.getInt();
      if (auto fl = d.getAs<IntegerAttr>("first_layer"))
        st.firstLayer = fl.getInt();
      if (auto el = d.getAs<IntegerAttr>("end_layer"))
        st.endLayer = el.getInt();
      p.stages.push_back(std::move(st));
    }
  } else if (!p.meshes.empty()) {
    StageSpec st;
    st.id = 0;
    st.mesh = p.meshes.front().name;
    st.mode = "cutter";
    p.stages.push_back(std::move(st));
  }

  if (!p.validate(error))
    return false;
  out = std::move(p);
  found = true;
  return true;
}
