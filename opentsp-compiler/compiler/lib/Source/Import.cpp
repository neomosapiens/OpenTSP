#include "Storage.h"
#include "tspc/Source/Storage.h"
#include "Functions.h"
#include "tspc/Source/Import.h"
#include "tspc/Source/Collective.h"
#include "tspc/Source/Onnx.h"
#include "tspc/IR/Graph.h"
#include "mlir/IR/Verifier.h"
#include "onnx/checker.h"
#include "onnx/shape_inference/implementation.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Base64.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <cstring>
#include <unordered_map>
#include <map>
#include <stdexcept>

using namespace mlir;

namespace tspc::source {
namespace {
using Values = std::map<std::string, Value>;
using Error = std::runtime_error;

class GraphImporter {
  OpBuilder b;
  Location loc;
  const FunctionTable &functions;
  llvm::DenseMap<Attribute, func::FuncOp> specializations;

  Type checkedType(const std::string &name, const onnx::TypeProto &proto) {
    auto type = convertType(b.getContext(), proto);
    if (!type)
      throw Error("invalid or unknown ONNX type for " + name);
    return type;
  }

  template <typename Names> ArrayAttr names(const Names &list, size_t formalCount = 0) {
    SmallVector<Attribute> result;
    for (auto &s : list)
      result.push_back(b.getStringAttr(s));
    while (result.size() < formalCount)
      result.push_back(b.getStringAttr(""));
    return b.getArrayAttr(result);
  }

  template <typename Infos> SmallVector<Type> signature(const Infos &infos, ArrayAttr &ports, bool results = false) {
    llvm::StringSet<> named;
    SmallVector<Type> types;
    SmallVector<Attribute> records;
    for (auto &info : infos) {
      Type type = checkedType(info.name(), info.type());
      NamedAttrList port;
      port.set("ordinal", b.getI64IntegerAttr(types.size()));
      port.set("type", TypeAttr::get(type));
      port.set("role", b.getStringAttr("data"));
      if (!results || named.insert(info.name()).second)
        port.set("name", b.getStringAttr(info.name()));
      records.push_back(port.getDictionary(b.getContext()));
      types.push_back(type);
    }
    ports = b.getArrayAttr(records);
    return types;
  }

  ArrayAttr constraints(const onnx::GraphProto &graph) {
    std::map<std::string, SmallVector<Attribute>> groups;
    for (auto [i, arg] : llvm::enumerate(graph.input()))
      for (auto [j, dim] : llvm::enumerate(arg.type().tensor_type().shape().dim()))
        if (dim.has_dim_param() && !dim.dim_param().empty())
          groups[dim.dim_param()].push_back(b.getDenseI64ArrayAttr({int64_t(i), int64_t(j)}));
    SmallVector<Attribute> result;
    for (auto &[name, axes] : groups)
      result.push_back(b.getDictionaryAttr({
          b.getNamedAttr("symbol", b.getStringAttr(name)), b.getNamedAttr("axes", b.getArrayAttr(axes)),
          b.getNamedAttr("min", b.getI64IntegerAttr(0)), b.getNamedAttr("max", b.getI64IntegerAttr(INT64_MAX)),
          b.getNamedAttr("multiple", b.getI64IntegerAttr(1))}));
    return b.getArrayAttr(result);
  }

  static Value lookup(const Values &values, const std::string &name, const std::string &path) {
    auto it = values.find(name);
    if (it == values.end())
      throw Error(path + " has unbound input " + name);
    return it->second;
  }

  void invoke(const onnx::NodeProto &node, const onnx::FunctionProto &function,
              const std::string &path, Values &scope, const Types &types, const VersionMap &versions) {
    auto local = imports(function.opset_import());
    auto body = functions.instantiate(node, function, types, local);
    SmallVector<Value> actuals;
    for (auto &name : node.input())
      if (!name.empty())
        actuals.push_back(lookup(scope, name, path));
    ArrayAttr inputs, outputs;
    auto args = signature(body.input(), inputs);
    auto resultTypes = signature(body.output(), outputs, true);
    auto inputNames = names(node.input(), function.input_size());
    auto outputNames = names(node.output(), function.output_size());
    auto slots = slotMap(b, inputNames, outputNames);
    auto description = b.getDictionaryAttr({b.getNamedAttr("slots", slots), b.getNamedAttr("domain", b.getStringAttr(function.domain())),
        b.getNamedAttr("name", b.getStringAttr(function.name())),
        b.getNamedAttr("overload", b.getStringAttr(function.overload())),
        b.getNamedAttr("imports", encodeImports(b, local)),
        b.getNamedAttr("body", b.getStringAttr(llvm::toHex(llvm::SHA256::hash(
                                   llvm::arrayRefFromStringRef(body.SerializeAsString())), true)))});
    auto fn = specializations.lookup(description);
    if (!fn) {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToEnd(b.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>().getBody());
      auto name = "local_" + std::to_string(specializations.size());
      fn = func::FuncOp::create(b, loc, name, b.getFunctionType(args, resultTypes));
      specializations[description] = fn;
      fn.setPrivate();
      fn->setAttr("tsp_source.function", description);
      fn->setAttr("tsp_source.imports", encodeImports(b, local));
      fn->setAttr("tsp.signature", b.getDictionaryAttr({b.getNamedAttr("inputs", inputs),
                                                       b.getNamedAttr("outputs", outputs)}));
      emit(body, fn.addEntryBlock(), {}, {}, path, true, local);
    }
    auto call = func::CallOp::create(b, NameLoc::get(b.getStringAttr(path)), fn, actuals);
    call->setAttr("tsp_source.function", description);
    call->setAttr("tsp_source.version", b.getI64IntegerAttr(versions.at(node.domain())));
    call->setAttr("tsp_source.inputs", inputNames);
    call->setAttr("tsp_source.outputs", outputNames);
    call->setAttr("tsp_source.arity", b.getDenseI64ArrayAttr({node.input_size(), node.output_size()}));
    call->setAttr("tsp.slots", slots);
    unsigned index = 0;
    for (auto &name : node.output())
      if (!name.empty())
        scope[name] = call.getResult(index++);
  }

  void applyCollective(const onnx::NodeProto &node, const std::string &path, Values &scope, const Types &types,
                       const VersionMap &versions) {
    auto vit = versions.find("org.opentsp");
    if (vit == versions.end() || vit->second != 1)
      throw Error(path + " requires org.opentsp opset version 1");
    StringRef opKind = llvm::StringSwitch<StringRef>(node.op_type())
                           .Case("AllReduce", "all_reduce")
                           .Case("ReduceScatter", "reduce_scatter")
                           .Case("AllGather", "all_gather")
                           .Case("AllToAll", "all_to_all")
                           .Default("");
    if (opKind.empty())
      throw Error(path + " has unknown org.opentsp collective " + node.op_type());
    SmallVector<Value> args;
    for (auto &name : node.input())
      if (!name.empty())
        args.push_back(lookup(scope, name, path));
    NamedAttrList req;
    req.set("name", b.getStringAttr(opKind));
    SmallVector<int64_t> ranks;
    SmallVector<int64_t> counts;
    bool hasCounts = false;
    int64_t vectorsAttr = -1;
    for (const auto &a : node.attribute()) {
      if (a.name() == "ranks") {
        if (a.type() != onnx::AttributeProto::INTS)
          throw Error(path + " collective ranks must be integer list");
        ranks.assign(a.ints().begin(), a.ints().end());
        req.set("chips", b.getDenseI64ArrayAttr(ranks));
      } else if (a.name() == "counts") {
        if (a.type() != onnx::AttributeProto::INTS)
          throw Error(path + " collective counts must be integer list");
        counts.assign(a.ints().begin(), a.ints().end());
        hasCounts = true;
        req.set("counts", b.getDenseI64ArrayAttr(counts));
      } else if (a.name() == "kind") {
        req.set("kind", b.getStringAttr(a.s()));
      } else if (a.name() == "tree") {
        req.set("tree", b.getStringAttr(a.s()));
      } else if (a.name() == "algorithm") {
        req.set("algo", b.getStringAttr(a.s()));
      } else if (a.name() == "vectors") {
        if (a.type() != onnx::AttributeProto::INT || a.i() <= 0)
          throw Error(path + " collective vectors must be positive integer");
        vectorsAttr = a.i();
      } else {
        throw Error(path + " has unsupported collective attribute " + a.name());
      }
    }
    if (opKind == "all_reduce" || opKind == "reduce_scatter") {
      if (!req.get("kind"))
        req.set("kind", b.getStringAttr("add"));
      if (!req.get("tree"))
        req.set("tree", b.getStringAttr("balanced"));
    }
    if (!req.get("algo"))
      req.set("algo", b.getStringAttr("auto"));
    if (vectorsAttr > 0 && opKind == "all_gather" && size_t(vectorsAttr) != args.size())
      throw Error(path + " all_gather vectors attribute disagrees with inputs");
    (void)hasCounts;

    SmallVector<Type> results;
    unsigned outIdx = 0;
    for (auto &name : node.output()) {
      if (name.empty())
        continue;
      Type resTy;
      auto it = types.find(name);
      if (it != types.end() && it->second.has_tensor_type() && it->second.tensor_type().has_elem_type()) {
        resTy = checkedType(name, it->second);
      } else if (!args.empty()) {
        size_t G = std::max<size_t>(1, ranks.size());
        size_t src = 0;
        if (opKind == "all_reduce" || opKind == "reduce_scatter") {
          size_t V = std::max<size_t>(1, args.size() / G);
          src = size_t(outIdx) % V;
        } else if (opKind == "all_gather") {
          src = size_t(outIdx) % args.size();
        } else if (opKind == "all_to_all") {
          if (counts.size() == G * G) {
            size_t total = args.size();
            size_t cur = 0;
            bool mapped = false;
            for (size_t dst = 0; dst < G && !mapped; ++dst)
              for (size_t s = 0; s < G && !mapped; ++s) {
                size_t c = size_t(counts[s * G + dst]);
                if (outIdx < cur + c) {
                  size_t inOff = 0;
                  for (size_t idx = 0; idx < s * G + dst; ++idx)
                    inOff += size_t(counts[idx]);
                  src = std::min(inOff + (outIdx - cur), total - 1);
                  mapped = true;
                }
                cur += c;
              }
          } else {
            size_t K = std::max<size_t>(1, args.size() / (G * G));
            size_t pair = size_t(outIdx) / K;
            src = ((pair % G) * G + (pair / G)) * K + (size_t(outIdx) % K);
          }
        }
        resTy = args[std::min(src, args.size() - 1)].getType();
      } else {
        throw Error(path + " has no inferred result type for " + name);
      }
      results.push_back(resTy);
      ++outIdx;
    }

    auto call = CollectiveOp::create(b, NameLoc::get(b.getStringAttr(path)), results, args,
                                     req.getDictionary(b.getContext()), b.getDictionaryAttr({}));
    call->setAttr("tsp_source.outputs", names(node.output()));
    unsigned result = 0;
    for (auto &name : node.output())
      if (!name.empty())
        scope[name] = call.getResult(result++);
  }

  static void collectGraphNames(const onnx::GraphProto &graph, llvm::StringSet<> &names) {
    auto add = [&](const std::string &s) {
      if (!s.empty())
        names.insert(s);
    };
    for (auto &v : graph.input())
      add(v.name());
    for (auto &v : graph.output())
      add(v.name());
    for (auto &v : graph.value_info())
      add(v.name());
    for (auto &t : graph.initializer())
      add(t.name());
    for (auto &t : graph.sparse_initializer())
      add(t.values().name());
    for (auto &node : graph.node()) {
      for (auto &s : node.input())
        add(s);
      for (auto &s : node.output())
        add(s);
      for (auto &a : node.attribute()) {
        if (a.has_g())
          collectGraphNames(a.g(), names);
        for (auto &g : a.graphs())
          collectGraphNames(g, names);
      }
    }
  }

  static llvm::StringSet<> reservedNames(const onnx::GraphProto &graph, const Values &scope, const Types &types) {
    llvm::StringSet<> reserved;
    for (auto &[name, _] : scope)
      if (!name.empty())
        reserved.insert(name);
    for (auto &[name, _] : types)
      if (!name.empty())
        reserved.insert(name);
    collectGraphNames(graph, reserved);
    return reserved;
  }

  static std::string freshName(llvm::StringSet<> &reserved, StringRef base) {
    std::string candidate = base.str();
    if (reserved.insert(candidate).second)
      return candidate;
    for (uint64_t suffix = 1;; ++suffix) {
      candidate = base.str() + "#" + std::to_string(suffix);
      if (reserved.insert(candidate).second)
        return candidate;
    }
  }

  struct LiftedOrigin {
    std::string name;
    std::string kind; // "lifted_attr" or "inserted_op"
    std::string attr;
    int64_t slot = -1;
  };
  struct UpgradeInfo {
    std::string sourcePath;
    std::string sourceOp;
    int64_t sourceOpset = 0;
    int64_t sourceSince = 0;
    int64_t targetOpset = 0;
    SmallVector<LiftedOrigin, 4> lifted;
  };

  // Early versions of some operators have an attribute where later ones have an operand. Import such a node as the
  // first version that has the operand, with a constant. The two are the same function by the operators' history.
  std::optional<onnx::NodeProto> upgrade(const onnx::NodeProto &node, const std::string &path, Values &scope,
                                         const Types &types, VersionMap &versions, llvm::StringSet<> &reserved,
                                         SmallVectorImpl<std::string> &lifted, UpgradeInfo &info) {
    if (!node.domain().empty())
      return std::nullopt;
    struct Form {
      const char *op;
      int first, before, target;  // the versions of the opset with this form, and the one to use
      std::vector<std::pair<const char *, const char *>> operands;  // name, or empty for an absent one; type
    };
    static const std::vector<Form> forms{
        {"Slice", 1, 10, 10, {{"starts", "ints"}, {"ends", "ints"}, {"axes", "ints"}}},
        {"Pad", 1, 2, 11, {{"paddings", "ints"}, {"value", "fill"}}},
        {"Pad", 2, 11, 11, {{"pads", "ints"}, {"value", "fill"}}},
        {"Upsample", 7, 9, 9, {{"scales", "floats"}}},
        {"Reshape", 1, 5, 5, {{"shape", "ints"}}},
        {"Concat", 1, 4, 4, {}},
        {"PRelu", 1, 7, 7, {}},
    };
    auto &version = versions.at("");
    auto form = llvm::find_if(forms, [&](auto &f) { return node.op_type() == f.op && version >= f.first && version < f.before; });
    if (form == forms.end())
      return std::nullopt;
    info.sourcePath = path;
    info.sourceOp = node.op_type();
    info.sourceOpset = version;
    info.sourceSince = schemaFor(node, versions, path).since_version();
    info.targetOpset = form->target;
    onnx::NodeProto result = node;
    result.clear_attribute();
    auto find = [&](StringRef name) -> const onnx::AttributeProto * {
      for (auto &a : node.attribute())
        if (a.name() == name)
          return &a;
      return nullptr;
    };
    for (auto &a : node.attribute())
      if (a.name() != "consumed_inputs" && llvm::none_of(form->operands, [&](auto &p) { return a.name() == p.first; }))
        *result.add_attribute() = a;
    for (auto [name, kind] : form->operands) {
      auto *attr = find(name);
      onnx::TensorProto data;
      if (StringRef(kind) == "fill") {
        auto type = types.find(node.input(0));
        if (type == types.end())
          throw Error(path + " has no type for its input");
        auto code = type->second.tensor_type().elem_type();
        float value = attr ? attr->f() : 0;
        data.set_data_type(code);
        if (code == onnx::TensorProto::DOUBLE)
          data.add_double_data(value);
        else if (code == onnx::TensorProto::FLOAT)
          data.add_float_data(value);
        else if (code == onnx::TensorProto::FLOAT16) {
          APFloat half(value);
          bool lost;
          half.convert(APFloat::IEEEhalf(), APFloat::rmNearestTiesToEven, &lost);
          data.add_int32_data(half.bitcastToAPInt().getZExtValue());
        } else
          throw Error(path + " has an element type that its version does not take");
      } else if (!attr) {
        result.add_input("");
        continue;
      } else if (StringRef(kind) == "floats") {
        data.set_data_type(onnx::TensorProto::FLOAT);
        data.add_dims(attr->floats_size());
        *data.mutable_float_data() = attr->floats();
      } else {
        data.set_data_type(onnx::TensorProto::INT64);
        data.add_dims(attr->ints_size());
        *data.mutable_int64_data() = attr->ints();
      }
      int64_t slotIdx = result.input_size();
      auto name_ = freshName(reserved, path + "/" + name);
      data.set_name(name_);
      auto type = checkedType(name_, tensorType(data.data_type(), data.dims(), false));
      auto lit = LiteralOp::create(b, loc, type, name_, data.SerializeAsString(), false);
      lit->setAttr("tsp_source.origin", b.getDictionaryAttr({
                                            b.getNamedAttr("kind", b.getStringAttr("lifted_attr")),
                                            b.getNamedAttr("parent_path", b.getStringAttr(path)),
                                            b.getNamedAttr("attr", b.getStringAttr(name)),
                                            b.getNamedAttr("slot", b.getI64IntegerAttr(slotIdx)),
                                            b.getNamedAttr("source_op", b.getStringAttr(node.op_type())),
                                            b.getNamedAttr("source_opset", b.getI64IntegerAttr(info.sourceOpset)),
                                            b.getNamedAttr("target_op", b.getStringAttr(form->op)),
                                            b.getNamedAttr("target_opset", b.getI64IntegerAttr(form->target)),
                                        }));
      scope[name_] = lit.getResult();
      result.add_input(name_);
      lifted.push_back(name_);
      info.lifted.push_back({name_, "lifted_attr", std::string(name), slotIdx});
    }
    if (node.op_type() == "Concat" && !find("axis")) {
      auto *axis = result.add_attribute();
      axis->set_name("axis");
      axis->set_type(onnx::AttributeProto::INT);
      axis->set_i(1);
    }
    if (node.op_type() == "PRelu") {
      // The slopes were one for each channel. Later versions broadcast them, so give them the other axes.
      auto data = dyn_cast<RankedTensorType>(lookup(scope, node.input(0), path).getType());
      auto slope = dyn_cast<RankedTensorType>(lookup(scope, node.input(1), path).getType());
      if (!data || !slope)
        throw Error(path + " needs operands of known rank");
      if (slope.getRank() == 1 && data.getRank() > 2) {
        auto slopeName = freshName(reserved, path + "/slope");
        onnx::NodeProto view;
        view.set_op_type("Unsqueeze");
        view.add_input(node.input(1));
        view.add_output(slopeName);
        auto *axes = view.add_attribute();
        axes->set_name("axes");
        axes->set_type(onnx::AttributeProto::INTS);
        onnx::TypeProto type;
        type.mutable_tensor_type()->set_elem_type(types.at(node.input(1)).tensor_type().elem_type());
        auto *dims = type.mutable_tensor_type()->mutable_shape();
        *dims->add_dim() = types.at(node.input(1)).tensor_type().shape().dim(0);
        for (int64_t i = 1; i + 1 < data.getRank(); ++i) {
          axes->add_ints(i);
          dims->add_dim()->set_dim_value(1);
        }
        Types local{{slopeName, type}};
        auto insertOrigin = b.getDictionaryAttr({
            b.getNamedAttr("kind", b.getStringAttr("inserted_op")),
            b.getNamedAttr("parent_path", b.getStringAttr(path)),
            b.getNamedAttr("attr", b.getStringAttr("")),
            b.getNamedAttr("slot", b.getI64IntegerAttr(1)),
            b.getNamedAttr("source_op", b.getStringAttr("PRelu")),
            b.getNamedAttr("source_opset", b.getI64IntegerAttr(info.sourceOpset)),
            b.getNamedAttr("target_op", b.getStringAttr("Unsqueeze")),
            b.getNamedAttr("target_opset", b.getI64IntegerAttr(version)),
        });
        apply(view, slopeName, scope, local, versions, reserved, insertOrigin);
        result.set_input(1, slopeName);
        lifted.push_back(slopeName);
        info.lifted.push_back({slopeName, "inserted_op", "", 1});
      }
    }
    version = form->target;
    return result;
  }

  void apply(const onnx::NodeProto &source, const std::string &path, Values &scope, const Types &types,
             const VersionMap &imported, llvm::StringSet<> &reserved, DictionaryAttr helperOrigin = {}) {
    auto versions = imported;
    SmallVector<std::string, 4> lifted;
    UpgradeInfo upgradeInfo;
    auto upgraded = upgrade(source, path, scope, types, versions, reserved, lifted, upgradeInfo);
    const onnx::NodeProto &node = upgraded ? *upgraded : source;
    if (node.domain() == "org.opentsp") {
      applyCollective(node, path, scope, types, versions);
      for (auto &name : lifted)
        scope.erase(name);
      return;
    }
    if (auto *function = functions.lookup(node)) {
      invoke(node, *function, path, scope, types, versions);
      for (auto &name : lifted)
        scope.erase(name);
      return;
    }
    auto &schema = schemaFor(node, versions, path);
    SmallVector<Value> args;
    SmallVector<Type> results;
    SmallVector<Attribute> protos;
    for (auto &name : node.input())
      if (!name.empty())
        args.push_back(lookup(scope, name, path));
    for (auto &name : lifted)
      scope.erase(name);
    for (auto &name : node.output()) {
      if (name.empty())
        continue;
      auto it = types.find(name);
      if (it == types.end())
        throw Error(path + " has no inferred result type for " + name);
      results.push_back(checkedType(name, it->second));
      protos.push_back(b.getStringAttr(it->second.SerializeAsString()));
    }
    std::map<std::string, const onnx::GraphProto *> bodies;
    NamedAttrList attrs;
    for (auto &a : node.attribute()) {
      if (a.has_g())
        bodies.emplace(a.name(), &a.g());
      else
        attrs.set(a.name(), b.getStringAttr(a.SerializeAsString()));
    }
    SmallVector<Attribute> labels;
    for (auto &pair : bodies)
      labels.push_back(b.getStringAttr(pair.first));
    auto actual = attrs.getDictionary(b.getContext());
    ArrayAttr inputs = names(node.input()), outputs = names(node.output());
    auto call = OnnxOp::create(b, NameLoc::get(b.getStringAttr(path)), results, args, node.op_type(), node.domain(),
                               node.overload(), versions.at(node.domain()), schema.since_version(), actual,
                               defaults(b, schema, actual), inputs, outputs, b.getArrayAttr(labels),
                               b.getArrayAttr(protos), uint64_t(schema.GetNodeDeterminism()), bodies.size());
    if (upgraded) {
      call->setAttr("tsp_source.declared", b.getI64IntegerAttr(imported.at("")));
      SmallVector<Attribute> lNames, lKinds, lAttrs;
      SmallVector<int64_t> lSlots;
      for (const auto &item : upgradeInfo.lifted) {
        lNames.push_back(b.getStringAttr(item.name));
        lKinds.push_back(b.getStringAttr(item.kind));
        lAttrs.push_back(b.getStringAttr(item.attr));
        lSlots.push_back(item.slot);
      }
      call->setAttr("tsp_source.origin", b.getDictionaryAttr({
                                             b.getNamedAttr("kind", b.getStringAttr("legacy_upgrade")),
                                             b.getNamedAttr("source_path", b.getStringAttr(upgradeInfo.sourcePath)),
                                             b.getNamedAttr("source_domain", b.getStringAttr(source.domain())),
                                             b.getNamedAttr("source_op", b.getStringAttr(upgradeInfo.sourceOp)),
                                             b.getNamedAttr("source_opset", b.getI64IntegerAttr(upgradeInfo.sourceOpset)),
                                             b.getNamedAttr("source_since", b.getI64IntegerAttr(upgradeInfo.sourceSince)),
                                             b.getNamedAttr("target_opset", b.getI64IntegerAttr(upgradeInfo.targetOpset)),
                                             b.getNamedAttr("source_inputs", names(source.input())),
                                             b.getNamedAttr("source_outputs", names(source.output())),
                                             b.getNamedAttr("lifted_names", b.getArrayAttr(lNames)),
                                             b.getNamedAttr("lifted_kinds", b.getArrayAttr(lKinds)),
                                             b.getNamedAttr("lifted_attrs", b.getArrayAttr(lAttrs)),
                                             b.getNamedAttr("lifted_slots", b.getDenseI64ArrayAttr(lSlots)),
                                         }));
    } else if (helperOrigin) {
      call->setAttr("tsp_source.origin", helperOrigin);
    }
    call->setAttr("tsp.slots", slotMap(b, inputs, outputs));
    auto typesBound = bindings(call, schema);
    if (!typesBound)
      throw Error(path + " has inconsistent source type bindings");
    call->setAttr("bindings", typesBound);
    SmallVector<Attribute> formalNames;
    for (auto &[label, inner] : bodies) {
      SmallVector<Attribute> row;
      for (auto &arg : inner->input())
        row.push_back(b.getStringAttr(arg.name()));
      formalNames.push_back(b.getArrayAttr(row));
    }
    if (!formalNames.empty())
      call->setAttr("region_inputs", b.getArrayAttr(formalNames));
    unsigned region = 0;
    for (auto &[name, inner] : bodies) {
      OpBuilder::InsertionGuard guard(b);
      auto *block = b.createBlock(&call->getRegion(region++));
      for (auto &arg : inner->input())
        block->addArgument(checkedType(arg.name(), arg.type()), loc);
      emit(*inner, block, scope, types, path + "/" + name, false, versions);
    }
    // The parent results do not dominate its own regions.
    unsigned result = 0;
    for (auto &name : node.output())
      if (!name.empty())
        scope[name] = call.getResult(result++);
  }

  // A tensor that stores more or fewer values than its shape holds is malformed: ONNX's reference refuses it, and
  // reading only a prefix would compute with an arbitrary part of it.
  static void checkStoredCount(const onnx::TensorProto &t, Type type) {
    auto shaped = dyn_cast<RankedTensorType>(type);
    if (t.data_location() == onnx::TensorProto::EXTERNAL || !shaped || !shaped.hasStaticShape())
      return;
    Type elem = shaped.getElementType();
    int64_t count = shaped.getNumElements(), stored = 0, want = count;
    if (isa<StringType>(elem)) {
      stored = t.string_data_size();
    } else if (!elem.isIntOrFloat()) {
      return;
    } else {
      unsigned width = std::max(elem.getIntOrFloatBitWidth(), 1u);
      if (width == 1)
        width = 8; // a BOOL takes a byte, or an int32 entry, of its own; only 2- and 4-bit elements are packed
      if (t.has_raw_data()) {
        stored = int64_t(t.raw_data().size());
        want = (count * width + 7) / 8;
      } else if (width < 8) {
        stored = t.int32_data_size();
        want = (count * width + 7) / 8;
      } else if (elem.isF32()) {
        stored = t.float_data_size();
      } else if (elem.isF64()) {
        stored = t.double_data_size();
      } else if (elem.isUnsignedInteger(32) || elem.isUnsignedInteger(64)) {
        stored = t.uint64_data_size();
      } else if (elem.isInteger(64)) {
        stored = t.int64_data_size();
      } else {
        stored = t.int32_data_size();
      }
      if (t.has_raw_data() ? stored == want : stored == want || (!count && !stored))
        return;
      if (!t.has_raw_data() && !stored)
        return; // a tensor without data is reported where its values are read
    }
    if (stored != want)
      throw Error("initializer " + t.name() + " stores " + std::to_string(stored) +
                  (t.has_raw_data() ? " bytes" : " values") + " for a shape of " + std::to_string(count) +
                  " elements (" + std::to_string(want) + (t.has_raw_data() ? " bytes" : " values") + " expected)");
  }

  void emit(const onnx::GraphProto &graph, Block *block, Values scope, Types types, const std::string &path,
            bool functionBody, const VersionMap &versions) {
    b.setInsertionPointToEnd(block);
    for (auto &arg : graph.input())
      types[arg.name()] = arg.type();
    for (auto &info : graph.value_info())
      types[info.name()] = info.type();
    for (auto &out : graph.output())
      types[out.name()] = out.type();
    for (auto [arg, info] : llvm::zip(block->getArguments(), graph.input()))
      scope[info.name()] = arg;
    SmallVector<Attribute> overrides;
    SmallVector<int64_t> defaultInputs;
    auto literal = [&](const std::string &name, const onnx::TypeProto &proto, const std::string &bytes, bool sparse) {
      types.try_emplace(name, proto);
      Type type = checkedType(name, proto);
      auto it = scope.find(name);
      if (it == scope.end()) {
        scope[name] = LiteralOp::create(b, loc, type, name, bytes, sparse).getResult();
      } else {
        auto arg = dyn_cast<BlockArgument>(it->second);
        if (!arg || arg.getOwner() != block)
          throw Error("initializer hides outer definition " + name);
        defaultInputs.push_back(arg.getArgNumber());
        overrides.push_back(b.getDictionaryAttr({
            b.getNamedAttr("ordinal", b.getI64IntegerAttr(arg.getArgNumber())),
            b.getNamedAttr("value", b.getStringAttr(bytes)), b.getNamedAttr("sparse", b.getBoolAttr(sparse))}));
      }
    };
    for (auto &t : graph.initializer()) {
      auto type = tensorType(t.data_type(), t.dims(), false);
      checkStoredCount(t, checkedType(t.name(), type));
      literal(t.name(), type, t.SerializeAsString(), false);
    }
    for (auto &t : graph.sparse_initializer())
      literal(t.values().name(), tensorType(t.values().data_type(), t.dims(), true), t.SerializeAsString(), true);
    if (!overrides.empty())
      block->getParentOp()->setAttr("tsp_source.initializers", b.getArrayAttr(overrides));
    auto reserved = reservedNames(graph, scope, types);
    for (auto [i, node] : llvm::enumerate(graph.node()))
      apply(node, pathOf(path, node, i), scope, types, versions, reserved);

    SmallVector<Value> results;
    SmallVector<Attribute> outputs;
    for (auto &info : graph.output()) {
      results.push_back(lookup(scope, info.name(), path));
      outputs.push_back(b.getStringAttr(info.name()));
    }
    if (functionBody) {
      block->getParentOp()->setAttr("tsp_source.returns", b.getArrayAttr(outputs));
      block->getParentOp()->setAttr("tsp_source.default_inputs", b.getDenseI64ArrayAttr(defaultInputs));
      func::ReturnOp::create(b, loc, results);
    } else
      YieldOp::create(b, loc, results, b.getArrayAttr(outputs));
  }

public:
  GraphImporter(MLIRContext *context, const FunctionTable &functions)
      : b(context), loc(b.getUnknownLoc()), functions(functions) {}

  // Import the nodes of a graph in front of an operation of another source.
  SmallVector<Value> splice(Operation *before, const onnx::GraphProto &graph, ValueRange actuals,
                            const VersionMap &versions) {
    b.setInsertionPoint(before);
    Values scope;
    Types types;
    for (auto *list : {&graph.input(), &graph.value_info(), &graph.output()})
      for (auto &info : *list)
        types[info.name()] = info.type();
    for (auto [arg, info] : llvm::zip(actuals, graph.input()))
      scope[info.name()] = arg;
    auto reserved = reservedNames(graph, scope, types);
    for (auto [i, node] : llvm::enumerate(graph.node()))
      apply(node, pathOf("torch", node, i), scope, types, versions, reserved);
    SmallVector<Value> results;
    for (auto &info : graph.output())
      results.push_back(lookup(scope, info.name(), "torch"));
    return results;
  }

  OwningOpRef<ModuleOp> build(const onnx::GraphProto &graph, const SourceStorage &storage, const VersionMap &versions,
                              bool expand) {
    OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
    ArrayAttr inputs, outputs;
    auto args = signature(graph.input(), inputs);
    auto results = signature(graph.output(), outputs, true);
    b.setInsertionPointToStart(module->getBody());
    auto fn = func::FuncOp::create(b, loc, "main", b.getFunctionType(args, results));
    fn->setAttr("tsp.signature", b.getDictionaryAttr({b.getNamedAttr("inputs", inputs),
                                                    b.getNamedAttr("outputs", outputs)}));
    (*module)->setAttr("tsp.program", b.getDictionaryAttr({
        b.getNamedAttr("entry", FlatSymbolRefAttr::get(fn)), b.getNamedAttr("source", b.getStringAttr(storage.identity)),
        b.getNamedAttr("version", b.getI64IntegerAttr(1)), b.getNamedAttr("revision", b.getI64IntegerAttr(0)),
        b.getNamedAttr("level", b.getI64IntegerAttr(0))}));
    if (storage.manifest) {
      (*module)->setAttr("tsp_source.storage", storage.manifest);
      (*module)->setAttr("tsp_source.model", storage.manifest.get("model"));
    }
    auto symbols = constraints(graph);
    if (!symbols.empty())
      (*module)->setAttr("tsp.constraints", symbols);
    fn->setAttr("tsp_source.imports", encodeImports(b, versions));
    emit(graph, fn.addEntryBlock(), {}, {}, "main", true, versions);
    if (expand)
      expandEstimators(*module);
    if (failed(resolveCollectiveOps(*module)))
      return {};
    if (failed(verify(*module)))
      return {};
    auto index = ir::GraphIndex::build(*module);
    if (failed(index))
      return {};
    (*module)->setAttr("tsp.graph", index->encode(b.getContext(), 0));
    if (failed(verify(*module)))
      return {};
    return module;
  }
};

void checkModelInMemory(const onnx::ModelProto &model, StringRef path, bool hasExternal) {
  if (!model.ir_version())
    throw Error("The model does not have an ir_version set properly.");
  if (model.ir_version() > onnx::Version::IR_VERSION)
    throw Error("Model ir_version is higher than the checker supports.");
  llvm::StringSet<> metaKeys;
  if (model.metadata_props_size() > 1) {
    for (const auto &entry : model.metadata_props())
      if (!metaKeys.insert(entry.key()).second)
        throw Error("Your model has duplicate keys in metadata_props.");
  }
  onnx::checker::CheckerContext ctx;
  ctx.set_ir_version(static_cast<int>(model.ir_version()));
  std::unordered_map<std::string, int> opsetImports;
  for (const auto &opset : model.opset_import()) {
    if (opset.version() <= 0 || opset.version() > INT_MAX)
      throw Error("invalid opset import version");
    opsetImports[opset.domain()] = static_cast<int>(opset.version());
  }
  if (model.ir_version() >= 3) {
    if (opsetImports.empty())
      throw Error("model with IR version >= 3 must specify opset_import for ONNX");
  } else {
    if (opsetImports.empty())
      opsetImports[""] = 1;
    else
      throw Error("model with IR version < 3 cannot have opset_import specified");
  }
  ctx.set_opset_imports(std::move(opsetImports));
  if (hasExternal) {
    size_t pos = path.find_last_of("\\/");
    ctx.set_model_dir(pos == StringRef::npos ? "" : path.take_front(pos + 1).str());
  }
  onnx::checker::LexicalScopeContext lexCtx;
  onnx::checker::check_graph(model.graph(), ctx, lexCtx);
  if (ctx.get_ir_version() >= 0x00000008)
    onnx::checker::check_model_local_functions(model, ctx, lexCtx);
}
} // namespace

SmallVector<Value> splice(Operation *before, onnx::GraphProto graph, ValueRange actuals, const VersionMap &versions) {
  onnx::ModelProto none;
  FunctionTable functions(none);
  graph.set_name("torch");
  inferShapes(graph, versions, functions);
  // Inference numbers its unknown extents per graph. The same number in two
  // expansions does not mean the same extent.
  for (auto *list : {graph.mutable_value_info(), graph.mutable_output()})
    for (auto &info : *list)
      if (info.type().tensor_type().has_shape())
        for (auto &dim : *info.mutable_type()->mutable_tensor_type()->mutable_shape()->mutable_dim())
          if (dim.has_dim_param())
            dim.clear_dim_param();
  return GraphImporter(before->getContext(), functions).splice(before, graph, actuals, versions);
}

OwningOpRef<ModuleOp> importOnnx(MLIRContext &context, StringRef path, bool materializeExternal,
                                    bool expand) {
  context.getOrLoadDialect<func::FuncDialect>();
  context.getOrLoadDialect<SourceDialect>();
  try {
    auto buffer = llvm::MemoryBuffer::getFileOrSTDIN(path, false, false);
    if (!buffer)
      throw Error(buffer.getError().message());
    auto bytes = (*buffer)->getBuffer();
    onnx::ModelProto model;
    if (bytes.size() > INT_MAX || !model.ParseFromArray(bytes.data(), bytes.size()))
      throw Error("invalid or oversized ONNX protobuf");
    auto digest = llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes)), true);
    VersionMap versions = imports(model.opset_import());
    if (model.ir_version() < 3)
      versions.emplace("", 1);
    FunctionTable functions(model);
    functions.validate(model.graph().node(), versions, "main");
    auto storage = inspectStorage(&context, model, path, digest);
    checkModelInMemory(model, path, bool(storage.manifest));
    inferShapes(model, versions, functions);
    if (materializeExternal && storage.manifest)
      materializeExternalInitializers(model, path, storage.manifest);
    return GraphImporter(&context, functions).build(model.graph(), storage, versions, expand);
  } catch (const std::exception &e) {
    emitError(UnknownLoc::get(&context)) << path << ": " << e.what();
    return {};
  }
}

namespace {
struct OnnxDtypeInfo {
  const char *name;
  size_t itemBytes;
  unsigned bitWidth;
};

std::optional<OnnxDtypeInfo> onnxDtypeInfo(int32_t dt) {
  switch (dt) {
  case onnx::TensorProto::FLOAT: return OnnxDtypeInfo{"float32", 4, 32};
  case onnx::TensorProto::UINT8: return OnnxDtypeInfo{"uint8", 1, 8};
  case onnx::TensorProto::INT8: return OnnxDtypeInfo{"int8", 1, 8};
  case onnx::TensorProto::UINT16: return OnnxDtypeInfo{"uint16", 2, 16};
  case onnx::TensorProto::INT16: return OnnxDtypeInfo{"int16", 2, 16};
  case onnx::TensorProto::INT32: return OnnxDtypeInfo{"int32", 4, 32};
  case onnx::TensorProto::INT64: return OnnxDtypeInfo{"int64", 8, 64};
  case onnx::TensorProto::BOOL: return OnnxDtypeInfo{"bool", 1, 8};
  case onnx::TensorProto::FLOAT16: return OnnxDtypeInfo{"float16", 2, 16};
  case onnx::TensorProto::DOUBLE: return OnnxDtypeInfo{"float64", 8, 64};
  case onnx::TensorProto::UINT32: return OnnxDtypeInfo{"uint32", 4, 32};
  case onnx::TensorProto::UINT64: return OnnxDtypeInfo{"uint64", 8, 64};
  case onnx::TensorProto::BFLOAT16: return OnnxDtypeInfo{"bfloat16", 2, 16};
  case onnx::TensorProto::INT2: return OnnxDtypeInfo{"int2", 1, 2};
  case onnx::TensorProto::UINT2: return OnnxDtypeInfo{"uint2", 1, 2};
  case onnx::TensorProto::INT4: return OnnxDtypeInfo{"int4", 1, 4};
  case onnx::TensorProto::UINT4: return OnnxDtypeInfo{"uint4", 1, 4};
  case onnx::TensorProto::FLOAT4E2M1: return OnnxDtypeInfo{"float4_e2m1fn", 1, 4};
  case onnx::TensorProto::FLOAT8E4M3FN: return OnnxDtypeInfo{"float8_e4m3fn", 1, 8};
  case onnx::TensorProto::FLOAT8E4M3FNUZ: return OnnxDtypeInfo{"float8_e4m3fnuz", 1, 8};
  case onnx::TensorProto::FLOAT8E5M2: return OnnxDtypeInfo{"float8_e5m2", 1, 8};
  case onnx::TensorProto::FLOAT8E5M2FNUZ: return OnnxDtypeInfo{"float8_e5m2fnuz", 1, 8};
  case onnx::TensorProto::FLOAT8E8M0: return OnnxDtypeInfo{"float8_e8m0fnu", 1, 8};
  default: return std::nullopt;
  }
}

bool packedByteCount(OnnxDtypeInfo info, size_t count, size_t &bytes) {
  if (info.bitWidth >= 8) {
    if (count && info.itemBytes > size_t(-1) / count)
      return false;
    bytes = count * info.itemBytes;
    return true;
  }
  size_t perByte = 8 / info.bitWidth;
  bytes = (count + perByte - 1) / perByte;
  return true;
}

void unpackSubByteElements(llvm::ArrayRef<uint8_t> packed, OnnxDtypeInfo info, size_t count, std::string &out) {
  out.clear();
  out.reserve(count);
  unsigned mask = (1u << info.bitWidth) - 1u;
  size_t perByte = 8 / info.bitWidth;
  for (size_t i = 0; i < count; ++i) {
    // ONNX packs sub-byte values low-bits-first within each byte (e.g. INT4 low nibble = even index).
    // ml_dtypes stores int2/uint2/int4/uint4/float4_e2m1fn unpacked as raw code bits in the low bits of 1 byte.
    // Trailing padding bits beyond `count` are never read.
    uint8_t byte = packed[i / perByte];
    uint8_t code = static_cast<uint8_t>((byte >> ((i % perByte) * info.bitWidth)) & mask);
    out.push_back(static_cast<char>(code));
  }
}

template <typename T>
void appendLE(std::string &out, T val) {
  uint8_t buf[sizeof(T)];
  std::memcpy(buf, &val, sizeof(T));
  out.append(reinterpret_cast<const char *>(buf), sizeof(T));
}

bool tensorElementCount(const onnx::TensorProto &t, size_t &count) {
  count = 1;
  for (int64_t d : t.dims()) {
    if (d < 0)
      return false;
    if (d == 0) {
      count = 0;
      continue;
    }
    if (count && size_t(d) > (size_t(-1) / count))
      return false;
    count *= size_t(d);
  }
  return true;
}

bool extractTensorRawBytes(const onnx::TensorProto &t, OnnxDtypeInfo info, size_t count, std::string &out) {
  size_t packedNeed = 0;
  if (!packedByteCount(info, count, packedNeed))
    return false;
  out.clear();
  if (count == 0)
    return !t.has_raw_data() || t.raw_data().empty();
  if (info.bitWidth < 8) {
    std::string packed;
    if (t.has_raw_data()) {
      if (t.raw_data().size() != packedNeed)
        return false;
      packed = t.raw_data();
    } else {
      if (size_t(t.int32_data_size()) != packedNeed)
        return false;
      packed.reserve(packedNeed);
      for (int32_t v : t.int32_data())
        packed.push_back(static_cast<char>(uint8_t(v)));
    }
    unpackSubByteElements(llvm::arrayRefFromStringRef(packed), info, count, out);
    return true;
  }
  if (t.has_raw_data()) {
    if (t.raw_data().size() != packedNeed)
      return false;
    out = t.raw_data();
    return true;
  }
  out.reserve(packedNeed);
  switch (t.data_type()) {
  case onnx::TensorProto::FLOAT:
    if (size_t(t.float_data_size()) != count) return false;
    for (float v : t.float_data()) appendLE(out, v);
    return true;
  case onnx::TensorProto::DOUBLE:
    if (size_t(t.double_data_size()) != count) return false;
    for (double v : t.double_data()) appendLE(out, v);
    return true;
  case onnx::TensorProto::INT64:
    if (size_t(t.int64_data_size()) != count) return false;
    for (int64_t v : t.int64_data()) appendLE(out, v);
    return true;
  case onnx::TensorProto::UINT64:
  case onnx::TensorProto::UINT32:
    if (size_t(t.uint64_data_size()) != count) return false;
    for (uint64_t v : t.uint64_data()) {
      if (t.data_type() == onnx::TensorProto::UINT32) appendLE(out, uint32_t(v));
      else appendLE(out, v);
    }
    return true;
  case onnx::TensorProto::INT32:
  case onnx::TensorProto::INT16:
  case onnx::TensorProto::UINT16:
  case onnx::TensorProto::INT8:
  case onnx::TensorProto::UINT8:
  case onnx::TensorProto::BOOL:
  case onnx::TensorProto::FLOAT16:
  case onnx::TensorProto::BFLOAT16:
  case onnx::TensorProto::FLOAT8E4M3FN:
  case onnx::TensorProto::FLOAT8E4M3FNUZ:
  case onnx::TensorProto::FLOAT8E5M2:
  case onnx::TensorProto::FLOAT8E5M2FNUZ:
  case onnx::TensorProto::FLOAT8E8M0:
    if (size_t(t.int32_data_size()) != count) return false;
    for (int32_t v : t.int32_data()) {
      if (info.itemBytes == 4) appendLE(out, v);
      else if (info.itemBytes == 2) appendLE(out, uint16_t(v));
      else appendLE(out, uint8_t(v));
    }
    return true;
  default:
    return false;
  }
}

bool decodeSparseIndices(const onnx::TensorProto &tensor, SmallVectorImpl<int64_t> &values) {
  if (tensor.data_location() == onnx::TensorProto::EXTERNAL)
    return false;
  if (tensor.data_type() != onnx::TensorProto::INT64 && tensor.data_type() != onnx::TensorProto::INT32)
    return false;
  size_t total = 0;
  if (!tensorElementCount(tensor, total))
    return false;
  values.clear();
  values.reserve(total);
  if (tensor.has_raw_data()) {
    size_t elemSize = tensor.data_type() == onnx::TensorProto::INT64 ? 8 : 4;
    if (tensor.raw_data().size() != total * elemSize)
      return false;
    const char *raw = tensor.raw_data().data();
    for (size_t i = 0; i < total; ++i) {
      if (elemSize == 8) {
        int64_t v = 0;
        std::memcpy(&v, raw + i * 8, 8);
        values.push_back(v);
      } else {
        int32_t v = 0;
        std::memcpy(&v, raw + i * 4, 4);
        values.push_back(int64_t(v));
      }
    }
    return true;
  }
  if (tensor.data_type() == onnx::TensorProto::INT64) {
    if (size_t(tensor.int64_data_size()) != total)
      return false;
    values.append(tensor.int64_data().begin(), tensor.int64_data().end());
    return true;
  }
  if (size_t(tensor.int32_data_size()) != total)
    return false;
  for (int32_t v : tensor.int32_data())
    values.push_back(int64_t(v));
  return true;
}

std::string typeToString(Attribute attr) {
  auto typeAttr = dyn_cast_or_null<TypeAttr>(attr);
  if (!typeAttr)
    return "";
  std::string buf;
  llvm::raw_string_ostream os(buf);
  typeAttr.getValue().print(os);
  return buf;
}
} // namespace

LogicalResult exportDefaultsManifest(ModuleOp module, StringRef sourcePath, StringRef outPath) {
  auto program = module->getAttrOfType<DictionaryAttr>("tsp.program");
  auto sourceRev = program ? program.getAs<StringAttr>("source") : StringAttr();
  auto entrySym = program ? program.getAs<FlatSymbolRefAttr>("entry") : FlatSymbolRefAttr();
  auto fn = entrySym ? module.lookupSymbol<func::FuncOp>(entrySym.getAttr()) : func::FuncOp();
  auto sig = fn ? fn->getAttrOfType<DictionaryAttr>("tsp.signature") : DictionaryAttr();
  auto inPorts = sig ? sig.getAs<ArrayAttr>("inputs") : ArrayAttr();
  if (!sourceRev || !fn || !inPorts)
    return module.emitError("missing typed entry signature for defaults manifest");

  llvm::json::Array inputsJson;
  std::map<int64_t, std::pair<std::string, std::string>> byOrdinal;
  for (Attribute item : inPorts) {
    auto port = dyn_cast<DictionaryAttr>(item);
    auto ordAttr = port ? port.getAs<IntegerAttr>("ordinal") : IntegerAttr();
    auto nameAttr = port ? port.getAs<StringAttr>("name") : StringAttr();
    auto roleAttr = port ? port.getAs<StringAttr>("role") : StringAttr();
    if (!ordAttr || !nameAttr || !roleAttr)
      return module.emitError("incomplete typed entry input descriptor");
    int64_t ord = ordAttr.getInt();
    std::string nm = nameAttr.getValue().str();
    std::string rl = roleAttr.getValue().str();
    if (!byOrdinal.emplace(ord, std::make_pair(nm, rl)).second)
      return module.emitError("duplicate entry input ordinal in defaults manifest");
    inputsJson.push_back(llvm::json::Object{
        {"ordinal", ord},
        {"name", nm},
        {"role", rl},
        {"type", typeToString(port.get("type"))},
    });
  }

  auto storage = module->getAttrOfType<DictionaryAttr>("tsp_source.storage");
  auto bindings = storage ? storage.getAs<ArrayAttr>("bindings") : ArrayAttr();
  auto slices = storage ? storage.getAs<ArrayAttr>("slices") : ArrayAttr();
  std::map<std::pair<std::string, std::string>, std::pair<int64_t, int64_t>> extIndex;
  if (bindings && slices) {
    for (size_t idx = 0; idx < bindings.size(); ++idx) {
      auto row = dyn_cast<DictionaryAttr>(bindings[idx]);
      if (!row)
        continue;
      auto nm = row.getAs<StringAttr>("name");
      auto ph = row.getAs<StringAttr>("proto");
      auto si = row.getAs<IntegerAttr>("slice");
      if (!nm || !ph || !si || si.getInt() < 0 || size_t(si.getInt()) >= slices.size())
        continue;
      auto sl = dyn_cast<DictionaryAttr>(slices[size_t(si.getInt())]);
      auto len = sl ? sl.getAs<IntegerAttr>("length") : IntegerAttr();
      if (!len)
        continue;
      extIndex[{nm.getValue().str(), ph.getValue().str()}] = {int64_t(idx), len.getInt()};
    }
  }

  auto parent = llvm::sys::path::parent_path(sourcePath);
  std::string rootDir = parent.empty() ? "." : parent.str();
  auto defaultOrds = fn->getAttrOfType<DenseI64ArrayAttr>("tsp_source.default_inputs");
  auto initAttrs = fn->getAttrOfType<ArrayAttr>("tsp_source.initializers");

  std::set<int64_t> expectedOrds;
  if (defaultOrds)
    for (int64_t o : defaultOrds.asArrayRef())
      if (!expectedOrds.insert(o).second)
        return module.emitError("duplicate ordinal in tsp_source.default_inputs");

  llvm::json::Array defaultsJson, skippedJson;
  std::set<int64_t> seenOrds;
  if (initAttrs) {
    for (Attribute attr : initAttrs) {
      auto row = dyn_cast<DictionaryAttr>(attr);
      auto ordAttr = row ? row.getAs<IntegerAttr>("ordinal") : IntegerAttr();
      auto sparseAttr = row ? row.getAs<BoolAttr>("sparse") : BoolAttr();
      auto valAttr = row ? row.getAs<StringAttr>("value") : StringAttr();
      if (!ordAttr || !sparseAttr || !valAttr)
        return module.emitError("malformed entry in tsp_source.initializers");
      int64_t ord = ordAttr.getInt();
      if (!seenOrds.insert(ord).second)
        return module.emitError("duplicate ordinal in tsp_source.initializers");
      auto it = byOrdinal.find(ord);
      if (it == byOrdinal.end())
        return module.emitError("initializer ordinal does not match any entry input");
      const auto &[name, role] = it->second;
      StringRef rawProto = valAttr.getValue();
      std::string protoSha = llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(rawProto)), true);

      if (sparseAttr.getValue()) {
        onnx::SparseTensorProto sp;
        if (!sp.ParseFromArray(rawProto.data(), int(rawProto.size())))
          return module.emitError("invalid serialized SparseTensorProto in IR-0");
        if (sp.values().data_location() == onnx::TensorProto::EXTERNAL) {
          skippedJson.push_back(llvm::json::Object{{"ordinal", ord}, {"name", name}, {"reason", "sparse_external"}});
          continue;
        }
        auto info = onnxDtypeInfo(sp.values().data_type());
        size_t valCount = 0;
        if (!info || !tensorElementCount(sp.values(), valCount)) {
          skippedJson.push_back(llvm::json::Object{{"ordinal", ord}, {"name", name}, {"reason", "sparse_unsupported"}});
          continue;
        }
        std::string valBytes;
        SmallVector<int64_t> indices;
        if (!extractTensorRawBytes(sp.values(), *info, valCount, valBytes) || !decodeSparseIndices(sp.indices(), indices)) {
          skippedJson.push_back(llvm::json::Object{{"ordinal", ord}, {"name", name}, {"reason", "sparse_unsupported"}});
          continue;
        }
        llvm::json::Array shapeJson;
        size_t denseElems = 1;
        bool badShape = false;
        for (int64_t d : sp.dims()) {
          if (d < 0) badShape = true;
          shapeJson.push_back(d);
          if (d == 0) denseElems = 0;
          else if (denseElems && size_t(d) <= size_t(-1) / denseElems) denseElems *= size_t(d);
          else badShape = true;
        }
        if (badShape || denseElems > (64ULL * 1024 * 1024 / std::max<size_t>(1, info->itemBytes))) {
          skippedJson.push_back(llvm::json::Object{{"ordinal", ord}, {"name", name}, {"reason", "sparse_unsupported"}});
          continue;
        }
        std::string dense(denseElems * info->itemBytes, '\0');
        std::vector<int64_t> strides(size_t(sp.dims_size()), 1);
        for (int i = sp.dims_size() - 2; i >= 0; --i)
          strides[size_t(i)] = strides[size_t(i + 1)] * sp.dims(i + 1);
        if (sp.indices().dims_size() == 1 && size_t(indices.size()) == valCount) {
          for (size_t i = 0; i < valCount; ++i)
            if (indices[i] >= 0 && size_t(indices[i]) < denseElems)
              std::memcpy(dense.data() + size_t(indices[i]) * info->itemBytes, valBytes.data() + i * info->itemBytes, info->itemBytes);
        } else if (sp.indices().dims_size() == 2 && sp.indices().dims(1) == sp.dims_size() &&
                   size_t(indices.size()) == valCount * size_t(sp.dims_size())) {
          size_t rank = size_t(sp.dims_size());
          for (size_t i = 0; i < valCount; ++i) {
            size_t flat = 0;
            bool ok = true;
            for (size_t ax = 0; ax < rank; ++ax) {
              int64_t coord = indices[i * rank + ax];
              if (coord < 0 || coord >= sp.dims(int(ax))) { ok = false; break; }
              flat += size_t(coord) * size_t(strides[ax]);
            }
            if (ok && flat < denseElems)
              std::memcpy(dense.data() + flat * info->itemBytes, valBytes.data() + i * info->itemBytes, info->itemBytes);
          }
        } else {
          skippedJson.push_back(llvm::json::Object{{"ordinal", ord}, {"name", name}, {"reason", "sparse_unsupported"}});
          continue;
        }
        std::string rawSha = llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(dense)), true);
        defaultsJson.push_back(llvm::json::Object{
            {"ordinal", ord},
            {"name", name},
            {"role", role},
            {"sparse", true},
            {"dtype", info->name},
            {"shape", std::move(shapeJson)},
            {"data", llvm::encodeBase64(dense)},
            {"sha256", rawSha},
            {"proto_sha256", protoSha},
        });
        continue;
      }

      onnx::TensorProto t;
      if (!t.ParseFromArray(rawProto.data(), int(rawProto.size())))
        return module.emitError("invalid serialized TensorProto in IR-0");
      if (t.data_type() == onnx::TensorProto::STRING) {
        size_t strCount = 0;
        if (!tensorElementCount(t, strCount) || size_t(t.string_data_size()) != strCount) {
          skippedJson.push_back(llvm::json::Object{{"ordinal", ord}, {"name", name}, {"reason", "string_invalid"}});
          continue;
        }
        llvm::json::Array shapeJson;
        for (int64_t d : t.dims())
          shapeJson.push_back(d);
        llvm::json::Array stringsJson;
        llvm::SHA256 strHash;
        strHash.update("opentsp.strings.v1");
        for (const std::string &sv : t.string_data()) {
          std::string prefix = std::to_string(sv.size()) + ":";
          strHash.update(prefix);
          strHash.update(sv);
          stringsJson.push_back(sv);
        }
        std::string rawSha = llvm::toHex(strHash.final(), true);
        defaultsJson.push_back(llvm::json::Object{
            {"ordinal", ord},
            {"name", name},
            {"role", role},
            {"sparse", false},
            {"dtype", "string"},
            {"shape", std::move(shapeJson)},
            {"strings", std::move(stringsJson)},
            {"sha256", rawSha},
            {"proto_sha256", protoSha},
        });
        continue;
      }
      auto info = onnxDtypeInfo(t.data_type());
      size_t count = 0;
      if (!info || !tensorElementCount(t, count)) {
        skippedJson.push_back(llvm::json::Object{{"ordinal", ord}, {"name", name}, {"reason", "unsupported_dtype"}});
        continue;
      }
      std::string rawBytes;
      if (t.data_location() == onnx::TensorProto::EXTERNAL) {
        auto bi = extIndex.find({name, protoSha});
        if (bi == extIndex.end())
          return module.emitError("external default initializer is not bound in tsp_source.storage: ") << name;
        auto extBytes = readExternal(module, rootDir, bi->second.first, 0, bi->second.second);
        if (failed(extBytes))
          return failure();
        size_t packedNeed = 0;
        if (!packedByteCount(*info, count, packedNeed))
          return module.emitError("external default byte count overflow: ") << name;
        if (extBytes->size() != packedNeed)
          return module.emitError("external default byte count mismatch: ") << name;
        if (info->bitWidth < 8)
          unpackSubByteElements(*extBytes, *info, count, rawBytes);
        else
          rawBytes.assign(reinterpret_cast<const char *>(extBytes->data()), extBytes->size());
      } else {
        if (!extractTensorRawBytes(t, *info, count, rawBytes))
          return module.emitError("invalid dense default tensor payload: ") << name;
      }
      llvm::json::Array shapeJson;
      for (int64_t d : t.dims())
        shapeJson.push_back(d);
      std::string rawSha = llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(rawBytes)), true);
      defaultsJson.push_back(llvm::json::Object{
          {"ordinal", ord},
          {"name", name},
          {"role", role},
          {"sparse", false},
          {"dtype", info->name},
          {"shape", std::move(shapeJson)},
          {"data", llvm::encodeBase64(rawBytes)},
          {"sha256", rawSha},
          {"proto_sha256", protoSha},
      });
    }
  }
  if (seenOrds != expectedOrds)
    return module.emitError("tsp_source.default_inputs disagrees with tsp_source.initializers");

  llvm::json::Array defaultOrdsJson;
  for (int64_t o : expectedOrds)
    defaultOrdsJson.push_back(o);

  struct DigestRow {
    int64_t ordinal;
    std::string name, role, kind, tag, shape, sha, protoSha;
  };
  std::vector<DigestRow> digestRows;
  for (const auto &v : defaultsJson) {
    const auto *obj = v.getAsObject();
    std::string shapeStr;
    if (const auto *arr = obj->getArray("shape")) {
      for (size_t i = 0; i < arr->size(); ++i) {
        if (i) shapeStr += ',';
        shapeStr += std::to_string(*(*arr)[i].getAsInteger());
      }
    }
    digestRows.push_back({
        *obj->getInteger("ordinal"),
        obj->getString("name")->str(),
        obj->getString("role")->str(),
        *obj->getBoolean("sparse") ? "sparse" : "dense",
        obj->getString("dtype")->str(),
        shapeStr,
        obj->getString("sha256")->str(),
        obj->getString("proto_sha256")->str(),
    });
  }
  for (const auto &v : skippedJson) {
    const auto *obj = v.getAsObject();
    int64_t ord = *obj->getInteger("ordinal");
    const auto &[nm, rl] = byOrdinal.at(ord);
    digestRows.push_back({ord, nm, rl, "skipped", obj->getString("reason")->str(), "", "", ""});
  }
  std::sort(digestRows.begin(), digestRows.end(), [](const DigestRow &a, const DigestRow &b) {
    return a.ordinal < b.ordinal;
  });
  llvm::SHA256 manHash;
  manHash.update("opentsp.defaults.v1");
  auto feedField = [&](StringRef f) {
    std::string pfx = std::to_string(f.size()) + ":";
    manHash.update(pfx);
    manHash.update(f);
  };
  for (const auto &r : digestRows) {
    std::string ordS = std::to_string(r.ordinal);
    feedField(ordS);
    feedField(r.name);
    feedField(r.role);
    feedField(r.kind);
    feedField(r.tag);
    feedField(r.shape);
    feedField(r.sha);
    feedField(r.protoSha);
  }
  std::string manDigest = llvm::toHex(manHash.final(), true);

  llvm::json::Object root{
      {"format", "opentsp.input-defaults.v1"},
      {"source", sourceRev.getValue().str()},
      {"entry", entrySym.getValue().str()},
      {"inputs", std::move(inputsJson)},
      {"default_ordinals", std::move(defaultOrdsJson)},
      {"defaults", std::move(defaultsJson)},
      {"skipped", std::move(skippedJson)},
      {"defaults_digest", manDigest},
  };
  if (auto modelHash = module->getAttrOfType<StringAttr>("tsp_source.model"))
    root["model"] = modelHash.getValue().str();

  std::error_code ec;
  llvm::raw_fd_ostream os(outPath, ec);
  if (ec)
    return module.emitError("cannot open defaults manifest output: ") << ec.message();
  os << llvm::json::Value(std::move(root)) << "\n";
  os.close();
  if (os.has_error())
    return module.emitError("failed writing defaults manifest");
  return success();
}
} // namespace tspc::source
