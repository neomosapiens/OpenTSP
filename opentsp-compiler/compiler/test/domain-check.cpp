// Verify semantic transfer and sensitivity analysis isolate ONNX domains.
// Custom-domain operations sharing default-domain names (TopK, Add) must never
// trigger ai.onnx ranking/broadcast transfer errors or false sensitivity roots.
#include "tspc/IR/Graph.h"
#include "tspc/IR/Program.h"
#include "tspc/IR/Semantics.h"
#include "tspc/Source/Import.h"
#include "tspc/Source/Onnx.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "onnx/defs/schema.h"
#include "onnx/onnx-ml.pb.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <fstream>
#include <string>

using namespace mlir;
namespace json = llvm::json;

namespace {
void addTensorValue(onnx::ValueInfoProto *info, const std::string &name,
                    std::initializer_list<int64_t> dims) {
  info->set_name(name);
  auto *tt = info->mutable_type()->mutable_tensor_type();
  tt->set_elem_type(onnx::TensorProto::FLOAT);
  auto *shape = tt->mutable_shape();
  for (int64_t d : dims)
    shape->add_dim()->set_dim_value(d);
}

void registerCustomSchemas() {
  static bool registered = []() {
    auto &domains = onnx::OpSchemaRegistry::DomainToVersionRange::Instance();
    if (!domains.Map().count("test.custom"))
      domains.AddDomainToVersion("test.custom", 1, 1);

    onnx::OpSchema topk("TopK", __FILE__, __LINE__);
    topk.SetDomain("test.custom")
        .SinceVersion(1)
        .Input(0, "X", "Custom TopK input", "T")
        .Output(0, "Y", "Custom TopK output", "T")
        .TypeConstraint("T", {"tensor(float)"}, "float32 tensor")
        .Finalize();
    onnx::OpSchemaRegistry::OpSchemaRegisterOnce regTopk(std::move(topk), 0, true);

    onnx::OpSchema add("Add", __FILE__, __LINE__);
    add.SetDomain("test.custom")
        .SinceVersion(1)
        .Input(0, "A", "First custom operand", "T")
        .Input(1, "B", "Second custom operand", "T")
        .Output(0, "Y", "Custom Add output", "T")
        .TypeConstraint("T", {"tensor(float)"}, "float32 tensor")
        .Finalize();
    onnx::OpSchemaRegistry::OpSchemaRegisterOnce regAdd(std::move(add), 0, true);
    return true;
  }();
  (void)registered;
}
} // namespace

int main() {
  registerCustomSchemas();

  onnx::ModelProto model;
  model.set_ir_version(9);
  auto *defaultImport = model.add_opset_import();
  defaultImport->set_domain("");
  defaultImport->set_version(18);
  auto *customImport = model.add_opset_import();
  customImport->set_domain("test.custom");
  customImport->set_version(1);

  auto *graph = model.mutable_graph();
  graph->set_name("domain_isolation");
  addTensorValue(graph->add_input(), "x", {2, 3});
  addTensorValue(graph->add_input(), "b", {4, 5});
  addTensorValue(graph->add_value_info(), "y1", {2, 3});
  addTensorValue(graph->add_output(), "y1", {2, 3});
  addTensorValue(graph->add_output(), "y2", {2, 3});

  auto *topkNode = graph->add_node();
  topkNode->set_domain("test.custom");
  topkNode->set_op_type("TopK");
  topkNode->set_name("custom_topk");
  topkNode->add_input("x");
  topkNode->add_output("y1");

  auto *addNode = graph->add_node();
  addNode->set_domain("test.custom");
  addNode->set_op_type("Add");
  addNode->set_name("custom_add");
  addNode->add_input("y1");
  addNode->add_input("b");
  addNode->add_output("y2");

  llvm::SmallString<128> tempPath;
  int fd = -1;
  if (auto ec = llvm::sys::fs::createTemporaryFile("tspc-domain-check", "onnx", fd, tempPath)) {
    llvm::errs() << "failed to create temp onnx file: " << ec.message() << "\n";
    return 2;
  }
  llvm::scope_exit cleanup([&]() { llvm::sys::fs::remove(tempPath); });
  {
    std::string serialized = model.SerializeAsString();
    llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
    os.write(serialized.data(), serialized.size());
  }

  DialectRegistry registry;
  tspc::ir::registerProgramDialect(registry);
  registry.insert<func::FuncDialect>();
  MLIRContext context(registry);

  auto module = tspc::source::importOnnx(context, tempPath);
  if (!module) {
    llvm::errs() << "domain isolation import failed unexpectedly\n";
    return 1;
  }
  auto index = tspc::ir::GraphIndex::build(*module);
  if (failed(index)) {
    llvm::errs() << "failed to build GraphIndex for custom-domain model\n";
    return 1;
  }
  auto facts = tspc::ir::SemanticFacts::infer(*module, *index, {});
  if (failed(facts)) {
    llvm::errs() << "SemanticFacts::infer misapplied default-domain ONNX transfer to custom-domain ops\n";
    return 1;
  }
  if (!facts->decisions.empty()) {
    llvm::errs() << "unexpected default-domain decisions emitted for custom-domain TopK (count="
                 << facts->decisions.size() << ")\n";
    return 1;
  }
  size_t sensitiveCount = 0;
  for (const auto &v : facts->values)
    if (v.sensitive)
      ++sensitiveCount;
  if (sensitiveCount != 0) {
    llvm::errs() << "custom-domain TopK triggered false precision sensitivity on "
                 << sensitiveCount << " value(s)\n";
    return 1;
  }

  json::Object report{
      {"ok", true},
      {"values", int64_t(facts->values.size())},
      {"decisions", int64_t(facts->decisions.size())},
      {"sensitive", int64_t(sensitiveCount)},
  };
  llvm::outs() << json::Value(std::move(report)) << "\n";
  return 0;
}
