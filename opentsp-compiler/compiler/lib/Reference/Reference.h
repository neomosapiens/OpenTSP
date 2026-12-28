// Test-only IR observation. Never link into a compiler or deployment binary.
#ifndef TSPC_REFERENCE_H
#define TSPC_REFERENCE_H
#include "tspc/IR/Semantics.h"
#include "tspc/IR/Dispatch.h"
#include "tspc/Source/SourceOps.h"
#include "llvm/Support/JSON.h"
#include <cstring>
#include <functional>
#include <stdexcept>

namespace mlir::stablehlo { class Process; }
namespace tspc::reference {
using Error = std::runtime_error;
using ir::Extents;
namespace json = llvm::json;

bool compatible(mlir::Type actual, mlir::Type expected);
int64_t elements(llvm::ArrayRef<int64_t> dims);

struct Tensor {
  mlir::Type element;
  std::vector<Tensor> members;
  Extents shape;
  std::shared_ptr<std::vector<uint8_t>> data;
  std::shared_ptr<std::vector<std::string>> strings;
  // Logical-to-backing indices for a noncontiguous mutable observer view.
  std::shared_ptr<std::vector<int64_t>> addresses;
  int64_t storage(int64_t i) const { return addresses ? addresses->at(i) : i; }
  std::function<void(int64_t, llvm::MutableArrayRef<uint8_t>)> window;

  Tensor() = default;
  Tensor(mlir::Type element, Extents shape);

  int64_t count() const { return elements(shape); }
  size_t width() const;
  const std::string &stringAt(int64_t i) const;
  json::Object encode() const;
  static Tensor decode(mlir::Type type, const json::Value &item);
  static Tensor literal(mlir::Operation *op, llvm::StringRef payload, bool sparse, llvm::StringRef root);
  void copy(int64_t start, llvm::MutableArrayRef<uint8_t> target) const;
  void copyFrom(int64_t to, const Tensor &other, int64_t from, int64_t length);

  template <class T> T read(int64_t i) const {
    if (sizeof(T) != width() || i < 0 || i >= count())
      throw Error("invalid reference read");
    T value;
    copy(i, {reinterpret_cast<uint8_t *>(&value), sizeof(T)});
    return value;
  }

  template <class T> void write(int64_t i, T value) {
    if (!data || sizeof(T) != width() || i < 0 || i >= count())
      throw Error("invalid reference write");
    std::memcpy(data->data() + storage(i) * sizeof(T), &value, sizeof(T));
  }
};

using Results = llvm::SmallVector<Tensor, 2>;
Extents broadcast(llvm::ArrayRef<Tensor> values);
int64_t broadcastOffset(const Tensor &input, llvm::ArrayRef<int64_t> shape, int64_t index);
Tensor concatenate(llvm::ArrayRef<Tensor> args, int64_t axis);
// One invocation of a numerical primitive in IR-0 or a typed step in IR-1.
// Operand and region positions refer to the live operation in either case.
struct Application {
  mlir::Operation *body;
  llvm::StringRef kind;
  mlir::DictionaryAttr params;
  int64_t revision;

  Application(source::OnnxOp op);
  Application(mlir::Operation *operation, llvm::StringRef kind, mlir::DictionaryAttr program);
  mlir::Operation *operator->() const { return body; }
  auto getResult(unsigned i) const { return body->getResult(i); }
  unsigned getNumResults() const { return body->getNumResults(); }
  auto &getRegion(unsigned i) const { return body->getRegion(i); }
  mlir::ArrayAttr getRegionNames() const;
  llvm::StringRef getKind() const { return kind; }
  int64_t getSince() const { return revision; }
  std::optional<int64_t> integer(llvm::StringRef key) const;
  std::optional<llvm::SmallVector<int64_t>> array(llvm::StringRef key) const;
};

Tensor quantize(Application op, llvm::ArrayRef<Tensor> args);
Tensor container(Application op, llvm::ArrayRef<Tensor> operands);
Tensor metadata(Application op, llvm::ArrayRef<Tensor> args);
Tensor pointwise(llvm::StringRef kind, mlir::Type element, llvm::ArrayRef<Tensor> operands);
Tensor gather(Application op, const Tensor &data, const Tensor &indices);
Results collective(mlir::DictionaryAttr request, llvm::ArrayRef<Tensor> inputs);
Results rank(Application op, llvm::ArrayRef<Tensor> operands);

class Events;
class Streams;

class Evaluator {
  mlir::ModuleOp module;
  llvm::StringRef root;
  ir::GraphIndex index;
  ir::SemanticFacts facts;
  llvm::DenseMap<mlir::Value, Tensor> values;
  mlir::stablehlo::Process *process;
  json::Array outfeed;
  json::Array trace;
  json::Array regionArguments;
  std::shared_ptr<Events> events;
  std::shared_ptr<Streams> streams;
  Results modifiedAttention(Application op, llvm::ArrayRef<Tensor> args);
  Results draw(Application call, llvm::ArrayRef<Tensor> args);
  int64_t streamSite(mlir::Operation *op);
  Results stableDraw(mlir::Operation *op, llvm::ArrayRef<Tensor> args);
  const ir::Dispatch policy;
  const llvm::StringRef fault;
  json::Array dispatch;
  Results steps(mlir::Operation *op, llvm::ArrayRef<Tensor> inputs);
  Tensor map(mlir::Operation *op, llvm::ArrayRef<Tensor> inputs);
  llvm::DenseMap<const std::vector<uint8_t> *, int64_t> writes;
  Results conditional(mlir::Operation *op, llvm::ArrayRef<Tensor> inputs);
  Results loop(mlir::Operation *op, llvm::ArrayRef<Tensor> inputs);
  Results stable(mlir::Operation &op, llvm::ArrayRef<Tensor> inputs);
  Results iterationValues(mlir::Operation *op, llvm::StringRef symbol, mlir::ArrayAttr bindings,
                          llvm::ArrayRef<Tensor> args);
  Results iterate(mlir::Operation *op, llvm::StringRef symbol, mlir::ArrayAttr bindings,
                  llvm::ArrayRef<Tensor> args);
  json::Array state(mlir::func::FuncOp entry, llvm::ArrayRef<Tensor> args, llvm::ArrayRef<Tensor> results);

  void assign(mlir::Value v, Tensor t);
  Results run(mlir::Block &block, llvm::ArrayRef<Tensor> arguments);
  Results control(Application call, llvm::ArrayRef<Tensor> args);
  Results apply(Application call, llvm::ArrayRef<Tensor> args);

public:
  Evaluator(mlir::ModuleOp module, llvm::StringRef root, ir::ProviderMode mode, llvm::StringRef fault,
            mlir::stablehlo::Process *process = nullptr)
      : module(module), root(root), process(process), policy(mode), fault(fault) {}
  json::Object observe(const json::Array &feeds);
};
json::Object observeGrid(mlir::ModuleOp first, const json::Object &request, llvm::StringRef root,
                         ir::ProviderMode mode, llvm::StringRef fault);
} // namespace tspc::reference
#endif
