#ifndef TSPC_REFERENCE_EVENTS_H
#define TSPC_REFERENCE_EVENTS_H
#include "Reference.h"
#include <map>
#include <set>

namespace tspc::reference {
// Observe the actual backing allocation of each view. Hold weak identities
// so a recycled address cannot accidentally inherit the previous version.
class Events {
  using Storage = std::weak_ptr<std::vector<uint8_t>>;
  struct Version {
    int64_t root;
    int64_t number;
  };
  struct Event {
    std::optional<int64_t> resource;
    json::Object record;
  };

  mlir::func::FuncOp entry;
  Results original;
  std::map<Storage, Version, std::owner_less<Storage>> cells;
  std::map<unsigned, unsigned> mutations;
  std::map<int64_t, int64_t> issued, communicators;
  std::set<int64_t> active;
  std::vector<Event> history;

public:
  struct Read {
    unsigned operand;
    Version version;
    json::Object snapshot;
    bool commit;
  };
  using Reads = std::vector<Read>;

  Events(mlir::func::FuncOp entry, llvm::ArrayRef<Tensor> args);
  Reads begin(mlir::Operation *op, const ir::GraphIndex &index, llvm::ArrayRef<Tensor> inputs);
  void finish(mlir::Operation *op, int64_t node, Reads reads,
              llvm::ArrayRef<Tensor> inputs, llvm::ArrayRef<Tensor> outputs);
  void stream(int64_t site, int64_t seed, int64_t before, int64_t after) {
    history.push_back({std::nullopt, json::Object{{"stream", json::Array{site, seed, before, after}}}});
  }
  json::Array take();
};
} // namespace tspc::reference
#endif
