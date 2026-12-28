// A provider can inspect the request only after the inherited policy check.
// Passing the same policy to child kernels prevents a local default changing it.
#ifndef TSPC_IR_DISPATCH_H
#define TSPC_IR_DISPATCH_H
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <atomic>

namespace tspc::ir {
enum class ProviderMode { Mandatory, Selected };
enum class Attempt { Disabled, Declined, Applied };
class Dispatch;

/// Every optional implementation takes a permit, and only a dispatch that allows optional providers can make one.
/// No kernel, however deeply it is nested, can therefore reach an optional implementation without a request.
class Permit {
  friend class Dispatch;
  Permit() = default;

public:
  Permit(const Permit &) = delete;
};

class Dispatch {
  const ProviderMode mode;
  static inline std::atomic<bool> trapped{false};

public:
  /// Disable optional providers in the whole process, for all threads and for policies that a child creates itself.
  static void trap() { trapped = true; }
  explicit Dispatch(ProviderMode mode) : mode(mode) {}
  bool selected() const { return mode == ProviderMode::Selected; }

  // A decline leaves the caller's required route intact. Disabled is a
  // policy violation, distinct from a legitimate capability miss.
  Attempt request(llvm::function_ref<bool(const Permit &)> provider) const {
    if (!selected() || trapped)
      return Attempt::Disabled;
    return provider(Permit()) ? Attempt::Applied : Attempt::Declined;
  }
};
} // namespace tspc::ir
#endif
