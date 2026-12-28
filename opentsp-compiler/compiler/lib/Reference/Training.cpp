// Variadic training updates read all incoming parameter groups before
// publishing the new parameter and accumulator groups in schema order.
#include "Operators.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
Results training(Call call) {
  const bool adam = call.name == "Adam", adagrad = call.name == "Adagrad";
  auto args = call.inputs;
  size_t groups = adam ? 4 : 3;
  if (args.size() < 2 + groups || (args.size() - 2) % groups ||
      args[0].count() != 1 || args[1].count() != 1)
    throw Error("invalid optimizer group signature");
  size_t count = (args.size() - 2) / groups;
  Results out((groups - 1) * count);
  int64_t step = args[1].read<int64_t>(0);
  Real rate = number(args[0], 0), norm = call.scalar("norm_coefficient", 0);
  Real alpha = call.scalar("alpha", .9f), beta = call.scalar("beta", .999f);
  Real post = call.scalar("norm_coefficient_post", 0);
  Real epsilon = call.scalar("epsilon", 1e-6f);
  bool nesterov = call.text("mode") == "nesterov";
  if (adagrad)
    rate /= 1 + step * Real(call.scalar("decay_factor", 0));
  if (adam && step > 0)
    rate *= std::sqrt(1 - std::pow(beta, step)) / (1 - std::pow(alpha, step));
  for (size_t j = 0; j < count; ++j) {
    const auto &x = args[2 + j], &g = args[2 + j + count], &v = args[2 + j + 2 * count];
    for (size_t k = 1; k < groups; ++k)
      if (args[2 + j + k * count].shape != x.shape)
        throw Error("optimizer group shape mismatch");
    for (size_t k = 0; k < groups - 1; ++k) {
      auto &state = args[2 + j + (k ? k + 1 : 0) * count];
      out[j + k * count] = Tensor(state.element, x.shape);
    }
    for (int64_t i = 0; i < x.count(); ++i) {
      Real value = number(x, i), grad = number(g, i) + norm * value;
      auto &first = out[j + count];
      if (adam) {
        auto &second = out[j + 2 * count];
        put(first, i, alpha * number(v, i) + (1 - alpha) * grad);
        put(second, i, beta * number(args[2 + j + 3 * count], i) + (1 - beta) * grad * grad);
        value -= rate * number(first, i) / (std::sqrt(number(second, i)) + epsilon);
        value *= 1 - post;
      } else if (adagrad) {
        put(first, i, number(v, i) + grad * grad);
        value -= rate * grad / (std::sqrt(number(first, i)) + epsilon);
      } else {
        put(first, i, alpha * number(v, i) + (step > 0 ? beta : 1) * grad);
        value -= rate * (nesterov ? grad + alpha * number(first, i) : number(first, i));
      }
      put(out[j], i, value);
    }
  }
  return out;
}
} // namespace tspc::reference
