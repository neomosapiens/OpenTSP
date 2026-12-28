// Assign loop dimensions to labels. A repeated label selects a diagonal,
// a missing batch dimension broadcasts, and all non-output labels reduce.
#include "Operators.h"
#include "llvm/ADT/StringExtras.h"
#include <cmath>
#include <map>
#include <set>

using namespace mlir;
namespace tspc::reference {
namespace {
using Labels = SmallVector<Extents, 4>;

struct Loops {
  Labels inputs;
  Extents output;
  std::map<int64_t, int64_t> extent;
  Extents reduced;

  void bind(Args args) {
    if (inputs.size() != args.size())
      throw Error("contraction operand count");
    for (auto [arg, axes] : llvm::zip(args, inputs)) {
      if (axes.size() != arg.shape.size())
        throw Error("contraction input rank");
      std::map<int64_t, int64_t> local;
      for (auto [label, d] : llvm::zip(axes, arg.shape)) {
        if (!local.emplace(label, d).second && local[label] != d)
          throw Error("invalid diagonal");
        auto &n = extent.emplace(label, d).first->second;
        if (n == 1)
          n = d;
        if (n != d && d != 1)
          throw Error("inconsistent contraction extent");
      }
    }
    std::set<int64_t> defined;
    for (auto label : output)
      if (!extent.count(label) || !defined.insert(label).second)
        throw Error("invalid output label");
    for (auto [label, n] : extent)
      if (!defined.count(label))
        reduced.push_back(label);
  }

  Extents shape(Dims labels) {
    Extents dims;
    for (auto l : labels)
      dims.push_back(extent.at(l));
    return dims;
  }
};

Loops matmul(Args args, bool gemm, bool ta, bool tb) {
  auto &a = args[0], &b = args[1];
  int64_t na = a.shape.size(), nb = b.shape.size();
  if (na < 1 || nb < 1 || (gemm && (na != 2 || nb != 2)))
    throw Error("invalid matrix ranks");
  if (a.shape[na - 1 - ta] != b.shape[nb == 1 ? 0 : nb - 2 + tb])
    throw Error("matrix contraction dimensions differ");
  Loops loops;
  auto batch = sequence(std::max<int64_t>(0, std::max(na, nb) - 2));
  loops.output = batch;
  for (auto rank : {na, nb}) {
    auto dims = Dims(batch).take_back(std::max<int64_t>(0, rank - 2));
    loops.inputs.emplace_back(dims.begin(), dims.end());
  }
  constexpr int64_t m = -1, k = -2, n = -3;
  if (na > 1) {
    loops.output.push_back(m);
    loops.inputs[0].push_back(ta ? k : m);
  }
  loops.inputs[0].push_back(ta ? m : k);
  loops.inputs[1].push_back(tb ? n : k);
  if (nb > 1) {
    loops.output.push_back(n);
    loops.inputs[1].push_back(tb ? k : n);
  }
  return loops;
}

Loops einsum(Call call) {
  auto equation = call.text("equation");
  equation.erase(std::remove(equation.begin(), equation.end(), ' '), equation.end());
  auto split = StringRef(equation).split("->");
  SmallVector<StringRef> args;
  split.first.split(args, ',');
  if (args.size() != call.inputs.size())
    throw Error("bad equation arity");
  Loops loops;
  int64_t ellipsis = 0;
  std::map<char, int> uses;
  auto parse = [](StringRef token, int64_t width) {
    Extents labels;
    while (!token.empty()) {
      if (token.consume_front("...")) {
        for (int64_t i = -width; i < 0; ++i)
          labels.push_back(i);
      } else {
        if (!llvm::isAlpha(token.front()))
          throw Error("invalid equation label");
        labels.push_back(token.front());
        token = token.drop_front();
      }
    }
    return labels;
  };
  for (auto [token, x] : llvm::zip(args, call.inputs)) {
    int64_t width = int64_t(x.shape.size()) - token.size() + (token.contains("...") ? 3 : 0);
    if (width < 0)
      throw Error("invalid contraction rank");
    ellipsis = std::max(ellipsis, width);
    loops.inputs.push_back(parse(token, width));
    for (auto k : loops.inputs.back())
      if (k >= 0)
        ++uses[char(k)];
  }
  if (StringRef(equation).contains("->"))
    loops.output = parse(split.second, ellipsis);
  else {
    loops.output = parse("...", ellipsis);
    for (auto [label, count] : uses)
      if (count == 1)
        loops.output.push_back(label);
  }
  return loops;
}

Tensor execute(Loops loops, Args args, Type type, const Tensor *bias = nullptr, Real alpha = 1, Real beta = 1,
               bool separateProducts = false) {
  loops.bind(args);
  Tensor result(type, loops.shape(loops.output));
  auto reduction = loops.shape(loops.reduced);
  if (bias && broadcast({result, *bias}) != result.shape)
    throw Error("invalid bias broadcast");
  std::map<int64_t, int64_t> point;
  auto set = [&](Dims labels, Dims position) {
    for (auto [l, p] : llvm::zip(labels, position))
      point[l] = p;
  };
  // Integers wrap. A 64-bit product needs more digits than Real has. Fractional coefficients scale in binary64.
  const bool integral = isa<IntegerType>(type) && !type.isInteger(1) &&
                        llvm::all_of(args, [&](const Tensor &x) { return x.element == type; });
  const bool whole = alpha == std::trunc(alpha) && beta == std::trunc(beta);
  auto word = [](Real value) {
    Real magnitude = std::fmod(std::abs(value), std::ldexp(Real(1), 64));
    return value < 0 ? -uint64_t(magnitude) : uint64_t(magnitude);
  };
  Tensor total(type, {});
  for (int64_t i = 0; i < result.count(); ++i) {
    set(loops.output, positions(result.shape, i));
    Real sum = 0;
    uint64_t bits = 0;
    for (int64_t j = 0; j < elements(reduction); ++j) {
      set(loops.reduced, positions(reduction, j));
      Real product = 1;
      uint64_t factor = 1;
      for (auto [x, labels] : llvm::zip(args, loops.inputs)) {
        int64_t index = 0;
        for (auto [n, label] : llvm::zip(x.shape, labels))
          index = index * n + (n == 1 ? 0 : point.at(label));
        product *= number(x, index);
        if (integral)
          factor *= word(number(x, index));
      }
      // The export observer models separate product and sum rounding
      // in the accumulation type. Keep ONNX's own comparison policy.
      if (separateProducts && type.isF32())
        sum = float(sum) + float(product);
      else if (separateProducts && type.isF64())
        sum = double(sum) + double(product);
      else
        sum += product;
      bits += factor;
    }
    if (integral) {
      Real addend = bias ? number(*bias, broadcastOffset(*bias, result.shape, i)) : 0;
      if (whole) {
        putWord(result, i, word(alpha) * bits + word(beta) * word(addend));
      } else {
        putWord(total, 0, bits);
        put(result, i, double(double(double(number(total, 0)) * double(alpha)) + double(double(addend) * double(beta))));
      }
      continue;
    }
    sum *= alpha;
    if (bias)
      sum += beta * number(*bias, broadcastOffset(*bias, result.shape, i));
    put(result, i, sum);
  }
  return result;
}
} // namespace

Tensor contraction(Call call) {
  bool gemm = call.name == "Gemm";
  auto loops = call.name == "Einsum" ? einsum(call) :
               matmul(call.inputs, gemm, call.integer("transA"), call.integer("transB"));
  auto bias = gemm ? call.slot(2) : nullptr;
  return execute(std::move(loops), gemm ? call.inputs.take_front(2) : call.inputs, call.element,
                 bias, call.scalar("alpha", 1), call.scalar("beta", 1));
}

Tensor matmul(Args args, Type type, bool separateProducts) {
  return execute(matmul(args, false, false, false), args, type, nullptr, 1, 1, separateProducts);
}

Tensor dotGeneral(Args args, Type type, Dims batchA, Dims batchB, Dims kA, Dims kB) {
  if (args.size() != 2 || batchA.size() != batchB.size() || kA.size() != kB.size())
    throw Error("invalid dot dimensions");
  Loops loops;
  for (auto &x : args)
    loops.inputs.emplace_back(x.shape.size(), -1);
  int64_t next = 0;
  auto pair = [&](int64_t a, int64_t b, bool retain) {
    a = axis(a, args[0].shape.size());
    b = axis(b, args[1].shape.size());
    if (args[0].shape[a] != args[1].shape[b] || loops.inputs[0][a] >= 0 || loops.inputs[1][b] >= 0)
      throw Error("incompatible dot dimensions");
    loops.inputs[0][a] = loops.inputs[1][b] = next;
    if (retain)
      loops.output.push_back(next);
    ++next;
  };
  for (auto [a, b] : llvm::zip(batchA, batchB))
    pair(a, b, true);
  for (auto [a, b] : llvm::zip(kA, kB))
    pair(a, b, false);
  for (auto &axes : loops.inputs)
    for (auto &label : axes)
      if (label == -1)
        loops.output.push_back(label = next++);
  return execute(std::move(loops), args, type);
}
} // namespace tspc::reference
