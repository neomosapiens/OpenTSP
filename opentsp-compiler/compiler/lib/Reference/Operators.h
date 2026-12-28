// Helpers for the test-only ONNX logical tensor interpreter.
#ifndef TSPC_REFERENCE_OPERATORS_H
#define TSPC_REFERENCE_OPERATORS_H
#include "Reference.h"
#include "tspc/Source/Import.h"
#include "tspc/Source/Onnx.h"
#include "mlir/IR/TypeUtilities.h"

namespace tspc::reference {
using Real = long double;
using Dims = llvm::ArrayRef<int64_t>;
using Args = llvm::ArrayRef<Tensor>;

struct Call {
  Application op;
  Args inputs;
  llvm::StringRef name;
  mlir::Type element;
  Call(Application op, Args inputs)
      : op(op), inputs(inputs), name(op.getKind()), element(mlir::getElementTypeOrSelf(op.getResult(0))) {}
  const Tensor *slot(size_t i);
  Results present(Args all) const;
  mlir::Type resultType(unsigned position, mlir::Type fallback) const;
  int64_t integer(llvm::StringRef key, int64_t fallback = 0) const {
    return op.integer(key).value_or(fallback);
  }
  onnx::AttributeProto attr(llvm::StringRef key);
  float scalar(llvm::StringRef key, float fallback);
  std::string text(llvm::StringRef key, llvm::StringRef fallback = {});
  Extents array(llvm::StringRef key, Extents fallback = {});
};

Tensor dense(mlir::Type type, const onnx::TensorProto &value);
Real number(const Tensor &x, int64_t i);
void put(Tensor &x, int64_t i, Real value);
void putWord(Tensor &x, int64_t i, uint64_t value);
void convert(Tensor &x, int64_t i, Real value, bool saturate, llvm::StringRef rounding = "up");
int64_t axis(int64_t d, int64_t rank);
Extents positions(Dims shape, int64_t index);
int64_t offset(Dims shape, Dims position);
Extents indices(const Tensor &x);
Extents sequence(size_t n);
Tensor elementwise(llvm::StringRef name, Args args, mlir::Type type);
Tensor permuted(const Tensor &x, Dims perm);
Tensor matmul(Args args, mlir::Type type, bool separateProducts = false);
Tensor dotGeneral(Args args, mlir::Type type, Dims batchA, Dims batchB, Dims kA, Dims kB);
Tensor numeric(Call call);
Results aligned(Args args, mlir::DictionaryAttr params);
std::optional<Tensor> scalarOperator(Call call);
Results transform(Call call);
Tensor reduction(Call call);
Tensor reduceLine(llvm::StringRef kind, const Tensor &x, int64_t dimension, bool flatten = false,
                  bool reverse = false, bool exclusive = false);
Tensor reduceAxes(llvm::StringRef kind, const Tensor &x, mlir::Type element, Dims axes, bool keep, bool last = false);
Tensor contraction(Call call);
Results loss(Call call);
Results normalize(Call call);
Results projection(Call call);
void update(Tensor &out, int64_t position, const Tensor &input, int64_t source, llvm::StringRef mode);
Results indexed(Call call);
Results selection(Call call);
Results products(Call call);
Results sample(Call call);
Results recurrent(Call call);
Results stream(Call call);
Results attention(Call call);
Results spectrum(Call call);
Results records(Call call);
Results spatial(Call call);
Tensor textCast(const Tensor &src, mlir::Type element);
Results textRecords(Call call);
Results training(Call call);
Results estimator(Call call);
void transformScores(llvm::MutableArrayRef<Real> scores, int64_t mode);
Results predict(Call call);
Tensor features(Call call);
Results window(Call call);
} // namespace tspc::reference
#endif
