// Exercise the public byte consumer on a serialized module. No ONNX parser
// or upstream fixture generator is involved in determining expected bytes.
#include "tspc/IR/Program.h"
#include "tspc/Source/Storage.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

int main(int argc, char **argv) {
  bool pt2 = argc == 5 && llvm::StringRef(argv[1]) == "--pt2";
  int64_t id = 0, offset = 0, length = 0;
  if (!pt2 && (argc != 5 || llvm::StringRef(argv[2]).getAsInteger(10, id) ||
               llvm::StringRef(argv[3]).getAsInteger(10, offset) || llvm::StringRef(argv[4]).getAsInteger(10, length)))
    return 2;
  mlir::DialectRegistry registry;
  tspc::ir::registerProgramDialect(registry);
  registry.insert<mlir::func::FuncDialect>();
  mlir::MLIRContext context(registry);
  auto module = mlir::parseSourceFile<mlir::ModuleOp>("-", &context);
  if (!module)
    return 1;
  auto bytes = pt2 ? tspc::source::readExportTensor(*module, argv[2], argv[3], argv[4])
                   : tspc::source::readExternal(*module, argv[1], id, offset, length);
  if (mlir::failed(bytes))
    return 1;
  llvm::outs().write(reinterpret_cast<const char *>(bytes->data()), bytes->size());
  return 0;
}
