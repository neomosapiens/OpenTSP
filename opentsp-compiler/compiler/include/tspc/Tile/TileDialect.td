//===- TileDialect.td - tsp_tile: L1 tiled dataflow -----------------------===//
// L1 of tspc represents tensors decomposed into vectors of the
// machine's 320 lanes; ops are dataflow with the TSP's exact arithmetic (f16 operands, exact dot
// products rounded once to f32, the VXM's f32 lanewise operations). No placement, no schedule.
#ifndef TSPC_TILE_DIALECT
#define TSPC_TILE_DIALECT

include "mlir/IR/OpBase.td"

def Tile_Dialect : Dialect {
  let name = "tsp_tile";
  let summary = "OpenTSP tiled dataflow (tspc L1)";
  let cppNamespace = "::tspc::tile";
  let extraClassDeclaration = [{
    ::mlir::Attribute parseAttribute(::mlir::DialectAsmParser &parser, ::mlir::Type type) const override;
    void printAttribute(::mlir::Attribute attr, ::mlir::DialectAsmPrinter &printer) const override;

  private:
    void registerCode(); // #tsp_tile.code, the instructions of a schedule
  }];
}

class Tile_Op<string mnemonic, list<Trait> traits = []> : Op<Tile_Dialect, mnemonic, traits>;

#endif
