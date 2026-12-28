//===- TileOps.td - tsp_tile ops -------------------------------------------===//
// L1 of tspc: values are vector<320 x f32|f16> (the machine's lanes); a logical vector of n < 320
// elements uses lanes 0..n-1, the rest +0. Lanewise arithmetic is upstream `arith`/`math` on these
// vectors, with the TSP's semantics (IEEE round to nearest even, correctly rounded transcendentals).
// The executable reference of every op is tspc/tile_ref.py.
#ifndef TSPC_TILE_OPS
#define TSPC_TILE_OPS

include "tspc/Tile/TileDialect.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

def Tile_Vec : VectorOfRankAndType<[1], [F32, F16, F8E4M3FN, I8, I32]>;
def Tile_Vec16 : VectorOfRankAndType<[1], [F16]>;
def Tile_VecMxm : VectorOfRankAndType<[1], [F16, F8E4M3FN, I8]>;
def Tile_MxmResult : VectorOfRankAndType<[1], [F32, I32]>;
def Tile_DynamicRow : VectorOfRankAndType<[1], [F16, I8]>;
def Tile_Vec32 : VectorOfRankAndType<[1], [F32]>;

// A run of VL-wide vector tiles. Storage, iteration counts and contraction
// windows are selected by the tile pass. Queue assignment remains in IR-4.
// State writes have an explicit old value and return the updated value.
def Tile_Batch : VectorOfRankAndType<[2], [F32, F16, I1, I32, I64]>;
def Tile_WindowOp : Tile_Op<"window"> {
  let summary = "A bounded batch of vector, matrix, or external memory operations";
  let arguments = (ins Variadic<Tile_Batch>:$sources, StrAttr:$opcode,
                       DenseI64ArrayAttr:$extent, I64Attr:$origin);
  let results = (outs Tile_Batch:$result);
}

// Pairs of (persistent argument, next vector). All reads observe the
// pre-commit values. This is the only publication point of an invocation.
def Tile_CommitOp : Tile_Op<"commit", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins Variadic<Tile_Vec>:$pairs);
  let assemblyFormat = "$pairs attr-dict `:` type($pairs)";
  let hasVerifier = 1;
}

// A tensor resident in SRAM: weights (bound once) or state (KV pools, updated by write_row).
// A matrix is rows x cols; a vector is 1 x n. `arg` is the L0 argument it comes from.
def Tile_ResidentOp : Tile_Op<"resident", [SymbolName, SymbolVisibility, Symbol]> {
  let summary = "an SRAM-resident tensor (weight or state)";
  let arguments = (ins SymbolNameAttr:$sym_name, OptionalAttr<StrAttr>:$sym_visibility, TypeAttr:$type, StrAttr:$role, I64Attr:$arg);
  let assemblyFormat = "($sym_visibility^)? $sym_name `:` $type `role` $role `arg` $arg attr-dict";
  let hasVerifier = 1;
}

// lanes 0..lanes-1 = table[row, col .. col+lanes-1]; other lanes +0. Static addresses.
def Tile_LoadOp : Tile_Op<"load", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins FlatSymbolRefAttr:$table, I64Attr:$row, I64Attr:$col, I64Attr:$lanes);
  let results = (outs Tile_Vec:$result);
  let assemblyFormat = "$table `[` $row `,` $col `len` $lanes `]` attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// table[row(runtime), col .. col+lanes-1] = v lanes 0..lanes-1. The one runtime-addressed access.
def Tile_WriteRowOp : Tile_Op<"write_row", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins Tile_Vec:$v, FlatSymbolRefAttr:$table, I32:$row, I64Attr:$col, I64Attr:$lanes);
  let assemblyFormat = "$v `,` $table `[` $row `,` $col `len` $lanes `]` attr-dict `:` type($v)";
  let hasVerifier = 1;
}

// lanes 0..lanes-1 = table[row(runtime), col .. col+lanes-1]; other lanes +0. The read of a state tensor at a
// row the host gives each step (paged attention reads the V rows of a row's visible pages this way: the address
// is patched into the program text before the run).
def Tile_LoadSlotOp : Tile_Op<"load_slot", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins FlatSymbolRefAttr:$table, I32:$row, I64Attr:$col, I64Attr:$lanes);
  let results = (outs Tile_Vec:$result);
  let assemblyFormat = "$table `[` $row `,` $col `len` $lanes `]` attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// A state pool (fixed-size per-sequence state, f32 or f16, value layout): row = slot * stride + offset of the
// resident [S * stride, n], where slot is a function argument (the host patches slot * stride into the text).
def Tile_StateLoadOp : Tile_Op<"state_load", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins FlatSymbolRefAttr:$table, I32:$slot, I64Attr:$stride, I64Attr:$offset, I64Attr:$lanes);
  let results = (outs Tile_Vec:$result);
  let assemblyFormat = "$table `[` $slot `*` $stride `+` $offset `len` $lanes `]` attr-dict `:` type($result)";
  let hasVerifier = 1;
}
def Tile_StateStoreOp : Tile_Op<"state_store", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins Tile_Vec:$v, FlatSymbolRefAttr:$table, I32:$slot, I64Attr:$stride, I64Attr:$offset, I64Attr:$lanes);
  let assemblyFormat = "$v `,` $table `[` $slot `*` $stride `+` $offset `len` $lanes `]` attr-dict `:` type($v)";
  let hasVerifier = 1;
}

// The MXM f16 or fp8(e4m3) dot product against a resident block: lane r < rows = round_f32(exact sum over
// the block row r, zero-padded to VL columns, times x); other lanes +0.
// f16: rows <= mxm.f16_rows; e4m3: rows <= mxm.rows; cols <= VL.
def Tile_MatvecOp : Tile_Op<"matvec", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins FlatSymbolRefAttr:$weight, I64Attr:$row, I64Attr:$rows, I64Attr:$col, I64Attr:$cols, Tile_VecMxm:$x);
  let results = (outs Tile_MxmResult:$y);
  let assemblyFormat = "$weight `[` $row `len` $rows `,` $col `len` $cols `]` `,` $x attr-dict `:` type($x) `->` type($y)";
  let hasVerifier = 1;
}

// The MXM with weights installed from streams: lane r < len(rows) = round_f32(exact dot(rows[r], x)).
def Tile_MatvecDynOp : Tile_Op<"matvec_dyn", [Pure]> {
  let arguments = (ins Variadic<Tile_DynamicRow>:$rows, Tile_DynamicRow:$x);
  let results = (outs Tile_MxmResult:$y);
  let assemblyFormat = "`[` $rows `]` `,` $x attr-dict `:` `(` type($rows) `)` `,` type($x) `->` type($y)";
  let hasVerifier = 1;
}

// The MXM against a compile-time constant block: `matrix` is [rows, VL] f16 (1 <= rows <= mxm.f16_rows); lane r < rows
// = round_f32(exact dot(matrix[r], x)); other lanes +0. The block is preloaded in install layout.
def Tile_MatvecConstOp : Tile_Op<"matvec_const", [Pure]> {
  let arguments = (ins ElementsAttr:$matrix, Tile_Vec16:$x);
  let results = (outs Tile_Vec32:$y);
  let assemblyFormat = "$matrix `,` $x attr-dict `:` type($x) `->` type($y)";
  let hasVerifier = 1;
}

// MXM f16 or e4m3 dot product against a runtime-indexed sub-block (e.g. expert `expert` of stacked resident `[E*er, cols]`):
// statically equivalent to MatvecOp at row = expert * expert_rows + row, scheduled via MEM Gather + IWS/LW install.
def Tile_GatherMatvecOp : Tile_Op<"gather_matvec", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins FlatSymbolRefAttr:$weight, I32:$expert, I64Attr:$expert_rows,
                       I64Attr:$row, I64Attr:$rows, I64Attr:$col, I64Attr:$cols, Tile_VecMxm:$x);
  let results = (outs Tile_MxmResult:$y);
  let assemblyFormat = "$weight `[` $expert `*` $expert_rows `+` $row `len` $rows `,` $col `len` $cols `]` `,` $x attr-dict `:` type($x) `->` type($y)";
  let hasVerifier = 1;
}

// Target conversion: nearest-even floating rounding; integer destinations
// saturate, with NaN -> 0. This is deliberately distinct from arith.fptosi,
// whose truncation semantics must not be silently replaced by target rounding.
def Tile_ConvertOp : Tile_Op<"convert", [Pure]> {
  let arguments = (ins Tile_Vec:$input);
  let results = (outs Tile_Vec:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

// Reinterpret each I32 lane's low 16/32 bits as f16/f32. No numerical
// conversion, canonicalization or aliasing of the source storage is permitted.
def Tile_FromBitsOp : Tile_Op<"from_bits", [Pure]> {
  let arguments = (ins VectorOfRankAndType<[1], [I32]>:$input);
  let results = (outs VectorOfRankAndType<[1], [F16, F32]>:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

// SXM: lanes up by `by` (> 0) or down by -by, zero fill.
def Tile_ShiftOp : Tile_Op<"shift", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins Tile_Vec:$x, SI64Attr:$by);
  let results = (outs Tile_Vec:$y);
  let assemblyFormat = "$x `by` $by attr-dict `:` type($x)";
}

// SXM: out[l] = x[map[l]], or +0 where map[l] >= 320; live entries distinct (bijective).
def Tile_PermuteOp : Tile_Op<"permute", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins Tile_Vec:$x, DenseI32ArrayAttr:$map);
  let results = (outs Tile_Vec:$y);
  let assemblyFormat = "$x $map attr-dict `:` type($x)";
  let hasVerifier = 1;
}

// SXM Distribute with the all-zero map: every lane of a superlane takes its lane 0.
def Tile_DistributeFirstOp : Tile_Op<"distribute_first", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins Tile_Vec:$x);
  let results = (outs Tile_Vec:$y);
  let assemblyFormat = "$x attr-dict `:` type($x)";
}

// VXM superlane fold: lane 16g = fold of lanes 16g..16g+15 ascending (one rounding per step); other lanes +0.
def Tile_ReduceOp : Tile_Op<"reduce", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins StrAttr:$kind, Tile_Vec:$x);
  let results = (outs Tile_Vec:$y);
  let assemblyFormat = "$kind $x attr-dict `:` type($x)";
}

// The fold of all 320 lanes, bit-identical in every lane (the sequence of tile_ref.reduce_bcast).
def Tile_ReduceBcastOp : Tile_Op<"reduce_bcast", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins StrAttr:$kind, Tile_Vec:$x);
  let results = (outs Tile_Vec:$y);
  let assemblyFormat = "$kind $x attr-dict `:` type($x)";
}

#endif
