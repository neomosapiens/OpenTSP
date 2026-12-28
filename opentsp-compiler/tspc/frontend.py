"""Text of StableHLO modules: types, literals and a builder of single operations (used by tspc.fx and tspc.onnx)."""
import itertools
import math

PAGE = 16

_NONFINITE_HEX = {
    "f16": ("0x7E00", "0x7C00", "0xFC00"),
    "bf16": ("0x7FC0", "0x7F80", "0xFF80"),
    "f32": ("0x7FC00000", "0x7F800000", "0xFF800000"),
    "f64": ("0x7FF8000000000000", "0x7FF0000000000000", "0xFFF0000000000000"),
}
_INT_DTYPES = ("i8", "i16", "i32", "i64", "ui8", "ui16", "ui32", "ui64")


def fl(x, dtype=None):
    """A float literal MLIR parses (full round-trip precision for f64 and f32)."""
    fval = float(x)
    if dtype in ("f16", "bf16", "f32"):
        return f"{fval:.9e}"
    return f"{fval:.17e}"


def format_scalar(value, dtype):
    """Format a Python scalar as a width-matched StableHLO dense literal."""
    if dtype in _INT_DTYPES:
        v = int(value)
        bits = int(dtype[2:] if dtype.startswith("ui") else dtype[1:])
        mask = (1 << bits) - 1
        v &= mask
        if not dtype.startswith("ui") and v >= (1 << (bits - 1)):
            v -= 1 << bits
        return str(v)
    if dtype == "i1":
        return "true" if value else "false"
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        if dtype in _NONFINITE_HEX:
            nan_l, pos_inf_l, neg_inf_l = _NONFINITE_HEX[dtype]
            return nan_l if math.isnan(fval) else (pos_inf_l if fval > 0 else neg_inf_l)
        if dtype == "f8E4M3FN" and math.isnan(fval):
            return "0x7F"
        raise NotImplementedError(f"tspc.frontend: non-finite scalar {fval!r} for dtype {dtype}")
    return fl(fval, dtype)


def t(shape, dtype):
    return "tensor<" + "".join(f"{d}x" for d in shape) + dtype + ">"


class B:
    """A tiny SSA builder for StableHLO text (generic and pretty forms that MLIR parses)."""

    def __init__(self):
        self.lines, self.ids = [], itertools.count()
        self.types = {}

    def v(self, typ):
        name = f"%v{next(self.ids)}"
        self.types[name] = typ
        return name

    def emit(self, text, typ):
        name = self.v(typ)
        self.lines.append(f"    {name} = {text}")
        return name

    # -- helpers on shapes encoded in the type strings
    @staticmethod
    def shape(typ):
        body = typ[len("tensor<"):-1]
        *dims, dt = body.split("x")
        return [int(d) for d in dims], dt

    def ty(self, x):
        return self.types[x]

    def const(self, value, dtype="f32"):
        return self.emit(f"stablehlo.constant dense<{value}> : tensor<{dtype}>", f"tensor<{dtype}>")

    def splat(self, value, shape, dtype="f32"):
        typ = t(shape, dtype)
        return self.emit(f"stablehlo.constant dense<{value}> : {typ}", typ)

    def bcast(self, x, shape, dims):
        _, dt = self.shape(self.ty(x))
        typ = t(shape, dt)
        return self.emit(f"stablehlo.broadcast_in_dim {x}, dims = [{', '.join(map(str, dims))}] : ({self.ty(x)}) -> {typ}", typ)

    def scalar_as(self, value, like):
        s, dt = self.shape(self.ty(like))
        return self.bcast(self.const(value, dt), s, [])

    def ew(self, op, *xs):
        typ = self.ty(xs[0])
        return self.emit(f"stablehlo.{op} {', '.join(xs)} : {typ}", typ)

    def convert(self, x, dtype):
        s, _ = self.shape(self.ty(x))
        typ = t(s, dtype)
        return self.emit(f"stablehlo.convert {x} : ({self.ty(x)}) -> {typ}", typ)

    def reshape(self, x, shape):
        _, dt = self.shape(self.ty(x))
        typ = t(shape, dt)
        return self.emit(f"stablehlo.reshape {x} : ({self.ty(x)}) -> {typ}", typ)

    def slice(self, x, start, limit):
        s, dt = self.shape(self.ty(x))
        out = [b - a for a, b in zip(start, limit)]
        typ = t(out, dt)
        a = lambda xs: "array<i64: " + ", ".join(map(str, xs)) + ">"  # noqa: E731
        return self.emit(f'"stablehlo.slice"({x}) {{start_indices = {a(start)}, limit_indices = {a(limit)}, '
                         f'strides = {a([1] * len(s))}}} : ({self.ty(x)}) -> {typ}', typ)

    def take(self, stacked, i):
        """Layer i of a tensor stacked on its leading dimension."""
        s, _ = self.shape(self.ty(stacked))
        return self.reshape(self.slice(stacked, [i] + [0] * (len(s) - 1), [i + 1] + s[1:]), s[1:])

    def iota(self, shape, dim, dtype="i32"):
        typ = t(shape, dtype)
        return self.emit(f"stablehlo.iota dim = {dim} : {typ}", typ)

    def dot(self, a, b, out_shape, lc, rc, lb=(), rb=()):
        _, dt = self.shape(self.ty(a))
        typ = t(out_shape, dt)
        bd = f"batching_dims = [{', '.join(map(str, lb))}] x [{', '.join(map(str, rb))}], " if lb else ""
        return self.emit(f"stablehlo.dot_general {a}, {b}, {bd}contracting_dims = [{', '.join(map(str, lc))}] x "
                         f"[{', '.join(map(str, rc))}] : ({self.ty(a)}, {self.ty(b)}) -> {typ}", typ)

    def reduce(self, x, dim, kind):
        s, dt = self.shape(self.ty(x))
        if dim < 0:
            dim += len(s)
        if dt == 'i1':
            bool_init = {'maximum': 'false', 'or': 'false', 'xor': 'false', 'add': 'false',
                         'minimum': 'true', 'and': 'true', 'multiply': 'true'}
            if kind not in bool_init:
                raise NotImplementedError(f"tspc.frontend: unsupported reduce kind {kind!r} for dtype {dt}")
            initial = bool_init[kind]
        elif dt.startswith('ui'):
            bits = int(dt[2:])
            if kind == 'maximum':
                initial = '0'
            elif kind == 'minimum':
                initial = str((1 << bits) - 1)
            elif kind == 'add':
                initial = '0'
            elif kind == 'multiply':
                initial = '1'
            else:
                raise NotImplementedError(f"tspc.frontend: unsupported reduce kind {kind!r} for dtype {dt}")
        elif dt.startswith('i'):
            bits = int(dt[1:])
            if kind == 'maximum':
                initial = str(-(1 << (bits - 1)))
            elif kind == 'minimum':
                initial = str((1 << (bits - 1)) - 1)
            elif kind == 'add':
                initial = '0'
            elif kind == 'multiply':
                initial = '1'
            else:
                raise NotImplementedError(f"tspc.frontend: unsupported reduce kind {kind!r} for dtype {dt}")
        elif dt in _NONFINITE_HEX:
            if kind == 'maximum':
                initial = _NONFINITE_HEX[dt][2]
            elif kind == 'minimum':
                initial = _NONFINITE_HEX[dt][1]
            elif kind == 'add':
                initial = '0.0'
            elif kind == 'multiply':
                initial = '1.0'
            else:
                raise NotImplementedError(f"tspc.frontend: unsupported reduce kind {kind!r} for dtype {dt}")
        elif dt == 'f8E4M3FN' and kind in ('add', 'multiply'):
            initial = '0.0' if kind == 'add' else '1.0'
        else:
            raise NotImplementedError(f"tspc.frontend: unsupported reduce kind {kind!r} for dtype {dt}")
        init = self.const(initial, dt)
        out = [d for i, d in enumerate(s) if i != dim]
        typ = t(out, dt)
        return self.emit(f"stablehlo.reduce({x} init: {init}) applies stablehlo.{kind} across dimensions = [{dim}] : "
                         f"({self.ty(x)}, tensor<{dt}>) -> {typ}", typ)

    def compare(self, direction, a, b):
        s, _ = self.shape(self.ty(a))
        typ = t(s, "i1")
        return self.emit(f"stablehlo.compare {direction}, {a}, {b} : ({self.ty(a)}, {self.ty(b)}) -> {typ}", typ)

    def select(self, p, a, b):
        return self.emit(f"stablehlo.select {p}, {a}, {b} : {self.ty(p)}, {self.ty(a)}", self.ty(a))

    def gather_rows(self, table, idx):
        """table[N, *rest] gathered by idx[*batch] -> [*batch, *rest]."""
        ts, dt = self.shape(self.ty(table))
        bs, _ = self.shape(self.ty(idx))
        idx1 = self.reshape(idx, bs + [1])
        typ = t(bs + ts[1:], dt)
        nb = len(bs)
        offs = ", ".join(str(nb + i) for i in range(len(ts) - 1))
        sizes = ", ".join(map(str, [1] + ts[1:]))
        return self.emit(f'"stablehlo.gather"({table}, {idx1}) {{dimension_numbers = #stablehlo.gather<offset_dims = [{offs}], '
                         f'collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = {nb}>, '
                         f'slice_sizes = array<i64: {sizes}>, indices_are_sorted = false}} : '
                         f'({self.ty(table)}, {self.ty(idx1)}) -> {typ}', typ)

    def scatter_rows(self, table, idx, rows):
        """table[N, *rest] with rows[R, *rest] written at idx[R] (overwrite)."""
        ts, dt = self.shape(self.ty(table))
        rs, _ = self.shape(self.ty(idx))
        idx1 = self.reshape(idx, rs + [1])
        upd = ", ".join(str(1 + i) for i in range(len(ts) - 1))
        name = self.v(self.ty(table))
        self.lines.append(
            f'    {name} = "stablehlo.scatter"({table}, {idx1}, {rows}) ({{\n'
            f'    ^bb0(%old: tensor<{dt}>, %new: tensor<{dt}>):\n'
            f'      stablehlo.return %new : tensor<{dt}>\n'
            f'    }}) {{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [{upd}], inserted_window_dims = [0], '
            f'scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}} : '
            f'({self.ty(table)}, {self.ty(idx1)}, {self.ty(rows)}) -> {self.ty(table)}')
        return name

    def composite(self, name, decomposition, args, result_types, attrs=""):
        res = [self.v(r) for r in result_types]
        lhs = ", ".join(res) if len(res) > 1 else res[0]
        out = ", ".join(result_types)
        self.lines.append(f'    {lhs if len(res) == 1 else res[0] + ":" + str(len(res))} = "stablehlo.composite"({", ".join(args)}) '
                          f'{{name = "{name}", composite_attributes = {{{attrs}}}, decomposition = @{decomposition}, version = 1 : i32}} : '
                          f'({", ".join(self.ty(a) for a in args)}) -> {"(" + out + ")" if len(res) > 1 else out}')
        return res


# ---------------------------------------------------------------------------------------- weights
