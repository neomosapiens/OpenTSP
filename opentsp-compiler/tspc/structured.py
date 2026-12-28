"""Additional structured recipes using the common device arithmetic builder."""

from types import SimpleNamespace

import numpy as np

from . import algorithms


class Scalar:
    """Reuse the numerical recipes used by the v1 importer with typed wires."""

    def __init__(self, builder):
        self.builder = builder
        self.b = self
        self.select = builder.select
        self.convert = builder.cast

    def compare(self, kind, x, y):
        if kind == "GE":
            greater = self.builder.binary("gt", x, y)
            return self.select(greater, greater, self.builder.binary("eq", x, y))
        return self.builder.binary(kind.lower(), x, y)

    def scalar_as(self, value, like):
        return self.builder.constant(float(value), like.dtype)

    def literal(self, name, v):
        return self.builder.constant(v.item(), "f32")

    def ty(self, w):
        return (), w.dtype

    def shape(self, ty):
        return ty

    def ew(self, code, x, y=None):
        if y is None:
            return self.builder.unary(
                {"negate": "arith.negf", "exponential": "math.exp", "abs": "math.absf"}[code], x
            )
        if code == "divide":
            return self.builder.divide(x, y)
        return self.builder.binary(
            {
                "add": "add",
                "multiply": "mul",
                "subtract": "sub",
                "minimum": "min",
                "maximum": "max",
            }[code],
            x,
            y,
        )

    binary = ew


def quantize(builder, node, x, a):
    from ._onnx_decompose import _quantize

    if len(node.operands) != 3:
        builder.reject("requires a signed zero point")
    if set(a) - {"axis"}:
        builder.reject("unimplemented quantization attributes")
    data, s, z = node.operands
    scale, zero = builder.literal(s), builder.literal(z)
    if (
        node.kind == "DequantizeLinear"
        and builder.table[data].dtype == "int4"
        and builder.table[z].dtype == "int4"
    ):
        zero = zero.astype(np.int8)
    if (
        zero.dtype != np.int8
        or scale.dtype != np.float32
        or zero.shape != scale.shape
        or scale.ndim > 1
        or not np.all(np.isfinite(scale) & (scale > 0))
    ):
        builder.reject("requires F32 scales and I8 zero points")
    if scale.ndim:
        shape = [1] * x.ndim
        axis = a.get("axis", 1)
        if x.shape[axis] != scale.size:
            builder.reject("channel scale extent")
        shape[axis] = scale.size
        scale, zero = scale.reshape(shape), zero.reshape(shape)
    scalar = Scalar(builder)
    op = SimpleNamespace(op_type=node.kind, input=node.operands)

    def element(w, u, v):
        scalar.values = {data: w}
        scalar.constants = {s: np.array(u, "f"), z: np.array(v, np.int8)}
        if node.kind == "DequantizeLinear":
            # I8 ports travel sign extended on the static route.
            return builder.binary(
                "mul",
                builder.cast(builder.binary("sub", w, builder.constant(v, "i32")), "f32"),
                builder.constant(u, "f32"),
            )
        return _quantize(scalar, op, {})

    return np.asarray(np.frompyfunc(element, 3, 1)(x, scale, zero), object)


def einsum(b, node, equation):
    if "..." in equation or "->" not in equation:
        b.reject("requires explicit index lists")
    lhs, out = equation.replace(" ", "").split("->")
    terms = lhs.split(",")
    args = [b.load(v) for v in node.operands]
    dims = {}
    for val, term in zip(args, terms, strict=True):
        for k, n in zip(term, val.shape, strict=True):
            if dims.setdefault(k, n) != n:
                b.reject("einsum dimensions")
    reduced = [k for k in dims if k not in out]
    shape = tuple(dims[k] for k in out)
    result = np.empty(shape, object)
    for idx in np.ndindex(shape):
        pos = dict(zip(out, idx))

        def products():
            for contracted in np.ndindex(tuple(dims[k] for k in reduced)):
                pos.update(zip(reduced, contracted))
                yield b.fold("mul", (v[tuple(pos[k] for k in t)] for v, t in zip(args, terms)))

        result[idx] = b.fold("add", products())
    return result


def window(b, node, x, a, shape):
    k = node.kind
    if k == "Resize":
        if (
            a.get("mode", "nearest") != "nearest"
            or a.get("coordinate_transformation_mode", "half_pixel") != "half_pixel"
            or a.get("nearest_mode", "round_prefer_floor") != "round_prefer_floor"
            or set(a) - {"mode", "coordinate_transformation_mode", "nearest_mode"}
            or len(node.operands) < 3
            or not node.operands[2]
        ):
            b.reject("requires half-pixel nearest with fixed scales")
        for axis, (n, m, s) in enumerate(zip(x.shape, shape, b.fixed(node, 2), strict=True)):
            coords = (np.arange(m) + 0.5) / s - 0.5
            x = x.take(np.ceil(coords - 0.5).astype(int).clip(0, n - 1), axis)
        return x
    if k == "ConvTranspose":
        if (
            x.ndim != 4
            or a.get("group", 1) != 1
            or set(a) - {"strides", "dilations", "pads", "group"}
            or any(i != 1 for key in ("strides", "dilations") for i in a.get(key, ()))
        ):
            b.reject("requires 2D unit stride and group")
        w = b.load(node.operands[1]).transpose(1, 0, 2, 3)[:, :, ::-1, ::-1]
        bias = b.load(node.operands[2]) if len(node.operands) > 2 and node.operands[2] else None
        pads = tuple(
            n - 1 - p for n, p in zip(w.shape[2:] * 2, a.get("pads", (0,) * 4), strict=True)
        )
        return b.convolution(x, w, bias, dict(pads=pads), shape)
    if k == "BatchNormalization":
        if a.get("training_mode", 0) or len(node.results) != 1:
            b.reject("training batch normalization")
        params = [b.load(v).reshape((1, shape[1]) + (1,) * (x.ndim - 2)) for v in node.operands[1:]]

        def norm(w, scale, bias, mean, var):
            op = b.binary
            std = algorithms.unary(
                b, "Sqrt", op("add", var, b.constant(a.get("epsilon", 1e-5), w.dtype))
            )
            return op("add", bias, op("mul", scale, b.divide(op("sub", w, mean), std)))

        return np.asarray(np.frompyfunc(norm, 5, 1)(x, *params), object)
    b.reject(k)


def lower(b, node, x, a, shape):
    k = node.kind
    if k in ("Sin", "Cos", "Erf"):
        from ._onnx_decompose import _math

        if x.flat[0].dtype != "f32":
            b.reject("transcendental requires F32")
        return np.asarray(np.frompyfunc(lambda w: _math(Scalar(b), k, w), 1, 1)(x), object)
    if k == "Einsum":
        return einsum(b, node, a["equation"])
    if k in ("QuantizeLinear", "DequantizeLinear"):
        return quantize(b, node, x, a)
    if k == "Clip":
        for i, op in ((1, "max"), (2, "min")):
            if i < len(node.operands) and node.operands[i]:
                limit = b.load(node.operands[i]).item()
                x = np.asarray(np.frompyfunc(lambda w: b.binary(op, w, limit), 1, 1)(x), object)
        return x
    if k == "CumSum":
        axis = int(b.literal(node.operands[1]).item())
        rows = np.moveaxis(x, axis, 0)
        out = np.empty_like(rows)
        total = np.full(rows.shape[1:], b.constant(0, x.flat[0].dtype), object)
        for i in reversed(range(len(rows))) if a.get("reverse") else range(len(rows)):
            prev = total
            total = np.asarray(
                np.frompyfunc(lambda u, v: b.binary("add", u, v), 2, 1)(total, rows[i]), object
            )
            out[i] = prev if a.get("exclusive") else total
        return np.moveaxis(out, 0, axis)
    if k in ("GatherElements", "ScatterElements"):
        if a.get("reduction", "none") != "none":
            b.reject("scatter reduction")
        ids = b.literal(node.operands[1])
        axis = a.get("axis", 0) % x.ndim
        if k == "GatherElements":
            return np.take_along_axis(x, ids, axis)
        out = x.copy()
        used = set()
        updates = b.load(node.operands[2])
        for key in np.ndindex(ids.shape):
            i = int(ids[key])
            if not -x.shape[axis] <= i < x.shape[axis]:
                b.reject("scatter index out of bounds")
            pos = key[:axis] + (i % x.shape[axis],) + key[axis + 1 :]
            if pos in used:
                b.reject("repeated scatter index")
            used.add(pos)
            out[pos] = updates[key]
        return out
    return window(b, node, x, a, shape)


OPERATIONS = frozenset(
    "Sin Cos Erf Clip QuantizeLinear DequantizeLinear CumSum GatherElements ScatterElements Resize ConvTranspose BatchNormalization Einsum".split()
)
