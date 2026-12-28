"""Generate typed vector SSA. Object arrays hold wire identities, never activation values."""

import math
from dataclasses import dataclass

import numpy as np

from . import algorithms, structured, wide
from .contracts import CompilationError
from .distribution import COLLECTIVES


@dataclass(frozen=True)
class Wire:
    name: str
    dtype: str


POINTWISE = frozenset(
    "Add Sub Mul Neg Abs Relu Max Min Sum Identity Exp Log Tanh Equal Greater Less Where Cast CastLike Div Sqrt Reciprocal Sigmoid LessOrEqual GreaterOrEqual".split()
)
STRUCTURED = frozenset(
    "MatMul Gemm Conv Flatten Transpose Reshape Squeeze Unsqueeze Expand Concat Split Gather Slice ReduceSum ReduceMean ReduceMax ReduceMin ArgMax ArgMin TopK Softmax MaxPool AveragePool GlobalAveragePool Pow Pad".split()
)


class Builder:
    def __init__(self, program, store, plan, config, width):
        self.p, self.store, self.plan = program, store, plan
        self.fixed_values = {}
        self.width, self.limit = width, config.max_vectors
        self.args = []
        self.lines = []
        self.types = {}
        self.constants = {}
        self.ports = []
        self.table = {t.name: t for t in program.values}
        self.owner = 0
        self.index = -1
        self.packed = (
            bool(program.inputs and program.outputs)
            and all(n.kind in POINTWISE | COLLECTIVES for n in program.nodes)
            and all(
                t.dtype != "int64" and t.shape == program.outputs[0].shape for t in program.values
            )
        )
        self.values = {}
        self.origins = []

    def reject(self, reason):
        raise CompilationError("UnsupportedSignature", "vector", reason, origin=self.index)

    def budget(self, n=1):
        if len(self.args) + len(self.lines) + n > self.limit:
            raise CompilationError(
                "PlanningUnresolved", "vector", "vector budget exhausted", origin=self.index
            )

    def ty(self, dtype):
        return f"vector<{self.width}x{dtype}>"

    def port(self, dtype, **fields):
        self.budget()
        wire = Wire(f"%a{len(self.args)}", dtype)
        self.args.append(wire)
        self.ports.append(dict(dtype=dtype, **fields))
        return wire

    def constant(self, value, dtype):
        array = np.asarray(value, dtype={"f32": "<f4", "f16": "<f2", "i32": "<i4"}[dtype])
        if self.packed and array.ndim == 0:
            array = np.full(self.width, array.item(), array.dtype)
        data = array.tobytes().hex()
        key = (data, dtype)
        if key not in self.constants:
            self.constants[key] = self.port(dtype, literal=data)
        return self.constants[key]

    def emit(self, op, inputs, dtype, signature):
        self.budget()
        wire = Wire(f"%v{len(self.lines)}", dtype)
        args = ", ".join(v.name for v in inputs)
        self.types[wire.name] = dtype
        self.lines.append((wire.name, op, args, self.owner, signature))
        self.origins.append(self.index)
        return wire

    def divide(self, x, y):
        if x.dtype == y.dtype and x.dtype in ("f16", "f32"):
            return algorithms.divide(self, x, y)
        if x.dtype != "i32" or y.dtype != "i32":
            self.reject("floating division uses native lowering")
        # Unsigned restoring division. Flipping the sign bit via addition
        # implements an unsigned comparison even for abs(INT_MIN).
        z = self.constant(0, "i32")
        b = self.binary
        sx, sy = b("lt", x, z), b("lt", y, z)
        num = self.select(sx, b("sub", z, x), x)
        den = self.select(sy, b("sub", z, y), y)
        q, _ = self.unsigned_divmod(num, den, z)
        q = self.select(sx, b("sub", z, q), q)
        return self.select(sy, b("sub", z, q), q)

    def unsigned_divmod(self, num, den, r):
        b = self.binary
        z = self.constant(0, "i32")
        one = self.constant(1, "i32")
        bias = self.constant(-(1 << 31), "i32")
        limit = b("add", den, bias)
        q = z
        for _ in range(32):
            bit = self.select(b("lt", num, z), one, z)
            num = b("add", num, num)
            r = b("add", b("add", r, r), bit)
            less = b("lt", b("add", r, bias), limit)
            r = self.select(less, r, b("sub", r, den))
            q = b("add", b("add", q, q), self.select(less, z, one))
        return q, r

    def integer_mean(self, row):
        # Average nonnegative offsets from INT_MIN. The high word of the
        # running total is strictly less than the final divisor.
        if not len(row) < (1 << 31):
            self.reject("I32 mean count")
        b = self.binary
        z = self.constant(0, "i32")
        one = self.constant(1, "i32")
        bias = self.constant(-(1 << 31), "i32")
        hi = lo = z
        for w in row:
            v = b("add", w, bias)
            total = b("add", lo, v)
            carry = b("lt", b("add", total, bias), b("add", lo, bias))
            hi = b("add", hi, self.select(carry, one, z))
            lo = total
        q, r = self.unsigned_divmod(lo, self.constant(len(row), "i32"), hi)
        floor = b("add", q, bias)
        correction = self.select(b("eq", r, z), z, one)
        return self.select(b("lt", floor, z), b("add", floor, correction), floor)

    def cast(self, x, dtype):
        if x.dtype == "i64":
            if dtype in ("i8", "i32"):
                return self.cast(x.lo, dtype)
            self.reject("wide conversion")
        if x.dtype == dtype:
            return x
        if x.dtype == "i1":
            return self.cast(
                self.select(x, self.constant(1, "i32"), self.constant(0, "i32")), dtype
            )
        if dtype == "i1":
            eq = self.binary("eq", x, self.constant(0, x.dtype))
            z = self.constant(0, "i32")
            return self.binary("eq", self.select(eq, self.constant(1, "i32"), z), z)
        if dtype == "i8":
            value = self.cast(x, "i32")
            low = self.emit("arith.trunci", [value], "i8", self.ty("i32") + " to " + self.ty("i8"))
            return self.emit(
                "tsp_tile.convert", [low], "i32", self.ty("i8") + " -> " + self.ty("i32")
            )
        if x.dtype == "i32" and dtype == "f16":
            return self.cast(self.cast(x, "f32"), "f16")
        if x.dtype == "f16" and dtype == "i32":
            return self.cast(self.cast(x, "f32"), dtype)
        if x.dtype == "f32" and dtype == "i32":
            # The target rounds to nearest. Correct an overshoot by one for
            # truncation toward zero on the source's representable domain.
            z = self.emit("tsp_tile.convert", [x], "i32", self.ty("f32") + " -> " + self.ty("i32"))
            back = self.cast(z, "f32")
            zero = self.constant(0, "f32")
            one = self.constant(1, "i32")
            up = self.select(self.binary("lt", back, x), self.binary("add", z, one), z)
            down = self.select(self.binary("gt", back, x), self.binary("sub", z, one), z)
            return self.select(self.binary("lt", x, zero), up, down)
        code = {
            ("i32", "f32"): "arith.sitofp",
            ("f16", "f32"): "arith.extf",
            ("f32", "f16"): "arith.truncf",
        }.get((x.dtype, dtype))
        if not code:
            self.reject("unsupported conversion")
        return self.emit(code, [x], dtype, self.ty(x.dtype) + " to " + self.ty(dtype))

    def binary(self, op, x, y):
        if "i64" in (x.dtype, y.dtype):
            return wide.binary(self, op, x, y)
        if x.dtype == y.dtype == "f16":
            v = self.binary(op, self.cast(x, "f32"), self.cast(y, "f32"))
            return v if v.dtype == "i1" else self.cast(v, "f16")
        if x.dtype != y.dtype or x.dtype not in ("f32", "i32"):
            self.reject("binary types")
        if op in ("lt", "gt", "eq"):
            if x.dtype == "i32":
                if op == "gt":
                    return self.binary("lt", y, x)
                code = "arith.cmpi " + ("slt" if op == "lt" else "eq") + ","
            else:
                code = "arith.cmpf o" + op + ","
            return self.emit(code, [x, y], "i1", self.ty(x.dtype))
        if op in ("max", "min"):
            if x.dtype == "i32":
                return self.select(self.binary("gt" if op == "max" else "lt", x, y), x, y)
            name = op + "numf"
        else:
            name = op + ("f" if x.dtype == "f32" else "i")
        return self.emit("arith." + name, [x, y], x.dtype, self.ty(x.dtype))

    def select(self, c, a, b):
        if "i64" in (a.dtype, b.dtype):
            x, y = wide.extend(self, a), wide.extend(self, b)
            return wide.Wide(self.select(c, x.lo, y.lo), self.select(c, x.hi, y.hi))
        if a.dtype == b.dtype == "i1" and c.dtype == "i1":
            return self.cast(self.select(c, self.cast(a, "i32"), self.cast(b, "i32")), "i1")
        if c.dtype != "i1" or a.dtype != b.dtype or a.dtype == "i1":
            self.reject("select types")
        return self.emit(
            "arith.select", [c, a, b], a.dtype, self.ty("i1") + ", " + self.ty(a.dtype)
        )

    def unary(self, code, x):
        if x.dtype == "f16":
            return self.cast(self.unary(code, self.cast(x, "f32")), "f16")
        if x.dtype != "f32":
            self.reject("unary requires F32")
        return self.emit(code, [x], "f32", self.ty("f32"))

    def fold(self, op, seq):
        it = iter(seq)
        first = next(it, None)
        if first is None:
            self.reject("empty reduction")
        for x in it:
            first = self.binary(op, first, x)
        return first

    def load(self, key):
        if key in self.values:
            return self.values[key]
        spec = self.table[key]
        dtype = {
            "float32": "f32",
            "float16": "f16",
            "int8": "i32",
            "int4": "i32" if key in self.store else None,
            "int32": "i32",
            "bool": "i32",
            "int64": "i32",
        }.get(spec.dtype)
        if not dtype:
            self.reject(f"unsupported input {spec.dtype}")
        size = math.prod(spec.shape)
        stride = self.width if self.packed else 1
        self.budget((size + stride - 1) // stride)
        result = []
        a = None
        if key in self.store or key in self.fixed_values:
            a = self.literal(key).reshape(-1)
        for j in range(0, size, stride):
            if spec.dtype == "int64":
                if a is None:
                    v = wide.Wide(
                        *(self.port("i32", input=key, start=j, count=1, word=w) for w in (0, 1))
                    )
                else:
                    v = wide.Wide(*(self.constant(w, "i32") for w in a[j : j + 1].view("<i4")))
            elif a is not None:
                v = self.constant(a[j : j + stride], dtype)
            else:
                v = self.port(dtype, input=key, start=j, count=min(size - j, stride))
            if spec.dtype == "bool":
                v = self.binary("eq", v, self.constant(1, "i32"))
            result.append(v)
        out = np.array(result, dtype=object)
        if not self.packed:
            out = out.reshape(spec.shape)
        self.values[key] = out
        return out

    def literal(self, key):
        if key in self.fixed_values:
            return self.fixed_values[key]
        if key not in self.store:
            self.reject("requires fixed metadata")
        return self.store[key]

    def fixed(self, node, slot, default=None):
        if slot >= len(node.operands) or not node.operands[slot]:
            return default
        key = node.operands[slot]
        return self.literal(key).reshape(-1).tolist()

    def pointwise(self, node, args):
        kind = node.kind

        def at(*xs):
            if kind in ("Max", "Min", "Sum", "Add", "Sub", "Mul"):
                return self.fold("add" if kind == "Sum" else kind.lower(), xs)
            if kind in ("Equal", "Less", "Greater"):
                return self.binary({"Equal": "eq", "Less": "lt", "Greater": "gt"}[kind], *xs)
            if kind in ("LessOrEqual", "GreaterOrEqual"):
                cmp = self.binary("lt" if kind == "LessOrEqual" else "gt", *xs)
                return self.select(cmp, cmp, self.binary("eq", *xs))
            if kind == "Div":
                return self.divide(*xs)
            if kind == "Where":
                return self.select(*xs)
            x = xs[0]
            if kind in ("Sigmoid", "Reciprocal", "Sqrt") or (kind == "Abs" and x.dtype == "i32"):
                return algorithms.unary(self, kind, x)
            if kind == "Identity":
                return x
            if kind == "Neg" and x.dtype == "i32":
                return self.binary("sub", self.constant(0, "i32"), x)
            if kind == "Relu":
                return self.binary("max", x, self.constant(0, x.dtype))
            if kind in ("Cast", "CastLike"):
                dst = self.table[node.results[0]].dtype
                if dst == self.table[node.operands[0]].dtype or (
                    x.dtype == "i32" and dst in ("int32", "int64")
                ):
                    return x
                if dst in ("float32", "float16", "int32", "int8", "bool"):
                    return self.cast(
                        x,
                        {
                            "float32": "f32",
                            "float16": "f16",
                            "int32": "i32",
                            "int8": "i8",
                            "bool": "i1",
                        }[dst],
                    )
                self.reject("cast")
            return self.unary(
                "arith.negf"
                if kind == "Neg"
                else "math." + ("absf" if kind == "Abs" else kind.lower()),
                x,
            )

        return np.asarray(np.frompyfunc(at, len(args), 1)(*args), dtype=object)

    def ranking(self, node, x, attrs):
        top = node.kind == "TopK"
        axis = attrs.get("axis", -1 if top else 0)
        x = np.moveaxis(x, axis, -1)
        k = int(self.fixed(node, 1)[0]) if top else 1
        largest = bool(attrs.get("largest", node.kind != "ArgMin"))
        if not 0 < k <= x.shape[-1] < 2**31:
            self.reject("selection bounds")
        result = np.empty((*x.shape[:-1], k), object)
        ids = np.empty_like(result)
        for coord in np.ndindex(x.shape[:-1]):
            prefix = []
            row = x[coord]
            for j in (
                reversed(range(len(row))) if attrs.get("select_last_index") else range(len(row))
            ):
                value = row[j]
                index = self.constant(j, "i32")
                # Compare with the original candidate throughout. Once it wins,
                # shift every remaining older pair, including equal keys.
                for i, (prev, pos) in enumerate(prefix):
                    win = self.binary("gt" if largest else "lt", row[j], prev)
                    prefix[i] = (self.select(win, value, prev), self.select(win, index, pos))
                    value, index = self.select(win, prev, value), self.select(win, pos, index)
                if len(prefix) < k:
                    prefix.append((value, index))
            result[coord], ids[coord] = zip(*prefix)
        ids = np.moveaxis(ids, -1, axis)
        if top:
            return np.moveaxis(result, -1, axis), ids
        return (ids if attrs.get("keepdims", 1) else np.squeeze(ids, axis),)

    def gather(self, node, x, axis):
        if node.operands[1] in self.store:
            return np.take(x, self.store[node.operands[1]], axis=axis)
        ids = self.load(node.operands[1])
        x = np.moveaxis(x, axis, 0)
        axis %= x.ndim
        result = np.empty(x.shape[1 : 1 + axis] + ids.shape + x.shape[1 + axis :], object)
        for key in np.ndindex(ids.shape):
            index = ids[key]
            if index.dtype == "i64":
                if x.shape[0] >= 2**31:
                    self.reject("wide gather dimension")
                index = index.lo
            neg = self.binary("lt", index, self.constant(0, "i32"))
            norm = self.select(
                neg, self.binary("add", index, self.constant(x.shape[0], "i32")), index
            )
            matches = [
                self.binary("eq", norm, self.constant(i, "i32")) for i in range(1, x.shape[0])
            ]
            for c in np.ndindex(x.shape[1:]):
                value = x[(0, *c)]
                for i, match in enumerate(matches, 1):
                    value = self.select(match, x[(i, *c)], value)
                result[c[:axis] + key + c[axis:]] = value
        return result

    def dot(self, a, b):
        left, right = a.ndim == 1, b.ndim == 1
        if left:
            a = a[None, :]
        if right:
            b = b[:, None]
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        a = np.broadcast_to(a, batch + a.shape[-2:])
        b = np.broadcast_to(b, batch + b.shape[-2:])
        out = np.empty((*batch, a.shape[-2], b.shape[-1]), object)
        for idx in np.ndindex(out.shape):
            *p, i, j = idx
            out[idx] = self.fold(
                "add",
                (self.binary("mul", a[(*p, i, k)], b[(*p, k, j)]) for k in range(b.shape[-2])),
            )
        return out.reshape(
            (*batch, *(() if left else (a.shape[-2],)), *(() if right else (b.shape[-1],)))
        )

    def convolution(self, x, w, bias, a, shape):
        if x.ndim != 4 or a.get("auto_pad", "NOTSET") != "NOTSET":
            self.reject("requires explicit 2-D convolution")
        groups = a.get("group", 1)
        sh, sw = a.get("strides", (1, 1))
        dh, dw = a.get("dilations", (1, 1))
        top, left, *_ = a.get("pads", (0, 0, 0, 0))
        out = np.empty(shape, object)
        for n, o, h, j in np.ndindex(shape):
            terms = []
            for c, r, s in np.ndindex(w.shape[1:]):
                i = h * sh + r * dh - top
                k = j * sw + s * dw - left
                if 0 <= i < x.shape[2] and 0 <= k < x.shape[3]:
                    channel = (o // (shape[1] // groups)) * w.shape[1] + c
                    terms.append(self.binary("mul", x[n, channel, i, k], w[o, c, r, s]))
            if bias is not None:
                terms.append(bias[o])
            out[n, o, h, j] = self.fold("add", terms) if terms else self.constant(0, "f32")
        return out

    def reduction(self, node, x, a):
        if node.kind == "Softmax":
            axis = a.get("axis", -1)
            half = x.flat[0].dtype == "f16"
            data = np.moveaxis(x, axis, -1)
            out = np.empty_like(data)
            for c in np.ndindex(data.shape[:-1]):
                row = data[c]
                m = self.fold("max", row)
                e = [self.unary("math.exp", self.binary("sub", v, m)) for v in row]
                inv = self.unary("math.rsqrt", self.cast(self.fold("add", e), "f32"))
                inv = self.binary("mul", inv, inv)
                out[c] = [self.binary("mul", self.cast(v, "f32"), inv) for v in e]
            if half:
                out = np.frompyfunc(lambda w: self.cast(w, "f16"), 1, 1)(out)
            return np.moveaxis(out, -1, axis)
        axes = self.fixed(node, 1, a.get("axes"))
        if not axes and a.get("noop_with_empty_axes", 0):
            return x
        axes = tuple(sorted(i % x.ndim for i in axes)) if axes else tuple(range(x.ndim))
        kept = tuple(i for i in range(x.ndim) if i not in axes)
        shape = tuple(x.shape[i] for i in kept)
        rows = x.transpose(kept + axes).reshape((math.prod(shape), -1))
        op = {"ReduceMax": "max", "ReduceMin": "min"}.get(node.kind, "add")
        result = []
        for row in rows:
            if node.kind == "ReduceMean" and row[0].dtype == "i32":
                result.append(self.integer_mean(row))
                continue
            widen = row[0].dtype == "f16" and node.kind in ("ReduceSum", "ReduceMean")
            if widen:
                row = [self.cast(w, "f32") for w in row]
            if (
                node.kind == "ReduceSum"
                and node.results[0] in {o.name for o in self.p.outputs}
                and not any(node.results[0] in n.operands for n in self.p.nodes)
                and len(row) >= self.width
                and row[0].dtype in ("f32", "i32")
                and self.width <= 512
            ):
                v = self.emit("sum_row", row, row[0].dtype, row[0].dtype)
            else:
                v = self.fold(op, row)
            if node.kind == "ReduceMean":
                v = self.binary("mul", v, self.constant(1 / len(row), "f32"))
            result.append(self.cast(v, "f16") if widen else v)
        if a.get("keepdims", 1):
            shape = tuple(1 if i in axes else d for i, d in enumerate(x.shape))
        return np.array(result, object).reshape(shape)

    def collective(self, node):
        if not self.packed or any(
            self.table[k].dtype != self.table[node.operands[0]].dtype
            for k in (*node.operands, *node.results)
        ):
            self.reject("collectives require uniform vectors")
        inputs = [self.load(k) for k in node.operands]
        results = [[] for _ in node.results]
        for row in zip(*inputs, strict=True):
            dtype = row[0].dtype
            if dtype not in ("f16", "f32"):
                self.reject("collective requires floating vectors")
            self.budget(len(results))
            name = f"%v{len(self.lines)}"
            self.lines.append((name, node, tuple(x.name for x in row), None, dtype))
            self.origins.append(self.index)
            for i, out in enumerate(results):
                out.append(Wire(f"{name}#{i}" if len(results) > 1 else name, dtype))
        return tuple(np.array(r, object) for r in results)

    def lower(self, node):
        k = node.kind
        a = dict(node.attrs)
        if k in COLLECTIVES:
            return self.collective(node)
        if k in structured.OPERATIONS:
            return (
                structured.lower(
                    self, node, self.load(node.operands[0]), a, self.table[node.results[0]].shape
                ),
            )
        if k not in POINTWISE | STRUCTURED:
            self.reject(k)
        if any(self.table[v].dtype == "int64" for v in node.results if v) and k not in (
            "TopK",
            "ArgMax",
            "ArgMin",
            "Identity",
            "Gather",
            "Split",
            "Concat",
            "Transpose",
            "Expand",
            "Squeeze",
            "Unsqueeze",
            "Reshape",
            "Slice",
            "Flatten",
            "Cast",
            "Where",
            "Max",
            "Min",
            "ReduceMax",
            "ReduceMin",
            "Add",
            "Sub",
            "Sum",
            "ReduceSum",
        ):
            self.reject("no proof of I32 range for I64 arithmetic")

        def get(i):
            return self.load(node.operands[i])

        shape = self.table[node.results[0]].shape
        if k == "Gather" and all(v in self.store for v in node.operands):
            # Fixed gather on external weights. Slice only the requested rows.
            table = self.store[node.operands[0]]
            index = self.store[node.operands[1]]
            axis = a.get("axis", 0) % table.ndim
            if table.dtype != np.float32:
                return (self.gather(node, get(0), axis),)
            selected = table[(slice(None),) * axis + (index,)]
            return (
                np.asarray(
                    np.frompyfunc(lambda v: self.constant(v, "f32"), 1, 1)(selected), object
                ),
            )
        if k == "CastLike":
            return (self.pointwise(node, [get(0)]),)
        if any(self.table[v].dtype == "int8" for v in node.results if v) and k not in (
            "Identity",
            "Cast",
            "Reshape",
            "Transpose",
            "Expand",
            "Gather",
            "Concat",
            "Slice",
            "Split",
            "Where",
            "Flatten",
            "Squeeze",
            "Unsqueeze",
            "Max",
            "Min",
            "Relu",
        ):
            self.reject("requires a signed byte arithmetic rule")
        if k in POINTWISE:
            return (self.pointwise(node, [self.load(x) for x in node.operands]),)
        x = get(0)
        if k == "Pad":
            return (algorithms.pad(self, node, x, a),)
        if k == "Pow":
            return (algorithms.power(self, node, x),)
        if k in ("MaxPool", "AveragePool", "GlobalAveragePool"):
            return (algorithms.pool(self, node, x, a, shape),)
        if k in ("Reshape", "Squeeze", "Unsqueeze", "Flatten", "Expand"):
            if len(node.operands) > 1:
                self.fixed(node, 1)
            return (np.broadcast_to(x, shape) if k == "Expand" else x.reshape(shape),)
        if k == "Slice":
            parts = [slice(None)] * x.ndim
            starts, ends = self.fixed(node, 1), self.fixed(node, 2)
            for d, u, v, s in zip(
                self.fixed(node, 3, range(len(starts))),
                starts,
                ends,
                self.fixed(node, 4, [1] * len(starts)),
                strict=True,
            ):
                parts[d] = slice(u, v, s)
            return (x[tuple(parts)],)
        if k == "Transpose":
            return (np.transpose(x, a.get("perm")),)
        if k == "Gather":
            return (self.gather(node, x, a.get("axis", 0)),)
        if k == "Concat":
            return (np.concatenate([self.load(v) for v in node.operands], axis=a["axis"]),)
        if k == "Split":
            axis = a.get("axis", 0)
            widths = [self.table[v].shape[axis] for v in node.results]
            if len(node.operands) > 1:
                self.fixed(node, 1)
            return tuple(np.split(x, np.cumsum(widths)[:-1], axis))
        if k in ("TopK", "ArgMax", "ArgMin"):
            return self.ranking(node, x, a)
        if k in ("MatMul", "Gemm", "Conv"):
            y = get(1)
            c = get(2) if len(node.operands) > 2 and node.operands[2] else None
            if k == "Conv":
                return (self.convolution(x, y, c, a, shape),)
            z = self.dot(x.T if a.get("transA") else x, y.T if a.get("transB") else y)
            z = algorithms.scale(self, z, a.get("alpha", 1))
            if c is not None:
                c = algorithms.scale(self, c, a.get("beta", 1))
                z = np.asarray(
                    np.frompyfunc(lambda lhs, rhs: self.binary("add", lhs, rhs), 2, 1)(z, c), object
                )
            return (z,)
        return (self.reduction(node, x, a),)

    def build(self):
        if not self.p.outputs:
            self.reject("requires an observable result")
        if self.p.opset == 21:
            if any(
                n.kind
                not in (
                    "MatMul",
                    "QuantizeLinear",
                    "DequantizeLinear",
                    "Add",
                    "Mul",
                    "Sub",
                    "Relu",
                    "Identity",
                    "Transpose",
                )
                for n in self.p.nodes
            ):
                self.reject("opset 21 requires projection and pointwise signatures")
        elif self.p.opset != 18:
            self.reject("vector rules require opset 18 or 21")
        from . import ranking

        for self.index, (op, self.owner) in enumerate(
            zip(self.p.nodes, self.plan.owners, strict=True)
        ):
            for v in op.results:
                if not v or not math.prod(self.table[v].shape):
                    self.reject("omitted or empty result")
                if not self.packed:
                    self.budget(math.prod(self.table[v].shape))
            # Evaluate only statically known shape expressions. No runtime data
            # or model arithmetic enters the metadata interpreter.
            if ranking.eligible(self, op):
                return ranking.network(self, op)
            if op.kind in ("Range", "Ceil", "ConstantOfShape"):
                spec = self.table[op.results[0]]
                dtype = np.dtype(spec.dtype)
                args = [self.literal(k) for k in op.operands]
                if op.kind == "Range":
                    start, end, step = (x.item() for x in args)
                    if not step or math.ceil((end - start) / step) != math.prod(spec.shape):
                        self.reject("range extent")
                    data = np.arange(start, end, step, dtype=dtype)
                elif op.kind == "Ceil":
                    data = np.ceil(args[0])
                else:
                    if tuple(args[0]) != spec.shape:
                        self.reject("constant shape")
                    data = np.full(spec.shape, dict(op.attrs).get("value", 0), dtype)
                if data.shape != spec.shape or data.dtype != dtype:
                    self.reject("constant expression type")
                self.fixed_values[spec.name] = data
                continue
            if op.kind == "Size":
                self.fixed_values[op.results[0]] = np.array(
                    math.prod(self.table[op.operands[0]].shape), np.int64
                )
                continue
            if op.kind == "Shape":
                attrs = dict(op.attrs)
                shape = self.table[op.operands[0]].shape
                self.fixed_values[op.results[0]] = np.array(
                    shape[slice(attrs.get("start", 0), attrs.get("end"))], np.int64
                )
                continue
            if (
                op.kind in ("Add", "Mul", "Sub")
                and any(k in self.fixed_values for k in op.operands)
                and all(k in self.fixed_values or k in self.store for k in op.operands)
            ):
                x, y = map(self.literal, op.operands)
                self.fixed_values[op.results[0]] = {
                    "Add": np.add,
                    "Mul": np.multiply,
                    "Sub": np.subtract,
                }[op.kind](x, y)
                continue
            for v, t in zip(op.results, self.lower(op), strict=True):
                t = np.asarray(t, object)
                if not self.packed and t.shape != self.table[v].shape:
                    raise CompilationError(
                        "InvariantViolation", "vector", "shape mismatch", value=v
                    )
                if self.table[v].dtype == "int64":
                    t = np.asarray(np.frompyfunc(lambda w: wide.extend(self, w), 1, 1)(t), object)
                self.values[v] = t
        returns = []
        counts = []
        for t in self.p.outputs:
            data = self.load(t.name)
            counts.append(data.size * (2 if t.dtype == "int64" else 1))
            for w in data.flat:
                if t.dtype == "int64":
                    pair = wide.extend(self, w)
                    returns.extend((pair.lo, pair.hi))
                    continue
                if w.dtype == "i1":
                    w = self.select(w, self.constant(1, "i32"), self.constant(0, "i32"))
                if w.dtype != {
                    "float32": "f32",
                    "float16": "f16",
                    "int8": "i32",
                    "int32": "i32",
                    "int64": "i32",
                    "bool": "i32",
                }.get(t.dtype):
                    self.reject("public dtype mismatch")
                returns.append(w)
        lengths = None
        if not self.packed:
            from .packing import pack

            ends = np.cumsum([0] + counts)
            returns, lengths = pack(self, [returns[i:j] for i, j in zip(ends, ends[1:])])
            counts = list(map(len, lengths))
        return returns, dict(
            ports=self.ports,
            counts=counts,
            lengths=lengths,
            packed=True,
            origins=self.origins,
            width=self.width,
        )

    def render(self, returns, binding):
        types = ", ".join(self.ty(w.dtype) for w in returns)
        args = ", ".join(f"{w.name}: {self.ty(w.dtype)}" for w in self.args)
        body = [f"module {{\nfunc.func @tile({args}) -> ({types}) {{"]
        for name, op, inputs, r, signature in self.lines:
            if r is None:
                from .collectives import describe

                attrs = dict(op.attrs)
                ranks = [binding[i] for i in attrs.pop("ranks")]
                spec, n, m = describe(
                    op.kind, ranks, attrs.pop("vectors", 1), self.width, signature, **attrs
                )
                ty = self.ty(signature)
                result = f"{name}:{m}" if m > 1 else name
                body.append(
                    f"  {result} = tsp_part.{op.kind} {', '.join(inputs)} {spec} : "
                    f"({', '.join([ty]*n)}) -> ({', '.join([ty]*m)})"
                )
                continue
            body.append(
                f"  {name} = {op} {inputs} {{tsp_part.chip = {binding[r]} : i64}} : {signature}"
            )
        body.append("  return " + ", ".join(w.name for w in returns) + " : " + types + "\n}\n}")
        return "\n".join(body)
