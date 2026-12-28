"""tspc's general front end: a PyTorch step function (written against opentsp.ops) -> L0 StableHLO.

`module(step, arg_specs, example_args)` captures `step` with torch.export (functional ATen; every input an argument),
decomposes it to core ATen, and emits StableHLO op by op from the graph (tensor shapes and dtypes from the export's
metadata). The serving ops become `stablehlo.composite`s with plain-StableHLO decompositions, exactly as tspc v2's
emitter wrote them (opentsp_models/decoder_module.py), so the lowering pattern-matches them; everything else is plain StableHLO. The
function's arguments carry their roles and names (`opentsp.role`, `opentsp.name`) from `arg_specs`.

Nothing here knows a model: a new model is a new step function. An op the importer does not know is an error that
names it.
"""
import operator

import torch

from tspc.frontend import B, fl, format_scalar, t
from tspc._fx_windows import emit_window

DT = {torch.float32: "f32", torch.float16: "f16", torch.int8: "i8", torch.int32: "i32", torch.int64: "i64", torch.bool: "i1",
      torch.bfloat16: "bf16", torch.float8_e4m3fn: "f8E4M3FN", torch.float64: "f64", torch.int16: "i16",
      torch.uint8: "ui8", torch.uint16: "ui16", torch.uint32: "ui32", torch.uint64: "ui64"}
PAGE = 16


def _ty(val):
    return t(list(val.shape), DT[val.dtype])


class Emitter:
    def __init__(self, page_size=None):
        self.page_size = page_size
        self.b = B()
        self.env = {}
        self.decomps = {}            # signature -> (name, text)

    # ---- values
    def val(self, n):
        return self.env[n]

    def meta(self, n):
        return n.meta["val"]

    def scalar_like(self, value, like_ty):
        shape, dt = B.shape(like_ty)
        return self.b.splat(format_scalar(value, dt), shape, dt)

    def operand(self, a, out_ty):
        """A graph value, or a Python number as a constant of the result's dtype and shape."""
        if isinstance(a, torch.fx.Node):
            return self.val(a)
        return self.scalar_like(a, out_ty)

    def bcast_to(self, x, out_ty):
        """numpy-style broadcast of x to out_ty's shape (same dtype)."""
        xs, dt = B.shape(self.b.ty(x))
        os_, odt = B.shape(out_ty)
        if xs == os_:
            return x
        r = len(os_) - len(xs)
        keep = [i for i, d in enumerate(xs) if d == os_[r + i]]
        if len(keep) != len(xs):                 # size-1 dims dropped first, then broadcast
            x = self.b.reshape(x, [xs[i] for i in keep])
        return self.b.bcast(x, os_, [r + i for i in keep])

    def convert_to(self, x, dt):
        return x if B.shape(self.b.ty(x))[1] == dt else self.b.convert(x, dt)

    # ---- ops
    def ew(self, n, op):
        out = _ty(self.meta(n))
        _, odt = B.shape(out)
        xs = []
        for a in n.args[:2] if op not in ("negate", "rsqrt", "exponential", "tanh", "sqrt", "logistic", "abs", "log", "not") else n.args[:1]:
            x = self.operand(a, out)
            x = self.convert_to(x, odt)
            xs.append(self.bcast_to(x, out))
        return self.b.ew(op, *xs)

    def emit_node(self, n):
        tgt = str(n.target)
        b = self.b
        A = n.args
        window = emit_window(self, n)
        if window is not NotImplemented:
            return window
        if tgt.startswith(("aten._assert", "aten.sym_constrain")):
            return None                          # export's runtime checks: nothing to compute
        if tgt in ("aten.view.default", "aten._unsafe_view.default", "aten.reshape.default", "aten.unsqueeze.default",
                   "aten.squeeze.dim", "aten.squeeze.dims", "aten.squeeze.default"):
            return b.reshape(self.val(A[0]), list(self.meta(n).shape))
        swaps = tgt == "aten.t.default" or tgt == "aten.permute.default" and [d % len(A[1]) for d in A[1]] == [1, 0]
        if swaps and len(self.meta(n).shape) == 2 and n.users and all(
                str(u.target) in ("aten.mm.default", "aten.addmm.default") and u.args[-1] is n and
                n not in u.args[:-1] for u in n.users):
            return ("T", self.val(A[0]))      # folded into its matmuls' contracting dims (never emitted)
        if tgt == "aten.permute.default":
            perm = list(A[1])
            x = self.val(A[0])
            out = _ty(self.meta(n))
            return b.emit(f"stablehlo.transpose {x}, dims = [{', '.join(map(str, perm))}] : ({b.ty(x)}) -> {out}", out)
        if tgt == "aten.t.default":
            x = self.val(A[0])
            out = _ty(self.meta(n))
            return b.emit(f"stablehlo.transpose {x}, dims = [1, 0] : ({b.ty(x)}) -> {out}", out)
        if tgt in ("aten.clone.default", "aten.alias.default", "aten.contiguous.default", "aten.detach.default"):
            return self.val(A[0])
        if tgt == "aten._to_copy.default":
            return self.convert_to(self.val(A[0]), DT[n.kwargs.get("dtype", self.meta(n).dtype)])
        if tgt in ("aten.mm.default", "aten.addmm.default"):
            bias = None
            if tgt == "aten.addmm.default":
                bias, A = A[0], A[1:]
            out = _ty(self.meta(n))
            beta, alpha = n.kwargs.get("beta", 1), n.kwargs.get("alpha", 1)
            lhs, rhs = A[0], A[1]
            # x @ w.T with w resident [o, i]: contract w's dim 1 instead of transposing it
            if isinstance(self.val(rhs), tuple):
                y = b.dot(self.val(lhs), self.val(rhs)[1], list(self.meta(n).shape), [1], [1])
            else:
                y = b.dot(self.val(lhs), self.val(rhs), list(self.meta(n).shape), [1], [0])
            if alpha != 1:
                y = b.ew("multiply", y, self.scalar_like(alpha, out))
            if bias is not None and beta != 0:
                z = self.bcast_to(self.convert_to(self.val(bias), B.shape(out)[1]), out)
                y = b.ew("add", y, z if beta == 1 else b.ew("multiply", z, self.scalar_like(beta, out)))
            return y
        if tgt == "aten.bmm.default":
            return b.dot(self.val(A[0]), self.val(A[1]), list(self.meta(n).shape), [2], [1], lb=[0], rb=[0])
        ew = {"aten.add.Tensor": "add", "aten.add.Scalar": "add", "aten.sub.Tensor": "subtract",
              "aten.sub.Scalar": "subtract", "aten.mul.Tensor": "multiply", "aten.mul.Scalar": "multiply",
              "aten.div.Tensor": "divide", "aten.div.Scalar": "divide", "aten.maximum.default": "maximum",
              "aten.minimum.default": "minimum", "aten.rsqrt.default": "rsqrt", "aten.exp.default": "exponential",
              "aten.tanh.default": "tanh", "aten.neg.default": "negate", "aten.sqrt.default": "sqrt",
              "aten.sigmoid.default": "logistic", "aten.abs.default": "abs", "aten.log.default": "log",
              "aten.logical_not.default": "not", "aten.bitwise_not.default": "not"}
        if tgt in ew:
            if tgt.startswith(("aten.add", "aten.sub")) and n.kwargs.get("alpha", 1) != 1:
                raise NotImplementedError(f"tspc.fx: {tgt} with alpha")
            return self.ew(n, ew[tgt])
        if tgt in ("aten.full_like.default", "aten.zeros_like.default", "aten.ones_like.default", "aten.full.default"):
            val = {"aten.zeros_like.default": 0.0, "aten.ones_like.default": 1.0}.get(tgt)
            if val is None:
                val = A[1]
            return self.scalar_like(val, _ty(self.meta(n)))
        if tgt == "aten.relu.default":
            out = _ty(self.meta(n))
            return b.ew("maximum", self.val(A[0]), self.scalar_like(0.0, out))
        if tgt in ("aten.clamp_min.default", "aten.clamp_max.default", "aten.clamp.default"):
            out = _ty(self.meta(n))
            _, odt = B.shape(out)
            x = self.convert_to(self.val(A[0]), odt)
            if tgt == "aten.clamp_min.default":
                min_v, max_v = A[1], None
            elif tgt == "aten.clamp_max.default":
                min_v, max_v = None, A[1]
            else:
                min_v = A[1] if len(A) > 1 else n.kwargs.get("min")
                max_v = A[2] if len(A) > 2 else n.kwargs.get("max")
            if min_v is not None:
                x = b.ew("maximum", x, self.bcast_to(self.convert_to(self.operand(min_v, out), odt), out))
            if max_v is not None:
                x = b.ew("minimum", x, self.bcast_to(self.convert_to(self.operand(max_v, out), odt), out))
            return x
        if tgt in ("aten.gt.Tensor", "aten.gt.Scalar", "aten.lt.Tensor", "aten.lt.Scalar",
                   "aten.ge.Tensor", "aten.ge.Scalar", "aten.le.Tensor", "aten.le.Scalar",
                   "aten.eq.Tensor", "aten.eq.Scalar", "aten.ne.Tensor", "aten.ne.Scalar"):
            kind = tgt.split(".")[1]
            out = _ty(self.meta(n))
            os_, _ = B.shape(out)
            dt0 = self.meta(A[0]).dtype
            if isinstance(A[1], torch.fx.Node):
                cdt = DT[torch.promote_types(dt0, self.meta(A[1]).dtype)]
            elif isinstance(A[1], float) and not dt0.is_floating_point:
                cdt = DT[torch.promote_types(dt0, torch.float32)]
            else:
                cdt = DT[dt0]
            if cdt == "i1":
                cdt = "i32"
            cty = t(os_, cdt)
            lhs = self.bcast_to(self.convert_to(self.operand(A[0], cty), cdt), cty)
            rhs = self.bcast_to(self.convert_to(self.operand(A[1], cty), cdt), cty)
            return b.compare({"gt": "GT", "lt": "LT", "ge": "GE", "le": "LE", "eq": "EQ", "ne": "NE"}[kind], lhs, rhs)
        if tgt == "aten.where.self":
            out = _ty(self.meta(n))
            os_, odt = B.shape(out)
            cty = t(os_, "i1")
            cond = self.bcast_to(self.convert_to(self.operand(A[0], cty), "i1"), cty)
            xv = self.bcast_to(self.convert_to(self.operand(A[1], out), odt), out)
            yv = self.bcast_to(self.convert_to(self.operand(A[2], out), odt), out)
            return b.select(cond, xv, yv)
        if tgt == "aten.reciprocal.default":
            out = _ty(self.meta(n))
            _, odt = B.shape(out)
            return b.ew("divide", self.scalar_like(1.0, out), self.convert_to(self.val(A[0]), odt))
        if tgt == "aten.pow.Tensor_Scalar" and A[1] == 2:
            out = _ty(self.meta(n))
            _, odt = B.shape(out)
            x = self.convert_to(self.val(A[0]), odt)
            return b.ew("multiply", x, x)
        if tgt in ("aten.sum.dim_IntList", "aten.amax.default", "aten.amin.default"):
            out = _ty(self.meta(n))
            out_shape, odt = B.shape(out)
            rank = len(self.meta(A[0]).shape)
            x = self.convert_to(self.val(A[0]), odt)  # a sum of integers or booleans is wider
            raw_dims = A[1] if len(A) > 1 and A[1] else None
            if rank == 0:
                if raw_dims is not None and any(d not in (0, -1) for d in raw_dims):
                    raise IndexError(f"tspc.fx: dimension out of range for scalar {tgt}: {raw_dims}")
                if tgt.startswith("aten.sum") and odt in ("f16", "bf16", "f32", "f64"):
                    # PyTorch sum starts from +0.0 (tspc/docs/numerics/README.md:265-266).
                    return b.reshape(b.ew("add", self.scalar_like(0.0, t([], odt)), x), out_shape)
                return b.reshape(x, out_shape)
            dims = sorted({d % rank for d in (raw_dims if raw_dims is not None else range(rank))})
            kind = "add" if tgt.startswith("aten.sum") else ("maximum" if tgt.startswith("aten.amax") else "minimum")
            for k, d in enumerate(dims):
                x = b.reduce(x, d - k, kind)
            return b.reshape(x, out_shape)
        if tgt in ("aten._softmax.default", "aten._log_softmax.default"):
            out = _ty(self.meta(n))
            shape, odt = B.shape(out)
            x = self.convert_to(self.val(A[0]), odt)
            if not shape:
                if A[1] not in (0, -1):
                    raise IndexError(f"tspc.fx: dimension out of range for scalar {tgt}: {A[1]}")
                d = b.ew("subtract", x, x)
                return d if tgt == "aten._log_softmax.default" else b.ew("exponential", d)
            dim = A[1] % len(shape)
            keep = [i for i in range(len(shape)) if i != dim]
            m = b.bcast(b.reduce(x, dim, "maximum"), shape, keep)
            d = b.ew("subtract", x, m)
            e = b.ew("exponential", d)
            z = b.bcast(b.reduce(e, dim, "add"), shape, keep)
            if tgt == "aten._log_softmax.default":
                return b.ew("subtract", d, b.ew("log", z))
            return b.ew("divide", e, z)
        if tgt in ("aten.mean.dim", "aten.mean.default"):
            out = _ty(self.meta(n))
            out_shape, odt = B.shape(out)
            x = self.convert_to(self.val(A[0]), odt)
            in_shape = list(self.meta(A[0]).shape)
            raw_dims = A[1] if (tgt == "aten.mean.dim" and len(A) > 1 and A[1]) else None
            if not in_shape:
                if raw_dims is not None and any(d not in (0, -1) for d in raw_dims):
                    raise IndexError(f"tspc.fx: dimension out of range for scalar {tgt}: {raw_dims}")
                if odt in ("f16", "bf16", "f32", "f64"):
                    # PyTorch mean starts from +0.0 (tspc/docs/numerics/README.md:265-266).
                    x = b.ew("add", self.scalar_like(0.0, t([], odt)), x)
                return b.reshape(x, out_shape)
            dims = sorted({d % len(in_shape) for d in (raw_dims if raw_dims is not None else range(len(in_shape)))})
            denom = 1
            for d in dims:
                denom *= in_shape[d]
            if denom == 0:
                # Match DeviceTorch.cpp / TorchMath.cpp / PyTorch 2.13 CPU empty mean NaN bits.
                empty_mean_nan = {
                    "f16": "0xFE00",
                    "bf16": "0x7FC0" if not out_shape else "0xFFFF",
                    "f32": "0xFFC00000",
                    "f64": "0xFFF8000000000000",
                }
                if odt in empty_mean_nan:
                    lit = empty_mean_nan[odt]
                    if 0 in out_shape:
                        return b.bcast(b.const(lit, odt), out_shape, [])
                    return b.splat(lit, out_shape, odt)
                raise ZeroDivisionError(f"tspc.fx: zero-extent mean for non-float dtype {odt}")
            for k, d in enumerate(dims):
                x = b.reduce(x, d - k, "add")
            x = b.reshape(x, out_shape)
            return b.ew("multiply", x, self.scalar_like(1.0 / denom, out))
        if tgt == "aten.slice.Tensor":
            x = self.val(A[0])
            shape = list(self.meta(A[0]).shape)
            dim = A[1] % len(shape) if len(A) > 1 else 0
            size = shape[dim]
            if len(A) > 4 and A[4] != 1:
                raise NotImplementedError("tspc.fx: slice with a step")
            start = A[2] if len(A) > 2 and A[2] is not None else 0
            end = A[3] if len(A) > 3 and A[3] is not None else size
            if start < 0:
                start = max(0, size + start)
            if end < 0:
                end = max(0, size + end)
            start = min(start, size)
            end = max(start, min(end, size))
            lo = [0] * len(shape)
            hi = list(shape)
            lo[dim], hi[dim] = start, end
            return b.slice(x, lo, hi)
        if tgt == "aten.select.int":
            x = self.val(A[0])
            shape = list(self.meta(A[0]).shape)
            dim, i = A[1] % len(shape), A[2] % shape[A[1] % len(shape)]
            lo, hi = [0] * len(shape), list(shape)
            lo[dim], hi[dim] = i, i + 1
            return b.reshape(b.slice(x, lo, hi), list(self.meta(n).shape))
        if tgt == "aten.cat.default":
            out = _ty(self.meta(n))
            _, odt = B.shape(out)
            xs = [self.convert_to(self.val(a), odt) for a in A[0]]
            dim = (A[1] if len(A) > 1 else 0) % len(self.meta(n).shape)
            return b.emit(f"stablehlo.concatenate {', '.join(xs)}, dim = {dim} : ({', '.join(b.ty(x) for x in xs)}) -> {out}",
                          out)
        if tgt == "aten.expand.default":
            return self.bcast_to(self.val(A[0]), _ty(self.meta(n)))
        if tgt.startswith(("opentsp.", "porbeagle.")):
            return self.serving(n, tgt)
        raise NotImplementedError(f"tspc.fx: no lowering of {tgt} to StableHLO")

    # ---- serving ops: composites with their decompositions
    def serving(self, n, tgt):
        b = self.b
        ins = [self.val(a) for a in n.args if isinstance(a, torch.fx.Node)]
        ints = [a for a in n.args if isinstance(a, int) and not isinstance(a, bool)]
        tys = [b.ty(x) for x in ins]
        out = _ty(self.meta(n))
        name = tgt.split(".")[1]
        if name == "moe_ffn":
            defaults = ("silu", 0.0, 0.0, False, True)
            kw_names = ("act", "act_p0", "act_p1", "pre_scale", "round_f16")
            scalars = list(n.args[4:])
            while len(scalars) < len(defaults):
                idx = len(scalars)
                scalars.append(n.kwargs.get(kw_names[idx], defaults[idx]))
            act, act_p0, act_p1, pre_scale, round_f16 = (
                str(scalars[0]), float(scalars[1]), float(scalars[2]), bool(scalars[3]), bool(scalars[4])
            )
            extra = (act, act_p0, act_p1, pre_scale, round_f16)
            attrs = (f'act = "{act}", act_p0 = {fl(act_p0)}, act_p1 = {fl(act_p1)}, '
                     f'pre_scale = {"true" if pre_scale else "false"}, '
                     f'round_f16 = {"true" if round_f16 else "false"}')
        elif name == "rope_interleaved":
            rd = int(n.args[3])
            extra = (rd,)
            attrs = f"rotary = {rd} : i64"
        else:
            extra = tuple(ints)
            attrs = ""
            if name in ("paged_attention", "paged_attention_masked"):
                page_size = self.page_size or int(n.kwargs.get("page", ints[0] if ints else PAGE))
                extra = (page_size,)
                attrs = f"page = {extra[0]} : i64"
            if name == "rope_partial":
                attrs = f"rotary = {extra[0]} : i64"
            if name == "topk_mask":
                attrs = f"k = {extra[0]} : i64"
            if name in ("quantized_linear", "quantized_linear_dynamic", "quantized_linear_groupwise"):
                attrs = f"group_size = {extra[0]} : i64"
        key = (name, tuple(tys), extra)
        if key not in self.decomps:
            self.decomps[key] = (f"{name}_{len(self.decomps)}", self.decomposition(name, tys, out, extra))
        fname = self.decomps[key][0]
        return b.composite(f"opentsp.{name}", fname, ins, [out], attrs=attrs)[0]

    def decomposition(self, name, tys, out, ints=()):
        """The body of a serving op's decomposition (tspc v2's, from shapes)."""
        b = B()
        if name == "read_rows":
            params = list(zip(("%table", "%indices"), tys))
            b.types.update(params)
            # Explicitly normalize negative indices; StableHLO itself clamps.
            count = B.shape(tys[0])[0][0]
            zero = b.scalar_as('0', '%indices')
            negative = b.emit(f'stablehlo.compare LT, %indices, {zero}, SIGNED : ({tys[1]}, {tys[1]}) -> '
                              f'{t(B.shape(tys[1])[0], "i1")}', t(B.shape(tys[1])[0], 'i1'))
            wrapped = b.ew('add', '%indices', b.scalar_as(str(count), '%indices'))
            normalized = b.emit(f'stablehlo.select {negative}, {wrapped}, %indices : '
                                f'{b.ty(negative)}, {tys[1]}', tys[1])
            res = b.gather_rows('%table', normalized)
        elif name in ("quantized_linear", "quantized_linear_dynamic", "quantized_linear_groupwise"):
            groupwise = name == 'quantized_linear_groupwise'
            dynamic = name != 'quantized_linear'
            params = list(zip(("%x", "%weight", "%scales") if dynamic else
                              ("%x", "%weight", "%scales", "%activation"), tys))
            b.types.update(params)
            group, = ints
            xs, _ = B.shape(tys[0])
            (outputs, width), _ = B.shape(tys[1])
            rows = 1
            for d in xs[:-1]:
                rows *= d
            x = b.reshape('%x', [rows, width])
            if dynamic and not groupwise:
                maximum = b.reduce(b.ew('abs', x), 1, 'maximum')
                activation = b.ew('multiply', maximum, b.scalar_as(fl(1/127), maximum))
                activation = b.ew('maximum', activation, b.scalar_as(fl(2.**-120), activation))
                root = b.ew('rsqrt', activation)
                reciprocal = b.ew('multiply', root, root)
                activation_dims = [0]
            elif not groupwise:
                activation = b.reshape(b.slice('%activation', [0], [1]), [])
                reciprocal = b.reshape(b.slice('%activation', [1], [2]), [])
                activation_dims = []
            def quantize(value, inverse, dims):
                value = b.ew('multiply', value, b.bcast(inverse, B.shape(b.ty(value))[0], dims))
                value = b.ew('round_nearest_even', value)
                value = b.ew('maximum', value, b.scalar_as('-127.0', value))
                value = b.ew('minimum', value, b.scalar_as('127.0', value))
                return b.convert(value, 'i32')
            if not groupwise:
                x = quantize(x, reciprocal, activation_dims)
            res = b.splat('0.0', [rows, outputs])
            for g, start in enumerate(range(0, width, group)):
                end = min(width, start+group)
                a = b.slice(x, [0, start], [rows, end])
                if groupwise:
                    maximum = b.reduce(b.ew('abs', a), 1, 'maximum')
                    activation = b.ew('multiply', maximum, b.scalar_as(fl(1/127), maximum))
                    activation = b.ew('maximum', activation, b.scalar_as(fl(2.**-120), activation))
                    root = b.ew('rsqrt', activation)
                    activation_dims = [0]
                    a = quantize(a, b.ew('multiply', root, root), activation_dims)
                w = b.convert(b.slice('%weight', [0, start], [outputs, end]), 'i32')
                dot = b.convert(b.dot(a, w, [rows, outputs], [1], [1]), 'f32')
                scale = b.reshape(b.slice('%scales', [g, 0], [g+1, outputs]), [outputs])
                part = b.ew('multiply', dot, b.bcast(scale, [rows, outputs], [1]))
                part = b.ew('multiply', part, b.bcast(activation, [rows, outputs], activation_dims))
                res = b.ew('add', res, part)
            res = b.reshape(res, [*xs[:-1], outputs])
        elif name == "kv_write":
            pool, rows, slots = "%pool", "%rows", "%slots"
            b.types.update({pool: tys[0], rows: tys[1], slots: tys[2]})
            res = b.scatter_rows(pool, slots, b.convert(rows, B.shape(tys[0])[1]))
            params = [(pool, tys[0]), (rows, tys[1]), (slots, tys[2])]
        elif name in ("paged_attention", "paged_attention_masked"):
            q, kp, vp, tab, lens = "%q", "%kpool", "%vpool", "%tables", "%lens"
            b.types.update({q: tys[0], kp: tys[1], vp: tys[2], tab: tys[3], lens: tys[4]})
            masked = name == "paged_attention_masked"
            if masked:
                b.types["%extra"] = tys[5]
            (R, H, D), _ = B.shape(tys[0])
            (S, Hkv, _), _ = B.shape(tys[1])
            (_, P), _ = B.shape(tys[3])
            page, = ints
            G, C = H // Hkv, P * page
            pg = b.ew("multiply", b.bcast(tab, [R, P, page], [0, 1]), b.splat(page, [R, P, page], "i32"))
            idx = b.reshape(b.ew("add", pg, b.iota([R, P, page], 2)), [R, C])
            K = b.convert(b.gather_rows(kp, idx), "f32")
            Vv = b.convert(b.gather_rows(vp, idx), "f32")
            q4 = b.reshape(q, [R, Hkv, G, D])
            sc = b.dot(q4, K, [R, Hkv, G, C], [3], [3], lb=[0, 1], rb=[0, 2])
            sc = b.ew("multiply", sc, b.scalar_as(fl(D ** -0.5), sc))
            if masked:                            # the chip's additive mask, gathered into context order
                ex = b.emit(f'"stablehlo.gather"(%extra, {b.reshape(idx, [R, C, 1])}) {{dimension_numbers = '
                            f'#stablehlo.gather<offset_dims = [], collapsed_slice_dims = [1], start_index_map = [1], '
                            f'operand_batching_dims = [0], start_indices_batching_dims = [0], index_vector_dim = 2>, '
                            f'slice_sizes = array<i64: 1, 1>, indices_are_sorted = false}} : ({tys[5]}, {t([R, C, 1], "i32")}) -> {t([R, C], "f32")}',
                            t([R, C], "f32"))
                sc = b.ew("add", sc, b.bcast(ex, [R, Hkv, G, C], [0, 3]))
            live = b.compare("LT", b.iota([R, Hkv, G, C], 3), b.bcast(lens, [R, Hkv, G, C], [0]))
            sc = b.select(live, sc, b.scalar_as("0xFF800000", sc))
            m = b.reduce(sc, 3, "maximum")
            e = b.ew("exponential", b.ew("subtract", sc, b.bcast(m, [R, Hkv, G, C], [0, 1, 2])))
            z = b.reduce(e, 3, "add")
            p = b.ew("divide", e, b.bcast(z, [R, Hkv, G, C], [0, 1, 2]))
            ctx = b.dot(p, Vv, [R, Hkv, G, D], [3], [1], lb=[0, 1], rb=[0, 2])
            res = b.reshape(ctx, [R, H, D])
            params = [(q, tys[0]), (kp, tys[1]), (vp, tys[2]), (tab, tys[3]), (lens, tys[4])]
            if masked:
                params.append(("%extra", tys[5]))
        elif name == "rope":
            x_, c_, s_ = "%x", "%cos", "%sin"
            b.types.update({x_: tys[0], c_: tys[1], s_: tys[2]})
            shape, _ = B.shape(tys[0])
            D = shape[-1]
            x1 = b.slice(x_, [0] * len(shape), shape[:-1] + [D // 2])
            x2 = b.slice(x_, [0] * (len(shape) - 1) + [D // 2], shape)
            sw = b.emit(f"stablehlo.concatenate {x2}, {x1}, dim = {len(shape) - 1} : ({b.ty(x2)}, {b.ty(x1)}) -> {tys[0]}",
                        tys[0])
            res = b.ew("add", b.ew("multiply", x_, c_), b.ew("multiply", sw, s_))
            params = [(x_, tys[0]), (c_, tys[1]), (s_, tys[2])]
        elif name == "rope_partial":
            x_, c_, s_ = "%x", "%cos", "%sin"
            b.types.update({x_: tys[0], c_: tys[1], s_: tys[2]})
            shape, _ = B.shape(tys[0])
            D, rd, z = shape[-1], ints[0], [0] * (len(shape) - 1)
            parts = [b.slice(x_, z + [rd // 2], shape[:-1] + [rd]), b.slice(x_, z + [0], shape[:-1] + [rd // 2])]
            if rd < D:
                parts.append(b.slice(x_, z + [rd], shape))
            sw = b.emit(f"stablehlo.concatenate {', '.join(parts)}, dim = {len(shape) - 1} : "
                        f"({', '.join(b.ty(q) for q in parts)}) -> {tys[0]}", tys[0])
            res = b.ew("add", b.ew("multiply", x_, c_), b.ew("multiply", sw, s_))
            params = [(x_, tys[0]), (c_, tys[1]), (s_, tys[2])]
        elif name == "topk_mask":                 # k rounds: the row's max, its lowest lane, masked out
            x_ = "%x"
            b.types[x_] = tys[0]
            (R, E), _ = B.shape(tys[0])
            neg_lane = b.ew("negate", b.convert(b.iota([R, E], 1), "f32"))
            ninf = b.splat("0xFF800000", [R, E])
            mask, x = b.splat("0.0", [R, E]), x_
            for _ in range(ints[0]):
                m = b.reduce(x, 1, "maximum")
                eq = b.compare("EQ", x, b.bcast(m, [R, E], [0]))
                f = b.reduce(b.select(eq, neg_lane, ninf), 1, "maximum")
                oh = b.compare("EQ", neg_lane, b.bcast(f, [R, E], [0]))
                mask = b.select(oh, b.splat("1.0", [R, E]), mask)
                x = b.select(oh, ninf, x)
            res = mask
            params = [(x_, tys[0])]
        elif name == "vocab_argmax":
            x_ = "%x"
            b.types[x_] = tys[0]
            (R, V), _ = B.shape(tys[0])
            neg_idx = b.ew("negate", b.convert(b.iota([R, V], 1), "f32"))
            ninf = b.splat("0xFF800000", [R, V])
            m = b.reduce(x_, 1, "maximum")
            eq = b.compare("EQ", x_, b.bcast(m, [R, V], [0]))
            f = b.reduce(b.select(eq, neg_idx, ninf), 1, "maximum")
            idx = b.reshape(b.ew("negate", f), [R, 1])
            mv = b.reshape(m, [R, 1])
            res = b.emit(f"stablehlo.concatenate {mv}, {idx}, dim = 1 : ({b.ty(mv)}, {b.ty(idx)}) -> {out}", out)
            params = [(x_, tys[0])]
        elif name == "state_read":
            pool, slot = "%pool", "%slot"
            b.types.update({pool: tys[0], slot: tys[1]})
            res = b.gather_rows(pool, slot)
            params = [(pool, tys[0]), (slot, tys[1])]
        elif name == "state_write":
            pool, slot, x_ = "%pool", "%slot", "%x"
            b.types.update({pool: tys[0], slot: tys[1], x_: tys[2]})
            res = b.scatter_rows(pool, slot, b.convert(x_, B.shape(tys[0])[1]) if B.shape(tys[2])[1] != B.shape(tys[0])[1] else x_)
            params = [(pool, tys[0]), (slot, tys[1]), (x_, tys[2])]
        elif name == "moe_ffn":
            x_, w_, w13_, w2_ = "%x", "%weights", "%w13", "%w2"
            b.types.update({x_: tys[0], w_: tys[1], w13_: tys[2], w2_: tys[3]})
            (R, H_in), _ = B.shape(tys[0])
            (E, H_out, I), _ = B.shape(tys[3])
            act, act_p0, act_p1, pre_scale, round_f16 = ints

            def to_f32(v):
                return v if B.shape(b.ty(v))[1] == "f32" else b.convert(v, "f32")

            def r16(v):
                if round_f16:
                    w_dt = B.shape(tys[2])[1]
                    tgt_dt = "f8E4M3FN" if w_dt == "f8E4M3FN" else "f16"
                    v16 = v if B.shape(b.ty(v))[1] == tgt_dt else b.convert(v, tgt_dt)
                    return b.convert(v16, "f32")
                return to_f32(v)

            xr = r16(x_)
            wf = to_f32(w_)
            w1 = to_f32(b.slice(w13_, [0, 0, 0], [E, I, H_in]))
            w3 = to_f32(b.slice(w13_, [0, I, 0], [E, 2 * I, H_in]))
            w2f = to_f32(w2_)
            xr_b = b.bcast(xr, [R, E, H_in], [0, 2])
            g_eri = b.dot(xr_b, w1, [E, R, I], [2], [2], lb=[1], rb=[0])
            u_eri = b.dot(xr_b, w3, [E, R, I], [2], [2], lb=[1], rb=[0])
            rei_ty = t([R, E, I], "f32")
            gate = b.emit(f"stablehlo.transpose {g_eri}, dims = [1, 0, 2] : ({b.ty(g_eri)}) -> {rei_ty}", rei_ty)
            up = b.emit(f"stablehlo.transpose {u_eri}, dims = [1, 0, 2] : ({b.ty(u_eri)}) -> {rei_ty}", rei_ty)
            one = b.scalar_as("1.0", gate)
            if act == "silu":
                if act_p0 > 0:
                    lim = b.scalar_as(fl(act_p0), up)
                    nlim = b.scalar_as(fl(-act_p0), up)
                    up = b.ew("minimum", b.ew("maximum", up, nlim), lim)
                    gate = b.ew("minimum", gate, lim)
                sig = b.ew("divide", one, b.ew("add", one, b.ew("exponential", b.ew("negate", gate))))
                h = b.ew("multiply", b.ew("multiply", gate, sig), up)
            elif act == "situ":
                p0 = b.scalar_as(fl(act_p0), gate)
                inv_p0 = b.scalar_as(fl(1.0 / act_p0), gate)
                th = b.ew("tanh", b.ew("multiply", gate, inv_p0))
                sig = b.ew("divide", one, b.ew("add", one, b.ew("exponential", b.ew("negate", gate))))
                a = b.ew("multiply", b.ew("multiply", p0, th), sig)
                if act_p1 > 0:
                    p1 = b.scalar_as(fl(act_p1), up)
                    inv_p1 = b.scalar_as(fl(1.0 / act_p1), up)
                    up = b.ew("multiply", p1, b.ew("tanh", b.ew("multiply", up, inv_p1)))
                h = b.ew("multiply", a, up)
            else:
                raise ValueError(f"unsupported moe_ffn act {act!r}")
            if pre_scale:
                h = b.ew("multiply", h, b.bcast(wf, [R, E, I], [0, 1]))
                ye = b.dot(r16(h), w2f, [E, R, H_out], [2], [2], lb=[1], rb=[0])
            else:
                ye = b.dot(r16(h), w2f, [E, R, H_out], [2], [2], lb=[1], rb=[0])
                ye = b.ew("multiply", ye, b.bcast(wf, [E, R, H_out], [1, 0]))
            res = b.reduce(ye, 0, "add")
            params = [(x_, tys[0]), (w_, tys[1]), (w13_, tys[2]), (w2_, tys[3])]
        elif name == "rope_interleaved":
            x_, c_, s_ = "%x", "%cos", "%sin"
            b.types.update({x_: tys[0], c_: tys[1], s_: tys[2]})
            shape, _ = B.shape(tys[0])
            rank = len(shape)
            D, rd = shape[-1], ints[0]
            tail = b.slice(x_, [0] * (rank - 1) + [D - rd], shape) if rd < D else x_
            pairs = b.reshape(tail, shape[:-1] + [rd // 2, 2])
            rev = b.emit(f"stablehlo.reverse {pairs}, dims = [{rank}] : {b.ty(pairs)}", b.ty(pairs))
            tail_sw = b.reshape(rev, shape[:-1] + [rd])
            if rd < D:
                head = b.slice(x_, [0] * rank, shape[:-1] + [D - rd])
                sw = b.emit(f"stablehlo.concatenate {head}, {tail_sw}, dim = {rank - 1} : "
                            f"({b.ty(head)}, {b.ty(tail_sw)}) -> {tys[0]}", tys[0])
            else:
                sw = tail_sw
            res = b.ew("add", b.ew("multiply", x_, c_), b.ew("multiply", sw, s_))
            params = [(x_, tys[0]), (c_, tys[1]), (s_, tys[2])]
        elif name in ("attn_pool_sink", "dual_attn_pool_sink"):
            if name == "attn_pool_sink":
                q_, kp_, vp_, msk_, sk_ = "%q", "%kpool", "%vpool", "%mask", "%sink"
                b.types.update({q_: tys[0], kp_: tys[1], vp_: tys[2], msk_: tys[3], sk_: tys[4]})
                params = [(q_, tys[0]), (kp_, tys[1]), (vp_, tys[2]), (msk_, tys[3]), (sk_, tys[4])]
                (S, Hkv, _), _ = B.shape(tys[1])
            else:
                q_, wp_, wm_, cp_, cm_, sk_ = "%q", "%wpool", "%wmask", "%cpool", "%cmask", "%sink"
                b.types.update({q_: tys[0], wp_: tys[1], wm_: tys[2], cp_: tys[3], cm_: tys[4], sk_: tys[5]})
                params = [(q_, tys[0]), (wp_, tys[1]), (wm_, tys[2]), (cp_, tys[3]), (cm_, tys[4]), (sk_, tys[5])]
                (Sw, Hkv, D_p), pool_dt = B.shape(tys[1])
                (Sc, _, _), _ = B.shape(tys[3])
                S = Sw + Sc
                kp_ty = t([S, Hkv, D_p], pool_dt)
                kp_ = b.emit(f"stablehlo.concatenate {wp_}, {cp_}, dim = 0 : ({tys[1]}, {tys[3]}) -> {kp_ty}", kp_ty)
                vp_ = kp_
                (R_m, _), mask_dt = B.shape(tys[2])
                msk_ty = t([R_m, S], mask_dt)
                msk_ = b.emit(f"stablehlo.concatenate {wm_}, {cm_}, dim = 1 : ({tys[2]}, {tys[4]}) -> {msk_ty}", msk_ty)
            (R, H, D), _ = B.shape(tys[0])
            G = H // Hkv
            qf = q_ if B.shape(b.ty(q_))[1] == "f32" else b.convert(q_, "f32")
            K = kp_ if B.shape(b.ty(kp_))[1] == "f32" else b.convert(kp_, "f32")
            Vv = vp_ if B.shape(b.ty(vp_))[1] == "f32" else b.convert(vp_, "f32")
            mf = msk_ if B.shape(b.ty(msk_))[1] == "f32" else b.convert(msk_, "f32")
            sf = sk_ if B.shape(b.ty(sk_))[1] == "f32" else b.convert(sk_, "f32")
            q4 = b.reshape(qf, [R, Hkv, G, D])
            sc_krgs = b.dot(q4, K, [Hkv, R, G, S], [3], [2], lb=[1], rb=[1])
            sc_ty = t([R, Hkv, G, S], "f32")
            sc = b.emit(f"stablehlo.transpose {sc_krgs}, dims = [1, 0, 2, 3] : ({b.ty(sc_krgs)}) -> {sc_ty}", sc_ty)
            sc = b.ew("multiply", sc, b.scalar_as(fl(D ** -0.5), sc))
            sc = b.ew("add", sc, b.bcast(mf, [R, Hkv, G, S], [0, 3]))
            m_sc = b.reduce(sc, 3, "maximum")
            sk_b = b.bcast(b.reshape(sf, [Hkv, G]), [R, Hkv, G], [1, 2])
            m1 = b.ew("maximum", m_sc, sk_b)
            mx = b.ew("maximum", m1, b.scalar_as(fl(-1e30), m1))
            mx4 = b.bcast(mx, [R, Hkv, G, S], [0, 1, 2])
            p = b.ew("exponential", b.ew("subtract", sc, mx4))
            p_sum = b.reduce(p, 3, "add")
            den = b.ew("add", p_sum, b.ew("exponential", b.ew("subtract", sk_b, mx)))
            w = b.ew("divide", p, b.bcast(den, [R, Hkv, G, S], [0, 1, 2]))
            ctx_krgd = b.dot(w, Vv, [Hkv, R, G, D], [3], [0], lb=[1], rb=[1])
            ctx_ty = t([R, Hkv, G, D], "f32")
            ctx = b.emit(f"stablehlo.transpose {ctx_krgd}, dims = [1, 0, 2, 3] : ({b.ty(ctx_krgd)}) -> {ctx_ty}", ctx_ty)
            res = b.reshape(ctx, [R, H, D])
        else:
            raise NotImplementedError(f"tspc.fx: no decomposition of opentsp.{name}")
        sig = ", ".join(f"{p}: {ty}" for p, ty in params)
        return sig, b.lines, res, out


def dummy_args(specs):
    """Example zero-memory CPU tensors with distinct 1-element storages per arg so torch.export never aliases inputs."""
    inv_dt = {v: k for k, v in DT.items()}
    return [torch.zeros(1, dtype=inv_dt[dt]).expand(sh) for _name, sh, dt, _role in specs]


def fp8_specs(specs):
    """Promote 2D/3D weight matrices from f16 to OpenTSP native f8E4M3FN."""
    return [(n, sh, "f8E4M3FN" if (role == "weight" and dt == "f16" and len(sh) >= 2) else dt, role)
            for n, sh, dt, role in specs]


def capture(step, example_args):
    """torch.export of the step function, decomposed to core ATen (the serving ops stay)."""
    ep = torch.export.export(step, tuple(example_args), strict=False)
    return ep.run_decompositions()


def module(step, arg_specs, example_args, name="opentsp_step", *, page_size=None):
    """L0 StableHLO text of `step` (arguments as `arg_specs`: (name, shape, dtype, role))."""
    ep = capture(step, example_args)
    em = Emitter(page_size=page_size)
    g = ep.graph_module.graph
    phs = [n for n in g.nodes if n.op == "placeholder"]
    if len(phs) != len(arg_specs):
        raise ValueError(f"tspc.fx: {len(phs)} graph inputs for {len(arg_specs)} declared arguments")
    for n, (an, shape, dt, role) in zip(phs, arg_specs):
        em.env[n] = f"%{an}"
        em.b.types[f"%{an}"] = t(shape, dt)
        if list(n.meta["val"].shape) != list(shape) or DT[n.meta["val"].dtype] != dt:
            raise ValueError(f"tspc.fx: argument {an}: declared {t(shape, dt)}, traced {_ty(n.meta['val'])}")
    outs = None
    for n in g.nodes:
        if n.op == "call_function":
            if n.target is operator.getitem:
                em.env[n] = em.env[n.args[0]][n.args[1]]
            else:
                em.env[n] = em.emit_node(n)
        elif n.op == "output":
            outs = [em.env[a] for a in n.args[0]]
        elif n.op not in ("placeholder",):
            raise NotImplementedError(f"tspc.fx: graph node {n.op}")
    funcs = []
    for _key, (fname, (sig, lines, res, out)) in em.decomps.items():
        funcs.append(f"  func.func private @{fname}({sig}) -> {out} {{\n" + "\n".join(lines)
                     + f"\n    return {res} : {out}\n  }}")
    sig = ", ".join(f'%{an}: {t(sh, dt)} {{opentsp.role = "{role}", opentsp.name = "{an}"}}'
                    for an, sh, dt, role in arg_specs)
    res_t = [em.b.ty(o) for o in outs]
    main = (f"  func.func public @main({sig}) -> ({', '.join(res_t)}) {{\n" + "\n".join(em.b.lines)
            + f"\n    return {', '.join(outs)} : {', '.join(res_t)}\n  }}")
    return f"module @{name} {{\n" + "\n".join(funcs + [main]) + "\n}\n"
