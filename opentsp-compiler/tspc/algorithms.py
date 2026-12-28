"""Target arithmetic and window recipes over the typed vector builder."""

import math

import numpy as np


def divide(builder, x, y):
    b, s, u = builder.binary, builder.select, builder.unary

    def c(n):
        return builder.constant(n, "f32")

    x32, y32 = builder.cast(x, "f32"), builder.cast(y, "f32")
    mag = u("math.absf", y32)
    inv = u("math.rsqrt", mag)
    abs_x = u("math.absf", x32)
    small = b("lt", abs_x, c(2.0**-64))
    num = s(small, b("mul", x32, c(2.0**32)), x32)
    q = b("mul", b("mul", num, inv), inv)
    q = s(small, b("mul", q, c(2.0**-32)), q)
    # Preserve the half-smallest-subnormal boundary from LowerGeneral.
    magnitude = u("math.absf", q)
    subnormal = b("lt", magnitude, c(2.0**-126))
    above = b("gt", b("mul", abs_x, c(2.0**64)), b("mul", mag, c(2.0**-86)))
    negative = b("lt", x32, c(0))
    least = s(negative, c(-(2.0**-149)), c(2.0**-149))
    zero = b("mul", x32, c(0))
    rounded = s(above, s(b("gt", magnitude, c(0)), q, least), zero)
    q = s(subnormal, rounded, q)
    q = s(b("lt", y32, c(0)), u("arith.negf", q), q)
    q = s(b("eq", y32, c(0)), b("mul", x32, u("math.rsqrt", y32)), q)
    return builder.cast(q, x.dtype)


def unary(builder, kind, x):
    b, s, u = builder.binary, builder.select, builder.unary
    if x.dtype == "i32" and kind == "Abs":
        return b("max", x, b("sub", builder.constant(0, "i32"), x))
    if x.dtype not in ("f32", "f16"):
        builder.reject("floating unary")
    a = builder.cast(x, "f32")
    zero = builder.constant(0, "f32")
    one = builder.constant(1, "f32")
    if kind == "Sqrt":
        r = b("mul", a, u("math.rsqrt", a))
        r = s(b("eq", a, zero), a, r)
        r = s(b("eq", a, builder.constant(math.inf, "f32")), a, r)
    elif kind == "Sigmoid":
        e = u("math.exp", u("arith.negf", u("math.absf", a)))
        r = divide(builder, s(b("lt", a, zero), e, one), b("add", one, e))
    else:
        r = divide(builder, one, a)
    return builder.cast(r, x.dtype)


def power(builder, node, x):
    exponent = builder.literal(node.operands[1])
    if (
        exponent.ndim != 0
        or not np.isfinite(exponent)
        or not 0 <= float(exponent) <= 64
        or int(exponent) != exponent
    ):
        builder.reject("power requires small nonnegative fixed integral exponent")

    def raise_to(v):
        n = int(exponent)
        base = builder.cast(v, "f32") if v.dtype == "f16" else v
        z = builder.constant(1, base.dtype)
        while n:
            if n & 1:
                z = builder.binary("mul", z, base)
            n >>= 1
            if n:
                base = builder.binary("mul", base, base)
        return builder.cast(z, v.dtype)

    return np.asarray(np.frompyfunc(raise_to, 1, 1)(x), object)


def scale(builder, x, alpha):
    if alpha == 1:
        return x
    if x.flat[0].dtype not in ("f16", "f32"):
        builder.reject("floating scale")

    def mul(w):
        return builder.cast(
            builder.binary("mul", builder.cast(w, "f32"), builder.constant(alpha, "f32")), w.dtype
        )

    return np.asarray(np.frompyfunc(mul, 1, 1)(x), object)


def pad(builder, node, x, a):
    axes = builder.fixed(node, 3, range(x.ndim))
    pads = builder.fixed(node, 1)
    widths = [(0, 0)] * x.ndim
    slices = [slice(None)] * x.ndim
    for axis, lo, hi in zip(axes, pads[: len(axes)], pads[len(axes) :], strict=True):
        slices[axis] = slice(max(-lo, 0), x.shape[axis] + min(hi, 0))
        widths[axis] = (max(lo, 0), max(hi, 0))
    mode = a.get("mode", "constant")
    if mode not in ("constant", "edge", "reflect"):
        builder.reject("pad mode")
    opts = {}
    if mode == "constant":
        if len(node.operands) > 2 and node.operands[2]:
            value = builder.load(node.operands[2]).item()
        else:
            value = builder.constant(0, x.flat[0].dtype)
        opts["constant_values"] = value
    return np.pad(x[tuple(slices)], widths, mode=mode, **opts)


def pool(builder, node, x, a, shape):
    if len(node.results) != 1 or a.get("auto_pad", "NOTSET") != "NOTSET":
        builder.reject("requires explicit pool geometry without indices")
    n = x.ndim - 2
    kernel = a.get("kernel_shape", x.shape[2:])
    pads = a.get("pads", (0,) * (2 * n))
    strides = a.get("strides", (1,) * n)
    dilations = a.get("dilations", (1,) * n)
    result = np.empty(shape, object)
    maximum = node.kind == "MaxPool"
    for batch, channel, *dest in np.ndindex(shape):
        live = []
        for window in np.ndindex(kernel):
            coords = tuple(
                d * strides[j] + w * dilations[j] - pads[j]
                for j, (d, w) in enumerate(zip(dest, window, strict=True))
            )
            if all(0 <= i < size for i, size in zip(coords, x.shape[2:])):
                live.append(x[(batch, channel, *coords)])
        if maximum:
            value = builder.fold("max", live)
        else:
            width = math.prod(kernel) if a.get("count_include_pad", 0) else len(live)
            value = builder.fold("add", (builder.cast(t, "f32") for t in live))
            value = builder.cast(
                builder.binary("mul", value, builder.constant(1 / width, "f32")), live[0].dtype
            )
        result[(batch, channel, *dest)] = value
    return result
