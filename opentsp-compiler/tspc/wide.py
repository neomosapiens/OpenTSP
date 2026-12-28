"""Signed I64 represented by two device I32 wires in low-word-first order."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Wide:
    lo: object
    hi: object
    dtype: str = "i64"


def extend(builder, x):
    if x.dtype == "i64":
        return x
    if x.dtype != "i32":
        builder.reject("requires signed I32 extension")
    zero = builder.constant(0, "i32")
    hi = builder.select(builder.binary("lt", x, zero), builder.constant(-1, "i32"), zero)
    return Wide(x, hi)


def binary(builder, op, x, y):
    b = builder.binary
    select = builder.select
    x, y = extend(builder, x), extend(builder, y)
    zero = builder.constant(0, "i32")
    one = builder.constant(1, "i32")
    bias = builder.constant(-(1 << 31), "i32")

    def ult(u, v):
        return b("lt", b("add", u, bias), b("add", v, bias))

    if op in ("add", "sub"):
        lo = b(op, x.lo, y.lo)
        carry = ult(lo, x.lo) if op == "add" else ult(x.lo, y.lo)
        return Wide(lo, b(op, b(op, x.hi, y.hi), select(carry, one, zero)))
    if op == "gt":
        return binary(builder, "lt", y, x)
    if op in ("min", "max"):
        return select(binary(builder, "lt" if op == "min" else "gt", x, y), x, y)
    if op in ("lt", "eq"):
        high_equal = b("eq", x.hi, y.hi)
        lower = ult(x.lo, y.lo) if op == "lt" else b("eq", x.lo, y.lo)
        on_mismatch = select(b("lt", x.hi, y.hi), one, zero) if op == "lt" else zero
        return b("eq", select(high_equal, select(lower, one, zero), on_mismatch), one)
    builder.reject("wide " + op)
