"""Independent, finite-input arithmetic for serial offline model validation.

This module imports no compiler or ISS code. Binary16 products are exact in
binary64. A conservative dot error interval certifies the binary32 rounding;
ambiguous intervals use integer products in units of 2**-48 and direct RNE.
The fast path therefore does not assume a BLAS reduction is an exact sum.
"""
import numpy as np


def _units(bits):
    bits = int(bits)
    exponent, fraction = (bits >> 10) & 31, bits & 1023
    magnitude = fraction if exponent == 0 else (1024+fraction) << (exponent-1)
    return -magnitude if bits & 32768 else magnitude


def _round_integer(value):
    """Round an integer multiple of 2**-48 directly to binary32, ties even."""
    sign = 0x80000000 if value < 0 else 0
    value = abs(value)
    if not value:
        return np.float32(0)
    length = value.bit_length()
    shift = max(0, length-24)
    significand = value >> shift
    if shift:
        remainder = value-(significand << shift)
        half = 1 << (shift-1)
        significand += remainder > half or (remainder == half and significand & 1)
    exponent = length-1-48
    if significand >= 1 << 24:
        significand >>= 1
        exponent += 1
    elif length < 24:
        significand <<= 24-length
    bits = sign | ((exponent+127) << 23) | (significand & 0x7fffff)
    return np.asarray(bits, np.uint32).view(np.float32)[()]


SPLIT_SCALE = np.float32(2048)


def split_half(x):
    """An F32 operand as the two F16 parts the matrix unit takes: hi = f16(x), lo = f16((x - hi) * 2^11).

    x = hi + lo * 2^-11 to about 22 bits; the remainder is exact in F32. Where hi is infinite or NaN, lo is zero.
    """
    x = np.asarray(x, np.float32)
    with np.errstate(over='ignore', invalid='ignore'):
        hi = x.astype(np.float16)
        rest = x-hi.astype(np.float32)
    # as the device: where the high part is infinite or NaN, the low part is zero
    rest = np.where(np.abs(rest) < np.inf, rest, np.float32(0)).astype(np.float32)
    return hi, (rest*SPLIT_SCALE).astype(np.float16)


def half_matmul(a, b, lanes=320, *, column_offset=0, low=None):
    """Batched matmul: exact finite F16 block dots, ordered F32 block sum.

    column_offset locates the logical contracting axis in packed vector columns.
    Physical padding consists of positive zero products. Signed exact zero is
    negative only if every product in a full physical block is negative zero.
    With low (the F16 low part of a, split_half), each block is dot(a) + dot(low) * 2^-11 in F32.
    """
    a, b = np.asarray(a), np.asarray(b)
    if low is not None:
        low = np.asarray(low)
        if low.dtype != np.float16 or low.shape != a.shape or not np.isfinite(low).all():
            raise ValueError('reference dot requires a finite F16 low part shaped as the left operand')
    if (a.dtype != np.float16 or b.dtype != np.float16 or a.ndim < 2 or b.ndim < 2
            or a.shape[-1] != b.shape[-2] or lanes < 1 or type(column_offset) is not int or column_offset < 0
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('reference dot requires finite F16 matrices and positive block width')
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    b = np.broadcast_to(b, (*batch, *b.shape[-2:]))
    blocks, first = [], 0
    while first < a.shape[-1]:
        end = min(a.shape[-1], first+lanes-((column_offset+first) % lanes))
        blocks.append((first, end))
        first = end
    result = None
    for start, end in blocks:
        right = b[..., start:end, :]
        rounded = _block_dot(np.broadcast_to(a, (*batch, *a.shape[-2:]))[..., start:end], right, lanes)
        if low is not None:
            part = _block_dot(np.broadcast_to(low, (*batch, *low.shape[-2:]))[..., start:end], right, lanes)
            rounded = rounded+part*(np.float32(1)/SPLIT_SCALE)
        result = rounded if result is None else result+rounded
    if result is None:
        raise ValueError('reference dot requires nonempty contracting dimension')
    return result


def _block_dot(left, right, lanes):
    """One physical block: the F32 rounding of the exact dot of finite F16 operands."""
    wide_left, wide_right = left.astype(np.float64), right.astype(np.float64)
    estimate = wide_left @ wide_right
    absolute = np.abs(wide_left) @ np.abs(wide_right)
    # 2*K*eps bounds multiplication/addition, including non-FMA BLAS.
    gamma = (2*left.shape[-1]+4)*np.finfo(np.float64).eps
    upper = np.nextafter(absolute/(1-gamma), np.inf)
    error = np.nextafter(upper*gamma, np.inf)
    rounded = estimate.astype(np.float32)
    lower_bin = (rounded.astype(np.float64)+np.nextafter(rounded, np.float32(-np.inf)).astype(np.float64))*.5
    upper_bin = (rounded.astype(np.float64)+np.nextafter(rounded, np.float32(np.inf)).astype(np.float64))*.5
    lower = np.nextafter(estimate-error, -np.inf)
    higher = np.nextafter(estimate+error, np.inf)
    certified = (lower > lower_bin) & (higher < upper_bin)
    # A second proof avoids exact fallback at representable values/ties:
    # all possible partial sums are bounded integer multiples of 2**q.
    # If they fit 53 significant bits, every binary64 BLAS addition is exact.
    le = np.maximum(np.frexp(np.abs(wide_left))[1]-11, -24)
    re = np.maximum(np.frexp(np.abs(wide_right))[1]-11, -24)
    lq = np.where(wide_left != 0, le, 1024).min(axis=-1)
    rq = np.where(wide_right != 0, re, 1024).min(axis=-2)
    q = lq[..., :, None]+rq[..., None, :]
    exact_estimate = upper < np.ldexp(np.ones_like(upper), np.minimum(q+53, 1000))
    certified |= exact_estimate
    zero_products = absolute == 0
    rounded[zero_products] = np.float32(0)
    if left.shape[-1] == lanes and np.any(zero_products):
        for index in zip(*np.nonzero(zero_products)):
            prefix, row, col = index[:-2], index[-2], index[-1]
            negative = np.signbit(left[prefix+(row, slice(None))]) ^ np.signbit(right[prefix+(slice(None), col)])
            if negative.all():
                rounded[index] = np.float32(-0.)
    for index in zip(*np.nonzero(~certified & ~zero_products)):
        prefix, row, col = index[:-2], index[-2], index[-1]
        ls = left[prefix+(row, slice(None))].view(np.uint16)
        rs = right[prefix+(slice(None), col)].view(np.uint16)
        exact = sum(_units(x)*_units(y) for x, y in zip(ls, rs))
        rounded[index] = _round_integer(exact)
    return rounded


def balanced_sum(value, *, axis):
    """Adjacent-pair F32 reduction, odd term carried; positive-zero init once.

    This is the leading-axis source reduction contract, distinct from the
    last-axis vector/superlane reduction in profile_sum.
    """
    value = np.asarray(value)
    if (value.dtype != np.float32 or not -value.ndim <= axis < value.ndim or not value.shape[axis]):
        raise ValueError('balanced reduction requires a nonempty F32 axis')
    terms = list(np.moveaxis(value, axis, 0))
    while len(terms) > 1:
        terms = [terms[i]+terms[i+1] for i in range(0, len(terms)-1, 2)]+(terms[-1:] if len(terms)%2 else [])
    return terms[0]+np.float32(0)


def target_attention(query, key, value, mask, scaling, *, lanes=320):
    """Finite CPU attention under packed-KV block and balanced-PV contracts.

    Inputs use [batch,head,time,feature]. KV features are physically packed as
    [KV head,feature], so a logical head may span two vector-column blocks.
    Queries and probabilities stay F32: each enters the matrix unit as two F16
    parts (split_half), so a QK block is dot(hi) + dot(lo) * 2^-11 and a
    probability is hi + lo * 2^-11. Probability/value products are F32 products
    of that probability and the F16 value; their F32 reduction is an adjacent
    balanced tree, rather than a single exact MXM dot over time.
    """
    query, key, value = map(np.asarray, (query, key, value))
    if (any(x.ndim != 4 or x.dtype not in (np.dtype('float16'), np.dtype('float32')) for x in (query, key, value))
            or query.shape[0] != key.shape[0] or key.shape != value.shape
            or query.shape[-1] != key.shape[-1] or key.shape[1] < 1 or query.shape[1] % key.shape[1]):
        raise ValueError('reference attention requires compatible finite floating Q/K/V geometry')
    groups = query.shape[1]//key.shape[1]
    q, q_low = split_half(query)
    k, v = [x.astype(np.float16) for x in (key, value)]
    if not np.isfinite(v).all():
        raise ValueError('reference attention requires finite F16 value operands')
    scores = []
    for head in range(query.shape[1]):
        kv = head//groups
        product = half_matmul(q[:, head], k[:, kv].swapaxes(-2, -1), lanes,
                              column_offset=kv*key.shape[-1], low=q_low[:, head])
        scores.append(product)
    scores = np.stack(scores, axis=1)*np.float32(scaling)
    if mask is not None:
        scores = scores+np.asarray(mask, np.float32)
    exponent = np.exp((scores-scores.max(axis=-1, keepdims=True)).astype(np.float64)).astype(np.float32)
    denominator = profile_sum(exponent, lanes)[..., None]
    inverse = (1/np.sqrt((denominator*denominator).astype(np.float64))).astype(np.float32)
    probability = exponent*inverse
    p_high, p_low = split_half(probability)
    p = p_high.astype(np.float32)+p_low.astype(np.float32)*(np.float32(1)/SPLIT_SCALE)
    values = np.repeat(v.astype(np.float32), groups, axis=1)
    products = p[..., None]*values[:, :, None, :, :]
    return balanced_sum(products, axis=-2), probability


def profile_sum(value, lanes=320):
    """Last-axis F32 sum in vector-chunk, superlane, partial order."""
    value = np.asarray(value)
    if value.dtype != np.float32 or not value.shape[-1] or lanes % 16 or not 16 <= lanes <= 512:
        raise ValueError('profile reduction requires nonempty F32 axis and 16..512 lanes')
    padding = [(0, 0)]*(value.ndim-1)+[(0, (-value.shape[-1]) % lanes)]
    chunks = np.pad(value, padding).reshape(*value.shape[:-1], -1, lanes)
    folded = chunks[..., 0, :].copy()
    for i in range(1, chunks.shape[-2]):
        folded = folded+chunks[..., i, :]
    superlanes = folded.reshape(*value.shape[:-1], lanes//16, 16)
    partial = superlanes[..., 0].copy()
    for i in range(1, 16):
        partial = partial+superlanes[..., i]
    partial = np.pad(partial, [(0, 0)]*(partial.ndim-1)+[(0, (-partial.shape[-1]) % 16)])
    groups = partial.reshape(*value.shape[:-1], -1, 16)
    sums = groups[..., 0].copy()
    for i in range(1, 16):
        sums = sums+groups[..., i]
    result = sums[..., 0]
    for i in range(1, sums.shape[-1]):
        result = result+sums[..., i]
    return result+np.float32(0)
