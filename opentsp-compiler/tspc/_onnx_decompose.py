"""Static ONNX decompositions shared by whole-program and outlined lowering."""
from math import prod
import numpy as np

from tspc.frontend import fl, t


def _concat(e, parts, axis):
    if len(parts) == 1:
        return parts[0]
    shape, dtype = e.b.shape(e.b.ty(parts[0]))
    shape[axis] = sum(e.shape(x)[axis] for x in parts)
    return e.b.emit(f'stablehlo.concatenate {", ".join(parts)}, dim = {axis} : '
                    f'({", ".join(map(e.b.ty, parts))}) -> {t(shape, dtype)}', t(shape, dtype))


def _slices(e, x, axis, widths):
    shape = e.shape(x)
    start, end = [0]*len(shape), shape.copy()
    if any(w <= 0 for w in widths) or sum(widths) != shape[axis]:
        raise ValueError('split requires a positive partition')
    for width in widths:
        end[axis] = start[axis]+width
        yield e.b.slice(x, start, end)
        start[axis] += width


def _compare(b, direction, x, y):
    if hasattr(b, "compare"):
        return b.compare(direction, x, y)
    shape, dtype = b.shape(b.ty(x))
    domain = 'FLOAT' if dtype.startswith('f') else 'SIGNED'
    typ = t(shape, 'i1')
    return b.emit(f'stablehlo.compare {direction}, {x}, {y}, {domain} : ({b.ty(x)}, {b.ty(y)}) -> {typ}', typ)


def _rank(e, x, axis, k, largest, last):
    """Stable insertion into a bounded ordered prefix. No sentinel values."""
    b = e.b
    n = e.shape(x)[axis]
    if not 1 <= k <= n < 2**31:
        raise ValueError('invalid index range')
    direction = ('GT' if largest else 'LT') if not last else ('GE' if largest else 'LE')
    prefix = []
    for index, incoming in enumerate(_slices(e, x, axis, [1]*n)):
        value = incoming
        pos = b.splat(str(index), e.shape(value), 'i32')
        for j, (prev, old_pos) in enumerate(prefix):
            # Compare the new candidate with the original ordered prefix.
            # Once it wins, shift the entire suffix by one. Comparing a
            # displaced entry again would move it behind its own ties.
            better = _compare(b, direction, incoming, prev)
            prefix[j] = b.select(better, value, prev), b.select(better, pos, old_pos)
            value, pos = b.select(better, prev, value), b.select(better, old_pos, pos)
        if len(prefix) < k:
            prefix.append((value, pos))
    return tuple(_concat(e, list(group), axis) for group in zip(*prefix))


def _take(e, x, indices):
    flat = e.b.reshape(x, [prod(e.shape(x))])
    return e.static_gather(flat, np.asarray(indices, np.int64), 0)


def _elements(e, op, args, indices, axis, reduction):
    shape = e.shape(args[0])
    if (indices.ndim != len(shape) or any(v > shape[i] for i, v in enumerate(indices.shape) if i != axis)
            or (indices < -shape[axis]).any() or (indices >= shape[axis]).any()):
        raise ValueError('invalid static element indices')
    coords = list(np.indices(indices.shape))
    coords[axis] = indices % shape[axis]
    ids = np.ravel_multi_index(tuple(coords), shape)
    if op == 'GatherElements':
        return _take(e, args[0], ids)
    if reduction != b'none' or np.unique(ids).size != ids.size:
        raise ValueError('ScatterElements requires distinct destinations and reduction=none')
    if e.shape(args[2]) != list(indices.shape):
        raise ValueError('updates and indices must have equal shape')
    count = prod(shape)
    mapping = np.arange(count)
    mapping[ids] = count+np.arange(ids.size).reshape(ids.shape)
    joined = _concat(e, [e.b.reshape(args[0], [count]), e.b.reshape(args[2], [ids.size])], 0)
    return _take(e, joined, mapping.reshape(shape))


def _einsum(e, args, equation):
    inputs, output = equation.decode().replace(' ', '').split('->')
    left, right = inputs.split(',')
    if len(args) != 2 or any(len(set(s)) != len(s) or '.' in s for s in (left, right, output)):
        raise ValueError('Einsum requires two explicit non-diagonal terms')
    dims = {}
    for term, x in zip((left, right), args):
        for label, size in zip(term, e.shape(x), strict=True):
            if dims.setdefault(label, size) != size:
                raise ValueError('Einsum dimension mismatch')
    shared = set(left) & set(right)
    batch = [c for c in output if c in shared]
    contract = [c for c in left if c in shared and c not in output]
    order = batch+[c for c in left+right if c not in shared]
    if set(order) != set(output):
        raise ValueError('Einsum requires paired reduction dimensions')
    result = e.b.dot(*args, [dims[c] for c in order], *[[s.index(c) for c in group]
                     for group in (contract, batch) for s in (left, right)])
    return e.transpose(result, [order.index(c) for c in output]) if list(output) != order else result


def _math(b, op, x):
    """F32 approximations. Reduce angles to [-pi/2,pi/2] before Taylor evaluation."""
    from math import factorial
    c = lambda v: b.scalar_as(fl(v), x)
    mul = lambda a, d: b.ew('multiply', a, d)
    add = lambda a, d: b.ew('add', a, d)
    sub = lambda a, d: b.ew('subtract', a, d)
    def polynomial(z, coefficients):
        y = c(coefficients[-1])
        for a in coefficients[-2::-1]:
            y = add(c(a), mul(z, y))
        return y
    if op == 'Erf':
        # Abramowitz and Stegun 7.1.26, with the odd extension at zero.
        u = b.ew('abs', x)
        z = b.ew('divide', c(1), add(c(1), mul(c(.3275911), u)))
        p = polynomial(z, [0, .254829592, -.284496736, 1.421413741, -1.453152027, 1.061405429])
        y = sub(c(1), mul(p, b.ew('exponential', b.ew('negate', mul(u, u)))))
        signed = b.select(_compare(b, 'LT', x, c(0)), b.ew('negate', y), y)
        return b.select(_compare(b, 'EQ', x, c(0)), x, signed)
    q = mul(x, c(1/np.pi))
    rounded = add(q, b.select(_compare(b, 'LT', q, c(0)), c(-.5), c(.5)))
    n = b.convert(rounded, 'i32')
    nf = b.convert(n, 'f32')
    # Split pi keeps the leading product exact for moderate angles.
    y = sub(sub(x, mul(nf, c(3.140625))), mul(nf, c(np.pi-3.140625)))
    odd = op == 'Sin'
    p = polynomial(mul(y, y), [(-1)**i/factorial(2*i+int(odd)) for i in range(8)])
    if odd:
        p = mul(y, p)
    half = b.convert(mul(nf, c(.5)), 'i32')
    even = _compare(b, 'EQ', n, add(half, half))
    return b.select(even, p, b.ew('negate', p))


def _quantize(e, node, attrs):
    b = e.b
    x, scale, zero = node.input
    data = e.values[x]
    s, z = e.constants[scale], e.constants[zero]
    if z.dtype != np.int8 or s.dtype != np.float32 or z.shape != s.shape or not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError('requires positive F32 scales and signed I8 zero points')
    if s.ndim:
        shape = [1]*len(e.shape(data))
        axis = e.axis(attrs.get('axis', 1), len(shape))
        if s.ndim != 1 or len(s) != e.shape(data)[axis]:
            raise ValueError('quantization channel extent mismatch')
        shape[axis] = len(s)
        s, z = s.reshape(shape), z.reshape(shape)
    scale = e.literal(None, s)
    zero = e.literal(None, z.astype(np.float32))
    if node.op_type == 'DequantizeLinear':
        return e.binary('multiply', e.binary('subtract', b.convert(data, 'f32'), zero), scale)
    if b.shape(b.ty(data))[1] != 'f32':
        raise ValueError('QuantizeLinear requires F32 input data')
    # A reciprocal approximation alone can move an exact half across the
    # integer rounding boundary. Normalize both operands by the same power
    # of two, then classify the residual against half a source F32 ULP.
    # Two scale factors also cover the full subnormal exponent range.
    mantissa, exp = np.frexp(s)
    shift = -exp
    first = np.clip(shift, -126, 127)
    def fixed(a):
        return e.literal(None, np.asarray(a, dtype=np.float32))
    absolute = b.ew('abs', data)
    for exponent in (first, shift-first):
        if np.any(exponent):
            absolute = e.binary('multiply', absolute, fixed(np.ldexp(np.ones_like(s), exponent)))
    c = lambda v: b.scalar_as(fl(v), absolute)
    # Even the largest signed zero point saturates before 256 scale units.
    value = b.ew('minimum', absolute, c(256))
    product = e.binary('multiply', value, fixed(1/mantissa))
    estimate = b.ew('minimum', product, c(256))
    whole = b.convert(b.convert(estimate, 'i32'), 'f32')
    midpoint = b.ew('add', whole, c(.5))

    # The midpoint has at most ten significant bits. Splitting the 24-bit
    # scale into 14 and 10 bits makes both products exact. Near a tie the
    # leading subtraction is exact by Sterbenz's lemma.
    high = np.trunc(mantissa*16384)/16384
    tail = mantissa-high
    residual = b.ew('subtract', value, e.binary('multiply', midpoint, fixed(high)))
    residual = b.ew('subtract', residual, e.binary('multiply', midpoint, fixed(tail)))
    half_ulp = c(2.**-25)
    for power in range(9):
        above = _compare(b, 'GE', midpoint, c(2**power))
        half_ulp = b.select(above, c(2.**(power-24)), half_ulp)
    tolerance = e.binary('multiply', half_ulp, fixed(mantissa))
    halves = b.convert(b.convert(b.ew('multiply', whole, c(.5)), 'i32'), 'f32')
    parity = b.ew('subtract', whole, b.ew('add', halves, halves))
    up = _compare(b, 'GT', residual, tolerance)
    down = _compare(b, 'LT', residual, b.ew('negate', tolerance))
    correction = b.select(up, c(1), b.select(down, c(0), parity))
    rounded = b.ew('add', whole, correction)
    signed = b.select(_compare(b, 'LT', data, c(0)), b.ew('negate', rounded), rounded)
    shifted = e.binary('add', signed, zero)
    saturated = b.ew('maximum', c(-128), b.ew('minimum', c(127), shifted))
    return b.convert(saturated, 'i8')


def decompose(e, node, attrs):
    op, b = node.op_type, e.b
    args = [e.values[n] for n in node.input if n]
    x = args[0]
    shape, dtype = b.shape(b.ty(x))
    if op in ('QuantizeLinear', 'DequantizeLinear'):
        return _quantize(e, node, attrs)
    if dtype != 'f32':
        raise ValueError('static decomposition requires F32 data')
    if op in ('Sin', 'Cos', 'Erf'):
        return _math(b, op, x)
    if op == 'Einsum':
        return _einsum(e, args, attrs['equation'])
    if op == 'GlobalAveragePool':
        if len(shape) < 3:
            raise ValueError('pool requires spatial dimensions')
        total = e.reduce(x, list(range(2, len(shape))), 'add', True)
        count = prod(shape[2:])
        if count == 0:
            return b.ew('divide', total, b.scalar_as('0.0', total))
        return b.ew('multiply', total, b.scalar_as(fl(1/count), total))
    if op == 'BatchNormalization':
        if attrs.get('training_mode', 0) or len(node.output) != 1:
            raise ValueError('BatchNormalization requires inference mode')
        scale, bias, mean, var = [b.reshape(v, [1, shape[1]]+[1]*(len(shape)-2)) for v in args[1:]]
        std = b.ew('sqrt', b.ew('add', var, b.scalar_as(fl(attrs.get('epsilon', 1e-5)), var)))
        return e.binary('add', e.binary('multiply', e.binary('divide', e.binary('subtract', x, mean), std), scale), bias)
    if op == 'Resize':
        if (attrs.get('mode', b'nearest') != b'nearest' or attrs.get('coordinate_transformation_mode', b'half_pixel')
                != b'half_pixel' or attrs.get('nearest_mode', b'round_prefer_floor') != b'round_prefer_floor'):
            raise ValueError('Resize requires half_pixel nearest with round_prefer_floor')
        scales = e.constants[node.input[2]]
        ids = np.arange(prod(shape)).reshape(shape)
        for axis, (n, scale) in enumerate(zip(shape, scales, strict=True)):
            coords = (np.arange(int(n*float(scale)))+.5)/float(scale)-.5
            ids = ids.take(np.ceil(coords-.5).astype(int).clip(0, n-1), axis)
        return _take(e, x, ids)
    if op == 'ConvTranspose':
        kernel = e.shape(args[1])[2:]
        rank = len(kernel)
        pads = attrs.get('pads', [0]*(2*rank))
        if (attrs.get('group', 1) != 1 or attrs.get('strides', [1]*rank) != [1]*rank or
                attrs.get('dilations', [1]*rank) != [1]*rank):
            raise ValueError('ConvTranspose requires unit stride, dilation and group')
        w = e.transpose(args[1], [1, 0, *range(2, rank+2)])
        w = b.emit(f'stablehlo.reverse {w}, dims = {list(range(2, rank+2))} : {b.ty(w)}', b.ty(w))
        return e.window('Conv', [x, w, *args[2:]], {'pads': [k-1-p for k, p in zip(kernel*2, pads, strict=True)]})
    axis = e.axis(attrs.get('axis', -1 if op == 'TopK' else 0), len(shape))
    if op in ('ArgMax', 'TopK'):
        k = int(e.constants[node.input[1]].item()) if op == 'TopK' else 1
        values, indices = _rank(e, x, axis, k, attrs.get('largest', 1), attrs.get('select_last_index', 0))
        if op == 'TopK':
            return values, indices
        return indices if attrs.get('keepdims', 1) else b.reshape(indices, shape[:axis]+shape[axis+1:])
    if op in ('GatherElements', 'ScatterElements'):
        return _elements(e, op, args, e.constants[node.input[1]], axis, attrs.get('reduction', b'none'))
    if op == 'Split':
        n = attrs.get('num_outputs', len(node.output))
        width = (shape[axis]+n-1)//n
        widths = (e.constants[node.input[1]].tolist() if len(args) > 1 else
                  [width]*(n-1)+[shape[axis]-(n-1)*width])
        return tuple(_slices(e, x, axis, widths))
    if op == 'CumSum':
        axis = e.axis(int(e.constants[node.input[1]].item()), len(shape))
        parts = list(_slices(e, x, axis, [1]*shape[axis]))
        if attrs.get('reverse', 0):
            parts.reverse()
        total, result = b.scalar_as('0.0', parts[0]), []
        for part in parts:
            previous = total
            total = b.ew('add', total, part)
            result.append(previous if attrs.get('exclusive', 0) else total)
        if attrs.get('reverse', 0):
            result.reverse()
        return _concat(e, result, axis)
    raise ValueError(f'unknown decomposition {op}')
