"""Static ATen window/movement import, separate from serving decompositions."""
import math
import operator

from tspc.frontend import B, fl, t


def _parameter(node, name, default):
    arguments = node.target._schema.arguments
    index = next((i for i, item in enumerate(arguments) if item.name == name), None)
    return node.args[index] if index is not None and index < len(node.args) else node.kwargs.get(name, default)


def _geometry(value, rank, default):
    if value is None or value == [] or value == ():
        return [default] * rank
    values = [value] * rank if isinstance(value, int) else list(value)
    if len(values) == 1:
        values *= rank
    if len(values) != rank or any(type(item) is not int for item in values):
        raise NotImplementedError('tspc.fx: window geometry requires static integer dimensions')
    return values


def emit_window(emitter, node):
    """Return NotImplemented for unrelated nodes; reject unsupported window policy."""
    target = str(node.target)
    convolution = target == 'aten.convolution.default'
    pooling = target in ('aten.avg_pool2d.default', 'aten.avg_pool3d.default',
                         'aten.max_pool2d.default', 'aten.max_pool3d.default',
                         'aten.max_pool2d_with_indices.default', 'aten.max_pool3d_with_indices.default')
    if target not in ('aten.constant_pad_nd.default', 'aten.flip.default') and not convolution and not pooling:
        return NotImplemented
    b = emitter.b
    x = emitter.val(node.args[0])
    shape, dtype = B.shape(b.ty(x))
    if dtype != 'f32':
        raise NotImplementedError('tspc.fx: static windows and movement currently require f32 source inputs')
    if target == 'aten.flip.default':
        dimensions = [int(d) % len(shape) for d in node.args[1]]
        return b.emit(f'stablehlo.reverse {x}, dims = {dimensions} : {b.ty(x)}', b.ty(x))
    if target == 'aten.constant_pad_nd.default':
        padding = list(node.args[1])
        if len(padding) % 2 or len(padding) > 2 * len(shape):
            raise NotImplementedError('tspc.fx: invalid constant padding rank')
        low, high = [0] * len(shape), [0] * len(shape)
        for i in range(len(padding) // 2):
            low[-1-i], high[-1-i] = padding[2*i:2*i+2]
        value = _parameter(node, 'value', 0.)
        literal = ('0x7FC00000' if math.isnan(value) else
                   ('0x7F800000' if value > 0 else '0xFF800000') if math.isinf(value) else fl(value))
        scalar = b.const(literal, 'f32')
        out = t(list(emitter.meta(node).shape), 'f32')
        return b.emit(f'stablehlo.pad {x}, {scalar}, low = {low}, high = {high}, '
                      f'interior = {[0]*len(shape)} : ({b.ty(x)}, tensor<f32>) -> {out}', out)
    if convolution:
        rank = len(shape) - 2
        if rank not in (1, 2, 3):
            raise NotImplementedError('tspc.fx: windows require one through three spatial dimensions')
        if _parameter(node, 'transposed', False):
            raise NotImplementedError('tspc.fx: transposed convolution requires separate legalization')
        if any(_geometry(_parameter(node, 'output_padding', []), rank, 0)):
            raise NotImplementedError('tspc.fx: ordinary convolution cannot have output_padding')
        w = emitter.val(node.args[1])
        if B.shape(b.ty(w))[1] != 'f32':
            raise NotImplementedError('tspc.fx: convolution requires f32 source weights')
        stride = _geometry(_parameter(node, 'stride', []), rank, 1)
        padding = _geometry(_parameter(node, 'padding', []), rank, 0)
        dilation = _geometry(_parameter(node, 'dilation', []), rank, 1)
        groups = _parameter(node, 'groups', 1)
        out = t(list(emitter.meta(node).shape), 'f32')
        spatial = ', '.join(map(str, range(rank)))
        value = b.emit(f'stablehlo.convolution({x}, {w}) '
            f'dim_numbers = [b, f, {spatial}]x[o, i, {spatial}]->[b, f, {spatial}], '
            f'window = {{stride = {stride}, pad = {[[p,p] for p in padding]}, rhs_dilate = {dilation}}} '
            f'{{feature_group_count = {groups} : i64, batch_group_count = 1 : i64}} '
            f': ({b.ty(x)}, {b.ty(w)}) -> {out}', out)
        bias = _parameter(node, 'bias', None)
        if bias is not None:
            bias = emitter.convert_to(emitter.val(bias), 'f32')
            value = b.ew('add', value, b.bcast(bias, B.shape(out)[0], [1]))
        return value
    rank = 2 if '2d' in target else 3
    lead = len(shape) - rank
    if lead not in (1, 2):
        raise NotImplementedError('tspc.fx: pooling requires batched [N, C, ...] or unbatched [C, ...] inputs')
    if _parameter(node, 'ceil_mode', False):
        raise NotImplementedError('tspc.fx: pool ceil_mode requires separate edge-window legalization')
    indices = '_with_indices' in target
    if indices and any(user.target is not operator.getitem or user.args[1] != 0 for user in node.users):
        raise NotImplementedError('tspc.fx: pool index outputs require a typed index-result ABI')
    metadata = emitter.meta(node)[0] if indices else emitter.meta(node)
    out_shape, out = list(metadata.shape), t(list(metadata.shape), 'f32')
    kernel = _geometry(_parameter(node, 'kernel_size', []), rank, 1)
    stride_arg = _parameter(node, 'stride', [])
    stride = list(kernel) if stride_arg is None or stride_arg == [] or stride_arg == () else _geometry(stride_arg, rank, 1)
    padding = _geometry(_parameter(node, 'padding', []), rank, 0)
    dilation = _geometry(_parameter(node, 'dilation', []), rank, 1)
    average = target.startswith('aten.avg_')
    initial = b.const('0.0' if average else '0xFF800000', 'f32')
    window = [1] * lead + kernel
    padded = [[0, 0]] * lead + [[p, p] for p in padding]
    array = lambda values: 'array<i64: '+', '.join(map(str, values))+'>'
    combiner = 'add' if average else 'maximum'
    value = b.emit(f'"stablehlo.reduce_window"({x}, {initial}) ({{\n'
        f'      ^bb0(%left: tensor<f32>, %right: tensor<f32>):\n'
        f'        %combined = stablehlo.{combiner} %left, %right : tensor<f32>\n'
        f'        stablehlo.return %combined : tensor<f32>\n'
        f'    }}) {{window_dimensions = {array(window)}, window_strides = {array([1]*lead + stride)}, '
        f'window_dilations = {array([1]*lead + dilation)}, padding = dense<{padded}> : tensor<{len(shape)}x2xi64>}} '
        f': ({b.ty(x)}, tensor<f32>) -> {out}', out)
    if average:
        override = _parameter(node, 'divisor_override', None)
        if override is not None or _parameter(node, 'count_include_pad', True):
            denominator = emitter.scalar_like(override if override is not None else math.prod(kernel), out)
        else:
            denominator = emitter.scalar_like(1., out)
            for d, (size, count, step, pad, width) in enumerate(zip(shape[lead:], out_shape[lead:], stride, padding, kernel)):
                counts = [float(max(0, min(size, i*step-pad+width)-max(0, i*step-pad))) for i in range(count)]
                if any(n == 0 for n in counts):
                    raise NotImplementedError('tspc.fx: average pool has an empty source window')
                typ = t([count], 'f32')
                valid = b.emit(f'stablehlo.constant dense<{counts}> : {typ}', typ)
                denominator = b.ew('multiply', denominator, b.bcast(valid, out_shape, [d+lead]))
        value = b.ew('divide', value, denominator)
    return (value, None) if indices else value
