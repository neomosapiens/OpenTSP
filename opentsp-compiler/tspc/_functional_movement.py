"""Bounded device movement phases for the functional graph compiler.

A tensor permutation is an index map, not a requirement to keep the expansion
of every output lane live in one native kernel. Each chunk gathers at most one
vector of exact source elements; graph edges carry the intermediate bytes.
"""
from math import prod


def concatenation_indices(shapes, axis, start, count):
    """Map output positions into the flattened, sequential operand storage."""
    if (not shapes or type(axis) is not int or not 0 <= axis < len(shapes[0]) or
            any(len(shape) != len(shapes[0]) or any(type(n) is not int or n < 1 for n in shape)
                for shape in shapes) or
            any(shape[i] != shapes[0][i] for shape in shapes for i in range(len(shape)) if i != axis) or
            type(start) is not int or type(count) is not int or start < 0 or count < 0 or
            start+count > sum(prod(shape) for shape in shapes)):
        raise ValueError('invalid static concatenation interval')
    inner = prod(shapes[0][axis+1:])
    widths = [shape[axis]*inner for shape in shapes]
    row_width = sum(widths)
    indices = []
    for position in range(start, start+count):
        row, column = divmod(position, row_width)
        offset = 0
        for shape, width in zip(shapes, widths, strict=True):
            if column < width:
                indices.append(offset+row*width+column)
                break
            column -= width
            offset += prod(shape)
    return indices


def _flat_join(values):
    from mlir import ir
    level = list(values)
    while len(level) > 1:
        joined = []
        for index in range(0, len(level), 2):
            if index+1 == len(level):
                joined.append(level[index])
                continue
            left, right = level[index:index+2]
            ty = ir.RankedTensorType(left.type)
            size = ty.shape[0]+ir.RankedTensorType(right.type).shape[0]
            joined.append(ir.Operation.create('stablehlo.concatenate', operands=[left, right],
                results=[ir.RankedTensorType.get([size], ty.element_type)],
                attributes={'dimension': ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 0)}).results[0])
        level = joined
    return level[0]


def _bounded_reindex(flat, total, lanes, index_map):
    from mlir import ir
    import numpy as np
    element = ir.RankedTensorType(flat.type).element_type
    chunks = []
    for start in range(0, total, lanes):
        count = min(lanes, total-start)
        indices = np.array(index_map(start, count), dtype=np.int64).reshape(count, 1)
        literal = ir.DenseElementsAttr.get(indices)
        index = ir.Operation.create('stablehlo.constant', results=[literal.type],
            attributes={'value': literal}).results[0]
        chunk = ir.Operation.create('stablehlo.gather', operands=[flat, index],
            results=[ir.RankedTensorType.get([count], element)], attributes={
                'dimension_numbers': ir.Attribute.parse('#stablehlo.gather<offset_dims = [], '
                    'collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>'),
                'slice_sizes': ir.DenseI64ArrayAttr.get([1]),
                'indices_are_sorted': ir.BoolAttr.get(False)})
        chunks.append(chunk.results[0])
    return _flat_join(chunks)


def tile_concatenations(block, lanes):
    """Keep row layouts out of concat kernels; reindex nonleading axes on device."""
    from mlir import ir
    for operation in list(block.operations):
        if operation.operation.name != 'stablehlo.concatenate':
            continue
        types = [ir.RankedTensorType(value.type) for value in operation.operands]
        if any(not ty.has_static_shape for ty in types):
            continue
        shapes = [list(ty.shape) for ty in types]
        axis = ir.IntegerAttr(operation.attributes['dimension']).value
        if len(shapes[0]) == 1 and len(shapes) <= 2:
            continue
        total = sum(prod(s) for s in shapes)
        if total == 0:
            continue
        nonempty_shapes = [s for s in shapes if prod(s) > 0]
        with ir.InsertionPoint(operation):
            flats = [ir.Operation.create('stablehlo.reshape', operands=[value],
                results=[ir.RankedTensorType.get([prod(shape)], ty.element_type)]).results[0]
                for value, shape, ty in zip(operation.operands, shapes, types, strict=True)]
            joined = _flat_join(flats)
            if prod(nonempty_shapes[0][:axis]) != 1:
                joined = _bounded_reindex(joined, total, lanes,
                    lambda start, count: concatenation_indices(nonempty_shapes, axis, start, count))
            result = ir.Operation.create('stablehlo.reshape', operands=[joined],
                results=[operation.results[0].type]).results[0]
        operation.results[0].replace_all_uses_with(result)
        operation.operation.erase()


def permutation_indices(shape, permutation, start, count):
    """Map a bounded output interval to row-major source indices, at compile time."""
    if (any(type(n) is not int or n < 1 for n in shape) or
            sorted(permutation) != list(range(len(shape))) or
            type(start) is not int or type(count) is not int or start < 0 or count < 0 or
            start+count > prod(shape)):
        raise ValueError('invalid static permutation interval')
    strides = [prod(shape[i+1:]) for i in range(len(shape))]
    output_shape = [shape[i] for i in permutation]
    indices = []
    for position in range(start, start+count):
        source = 0
        for axis in range(len(shape)-1, -1, -1):
            coordinate = position % output_shape[axis]
            position //= output_shape[axis]
            source += coordinate*strides[permutation[axis]]
        indices.append(source)
    return indices


def tile_permutations(block, lanes):
    from mlir import ir
    for operation in list(block.operations):
        if operation.operation.name != 'stablehlo.transpose':
            continue
        source_type = ir.RankedTensorType(operation.operands[0].type)
        if not source_type.has_static_shape:
            continue
        shape = list(source_type.shape)
        total = prod(shape)
        permutation = list(ir.DenseI64ArrayAttr(operation.attributes['permutation']))
        if total <= lanes or (str(source_type.element_type) == 'f32' and total <= 8*lanes) or permutation == list(range(len(shape))):
            continue
        element = source_type.element_type
        flat_type = ir.RankedTensorType.get([total], element)
        with ir.InsertionPoint(operation):
            flat = ir.Operation.create('stablehlo.reshape', operands=[operation.operands[0]],
                                       results=[flat_type]).results[0]
            joined = _bounded_reindex(flat, total, lanes,
                lambda start, count: permutation_indices(shape, permutation, start, count))
            result = ir.Operation.create('stablehlo.reshape', operands=[joined],
                                         results=[operation.results[0].type]).results[0]
        operation.results[0].replace_all_uses_with(result)
        operation.operation.erase()


def collapse_reshape_chains(block):
    """Compose row-major views before native layout assignment.

    Ordinary native canonicalization leaves these reshape chains intact.
    Compose the exact views explicitly before intermediate shapes acquire
    physical layouts; preserve a final result anchor for stage extraction.
    """
    from mlir import ir
    operations = list(block.operations)
    for operation in operations:
        for region in operation.regions:
            for nested in region.blocks:
                collapse_reshape_chains(nested)
        if operation.operation.name != 'stablehlo.reshape':
            continue
        value = operation.operands[0]
        while not isinstance(value, ir.BlockArgument) and value.owner.operation.name == 'stablehlo.reshape':
            value = value.owner.operands[0]
        operation.operands[0] = value
        # Keep the last used view, including an identity view: stage extraction
        # needs an explicit result-producing anchor before native layout lowering.
    # Erase in reverse order: composed views no longer retain intermediate
    # logical layouts, even when the native tool treats unknown ops as effectful.
    for operation in reversed(operations):
        if operation.operation.name == 'stablehlo.reshape' and not list(operation.results[0].uses):
            operation.operation.erase()


def tile_integer_divisions(block, lanes):
    """Bound restoring division text to one vector, independent of row count."""
    from mlir import ir
    for operation in list(block.operations):
        if operation.operation.name != 'stablehlo.divide':
            continue
        original = operation.results[0].type
        ty = ir.RankedTensorType(original)
        if not ty.has_static_shape:
            continue
        if str(ty.element_type) != 'i32' or len(ty.shape) == 1 and ty.shape[0] <= lanes:
            continue
        count = prod(ty.shape)
        if count == 0:
            continue
        flat = ir.RankedTensorType.get([count], ty.element_type)
        with ir.InsertionPoint(operation):
            operands = [ir.Operation.create('stablehlo.reshape', operands=[operand],
                        results=[flat]).results[0] for operand in operation.operands]
            chunks = []
            for start in range(0, count, lanes):
                stop = min(start+lanes, count)
                chunk = ir.RankedTensorType.get([stop-start], ty.element_type)
                values = [ir.Operation.create('stablehlo.slice', operands=[arg], results=[chunk],
                          attributes={'start_indices': ir.DenseI64ArrayAttr.get([start]),
                                      'limit_indices': ir.DenseI64ArrayAttr.get([stop]),
                                      'strides': ir.DenseI64ArrayAttr.get([1])}).results[0] for arg in operands]
                chunks.append(ir.Operation.create('stablehlo.divide', operands=values, results=[chunk]).results[0])
            result = ir.Operation.create('stablehlo.reshape', operands=[_flat_join(chunks)],
                                         results=[original]).results[0]
        operation.results[0].replace_all_uses_with(result)
        operation.operation.erase()
