"""Source signature authority for the static ONNX importer."""
# Explicit attributes prevent accepting a spelling while discarding semantics.
_ATTRIBUTES = {
    'Identity': set(), 'Add': set(), 'Sub': set(), 'Mul': set(), 'Div': set(),
    'Neg': set(), 'Abs': set(), 'Exp': set(), 'Log': set(), 'Sqrt': set(),
    'Tanh': set(), 'Sigmoid': set(), 'Relu': set(), 'MatMul': set(),
    'Sum': set(), 'Max': set(), 'Min': set(),
    'Transpose': {'perm'}, 'Reshape': {'allowzero'}, 'Flatten': {'axis'},
    'Squeeze': {'axes'}, 'Unsqueeze': {'axes'}, 'Concat': {'axis'},
    'ReduceSum': {'axes', 'keepdims', 'noop_with_empty_axes'},
    'ReduceMean': {'axes', 'keepdims', 'noop_with_empty_axes'},
    'ReduceMax': {'axes', 'keepdims', 'noop_with_empty_axes'},
    'ReduceMin': {'axes', 'keepdims', 'noop_with_empty_axes'},
    'Shape': {'start', 'end'}, 'Constant': {'value', 'value_float', 'value_floats', 'value_int', 'value_ints'},
    'Softmax': {'axis'}, 'Gemm': {'alpha', 'beta', 'transA', 'transB'},
    'Gather': {'axis'}, 'Where': set(), 'Expand': set(), 'Cast': {'to', 'saturate'},
    'Slice': {'starts', 'ends', 'axes', 'steps'}, 'Pad': {'mode', 'pads', 'value'},
    'Equal': set(), 'Less': set(), 'LessOrEqual': set(), 'Greater': set(), 'GreaterOrEqual': set(),
    'Conv': {'auto_pad', 'dilations', 'group', 'kernel_shape', 'pads', 'strides'},
    'MaxPool': {'auto_pad', 'ceil_mode', 'dilations', 'kernel_shape', 'pads', 'storage_order', 'strides'},
    'AveragePool': {'auto_pad', 'ceil_mode', 'count_include_pad', 'dilations', 'kernel_shape', 'pads', 'strides'},
    'CastLike': {'saturate'}, 'Reciprocal': set(), 'Pow': set(), 'Size': set(),
    'ConstantOfShape': {'value'}, 'Range': set(), 'Ceil': set(),
}

EXTENSIONS = {
    'Sin': set(), 'Cos': set(), 'Erf': set(), 'Split': {'axis', 'num_outputs'},
    'ArgMax': {'axis', 'keepdims', 'select_last_index'}, 'TopK': {'axis', 'largest', 'sorted'},
    'GatherElements': {'axis'}, 'ScatterElements': {'axis', 'reduction'},
    'CumSum': {'exclusive', 'reverse'}, 'Einsum': {'equation'},
    'QuantizeLinear': {'axis'}, 'DequantizeLinear': {'axis'},
    'Resize': {'mode', 'coordinate_transformation_mode', 'nearest_mode'},
    'ConvTranspose': {'strides', 'dilations', 'pads', 'group'},
    'GlobalAveragePool': set(), 'BatchNormalization': {'epsilon', 'momentum', 'training_mode'},
}
ATTRIBUTES = {**_ATTRIBUTES, **EXTENSIONS}
FIXED = {
    'Pow': [1], 'Reshape': [1], 'Expand': [1], 'Squeeze': [1], 'Unsqueeze': [1],
    'ReduceSum': [1], 'ReduceMean': [1], 'ReduceMax': [1], 'ReduceMin': [1],
    'Slice': [1, 2, 3, 4], 'Pad': [1, 3], 'ConstantOfShape': [0], 'Range': [0, 1, 2],
    'Ceil': [0], 'TopK': [1], 'CumSum': [1], 'Split': [1], 'Resize': [2],
    'QuantizeLinear': [1, 2], 'DequantizeLinear': [1, 2],
    'GatherElements': [1], 'ScatterElements': [1],
}


def validate_operands(node, constants, version):
    for slot in FIXED.get(node.op_type, ()):
        if slot < len(node.input) and node.input[slot] and node.input[slot] not in constants:
            raise ValueError(f'{node.op_type} operand {slot} must be compile-time constant')
    if node.op_type in EXTENSIONS:
        if version < 18:
            raise ValueError(f'{node.op_type} decomposition requires opset >= 18')
        if node.op_type in ('QuantizeLinear', 'DequantizeLinear') and len(node.input) != 3:
            raise ValueError('an explicit signed zero point is required')
        if node.op_type == 'Resize' and (len(node.input) != 3 or not node.input[2]):
            raise ValueError('Resize requires constant scales')


def signatures(opset=18):
    """Join source parameter roles to implemented constraints for a specific opset."""
    from onnx import defs
    integer = set('Identity Add Sub Mul Div Neg Abs Relu MatMul Sum Max Min Transpose Reshape Flatten '
                  'Squeeze Unsqueeze Concat ReduceSum ReduceMean ReduceMax ReduceMin Gather Where Expand '
                  'Cast Slice Pad Equal Less LessOrEqual Greater GreaterOrEqual CastLike Pow'.split())
    half = set(_ATTRIBUTES)-set('Conv MaxPool AveragePool Shape Constant Size ConstantOfShape Range Ceil'.split())
    def ports(items):
        return [{'name': p.name, 'slot': i, 'presence': p.option.name, 'schema_type': p.type_str}
                for i, p in enumerate(items)]
    rows = {}
    for name in sorted(ATTRIBUTES):
        schema = defs.get_schema(name, opset)
        types = ['f32'] + (['f16'] if name in half else []) + (['i32'] if name in integer else [])
        if name in ('Cast', 'CastLike'):
            types.extend(['i8', 'i1'])
        if name == 'DequantizeLinear':
            types = ['i8']
        rows[name] = dict(inputs=ports(schema.inputs), outputs=ports(schema.outputs),
                          attributes=sorted(ATTRIBUTES[name] & set(schema.attributes)),
                          fixed_inputs=FIXED.get(name, []), data_examples=types,
                          since=schema.since_version, route='decomposition' if name in EXTENSIONS else 'primitive')
    return {'version': 1, 'domain': 'ai.onnx', 'opset': opset, 'operators': rows}
