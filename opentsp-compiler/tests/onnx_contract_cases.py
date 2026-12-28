"""Independent ONNX fixtures: one semantic instance for every declared importer op.

Shape's I64 result is consumed as metadata and cast for the public I32 ABI.
This corpus does not qualify arbitrary I64 tensor I/O or every legal attribute.
"""
from dataclasses import dataclass
import numpy as np
from onnx import helper as H, numpy_helper as NH, TensorProto as T
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun


class Exp(OpRun):
    def _run(self, x):
        return (np.exp(x.astype(np.float64) if x.dtype == np.float16 else x).astype(x.dtype),)


class Log(OpRun):
    def _run(self, x):
        return (np.log(x.astype(np.float64) if x.dtype == np.float16 else x).astype(x.dtype),)


class Tanh(OpRun):
    def _run(self, x):
        return (np.tanh(x.astype(np.float64) if x.dtype == np.float16 else x).astype(x.dtype),)


def source_reference(model, feeds):
    # NumPy 2.3.5's half fast paths can differ from correctly rounded source
    # results by an ULP. Bind the oracle's arithmetic width explicitly; do not
    # loosen the device comparison to accommodate a host reference discrepancy.
    return ReferenceEvaluator(model, new_ops=[Exp, Log, Tanh]).run(None, feeds)


OPERATORS = (
    'Identity', 'Add', 'Sub', 'Mul', 'Div', 'Neg', 'Abs', 'Exp', 'Log', 'Sqrt',
    'Tanh', 'Sigmoid', 'Relu', 'MatMul', 'Sum', 'Max', 'Min', 'Transpose',
    'Reshape', 'Flatten', 'Squeeze', 'Unsqueeze', 'Concat', 'ReduceSum',
    'ReduceMean', 'ReduceMax', 'ReduceMin', 'Shape', 'Constant', 'Softmax',
    'Gemm', 'Gather', 'Where', 'Expand', 'Cast', 'Slice', 'Pad', 'Equal',
    'Less', 'LessOrEqual', 'Greater', 'GreaterOrEqual', 'Conv', 'MaxPool', 'AveragePool',
    'CastLike', 'Reciprocal', 'Pow', 'Size', 'ConstantOfShape', 'Range', 'Ceil',
)
INTEGER_OPS = {'Identity', 'Add', 'Sub', 'Mul', 'Div', 'Neg', 'Abs', 'Relu', 'MatMul', 'Sum',
               'Max', 'Min', 'Transpose', 'Reshape', 'Flatten', 'Squeeze', 'Unsqueeze', 'Concat',
               'ReduceSum', 'ReduceMean', 'ReduceMax', 'ReduceMin', 'Gather', 'Where',
               'Expand', 'Cast', 'Slice', 'Pad', 'Equal', 'Less', 'LessOrEqual', 'Greater', 'GreaterOrEqual'}
INTEGER_OPS.update({'CastLike', 'Pow'})
HALF_OPS = set(OPERATORS)-{'Conv', 'MaxPool', 'AveragePool', 'Shape', 'Constant',
                         'Size', 'ConstantOfShape', 'Range', 'Ceil'}
_TYPES = {np.dtype('float32'): T.FLOAT, np.dtype('float16'): T.FLOAT16,
          np.dtype('int32'): T.INT32, np.dtype('int8'): T.INT8, np.dtype('bool'): T.BOOL}


@dataclass
class Case:
    identity: str
    op: str
    model: object
    feeds: dict
    expected: np.ndarray


def case(op, dtype=np.float32):
    dtype = np.dtype(dtype)
    x = (np.arange(6).reshape(2, 3)+1).astype(dtype)
    if dtype.kind == 'f': x = x/np.array(8, dtype=dtype)
    feeds, constants, nodes, attributes = {'x': x}, {}, [], {}
    args = ['x']
    if op in {'Add', 'Sub', 'Mul', 'Div', 'Equal', 'Less', 'LessOrEqual', 'Greater', 'GreaterOrEqual', 'Sum', 'Max', 'Min'}:
        feeds['other'] = np.full((1, 3), 2, dtype=dtype)
        args.append('other')
    elif op in {'MatMul', 'Gemm'}:
        feeds['other'] = (np.arange(12).reshape(3, 4)-3).astype(dtype)
        args.append('other')
        if op == 'Gemm':
            constants['bias'] = np.arange(4).astype(dtype)
            args.append('bias'); attributes.update(alpha=.5, beta=.25)
    elif op == 'Transpose': attributes['perm'] = [1, 0]
    elif op in {'Reshape', 'Expand'}:
        constants['shape'] = np.array([3, 2] if op == 'Reshape' else [2, 2, 3], np.int64)
        args.append('shape')
    elif op == 'Flatten': attributes['axis'] = 0
    elif op in {'Squeeze', 'Unsqueeze'}:
        if op == 'Squeeze': feeds['x'] = x.reshape(1, 2, 1, 3)
        constants['axes'] = np.array([0, 2], np.int64)
        args.append('axes')
    elif op == 'Concat':
        feeds['other'] = x[:, :1].copy()
        args.extend(['other', 'x']); attributes['axis'] = 1
    elif op.startswith('Reduce'):
        constants['axes'] = np.array([0, 1] if op == 'ReduceSum' else [1], np.int64)
        args.append('axes'); attributes['keepdims'] = 0
    elif op == 'Shape': attributes.update(start=0, end=2)
    elif op == 'Constant':
        feeds = {}; args = []; attributes['value'] = NH.from_array(np.array([[.25, -.5]], np.float32))
    elif op == 'Softmax': attributes['axis'] = 1
    elif op == 'Gather':
        feeds['indices'] = np.array([1, 0, -1], np.int32)
        args.append('indices'); attributes['axis'] = 0
    elif op == 'Where':
        feeds['condition'] = np.array([[True], [False]])
        feeds['other'] = np.full((1, 3), -2, dtype=dtype)
        args = ['condition', 'x', 'other']
    elif op == 'Cast': attributes['to'] = T.INT32 if dtype.kind == 'f' else T.FLOAT
    elif op == 'CastLike':
        feeds['like'] = np.array([1], np.int32 if dtype.kind == 'f' else np.float32)
        args.append('like')
    elif op == 'Pow':
        feeds['x'] = np.array([[1.013671875, 1.25, 1.3], [-1.013671875, .125, 2.015625]], dtype=dtype)
        nodes.append(H.make_node('Constant', [], ['exponent'], value=NH.from_array(np.array(3, dtype=dtype))))
        args.append('exponent')
    elif op == 'ConstantOfShape':
        feeds = {}; constants['shape'] = np.array([2, 3], np.int64); args = ['shape']
        attributes['value'] = NH.from_array(np.array([.25], np.float32))
    elif op == 'Range':
        feeds = {}; args = ['start', 'limit', 'delta']
        constants.update(start=np.array(0, np.int32), limit=np.array(5, np.int32), delta=np.array(2, np.int32))
    elif op == 'Ceil':
        feeds = {}; args = ['values']
        nodes.append(H.make_node('Constant', [], ['values'], value=NH.from_array(np.array([-1.3, .25, 2], np.float32))))
    elif op == 'Slice':
        for name, values in [('starts', [0, -1]), ('ends', [2, -4]), ('axes', [0, 1]), ('steps', [1, -1])]:
            constants[name] = np.array(values, np.int64); args.append(name)
    elif op == 'Pad':
        constants['pads'] = np.array([1, 0, 0, 1], np.int64)
        constants['fill'] = np.array(-2, dtype=dtype)
        args.extend(['pads', 'fill']); attributes['mode'] = 'constant'
    elif op == 'Conv':
        feeds['x'] = (np.arange(50, dtype=np.float32).reshape(1, 2, 5, 5)-12)/16
        constants['weight'] = (np.arange(36, dtype=np.float32).reshape(4, 1, 3, 3)-15)/32
        args.append('weight'); attributes.update(group=2, pads=[1, 1, 1, 1], strides=[2, 2])
    elif op in {'MaxPool', 'AveragePool'}:
        feeds['x'] = (np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)-7)/8
        attributes.update(kernel_shape=[2, 2], strides=[2, 2], ceil_mode=1)
        if op == 'AveragePool': attributes['count_include_pad'] = 0
    nodes.append(H.make_node(op, args, ['raw'], name=f'{op}/fixture', **attributes))
    # Every fixture composes with at least one ordinary downstream node. Numeric
    # results fan out and reconverge; predicates select distinct device tensors.
    if op in {'Equal', 'Less', 'LessOrEqual', 'Greater', 'GreaterOrEqual'}:
        # Equality must affect the observed result even when the compared
        # operands coincide. Use independent, distinguishable branch values.
        feeds['other'] = np.array([[x[0, 0], x[1, 1], x[0, 2]]], dtype=dtype)
        feeds['yes'] = np.full(x.shape, 7, dtype=dtype)
        feeds['no'] = np.full(x.shape, -3, dtype=dtype)
        nodes.append(H.make_node('Where', ['raw', 'yes', 'no'], ['out']))
    elif op in ('Shape', 'Size'):
        nodes.append(H.make_node('Cast', ['raw'], ['out'], to=T.INT32))
    else:
        nodes.extend([H.make_node('Identity', ['raw'], ['branch']), H.make_node('Add', ['raw', 'branch'], ['out'])])
    initializers = [NH.from_array(value, name) for name, value in constants.items()]
    inputs = [H.make_tensor_value_info(name, _TYPES[value.dtype], value.shape) for name, value in feeds.items()]
    graph = H.make_graph(nodes, f'contract_{op}_{dtype.name}', inputs,
                         [H.make_empty_tensor_value_info('out')], initializers)
    model = H.make_model(graph, opset_imports=[H.make_opsetid('', 18)])
    expected = source_reference(model, feeds)[0]
    output = H.make_tensor_value_info('out', _TYPES[expected.dtype], expected.shape)
    model.graph.output[0].CopyFrom(output)
    return Case(f'{op}/{dtype.name}', op, model, feeds, expected)


def cast_pairs():
    dtypes = [np.dtype(x) for x in (np.bool_, np.int8, np.int32, np.float16, np.float32)]
    for op in ('Cast', 'CastLike'):
        for source in dtypes:
            for target in dtypes:
                values = ([-2**31, -16777217, -1, 0, 16777217, 2**31-1] if source == np.int32 else
                          [-128, -127, -1, 0, 1, 127] if source == np.int8 else
                          [-2.75, -1.25, -.5, .5, 1.25, 2.75])
                feeds = {'x': np.array(values, dtype=source).reshape(2, 3)}
                attributes, args = ({'to': _TYPES[target]}, ['x'])
                if op == 'CastLike':
                    feeds['like'] = np.ones((1,), dtype=target)
                    attributes, args = {}, ['x', 'like']
                model = H.make_model(H.make_graph([H.make_node(op, args, ['value'], **attributes),
                    H.make_node('Identity', ['value'], ['out'])], 'cast_type_closure',
                    [H.make_tensor_value_info(n, _TYPES[v.dtype], v.shape) for n, v in feeds.items()],
                    [H.make_tensor_value_info('out', _TYPES[target], [2, 3])]),
                    opset_imports=[H.make_opsetid('', 18)])
                with np.errstate(over='ignore', invalid='ignore'):
                    expected = source_reference(model, feeds)[0]
                yield Case(f'{op}/{source.name}_to_{target.name}', op, model, feeds, expected)


def corpus():
    for op in OPERATORS:
        yield case(op)
        if op in INTEGER_OPS: yield case(op, np.int32)
        if op in HALF_OPS: yield case(op, np.float16)
    yield from cast_pairs()
