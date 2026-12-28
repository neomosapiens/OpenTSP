"""Independent static intake cases retained from the December readiness recheck."""

import numpy as np
import onnx
from onnx import helper as H, numpy_helper as NH, TensorProto as T
from onnx.reference import ReferenceEvaluator


def cases():
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    image = x.reshape(1, 1, 2, 3)
    idx = np.array([[0, 1], [2, 0]], np.int32)
    for op in ('Relu', 'Softmax', 'Erf', 'Clip', 'Sin', 'Cos', 'ArgMax', 'CumSum'):
        extra = {'axis': np.array(1, np.int32)} if op == 'CumSum' else {}
        yield op, x, [H.make_node(op, ['x', *extra], ['out'])], extra
    yield 'Split', x, [H.make_node('Split', ['x'], ['a', 'b'], axis=0, num_outputs=2),
                        H.make_node('Sub', ['a', 'b'], ['out'])], {}
    yield 'TopK', x, [H.make_node('TopK', ['x', 'k'], ['out', 'indices'])], {'k': np.array([2], np.int64)}
    yield 'GatherElements', x, [H.make_node('GatherElements', ['x', 'idx'], ['out'], axis=1)], {'idx': idx}
    yield 'ScatterElements', x, [H.make_node('ScatterElements', ['x', 'idx', 'u'], ['out'], axis=1)], {
        'idx': idx, 'u': np.ones(idx.shape, np.float32)}
    yield 'Einsum', x, [H.make_node('Einsum', ['x', 'x'], ['out'], equation='ij,kj->ik')], {}
    yield 'QDQ', x, [H.make_node('QuantizeLinear', ['x', 's', 'z'], ['q']),
                     H.make_node('DequantizeLinear', ['q', 's', 'z'], ['out'])], {
        's': np.array(0.25, np.float32), 'z': np.array(0, np.int8)}
    yield 'GlobalAveragePool', image, [H.make_node('GlobalAveragePool', ['x'], ['out'])], {}
    yield 'Resize', image, [H.make_node('Resize', ['x', '', 'scales'], ['out'])], {
        'scales': np.array([1, 1, 2, 2], np.float32)}
    yield 'ConvTranspose', image, [H.make_node('ConvTranspose', ['x', 'w'], ['out'])], {
        'w': np.ones((1, 1, 2, 2), np.float32)}
    yield 'BatchNormalization', image, [H.make_node('BatchNormalization',
        ['x', 'scale', 'b', 'mean', 'var'], ['out'])], {
        name: np.ones((1,), np.float32) for name in ('scale', 'b', 'mean', 'var')}


def models():
    for name, x, nodes, init in cases():
        outputs = ['out', 'indices'] if name == 'TopK' else ['out']
        model = H.make_model(H.make_graph(nodes, name, [H.make_tensor_value_info('x', T.FLOAT, x.shape)],
            [H.make_empty_tensor_value_info(k) for k in outputs], [NH.from_array(v, k) for k, v in init.items()]),
            opset_imports=[H.make_opsetid('', 18)])
        if name == 'QDQ':
            x = np.array([[-70, -.375, -.125], [.125, .375, 70]], np.float32)
            expected = [np.clip(np.rint(x/init['s']), -128, 127).astype(np.int8).astype(np.float32)*init['s']]
        elif name == 'TopK':
            x = np.array([[3, 3, -5], [1, 2, 2]], np.float32)
            expected = [np.array([[3, 3], [2, 2]], np.float32), np.array([[0, 1], [1, 2]], np.int64)]
        else:
            expected = ReferenceEvaluator(model).run(None, {'x': x})
        for k, y, info in zip(outputs, expected, model.graph.output, strict=True):
            info.CopyFrom(H.make_tensor_value_info(k, H.np_dtype_to_tensor_dtype(y.dtype), y.shape))
        onnx.checker.check_model(model, full_check=True)
        yield name, model, {'x': x}, dict(zip(outputs, expected))
