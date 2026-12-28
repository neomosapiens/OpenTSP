"""Deterministic compatible DAG generation, independent of compiler lowering.

The finite campaign supplements operator signature qualification. It is not a
claim that randomized tests prove every possible graph or numerical value.
"""
from dataclasses import dataclass

import numpy as np
from onnx import helper as H, numpy_helper as NH, TensorProto as T
from onnx.reference import ReferenceEvaluator


@dataclass
class GeneratedDag:
    identity: str
    model: object
    feeds: dict
    expected: dict


SHAPES = ((1, 1), (2, 33), (3, 321))
DTYPES = (np.float32, np.float16, np.int32)
SEEDS = (193, 947)


def generate(shape, dtype, seed):
    dtype = np.dtype(dtype)
    element = {np.dtype('float32'): T.FLOAT, np.dtype('float16'): T.FLOAT16, np.dtype('int32'): T.INT32}[dtype]
    rng = np.random.default_rng(seed)
    rows, width = shape
    def data(size):
        values = rng.integers(-3, 4, size=size).astype(dtype)
        return values/np.array(4, dtype) if dtype.kind == 'f' else values
    feeds = {'input/x:0': data(shape), 'input/bias:0': data((1, width)),
             'indices:0': np.array([-1, 0, -1], np.int32)}
    initializers = [NH.from_array(data((1, width)), 'shared/weight'),
                    NH.from_array(np.array([0], np.int64), 'zero/metadata'),
                    NH.from_array(np.array([1], np.int64), 'axis/last')]
    nodes = []
    values = ['input/x:0']
    # Every choice is shape-compatible, and both runtime and resident leaves are
    # reused. Seeds change topology as well as data; values fan out and rejoin.
    for index in range(12):
        left = values[int(rng.integers(len(values)))]
        right = (values[int(rng.integers(len(values)))] if index % 3 else
                 ('shared/weight' if index % 2 else 'input/bias:0'))
        output = f'intermediate/{index}'
        op = ('Add', 'Sub', 'Mul', 'Max', 'Min')[int(rng.integers(5))]
        nodes.append(H.make_node(op, [left, right], [output], name=f'{op}/{index}'))
        values.append(output)
    nodes += [H.make_node('Add', [values[-1], values[-3]], ['joined']),
              H.make_node('Shape', ['joined'], ['shape']),
              H.make_node('Add', ['shape', 'zero/metadata'], ['target']),
              H.make_node('Reshape', ['joined', 'target'], ['restored']),
              H.make_node('Transpose', ['restored'], ['transposed'], perm=[1, 0]),
              H.make_node('Transpose', ['transposed'], ['roundtrip'], perm=[1, 0]),
              H.make_node('Less', ['roundtrip', 'input/x:0'], ['out/predicate']),
              H.make_node('Where', ['out/predicate', 'roundtrip', 'input/x:0'], ['selected']),
              H.make_node('Gather', ['selected', 'indices:0'], ['gathered'], axis=0),
              H.make_node('Concat', ['gathered', 'selected', 'gathered'], ['out/concatenated'], axis=0),
              H.make_node('Cast', ['selected'], ['out/integer'], to=T.INT32),
              H.make_node('Neg', ['input/x:0'], ['dead/value'])]
    reduction_input = 'selected'
    reduction_element = element
    if dtype == np.dtype('float16'):
        # Widen explicitly in the source graph. The compositional campaign then
        # has an exact reduction oracle independent of floating reassociation;
        # half-accumulator policy is qualified separately by typed reductions.
        nodes.append(H.make_node('Cast', ['selected'], ['reduction/f32'], to=T.FLOAT))
        reduction_input, reduction_element = 'reduction/f32', T.FLOAT
    nodes.append(H.make_node('ReduceSum', [reduction_input, 'axis/last'], ['out/reduced'], keepdims=0))
    output_specs = [('out/concatenated', element, [rows+6, width]),
                    ('out/reduced', reduction_element, [rows]), ('out/integer', T.INT32, list(shape)),
                    ('out/predicate', T.BOOL, list(shape)), ('input/x:0', element, list(shape))]
    model = H.make_model(H.make_graph(nodes, 'generated_compatible_dag',
        [H.make_tensor_value_info('input/x:0', element, list(shape)),
         H.make_tensor_value_info('input/bias:0', element, [1, width]),
         H.make_tensor_value_info('indices:0', T.INT32, [3])],
        [H.make_tensor_value_info(name, kind, dims) for name, kind, dims in output_specs], initializers),
        opset_imports=[H.make_opsetid('', 18)])
    expected = dict(zip((item[0] for item in output_specs), ReferenceEvaluator(model).run(None, feeds), strict=True))
    return GeneratedDag(f'{dtype.name}/{rows}x{width}/seed-{seed}', model, feeds, expected)


def corpus():
    for shape in SHAPES:
        for dtype in DTYPES:
            for seed in SEEDS:
                yield generate(shape, dtype, seed)


def preserved_case():
    """Load the exact counterexample, independently of later generator changes."""
    from hashlib import sha256
    import json
    from pathlib import Path
    import onnx
    root = Path(__file__).with_name('fixtures')/'generated-half-tail'
    metadata = json.loads((root/'metadata.json').read_text())
    if set(metadata['files']) != {'case.onnx', 'feeds.npz', 'expected.npz'}:
        raise ValueError('incomplete preserved DAG fixture')
    for name, digest in metadata['files'].items():
        if sha256((root/name).read_bytes()).hexdigest() != digest:
            raise ValueError('changed preserved DAG fixture: '+name)
    with np.load(root/'feeds.npz', allow_pickle=False) as archive:
        feeds = {name: archive[name] for name in archive.files}
    with np.load(root/'expected.npz', allow_pickle=False) as archive:
        expected = {name: archive[name] for name in archive.files}
    return GeneratedDag(metadata['identity'], onnx.load(root/'case.onnx'), feeds, expected)
