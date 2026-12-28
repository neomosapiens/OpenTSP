"""Source forms and numerical boundaries retained from the December recheck."""
import os
import tempfile
import unittest

import numpy as np
from onnx import helper as H, numpy_helper as NH, TensorProto as T, checker
from onnx.reference import ReferenceEvaluator

from tspc.onnx import import_onnx


def source_cases():
    x = np.array([[1., 2., -3.]], np.float32)
    for name in ('x', 'initializer_0'):
        yield 'add-'+name, {name: x}, {'b': np.array([2], np.float32)}, [
            H.make_node('Add', [name, 'b'], ['out'])], x+2
    for constant in (True, False):
        init = NH.from_array(np.array([2.], np.float32))
        head = [H.make_node('Constant', [], ['p'], value=init)] if constant else []
        params = {} if constant else {'p': NH.to_array(init)}
        yield 'pow-'+str(constant), {'x': x}, params, head+[
            H.make_node('Pow', ['x', 'p'], ['out'])], x*x
        yield 'ceil-'+str(constant), {}, params, head+[
            H.make_node('Ceil', ['p'], ['out'])], np.array([2.], np.float32)
        yield 'squeeze-'+str(constant), {'x': x}, {}, [
            H.make_node('Squeeze', ['x'] if constant else ['x', ''], ['out'])], x[0]
        a = np.arange(4, dtype=np.float32).reshape(1, 1, 4)
        yield 'pool-'+str(constant), {'x': a}, {}, [
            H.make_node('MaxPool', ['x'], ['out'] if constant else ['out', ''],
                        kernel_shape=[2], strides=[2])], a[:, :, 1::2]
    for constant in (True, False):
        values = np.array([2.**i for i in (2, 63, 64, 65, 74)], np.float32)
        inputs = {} if constant else {'x': values}
        params = {'p': np.array(-2, np.int32), 'z': np.array(0, np.float32)}
        if constant:
            params['x'] = values
        yield 'power-exact-'+str(constant), inputs, params, [
            H.make_node('Pow', ['x', 'p'], ['out'])], np.ldexp(np.ones(5, np.float32), [-4, -126, -128, -130, -148])
        yield 'power-predicate-'+str(constant), inputs, params, [
            H.make_node('Pow', ['x', 'p'], ['reciprocal']),
            H.make_node('Greater', ['reciprocal', 'z'], ['out'])], np.ones(5, np.bool_)
        a = np.array([-1, 1], np.float32)
        yield 'parity-'+str(constant), {} if constant else {'x': a}, {
            'p': np.array(2**53+1, np.int64), **({'x': a} if constant else {})}, [
            H.make_node('Pow', ['x', 'p'], ['out'])], a
    for dtype, values in ((np.float16, [[40000, 40000], [4, 4]]),
                          (np.int32, [[2**30, 2**30], [-2**31, -2**31], [-4, 1], [4, -1],
                                      [-2**31, 2**31-1], [2**31-1, 2**31-1]])):
        a = np.array(values, dtype)
        yield 'mean-'+dtype.__name__, {'x': a}, {'axes': np.array([1], np.int64)}, [
            H.make_node('ReduceMean', ['x', 'axes'], ['out'])], a.mean(1, dtype=np.float64, keepdims=True).astype(dtype)


def model_for(name, inputs, params, nodes, expected):
    def info(key, a):
        return H.make_tensor_value_info(key, H.np_dtype_to_tensor_dtype(a.dtype), a.shape)
    model = H.make_model(H.make_graph(nodes, name, [info(k, v) for k, v in inputs.items()],
        [info('out', expected)], [NH.from_array(v, k) for k, v in params.items()]),
        opset_imports=[H.make_opsetid('', 18)])
    checker.check_model(model, full_check=True)
    return model


class SourceEquivalence(unittest.TestCase):
    def test_alternate_source_representations_import(self):
        for case in source_cases():
            with self.subTest(case=case[0]):
                self.assertEqual(import_onnx(model_for(*case)).output_names, ('out',))

    def test_comparison_mutations_are_visible(self):
        from onnx_contract_cases import case
        for op, other in [('Less', 'LessOrEqual'), ('Greater', 'GreaterOrEqual'),
                          ('GreaterOrEqual', 'Greater'), ('LessOrEqual', 'Less'), ('Equal', None)]:
            for dtype in (np.float16, np.float32, np.int32):
                c = case(op, dtype)
                with self.subTest(op=op, dtype=dtype):
                    if other:
                        c.model.graph.node[0].op_type = other
                    else:
                        c.model.graph.node[-1].input[1] = c.model.graph.node[-1].input[2]
                    altered = ReferenceEvaluator(c.model).run(None, c.feeds)[0]
                    self.assertFalse(np.array_equal(altered, c.expected))

    @unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native compiler')
    def test_native_alternate_forms_and_boundaries(self):
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for case in source_cases():
            model = model_for(*case)
            for profile in ('mini', 'ref'):
                for mode in ('auto', 'functional'):
                    with self.subTest(case=case[0], profile=profile, mode=mode), tempfile.TemporaryDirectory() as d:
                        p = import_onnx(model)
                        m = DeploymentManifest.read(p.compile(*tools, work_dir=d, profile=profile,
                                                             chip_budget=3, compilation_mode=mode))
                        topo = m.topology()
                        c = BundleLoader(tools[-1]).load(admit_cluster(m, range(topo['chips']), topo),
                                                         p.weights.__getitem__)
                        try:
                            got = c.invoke_replica(0, case[1]).outputs['out']
                            np.testing.assert_array_equal(got, case[-1], strict=True)
                        finally:
                            c.close()


def composed_cases():
    x = np.array([[3., -4.], [1., 5.]], np.float32)
    yield 'mixed-power', {}, {'x': x, 'p': np.array(2, np.float16)}, [
        H.make_node('Pow', ['x', 'p'], ['out'])], x*x
    yield 'split-power', {'x': x}, {'params': np.array([2., 3.], np.float32)}, [
        H.make_node('Split', ['params'], ['a', 'b'], num_outputs=2),
        H.make_node('Pow', ['x', 'a'], ['square']),
        H.make_node('Pow', ['x', 'b'], ['cube']),
        H.make_node('Add', ['square', 'cube'], ['out'])], x*x + x*x*x
    for fixed in (True, False):
        for op in ('Gather', 'Cast', 'Identity', 'Flatten'):
            idx = np.array([1, 0], np.int64)
            rank = np.array([0, 1], np.int64)
            nodes = [H.make_node('ArgMax', ['x'], ['rank'], axis=1, keepdims=0)]
            params = {'x': x} if fixed else {}
            if op == 'Gather':
                params['idx'] = idx
                nodes.append(H.make_node('Gather', ['rank', 'idx'], ['out']))
                expected = rank[idx]
            elif op == 'Flatten':
                nodes.append(H.make_node('Flatten', ['rank'], ['out']))
                expected = rank[:, None]
            else:
                nodes.append(H.make_node(op, ['rank'], ['out'], **({'to': T.INT64} if op == 'Cast' else {})))
                expected = rank
            yield f'rank-{op}-{fixed}', {} if fixed else {'x': x}, params, nodes, expected
    yield 'rank-index-only', {'x': x}, {}, [
        H.make_node('ArgMax', ['x'], ['rank'], axis=1, keepdims=0),
        H.make_node('Gather', ['x', 'rank'], ['out'])], x
    yield 'topk-shape', {'x': x}, {'w': np.array([1., 0., 2.], np.float32), 'k': np.array([2], np.int64)}, [
        H.make_node('TopK', ['w', 'k'], ['v', 'idx']),
        H.make_node('Reshape', ['x', 'idx'], ['out'])], x


class Composition(unittest.TestCase):
    def test_inferred_contract_checks_decomposition_results(self):
        from unittest.mock import patch
        x = np.array([2., 1.], np.float32)
        model = model_for('argmax', {'x': x}, {}, [H.make_node('ArgMax', ['x'], ['out'])],
                          np.array([0], np.int64))
        for shape, dtype, reason in [([1], 'f32', 'dtype'), ([2], 'i32', 'shape')]:
            def broken(e, node, attrs):
                return e.b.splat('0', shape, dtype)
            with self.subTest(reason=reason), patch('tspc._onnx_decompose.decompose', broken):
                with self.assertRaisesRegex(ValueError, reason):
                    import_onnx(model)

    def test_known_values_and_bounded_results(self):
        for case in composed_cases():
            with self.subTest(name=case[0]):
                model = model_for(*case)
                result, = ReferenceEvaluator(model).run(None, case[1])
                np.testing.assert_array_equal(result, case[-1], strict=True)
                program = import_onnx(model)
                self.assertEqual(program.index_outputs, ('out',) if result.dtype == np.int64 else ())

    @unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native compiler')
    def test_native_value_composition(self):
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for case in composed_cases():
            for profile, mode in [('mini', 'functional'), ('ref', 'auto')]:
                with self.subTest(name=case[0], profile=profile), tempfile.TemporaryDirectory() as d:
                    p = import_onnx(model_for(*case))
                    m = DeploymentManifest.read(p.compile(*tools, work_dir=d, profile=profile,
                                                         chip_budget=3, compilation_mode=mode))
                    topo = m.topology()
                    c = BundleLoader(tools[-1]).load(admit_cluster(m, range(topo['chips']), topo),
                                                     p.weights.__getitem__)
                    try:
                        got = c.invoke_replica(0, case[1]).outputs['out']
                        np.testing.assert_array_equal(got, case[-1], strict=True)
                        dtype = 'i64' if got.dtype == np.int64 else 'f32'
                        self.assertEqual(m.tensor_signature()['outputs'][0]['dtype'], dtype)
                    finally:
                        c.close()


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native compiler')
class PortMultiplicity(unittest.TestCase):
    def test_shared_ssa_values_preserve_each_public_output(self):
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for dtype in (np.float16, np.int32, np.float32):
            x = np.arange(-4, 5, dtype=dtype).reshape(3, 3)
            names = ['alias', 'x', 'original', 'neg', 'again', 'other']
            def info(key):
                return H.make_tensor_value_info(key, H.np_dtype_to_tensor_dtype(x.dtype), x.shape)
            for unused in (False, True):
                feeds = {'x': x, **({'unused': -x} if unused else {})}
                nodes = [H.make_node('Add', ['x', 'x'], ['original']),
                         H.make_node('Identity', ['original'], ['alias']),
                         H.make_node('Neg', ['x'], ['neg']),
                         H.make_node('Identity', ['x'], ['again']),
                         H.make_node('Add', ['x', 'x'], ['other'])]
                model = H.make_model(H.make_graph(nodes, 'shared', [info(n) for n in feeds],
                    [info(n) for n in names]), opset_imports=[H.make_opsetid('', 18)])
                checker.check_model(model, full_check=True)
                expected = ReferenceEvaluator(model).run(None, feeds)
                for profile in ('mini', 'ref'):
                    for mode in (('auto', 'functional') if unused else ('optimized', 'auto', 'functional')):
                        with self.subTest(dtype=dtype, unused=unused, profile=profile, mode=mode), tempfile.TemporaryDirectory() as d:
                            p = import_onnx(model)
                            m = DeploymentManifest.read(p.compile(*tools, work_dir=d, profile=profile,
                                                                 chip_budget=3, compilation_mode=mode))
                            topo = m.topology()
                            if mode == 'optimized':
                                from copy import deepcopy
                                from tspc.faults import AdmissionError
                                self.assertEqual(m.data['execution_kind'], 'tensor')
                                io = m.data['stages'][0]['stage_io']
                                self.assertEqual(sorted(io['out_returns']), list(range(len(names))))
                                for value in (False, 0.0, 1, -1):
                                    bad = deepcopy(m)
                                    bad.data['stages'][0]['stage_io']['out_returns'][io['out_returns'].index(0)] = value
                                    with self.assertRaises(AdmissionError):
                                        admit_cluster(bad, range(topo['chips']), topo)
                            c = BundleLoader(tools[-1]).load(admit_cluster(m, range(topo['chips']), topo),
                                                             p.weights.__getitem__)
                            try:
                                outputs = c.invoke_replica(0, feeds).outputs
                                self.assertEqual(set(outputs), set(names))
                                for name, value in zip(names, expected, strict=True):
                                    np.testing.assert_array_equal(outputs[name], value, strict=True)
                            finally:
                                c.close()
