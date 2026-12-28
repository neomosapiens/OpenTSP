"""Compatible operation pairs and seeded DAGs use independent ONNX semantics."""
import itertools
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from onnx import helper as H, TensorProto as T
from onnx.reference import ReferenceEvaluator


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class CompatibleGraphComposition(unittest.TestCase):
    def check_graph(self, model, feeds, *, force_fallback=False):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        expected = ReferenceEvaluator(model).run(None, feeds)
        program = import_onnx(model)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                from tspc.tensor import _compile_tensor_program
                from tspc.compilation import NativeCompilationError
                def optimized(source, *args, **kwargs):
                    if source == program.source:
                        raise NativeCompilationError(['controlled-resource-failure'], 1, '', 'forced whole-graph paging failure')
                    return _compile_tensor_program(source, *args, **kwargs)
                with patch('tspc.tensor._compile_tensor_program', side_effect=optimized):
                    manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work, profile=profile,
                        compilation_mode='auto' if force_fallback else 'functional'))
                if force_fallback:
                    self.assertIn('forced whole-graph paging failure',
                                  manifest.artifact(manifest.data['optimized_failure']).read_text())
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                       program.weights.__getitem__)
                try:
                    with patch.object(ReferenceEvaluator, 'run', side_effect=AssertionError('online CPU numerical fallback')):
                        result = cluster.invoke_replica(0, feeds).outputs
                    for name, value in zip(program.output_names, expected):
                        np.testing.assert_array_equal(result[name], value)
                finally:
                    cluster.close()

    def test_all_compatible_pairs_in_declared_arithmetic_matrix(self):
        operations = ('Add', 'Sub', 'Mul', 'Neg')
        nodes, outputs = [], []
        for index, (first, second) in enumerate(itertools.product(operations, repeat=2)):
            intermediate, output = f'pair_{index}', f'output/{first}/{second}'
            nodes.append(H.make_node(first, ['x'] if first == 'Neg' else ['x', 'z'], [intermediate]))
            nodes.append(H.make_node(second, [intermediate] if second == 'Neg' else [intermediate, 'z'], [output]))
            outputs.append(H.make_tensor_value_info(output, T.FLOAT, [2, 5]))
        model = H.make_model(H.make_graph(nodes, 'compatible_pairs',
            [H.make_tensor_value_info('x', T.FLOAT, [2, 5]), H.make_tensor_value_info('z', T.FLOAT, [1, 5])], outputs),
            opset_imports=[H.make_opsetid('', 18)])
        self.check_graph(model, {'x': (np.arange(10, dtype=np.float32).reshape(2, 5)-4)/4,
                                 'z': np.array([[.25, -.5, 0., .75, -1.]], np.float32)}, force_fallback=True)

    def test_seeded_fanout_reconvergence_shared_inputs_and_multiple_outputs(self):
        rng = np.random.default_rng(61831)
        nodes, known = [], ['x', 'z']
        for index in range(14):
            first, second = rng.choice(known, 2, replace=True)
            operation = rng.choice(['Add', 'Sub', 'Mul'])
            output = f'n{index}'
            nodes.append(H.make_node(operation, [first, second], [output]))
            known.append(output)
        nodes += [H.make_node('Less', [known[-1], 'x'], ['predicate']),
                  H.make_node('Where', ['predicate', known[-2], known[-3]], ['selected'])]
        names = ['selected', known[-4], 'x']
        model = H.make_model(H.make_graph(nodes, 'seed_61831',
            [H.make_tensor_value_info(name, T.FLOAT, [2, 5]) for name in ('x', 'z')],
            [H.make_tensor_value_info(name, T.FLOAT, [2, 5]) for name in names]),
            opset_imports=[H.make_opsetid('', 18)])
        self.check_graph(model, {name: (rng.integers(-4, 5, (2, 5))/8).astype(np.float32) for name in ('x', 'z')})
