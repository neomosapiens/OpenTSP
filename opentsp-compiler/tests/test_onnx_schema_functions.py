"""Standard ONNX function bodies lower through primitive contracts, not model names."""
import os
import tempfile
import unittest

import numpy as np
from onnx import helper as H, numpy_helper as NH, TensorProto as T
from onnx.reference import ReferenceEvaluator


def model_case(op):
    shape = [1, 4, 2, 2] if op == 'GroupNormalization' else [2, 4]
    x = (np.arange(np.prod(shape), dtype=np.float32).reshape(shape)-3)/8
    names, initializers, attributes = ['x'], [], {}
    if op in ('LayerNormalization', 'GroupNormalization', 'RMSNormalization'):
        for name, value in [('scale', np.array([1., .75, 1.25, .5], np.float32)),
                            ('bias', np.array([.125, -.25, 0., .5], np.float32))]:
            if name == 'bias' and op == 'RMSNormalization': continue
            initializers.append(NH.from_array(value, name)); names.append(name)
        attributes.update(epsilon=1.e-5)
        if op == 'GroupNormalization': attributes['num_groups'] = 2
        else: attributes['axis'] = -1
    elif op == 'Gelu': attributes['approximate'] = 'tanh'
    elif op == 'Swish': attributes['alpha'] = .75
    elif op == 'LogSoftmax': attributes['axis'] = -1
    nodes = [H.make_node(op, names, ['activation'], **attributes),
             H.make_node('Add', ['activation', 'x'], ['out'])]
    model = H.make_model(H.make_graph(nodes, 'standard_function_dag',
        [H.make_tensor_value_info('x', T.FLOAT, shape)],
        [H.make_tensor_value_info('out', T.FLOAT, shape)], initializers),
        opset_imports=[H.make_opsetid('', 24)])
    return model, {'x': x}, ReferenceEvaluator(model).run(None, {'x': x})[0]


FUNCTIONS = ('LayerNormalization', 'GroupNormalization', 'RMSNormalization', 'Gelu',
             'Swish', 'Mish', 'HardSigmoid', 'HardSwish', 'Softplus', 'LogSoftmax',
             'LeakyRelu', 'Selu', 'Celu', 'ThresholdedRelu')


class StandardFunctions(unittest.TestCase):
    def test_context_and_static_standard_functions_import_without_model_registration(self):
        from tspc.onnx import import_onnx
        for op in FUNCTIONS:
            with self.subTest(op=op):
                model, _, _ = model_case(op)
                program = import_onnx(model)
                self.assertNotIn('model_family', program.identity)
                self.assertTrue(program.source)
                self.assertTrue(program.identity['schema_functions_inlined'])


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class NativeStandardFunctions(unittest.TestCase):
    def test_standard_functions_compose_and_execute_against_onnx_source(self):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for op in FUNCTIONS:
            model, feeds, expected = model_case(op)
            for profile in ('mini', 'ref'):
                with self.subTest(op=op, profile=profile), tempfile.TemporaryDirectory() as work:
                    program = import_onnx(model)
                    manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work, profile=profile,
                                                                      compilation_mode='functional', chip_budget=3))
                    topology = manifest.topology()
                    cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                           program.weights.__getitem__)
                    try:
                        got = cluster.invoke_replica(0, feeds).outputs['out']
                        np.testing.assert_allclose(got, expected, rtol=5.e-4, atol=1.e-5)
                    finally:
                        cluster.close()


if __name__ == '__main__':
    unittest.main()
