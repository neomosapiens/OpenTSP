"""Model-independent ONNX DAGs, checked against ONNX's reference evaluator."""
import os
import tempfile
import unittest

import numpy as np
from onnx import helper as H, numpy_helper as NH, TensorProto as T
from onnx.reference import ReferenceEvaluator


def branched_graph():
    nodes = [H.make_node('Add', ['left/input:0', 'right/input:0'], ['sum']),
             H.make_node('Mul', ['sum', 'left/input:0'], ['product']),
             H.make_node('MatMul', ['sum', 'weights'], ['projection']),
             H.make_node('ReduceSum', ['product', 'axes'], ['sum/out:0'], keepdims=1),
             H.make_node('Add', ['projection', 'sum/out:0'], ['head/out:0'])]
    graph = H.make_graph(nodes, 'not_a_decoder',
        [H.make_tensor_value_info('left/input:0', T.FLOAT, [2, 4]),
         H.make_tensor_value_info('right/input:0', T.FLOAT, [1, 4])],
        [H.make_tensor_value_info('head/out:0', T.FLOAT, [2, 3]),
         H.make_tensor_value_info('sum/out:0', T.FLOAT, [2, 1])],
        [NH.from_array(np.arange(12, dtype=np.float32).reshape(4, 3) / 4, 'weights'),
         NH.from_array(np.array([1], np.int64), 'axes')])
    return H.make_model(graph, opset_imports=[H.make_opsetid('', 18)])


def shape_composition_graph():
    nodes = [H.make_node('Shape', ['x'], ['shape']),
             H.make_node('Gather', ['shape', 'order'], ['reordered'], axis=0),
             H.make_node('Add', ['reordered', 'zero'], ['target']),
             H.make_node('Reshape', ['x', 'target'], ['reshaped']),
             H.make_node('ReduceSum', ['reshaped', 'axis'], ['y'], keepdims=0)]
    return H.make_model(H.make_graph(nodes, 'shape_composition',
        [H.make_tensor_value_info('x', T.FLOAT, [2, 3])],
        [H.make_tensor_value_info('y', T.FLOAT, [3])],
        [NH.from_array(np.array([1, 0], np.int64), 'order'),
         NH.from_array(np.array([0], np.int64), 'zero'),
         NH.from_array(np.array([1], np.int64), 'axis')]),
        opset_imports=[H.make_opsetid('', 18)])


class OnnxImport(unittest.TestCase):
    def test_reduction_initializers_use_the_source_dtype(self):
        from tspc.onnx import import_onnx
        for dtype, spelling, zero in ((T.INT32, 'i32', '0'), (T.FLOAT16, 'f16', '0.0')):
            model = H.make_model(H.make_graph([H.make_node('ReduceSum', ['x', 'axis'], ['y'], keepdims=0)],
                'typed_reduce', [H.make_tensor_value_info('x', dtype, [2, 3])],
                [H.make_tensor_value_info('y', dtype, [2])],
                [NH.from_array(np.array([1], np.int64), 'axis')]), opset_imports=[H.make_opsetid('', 18)])
            with self.subTest(dtype=spelling):
                source = import_onnx(model).source
                self.assertIn(f'dense<{zero}> : tensor<{spelling}>', source)

    def test_shape_metadata_is_closed_under_supported_composition(self):
        from tspc.onnx import import_onnx
        program = import_onnx(shape_composition_graph())
        self.assertIn('tensor<3x2xf32>', program.source)

    def test_invalid_axis_is_not_wrapped_modulo_rank(self):
        from tspc.onnx import import_onnx
        for op in ('ReduceSum', 'Concat', 'Softmax', 'Flatten'):
            if op == 'ReduceSum':
                node = H.make_node(op, ['x', 'axes'], ['y'])
            else:
                node = H.make_node(op, ['x', 'x'] if op == 'Concat' else ['x'], ['y'], axis=3)
            model = H.make_model(H.make_graph([node], 'bad_axis',
                [H.make_tensor_value_info('x', T.FLOAT, [2, 3])],
                [H.make_tensor_value_info('y', T.FLOAT, [2, 3])],
                [NH.from_array(np.array([3], np.int64), 'axes')]),
                opset_imports=[H.make_opsetid('', 18)])
            with self.subTest(op=op), self.assertRaises(Exception):
                import_onnx(model)
    def test_general_dag_import_retains_external_names_and_operator_identity(self):
        from tspc.onnx import import_onnx
        model = branched_graph()
        program = import_onnx(model)
        self.assertEqual(program.input_names, ('left/input:0', 'right/input:0'))
        self.assertEqual(program.output_names, ('head/out:0', 'sum/out:0'))
        self.assertEqual([x['op_type'] for x in program.nodes], ['Add', 'Mul', 'MatMul', 'ReduceSum', 'Add'])
        self.assertNotIn('model_family', program.identity)
        self.assertEqual(len(program.weights), 1)

    def test_unknown_domain_is_not_mapped_by_operator_spelling(self):
        from tspc.onnx import import_onnx
        model = branched_graph()
        model.graph.node[0].domain = 'custom.accelerator'
        model.opset_import.append(H.make_opsetid('custom.accelerator', 1))
        with self.assertRaisesRegex(ValueError, r'custom.accelerator.*Add.*opset 1'):
            import_onnx(model)

    def test_dynamic_input_shape_specialization_has_no_model_mapping(self):
        from tspc.onnx import import_onnx
        model = H.make_model(H.make_graph([H.make_node('Add', ['x', 'x'], ['y'])], 'shape',
            [H.make_tensor_value_info('x', T.FLOAT, ['batch', 4])],
            [H.make_tensor_value_info('y', T.FLOAT, ['batch', 4])]),
            opset_imports=[H.make_opsetid('', 18)])
        program = import_onnx(model, input_shapes={'x': (3, 4)})
        self.assertEqual(program.input_shapes['x'], (3, 4))


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native MLIR bindings')
class OnnxNameEncoding(unittest.TestCase):
    def test_native_argument_listing_reads_values_instead_of_printed_escapes(self):
        from mlir import ir
        from tspc import step_args
        fields = ['tensor', '0', 'input_λ_"_\\_\x00_\x01_\n', '0']
        with ir.Context() as context:
            context.allow_unregistered_dialects = True
            module = ir.Module.parse('module { func.func @main() { return } }')
            main = list(module.body.operations)[0]
            main.attributes['tsp_tile.args'] = ir.ArrayAttr.get([
                ir.ArrayAttr.get([ir.StringAttr.get(value) for value in fields])])
            source = str(module)
        self.assertEqual(step_args.arg_listing(source), [fields])

    def test_valid_onnx_names_round_trip_through_mlir_attributes(self):
        from mlir import ir
        from mlir.dialects import stablehlo
        from onnx import checker
        from tspc.onnx import import_onnx
        names = ('ordinary/name:0', 'unicode_λ_😀', 'quote_"', 'slash_\\',
                 'controls_' + ''.join(chr(i) for i in range(32)) + chr(127))
        for name in names:
            model = H.make_model(H.make_graph([H.make_node('Add', [name, name], ['out'])],
                'valid_names', [H.make_tensor_value_info(name, T.FLOAT, [1, 4])],
                [H.make_tensor_value_info('out', T.FLOAT, [1, 4])]),
                opset_imports=[H.make_opsetid('', 18)])
            checker.check_model(model)
            with self.subTest(name=repr(name)), ir.Context() as context:
                stablehlo.register_dialect(context)
                context.allow_unregistered_dialects = True
                program = import_onnx(model)
                module = ir.Module.parse(program.source)
                main = next(op for op in module.body.operations if op.operation.name == 'func.func')
                attrs = ir.DictAttr(ir.ArrayAttr(main.attributes['arg_attrs'])[0])
                self.assertEqual(ir.StringAttr(attrs['opentsp.name']).value, name)
                self.assertEqual(program.input_names, (name,))

    @unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_SCHED', 'OTS_ASM')),
                         'requires scheduler and ISS')
    def test_external_names_survive_native_and_functional_bundle_execution(self):
        from onnx import checker
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        runtime = 'input_λ_"_\\_' + ''.join(chr(i) for i in range(32)) + chr(127)
        weight, output = 'weight_😀_\x01_"', 'output_λ_\x00_"_\\'
        fixed = np.array([[.25, -.5, 2., -4.]], np.float32)
        feeds = {runtime: np.array([[1., -2., .5, 8.]], np.float32)}
        model = H.make_model(H.make_graph([H.make_node('Add', [runtime, weight], [output])],
            'names_at_every_boundary', [H.make_tensor_value_info(runtime, T.FLOAT, [1, 4])],
            [H.make_tensor_value_info(output, T.FLOAT, [1, 4])], [NH.from_array(fixed, weight)]),
            opset_imports=[H.make_opsetid('', 18)])
        checker.check_model(model)
        expected = ReferenceEvaluator(model).run(None, feeds)[0]
        program = import_onnx(model)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            for mode in ('optimized', 'functional'):
                with self.subTest(profile=profile, mode=mode), tempfile.TemporaryDirectory() as work:
                    manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work,
                        profile=profile, compilation_mode=mode))
                    topology = manifest.topology()
                    cluster = BundleLoader(tools[-1]).load(
                        admit_cluster(manifest, range(topology['chips']), topology),
                        program.weights.__getitem__)
                    try:
                        result = cluster.invoke_replica(0, feeds)
                        self.assertGreater(result.cycles, 0)
                        self.assertEqual(set(result.outputs), {output})
                        np.testing.assert_array_equal(result.outputs[output], expected)
                    finally:
                        cluster.close()


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native tools and ISS')
class OnnxNativeGraphs(unittest.TestCase):
    def test_pool_padding_ceil_and_denominator_policies(self):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        cases = [
            ('MaxPool', {'kernel_shape': [3], 'strides': [2], 'auto_pad': 'SAME_LOWER'}),
            ('MaxPool', {'kernel_shape': [2], 'strides': [2], 'dilations': [2], 'pads': [1, 0], 'ceil_mode': 1}),
            ('AveragePool', {'kernel_shape': [2], 'strides': [2], 'pads': [1, 0], 'ceil_mode': 1,
                             'count_include_pad': 0}),
            ('AveragePool', {'kernel_shape': [2], 'strides': [2], 'pads': [1, 0], 'ceil_mode': 1,
                             'count_include_pad': 1}),
            ('AveragePool', {'kernel_shape': [3], 'strides': [2], 'auto_pad': 'SAME_UPPER'}),
        ]
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for op, attributes in cases:
            model = H.make_model(H.make_graph([H.make_node(op, ['x'], ['y'], **attributes)], 'pool_policies',
                [H.make_tensor_value_info('x', T.FLOAT, [1, 1, 4])],
                [H.make_tensor_value_info('y', T.FLOAT, [1, 1, None])]),
                opset_imports=[H.make_opsetid('', 22)])
            feeds = {'x': np.array([[[1., 2., 3., 4.]]], np.float32)}
            expected = ReferenceEvaluator(model).run(None, feeds)[0]
            if op == 'MaxPool' and attributes.get('auto_pad') == 'SAME_LOWER':
                # ONNX specifies that an odd extra pad goes at the beginning.
                # ONNX 1.23.2's strided MaxPool reference incorrectly splits it
                # as SAME_UPPER. Use its explicit-padding path as the independent
                # oracle for this normative [1,0] padding case.
                explicit = H.make_model(H.make_graph([
                    H.make_node('MaxPool', ['x'], ['y'], kernel_shape=[3], strides=[2], pads=[1, 0])],
                    'normative_same_lower', list(model.graph.input), list(model.graph.output)),
                    opset_imports=[H.make_opsetid('', 22)])
                expected = ReferenceEvaluator(explicit).run(None, feeds)[0]
            program = import_onnx(model)
            for profile in ('mini', 'ref'):
                with self.subTest(op=op, attrs=attributes, profile=profile), tempfile.TemporaryDirectory() as work:
                    manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work, profile=profile))
                    topology = manifest.topology()
                    cluster = BundleLoader(tools[-1]).load(
                        admit_cluster(manifest, range(topology['chips']), topology), program.weights.__getitem__)
                    try:
                        np.testing.assert_allclose(cluster.replicas[0].invoke(feeds).outputs['y'], expected,
                                                   rtol=4*np.finfo(np.float32).eps, atol=0)
                    finally:
                        cluster.close()

    def test_vision_dag_window_branch_join_and_predicate_composition(self):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        weights = ((np.arange(36) % 5 - 2)/8).astype(np.float32).reshape(2, 2, 3, 3)
        model = H.make_model(H.make_graph([
            H.make_node('Conv', ['x', 'weights', 'bias'], ['conv'], pads=[1, 1, 1, 1]),
            H.make_node('Relu', ['conv'], ['relu']),
            H.make_node('MaxPool', ['relu'], ['maximum'], kernel_shape=[2, 2], strides=[2, 2]),
            H.make_node('AveragePool', ['relu'], ['average'], kernel_shape=[2, 2], strides=[2, 2]),
            H.make_node('Less', ['average', 'maximum'], ['condition']),
            H.make_node('Where', ['condition', 'average', 'maximum'], ['selected']),
            H.make_node('Add', ['selected', 'maximum'], ['y'])], 'vision_branch_join',
            [H.make_tensor_value_info('x', T.FLOAT, [1, 2, 4, 4])],
            [H.make_tensor_value_info('y', T.FLOAT, [1, 2, 2, 2])],
            [NH.from_array(weights, 'weights'), NH.from_array(np.array([.25, -.5], np.float32), 'bias')]),
            opset_imports=[H.make_opsetid('', 18)])
        feeds = {'x': ((np.arange(32)%7-3)/4).astype(np.float32).reshape(1, 2, 4, 4)}
        expected = ReferenceEvaluator(model).run(None, feeds)[0]
        program = import_onnx(model)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work, profile=profile,
                    chip_budget=3 if profile == 'mini' else 1,
                    compilation_mode='functional' if profile == 'mini' else 'optimized'))
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(
                    admit_cluster(manifest, range(topology['chips']), topology), program.weights.__getitem__)
                try:
                    np.testing.assert_array_equal(cluster.replicas[0].invoke(feeds).outputs['y'], expected)
                finally:
                    cluster.close()

    def test_runtime_gather_composes_with_computed_resident_and_integer_data(self):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        indices = np.array([[-1, 1], [-5, -1]], np.int32)
        for mode in ('computed', 'resident', 'integer'):
            dtype = T.INT32 if mode == 'integer' else T.FLOAT
            data = np.arange(30, dtype=np.int32 if mode == 'integer' else np.float32).reshape(2, 5, 3)
            if mode == 'integer':
                data += 16777217
            else:
                data.view(np.uint32)[0, 0, 0] = 0x80000000
                data[1, 4, 1] = np.inf
                data.view(np.uint32)[1, 1, 2] = 0x7fc00007
            nodes = [H.make_node('Gather', ['data', 'indices'], ['y'], axis=1)]
            if mode == 'computed':
                nodes.insert(0, H.make_node('Neg', ['x'], ['data']))
            inputs = [H.make_tensor_value_info('indices', T.INT32, [2, 2])]
            feeds = {'indices': indices}
            initializers = []
            if mode == 'resident':
                initializers.append(NH.from_array(data, 'data'))
            else:
                name = 'x' if mode == 'computed' else 'data'
                inputs.insert(0, H.make_tensor_value_info(name, dtype, [2, 5, 3]))
                feeds[name] = data
            outputs = [H.make_tensor_value_info('y', dtype, [2, 2, 2, 3])]
            if mode == 'computed':
                outputs.append(H.make_tensor_value_info('data', dtype, [2, 5, 3]))
            model = H.make_model(H.make_graph(nodes, 'runtime_indexed_dag', inputs, outputs, initializers),
                opset_imports=[H.make_opsetid('', 18)])
            program = import_onnx(model)
            expected = ReferenceEvaluator(model).run(None, feeds)[0]
            tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
            for profile in ('mini', 'ref'):
                with self.subTest(mode=mode, profile=profile), tempfile.TemporaryDirectory() as work:
                    manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work, profile=profile))
                    topology = manifest.topology()
                    cluster = BundleLoader(tools[-1]).load(
                        admit_cluster(manifest, range(topology['chips']), topology), program.weights.__getitem__)
                    try:
                        actual = cluster.replicas[0].invoke(feeds).outputs
                        want = expected
                        if mode == 'computed':
                            # Arithmetic NaNs may be canonicalized by the declared
                            # numerical policy. The lookup must preserve the exact
                            # bits of its computed input, including that NaN.
                            reference_data = ReferenceEvaluator(model).run(None, feeds)[1]
                            np.testing.assert_array_equal(np.isnan(actual['data']), np.isnan(reference_data))
                            finite = ~np.isnan(reference_data)
                            np.testing.assert_array_equal(actual['data'].view(np.uint32)[finite],
                                                          reference_data.view(np.uint32)[finite])
                            want = np.take(actual['data'], indices, axis=1)
                        np.testing.assert_array_equal(actual['y'].view(np.uint32), want.view(np.uint32))
                    finally:
                        cluster.close()

    def test_shape_graph_with_metadata_gather_and_scalar_result(self):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        model = shape_composition_graph()
        program = import_onnx(model)
        inputs = {'x': np.arange(6, dtype=np.float32).reshape(2, 3)}
        expected = ReferenceEvaluator(model).run(None, inputs)[0]
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        with tempfile.TemporaryDirectory() as work:
            path = program.compile(*tools, work_dir=work, profile='mini')
            manifest = DeploymentManifest.read(path)
            topology = manifest.topology()
            cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                  program.weights.__getitem__)
            try:
                np.testing.assert_array_equal(cluster.replicas[0].invoke(inputs).outputs['y'], expected)
            finally:
                cluster.close()

    def test_branch_join_broadcast_multiple_inputs_outputs_and_external_names(self):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        model = branched_graph()
        program = import_onnx(model)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        inputs = {'left/input:0': np.arange(8, dtype=np.float32).reshape(2, 4) / 4,
                  'right/input:0': np.array([[.5, -.25, .75, 1]], np.float32)}
        expected = ReferenceEvaluator(model).run(None, inputs)
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                path = program.compile(*tools, work_dir=work, profile=profile, chip_budget=2)
                manifest = DeploymentManifest.read(path)
                topology = manifest.topology()
                admission = admit_cluster(manifest, range(topology['chips']), topology)
                cluster = BundleLoader(tools[-1]).load(admission, program.weights.__getitem__)
                try:
                    result = cluster.replicas[0].invoke(inputs)
                    for name, value in zip(program.output_names, expected):
                        np.testing.assert_array_equal(result.outputs[name], value)
                finally:
                    cluster.close()


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native tools and ISS')
class OnnxStaticComposition(unittest.TestCase):
    def test_expand_reverse_slice_pad_and_cast_compose(self):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        arrays = {'shape': np.array([2, 6], np.int64), 'starts': np.array([5], np.int64),
                  'ends': np.array([-7], np.int64), 'axes': np.array([1], np.int64),
                  'steps': np.array([-2], np.int64), 'pads': np.array([0, 1, 0, 0], np.int64),
                  'fill': np.array(-1.75, np.float32)}
        nodes = [H.make_node('Expand', ['x', 'shape'], ['expanded']),
                 H.make_node('Slice', ['expanded', 'starts', 'ends', 'axes', 'steps'], ['sliced']),
                 H.make_node('Pad', ['sliced', 'pads', 'fill'], ['padded']),
                 H.make_node('Cast', ['padded'], ['y'], to=T.INT32)]
        model = H.make_model(H.make_graph(nodes, 'static_composition',
            [H.make_tensor_value_info('x', T.FLOAT, [1, 6])],
            [H.make_tensor_value_info('y', T.INT32, [2, 4])],
            [NH.from_array(value, name) for name, value in arrays.items()]),
            opset_imports=[H.make_opsetid('', 18)])
        feeds = {'x': np.array([[-3.75, -2.5, -.75, .75, 2.5, 3.75]], np.float32)}
        expected = ReferenceEvaluator(model).run(None, feeds)[0]
        program = import_onnx(model)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work, profile=profile))
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                       program.weights.__getitem__)
                try:
                    np.testing.assert_array_equal(cluster.invoke_replica(0, feeds).outputs['y'], expected)
                finally:
                    cluster.close()
