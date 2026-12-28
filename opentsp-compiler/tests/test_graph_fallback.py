"""The functional compiler outlines dataflow without a model or decoder spine."""
import os
import unittest


class GraphAdmissionContracts(unittest.TestCase):
    def fixture(self):
        import json
        import tempfile
        from pathlib import Path
        from hashlib import sha256
        from tspc import machine, topology
        from tspc.graph import _seal
        from tspc.loader import DeploymentManifest
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        config = machine.load('mini')
        fabric = topology.dragonfly_topology(1, config.c2c['links'])
        (root/'source.mlir').write_text('''module {
          func.func @main(%x: tensor<1xf32>
            {opentsp.role="runtime", opentsp.name="x"}) -> tensor<1xf32> {
            return %x : tensor<1xf32> } }\n''')
        (root/'topology.json').write_text(json.dumps(fabric))
        artifacts = {name: sha256((root/name).read_bytes()).hexdigest()
                     for name in ('source.mlir', 'topology.json')}
        spec = {'shape': [1], 'dtype': 'f32', 'transport_dtype': 'f32'}
        data = {'version': 1, 'contract_version': '0.2', 'execution_kind': 'tensor_graph',
                'profile': 'mini', 'machine_sha256': config.sha256, 'allocation': [0],
                'required_capabilities': ['native_program_replacement', 'typed_graph_transport_v1'],
                'source': 'source.mlir', 'source_sha256': artifacts['source.mlir'],
                'topology': 'topology.json', 'artifacts': artifacts,
                'arguments': [dict(spec, id='arg:0', name='x', role='runtime')],
                'nodes': [], 'outputs': ['arg:0'], 'output_specs': [spec], 'output_names': ['y']}
        from tspc._graph_contract import execution_record
        data.update(index_outputs=[], normalized='source.mlir', normalized_sha256=artifacts['source.mlir'],
                    execution_record='execution.json')
        (root/'execution.json').write_text(json.dumps(execution_record(data)))
        artifacts['execution.json'] = sha256((root/'execution.json').read_bytes()).hexdigest()
        data['contract_sha256'] = _seal(data)
        return DeploymentManifest(root, data), fabric

    def test_graph_allocation_rejects_resealed_boolean_and_float_chip_ids(self):
        from copy import deepcopy
        from tspc.graph import _seal
        from tspc.loader import DeploymentManifest, admit_cluster
        from tspc.faults import AdmissionError
        bundle, fabric = self.fixture()
        self.assertEqual(admit_cluster(bundle, range(1), fabric).allocation, (0,))
        for value in (False, 0.0):
            data = deepcopy(bundle.data)
            data['allocation'] = [value]
            data['contract_sha256'] = _seal(data)
            with self.subTest(value=repr(value)), self.assertRaises(AdmissionError):
                admit_cluster(DeploymentManifest(bundle.root, data), [0], fabric)

    def test_allocated_chip_ids_require_unique_nonnegative_integers(self):
        from tspc.loader import admit_cluster
        from tspc.faults import AdmissionError
        bundle, fabric = self.fixture()
        self.assertEqual(admit_cluster(bundle, iter([0]), fabric).allocation, (0,))
        for chips in ([False], [0.0], [0, 0], [], [-1]):
            with self.subTest(chips=chips), self.assertRaises(AdmissionError):
                admit_cluster(bundle, chips, fabric)

    def test_view_only_graph_validates_topology_without_child_kernels(self):
        import json
        from copy import deepcopy
        from hashlib import sha256
        from tspc.graph import _seal
        from tspc.loader import DeploymentManifest, admit_cluster
        from tspc.faults import AdmissionError
        bundle, fabric = self.fixture()
        malformed = [dict(fabric, chips=value) for value in (True, 1.0)]
        malformed += [dict(fabric, links=[{'a': endpoint, 'b': [0, 1]}])
                      for endpoint in ([False, 0], [0.0, 0], [0, False], [0, 0.0], [1, 0], [0, -1])]
        for index, invalid in enumerate(malformed):
            data = deepcopy(bundle.data)
            (bundle.root/'topology.json').write_text(json.dumps(invalid))
            data['artifacts']['topology.json'] = sha256((bundle.root/'topology.json').read_bytes()).hexdigest()
            data['contract_sha256'] = _seal(data)
            with self.subTest(case=index), self.assertRaises(AdmissionError):
                admit_cluster(DeploymentManifest(bundle.root, data), [0], invalid)


class GraphTopologyContracts(unittest.TestCase):
    def test_onnx_public_compile_forwards_the_supplied_topology(self):
        from unittest.mock import patch
        from tspc.onnx import OnnxProgram
        program = OnnxProgram('source', {}, ('x',), ('y',), {'x': (2,)}, (), {})
        with patch('tspc.tensor.compile_tensor_program', return_value='compiled') as compile:
            self.assertEqual(program.compile('opt', 'sched', 'asm', work_dir='work',
                chip_budget=2, topology_path='custom.json'), 'compiled')
            self.assertEqual(compile.call_args.kwargs['topology_path'], 'custom.json')

    def test_custom_topology_reaches_functional_mode_and_auto_fallback(self):
        from unittest.mock import patch
        from tspc.tensor import compile_tensor_program, TensorTransportRequired
        for mode in ('functional', 'auto'):
            with self.subTest(mode=mode), patch('tspc.tensor._compile_tensor_program',
                    side_effect=TensorTransportRequired('typed transport')), \
                    patch('tspc.graph.compile_tensor_graph', return_value='compiled') as fallback:
                result = compile_tensor_program('source', 'opt', 'sched', 'asm', work_dir='work',
                    chip_budget=2, topology_path='custom.json', compilation_mode=mode)
                self.assertEqual(result, 'compiled')
                self.assertEqual(fallback.call_args.kwargs['topology_path'], 'custom.json')

    def test_functional_graph_seals_and_reuses_custom_topology_for_all_kernels(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from tspc.graph import compile_tensor_graph
        from tspc.topology import dragonfly_topology
        custom = dragonfly_topology(2)
        # A legal alternate pair of physical ports must survive the fallback.
        custom['links'] = [{'a': [0, 3], 'b': [1, 5]}]
        graph = {'outputs': ['node:0:0'], 'nodes': [{'id': 0, 'source': 'kernel'}],
                 'arguments': [], 'normalized_ir': 'mock', 'source_sha256': '', 'normalized_sha256': '',
                 'output_specs': []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_topology = root/'custom.json'
            source_topology.write_text(json.dumps(custom))
            def compile_kernel(*args, **kwargs):
                self.assertEqual(json.loads(Path(kwargs['topology_path']).read_text()), custom)
                self.assertEqual(kwargs['chip_budget'], 2)
                output = Path(kwargs['work_dir'])/'deployment.json'
                output.parent.mkdir(parents=True)
                output.write_text('{}')
                return output
            with patch('tspc._graph_contract.verify_wiring'), patch('tspc.graph.outline_tensor_graph', return_value=graph), \
                    patch('tspc.tensor.compile_tensor_program', side_effect=compile_kernel):
                target = compile_tensor_graph('source', 'opt', 'sched', 'asm', work_dir=root/'out',
                    profile='mini', chip_budget=3, topology_path=source_topology)
            manifest = json.loads(target.read_text())
            self.assertEqual(json.loads((target.parent/manifest['topology']).read_text()), custom)
            self.assertEqual(manifest['allocation'], [0, 1])

    def test_custom_allocation_cannot_exceed_chip_budget(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from tspc.graph import compile_tensor_graph
        from tspc.topology import dragonfly_topology
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'topology.json'
            path.write_text(json.dumps(dragonfly_topology(3)))
            with patch('tspc.graph.outline_tensor_graph') as outline:
                with self.assertRaisesRegex(ValueError, 'chip_budget'):
                    compile_tensor_graph('source', 'opt', 'sched', 'asm', work_dir=root/'out',
                        profile='mini', chip_budget=2, topology_path=path)
                outline.assert_not_called()


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native canonicalization and MLIR bindings')
class GraphOutlining(unittest.TestCase):
    def test_branch_predicate_and_shared_weight_have_typed_kernel_edges(self):
        from tspc.graph import outline_tensor_graph
        source = '''module { func.func @main(
          %x: tensor<2x3xf32> {opentsp.name="input/x", opentsp.role="runtime"},
          %w: tensor<1x3xf32> {opentsp.name="shared/w", opentsp.role="weight"})
          -> (tensor<2x3xf32>, tensor<2x3xi32>) {
          %b = stablehlo.broadcast_in_dim %w, dims = [0, 1] : (tensor<1x3xf32>) -> tensor<2x3xf32>
          %s = stablehlo.add %x, %b : tensor<2x3xf32>
          %z = stablehlo.constant dense<0.0> : tensor<2x3xf32>
          %p = stablehlo.compare LT, %s, %z, FLOAT : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xi1>
          %r = stablehlo.select %p, %x, %s : tensor<2x3xi1>, tensor<2x3xf32>
          %i = stablehlo.convert %p : (tensor<2x3xi1>) -> tensor<2x3xi32>
          return %r, %i : tensor<2x3xf32>, tensor<2x3xi32> } }'''
        graph = outline_tensor_graph(source, os.environ['TSPC_OPT'])
        self.assertEqual([a['name'] for a in graph['arguments']], ['input/x', 'shared/w'])
        known = {a['id'] for a in graph['arguments']}
        has_predicate = False
        for node in graph['nodes']:
            self.assertTrue(set(node['inputs']) <= known)
            self.assertFalse(set(node['outputs']) & known)
            known.update(node['outputs'])
            has_predicate |= any(value['dtype'] == 'i1' and value['transport_dtype'] == 'i32'
                                 for value in node['output_specs'])
            self.assertIn('func.func @main', node['source'])
            self.assertNotIn('model_family', node)
        self.assertTrue(has_predicate)
        self.assertEqual(len(graph['outputs']), 2)
        self.assertTrue(set(graph['outputs']) <= known)

    def test_stateful_input_is_not_silently_treated_as_stateless(self):
        from tspc.graph import outline_tensor_graph
        source = '''module { func.func @main(%state: tensor<2x3xf32>
          {opentsp.name="state", opentsp.role="state"}) -> tensor<2x3xf32> {
          return %state : tensor<2x3xf32> } }'''
        with self.assertRaisesRegex(ValueError, 'stateless'):
            outline_tensor_graph(source, os.environ['TSPC_OPT'])


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class GraphExecution(unittest.TestCase):
    def test_same_type_rewiring_refuses_before_loading(self):
        import tempfile
        from copy import deepcopy
        from tspc.faults import AdmissionError
        from tspc.graph import compile_tensor_graph, _seal
        from tspc.loader import DeploymentManifest, admit_cluster
        source = """module {
            func.func @main(%x: tensor<2xf32> {opentsp.name="x",opentsp.role="runtime"},
                            %y: tensor<2xf32> {opentsp.name="y",opentsp.role="runtime"}) -> tensor<2xf32> {
              %z = stablehlo.subtract %x, %y : tensor<2xf32>
              return %z : tensor<2xf32>
            }}"""
        with tempfile.TemporaryDirectory() as directory:
            tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
            m = DeploymentManifest.read(compile_tensor_graph(source, *tools, profile='mini', work_dir=directory))
            from tspc.artifact_cache import artifact_key
            from tspc.loader import BundleLoader
            admitted = admit_cluster(m, [0], m.topology(), expected_execution_sha256=artifact_key(m.data))
            with self.assertRaises(AdmissionError):
                admit_cluster(m, [0], m.topology(), expected_execution_sha256='0'*64)
            for rank in (False, 0.0):
                with self.assertRaises(AdmissionError):
                    BundleLoader(tools[-1]).load(admitted, {}.__getitem__, dp_rank=rank)
            for mutation in ('reverse', 'bypass', 'op', 'names'):
                data = deepcopy(m.data)
                node, = data['nodes']
                if mutation == 'reverse':
                    node['inputs'].reverse()
                    for edge, item in zip(node['inputs'], node['input_specs']):
                        item['value'] = edge
                elif mutation == 'bypass':
                    data['outputs'][0] = node['inputs'][0]
                elif mutation == 'op':
                    node['op'] = 'stablehlo.add'
                else:
                    data['output_names'][0] = 'unexpected'
                data['contract_sha256'] = _seal(data)
                with self.subTest(mutation=mutation), self.assertRaises(AdmissionError):
                    admit_cluster(DeploymentManifest(m.root, data), [0], m.topology())


    def test_custom_graph_ports_require_a_topology_aware_driver_before_provisioning(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from tspc.graph import compile_tensor_graph
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        from tspc.faults import AdmissionError
        source = '''module { func.func @main(%x: tensor<2xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<2xf32> {
          %n = stablehlo.negate %x : tensor<2xf32>
          return %n : tensor<2xf32> } }'''
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/'topology.json'
            path.write_text(json.dumps({'chips': 2, 'links': [{'a': [0, 3], 'b': [1, 5]}]}))
            manifest = DeploymentManifest.read(compile_tensor_graph(source, *tools, work_dir=work,
                profile='mini', chip_budget=2, topology_path=path))
            admission = admit_cluster(manifest, range(2), manifest.topology())
            with patch('tspc.iss.load_binding', side_effect=AssertionError('provisioned a wrong fabric')):
                with self.assertRaisesRegex(AdmissionError, 'topology-aware driver'):
                    BundleLoader(tools[-1]).load(admission, {})

    def test_functional_graph_reuses_one_device_for_branches_and_predicates(self):
        import tempfile
        import numpy as np
        from tspc.graph import compile_tensor_graph
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        from tspc import iss, machine
        from tspc.graph import _seal
        from tspc.faults import AdmissionError, DeviceFault
        from copy import deepcopy
        source = '''module { func.func @main(%x: tensor<2x3xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> (tensor<2x3xf32>, tensor<2x3xi32>) {
          %z = stablehlo.constant dense<0.0> : tensor<2x3xf32>
          %n = stablehlo.negate %x : tensor<2x3xf32>
          %p = stablehlo.compare LT, %x, %z, FLOAT : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xi1>
          %r = stablehlo.select %p, %n, %x : tensor<2x3xi1>, tensor<2x3xf32>
          %i = stablehlo.convert %p : (tensor<2x3xi1>) -> tensor<2x3xi32>
          return %r, %i : tensor<2x3xf32>, tensor<2x3xi32> } }'''
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        created = []
        def driver(profile, chips, topology, **options):
            created.append((profile, chips, topology))
            class TrackedDevice:
                def __init__(self):
                    self.inner = iss.load_binding().System(profile, len(chips), **options)
                    self.loads, self.closes, self.fail_at = 0, 0, None
                def replace_objects(self, objects):
                    self.loads += 1
                    if self.loads == self.fail_at:
                        raise RuntimeError('injected phase programming fault')
                    return self.inner.replace_objects(objects)
                def close(self):
                    self.closes += 1
                    self.inner = None
                def __getattr__(self, name):
                    return getattr(self.inner, name)
            return TrackedDevice()
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                before = len(created)
                import json
                from pathlib import Path
                from tspc.topology import dragonfly_topology
                supplied_topology = Path(work)/'supplied-topology.json'
                supplied_topology.write_text(json.dumps(dragonfly_topology(2, machine.load(profile).c2c['links'])))
                manifest = DeploymentManifest.read(compile_tensor_graph(source, *tools, work_dir=work,
                    profile=profile, chip_budget=2, output_names=['abs', 'negative'], topology_path=supplied_topology))
                topology = manifest.topology()
                admission = admit_cluster(manifest, range(topology['chips']), topology)
                # Re-sealed semantic mutations must fail without provisioning.
                for mutation in ('producer', 'edge_type', 'role', 'kernel_signature', 'required_capability'):
                    bad = deepcopy(manifest.data)
                    item = next(n for n in bad['nodes'] if n['inputs'])
                    if mutation == 'producer': item['inputs'][0] = 'node:999:0'
                    elif mutation == 'edge_type': item['input_specs'][0]['shape'] = [6]
                    elif mutation == 'role': item['input_specs'][0]['role'] = 'weight'
                    elif mutation == 'kernel_signature': item['output_specs'][0]['shape'] = [6]
                    else: bad.setdefault('required_capabilities', []).append('unimplemented_graph_behavior')
                    bad['contract_sha256'] = _seal(bad)
                    with self.subTest(mutation=mutation), self.assertRaises(AdmissionError):
                        admit_cluster(DeploymentManifest(manifest.root, bad), range(topology['chips']), topology)
                self.assertEqual(len(created), before)
                cluster = BundleLoader(tools[-1]).load(admission, {}, driver)
                try:
                    self.assertEqual(len(created), before+1)
                    self.assertEqual(created[-1][1], (0, 1))
                    for x in (np.array([[-3., 2., -1.], [0., 4., -5.]], np.float32),
                              np.array([[9., -8., 7.], [-6., -5., 4.]], np.float32)):
                        actual = cluster.replicas[0].invoke({'x': x}).outputs
                        np.testing.assert_array_equal(actual['abs'], np.abs(x))
                        np.testing.assert_array_equal(actual['negative'], (x < 0).astype(np.int32))
                    device = cluster.device
                    sentinel = bytes(range(machine.load(profile).vlanes)) if profile == 'mini' else bytes([0xA5])*machine.load(profile).vlanes
                    address = machine.load(profile).words-1
                    device.write_words(1, 0, address, sentinel)
                    objects = [cluster.images[0].objects[i] for i in range(2)]
                    for invalid in (objects[:1], [b'bad object', objects[1]]):
                        with self.assertRaises(ValueError):
                            device.replace_objects(invalid)
                        self.assertEqual(device.read_words(1, 0, address, 1), sentinel)
                    device.replace_objects(objects)
                    self.assertEqual(device.read_words(1, 0, address, 1), sentinel)
                    # The first phase executes, then programming the next fails.
                    device.fail_at = device.loads+2
                    with self.assertRaises(DeviceFault) as fault:
                        cluster.invoke({'x': x})
                    self.assertFalse(fault.exception.pre_side_effect)
                    self.assertEqual(device.closes, 1)
                    with self.assertRaises(DeviceFault):
                        cluster.invoke({'x': x})
                finally:
                    cluster.close()
                    cluster.close()
                self.assertEqual(device.closes, 1)


class AutomaticFallbackPolicy(unittest.TestCase):
    def test_native_failure_uses_functional_route_and_preserves_diagnostic(self):
        from unittest.mock import patch
        from tspc.compilation import NativeCompilationError
        from tspc.tensor import compile_tensor_program
        error = NativeCompilationError(['scheduler'], 1, '', 'paging search exhausted')
        with patch('tspc.tensor._compile_tensor_program', side_effect=error), \
             patch('tspc.graph.compile_tensor_graph', return_value='graph/deployment.json') as fallback:
            self.assertEqual(compile_tensor_program('source', 'opt', 'sched', 'asm', work_dir='work'),
                             'graph/deployment.json')
            self.assertIs(fallback.call_args.kwargs['optimized_failure'], error)
            with self.assertRaises(NativeCompilationError):
                compile_tensor_program('source', 'opt', 'sched', 'asm', work_dir='work', compilation_mode='optimized')
            self.assertEqual(fallback.call_count, 1)


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class LogicalGraphPorts(unittest.TestCase):
    def test_public_half_byte_and_predicate_io_uses_lossless_device_transport(self):
        import tempfile
        import numpy as np
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        source = '''module { func.func @main(
          %x: tensor<1x5xf16> {opentsp.name="half", opentsp.role="runtime"},
          %i: tensor<1x5xi8> {opentsp.name="byte", opentsp.role="runtime"},
          %p: tensor<1x5xi1> {opentsp.name="flag", opentsp.role="runtime"})
          -> (tensor<1x5xf16>, tensor<1x5xi8>, tensor<1x5xi1>) {
          %zero = stablehlo.constant dense<0.0> : tensor<1x5xf16>
          %y = stablehlo.select %p, %x, %zero : tensor<1x5xi1>, tensor<1x5xf16>
          %b = stablehlo.reverse %i, dims = [1] : tensor<1x5xi8>
          return %y, %b, %p : tensor<1x5xf16>, tensor<1x5xi8>, tensor<1x5xi1> } }'''
        feeds = {'half': np.array([[-0., .00006103515625, -2., 65504., 1.]], np.float16),
                 'byte': np.array([[-128, -1, 0, 1, 127]], np.int8),
                 'flag': np.array([[True, False, True, True, False]], np.bool_)}
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(compile_tensor_program(source, *tools, work_dir=work, profile=profile))
                self.assertEqual(manifest.data['execution_kind'], 'tensor_graph')
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology), {})
                try:
                    variants = [feeds, dict(feeds,
                        half=np.array([[0x8000, 0x0001, 0x7e07, 0xfe13, 0x7d05]], np.uint16).view(np.float16),
                        flag=np.array([[True, True, True, True, True]], np.bool_))]
                    for variant in variants:
                        outputs = cluster.invoke_replica(0, variant).outputs
                        expected = [np.where(variant['flag'], variant['half'], np.float16(0)),
                                    variant['byte'][:, ::-1], variant['flag']]
                        for index, value in enumerate(expected):
                            actual = outputs[f'output_{index}']
                            self.assertEqual(actual.dtype, value.dtype)
                            np.testing.assert_array_equal(actual.view(np.uint8), np.ascontiguousarray(value).view(np.uint8))
                finally:
                    cluster.close()

    def test_half_scalar_broadcast_preserves_sign_and_nan_payload(self):
        import tempfile
        import numpy as np
        from tspc import machine
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            lanes = machine.load(profile).vlanes
            source = f'''module {{ func.func @main(%x: tensor<1x{lanes+2}xf16>
              {{opentsp.name="x", opentsp.role="runtime"}}) -> tensor<1x{lanes+1}xf16> {{
              %v = stablehlo.slice %x [0:1, {lanes+1}:{lanes+2}] : (tensor<1x{lanes+2}xf16>) -> tensor<1x1xf16>
              %r = stablehlo.broadcast_in_dim %v, dims = [0, 1] : (tensor<1x1xf16>) -> tensor<1x{lanes+1}xf16>
              return %r : tensor<1x{lanes+1}xf16> }} }}'''
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(compile_tensor_program(source, *tools, work_dir=work, profile=profile))
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology), {})
                try:
                    for bits in (0x8000, 0x0001, 0x7e07, 0xfe13, 0x7d05):
                        values = np.zeros((1, lanes+2), np.uint16)
                        values[0, -1] = bits
                        actual = cluster.invoke_replica(0, {'x': values.view(np.float16)}).outputs['output_0']
                        np.testing.assert_array_equal(actual.view(np.uint16), np.full((1, lanes+1), bits, np.uint16))
                finally:
                    cluster.close()

    def test_half_arithmetic_rounds_each_source_operation(self):
        import tempfile
        import numpy as np
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        source = '''module { func.func @main(
          %x: tensor<1x9xf16> {opentsp.name="x", opentsp.role="runtime"},
          %y: tensor<1x9xf16> {opentsp.name="y", opentsp.role="runtime"}) -> tensor<1x9xf16> {
          %p = stablehlo.multiply %x, %y : tensor<1x9xf16>
          %s = stablehlo.add %p, %y : tensor<1x9xf16>
          return %s : tensor<1x9xf16> } }'''
        x = np.array([[-3.75, -.3333, -.000061, 0., .3333, 1.001, 7.5, 2048., 65504.]], np.float16)
        y = np.array([[.3333, 1.001, -.5, .25, -.3333, .3333, 1.001, .3333, .5]], np.float16)
        product = (x.astype(np.float32)*y.astype(np.float32)).astype(np.float16)
        expected = (product.astype(np.float32)+y.astype(np.float32)).astype(np.float16)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(compile_tensor_program(source, *tools, work_dir=work, profile=profile))
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology), {})
                try:
                    actual = cluster.invoke_replica(0, {'x': x, 'y': y}).outputs['output_0']
                    np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))
                finally:
                    cluster.close()

    def test_half_literals_preserve_declared_nan_payload_bits(self):
        import tempfile
        import numpy as np
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        source = '''module { func.func @main() -> tensor<1x6xf16> {
          %a = stablehlo.constant dense<0x7E07> : tensor<1x3xf16>
          %b = stablehlo.constant dense<0xFE13> : tensor<1x3xf16>
          %r = stablehlo.concatenate %a, %b, dim = 1 : (tensor<1x3xf16>, tensor<1x3xf16>) -> tensor<1x6xf16>
          return %r : tensor<1x6xf16> } }'''
        expected = np.array([[0x7e07]*3+[0xfe13]*3], np.uint16)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(compile_tensor_program(source, *tools, work_dir=work, profile=profile))
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology), {})
                try:
                    actual = cluster.invoke_replica(0, {}).outputs['output_0']
                    np.testing.assert_array_equal(actual.view(np.uint16), expected)
                finally:
                    cluster.close()
