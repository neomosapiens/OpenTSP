"""General contraction geometries use independent exact binary source oracles."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import test_static_tensor_ops as tensor_tests
tensor = tensor_tests.tensor

@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class GeneralDot(unittest.TestCase):
    run_graph = tensor_tests.StaticTensorOps.run_graph

    def test_unit_contraction_native_lowering_scales_with_output_vectors(self):
        rows, columns, lanes = 200, 300, 320
        source = f'''module {{ func.func @main(
            %rx: tensor<1x{rows}xf32> {{opentsp.role="runtime", opentsp.name="x"}},
            %rw: tensor<1x{columns}xf32> {{opentsp.role="runtime", opentsp.name="w"}})
            -> tensor<1x{rows*columns}xf32> {{
          %x = stablehlo.reshape %rx : (tensor<1x{rows}xf32>) -> tensor<{rows}x1xf32>
          %w = stablehlo.reshape %rw : (tensor<1x{columns}xf32>) -> tensor<{columns}x1xf32>
          %product = stablehlo.dot_general %x, %w, contracting_dims = [1] x [1]
            : (tensor<{rows}x1xf32>, tensor<{columns}x1xf32>) -> tensor<{rows}x{columns}xf32>
          %flat = stablehlo.reshape %product : (tensor<{rows}x{columns}xf32>) -> tensor<1x{rows*columns}xf32>
          return %flat : tensor<1x{rows*columns}xf32> }} }}'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=ref',
            '--tspc-lower-general=machine=ref'], input=source, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        input_vectors = (rows+lanes-1)//lanes+(columns+lanes-1)//lanes
        output_vectors = (rows*columns+lanes-1)//lanes
        self.assertLess(len(result.stdout.splitlines()), 32*(rows+input_vectors+output_vectors),
                        'a single-term dot must not expand into a vector reduction for every scalar result')

    def test_preserved_large_f32_unit_contraction_executes_against_onnx(self):
        from hashlib import sha256
        from onnx.reference import ReferenceEvaluator
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        root = Path(__file__).parent/'fixtures/large-f32-outer'
        identities = {'case.onnx': '896f50237e18907f6ddd151fce043393ac0e54eea969d365635b34f366c9e023',
                      'feeds.npz': '01a92e6c455bfe2ffbd22f3737e1b1391dc2de9bea67064cb3bb55f218fd680e',
                      'expected.npz': '6ffa95843c16de6f738e916f5256da2db93838a10c32463958ca925a58e0649e'}
        for name, identity in identities.items():
            self.assertEqual(sha256((root/name).read_bytes()).hexdigest(), identity)
        with np.load(root/'feeds.npz', allow_pickle=False) as archive:
            feeds = {name: archive[name].copy() for name in archive.files}
        with np.load(root/'expected.npz', allow_pickle=False) as archive:
            expected = {name: archive[name].copy() for name in archive.files}
        program = import_onnx(root/'case.onnx')
        source_outputs = ReferenceEvaluator(str(root/'case.onnx')).run(None, feeds)
        for name, value in zip(program.output_names, source_outputs, strict=True):
            np.testing.assert_array_equal(value, expected[name])
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for mode in ('auto', 'functional'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work,
                    profile='ref', chip_budget=3, compilation_mode=mode))
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                       program.weights.__getitem__)
                try:
                    with patch.object(ReferenceEvaluator, 'run', side_effect=AssertionError('online host model work')):
                        result = cluster.invoke_replica(0, feeds)
                    self.assertGreater(result.cycles, 0)
                    self.assertEqual(set(result.outputs), set(expected))
                    for name, value in result.outputs.items():
                        self.assertEqual(value.dtype, expected[name].dtype)
                        np.testing.assert_array_equal(value.view(np.uint32), expected[name].view(np.uint32))
                finally:
                    cluster.close()

    def test_unit_contraction_preserves_precision_and_positive_zero_accumulation(self):
        for dtype in ('f32', 'f16'):
            host = np.float32 if dtype == 'f32' else np.float16
            left = np.array([-0., 2.**(-149 if dtype == 'f32' else -24),
                             2.**100 if dtype == 'f32' else 65504., -1., np.inf, np.nan], host)
            right = np.array([1., -2., 0., -.5], host)
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                expected = (left.astype(np.float64)[:, None]*right.astype(np.float64)[None]).astype(np.float32)
                expected = (expected+np.float32(0)).astype(host).astype(np.float32)
            expected[np.isnan(expected)] = np.float32(np.nan)
            body = f'''%x = stablehlo.reshape %rx : (tensor<1x6x{dtype}>) -> tensor<6x1x{dtype}>
                %w = stablehlo.reshape %rw : (tensor<1x4x{dtype}>) -> tensor<4x1x{dtype}>
                %product = stablehlo.dot_general %x, %w, contracting_dims = [1] x [1]
                  : (tensor<6x1x{dtype}>, tensor<4x1x{dtype}>) -> tensor<6x4x{dtype}>'''
            body += ('\n%value = stablehlo.convert %product : (tensor<6x4xf16>) -> tensor<6x4xf32>'
                     if dtype == 'f16' else '\n%value = stablehlo.reshape %product : (tensor<6x4xf32>) -> tensor<6x4xf32>')
            for profile in ('mini', 'ref'):
                for route in ('plain', 'sharded'):
                    with self.subTest(dtype=dtype, profile=profile, route=route):
                        self.run_graph(body, [('rx', (1, 6), 'runtime', dtype), ('rw', (1, 4), 'runtime', dtype)],
                            {'rx': left[None], 'rw': right[None]}, expected, profile, route)
                        if dtype == 'f32' and profile == 'mini' and route == 'plain':
                            # Execute two wrong native candidates to establish
                            # that this fixture detects the relevant faults.
                            no_zero = '''%x = stablehlo.reshape %rx : (tensor<1x6xf32>) -> tensor<6x1xf32>
                                %w = stablehlo.reshape %rw : (tensor<1x4xf32>) -> tensor<1x4xf32>
                                %xb = stablehlo.broadcast_in_dim %x, dims = [0, 1]
                                  : (tensor<6x1xf32>) -> tensor<6x4xf32>
                                %wb = stablehlo.broadcast_in_dim %w, dims = [0, 1]
                                  : (tensor<1x4xf32>) -> tensor<6x4xf32>
                                %value = stablehlo.multiply %xb, %wb : tensor<6x4xf32>'''
                            narrowed = '''%half = stablehlo.convert %rx : (tensor<1x6xf32>) -> tensor<1x6xf16>
                                %rounded = stablehlo.convert %half : (tensor<1x6xf16>) -> tensor<1x6xf32>
                                '''+body.replace('%rx', '%rounded')
                            for wrong in (no_zero, narrowed):
                                with self.assertRaisesRegex(AssertionError, 'Arrays are not equal'):
                                    self.run_graph(wrong, [('rx', (1, 6), 'runtime'), ('rw', (1, 4), 'runtime')],
                                        {'rx': left[None], 'rw': right[None]}, expected, profile, route)

    def test_f32_contraction_preserves_values_outside_f16_domain(self):
        x = np.array([[1.e10, 1.e-10, 1.0001]], np.float32)
        weights = np.eye(3, dtype=np.float32)
        body = '''%value = stablehlo.dot_general %x, %w, contracting_dims = [1] x [1]
          : (tensor<1x3xf32>, tensor<3x3xf32>) -> tensor<1x3xf32>'''
        for profile in ('mini', 'ref'):
            for role in ('runtime', 'weight'):
                with self.subTest(profile=profile, role=role):
                    if role == 'runtime':
                        runtime_body = ('%w = stablehlo.reshape %raw_w : (tensor<1x9xf32>) -> tensor<3x3xf32>\n'+body)
                        self.run_graph(runtime_body, [('x', x.shape, 'runtime'), ('raw_w', (1, 9), role)],
                                       {'x': x, 'raw_w': weights.reshape(1, -1)}, x, profile, 'plain')
                    else:
                        self.run_graph(body, [('x', x.shape, 'runtime'), ('w', weights.shape, role)],
                                       {'x': x, 'w': weights}, x, profile, 'plain')

    def test_contracting_geometry(self):
        geometries = [
            ((1,2,1),(3,1),(),(),(2,),(1,),'bik,jk->bij'),
            ((2,3,1),(1,4,3),(1,),(2,),(2,),(0,),'ibk,kjb->bij'),
            ((2,1,3,1),(1,4,3,1),(2,),(2,),(1,3),(0,3),'ikbl,kjbl->bij'),
            ((2,3,4),(3,4,2),(),(),(1,2),(0,1),'ikl,klj->ij'),
            ((2,3,4),(4,5,3),(1,),(2,),(2,),(0,),'ibk,kjb->bij'),
            ((1,2),(3,),(),(),(),(),'bi,j->bij'),
            ((2,2,3,4),(4,2,5,3),(1,),(1,),(2,3),(3,0),'ibkl,lbjk->bij'),
            ((1,2,3),(1,2,3),(0,),(0,),(1,2),(1,2),'bik,bik->b'),
        ]
        for ls,rs,lb,rb,lc,rc,equation in geometries:
            x=((np.arange(np.prod(ls))%5-2)/4).astype(np.float32).reshape(ls)
            w=((np.arange(np.prod(rs))%7-3)/8).astype(np.float32).reshape(rs)
            expected=np.einsum(equation,x.astype(np.float64),w.astype(np.float64)).astype(np.float32)
            # The named-tensor ABI flattens each input into one wave row.
            body=f'''%x = stablehlo.reshape %rx : (tensor<1x{x.size}xf32>) -> {tensor(ls)}
                %w = stablehlo.reshape %rw : (tensor<1x{w.size}xf32>) -> {tensor(rs)}
                %value = stablehlo.dot_general %x, %w, batching_dims = {list(lb)} x {list(rb)},
                contracting_dims = {list(lc)} x {list(rc)} : ({tensor(ls)}, {tensor(rs)}) -> {tensor(expected.shape)}'''
            for profile in ('mini','ref'):
                for route in ('plain','sharded'):
                    with self.subTest(ls=ls,rs=rs,profile=profile,route=route):
                        self.run_graph(body,[('rx',(1,x.size),'runtime'),('rw',(1,w.size),'runtime')],
                                       {'rx':x.reshape(1,-1),'rw':w.reshape(1,-1)},expected,profile,route)

    def test_dot_precision_must_not_be_ignored(self):
        source='''module { func.func @main(%x: tensor<1x3xf32> {opentsp.role="runtime",opentsp.name="x"},
              %w: tensor<2x3xf32> {opentsp.role="weight",opentsp.name="w"}) -> tensor<1x2xf32> {
            %r = stablehlo.dot_general %x, %w, contracting_dims = [1] x [1],
              precision = [HIGH, HIGH] : (tensor<1x3xf32>, tensor<2x3xf32>) -> tensor<1x2xf32>
            return %r : tensor<1x2xf32> } }'''
        for route in ('--tspc-legalize-tensors','--tspc-lower-general=machine=mini'):
            result=subprocess.run([os.environ['TSPC_OPT'],'--tspc-machine=mini',route],input=source,text=True,capture_output=True)
            with self.subTest(route=route):
                self.assertNotEqual(result.returncode,0,result.stdout)
                self.assertIn('DEFAULT dot precision',result.stderr)

    def test_explicit_dot_algorithm_is_rejected(self):
        source = '''module { func.func @main(%x: tensor<1x3xf32> {opentsp.role="runtime",opentsp.name="x"},
              %w: tensor<2x3xf32> {opentsp.role="weight",opentsp.name="w"}) -> tensor<1x2xf32> {
            %r = "stablehlo.dot_general"(%x, %w) {
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]>,
              algorithm = #stablehlo.dot_algorithm<lhs_precision_type = f32, rhs_precision_type = f32,
                accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1,
                num_primitive_operations = 1, allow_imprecise_accumulation = false>
            } : (tensor<1x3xf32>, tensor<2x3xf32>) -> tensor<1x2xf32>
            return %r : tensor<1x2xf32> } }'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-legalize-tensors'],
                                input=source, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('explicit dot algorithms are unsupported', result.stderr)

    def test_normalization_is_structural_without_a_tensor_volume_cutoff(self):
        source = '''module { func.func @main(%x: tensor<1x200xf32>, %w: tensor<300x1xf32>)
            -> tensor<1x200x300x1xf32> {
          %r = stablehlo.dot_general %x, %w, contracting_dims = [] x []
            : (tensor<1x200xf32>, tensor<300x1xf32>) -> tensor<1x200x300x1xf32>
          return %r : tensor<1x200x300x1xf32> } }'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-legalize-tensors'],
                                input=source, text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('tensor<1x200x300xf32>', result.stdout)
        self.assertLess(result.stdout.count('stablehlo.'), 32, 'normalization expanded with tensor volume')

    def test_f16_dot_result_is_rounded(self):
        x=np.array([[1.25, .5, 2.]],np.float32)
        w=np.array([[.333251953125,.66650390625,.125]],np.float32)
        expected=(x.astype(np.float64)@w.astype(np.float64).T).astype(np.float16).astype(np.float32)
        body='''%h = stablehlo.convert %x : (tensor<1x3xf32>) -> tensor<1x3xf16>
          %w16 = stablehlo.convert %w : (tensor<1x3xf32>) -> tensor<1x3xf16>
          %r = stablehlo.dot_general %h, %w16, contracting_dims = [1] x [1]
            : (tensor<1x3xf16>, tensor<1x3xf16>) -> tensor<1x1xf16>
          %value = stablehlo.convert %r : (tensor<1x1xf16>) -> tensor<1x1xf32>'''
        for profile in ('mini','ref'):
            for route in ('plain','sharded'):
                with self.subTest(profile=profile,route=route):
                    self.run_graph(body,[('x',x.shape,'runtime'),('w',w.shape,'runtime')],{'x':x,'w':w},expected,profile,route)

if __name__=='__main__':unittest.main()
