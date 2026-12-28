"""Outlined kernels retain only their live decomposition functions."""
import os
import subprocess
import unittest


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native source normalization and MLIR bindings')
class GraphSymbolClosure(unittest.TestCase):
    def test_repeated_lookup_graph_does_not_duplicate_all_decompositions_per_kernel(self):
        from onnx import helper as H, TensorProto as T
        from tspc.onnx import import_onnx
        from tspc.graph import outline_tensor_graph
        count, nodes, results = 32, [], []
        for index in range(count):
            bias, table, result = f'bias{index}', f'table{index}', f'result{index}'
            nodes.extend([H.make_node('Constant', [], [bias], value_float=index/32),
                          H.make_node('Add', ['table', bias], [table]),
                          H.make_node('Gather', [table, 'indices'], [result], axis=0)])
            results.append(result)
        nodes.append(H.make_node('Concat', results, ['out'], axis=0))
        model = H.make_model(H.make_graph(nodes, 'lookup_fanout',
            [H.make_tensor_value_info('table', T.FLOAT, [4, 3]),
             H.make_tensor_value_info('indices', T.INT32, [1])],
            [H.make_tensor_value_info('out', T.FLOAT, [count, 3])]),
            opset_imports=[H.make_opsetid('', 18)])
        graph = outline_tensor_graph(import_onnx(model).source, os.environ['TSPC_OPT'], profile='mini')
        lookups = [node for node in graph['nodes'] if node.get('semantic_name') == 'opentsp.read_rows']
        self.assertEqual(len(lookups), count)
        self.assertEqual(graph['helper_clones'], count)
        self.assertEqual(len(graph['nodes']), 225)
        for node in graph['nodes']:
            with self.subTest(node=node['id'], op=node['op']):
                expected = int(node.get('semantic_name') == 'opentsp.read_rows')
                self.assertEqual(node['source'].count('func.func private'), expected)

    def test_live_decomposition_survives_while_unrelated_public_exports_are_not_kernel_roots(self):
        from tspc.graph import outline_tensor_graph
        from mlir import ir
        from mlir.dialects import stablehlo
        source = '''module {
          func.func private @live(%x: tensor<1x3xf32>) -> tensor<1x3xf32> {
            %r = stablehlo.add %x, %x : tensor<1x3xf32>
            return %r : tensor<1x3xf32>
          }
          func.func @unrelated(%x: tensor<1x3xf32>) -> tensor<1x3xf32> {
            return %x : tensor<1x3xf32>
          }
          func.func @main(%x: tensor<1x3xf32> {opentsp.name = "x", opentsp.role = "runtime"}) -> tensor<1x3xf32> {
            %r = stablehlo.composite "test.double" %x {decomposition = @live} : (tensor<1x3xf32>) -> tensor<1x3xf32>
            return %r : tensor<1x3xf32>
          }
        }'''
        graph = outline_tensor_graph(source, os.environ['TSPC_OPT'], profile='mini')
        self.assertEqual(len(graph['nodes']), 1)
        kernel = graph['nodes'][0]['source']
        self.assertIn('@live', kernel)
        self.assertNotIn('@unrelated', kernel)
        with ir.Context() as context:
            stablehlo.register_dialect(context)
            context.allow_unregistered_dialects = True
            module = ir.Module.parse(kernel)
            self.assertTrue(module.operation.verify())
            live = next(op for op in module.body.operations
                        if 'sym_name' in op.attributes and ir.StringAttr(op.attributes['sym_name']).value == 'live')
            live.operation.erase()
            broken = str(module)
        rejected = subprocess.run([os.environ['TSPC_OPT']], input=broken, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertNotEqual(rejected.returncode, 0, 'dropping a live decomposition must fail verification')
        self.assertIn('live', rejected.stderr)


if __name__ == '__main__': unittest.main()
