"""Literal identities and canonical source tensor tails."""
import os
import unittest
import numpy as np
import test_static_tensor_ops as tensor_tests


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class LiteralSemantics(unittest.TestCase):
    run_graph = tensor_tests.StaticTensorOps.run_graph

    def test_distinct_literal_nan_payloads(self):
        body = '''%a = stablehlo.constant dense<0x7FC00001> : tensor<1x3xf32>
          %b = stablehlo.constant dense<0x7FC00017> : tensor<1x3xf32>
          %value = stablehlo.concatenate %a, %b, dim = 1
            : (tensor<1x3xf32>, tensor<1x3xf32>) -> tensor<1x6xf32>'''
        expected = np.array([[0x7fc00001]*3 + [0x7fc00017]*3], np.uint32).view(np.float32)
        x = np.ones((1,3), np.float32)
        for profile in ('mini','ref'):
            for route in ('plain','sharded'):
                with self.subTest(profile=profile,route=route):
                    self.run_graph(body,[('x',x.shape,'runtime')],{'x':x},expected,profile,route)

    def test_negative_zero_literal_dot_matches_runtime_padding(self):
        x = np.full((1,3), -0., np.float32)
        weights = np.ones((1,3), np.float16)
        for literal in (False,True):
            lhs='%constant' if literal else '%x'
            body = f'''%constant = stablehlo.constant dense<-0.0> : tensor<1x3xf32>
              %value = stablehlo.dot_general {lhs}, %w, contracting_dims = [1] x [1]
                : (tensor<1x3xf32>, tensor<1x3xf16>) -> tensor<1x1xf32>'''
            # HLO requires matching operand types; widen the storage explicitly.
            body = body.replace('%value =', '%wf = stablehlo.convert %w : (tensor<1x3xf16>) -> tensor<1x3xf32>\n %value =')
            body = body.replace(f'{lhs}, %w,', f'{lhs}, %wf,').replace('(tensor<1x3xf32>, tensor<1x3xf16>) -> tensor<1x1xf32>', '(tensor<1x3xf32>, tensor<1x3xf32>) -> tensor<1x1xf32>')
            for profile in ('mini','ref'):
                for route in ('plain','sharded'):
                    with self.subTest(literal=literal,profile=profile,route=route):
                        self.run_graph(body,[('x',x.shape,'runtime'),('w',weights.shape,'weight','f16')],
                            {'x':x,'w':weights},np.zeros((1,1),np.float32),profile,route)


if __name__=='__main__': unittest.main()
