"""Specification policy for reusable compiled collective programs; no SDK needed."""
import json
import unittest
from unittest.mock import patch


class CollectiveRuntimeSpec(unittest.TestCase):
    def test_rank_order_ownership_and_buffer_shapes(self):
        from tspc.collective_runtime import CollectiveSpec
        chips=[2,0,1]
        for operation, inputs, outputs in (
            ('all_reduce',[(3,16)]*3,[(3,16)]*3),
            ('reduce_scatter',[(3,16)]*3,[(0,16),(2,16),(1,16)]),
            ('all_gather',[(0,16),(2,16),(1,16)],[(3,16)]*3),
            ('all_to_all',[(3,3,16)]*3,[(3,3,16)]*3),
        ):
            with self.subTest(operation=operation):
                counts=[0,2,1] if operation in ('reduce_scatter','all_gather') else None
                spec=CollectiveSpec(operation,chips=chips,vectors=3,dtype='f16',profile='mini',counts=counts)
                self.assertEqual(spec.input_shapes,tuple(inputs))
                self.assertEqual(spec.output_shapes,tuple(outputs))
                self.assertEqual(spec.chips,(2,0,1))
                self.assertEqual(CollectiveSpec.from_dict(json.loads(json.dumps(spec.to_dict()))),spec)
        chips[0]=99
        self.assertEqual(spec.chips,(2,0,1))

    def test_default_counts_and_profile_are_explicit(self):
        from tspc.collective_runtime import CollectiveSpec
        spec=CollectiveSpec('all_gather',chips=[0,1,2],vectors=4,profile='ref')
        self.assertEqual(spec.counts,(2,1,1))
        self.assertEqual(spec.input_shapes,((2,320),(1,320),(1,320)))
        self.assertEqual(spec.dtype,'f32')

    def test_invalid_specialization_inputs_reject(self):
        from tspc.collective_runtime import CollectiveSpec
        for fields in (
            {'operation':'broadcast'}, {'chips':[]}, {'chips':[0,0]}, {'chips':[True]},
            {'chips':[-1]}, {'chips':[512]}, {'vectors':0}, {'vectors':True},
            {'dtype':'bf16'}, {'profile':'../ref'}, {'algorithm':'unknown'},
            {'counts':[0,1,0]}, {'kind':'mul'}, {'tree':'random'},
        ):
            values=dict(operation='all_reduce',chips=[0,1,2],vectors=3,profile='mini')
            values.update(fields)
            with self.subTest(fields=fields),self.assertRaises(ValueError):CollectiveSpec(**values)
        for op in ('all_gather','reduce_scatter'):
            for counts in ([1],[-1,2,2],[True,1,1],[0,0,0]):
                with self.subTest(op=op,counts=counts),self.assertRaises(ValueError):
                    CollectiveSpec(op,chips=[0,1,2],vectors=3,counts=counts)

    def test_io_expansion_is_bounded_before_machine_or_ir_work(self):
        from tspc.collective_runtime import CollectiveSpec
        with patch('tspc.collective_runtime.machine.load', side_effect=AssertionError('unexpected profile read')):
            with self.assertRaisesRegex(ValueError, 'I/O expansion'):
                CollectiveSpec('all_to_all', chips=range(512), vectors=1)
            with self.assertRaisesRegex(ValueError, 'vectors'):
                CollectiveSpec('all_reduce', chips=[0], vectors=65537)

    def test_arithmetic_policy_is_not_ignored(self):
        from tspc.collective_runtime import CollectiveSpec
        for op in ('all_gather','all_to_all'):
            for options in ({'kind':'add'},{'tree':'linear'}):
                with self.subTest(op=op,options=options),self.assertRaises(ValueError):
                    CollectiveSpec(op,chips=[0,1],vectors=2,**options)
        for op in ('all_reduce','reduce_scatter'):
            spec=CollectiveSpec(op,chips=[0,1],vectors=2,kind='max',tree='linear',algorithm='tree')
            self.assertEqual(spec.kind,'max')
            self.assertEqual(spec.tree,'linear')

if __name__=='__main__':unittest.main()
