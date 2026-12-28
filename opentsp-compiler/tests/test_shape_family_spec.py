"""SDK-free declaration controls for a bounded shape family."""
from pathlib import Path
import tempfile
import unittest


class ShapeFamilySpec(unittest.TestCase):
    def make(self, root, shapes, **options):
        from tspc.specialization import TensorFamily
        return TensorFamily(lambda shapes: 'source',shapes,cache_dir=root,
                            tspc_opt='/bin/true',tspc_sched='/bin/true',ots_asm='/bin/true',**options)

    def test_declarations_are_bounded_copied_and_select_exact_shapes(self):
        with tempfile.TemporaryDirectory() as root:
            shapes=[{'x':[2,3],'scale':[]},{'x':[4,3],'scale':[]}]
            family=self.make(root,shapes)
            shapes[0]['x'][0]=999
            self.assertEqual(family.select({'scale':(),'x':(2,3)}),{'scale':(),'x':(2,3)})
            with self.assertRaisesRegex(ValueError,'undeclared'):family.select({'x':(3,3),'scale':()})
            with self.assertRaisesRegex(ValueError,'undeclared'):family.select({'x':(2,3)})
            selected=family.select({'x':(2,3),'scale':()});selected['x']=(999,)
            self.assertEqual(family.select({'scale':(),'x':(2,3)})['x'],(2,3))

    def test_invalid_family_declarations_refuse_without_cache_creation(self):
        cases=[([],{}),([{'x':(0,3)}],{}),([{'x':(-1,3)}],{}),([{'x':(True,3)}],{}),
               ([{'x':(1,)} ,{'y':(1,)}],{}),([{'x':(1,)},{'x':(1,)}],{}),
               ([{'x':(2,3)},{'x':(4,3)}],{'max_specializations':1}),
               ([{'x':(2,3)}],{'max_elements':5}),([{'bad-name':(1,)}],{}),([{'x':(1,)}],{'profile':'../ref'})]
        with tempfile.TemporaryDirectory() as root:
            for index,(shapes,options) in enumerate(cases):
                path=Path(root)/str(index)
                with self.subTest(shapes=shapes,options=options),self.assertRaises(ValueError):self.make(path,shapes,**options)
                self.assertFalse(path.exists())


if __name__=='__main__':unittest.main()
