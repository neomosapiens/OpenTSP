"""Model-provider composition obeys the same realized allocation contract."""
from copy import deepcopy
import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class CompositionalBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get('TSPC_OPT'):
            raise AssertionError('missing required native compiler environment variable: TSPC_OPT')

    def compile(self, actual, allocation, mode='cutter', *, stages=1):
        from tspc import staged
        graph='''module {func.func @main(%x:tensor<1x4xf32>
          {opentsp.name="x",opentsp.role="runtime"}) -> tensor<1x4xf32> {
          %y=stablehlo.add %x,%x : tensor<1x4xf32>
          return %y : tensor<1x4xf32> }}'''
        class Provider:
            layers,vocab,model_dir=stages,4,'controlled'
            def make_stage_l0(self,*args,**kwargs):return graph
        mesh={'name':'m','axes':[{'name':'tp','size':1}]}
        if allocation is not None:mesh['chips']=list(allocation)
        plan={'version':1,'profile':'mini','meshes':[mesh],'stages':[{'id':0,'mesh':'m','mode':mode}]}
        if stages>1:
            plan['stages']=[{'id':i,'mesh':'m','mode':mode,'first_layer':i,'end_layer':i+1} for i in range(stages)]
        elif mode=='explicit':plan['stages'][0].update(first_layer=0,end_layer=1)
        original=deepcopy(plan);commands=[]
        def run(command,*args):
            commands.append(command)
            return SimpleNamespace(stdout=json.dumps({'chips':actual}) if '--cost-only' in command else 'lowered')
        with tempfile.TemporaryDirectory() as root,patch.object(staged,'_run_stage_checked',side_effect=run):
            try:
                result=staged.compile_plan_compositional(Provider(),plan,'opt','sched','asm',work_dir=root,cost_only=True)
            finally:self.assertEqual(plan,original)
        return result,commands[-1]

    def test_declared_cutter_bound_and_realized_prefix(self):
        result,command=self.compile(2,[4,6,7])
        self.assertIn('--max-chips=3',command)
        self.assertEqual(result['stages'][0]['phys_chips'],[4,6])

    def test_a_stage_beyond_the_last_layer_is_refused(self):
        from tspc import staged
        provider=SimpleNamespace(layers=3,vocab=4,model_dir='controlled')
        for first,end in ((0,4),(-1,2),(2,1)):
            plan=dict(version=1,profile='mini',meshes=[dict(name='m',axes=[dict(name='tp',size=1)],chips=[0])],
                      stages=[dict(id=0,mesh='m',mode='explicit',first_layer=first,end_layer=end)])
            with self.subTest(first=first,end=end),tempfile.TemporaryDirectory() as root,\
                    self.assertRaisesRegex(ValueError,'stage 0 of the plan .*the model has 3'):
                staged.compile_plan_compositional(provider,plan,'opt','sched','asm',work_dir=root,cost_only=True)

    def test_realized_overallocation_refuses(self):
        with self.assertRaisesRegex(ValueError,'realized 4 chips.*allocation.*3'):self.compile(4,[4,6,7])

    def test_explicit_allocation_requires_exact_realized_count(self):
        with self.assertRaisesRegex(ValueError,'explicit.*allocation'):self.compile(2,[4,6,7],'explicit')

    def test_automatic_cutter_allocation_uses_realized_count_and_component_limit(self):
        result,command=self.compile(2,None)
        self.assertIn('--max-chips=512',command)
        self.assertEqual(result['stages'][0]['phys_chips'],[0,1])
        template=next(iter(result['templates'].values()))['stage_plan']
        self.assertNotIn('chips',template['stages'][0])
        self.assertNotIn('chips',template['meshes'][0])

    def test_native_cutter_budget_is_separate_from_logical_mesh_width(self):
        from tspc import staged
        class Provider:
            layers,vocab,model_dir=1,4,'controlled'
            def make_stage_l0(self,*args,**kwargs):
                return '''module {func.func @main(%x:tensor<1x4xf32>
                  {opentsp.name="x",opentsp.role="runtime"}) -> tensor<1x4xf32> {
                  %y=stablehlo.add %x,%x : tensor<1x4xf32>
                  return %y : tensor<1x4xf32> }}'''
        plan={'version':1,'profile':'mini','meshes':[{'name':'m','axes':[{'name':'tp','size':1}],'chips':[0,1,2]}],
              'stages':[{'id':0,'mesh':'m','mode':'cutter'}]}
        with tempfile.TemporaryDirectory() as root:
            result=staged.compile_plan_compositional(Provider(),plan,os.environ['TSPC_OPT'],os.environ['TSPC_SCHED'],
                os.environ['OTS_ASM'],work_dir=root,cost_only=True)
        self.assertEqual(result['stages'][0]['phys_chips'],[0])
        self.assertEqual(next(iter(result['templates'].values()))['manifest']['chips'],1)

    def test_automatic_stage_allocations_are_disjoint_even_when_templates_deduplicate(self):
        result,_=self.compile(2,None,stages=2)
        self.assertEqual(result['unique_compiles'],1)
        self.assertEqual([stage['phys_chips'] for stage in result['stages']],[[0,1],[2,3]])


if __name__=='__main__':unittest.main()
