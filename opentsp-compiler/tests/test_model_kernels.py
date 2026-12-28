"""Small audio, diffusion and embedding kernels against independent source oracles."""
import os
import tempfile
import shutil
from pathlib import Path
import unittest
import numpy as np
import test_static_tensor_ops as support


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class ModelKernels(unittest.TestCase):
    run_graph = support.StaticTensorOps.run_graph

    def execute_torch(self, step, args, profile, *, exact, chip_budget=1):
        from tspc import fx
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        specs=[(f'a{i}',list(a.shape),'f32','runtime' if i==0 else 'weight') for i,a in enumerate(args)]
        text=fx.module(step,specs,args)
        expected=step(*args).detach().numpy()
        weights={f'a{i}':a.detach().numpy() for i,a in enumerate(args) if i}
        with tempfile.TemporaryDirectory() as root:
            try:
                manifest=DeploymentManifest.read(compile_tensor_program(text,os.environ['TSPC_OPT'],os.environ['TSPC_SCHED'],
                    os.environ['OTS_ASM'],work_dir=root,profile=profile,output_names=['result'],chip_budget=chip_budget))
            except Exception:
                if os.environ.get('TSPC_KERNEL_FAILURE_DIR'):
                    shutil.copytree(root,Path(os.environ['TSPC_KERNEL_FAILURE_DIR'])/f'{profile}-{type(step).__name__}',dirs_exist_ok=True)
                raise
            self.assertLessEqual(len(manifest.data['stages'][0]['phys_chips']), chip_budget)
            cluster=BundleLoader(os.environ['OTS_ASM']).load(admit_cluster(manifest,range(manifest.topology()['chips']),manifest.topology()),weights.__getitem__)
            try:
                for _ in range(2):
                    actual=cluster.invoke_replica(0,{'a0':args[0].detach().numpy()}).outputs['result']
                    if exact:
                        np.testing.assert_array_equal(actual.view(np.uint32),expected.view(np.uint32))
                    else:
                        # Declared before measurement: f32 normalisation/activation,
                        # explicit f16 convolution operands, no task-quality claim.
                        np.testing.assert_allclose(actual,expected,rtol=2e-3,atol=2e-4)
            finally:
                cluster.close()

    def test_depthwise_audio_projection(self):
        import torch
        import torch.nn.functional as f
        class Audio(torch.nn.Module):
            def forward(self,x,depthwise,pointwise,projection):
                y=f.conv1d(x,depthwise,padding=2,dilation=2,groups=2)
                y=f.relu(f.conv1d(y,pointwise)+x)
                y=f.avg_pool1d(y,2,stride=2)
                return f.linear(y.reshape(1,-1),projection)
        args=[(torch.arange(16,dtype=torch.float32)%7-3).reshape(1,2,8)/8,
              torch.tensor([[[.25,-.5,.125]],[[-.25,.125,.5]]]),
              torch.tensor([[[.5],[.25]],[[-.125],[.5]]]),
              (torch.arange(24,dtype=torch.float32)%5-2).reshape(3,8)/8]
        for profile in ('mini','ref','test/convert_src'):
            with self.subTest(profile=profile):self.execute_torch(Audio(),args,profile,exact=True,chip_budget=3 if profile=='mini' else 1)

    def test_diffusion_group_norm_conditioned_residual(self):
        import torch
        import torch.nn.functional as f
        class Diffusion(torch.nn.Module):
            def forward(self,x,k1,condition,k2):
                grouped=x.reshape(1,2,4)
                centered=grouped-grouped.mean(-1,keepdim=True)
                normal=centered*torch.rsqrt((centered*centered).mean(-1,keepdim=True)+.0625)
                normal=normal.reshape(1,2,2,2)
                active=normal*torch.sigmoid(normal)
                hidden=f.conv2d(active.half().float(),k1)+condition.reshape(1,2,1,1)
                active=hidden*torch.sigmoid(hidden)
                return x+f.conv2d(active.half().float(),k2)
        args=[(torch.arange(8,dtype=torch.float32)-3).reshape(1,2,2,2)/8,
              torch.tensor([[[[.25]],[[.125]]],[[[-.125]],[[.5]]]]),
              torch.tensor([.125,-.25]),
              torch.tensor([[[[.125]],[[.25]]],[[[.25]],[[-.125]]]])]
        for profile in ('mini','ref'):
            with self.subTest(profile=profile):self.execute_torch(Diffusion(),args,profile,exact=False)

    def test_resident_embedding_gather_projection(self):
        x=(np.arange(7,dtype=np.float32)-3).reshape(1,7)/16
        embedding=(np.arange(17*7,dtype=np.float32)%11-5).reshape(17,7)/16
        projection=(np.arange(4*7,dtype=np.float32)%7-3).reshape(4,7)/8
        expected=((embedding[[3,0,16]]+x).astype(np.float64)@projection.astype(np.float64).T).astype(np.float32)
        body='''%indices = stablehlo.constant dense<[[3],[-1],[99]]> : tensor<3x1xi32>
          %selected = "stablehlo.gather"(%embedding, %indices) {
            dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0],
              start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 7>,
            indices_are_sorted = false} : (tensor<17x7xf32>, tensor<3x1xi32>) -> tensor<3x7xf32>
          %xb = stablehlo.broadcast_in_dim %x, dims = [0,1] : (tensor<1x7xf32>) -> tensor<3x7xf32>
          %hidden = stablehlo.add %selected, %xb : tensor<3x7xf32>
          %value = stablehlo.dot_general %hidden, %projection, contracting_dims = [1] x [1]
            : (tensor<3x7xf32>, tensor<4x7xf32>) -> tensor<3x4xf32>'''
        for profile in ('mini','ref'):
            for route in ('plain','sharded'):
                with self.subTest(profile=profile,route=route):
                    self.run_graph(body,[('x',x.shape,'runtime'),('embedding',embedding.shape,'weight'),
                        ('projection',projection.shape,'weight')],{'x':x,'embedding':embedding,'projection':projection},expected,profile,route)

if __name__=='__main__':unittest.main()
