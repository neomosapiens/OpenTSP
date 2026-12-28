"""Masked stale KV is absent, including nonfinite values; active KV stays observable."""
import unittest
import torch
from tspc import ops


class AttentionMasking(unittest.TestCase):
    def test_paged_stale_nonfinite_and_explicit_exclusion(self):
        q = torch.ones((1, 4, 4))
        row = torch.arange(1, 9).reshape(2, 4).half() / 8
        expected = row.repeat_interleave(2, dim=0).float()[None]
        tables = torch.zeros((1, 1), dtype=torch.int32)
        for masked in (False, True):
            for pool in ('k', 'v'):
                for poison in (float('nan'), float('inf'), -float('inf')):
                    with self.subTest(masked=masked, pool=pool, poison=poison):
                        k = torch.zeros((16, 2, 4), dtype=torch.float16)
                        v = k.clone(); v[0] = row
                        (k if pool == 'k' else v)[1] = poison
                        if masked:
                            extra = torch.zeros((1, 16)); extra[0, 1] = -float('inf')
                            actual = ops.paged_attention_masked(q, k, v, tables, torch.tensor([2]), extra)
                        else:
                            actual = ops.paged_attention(q, k, v, tables, torch.tensor([1]))
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_sink_excludes_nonfinite_and_preserves_finite_additive_masks(self):
        q = torch.ones((1, 4, 4))
        sink = torch.zeros(4)
        for poison in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(poison=poison):
                pool = torch.full((16, 2, 4), poison, dtype=torch.float16)
                mask = torch.full((1, 16), -float('inf'))
                torch.testing.assert_close(ops.attn_pool_sink(q, pool, pool, mask, sink), torch.zeros_like(q))
                torch.testing.assert_close(ops.dual_attn_pool_sink(q, pool, mask, pool, mask, sink), torch.zeros_like(q))
        # A finite negative mask does not exclude active nonfinite values.
        k = torch.zeros((16, 2, 4), dtype=torch.float16)
        v = k.clone(); v[0] = float('nan')
        mask = torch.full((1, 16), -float('inf')); mask[0, 0] = -2
        self.assertTrue(torch.isnan(ops.attn_pool_sink(q, k, v, mask, sink)).all())



# Native cases use an independent, exact oracle: a sole visible key has p=1.
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT','TSPC_SCHED','OTS_ASM')), 'requires native compiler and ISS')
class NativeAttentionMasking(unittest.TestCase):
    def check(self, profile, tp=0, cp=1, masked=False, window=0):
        from tspc import fx, machine, runtime, step_args
        self.addCleanup(machine.use, 'ref')
        lanes = machine.use(profile).vlanes
        # Two pages allow a CP rank with no visible slots. Windowed paths use
        # an all-zero padded selector whose physical load aliases live slot 0.
        page = 4 if profile == 'mini' else 16
        S = page * (2 if cp > 1 else 1)
        class Step(torch.nn.Module):
            def forward(self, q, kp, vp, tables, lens, krow, vrow, slots, extra):
                kp = ops.kv_write(kp, krow, slots)
                vp = ops.kv_write(vp, vrow, slots)
                ctx = (ops.paged_attention_masked(q,kp,vp,tables,lens,extra,page) if masked else
                       ops.paged_attention(q,kp,vp,tables,lens,page))
                return ctx.reshape(1,16),kp,vp
        row = torch.arange(1,9).reshape(1,2,4).float()/8
        values = dict(q=torch.ones((1,4,4)),kp=torch.zeros((S,2,4),dtype=torch.float16),
                      vp=torch.zeros((S,2,4),dtype=torch.float16),tables=torch.arange(S//page,dtype=torch.int32)[None],
                      lens=torch.tensor([2 if masked else 1],dtype=torch.int32),krow=torch.zeros((1,2,4)),
                      vrow=row,slots=torch.tensor([0],dtype=torch.int32),extra=torch.zeros((1,S)))
        if masked:values['extra'][0,1]=-float('inf')
        specs=[(name,list(v.shape),'i32' if v.dtype==torch.int32 else 'f16' if v.dtype==torch.float16 else 'f32',
                'state' if name in ('kp','vp') else 'runtime') for name,v in values.items()]
        graph=fx.module(Step(),specs,list(values.values()))
        graph=graph.replace('opentsp.role = "state"', 'opentsp.role = "state", opentsp.state_kind = "kv_pool"')
        with tempfile.TemporaryDirectory() as work:
            root=Path(work);flags=[]
            if tp:
                flags.append(f'--tspc-partition=tp={tp} cp={cp} stages=1 head-chips=0 machine={profile}')
            lower=subprocess.run([os.environ['TSPC_OPT'],f'--tspc-machine={profile}',*flags,
                f'--tspc-lower-general=machine={profile} window={window}','--mlir-print-op-generic'],
                input=graph,text=True,capture_output=True)
            self.assertEqual(lower.returncode,0,lower.stderr[-6000:])
            text=lower.stdout;path=root/'program.mlir';path.write_text(text);manifest=root/'program.json'
            sched=subprocess.run([os.environ['TSPC_SCHED'],str(path),'--system',f'--machine={profile}',
                '--ots-asm',os.environ['OTS_ASM'],'--manifest',str(manifest),'-o',str(root/'program')],
                text=True,capture_output=True)
            self.assertEqual(sched.returncode,0,sched.stderr[-6000:])
            expected=row.repeat_interleave(2,dim=1).reshape(1,16).numpy()
            for pool in ('kp','vp'):
                for poison in (float('nan'),float('inf'),-float('inf')):
                    with self.subTest(pool=pool,poison=poison):
                        inputs={k:v.numpy().copy() for k,v in values.items()}
                        inputs[pool][1:]=poison
                        residents=step_args.residents(specs,inputs,lanes,l1_text=text)
                        rt=runtime.Runtime(json.loads(manifest.read_text()),residents,os.environ['OTS_ASM'])
                        try:
                            args=step_args.l1_args(step_args.arg_listing(text),inputs,lanes,lambda r:list(range(int(inputs['lens'][r]))))
                            outputs,_=rt.step(args,[0])
                            actual=step_args.logits_of(outputs,1,16,lanes)
                            np.testing.assert_array_equal(actual,expected)
                        finally:
                            close=getattr(rt.sys,'close',None)
                            if close:close()

    def test_plain_and_head_partitioned(self):
        for profile in ('mini','ref'):
            for tp,cp in ((0,1),(1,1),(2,1),(1,2),(2,2)):
                if profile=='mini' and cp==1 and tp==0:
                    variants=((False,0),(True,0),(False,1),(True,1))
                else:variants=((False,0),(True,0))
                for masked,window in variants:
                    with self.subTest(profile=profile,tp=tp,cp=cp,masked=masked,window=window):
                        self.check(profile,tp,cp,masked,window)

    def execute_fixture(self, model, values, specs, profile, part, cases, rows=1, width=16):
        from tspc import fx,machine,runtime,step_args
        self.addCleanup(machine.use,'ref');lanes=machine.use(profile).vlanes
        source=fx.module(model,specs,list(values.values()))
        source=source.replace('opentsp.role = "state"','opentsp.role = "state", opentsp.state_kind = "kv_pool"')
        with tempfile.TemporaryDirectory() as work:
            root=Path(work);flags=[f'--tspc-partition={part} stages=1 head-chips=0 machine={profile}'] if part else []
            lower=subprocess.run([os.environ['TSPC_OPT'],f'--tspc-machine={profile}',*flags,
                f'--tspc-lower-general=machine={profile}','--mlir-print-op-generic'],input=source,text=True,capture_output=True)
            self.assertEqual(lower.returncode,0,lower.stderr[-6000:])
            text=lower.stdout;path=root/'program.mlir';path.write_text(text);manifest=root/'program.json'
            sched=subprocess.run([os.environ['TSPC_SCHED'],str(path),'--system',f'--machine={profile}',
                '--ots-asm',os.environ['OTS_ASM'],'--manifest',str(manifest),'-o',str(root/'program')],text=True,capture_output=True)
            self.assertEqual(sched.returncode,0,sched.stderr[-6000:])
            for inputs,expected,visible in cases:
                residents=step_args.residents(specs,inputs,lanes,l1_text=text)
                rt=runtime.Runtime(json.loads(manifest.read_text()),residents,os.environ['OTS_ASM'])
                try:
                    args=step_args.l1_args(step_args.arg_listing(text),inputs,lanes,visible)
                    outputs,_=rt.step(args,list(range(rows)))
                    actual=step_args.logits_of(outputs,rows,width,lanes)
                    np.testing.assert_array_equal(actual[:len(expected)],expected)
                finally:
                    close=getattr(rt.sys,'close',None)
                    if close:close()

    def test_sink_single_and_dual_plain_and_cp(self):
        for profile,part,S in (('mini','',4),('mini','tp=2 cp=1',4),
                               ('mini','tp=2 cp=2',8),('ref','',16),('ref','tp=2 cp=1',16),('ref','tp=2 cp=2',32)):
            for dual in (False,True):
                with self.subTest(profile=profile,part=part,dual=dual):
                    heads,kv_heads=(2,1) if profile=='mini' else (4,2)
                    width=heads*4
                    class Step(torch.nn.Module):
                        def forward(self,q,kp,vp,mask,mask2,sink,krow,vrow,slots):
                            kp=ops.kv_write(kp,krow,slots);vp=ops.kv_write(vp,vrow,slots)
                            ctx=(ops.dual_attn_pool_sink(q,kp,mask,vp,mask2,sink) if dual else
                                 ops.attn_pool_sink(q,kp,vp,mask,sink))
                            return ctx.reshape(1,width),kp,vp
                    row=torch.arange(1,kv_heads*4+1).reshape(1,kv_heads,4).float()/8
                    values=dict(q=torch.zeros((1,heads,4)),kp=torch.zeros((S,kv_heads,4),dtype=torch.float16),
                        vp=torch.zeros((S,kv_heads,4),dtype=torch.float16),mask=torch.zeros((1,S)),mask2=torch.zeros((1,S)),
                        sink=torch.zeros(heads),krow=row if dual else torch.zeros_like(row),vrow=row,
                        slots=torch.tensor([0],dtype=torch.int32))
                    specs=[(n,list(v.shape),'i32' if v.dtype==torch.int32 else 'f16' if v.dtype==torch.float16 else 'f32',
                            'state' if n in ('kp','vp') else 'weight' if n=='sink' else 'runtime') for n,v in values.items()]
                    cases=[]
                    for poison in (float('nan'),float('inf'),-float('inf')):
                        for all_masked in (False,True):
                            inputs={n:v.numpy().copy() for n,v in values.items()}
                            inputs['kp'][1:]=poison;inputs['vp'][1:]=poison
                            inputs['mask'][:]=-np.inf;inputs['mask2'][:]=-np.inf
                            if not all_masked:inputs['mask'][0,0]=0
                            expected=np.zeros((1,width),np.float32) if all_masked else row.repeat_interleave(2,dim=1).reshape(1,width).numpy()/2
                            cases.append((inputs,expected,lambda r:[]))
                    self.execute_fixture(Step(),values,specs,profile,part,cases,width=width)

    def test_fully_excluded_softmax_rows_match_source_nan(self):
        for profile in ('mini','ref'):
            for part in ('','tp=2 cp=1','tp=2 cp=2'):
                with self.subTest(profile=profile,part=part):
                    page=4 if profile=='mini' else 16;size=2*page
                    class Step(torch.nn.Module):
                        def forward(self,q,kp,vp,tables,lens,extra):
                            return ops.paged_attention_masked(q,kp,vp,tables,lens,extra,page).reshape(1,16)
                    values=dict(q=torch.zeros((1,4,4)),kp=torch.zeros((size,2,4),dtype=torch.float16),
                        vp=torch.zeros((size,2,4),dtype=torch.float16),tables=torch.tensor([[0,1]],dtype=torch.int32),
                        lens=torch.tensor([1],dtype=torch.int32),extra=torch.full((1,size),-float('inf')))
                    specs=[(n,list(v.shape),'i32' if v.dtype==torch.int32 else 'f16' if v.dtype==torch.float16 else 'f32',
                            'state' if n in ('kp','vp') else 'runtime') for n,v in values.items()]
                    inputs={n:v.numpy().copy() for n,v in values.items()}
                    expected=Step()(*values.values()).numpy()
                    self.assertTrue(np.isnan(expected).all())
                    self.execute_fixture(Step(),values,specs,profile,part,[(inputs,expected,lambda r:[0])])

    def test_extreme_finite_additive_mask_retains_visible_value(self):
        for profile in ('mini','ref'):
            for part in ('','tp=2 cp=1','tp=2 cp=2'):
                with self.subTest(profile=profile,part=part):
                    page=4 if profile=='mini' else 16;size=2*page
                    class Step(torch.nn.Module):
                        def forward(self,q,kp,vp,tables,lens,extra):
                            return ops.paged_attention_masked(q,kp,vp,tables,lens,extra,page).reshape(1,16)
                    values=dict(q=torch.zeros((1,4,4)),kp=torch.zeros((size,2,4),dtype=torch.float16),
                        vp=torch.zeros((size,2,4),dtype=torch.float16),tables=torch.tensor([[0,1]],dtype=torch.int32),
                        lens=torch.tensor([1],dtype=torch.int32),extra=torch.full((1,size),-float('inf')))
                    row=torch.arange(1,9).reshape(2,4).half()/8
                    values['vp'][0]=row;values['extra'][0,0]=-1e35
                    specs=[(n,list(v.shape),'i32' if v.dtype==torch.int32 else 'f16' if v.dtype==torch.float16 else 'f32',
                            'state' if n in ('kp','vp') else 'runtime') for n,v in values.items()]
                    expected=row.repeat_interleave(2,dim=0).reshape(1,16).float().numpy()
                    np.testing.assert_array_equal(Step()(*values.values()).numpy(),expected)
                    inputs={n:v.numpy().copy() for n,v in values.items()}
                    self.execute_fixture(Step(),values,specs,profile,part,[(inputs,expected,lambda r:[0])])

    def test_cp_non_kv_state_refuses_without_a_native_crash(self):
        from tspc import fx
        class Step(torch.nn.Module):
            def forward(self,q,kp,vp,tables,lens):
                return ops.paged_attention(q,kp,vp,tables,lens)
        args=[torch.ones((1,4,4)),torch.zeros((32,2,4),dtype=torch.float16),
              torch.zeros((32,2,4),dtype=torch.float16),torch.tensor([[0,1]],dtype=torch.int32),
              torch.tensor([1],dtype=torch.int32)]
        specs=[('q',[1,4,4],'f32','runtime'),('kp',[32,2,4],'f16','state'),
               ('vp',[32,2,4],'f16','state'),('tables',[1,2],'i32','runtime'),('lens',[1],'i32','runtime')]
        source=fx.module(Step(),specs,args).replace('opentsp.role = "state"',
            'opentsp.role = "state", opentsp.state_kind = "sequence"')
        result=subprocess.run([os.environ['TSPC_OPT'],'--tspc-machine=ref',
            '--tspc-partition=tp=1 cp=2 stages=1 head-chips=0 machine=ref',
            '--tspc-lower-general=machine=ref'],input=source,text=True,capture_output=True)
        self.assertGreater(result.returncode,0,result.stderr)
        self.assertIn('attention requires matching KV pool residents',result.stderr)

    def test_cp_sink_non_kv_state_refuses_without_a_native_crash(self):
        from tspc import fx
        for dual in (False,True):
            class Step(torch.nn.Module):
                def forward(self,q,kp,vp,mask,sink):
                    return (ops.dual_attn_pool_sink(q,kp,mask,vp,mask,sink) if dual else
                            ops.attn_pool_sink(q,kp,vp,mask,sink))
            args=[torch.ones((1,4,4)),torch.zeros((32,2,4),dtype=torch.float16),
                  torch.zeros((32,2,4),dtype=torch.float16),torch.zeros((1,32)),torch.zeros(4)]
            specs=[('q',[1,4,4],'f32','runtime'),('kp',[32,2,4],'f16','state'),
                   ('vp',[32,2,4],'f16','state'),('mask',[1,32],'f32','runtime'),('sink',[4],'f32','weight')]
            source=fx.module(Step(),specs,args).replace('opentsp.role = "state"',
                'opentsp.role = "state", opentsp.state_kind = "sequence"')
            result=subprocess.run([os.environ['TSPC_OPT'],'--tspc-machine=ref',
                '--tspc-partition=tp=1 cp=2 stages=1 head-chips=0 machine=ref',
                '--tspc-lower-general=machine=ref'],input=source,text=True,capture_output=True)
            with self.subTest(dual=dual):
                self.assertGreater(result.returncode,0,result.stderr)
                self.assertIn('attention requires matching KV pool residents',result.stderr)

    def test_ring_explicit_mask_is_not_silently_discarded(self):
        from tspc import fx
        class Step(torch.nn.Module):
            def forward(self,q,kp,vp,tables,lens,krow,vrow,slots,mask):
                kp=ops.kv_write(kp,krow,slots);vp=ops.kv_write(vp,vrow,slots)
                return ops.paged_attention_masked(q,kp,vp,tables,lens,mask),kp,vp
        values=dict(q=torch.ones((2,4,4)),kp=torch.zeros((32,2,4),dtype=torch.float16),
                    vp=torch.zeros((32,2,4),dtype=torch.float16),tables=torch.zeros((2,2),dtype=torch.int32),
                    lens=torch.tensor([1,2],dtype=torch.int32),krow=torch.zeros((2,2,4)),
                    vrow=torch.ones((2,2,4)),slots=torch.tensor([0,1],dtype=torch.int32),
                    mask=torch.full((2,32),-float('inf')))
        specs=[(n,list(v.shape),'i32' if v.dtype==torch.int32 else 'f16' if v.dtype==torch.float16 else 'f32',
                'state' if n in ('kp','vp') else 'runtime') for n,v in values.items()]
        source=fx.module(Step(),specs,list(values.values()))
        result=subprocess.run([os.environ['TSPC_OPT'],'--tspc-machine=ref',
            '--tspc-partition=tp=1 cp=2 prefill-cp stages=1 head-chips=0 machine=ref',
            '--tspc-lower-general=machine=ref'],input=source,text=True,capture_output=True)
        self.assertGreater(result.returncode,0,result.stderr)
        self.assertIn('ring prefill does not support explicit attention masks',result.stderr)

    def test_global_head_ratio_and_pool_geometry_cannot_hide_in_local_shards(self):
        for name,heads,kv,other in (('paged_attention',1,2,2),('attn_pool_sink',1,2,2),
                                    ('dual_attn_pool_sink',1,2,2),('dual_attn_pool_sink',2,1,2)):
            q=f'tensor<1x{heads}x4xf32>';k=f'tensor<32x{kv}x4xf16>'
            v=f'tensor<32x{other}x4xf16>';mask='tensor<1x32xf32>'
            specs=([('q',q,'runtime'),('kpool',k,'state'),('vpool',v,'state'),
                    ('tables','tensor<1x2xi32>','runtime'),('lens','tensor<1xi32>','runtime')]
                   if name=='paged_attention' else
                   [('q',q,'runtime'),('kpool',k,'state'),('mask',mask,'runtime'),
                    ('vpool',v,'state'),('mask2',mask,'runtime'),('sink',f'tensor<{heads}xf32>','weight')]
                   if name=='dual_attn_pool_sink' else
                   [('q',q,'runtime'),('kpool',k,'state'),('vpool',v,'state'),
                    ('mask',mask,'runtime'),('sink',f'tensor<{heads}xf32>','weight')])
            plain=', '.join(f'%{n}: {ty}' for n,ty,_ in specs)
            declared=', '.join(f'%{n}: {ty} {{opentsp.name="{n}", opentsp.role="{role}"}}' for n,ty,role in specs)
            operands=', '.join('%'+n for n,_,_ in specs);types=', '.join(ty for _,ty,_ in specs)
            source=(f'module {{func.func private @decomp({plain}) -> {q} {{return %q : {q}}} '
                    f'func.func @main({declared}) -> {q} {{'
                    f'%out = "stablehlo.composite"({operands}) {{name="opentsp.{name}", '
                    f'composite_attributes={{}}, decomposition=@decomp, version=1:i32}} : ({types}) -> {q} '
                    f'return %out : {q}}}}}')
            for part in ('','tp=2 cp=1','tp=2 cp=2'):
                command=[os.environ['TSPC_OPT'],'--tspc-machine=ref']
                if part:command.append('--tspc-partition='+part+' stages=1 head-chips=0 machine=ref')
                command.append('--tspc-lower-general=machine=ref')
                result=subprocess.run(command,input=source,text=True,capture_output=True)
                with self.subTest(name=name,heads=heads,kv=kv,other=other,part=part):
                    self.assertGreater(result.returncode,0,result.stderr)
                    self.assertIn('global',result.stderr)

    def test_unknown_serving_composite_versions_refuse_in_both_routes(self):
        from tspc import fx
        class Step(torch.nn.Module):
            def forward(self,q,kpool,vpool,tables,lens):
                return ops.paged_attention(q,kpool,vpool,tables,lens)
        args=[torch.ones((1,2,4)),torch.zeros((32,2,4),dtype=torch.float16),
              torch.zeros((32,2,4),dtype=torch.float16),torch.tensor([[0,1]],dtype=torch.int32),
              torch.tensor([1],dtype=torch.int32)]
        specs=[('q',[1,2,4],'f32','runtime'),('kpool',[32,2,4],'f16','state'),
               ('vpool',[32,2,4],'f16','state'),('tables',[1,2],'i32','runtime'),('lens',[1],'i32','runtime')]
        original=fx.module(Step(),specs,args)
        for version in (0,2):
            for prefix in ('opentsp.','porbeagle.'):
                source=original.replace('version = 1 : i32',f'version = {version} : i32').replace('opentsp.',prefix)
                self.assertNotEqual(source,original)
                for part in ('','tp=2 cp=2'):
                    command=[os.environ['TSPC_OPT'],'--tspc-machine=ref']
                    if part:command.append('--tspc-partition='+part+' stages=1 head-chips=0 machine=ref')
                    result=subprocess.run([*command,'--tspc-lower-general=machine=ref'],input=source,text=True,capture_output=True)
                    with self.subTest(version=version,prefix=prefix,part=part):
                        self.assertGreater(result.returncode,0,result.stderr)
                        self.assertIn('unsupported serving composite version',result.stderr)

    def test_ring_causal_future_nonfinite_is_absent(self):
        for profile in ('mini','ref'):
            with self.subTest(profile=profile):
                class Step(torch.nn.Module):
                    def forward(self,q,kp,vp,tables,lens,krow,vrow,slots):
                        kp=ops.kv_write(kp,krow,slots);vp=ops.kv_write(vp,vrow,slots)
                        return ops.paged_attention(q,kp,vp,tables,lens).reshape(2,16),kp,vp
                row=torch.arange(1,9).reshape(1,2,4).float()/8
                values=dict(q=torch.ones((2,4,4)),kp=torch.zeros((32,2,4),dtype=torch.float16),
                    vp=torch.zeros((32,2,4),dtype=torch.float16),tables=torch.tensor([[0,1],[0,1]],dtype=torch.int32),
                    lens=torch.tensor([1,2],dtype=torch.int32),krow=torch.zeros((2,2,4)),vrow=row.repeat(2,1,1),
                    slots=torch.tensor([0,1],dtype=torch.int32))
                specs=[(n,list(v.shape),'i32' if v.dtype==torch.int32 else 'f16' if v.dtype==torch.float16 else 'f32',
                        'state' if n in ('kp','vp') else 'runtime') for n,v in values.items()]
                expected=row.repeat_interleave(2,dim=1).reshape(1,16).numpy()
                cases=[]
                for pool in ('krow','vrow'):
                    for poison in (float('nan'),float('inf'),-float('inf')):
                        inputs={n:v.numpy().copy() for n,v in values.items()};inputs[pool][1]=poison
                        cases.append((inputs,expected,lambda r:list(range(r+1))))
                self.execute_fixture(Step(),values,specs,profile,'tp=1 cp=2 prefill-cp',cases,rows=2)

if __name__ == '__main__': unittest.main()
