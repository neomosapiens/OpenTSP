"""Explicit actual-SDK/vLLM campaign over an admitted full-model compiler bundle."""
import argparse
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

def _argument_parser(bootstrap=False):
    """Create the CLI grammar shared by bootstrap and normal execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    return parser


from qualification_report import early_begin
early_begin(enabled=__name__ == '__main__', output_flag='--out', tier='actual_serving', parser_factory=lambda: _argument_parser(bootstrap=True))

import numpy as np

import vllm_compiled_output_check

os.environ.setdefault('OPENTSP_VLLM','1')
os.environ.setdefault('VLLM_USE_V2_MODEL_RUNNER','0')
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0')

BUNDLE=MODEL=None
EVIDENCE={}


class CompiledBackend(unittest.TestCase):
    def make(self, **options):
        from opentsp_adapters.compiled_chip import CompiledChip
        chip=CompiledChip(BUNDLE,MODEL,**options);self.addCleanup(chip.close)
        chip.load_model(str(MODEL));return chip

    def request(self, tokens=(464,1310), position=0, blocks=(1,), scheduled=1, req_id='request'):
        from opentsp_vllm.contracts import PlanRequest
        return PlanRequest(req_id,list(tokens),list(blocks),position,scheduled)

    def test_checkpoint_semantics_must_match_the_compiled_graph_before_loading(self):
        import json
        import tempfile
        from opentsp_adapters.compiled_chip import CompiledChip
        from tspc.faults import AdmissionError
        def forbidden(*args,**kwargs):
            self.fail('semantic refusal must precede device provisioning')
        with tempfile.TemporaryDirectory() as root:
            config=json.loads((MODEL/'config.json').read_text())
            config['layer_norm_epsilon']*=100
            (Path(root)/'config.json').write_text(json.dumps(config))
            with self.assertRaises(AdmissionError):
                CompiledChip(BUNDLE,root,device_driver=forbidden)

    def test_native_logits_and_physical_state_use_sdk_plan_contract(self):
        from opentsp_vllm.contracts import ChipInfo,ChipResult,StepPlan
        chip=self.make()
        self.assertIsInstance(chip.info,ChipInfo);self.assertEqual(chip.info.kv_dtype,'f16')
        self.assertEqual(chip.info.num_blocks,3)
        first=chip.plan_step([self.request()]);self.assertIsInstance(first,StepPlan)
        result=chip.step(first);self.assertIsInstance(result,ChipResult)
        self.assertEqual(result.logits.shape,(0,chip.info.vocab))
        second=chip.step(chip.plan_step([self.request(position=1)]))
        self.assertEqual(second.logits.shape,(1,chip.info.vocab));self.assertTrue(np.isfinite(second.logits).all())
        replica=chip._replica
        null=replica.export_state(0,0,'l0_kpool',(0,16),verify_replicas=True)
        written=replica.export_state(0,0,'l0_kpool',(16,2),verify_replicas=True)
        self.assertFalse(np.any(null));self.assertTrue(np.any(written))
        chip.step(chip.plan_step([self.request(tokens=(464,),blocks=(2,),req_id='next')]))
        self.assertFalse(np.any(replica.export_state(0,0,'l0_kpool',(16,2))))
        self.assertTrue(np.any(replica.export_state(0,0,'l0_kpool',(32,1))))

    def test_malformed_and_out_of_order_plans_refuse_before_device_writes(self):
        from test_collective_runtime import CollectiveRuntime
        from opentsp_vllm.contracts import StepPlanError
        devices=[];chip=self.make(device_driver=CollectiveRuntime().tracking_factory(devices))
        count=devices[0].writes
        bad=[[],[self.request(scheduled=2)],[self.request(blocks=(3,))],[self.request(blocks=(0,))],
             [self.request(tokens=(chip.info.vocab,))],[self.request(position=1)],
             [self.request(),self.request(req_id='other')]]
        for requests in bad:
            with self.subTest(requests=requests),self.assertRaises(StepPlanError):chip.plan_step(requests)
            self.assertEqual(devices[0].writes,count)
        chip.step(chip.plan_step([self.request()]))

    def test_batch_preflight_failure_preserves_state_and_chip_health(self):
        from test_collective_runtime import CollectiveRuntime
        from tspc.faults import DeviceFault
        devices=[];chip=self.make(device_driver=CollectiveRuntime().tracking_factory(devices))
        plan=chip.plan_step([self.request()]);count=devices[0].writes
        fault=DeviceFault('INVALID_STEP_BATCH','injected input validation failure',scope='request',
                          recoverable=True,pre_side_effect=True)
        with patch.object(chip._replica,'_prepare',side_effect=fault),self.assertRaises(DeviceFault):
            chip.step(plan)
        self.assertEqual(devices[0].writes,count)
        self.assertIsNone(chip.failure)
        chip.step(plan)

    def test_page_copy_is_sequential_and_rejects_all_bad_pairs_before_writes(self):
        from test_collective_runtime import CollectiveRuntime
        devices=[];chip=self.make(device_driver=CollectiveRuntime().tracking_factory(devices))
        chip.step(chip.plan_step([self.request()]))
        before=chip._replica.export_state(0,0,'l0_kpool',(16,16))
        chip.copy_blocks([(1,2),(2,1)])
        np.testing.assert_array_equal(chip._replica.export_state(0,0,'l0_kpool',(32,16)),before)
        np.testing.assert_array_equal(chip._replica.export_state(0,0,'l0_kpool',(16,16)),before)
        count=devices[0].writes
        with self.assertRaises(Exception):chip.copy_blocks([(1,2),(2,0)])
        self.assertEqual(devices[0].writes,count)
        chip.zero_blocks([2]);self.assertFalse(np.any(chip._replica.export_state(0,0,'l0_kpool',(32,16))))

    def test_native_failure_and_retained_plans_fence_and_cleanup_once(self):
        from test_collective_runtime import CollectiveRuntime
        from tspc.faults import DeviceFault
        devices=[];chip=self.make(device_driver=CollectiveRuntime().tracking_factory(devices))
        plan=chip.plan_step([self.request()]);devices[0].mode='stopped'
        with self.assertRaises(DeviceFault):chip.step(plan)
        self.assertIsNotNone(chip.failure)
        count=devices[0].writes
        with self.assertRaises(Exception):chip.step(plan)
        self.assertEqual(devices[0].writes,count)
        devices[0].mode='close_failure'
        with self.assertRaisesRegex(RuntimeError,'close failure'):chip.close()
        chip.close();self.assertEqual(devices[0].closes,1)
        with self.assertRaises(Exception):chip.step(plan)
        self.assertEqual(devices[0].writes,count)


    def test_masked_stale_nonfinite_kv_cannot_change_native_logits(self):
        clean=self.make();clean.step(clean.plan_step([self.request()]))
        expected=clean.step(clean.plan_step([self.request(position=1)])).logits.copy();clean.close()
        for pool in ('kpool','vpool'):
            for value in (np.nan,np.inf,-np.inf):
                with self.subTest(pool=pool,value=value):
                    chip=self.make();chip.step(chip.plan_step([self.request()]))
                    chip._replica.import_state(0,0,'l0_'+pool,(48,1),np.full((1,16,4),value,np.float16))
                    actual=chip.step(chip.plan_step([self.request(position=1)])).logits
                    try:np.testing.assert_array_equal(actual.view(np.uint32),expected.view(np.uint32))
                    finally:chip.close()

    def test_engine_helper_obeys_sdk_context_and_pool_limits(self):
        from types import SimpleNamespace as N
        from opentsp_adapters.compiled_chip import engine_kwargs
        chip=N(info=N(grid_c=(256,),num_blocks=128),_bundle=N(data={'profile':'ref'}))
        with patch('opentsp_adapters.compiled_chip.CompiledChip',return_value=chip):
            options=engine_kwargs('bundle','model')
        self.assertEqual(options['max_model_len'],128)
        self.assertEqual(options['additional_config']['opentsp']['max_context'],128)
        self.assertEqual(options['num_gpu_blocks_override'],9)

    def test_factory_rejects_incompatible_engine_configuration_before_loading(self):
        from types import SimpleNamespace as N
        import torch
        from opentsp_adapters.compiled_chip import make_chip,engine_kwargs
        from tspc.faults import AdmissionError
        options=engine_kwargs(BUNDLE,MODEL)
        self.assertEqual(options['dtype'],'float32')
        config=N(additional_config=options['additional_config'],
            model_config=N(model=str(MODEL),dtype=torch.float16,max_model_len=options['max_model_len']),
            cache_config=N(num_gpu_blocks_override=options['num_gpu_blocks_override'],enable_prefix_caching=False),
            scheduler_config=N(max_num_seqs=1,max_num_batched_tokens=1,async_scheduling=False))
        with self.assertRaises(AdmissionError):make_chip(config)
        config.model_config.dtype=torch.float32
        for section,attribute,value in ((config.scheduler_config,'max_num_seqs',2),
                (config.scheduler_config,'max_num_batched_tokens',2),(config.scheduler_config,'async_scheduling',True),
                (config.cache_config,'enable_prefix_caching',True),(config.model_config,'max_model_len',10000)):
            previous=getattr(section,attribute);setattr(section,attribute,value)
            try:
                with self.subTest(attribute=attribute),self.assertRaises(AdmissionError):make_chip(config)
            finally:setattr(section,attribute,previous)

    def test_actual_vllm_engine_prefill_decode_finish_and_page_reuse(self):
        from opentsp_adapters.compiled_chip import engine_kwargs
        from opentsp_vllm.contracts import PlanRequest
        from transformers import AutoTokenizer
        from model_quality_policy import policy
        from vllm import LLM,SamplingParams
        prefix=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True).encode(
            policy()['texts'][1],add_special_tokens=False)
        self.assertEqual(len(prefix),15)
        reference=self.make();known=list(prefix);expected=[]
        for position in range(len(prefix)+2):
            result=reference.step(reference.plan_step([PlanRequest('oracle',known,[1,2],position,1)]))
            if position==len(known)-1:
                token=int(np.argmax(result.logits[0]));expected.append(token);known.append(token)
        reference.close()
        self.assertEqual(len(expected),3)
        from opentsp_adapters.compiled_chip import CompiledChip
        steps=[];original_step=CompiledChip.step
        def observed_step(chip,plan):
            result=original_step(chip,plan)
            steps.append({'logits':plan.n_logits,'requests':list(plan.logit_req_ids),
                          'positions':[lane.position for lane in plan.lanes],
                          'block_tables':[list(lane.block_table) for lane in plan.lanes],'cycles':result.cycles})
            return result
        observer=patch.object(CompiledChip,'step',observed_step);observer.start()
        self.addCleanup(observer.stop)
        llm=LLM(model=str(MODEL),**engine_kwargs(BUNDLE,MODEL))
        try:
            outputs=llm.generate([{'prompt_token_ids':prefix},{'prompt_token_ids':prefix}],
                SamplingParams(temperature=0,max_tokens=3,ignore_eos=True),use_tqdm=False)
            self.assertEqual(len(outputs),2)
            for output in outputs:
                self.assertTrue(output.finished)
                self.assertEqual(output.outputs[0].token_ids,expected)
                self.assertEqual(output.outputs[0].finish_reason,'length')
            self.assertTrue(any(step['logits']==0 for step in steps))
            self.assertTrue(any(step['logits']==1 for step in steps))
            self.assertTrue(any(step['positions'][0]>=16 and len(step['block_tables'][0])==2 for step in steps))
            EVIDENCE.update(prefix_token_ids=prefix,expected_tokens=expected,
                generated_tokens=[list(output.outputs[0].token_ids) for output in outputs],
                finish_reasons=[output.outputs[0].finish_reason for output in outputs],steps=steps)
        finally:llm.llm_engine.engine_core.shutdown()


def load_tests(loader, tests, pattern):
    tests.addTests(loader.loadTestsFromTestCase(vllm_compiled_output_check.CompiledOutputContract))
    return tests


if __name__=='__main__':
    import json
    import importlib
    from importlib.metadata import version
    parser = _argument_parser()
    args,rest=parser.parse_known_args();BUNDLE,MODEL=args.bundle,args.model
    if args.out:
        from qualification_report import begin
        begin(args.out,"actual_serving")
    if args.out and (rest or not __debug__):parser.error('qualification report requires the complete suite with assertions enabled')
    report={'passed':False,'status':'running'}
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report)+'\n')
    program=unittest.main(argv=[sys.argv[0],*rest],exit=False)
    result=program.result
    if args.out:
        from tspc.compilation import file_digest,python_identity
        sources={name:file_digest(importlib.import_module(name).__file__) for name in (
            'opentsp_adapters.compiled_chip','opentsp_vllm.contracts','opentsp_vllm.worker',
            'opentsp_vllm.model_runner','opentsp_vllm.platform','vllm.v1.core.sched.scheduler',
            'vllm.v1.engine.core')}
        sources[Path(__file__).name]=file_digest(__file__)
        report.update(passed=result.wasSuccessful() and not result.skipped,status='complete',tests_run=result.testsRun,
            skipped=result.skipped,versions={name:version(name) for name in ('vllm','opentsp-vllm','torch','transformers')},
            sources=sources,python_compiler=python_identity(),bundle=str(BUNDLE.resolve()),
            deployment_sha256=file_digest(BUNDLE/'deployment.json' if BUNDLE.is_dir() else BUNDLE),
            actual_engine=EVIDENCE,scope={'lanes':1,'synchronous':True,'page_size':16,'prefix_caching':False,
                'sampling':'greedy','host_dtype':'float32','kv_dtype':'float16','hardware':'reference ISS'})
        args.out.write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
