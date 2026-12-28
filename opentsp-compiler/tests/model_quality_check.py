#!/usr/bin/env python3
"""Complete fixed pretrained GPT-2 quality campaign through loaded native execution.

Requires the declared local checkpoint, models/Transformers dependencies, native
compiler tools and the reference ISS. This is an explicit extended campaign.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from model_quality_policy import policy as default_policy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--reuse-bundle',type=Path)
    args=parser.parse_args()
    from qualification_report import begin
    begin(args.work/"qualification.json", "model_quality")
    if not __debug__:parser.error('quality qualification requires assertions enabled')
    if not all(os.environ.get(name) for name in ('TSPC_OPT','TSPC_SCHED','OTS_ASM')):
        parser.error('TSPC_OPT, TSPC_SCHED and OTS_ASM are required')
    work=args.work.resolve();work.mkdir(parents=True,exist_ok=True)
    report={'passed':False,'status':'running','model_quality':'not_measured','cleanup_complete':False}
    def publish():
        temporary=work/'qualification.tmp'
        temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        temporary.replace(work/'qualification.json')
    publish()
    policy=default_policy()
    (work/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    campaign_start=time.perf_counter()
    try:
        import numpy as np
        import torch
        import transformers
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from opentsp_models import weights
        from tspc import staged, timing
        from tspc.artifact_cache import artifact_key
        from tspc.compilation import file_digest,python_identity,sdk_identity
        from tspc.executor import StepBatch
        from tspc.loader import BundleLoader,DeploymentManifest,admit_cluster
        from tspc.quality import measure_logits,enforce_metrics,validate_evidence
        from opentsp_models import ModelLayers
        from quality_gpt2_reference import GPT2PrecisionOracle
        torch.set_num_threads(1)
        def checkpoint_files():
            return {path.name:file_digest(path) for path in args.model.iterdir() if path.is_file() and
                    (path.suffix in ('.json','.safetensors','.txt') or path.name.endswith('.model'))}
        def harness_files():
            return {name:file_digest(HERE/name) for name in
                    ('model_quality_check.py','model_quality_policy.py','quality_gpt2_reference.py')}
        files=checkpoint_files()
        if files != policy['checkpoint_files'] or artifact_key(files) != policy['checkpoint_identity']:
            raise AssertionError('checkpoint/tokenizer file identity differs from the predeclared policy')
        report.update(harness_sources=harness_files(),checkpoint_identity=artifact_key(files),checkpoint_files=files,policy_identity=artifact_key(policy),
                      texts=list(policy['texts']),precision=policy['precision'],profile=policy['profile'],
                      versions={'torch':torch.__version__,'transformers':transformers.__version__,
                                'python':sys.version,'executable':sys.executable},
                      compiler={'python':python_identity(),'sdk':sdk_identity(policy['profile']),
                                'tools':{key:file_digest(os.environ[key]) for key in ('TSPC_OPT','TSPC_SCHED','OTS_ASM')}})
        tokenizer=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True)
        tokens=[tokenizer.encode(text,add_special_tokens=False) for text in policy['texts']]
        if any(not 2 <= len(ids) <= policy['max_context'] for ids in tokens):
            raise AssertionError('tokenized corpus is outside the fixed context policy; truncation is forbidden')
        positions=sum(len(ids)-1 for ids in tokens)
        if positions < policy['minimum_positions']:raise AssertionError('too few corpus positions')
        report.update(token_ids=tokens,corpus_identity=artifact_key({'texts':policy['texts'],'tokens':tokens}))
        (work/'corpus.json').write_text(json.dumps({'texts':policy['texts'],'tokens':tokens},indent=2))
        hf=AutoModelForCausalLM.from_pretrained(str(args.model),local_files_only=True,
                                               dtype=torch.float32,attn_implementation='eager').eval().cpu()
        model=ModelLayers(str(args.model))
        spec=model.cfg
        actual=dict(layers=spec.layers,hidden=spec.hidden,heads=spec.heads,ffn=spec.ffn,vocab=spec.vocab)
        if actual != policy['model']:raise AssertionError('complete model configuration differs from policy')
        report['model']=actual
        exported=[];native_times={'lower':[],'schedule':[]}
        original_export=model.make_stage_l0;original_run=staged._run_stage_checked
        def export(*a,**kw):
            start=time.perf_counter()
            try:return original_export(*a,**kw)
            finally:exported.append(time.perf_counter()-start)
        def native(command,*a,**kw):
            start=time.perf_counter()
            try:return original_run(command,*a,**kw)
            finally:native_times['schedule' if '--system' in command else 'lower'].append(time.perf_counter()-start)
        compile_start=time.perf_counter()
        if args.reuse_bundle is None:
            plan={'version':1,'profile':policy['profile'],'rows':1,
                  'meshes':[{'name':'m','axes':[{'name':'tp','size':1}],'chips':list(range(policy['chip_budget']))}],
                  'stages':[{'id':0,'mesh':'m','mode':'cutter'}]}
            with patch.object(model,'make_stage_l0',side_effect=export),patch.object(staged,'_run_stage_checked',side_effect=native):
                compiled=staged.compile_plan_compositional(model,plan,os.environ['TSPC_OPT'],os.environ['TSPC_SCHED'],
                    os.environ['OTS_ASM'],rows=1,slots=policy['slots'],state_slots=1,work_dir=work/'compiled')
            index=Path(compiled['deployment_manifest'])
        else:index=args.reuse_bundle.resolve()
        report.update(compile_wall_seconds=time.perf_counter()-compile_start,source_export_wall_seconds=exported,
                      native_compile_wall_seconds=native_times,reused_bundle=args.reuse_bundle is not None,
                      deployment=str(index),compiled_layers=spec.layers,output_vocabulary=spec.vocab)
        bundle=DeploymentManifest.read(index);graph=bundle.topology()
        if work.is_relative_to(bundle.root):raise ValueError('quality work must not be inside a reused bundle')
        if bundle.data['layers'] != spec.layers or bundle.data['vocab_size'] != spec.vocab:
            raise AssertionError('compiled deployment does not retain all layers and vocabulary')
        if len(bundle.data['stages']) != 1 or bundle.data['boundaries']:
            raise AssertionError('this campaign expects one complete cutter stage without host boundaries')
        admission=admit_cluster(bundle,range(graph['chips']),graph,profile=policy['profile'])
        report.update(chips=graph['chips'],stage_instances=len(bundle.data['stages']),
                      artifact_bytes=sum(p.stat().st_size for p in bundle.root.rglob('*') if p.is_file()),
                      artifact_identity=artifact_key({p.relative_to(bundle.root).as_posix():file_digest(p)
                          for p in bundle.root.rglob('*') if p.is_file()}),
                      host_boundary_count=0,host_forwarding_wall_seconds=0.,
                      assembly_wall_seconds=[],object_bytes_per_assembly=[],calibration_wall_seconds=[],load_wall_seconds=[],
                      native_cycles=[],step_wall_seconds=[],embedding_wall_seconds=[])
        residents,embed=weights.residents(str(args.model),spec,policy['slots'])
        if checkpoint_files() != files:raise AssertionError('checkpoint changed while compiling/loading')
        original_calibrate=timing.calibrate
        def calibrate(*a,**kw):
            start=time.perf_counter()
            try:return original_calibrate(*a,**kw)
            finally:report['calibration_wall_seconds'].append(time.perf_counter()-start)
        class MeasuredLoader(BundleLoader):
            def _assemble(self,*a,**kw):
                start=time.perf_counter();objects=super()._assemble(*a,**kw)
                report['assembly_wall_seconds'].append(time.perf_counter()-start)
                report['object_bytes_per_assembly'].append(sum(len(value) for value in objects))
                return objects
        candidates=[];fp32=[];precision=[];targets=[];state_count=0;max_kv=0.
        for document,ids in enumerate(tokens):
            oracle=GPT2PrecisionOracle(hf)
            with torch.inference_mode():reference=hf(input_ids=torch.tensor([ids],dtype=torch.long)).logits[0,:-1].numpy().copy()
            fp32.extend(reference);targets.extend(ids[1:])
            load_start=time.perf_counter()
            with patch.object(timing,'calibrate',side_effect=calibrate):
                cluster=MeasuredLoader(os.environ['OTS_ASM']).load(admission,residents.__getitem__)
            report['load_wall_seconds'].append(time.perf_counter()-load_start)
            try:
                replica=cluster.replicas[0]
                for position,token in enumerate(ids[:-1]):
                    start=time.perf_counter();embedded=weights.embed_row(embed,token,position)[None].copy()
                    report['embedding_wall_seconds'].append(time.perf_counter()-start)
                    batch=StepBatch({'x':embedded},np.array([position],np.int32),
                        np.array([list(range((position+16)//16))],np.int32),np.array([position+1],np.int32),
                        np.array([0,1],np.int32),np.array([0],np.int32),np.array([0],np.int32))
                    start=time.perf_counter();result=replica.step(batch)
                    report['step_wall_seconds'].append(time.perf_counter()-start);report['native_cycles'].append(result.cycles)
                    if result.outputs.shape != (1,spec.vocab):raise AssertionError('incomplete native vocabulary output')
                    candidates.append(result.outputs[0].copy())
                    expected,state=oracle.step(token,position);precision.append(expected[0])
                    for layer,(keys,values) in enumerate(state):
                        for name,wanted in (('kpool',keys),('vpool',values)):
                            actual_state=replica.export_state(0,0,f'l{layer}_{name}',(0,position+1),verify_replicas=True)
                            if actual_state.shape != wanted.shape or not np.isfinite(actual_state).all():
                                raise AssertionError('native KV layout/values disagree with independent oracle')
                            error=float(np.max(np.abs(actual_state.astype(np.float32)-wanted.astype(np.float32))))
                            max_kv=max(max_kv,error);state_count+=1
                            if error > policy['max_kv_abs']:
                                np.savez(work/'failure-state.npz',actual=actual_state,reference=wanted)
                                raise AssertionError(f'KV quality failed at document {document}, position {position}, layer {layer}, {name}: {error}')
            finally:cluster.close()
            print(f'completed document {document+1}/{len(tokens)}: {len(ids)-1} positions',flush=True)
        if checkpoint_files() != files or harness_files() != report['harness_sources']:
            raise AssertionError('checkpoint or quality harness changed during the campaign')
        report.update(compared_positions=len(candidates),state_comparisons=state_count,max_kv_abs=max_kv,cleanup_complete=True)
        candidate=np.asarray(candidates,np.float32);labels=np.asarray(targets,np.int64)
        np.savez_compressed(work/'logits.npz',candidate=candidate,fp32=np.asarray(fp32,np.float32),
                            precision=np.asarray(precision,np.float32),targets=labels)
        report['fp32_metrics']=measure_logits(candidate,np.asarray(fp32,np.float32),labels)
        report['precision_metrics']=measure_logits(candidate,np.asarray(precision,np.float32),labels)
        enforce_metrics(report['fp32_metrics'],policy['fp32_thresholds'])
        enforce_metrics(report['precision_metrics'],policy['precision_thresholds'])
        validate_evidence(report,policy)
        report.update(passed=True,status='complete',model_quality='measured_complete_fixed_corpus',
                      campaign_wall_seconds=time.perf_counter()-campaign_start,
                      iss_step_tokens_per_second=len(candidates)/sum(report['step_wall_seconds']),
                      iss_step_and_embedding_tokens_per_second=len(candidates)/(sum(report['step_wall_seconds'])+sum(report['embedding_wall_seconds'])),
                      process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      native_child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024,
                      timing_domain='Synchronous ISS and Python host measurements; no physical throughput qualification')
        publish();print(json.dumps(report,indent=2));return 0
    except Exception as error:
        report.update(passed=False,status='failed',error=f'{type(error).__name__}: {error}')
        if 'candidates' in locals() and candidates:
            np.savez_compressed(work/'partial-logits.npz',candidate=np.asarray(candidates,np.float32),
                                fp32=np.asarray(fp32,np.float32),precision=np.asarray(precision,np.float32),
                                targets=np.asarray(targets,np.int64))
        publish()
        raise


if __name__=='__main__':sys.exit(main())
