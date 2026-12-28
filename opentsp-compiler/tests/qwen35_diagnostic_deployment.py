"""Derive an admitted full-logit diagnostic from a complete greedy deployment.

Preceding layer artifacts remain byte-identical. Only the head is freshly
compiled, with explicit TP2 on the parent's final two physical chips. This is a
separate diagnostic identity; serving must use the original greedy deployment.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path


def restored_prefix(root, data, destination):
    """Restore the public deployment's serialized template/stage representation."""
    templates = {}
    stages = deepcopy(data['stages'][:-1])
    keys = {stage['tmpl_key'] for stage in stages}
    copied = {}
    for key, info in data['templates'].items():
        if key not in keys:
            continue
        paths = [info[name] for name in ('system_manifest', 'l1_mlir', 'stage_plan')]
        system = root/paths[0]
        manifest = json.loads(system.read_text())
        for chip in manifest['chip']:
            source = (system.parent/chip['ots']).resolve()
            relative = source.relative_to(root).as_posix()
            paths.append(relative)
            chip['ots'] = str(destination/relative)
        for relative in paths:
            payload = (root/relative).read_bytes()
            digest = sha256(payload).hexdigest()
            if digest != data['artifacts'][relative]:
                raise ValueError('parent artifact changed: '+relative)
            target = destination/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            copied[relative] = digest
        templates[key] = {
            'tmpl_id': info['tmpl_id'], 'sha256': info['sha256'], 'tmpl_key': key,
            'manifest': manifest, 'directory': destination/Path(paths[0]).parent,
            'arg_specs': [(name, list(shape), dtype, role) for name, shape, dtype, role in info['arg_specs']],
            'out_specs': [(list(shape), dtype) for shape, dtype in info['out_specs']],
            'compile_s': info['compile_s'],
        }
    for stage in stages:
        # Regenerate ordinary layer boundaries and global symbols through the
        # deployment writer. Serialized stage_io selects a different SSA path.
        for name in ('stage_io', 'dp_rank', 'rack_ids', 'sym_remap', 'template_id'):
            stage.pop(name, None)
    return templates, stages, copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    args.work = args.work.resolve()
    if args.work.exists():
        raise ValueError('diagnostic destination must be new')
    args.work.mkdir(parents=True)
    report_path = args.work/'report.json'
    report = {'passed': False, 'scope': 'derived_full_logits_compilation', 'device_execution': False}
    report_path.write_text(json.dumps(report)+'\n')
    import torch
    from opentsp_models import ModelLayers
    from tspc.compilation import file_digest
    from tspc.loader import DeploymentManifest, admit_cluster
    from tspc.model_binding import validate_binding, write_binding
    from opentsp_models.qwen3_5 import Config
    from tspc.quantized_checkpoint import QuantizedCheckpoint, package_metadata
    from tspc.staged import compile_plan_compositional, write_deployment
    torch.set_num_threads(2)
    manifest = DeploymentManifest.read(args.parent)
    data, root = manifest.data, manifest.root
    parent_digest = file_digest(root/'deployment.json')
    config, checkpoint = Config(str(args.model)), QuantizedCheckpoint(args.model)
    package_metadata(args.model)
    validate_binding(root, data, config)
    admit_cluster(manifest, range(16), manifest.topology())
    if not (data['layers'] == 24 and data['vocab_size'] == 248320 and data['dp_replicas'] == 1 and
            data['output_mode'] == 'greedy_id' and data['checkpoint_identity'] == checkpoint.identity and
            data['input_mode'] == 'token_ids' and data['stages'][-1]['is_head'] and
            data['stages'][-1]['phys_chips'] == [14, 15]):
        raise ValueError('parent is not the complete selected PP16 deployment')
    exceptions = {name: 'f16' for name, binding in checkpoint.manifest['bindings'].items()
                  if binding['kind'] == 'f16' and len(binding['shape']) == 2}
    provider = ModelLayers.from_spec('qwen3_5', config, quantization=checkpoint.spec,
        precision_exceptions=exceptions, input_mode='token_ids', context_bound=data['capacity']['context'])
    plan = {'version': 1, 'profile': data['profile'], 'rows': data['rows'], 'weight_banks': 2,
            'weight_dtype': 'w4a8', 'quantization': checkpoint.spec.to_json(), 'input_mode': 'token_ids',
            'checkpoint_identity': checkpoint.identity, 'capacity': data['capacity'], 'output_mode': 'full_logits',
            'meshes': [{'name': 'head', 'axes': [{'name': 'tp', 'size': 2}], 'chips': [14, 15]}],
            'stages': [{'id': len(data['stages'])-1, 'mesh': 'head', 'mode': 'explicit',
                        'chips': [14, 15], 'template': 'head'}]}
    head = compile_plan_compositional(provider, plan,
        *[os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')],
        rows=data['rows'], slots=data['slots'], state_slots=data['state_slots']+1,
        groups=data['groups'], window=data['window'], work_dir=args.work/'head')
    # The component output is not full-model qualification. Merge its freshly
    # compiled head into the admitted parent's unchanged prefix, then seal anew.
    templates, stages, copied = restored_prefix(root, data, args.work)
    for key, template in head['templates'].items():
        if key in templates:
            raise ValueError('diagnostic template identity collision')
        template['tmpl_id'] = max(t['tmpl_id'] for t in templates.values())+1
        templates[key] = template
    head_stage = head['stages'][0]
    head_stage['tmpl_id'] = templates[head_stage['tmpl_key']]['tmpl_id']
    stages.append(head_stage)
    artifact_dir = args.work/'diagnostic-artifacts'
    artifact_dir.mkdir()
    compiled = dict(profile=data['profile'], work_dir=args.work, artifact_dir=artifact_dir,
                    templates=templates, stages=stages)
    path = write_deployment(compiled, plan, model_id=data['model_id'], vocab_size=data['vocab_size'], layers=24,
        rows=data['rows'], groups=data['groups'], slots=data['slots'], state_slots=data['state_slots']+1,
        window=data['window'], weight_dtype='w4a8', output_mode='full_logits')
    derived = DeploymentManifest.read(path)
    write_binding(args.work, derived.data, config)
    admit_cluster(derived, range(16), derived.topology())
    for relative, digest in copied.items():
        if file_digest(args.work/relative) != digest:
            raise ValueError('diagnostic changed a preceding layer artifact: '+relative)
    for before, after in zip(data['stages'][:-1], derived.data['stages'][:-1], strict=True):
        if before != after:
            raise ValueError('diagnostic changed a preceding layer binding')
    if sorted(c for stage in derived.data['stages'] for c in stage['phys_chips']) != list(range(16)):
        raise ValueError('diagnostic did not preserve exactly sixteen chips')
    # Preserve the parent's serving bytes and identity throughout derivation.
    if file_digest(root/'deployment.json') != parent_digest or any(
            file_digest(root/relative) != digest for relative, digest in data['artifacts'].items()):
        raise ValueError('parent deployment changed during diagnostic derivation')
    report.update(passed=True, parent_sha256=parent_digest, deployment_sha256=file_digest(path),
        unchanged_prefix_artifacts=copied, diagnostic_head_axes=head_stage['axes'],
        diagnostic_head_chips=head_stage['phys_chips'], checkpoint_identity=checkpoint.identity,
        serving_execution=False, full_model_fidelity=False)
    report_path.write_text(json.dumps(report, sort_keys=True, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
