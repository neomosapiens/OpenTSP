"""Qualify a relocated, fully loaded single-row dense decoder on the ISS.

Every stage stays loaded across steps. Distinct logical weights, intermediate
outputs and mutable pools are compared to persistent L1 references. This checks
deployment execution, not source legalization, physical hardware or C2C boundary
transport (the runtime forwards boundaries through the host).
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time


def validate_complete_evidence(report, *, required_chips, expected):
    from tspc.evidence import validate_complete_evidence as _validate
    return _validate(report, required_chips=required_chips, expected=expected)


def read_expectation(path):
    from tspc.evidence import DeploymentExpectation
    return DeploymentExpectation.from_dict(json.loads(Path(path).read_text()))


def forged_receipts(report):
    """Six self-consistent mutations of a genuine whole-deployment report."""
    def forge(edit_record, **totals):
        bad = deepcopy(report)
        for rec in bad["instance_records"]:
            edit_record(rec)
        bad.update(totals)
        return bad

    def zero_hashes(rec):
        rec["output_sha256"] = "0" * 64
        if rec["stage_id"]:
            rec["predecessor_output_sha256"] = "0" * 64

    yield "hardware_c2c", forge(lambda r: None, boundary_transport="hardware_c2c", cross_rack_transfers=[None])
    yield "state_coverage", forge(lambda r: r.update(state_comparisons=int(r["stage_id"] == 0)),
                                  state_comparisons=report["steps"])
    yield "placement", forge(lambda r: r.update(phys_chips=[c + 1000 for c in r["phys_chips"]]))
    yield "weights", forge(lambda r: r.update(weight_fingerprint=f"w{r['stage_id']}"),
                           weight_fingerprints=[f"w{s}" for s in range(report["stages"])])
    yield "cycles", forge(lambda r: r.update(cycles=1), device_cycles=0)
    yield "output_hashes", forge(zero_hashes)


def qualify_loaded_deployment(index, ots_asm, *, work_dir, steps=3, required_chips=289, seed=71):
    import numpy as np
    from tspc import machine, staged, step_args, tile_interp
    from tspc.evidence import DeploymentExpectation
    from tspc.executor import StepBatch
    from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    report = {'passed': False, 'status': 'incomplete', 'skipped': [],
              'boundary_transport': 'host_mediated', 'hardware_rack_crossings': 0,
              'physical_hardware': False, 'independent_source_oracle': False,
              'oracle': 'persistent_L1_interpreter', 'instance_records': []}
    evidence = work / 'evidence.json'
    def save():
        evidence.write_text(json.dumps(report, indent=2) + '\n')
    save()
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        raise ValueError('qualification requires at least two steps')
    original = DeploymentManifest.read(index)
    if original.data.get('dp_replicas') != 1 or original.data.get('rows') != 1:
        raise ValueError('this fixture requires a single-replica, single-row dense decoder')
    if (original.data.get('execution_kind', 'decoder') != 'decoder'
            or original.data.get('output_mode') != 'full_logits'):
        raise ValueError('this fixture requires decoder full-logit outputs')
    if steps > min(original.data['slots'] - 1, original.data['page_size']):
        raise ValueError('steps must fit the first page and exclude the padding sink')
    destination = Path(tempfile.mkdtemp(prefix='loaded-', dir=work)) / 'relocated'
    if destination.resolve().is_relative_to(original.root.resolve()):
        raise ValueError('qualification work must be outside the source bundle')
    shutil.copytree(original.root, destination)
    bundle = DeploymentManifest.read(destination / Path(index).name)
    topology = bundle.topology()
    allocation = sorted({chip for stage in bundle.data['stages'] for chip in stage['phys_chips']})
    if len(allocation) != required_chips:
        raise ValueError(f'expected {required_chips} owned chips, got {len(allocation)}')
    admission = admit_cluster(bundle, allocation, topology)
    stages = sorted(bundle.data['stages'], key=lambda s: s['stage_id'])
    weights, reference_residents, fingerprints = {}, {}, []
    machine.use(bundle.data['profile'])
    vl = machine.get().vlanes
    fingerprints_by_id = {}
    for stage in stages:
        template = admission.templates[stage['tmpl_key']]
        values = staged._synthesize_stage_args(template.arg_specs, seed=seed + stage['stage_id'])
        identity = hashlib.sha256()
        for name, shape, dtype, role in template.arg_specs:
            if role == 'weight':
                logical = stage['sym_remap'].get(name, name)
                value = weights.setdefault(logical, values[name])
                values[name] = value
                identity.update(name.encode())
                identity.update(value.tobytes())
            elif role == 'state':
                if len(shape) != 3 or dtype != 'f16':
                    raise ValueError('this dense fixture requires rank-three f16 KV state')
                values[name] = np.zeros(shape, np.float16)
        fp = identity.hexdigest()
        fingerprints.append(fp)
        fingerprints_by_id[stage['stage_id']] = fp
        reference_residents[stage['stage_id']] = step_args.residents(
            template.arg_specs, values, vl, l1_text=template.l1_text)
    if len(set(fingerprints)) != len(stages):
        raise ValueError('each stage must have distinct weight contents')
    report.update(chips=len(allocation), stages=len(stages), steps=steps,
                  relocated_bundle=True, distinct_stage_weights=True,
                  weight_fingerprints=fingerprints, profile=bundle.data['profile'],
                  loaded_stages=0, stage_executions=0, stage_output_comparisons=0,
                  state_comparisons=0, device_cycles=0)
    save()
    cluster = None
    restored_steps = []
    load_start = time.perf_counter()
    try:
        cluster = BundleLoader(ots_asm, link_latency=209).load(admission, weights.__getitem__)
        replica = cluster.replicas[0]
        report['load_wall_seconds'] = time.perf_counter() - load_start
        report['loaded_stages'] = len(replica.program.stages)
        observed, order = {}, []
        for loaded in replica.program.stages:
            original_step = loaded.runtime.step
            restored_steps.append((loaded.runtime, loaded.runtime.__dict__.get('step')))
            sid = loaded.stage['stage_id']
            tmpl = admission.templates[loaded.stage['tmpl_key']]
            first_name, first_shape, _, _ = tmpl.arg_specs[0]
            first_width = int(np.prod(first_shape[1:])) if len(first_shape) > 1 else int(first_shape[0])
            def observe(*args, _step=original_step, _sid=sid, _loaded=loaded,
                        _first_name=first_name, _first_width=first_width, **kwargs):
                l1_arg_vec = args[0]
                chunks = [
                    np.array(l1_arg_vec[idx], copy=True)
                    for idx, desc in sorted(
                        ((idx, desc) for idx, desc in enumerate(_loaded.arg_listing)
                         if desc[0] == _first_name and len(desc) >= 4),
                        key=lambda item: (int(item[1][1]), int(item[1][2]), int(item[1][3])),
                    )
                ]
                actual_in = step_args.logits_of(chunks, 1, _first_width, vl) if chunks else None
                outputs, cycles = _step(*args, **kwargs)
                order.append(_sid)
                observed[_sid] = ([value.copy() for value in outputs], cycles, actual_in)
                return outputs, cycles
            loaded.runtime.step = observe
        inputs = {}
        for stage in stages:
            template = admission.templates[stage['tmpl_key']]
            for name, shape, dtype, role in template.arg_specs:
                if role != 'runtime' or dtype != 'f32':
                    continue
                logical = stage['sym_remap'].get(name, name)
                if logical not in inputs:
                    if 'rope_cos' in name:
                        inputs[logical] = np.ones(shape, np.float32)
                    elif 'rope_sin' in name:
                        inputs[logical] = np.zeros(shape, np.float32)
                    else:
                        inputs[logical] = np.random.default_rng(seed + 1000).normal(0, .1, shape).astype(np.float32)
        first_rows, previous_states = {}, {}
        oracle_prev_state_sha = {}
        oracle_first_row_sha = {}
        oracle_changed_total = 0
        oracle_state_row_sha256 = []
        preserved, changed = 0, 0
        oracle_sha256 = []
        layouts = [admission.templates[s['tmpl_key']].manifest['state_layout'] for s in stages]
        state_names_by_stage = tuple(
            tuple(sorted({p['sym'] for tensor in layout['tensors'] for p in tensor['placements']}))
            for layout in layouts
        )
        state_names_by_id = {
            stage['stage_id']: state_names_by_stage[idx] for idx, stage in enumerate(stages)
        }
        report['oracle_wall_seconds'] = report['step_wall_seconds'] = 0.
        def bits(actual, expected, label):
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise AssertionError(f'{label}: shape/dtype mismatch')
            if not np.array_equal(actual.view(np.uint8), expected.view(np.uint8)):
                raise AssertionError(f'{label}: byte mismatch')
        for step in range(steps):
            batch = StepBatch(inputs, np.array([step], np.int32),
                              np.arange(bundle.data['slots'] // bundle.data['page_size'], dtype=np.int32)[None, :],
                              np.array([step + 1], np.int32), np.array([0, 1], np.int32),
                              np.array([0], np.int32), np.array([0], np.int32))
            logical_args = dict(inputs, slots=batch.slot_mapping, pos=np.array([step], np.int32),
                                tables=batch.page_table, lens=batch.visible_lens)
            expected_outputs = {}
            step_state_maps = []
            activation = None
            oracle_start = time.perf_counter()
            for stage in stages:
                sid = stage['stage_id']
                template = admission.templates[stage['tmpl_key']]
                values = {name: logical_args[stage['sym_remap'].get(name, name)]
                          for name, _, _, role in template.arg_specs if role == 'runtime'}
                first_input = template.arg_specs[0][0]
                if activation is not None:
                    values[first_input] = activation
                arguments = step_args.l1_args(step_args.arg_listing(template.l1_text), values, vl,
                                               staged._default_visible_fn(logical_args, bundle.data['page_size']))
                raw = tile_interp.run(template.l1_text, reference_residents[sid], arguments)
                stage_state_map = {}
                for sname in state_names_by_id[sid]:
                    s_arr = reference_residents[sid][sname]
                    s_sha = hashlib.sha256(np.ascontiguousarray(s_arr).view(np.uint8).tobytes()).hexdigest()
                    stage_state_map[sname] = s_sha
                    key = (sid, sname)
                    if step == 0:
                        oracle_first_row_sha.setdefault(sid, {})[sname] = hashlib.sha256(
                            np.ascontiguousarray(s_arr[0]).view(np.uint8).tobytes()
                        ).hexdigest()
                    elif s_sha != oracle_prev_state_sha[key]:
                        oracle_changed_total += 1
                    oracle_prev_state_sha[key] = s_sha
                step_state_maps.append(stage_state_map)
                shape, dtype = template.out_specs[0]
                if dtype != 'f32' or len(shape) != 2:
                    raise ValueError('dense stage output must be a rank-two f32 tensor')
                activation = step_args.logits_of(raw, 1, shape[1], vl)
                if not np.all(np.isfinite(activation)):
                    raise AssertionError(f'stage {sid}: oracle produced nonfinite outputs')
                expected_outputs[sid] = activation
            report['oracle_wall_seconds'] += time.perf_counter() - oracle_start
            oracle_state_row_sha256.append(tuple(step_state_maps))
            oracle_sha256.append(tuple(hashlib.sha256(np.ascontiguousarray(expected_outputs[s['stage_id']]).tobytes())
                                       .hexdigest() for s in stages))
            observed.clear()
            order.clear()
            launch = time.perf_counter()
            actual = replica.step(batch)
            report['step_wall_seconds'] += time.perf_counter() - launch
            if order != [s['stage_id'] for s in stages]:
                raise AssertionError('every loaded stage must execute once in order')
            if actual.cycles != replica.classify(batch)[1]:
                raise AssertionError('loaded deployment timing differs from classification')
            report['device_cycles'] += actual.cycles
            prev_out_sha = None
            prev_out_arr = None
            for loaded in replica.program.stages:
                sid = loaded.stage['stage_id']
                raw, stage_cycles, actual_in = observed[sid]
                want = expected_outputs[sid]
                actual_out = step_args.logits_of(raw, 1, want.shape[1], vl)
                bits(actual_out, want, f'stage {sid} step {step}')
                out_sha = hashlib.sha256(np.ascontiguousarray(actual_out).view(np.uint8).tobytes()).hexdigest()
                if sid > 0:
                    if actual_in is None:
                        raise AssertionError(f'stage {sid} step {step}: missing forwarded device input')
                    bits(actual_in, prev_out_arr, f'stage {sid} step {step} forwarded predecessor output')
                    pred_in_sha = hashlib.sha256(
                        np.ascontiguousarray(actual_in).view(np.uint8).tobytes()
                    ).hexdigest()
                    if pred_in_sha != prev_out_sha:
                        raise AssertionError(f'stage {sid} step {step}: predecessor output digest mismatch')
                    input_source = 'predecessor_device_output'
                    pred_sid = sid - 1
                    pred_sha = pred_in_sha
                else:
                    input_source = 'external'
                    pred_sid = None
                    pred_sha = None
                report['stage_output_comparisons'] += 1
                stage_state_checks = 0
                stage_persistent_checks = 0
                stage_changed_checks = 0
                state_rows = []
                for name, state in sorted(loaded.runtime.pools().items()):
                    bits(state, reference_residents[sid][name], f'stage {sid} state {name} step {step}')
                    key = sid, name
                    first_row_sha = hashlib.sha256(
                        np.ascontiguousarray(state[0]).view(np.uint8).tobytes()
                    ).hexdigest()
                    state_sha = hashlib.sha256(
                        np.ascontiguousarray(state).view(np.uint8).tobytes()
                    ).hexdigest()
                    if step == 0:
                        first_rows[key] = state[0].copy()
                        p_chk = False
                        c_chk = False
                        row_changed = False
                    else:
                        bits(state[0], first_rows[key], f'stage {sid} persistent first token {name}')
                        p_chk = True
                        c_chk = True
                        row_changed = not np.array_equal(state.view(np.uint8), previous_states[key].view(np.uint8))
                        preserved += 1
                        changed += int(row_changed)
                        stage_persistent_checks += 1
                        stage_changed_checks += int(row_changed)
                    previous_states[key] = state.copy()
                    report['state_comparisons'] += 1
                    stage_state_checks += 1
                    state_rows.append({
                        'name': name,
                        'persistent_row_checked': p_chk,
                        'changed_checked': c_chk,
                        'changed': row_changed,
                        'first_row_sha256': first_row_sha,
                        'state_sha256': state_sha,
                    })
                report['instance_records'].append({
                    'step': step,
                    'stage_id': sid,
                    'phys_chips': list(loaded.stage['phys_chips']),
                    'weight_fingerprint': fingerprints_by_id[sid],
                    'output_compared': True,
                    'output_sha256': out_sha,
                    'input_source': input_source,
                    'predecessor_stage_id': pred_sid,
                    'predecessor_output_sha256': pred_sha,
                    'state_comparisons': stage_state_checks,
                    'persistent_row_comparisons': stage_persistent_checks,
                    'changed_state_comparisons': stage_changed_checks,
                    'state_rows': state_rows,
                    'cycles': int(stage_cycles),
                })
                prev_out_sha = out_sha
                prev_out_arr = actual_out.copy()
            bits(actual.outputs, activation, f'final stage step {step}')
            report['stage_executions'] += len(order)
            save()
        if not preserved or not changed:
            raise AssertionError('persistent state must retain earlier tokens and acquire later tokens')
        report.update(persistent_state_verified=True, full_deployment_execution=True, passed=True,
                      status='complete', distinct_chips=len(allocation),
                      persistent_row_comparisons=preserved, changed_state_comparisons=changed,
                      wall_timing_domain='ISS simulation and Python orchestration, excluding oracle and loading')
        # Placement comes from the source manifest, state from the compiled layout, cycles
        # from load-time calibration and outputs/state transitions from the L1 oracle, never from the report.
        state_counts = tuple(len(names) for names in state_names_by_stage)
        expected = DeploymentExpectation(
            placement=tuple(tuple(s['phys_chips'])
                            for s in sorted(original.data['stages'], key=lambda s: s['stage_id'])),
            weight_fingerprints=tuple(fingerprints),
            state_tensors=state_counts,
            stage_cycles=tuple(loaded.run_cycles for loaded in replica.program.stages),
            output_sha256=tuple(oracle_sha256),
            expected_status='complete',
            persistent_row_comparisons=sum(state_counts) * (steps - 1),
            changed_state_comparisons=oracle_changed_total,
            state_names=state_names_by_stage,
            oracle='persistent_L1_interpreter',
            require_completion_fields=True,
            state_row_sha256=tuple(oracle_state_row_sha256),
            first_row_sha256=tuple(oracle_first_row_sha.get(s['stage_id'], {}) for s in stages),
            expected_profile=bundle.data['profile'],
            expected_physical_hardware=False,
            expected_independent_source_oracle=False)
        (work / 'expectation.json').write_text(json.dumps(expected.to_dict(), indent=2) + '\n')
        validate_complete_evidence(report, required_chips=required_chips, expected=expected)
    finally:
        for runtime, previous in restored_steps:
            if previous is None:
                del runtime.step
            else:
                runtime.step = previous
        if cluster is not None:
            cluster.close()
    # Resource release is part of qualification. A close failure must leave the
    # previously written incomplete record, not a successful result.
    import resource
    import sys
    report['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == 'darwin' else 1024)
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--asm', required=True)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--require-chips', type=int, default=289)
    args = parser.parse_args()
    from qualification_report import begin
    begin(args.out, "full_deployment")
    if not __debug__:
        parser.error('qualification requires assertions enabled')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'passed': False, 'status': 'incomplete'}) + '\n')
    report = qualify_loaded_deployment(args.bundle, args.asm, work_dir=args.work,
                                       steps=args.steps, required_chips=args.require_chips)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    shutil.copyfile(args.work / 'expectation.json', args.out.with_suffix('.expected.json'))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
