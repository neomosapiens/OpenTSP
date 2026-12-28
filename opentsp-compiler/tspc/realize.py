"""Realize selected placement stages before publishing a deployable plan."""
import tempfile
import hashlib
import json

from tspc.compilation import NoFeasiblePlacement, RealizationFailure, StageCompilationError


def solve_realized_plan(provider, cost_cache, tspc_opt, tspc_sched, *, solve_options=None,
                        realize_options=None, max_attempts=64):
    """Search, realize and conservatively exclude failing stage configurations.

    Only typed native-stage failures are retried. Missing tools, filesystem errors
    and programming errors propagate. Exhaustion is not a global infeasibility
    proof: the cost model and physical-placement policy remain bounded heuristics.
    """
    from tspc.search import solve_dp
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError('max_attempts must be a positive integer')
    search_options = dict(solve_options or {})
    excluded = set(search_options.pop('excluded_stages', ()))
    native_options = {name: search_options[name] for name in
                      ('rows', 'slots', 'state_slots', 'window', 'groups', 'vocab_argmax', 'topology_path')
                      if name in search_options}
    native_options.update(realize_options or {})
    rejections, seen = [], set()
    for attempt in range(1, max_attempts + 1):
        try:
            plan, analysis = solve_dp(provider, cost_cache, excluded_stages=frozenset(excluded), **search_options)
        except NoFeasiblePlacement as error:
            if not rejections:
                raise
            raise RealizationFailure('no modeled candidate survives native-stage rejections', rejections) from error
        identity = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        if identity in seen:
            raise RealizationFailure('search repeated a rejected candidate without progress', rejections)
        seen.add(identity)
        try:
            result = verify_selected_plan_cost_only(provider, plan, tspc_opt, tspc_sched, **native_options)
        except StageCompilationError as error:
            excluded.add(error.signature)
            rejections.append({'attempt': attempt, 'plan_sha256': identity, 'stage_id': error.stage_id,
                               'stage_signature': list(error.signature), 'diagnostic': str(error.cause)[-8000:]})
            continue
        analysis['selected_realization'] = result
        if 'stages' in analysis:
            modeled = sum(stage['stage_cycles'] for stage in analysis['stages'])
            analysis['selected_realization'] = dict(result, modeled_stage_schedule_end=modeled,
                stage_estimate_relative_error=abs(modeled - result['schedule_end']) / max(1, result['schedule_end']))
        analysis['realization_rejections'] = rejections
        analysis['realization_attempts'] = attempt
        analysis['evidence'] = 'native_stage_schedules'
        return plan, analysis
    raise RealizationFailure(f'native realization exhausted its {max_attempts}-attempt budget', rejections)


def verify_selected_plan_cost_only(provider, plan, tspc_opt, tspc_sched, **options):
    """Compile every unique full stage, including stages in deployments >512 chips.

    This establishes native scheduling/resource feasibility. It measures static
    device schedules, excludes host forwarding, and does not establish numerical
    correctness or device completion timing. Exceptions prevent plan publication.
    """
    from tspc.staged import compile_plan_compositional

    with tempfile.TemporaryDirectory(prefix='tspc_selected_') as work:
        compiled = compile_plan_compositional(provider, plan, tspc_opt, tspc_sched, None,
                                             work_dir=work, cost_only=True, **options)
    stages = []
    for stage in compiled['stages']:
        template = compiled['templates'][stage['tmpl_key']]
        cost = template['cost']
        stages.append({'stage_id': stage['stage_id'], 'template': stage['tmpl_key'],
                       'chips': cost['chips'], 'schedule_end': cost['schedule_end']})
    return {'evidence': 'native_stage_schedules', 'timing_domain': 'device_schedule_excluding_host_forwarding',
            'unique_compiles': compiled['unique_compiles'], 'stages': stages,
            'schedule_end': sum(s['schedule_end'] for s in stages),
            'numerically_verified': False, 'device_timing_calibrated': False}
