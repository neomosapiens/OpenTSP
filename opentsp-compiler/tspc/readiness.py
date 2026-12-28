"""Fail-closed requirements/evidence accounting for compiler readiness reviews.

This checks evidence consistency, completeness and identity. It does not attest
hardware or replace review of the semantic coverage and independent test oracles.
No model, device or optional frontend dependency is imported here.
"""
from hashlib import sha256
import json
from pathlib import Path


CRITERIA = (
    'frontend_semantics', 'typed_operator_lowering', 'dag_composition',
    'resource_fallback', 'profile_generality', 'collective_libraries',
    'artifact_admission', 'serving_lifecycle', 'host_device_boundary',
    'compiler_fidelity', 'model_quality', 'full_workload', 'test_effectiveness',
    'architecture_extensibility', 'standalone_isolation', 'documentation',
    'performance',
)
_CASE_FIELDS = {'id', 'kind', 'execution', 'harness', 'harness_sha256'}
_COUNT_FIELDS = {'discovered', 'executed', 'passed', 'skipped', 'errors', 'failures'}
_EXECUTION_RANK = {'static': 0, 'iss': 1, 'actual_engine': 2}
_MINIMUM_EXECUTION = {key: ('actual_engine' if key in
    {'serving_lifecycle', 'host_device_boundary', 'full_workload'} else 'static' if key in
    {'model_quality', 'documentation'} else 'iss') for key in CRITERIA}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(path):
    value = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _path(root, relative):
    _require(isinstance(relative, str) and relative and not Path(relative).is_absolute() and
             '..' not in Path(relative).parts, 'artifact path must stay within its root')
    path = (root/relative).resolve()
    _require(path.is_relative_to(root.resolve()) and path.is_file(), 'missing or escaped artifact: '+relative)
    return path


def _json(path):
    def unique(pairs):
        result = {}
        for name, value in pairs:
            _require(name not in result, 'duplicate JSON field: '+name)
            result[name] = value
        return result
    def invalid(value):
        raise ValueError('nonfinite JSON value: '+value)
    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=invalid)


def _same(left, right):
    # JSON identity distinguishes booleans, integers and floats, unlike Python ==.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _case(value, files, *, measured=False):
    fields = _CASE_FIELDS | ({'outcome'} if measured else set())
    _require(isinstance(value, dict) and set(value) == fields, 'invalid case fields')
    _require(all(isinstance(value[k], str) and value[k] for k in _CASE_FIELDS), 'invalid case value')
    _require(value['kind'] in ('positive', 'adverse') and value['execution'] in ('static', 'iss', 'actual_engine'),
             'invalid case kind/execution')
    _require(value['harness'] in files and _sha(value['harness_sha256']) and
             value['harness_sha256'] == files[value['harness']], 'case harness identity mismatch')
    if measured:
        _require(value['outcome'] == 'passed', 'case did not pass: '+value['id'])


def _candidate(path):
    data = _json(path)
    _require(isinstance(data, dict) and type(data.get('version')) is int and data['version'] == 1 and
             isinstance(data.get('files'), dict) and data['files'], 'invalid candidate manifest')
    for name, expected in data['files'].items():
        _require(_sha(expected) and _digest(_path(path.parent, name)) == expected,
                 'current candidate file identity mismatch: '+name)
    return data['files']


def _requirements(path, files):
    data = _json(path)
    _require(isinstance(data, dict) and type(data.get('version')) is int and data['version'] == 1 and
             isinstance(data.get('criteria'), dict) and set(data['criteria']) == set(CRITERIA),
             'requirements must cover every fixed readiness criterion')
    for key, item in data['criteria'].items():
        _require(isinstance(item, dict) and set(item) == {'cases', 'facts'} and
                 isinstance(item['cases'], list) and item['cases'] and isinstance(item['facts'], dict),
                 'invalid requirements for '+key)
        for case in item['cases']:
            _case(case, files)
        _require(len({case['id'] for case in item['cases']}) == len(item['cases']), 'duplicate required case')
        _require({case['kind'] for case in item['cases']} == {'positive', 'adverse'},
                 'criterion requires positive and adverse cases: '+key)
        _require(any(case['kind'] == 'positive' and _EXECUTION_RANK[case['execution']] >=
                     _EXECUTION_RANK[_MINIMUM_EXECUTION[key]] for case in item['cases']),
                 'criterion requires '+_MINIMUM_EXECUTION[key]+' positive execution: '+key)
        if key == 'full_workload':
            facts = item['facts']
            _require(all(type(facts.get(name)) is int and facts[name] > 0
                         for name in ('actual_iss_chips', 'layers', 'vocabulary')) and
                     all(isinstance(facts.get(name), str) and facts[name] for name in ('engine', 'profile')) and
                     _sha(facts.get('checkpoint_identity')) and facts.get('host_model_numerics') is False,
                     'full workload requires complete measured chip/model/engine/host-boundary facts')
    return data['criteria']


def _receipt(path, files, candidate_hash, requirements_hash):
    data = _json(path)
    _require(isinstance(data, dict) and type(data.get('version')) is int and data['version'] == 1 and data.get('kind') == 'test_campaign' and
             data.get('passed') is True, 'incomplete or invalid campaign receipt')
    _require(data.get('candidate_sha256') == candidate_hash and data.get('requirements_sha256') == requirements_hash,
             'stale candidate or requirements identity')
    counts, cases = data.get('counts'), data.get('cases')
    _require(isinstance(counts, dict) and set(counts) == _COUNT_FIELDS and
             all(type(value) is int and value >= 0 for value in counts.values()) and
             isinstance(cases, list) and cases, 'invalid campaign counts/cases')
    _require(counts['discovered'] == counts['executed'] == counts['passed'] == len(cases) and
             counts['skipped'] == counts['errors'] == counts['failures'] == 0, 'partial or skipped campaign')
    for case in cases:
        _case(case, files, measured=True)
    _require(len({case['id'] for case in cases}) == len(cases), 'duplicate measured case')
    _require(isinstance(data.get('facts'), dict), 'missing measured facts')
    return {case['id']: {key: value for key, value in case.items() if key != 'outcome'} for case in cases}, data['facts']


def evaluate_audit(audit, *, candidate, requirements):
    """Return blockers; missing/unverified criteria can never yield passed=True.

    Candidate and requirements are explicit caller inputs, not selected by an
    evidence file. Each relative artifact resolves within its owning root.
    """
    report = {'version': 1, 'passed': False, 'blockers': {}, 'verified': []}
    try:
        audit, candidate, requirements = map(lambda p: Path(p).resolve(), (audit, candidate, requirements))
        files = _candidate(candidate)
        required = _requirements(requirements, files)
        candidate_hash, requirements_hash = _digest(candidate), _digest(requirements)
        data = _json(audit)
        _require(isinstance(data, dict) and type(data.get('version')) is int and data['version'] == 1 and
                 data.get('candidate_sha256') == candidate_hash and
                 data.get('requirements_sha256') == requirements_hash, 'audit identity mismatch')
        _require(isinstance(data.get('criteria'), dict) and set(data['criteria']) == set(CRITERIA),
                 'audit must cover every fixed criterion exactly once')
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        report['blockers']['audit'] = [str(error)]
        return report
    cache = {}
    for key in CRITERIA:
        try:
            item = data['criteria'][key]
            _require(isinstance(item, dict) and item.get('status') == 'verified', 'criterion is unverified or missing')
            _require(isinstance(item.get('evidence'), list) and item['evidence'], 'criterion has no evidence')
            available = {}
            for reference in item['evidence']:
                _require(isinstance(reference, dict) and set(reference) == {'path', 'sha256'} and
                         _sha(reference['sha256']), 'invalid evidence reference')
                path = _path(audit.parent, reference['path'])
                _require(_digest(path) == reference['sha256'], 'evidence digest mismatch')
                identity = (str(path), reference['sha256'])
                if identity not in cache:
                    cache[identity] = _receipt(path, files, candidate_hash, requirements_hash)
                cases, facts = cache[identity]
                _require(_same(facts, required[key]['facts']), 'measured target/precision/placement facts differ')
                for name, case in cases.items():
                    _require(name not in available or _same(available[name], case), 'conflicting case evidence')
                    available[name] = case
            for case in required[key]['cases']:
                _require(case['id'] in available and _same(case, available[case['id']]),
                         'missing or incompatible required case: '+case['id'])
            report['verified'].append(key)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            report['blockers'][key] = [str(error)]
    report['passed'] = not report['blockers'] and len(report['verified']) == len(CRITERIA)
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--requirements', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    for source in (args.audit, args.candidate, args.requirements):
        aliases = args.out.absolute() == source.absolute()
        try:
            aliases = aliases or args.out.resolve() == source.resolve() or (
                args.out.exists() and source.exists() and args.out.samefile(source))
        except (OSError, RuntimeError):
            # Python 3.12 raises RuntimeError for a symlink loop. An invalid
            # source still needs to invalidate an earlier successful report.
            pass
        if aliases:
            parser.error('output must not alias an audit, candidate or requirements input')
    args.out.write_text(json.dumps({'passed': False, 'status': 'incomplete'})+'\n')
    result = evaluate_audit(args.audit, candidate=args.candidate, requirements=args.requirements)
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
