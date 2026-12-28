"""Failure-sensitive model-quality metrics; no device or model imports at startup."""
import math


def measure_logits(candidate, reference, targets):
    """Compare every vocabulary logit and next-token target in the supplied rows."""
    import numpy as np
    candidate, reference, targets = map(np.asarray, (candidate, reference, targets))
    if (candidate.ndim != 2 or candidate.shape != reference.shape or min(candidate.shape, default=0) < 1 or
            candidate.dtype.kind != 'f' or reference.dtype.kind != 'f' or
            not np.isfinite(candidate).all() or not np.isfinite(reference).all() or
            targets.shape != (candidate.shape[0],) or targets.dtype.kind not in 'iu' or
            np.any(targets < 0) or np.any(targets >= candidate.shape[1])):
        raise ValueError('quality comparison needs finite matching [positions,vocabulary] floats and valid integer targets')
    candidate, reference = candidate.astype(np.float64), reference.astype(np.float64)
    def nll(value):
        maxima = value.max(axis=1)
        return float(np.mean(maxima + np.log(np.exp(value-maxima[:,None]).sum(axis=1)) -
                             value[np.arange(len(value)), targets]))
    def exponential(value):
        try: return math.exp(value)
        except OverflowError: return math.inf
    cnll, rnll = nll(candidate), nll(reference)
    norms = np.linalg.norm(candidate,axis=1)*np.linalg.norm(reference,axis=1)
    dots = np.sum(candidate*reference,axis=1)
    cosine = np.divide(dots,norms,out=np.zeros_like(dots),where=norms!=0)
    cosine[(norms==0) & np.all(candidate==reference,axis=1)] = 1.
    errors = np.abs(candidate-reference)
    return {'positions':len(candidate),'vocabulary':candidate.shape[1],
            'max_abs':float(errors.max()),'mean_abs':float(errors.mean()),
            'cosine':float(cosine.min()),'mean_cosine':float(cosine.mean()),
            'top1_agreement':float(np.mean(candidate.argmax(axis=1)==reference.argmax(axis=1))),
            'candidate_nll':cnll,'reference_nll':rnll,
            'candidate_perplexity':exponential(cnll),'reference_perplexity':exponential(rnll),
            'perplexity_ratio':exponential(cnll-rnll)}


def enforce_metrics(metrics, thresholds):
    names = {'max_abs','mean_abs','min_cosine','min_top1_agreement','max_perplexity_ratio'}
    if set(thresholds) != names or any(type(value) not in (int,float) or not math.isfinite(value)
                                      for value in thresholds.values()):
        raise ValueError('invalid model quality threshold fields')
    if (thresholds['max_abs'] < 0 or thresholds['mean_abs'] < 0 or thresholds['max_perplexity_ratio'] <= 0 or
            not -1 <= thresholds['min_cosine'] <= 1 or not 0 <= thresholds['min_top1_agreement'] <= 1):
        raise ValueError('invalid model quality threshold ranges')
    failures = []
    for field in ('max_abs','mean_abs','cosine','top1_agreement','perplexity_ratio'):
        value = metrics[field]
        if type(value) not in (int,float) or not math.isfinite(value): failures.append(field)
    for field in ('max_abs','mean_abs'):
        if metrics[field] > thresholds[field]: failures.append(field)
    for field in ('cosine','top1_agreement'):
        if metrics[field] < thresholds['min_'+field]: failures.append(field)
    if metrics['perplexity_ratio'] > thresholds['max_perplexity_ratio']: failures.append('perplexity_ratio')
    if failures: raise AssertionError('model quality failed: '+', '.join(sorted(set(failures))))


def validate_evidence(report, policy):
    """Require complete corpus, checkpoint, vocabulary/state and successful cleanup."""
    def require(condition, message):
        if not condition: raise AssertionError('model quality evidence: '+message)
    require(report['checkpoint_identity'] == policy['checkpoint_identity'],'checkpoint identity mismatch')
    require(report['model'] == policy['model'] and
            all(type(value) is int for value in report['model'].values()),'complete model specification mismatch')
    require(report['texts'] == policy['texts'],'corpus text identity mismatch')
    require(type(report['compiled_layers']) is int and report['compiled_layers'] == policy['model']['layers'],'incomplete compiled layer set')
    require(type(report['output_vocabulary']) is int and report['output_vocabulary'] == policy['model']['vocab'],'incomplete output vocabulary')
    tokens = report['token_ids']
    require(isinstance(tokens,list) and len(tokens) == len(policy['texts']),'incomplete corpus')
    require(all(isinstance(ids,list) and 2 <= len(ids) <= policy['max_context'] and
                all(type(token) is int and 0 <= token < policy['model']['vocab'] for token in ids)
                for ids in tokens),'invalid or truncated tokenized corpus')
    positions = sum(len(ids)-1 for ids in tokens)
    require(positions >= policy['minimum_positions'] and type(report['compared_positions']) is int and
            report['compared_positions'] == positions,'missing next-token comparisons')
    require(type(report['state_comparisons']) is int and
            report['state_comparisons'] >= positions*policy['model']['layers']*2,'missing KV state comparisons')
    require(report['cleanup_complete'] is True,'device cleanup did not finish')
    cycles, walls = report['native_cycles'],report['step_wall_seconds']
    require(len(cycles) == positions and all(type(value) is int and value > 0 for value in cycles),
            'missing or invalid device cycle samples')
    require(len(walls) == positions and all(type(value) in (int,float) and math.isfinite(value) and value > 0
                                           for value in walls),'missing or invalid wall samples')
