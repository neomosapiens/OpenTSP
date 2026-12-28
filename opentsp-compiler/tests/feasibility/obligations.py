"""Independent source-side coverage accounting. No compiler or model registries."""

from collections import Counter
from itertools import product


def required_edges(domain):
    """Expand one input binding domain in operand order, including repeated uses."""
    choices = {"fixed": "0", "runtime": "1", "fixed-or-runtime": "01"}
    return tuple("".join(row) for row in product(*(choices[mode] for mode in domain)))


def reconcile_edges(required, generated, observed):
    """Compare complete identities. Do not infer requirements from either producer."""
    expected, proposed, measured = map(Counter, (required, generated, observed))
    if not expected or any(n != 1 for n in expected.values()):
        raise ValueError("empty or duplicate source obligations")
    problems = {
        "missing": expected.keys() - proposed.keys(),
        "unexecuted": (expected.keys() & proposed.keys()) - measured.keys(),
        "unexpected_generated": proposed.keys() - expected.keys(),
        "unexpected_observed": measured.keys() - proposed.keys(),
        "duplicate_generated": {k for k, n in proposed.items() if n > 1},
        "duplicate_observed": {k for k, n in measured.items() if n > 1},
    }
    return {key: sorted(values) for key, values in problems.items() if values}
