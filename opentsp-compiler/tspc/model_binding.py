"""Optional serving semantic identity beside a portable decoder deployment.

Older decoder/tensor consumers need no sidecar. The SDK adapter requires it;
weights remain external and are checked by the ordinary resident loader.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from tspc.faults import AdmissionError


def execution_identity(data):
    stable = deepcopy(data)
    stable.pop('timing_summary', None)
    for template in stable['templates'].values():
        template.pop('run_cycles', None)
    return sha256(json.dumps(stable, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def write_binding(root, data, spec):
    from tspc.loader import _write_json_atomic
    _write_json_atomic(Path(root)/'serving-model.json', {
        'version': 1, 'model_spec': spec.to_json(),
        'execution_sha256': execution_identity(data),
    })


def validate_binding(root, data, spec):
    try:
        root = Path(root).resolve()
        path = (root/'serving-model.json').resolve()
        if not path.is_relative_to(root):
            raise ValueError('serving sidecar escapes bundle')
        binding = json.loads(path.read_text())
        valid = (isinstance(binding, dict) and type(binding.get('version')) is int
                 and binding['version'] == 1 and binding.get('model_spec') == spec.to_json()
                 and binding.get('execution_sha256') == execution_identity(data))
    except (OSError, ValueError, TypeError, KeyError):
        valid = False
    if not valid:
        raise AdmissionError('serving model semantics are absent or differ from the compiled deployment; recompile the matching model')
