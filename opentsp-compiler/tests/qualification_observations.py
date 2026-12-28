"""Portable, per-method observations for the installed qualification runner."""
from contextlib import contextmanager
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unit_inventory(log, expected):
    """Reconcile moveable raw unittest logs against a pre-run discovery."""
    text = Path(log).read_text(errors='replace')
    headers = list(re.finditer(r'^test_\w+ \(([^)]+)\) \.\.\. ', text, re.M))
    ids = []
    for i, m in enumerate(headers):
        name = m.group(1).replace('__main__.', 'opentsp_contract_check.')
        block = text[m.end():headers[i+1].start() if i+1 < len(headers) else len(text)]
        require(re.search(r'(?:^|\.\.\. )ok$', block, re.M) and
                not re.search(r'^(?:FAIL|ERROR|skipped)\b', block, re.M), 'incomplete method '+name)
        ids.append(name)
    require(ids and len(ids) == len(set(ids)) == len(expected) and set(ids) == set(expected),
            'missing or duplicated installed method')
    require(re.search(r'^Ran '+str(len(ids))+r' tests in [\d.]+s\n\nOK$', text, re.M)
            and not re.search(r'^FAILED\b', text, re.M), 'missing successful unittest summary')
    return set(ids)


def observations(path, expected):
    records = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        name = row['id']
        require(name not in records and row['outcome'] == 'passed', 'failed or duplicate method '+name)
        count, cycles = row['iss_steps'], row['iss_cycles']
        require(type(count) is int and type(cycles) is int and 0 <= count <= cycles and
                bool(count) == bool(cycles), 'invalid device counters')
        records[name] = dict(row, execution='iss' if count else 'static')
    require(records and set(records) == set(expected), 'method observation inventory mismatch')
    return records


@contextmanager
def observe_methods(path):
    """Count completed, positive-cycle runs on the native binding only.

    A subprocess or a custom driver needs its own evidence. A test name,
    module, decorator or suite membership cannot establish ISS execution.
    """
    from tspc import iss, runtime
    from tspc._graph_runtime import _ImageDevice
    from tspc.runtime_authority import FencedDevice, _BoundDeviceSystem
    original = runtime.Runtime.step
    current = {}

    def step(rt, *args, **kwargs):
        results, cycles = original(rt, *args, **kwargs)
        device = rt.sys
        for _ in range(6):
            if type(device) is _BoundDeviceSystem:
                device = device._fenced
            elif type(device) is FencedDevice:
                device = device._sys
            elif type(device) is _ImageDevice:
                device = device.actual
            elif type(device) is iss._ThreadBoundSystem:
                device = device._state.raw
            else:
                break
        if type(device) is iss.load_binding().System and cycles > 0 and current:
            current['iss_steps'] += 1
            current['iss_cycles'] += int(cycles)
        return results, cycles

    class Result(unittest.TextTestResult):
        def startTest(self, test):
            super().startTest(test)
            current.update(id=test.id().replace('__main__.', 'opentsp_contract_check.'),
                           outcome='incomplete', iss_steps=0, iss_cycles=0)

        def addSuccess(self, test):
            super().addSuccess(test)
            current['outcome'] = 'passed'

        def stopTest(self, test):
            super().stopTest(test)
            stream.write(json.dumps(current, sort_keys=True)+'\n')
            stream.flush()
            current.clear()

    with Path(path).open('w') as stream, patch.object(runtime.Runtime, 'step', step):
        yield Result
