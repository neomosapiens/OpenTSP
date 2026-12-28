"""Logical named-tensor ports checked at both publication and admission."""
from math import prod


class TensorTransportRequired(ValueError):
    """The direct native ABI cannot represent the complete logical interface."""


def validate_tensor_ports(data, rank):
    """Compare the ordered returns and named arguments of one physical replica."""
    def require(condition, message):
        if not condition:
            raise TensorTransportRequired(message)

    signature = data['tensor_signature']
    require(type(data['rows']) is int and data['rows'] == 1, 'tensor programs use one packed native row')
    for role in ('inputs', 'outputs'):
        entries = signature[role]
        names = [entry['name'] for entry in entries]
        require(len(names) == len(set(names)) and all(isinstance(name, str) and name for name in names),
                'tensor signature requires unique nonempty names')
        require(all(entry['dtype'] in ('f32', 'i32', 'f16') and
                    all(type(dim) is int and dim > 0 for dim in entry['shape']) for entry in entries),
                'tensor signature requires supported dtypes and positive static shapes')
    if any(entry['dtype'] == 'f16' for role in ('inputs', 'outputs') for entry in signature[role]):
        require('f16_tensor_io' in data.get('required_capabilities', []),
                'f16 tensor I/O requires its declared capability')
    if any(entry['dtype'] == 'i32' for entry in signature['outputs']):
        require('integer_tensor_results' in data.get('required_capabilities', []),
                'integer tensor results require their declared capability')

    inputs, outputs = {}, {}
    for stage in data['stages']:
        if stage['dp_rank'] != rank:
            continue
        template = data['templates'][stage['tmpl_key']]
        io = stage['stage_io']
        for key, (name, shape, dtype, role) in zip(io['in_keys'], template['arg_specs'], strict=True):
            if role == 'runtime' and not key.startswith('ssa:'):
                public = stage['sym_remap'].get(name, name)
                port = (tuple(shape), dtype)
                require(inputs.setdefault(public, port) == port, 'inconsistent runtime argument bindings')
        for key, ret, (shape, dtype) in zip(io['out_keys'], io['out_returns'], template['out_specs'], strict=True):
            require(type(ret) is int and ret >= -1, 'invalid result ordinal')
            if key.startswith('return:'):
                require(ret >= 0 and key == f'return:{ret}', 'result key disagrees with its ordinal')
            if ret >= 0:
                require(not key.startswith('state:') and ret not in outputs, 'invalid or duplicate result ordinal')
                outputs[ret] = (tuple(shape), dtype)

    def packed(port):
        return (1, prod(port['shape'])), port['dtype']
    expected = {i: packed(port) for i, port in enumerate(signature['outputs'])}
    require(expected and outputs == expected, 'compiled results disagree with tensor signature')
    require(inputs == {port['name']: packed(port) for port in signature['inputs']},
            'compiled inputs disagree with tensor signature')
