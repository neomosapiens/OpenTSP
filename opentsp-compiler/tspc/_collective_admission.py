"""Collective artifact policy over the shared loader and runtime authorities."""
from dataclasses import dataclass
from math import prod
import json
import re

from tspc import loader, machine
from tspc.artifact_cache import artifact_key
from tspc.collective_runtime import CollectiveSpec, _descriptor
from tspc.faults import AdmissionError

_require = loader._require
_integer = loader._integer


@dataclass(frozen=True)
class CollectiveAdmission:
    spec: CollectiveSpec
    allocated_chips: tuple
    _bundle: loader.DeploymentManifest
    _template: loader.LoadedTemplate
    _config: object


def _owners(spec, shapes):
    return [chip for chip, shape in zip(spec.chips, shapes) for _ in range(prod(shape[:-1]))]


def _signature(template, spec):
    """Check native L1 semantics as well as the public typed vector listing."""
    from mlir import ir
    inputs, outputs = _owners(spec, spec.input_shapes), _owners(spec, spec.output_shapes)
    expected_args = [[f'a{i}', [spec._lanes], spec.dtype, 'runtime'] for i in range(len(inputs))]
    expected_outs = [[[spec._lanes], spec.dtype] for _ in outputs]
    _require(template.arg_specs == expected_args and template.out_specs == expected_outs,
             'collective typed vector specification mismatch')
    with ir.Context() as context:
        context.allow_unregistered_dialects = True
        try:
            module = ir.Module.parse(template.l1_text)
        except ir.MLIRError as error:
            raise AdmissionError(f'invalid collective L1: {error}') from error
        _require(ir.StringAttr(module.operation.attributes['tsp_tile.machine_sha256']).value == spec._machine_digest,
                 'collective L1 machine identity mismatch')
        operations = list(module.body.operations)
        _require(len(operations) == 1 and operations[0].operation.name == 'func.func',
                 'collective L1 must contain exactly one function')
        function = operations[0]
        _require(ir.StringAttr(function.attributes['sym_name']).value == 'tile', 'collective entry point must be tile')
        signature = ir.FunctionType(ir.TypeAttr(function.attributes['function_type']).value)
        vector = f'vector<{spec._lanes}x{spec.dtype}>'
        _require([str(t) for t in signature.inputs] == [vector]*len(inputs) and
                 [str(t) for t in signature.results] == [vector]*len(outputs), 'collective L1 signature mismatch')
        descriptors = [[ir.StringAttr(value).value for value in row] for row in function.attributes['tsp_tile.args']]
        _require(descriptors == [[f'a{i}', '0', '0', '0'] for i in range(len(inputs))],
                 'collective L1 argument listing mismatch')
        _require(len(function.regions) == 1 and len(function.regions[0].blocks) == 1,
                 'collective L1 must contain one block')
        block = function.regions[0].blocks[0]
        body = list(block.operations)
        _require(len(body) == 2 and body[0].operation.name == f'tsp_part.{spec.operation}' and
                 body[1].operation.name == 'func.return', 'collective L1 operation mismatch')
        operation, terminator = body
        _require(list(operation.operands) == list(block.arguments) and
                 list(terminator.operands) == list(operation.results), 'collective L1 value order mismatch')
        for name, expected in (('chips', spec.chips), ('counts', spec.counts)):
            _require((name in operation.attributes) == (expected is not None), f'collective {name} presence mismatch')
            if expected is not None:
                _require(tuple(ir.DenseI64ArrayAttr(operation.attributes[name])) == expected,
                         f'collective {name} mismatch')
        for name, expected in (('kind', spec.kind), ('tree', spec.tree), ('algo', spec.algorithm)):
            _require((name in operation.attributes) == (expected is not None), f'collective {name} presence mismatch')
            if expected is not None:
                _require(ir.StringAttr(operation.attributes[name]).value == expected, f'collective {name} mismatch')
    return inputs, outputs


def _memory(template, config, spec, inputs, outputs):
    from tspc import runtime, sched
    stride = sched.quad_slices('E', 0)[0]
    count = template.manifest['chips']

    def address(chip, plane, word, length=1):
        _require(_integer(chip) and chip < count and _integer(plane) and plane < 2*stride and
                 plane % stride < config.slices_per_hemisphere and _integer(word) and
                 _integer(length) and word + length <= config.words, 'collective SRAM address out of bounds')

    def home(chip, value, dtype=None):
        actual = value['dtype']
        _require(actual in ('f16', 'f32') and (dtype is None or actual == dtype), 'collective home dtype mismatch')
        planes = value['slices']
        _require(isinstance(planes, list) and len(planes) == (2 if actual == 'f16' else 4) and
                 len(set(planes)) == len(planes), 'collective home plane count mismatch')
        for plane in planes: address(chip, plane, value['addr'])
        return {(chip, plane, value['addr']) for plane in planes}

    system = template.manifest
    _require(not system['state_layout']['tensors'], 'collective artifacts cannot contain resident state')
    _require(len(system['results']) == len(outputs), 'collective result count mismatch')
    returned = set()
    for result, owner in zip(system['results'], outputs):
        _require(type(result['chip']) is int and result['chip'] == owner, 'collective result rank owner mismatch')
        words = home(owner, result['home'], spec.dtype)
        _require(returned.isdisjoint(words), 'collective results overlap')
        returned.update(words)
    found, occupied = set(), set()
    for chip, value in enumerate(system['chip']):
        _require(all(not value.get(field) for field in ('pools', 'spools', 'runtime', 'patches')),
                 'collective artifacts cannot contain resident or dynamic maps')
        chip_arg_homes = {}
        for argument in value['args']:
            index = argument['index']
            _require(_integer(index) and index < len(inputs), 'collective argument index out of bounds')
            _require(index not in chip_arg_homes, 'collective argument index duplicated on chip')
            chip_arg_homes[index] = argument['home']
            if argument['home'] is None: continue
            _require(index not in found and inputs[index] == chip, 'collective argument rank owner mismatch')
            words = home(chip, argument['home'], spec.dtype)
            _require(not occupied & words, 'overlapping collective input buffers')
            occupied.update(words); found.add(index)
        _require(not value['results'], 'collective chip-local returns must be lifted to system results')
        seen_arg_preloads = set()
        for preload in value['preload']:
            _require(preload['kind'] in ('arg', 'const', 'bytes'), 'collective preload requires a resident')
            home(chip, preload['home'])
            if preload['kind'] == 'arg':
                index = preload['index']
                _require(_integer(index) and index in chip_arg_homes and
                         index not in seen_arg_preloads and
                         chip_arg_homes[index] is not None and
                         chip_arg_homes[index] == preload['home'],
                         'collective argument preload disagrees with input storage')
                seen_arg_preloads.add(index)
            elif preload['kind'] == 'const':
                size = (2 if preload['home']['dtype'] == 'f16' else 4)*config.vlanes
                _require(len(bytes.fromhex(preload['hex'])) == size, 'collective constant vector length mismatch')
            elif preload['kind'] == 'bytes':
                _require(len(preload['planes']) == len(preload['home']['slices']) and
                         all(len(bytes.fromhex(p)) == config.vlanes for p in preload['planes']),
                         'collective byte vector length mismatch')
    _require(found == set(range(len(inputs))), 'collective arguments lack storage')

    class BoundsDevice:
        def load_object(self, chip, data): pass
        def write_words(self, chip, plane, word, data):
            _require(isinstance(data, bytes) and len(data) % config.vlanes == 0,
                     'collective preload is not word aligned')
            address(chip, plane, word, len(data)//config.vlanes)
        def read_words(self, *args): raise AssertionError('admission cannot read a device')
        def restart(self): raise AssertionError('admission cannot restart a device')
        def run(self, **kwargs): raise AssertionError('admission cannot run a device')
        def cycles(self, chip): raise AssertionError('admission cannot measure a device')

    previous = machine.get()
    try:
        runtime.Runtime(system, {}, '', objects=[b'']*count, device=BoundsDevice(), machine_config=config)
    finally:
        machine.activate(previous)


def admit(artifact, *, allocated_chips=None, topology=None, expected_execution_sha256=None):
    try:
        bundle = loader.DeploymentManifest.read(artifact)
        data = bundle.data
        if expected_execution_sha256 is not None:
            _require(artifact_key(data) == expected_execution_sha256, 'unexpected collective identity')
        _require(data['artifact_kind'] == 'collective' and type(data['version']) is int and data['version'] == 1,
                 'unsupported collective artifact kind/version')
        spec = CollectiveSpec.from_dict(data['spec'])
        config = machine.load(spec.profile)
        _require(data['profile'] == spec.profile and _integer(data['rows']) and data['rows'] == 1
                 and _integer(data['page_size']) and data['page_size'] == 16,
                 'collective profile/geometry mismatch')
        _require(isinstance(data['artifacts'], dict) and data['artifacts'], 'collective needs artifact digests')
        for relative in data['artifacts']: loader._artifact_bytes(bundle, bundle.artifact(relative))
        graph = json.loads(loader._artifact_bytes(bundle, bundle.artifact(data['topology'])))
        peers, _ = loader._topology_links(graph, config.c2c['links'])
        count = graph['chips']
        _require(max(spec.chips) < count <= 512, 'collective topology does not contain every rank')
        provenance = data['descriptor']['provenance']
        _require(set(provenance) == {'tools', 'sdk', 'python_compiler'} and
                 isinstance(provenance['python_compiler'], str) and
                 re.fullmatch('[a-f0-9]{64}', provenance['python_compiler']) and set(provenance['tools']) == {'tspc_opt', 'tspc_sched', 'ots_asm'} and
                 all(isinstance(digest, str) and re.fullmatch('[a-f0-9]{64}', digest)
                     for digest in provenance['tools'].values()), 'invalid collective compiler identity')
        _require(data['descriptor'] == _descriptor(spec, graph, provenance) and
                 data['key'] == artifact_key(data['descriptor']), 'collective specialization identity mismatch')
        template = loader._load_template(bundle, data['template'], config,
                                         quantization=None, runtime_dtypes=('f16', 'f32'))
        _require(template.manifest['chips'] == count, 'collective allocation must own the complete topology')
        native = template.manifest['topology']
        native_graph = native if isinstance(native, dict) else {'chips': count, 'links': [{'a': a, 'b': b} for a, b in native]}
        native_peers, _ = loader._topology_links(native_graph, config.c2c['links'])
        _require({a: b for a, b in native_peers.items() if a != b} == {a: b for a, b in peers.items() if a != b},
                 'collective native topology mismatch')
        inputs, outputs = _signature(template, spec)
        schedule = json.loads(loader._artifact_bytes(bundle, bundle.artifact('returns.json')))
        _require(artifact_key(schedule) == artifact_key({'key': data['key'], 'results': template.manifest['results']}),
                 'collective result ordinal disagrees with scheduler')
        _memory(template, config, spec, inputs, outputs)
        allocation = tuple(range(count)) if allocated_chips is None else tuple(allocated_chips)
        _require(len(allocation) == count and all(_integer(chip) for chip in allocation) and
                 len(set(allocation)) == count, 'collective needs one distinct physical chip per local node')
        if topology is None:
            _require(allocation == tuple(range(count)), 'relocated collective requires the physical topology')
        else:
            actual, _ = loader._topology_links(topology, config.c2c['links'])
            _require(all(chip < topology['chips'] for chip in allocation), 'collective allocation outside physical topology')
            _require(all(a == b or actual.get((allocation[a[0]], a[1])) == (allocation[b[0]], b[1])
                         for a, b in peers.items()), 'physical topology lacks a compiled collective link')
        return CollectiveAdmission(spec, allocation, bundle, template, config)
    except AdmissionError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OSError, IndexError) as error:
        raise AdmissionError(f'invalid collective artifact: {error}') from error
