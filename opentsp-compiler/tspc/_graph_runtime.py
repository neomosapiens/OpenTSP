"""Admission and orchestration for stateless native kernel dataflow artifacts."""
from collections import Counter
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from uuid import uuid4

from tspc import iss
from tspc.faults import AdmissionError, DeviceFault
from tspc._graph_contract import _TRANSPORT, _QUANTIZED_COMPOSITES, _seal


@dataclass(frozen=True)
class GraphAdmission:
    _manifest: object
    kernels: tuple
    allocation: tuple
    topology: dict
    reservation: object = None

    @property
    def manifest(self):
        return deepcopy(self._manifest)


def admit_graph(bundle, allocated_chips, topology, profile=None):
    from tspc import machine
    from tspc.loader import DeploymentManifest, _integer, _require, _topology_links, admit_cluster
    data = bundle.data
    _require(type(data['version']) is int and data['version'] == 1 and data['contract_version'] == '0.2',
             'unsupported tensor graph version')
    _require(data['contract_sha256'] == _seal(data), 'tensor graph contract digest mismatch')
    from tspc.driver import supported_capabilities
    required = data.get('required_capabilities')
    _require(isinstance(required, list) and all(isinstance(name, str) for name in required) and
             len(set(required)) == len(required) and
             {'native_program_replacement', 'typed_graph_transport_v1'} <= set(required) <= supported_capabilities('tensor_graph'),
             'unsupported or incomplete graph required capabilities')
    if 'quantization' in data:
        from tspc.quantization import QuantizationSpec
        precision = QuantizationSpec.from_json(data['quantization'])
        _require(f'quantized_w4a8_v{precision.version}' in required, 'graph precision capability mismatch')
    _require(profile is None or profile == data['profile'], 'graph profile mismatch')
    config = machine.load(data['profile'])
    _require(config.sha256 == data['machine_sha256'], 'graph machine description changed')
    allocation = data['allocation']
    _require(isinstance(allocation, list) and all(_integer(chip) for chip in allocation) and
             allocation == list(range(len(allocation))) and bool(allocation),
             'graph requires a dense local allocation')
    _require(list(allocated_chips) == allocation, 'graph allocation mismatch')
    for path, digest in data['artifacts'].items():
        _require(sha256(bundle.artifact(path).read_bytes()).hexdigest() == digest,
                 f'graph artifact digest mismatch: {path}')
    _require(data['topology'] in data['artifacts'] and bundle.topology() == topology,
             'graph topology mismatch')
    _topology_links(topology, config.c2c['links'])
    _require(topology['chips'] == len(allocation), 'graph topology allocation mismatch')
    _require(data['source'] in data['artifacts'] and data['artifacts'][data['source']] == data['source_sha256'],
             'graph source identity mismatch')
    from tspc._graph_contract import execution_record, verify_wiring
    import json
    _require(data['artifacts'][data['normalized']] == data['normalized_sha256'] and
             data['execution_record'] in data['artifacts'], 'missing graph execution evidence')
    if data['nodes']:
        verify_wiring(bundle.artifact(data['normalized']).read_text(), data)
    _require(json.loads(bundle.artifact(data['execution_record']).read_text()) == execution_record(data),
             'graph kernel payload or interface changed')
    def spec(value):
        shape, dtype = value['shape'], value['dtype']
        _require(isinstance(shape, list) and all(type(n) is int and n > 0 for n in shape) and dtype in _TRANSPORT,
                 'invalid graph edge type')
        _require(value['transport_dtype'] == _TRANSPORT[dtype], 'graph edge transport mismatch')
        return shape, dtype, value['transport_dtype']
    values, names = {}, set()
    for index, argument in enumerate(data['arguments']):
        _require(argument['id'] == f'arg:{index}' and argument['role'] in ('weight', 'runtime') and
                 isinstance(argument['name'], str) and argument['name'] and argument['name'] not in names,
                 'invalid graph argument binding')
        names.add(argument['name'])
        values[argument['id']] = spec(argument)
    kernels = []
    for index, node in enumerate(data['nodes']):
        _require(type(node['id']) is int and node['id'] == index and node['op'].startswith('stablehlo.'),
                 'invalid graph node identity/order')
        _require(node['source'] in data['artifacts'] and node['deployment'] in data['artifacts'],
                 'unsealed graph kernel')
        _require(len(node['inputs']) == len(node['input_specs']), 'graph kernel input count mismatch')
        expected_inputs = []
        weight_specs = {}
        for port, (identity, item) in enumerate(zip(node['inputs'], node['input_specs'])):
            _require(identity in values and item['value'] == identity and item['name'] == f'a{port}',
                     'graph edge has no earlier producer or wrong port binding')
            root = next((a for a in data['arguments'] if a['id'] == identity), None)
            role = root['role'] if root else 'runtime'
            _require(item['role'] == role, 'graph kernel argument role mismatch')
            # Immutable data retains its native resident dtype, not the runtime encoding.
            normalized = dict(item, transport_dtype=_TRANSPORT[item['dtype']])
            _require(spec(normalized) == values[identity], 'graph input edge shape/dtype mismatch')
            if role == 'runtime':
                _require(item['transport_dtype'] == _TRANSPORT[item['dtype']], 'graph input transport mismatch')
                expected_inputs.append({'name': item['name'], 'shape': item['shape'], 'dtype': item['transport_dtype']})
            else:
                _require(item['transport_dtype'] == item['dtype'], 'graph resident transport mismatch')
                weight_specs[item['name']] = (root, item)
        _require(len(node['outputs']) == len(node['output_specs']) and bool(node['outputs']), 'invalid graph results')
        expected_outputs = []
        for port, (identity, item) in enumerate(zip(node['outputs'], node['output_specs'])):
            _require(identity == f'node:{index}:{port}' and identity not in values, 'duplicate graph producer')
            values[identity] = spec(item)
            expected_outputs.append({'name': f'output_{port}', 'shape': item['shape'], 'dtype': item['transport_dtype']})
        child = DeploymentManifest.read(bundle.artifact(node['deployment']))
        _require(child.data.get('execution_kind') == 'tensor' and child.data['profile'] == data['profile'] and
                 child.data['tensor_signature'] == {'inputs': expected_inputs, 'outputs': expected_outputs},
                 'kernel signature/profile mismatch')
        expected_precision = data.get('quantization') if node.get('semantic_name') in _QUANTIZED_COMPOSITES else None
        _require(child.data.get('quantization') == expected_precision, 'graph kernel precision mismatch')
        _require(child.topology() == topology and child.data['dp_replicas'] == 1 and len(child.data['stages']) == 1,
                 'graph kernels require the complete shared topology and one stateless stage')
        _require(child.data['stages'][0]['phys_chips'] == allocation, 'graph kernel does not initialize every chip')
        admitted = admit_cluster(child, allocation, topology, profile=data['profile'])
        for template in admitted.templates.values():
            _require(not (template.manifest.get('state_layout') or {}).get('tensors'), 'stateful kernel in stateless graph')
            seen_weights = set()
            for name, shape, dtype, role in template.arg_specs:
                _require(role in ('runtime', 'weight'), 'stateful kernel argument')
                if role == 'weight':
                    original = child.data['stages'][0]['sym_remap'].get(name, name)
                    _require(original in weight_specs, 'unbound graph kernel weight')
                    root, item = weight_specs[original]
                    import math
                    _require(dtype == item['dtype'] and math.prod(shape) == math.prod(item['shape']),
                             'kernel resident type mismatch')
                    seen_weights.add(original)
            _require(seen_weights == set(weight_specs), 'missing graph kernel resident')
        kernels.append(admitted)
    if 'quantization' in data:
        _require(any(node.get('semantic_name') in _QUANTIZED_COMPOSITES for node in data['nodes']),
                 'graph precision requires a quantized computation')
    _require(len(data['outputs']) == len(data['output_specs']) == len(data['output_names']) and bool(data['outputs']),
             'graph result signature mismatch')
    _require(all(isinstance(name, str) and name for name in data['output_names']) and
             len(set(data['output_names'])) == len(data['output_names']), 'invalid graph output names')
    indices = data['index_outputs']
    _require(isinstance(indices, list) and len(set(indices)) == len(indices) and
             set(indices) <= {n for n, spec in zip(data['output_names'], data['output_specs'])
                              if spec['dtype'] == 'i32'}, 'invalid bounded I64 transport')
    for identity, item in zip(data['outputs'], data['output_specs']):
        _require(identity in values and values[identity] == spec(item), 'graph output has no matching producer')
    return GraphAdmission(deepcopy(bundle), tuple(kernels), tuple(allocation), deepcopy(topology))


class _ImageDevice:
    """Capture immutable program/resident bytes during provisioning, then replay."""
    def __init__(self, actual):
        self.actual, self.objects, self.words = actual, {}, []
        self.recording = True

    def load_object(self, chip, image):
        if not self.recording:
            raise RuntimeError('kernel attempted to load programs during invocation')
        if chip in self.objects:
            raise RuntimeError('duplicate kernel program image')
        self.objects[chip] = bytes(image)

    def write_words(self, *args):
        chip, sl, address, data = args
        if self.recording:
            self.words.append((chip, sl, address, bytes(data)))
        self.actual.write_words(chip, sl, address, data)

    def freeze(self, count):
        if set(self.objects) != set(range(count)):
            raise RuntimeError('kernel omits an allocated chip image')
        self.recording = False

    def activate(self):
        self.actual.replace_objects([self.objects[i] for i in range(len(self.objects))])
        for entry in self.words:
            self.actual.write_words(*entry)

    def __getattr__(self, name):
        return getattr(self.actual, name)

    def close(self):
        pass  # The graph owns the allocation; a child never closes it.


def _create_graph_device(device_driver, asm_name, allocation, topology, system_options):
    if device_driver is not None:
        return device_driver(asm_name, allocation, deepcopy(topology), **system_options)
    return iss.create_system(asm_name, len(allocation), **system_options)


def load_graph(loader, admission, weight_provider, device_driver=None, *, dp_rank=None, record_timing=None):
    import numpy as np
    from tspc import machine
    from tspc.driver import validate_device
    from tspc.loader import admit_cluster, _default_iss_topology
    if dp_rank not in (None, 0) or record_timing is not None:
        raise AdmissionError('graph execution has one replica and separate per-kernel timing')
    reservation = getattr(admission, 'reservation', None)
    # Re-admit all bytes before provisioning, protecting the admission/load gap.
    bundle = admission.manifest
    admission = admit_cluster(bundle, admission.allocation, admission.topology, profile=bundle.data['profile'])
    data = bundle.data
    config = machine.load(data['profile'])
    if device_driver is None and any(not _default_iss_topology(template, config.c2c['links'])
            for kernel in admission.kernels for template in kernel.templates.values()):
        raise AdmissionError('custom graph topology requires a topology-aware driver')
    weights = {}
    dtypes = {'f32': np.float32, 'f16': np.float16, 'i32': np.int32, 'i8': np.int8, 'i1': np.bool_}
    for item in data['arguments']:
        if item['role'] == 'weight':
            value = weight_provider(item['name'])
            if not isinstance(value, np.ndarray) or list(value.shape) != item['shape'] or value.dtype != dtypes[item['dtype']]:
                raise AdmissionError(f"wrong graph resident shape/dtype: {item['name']}")
            weights[item['id']] = value.copy()
    # Assemble every sealed kernel before allocating or mutating the device.
    def _asm_key(kernel, key, template):
        return (str(kernel.manifest.root), key, tuple(tuple(x) for x in template.assembly))

    unique_asm = {}
    for kernel in admission.kernels:
        for key, template in kernel.templates.items():
            unique_asm.setdefault(_asm_key(kernel, key, template), (kernel.manifest, template))
    unique_asm_items = list(unique_asm.items())
    if len(unique_asm_items) <= 1:
        assembled_cache = {
            asm_key: loader._assemble(manifest, tmpl)
            for asm_key, (manifest, tmpl) in unique_asm_items
        }
    else:
        import threading
        from concurrent.futures import ThreadPoolExecutor

        abort_event = threading.Event()

        def _assemble_unique(item):
            asm_key, (manifest, tmpl) = item
            if abort_event.is_set():
                return None
            try:
                return (asm_key, loader._assemble(manifest, tmpl))
            except BaseException:
                abort_event.set()
                raise

        with ThreadPoolExecutor(max_workers=min(8, len(unique_asm_items))) as pool:
            futs = [pool.submit(_assemble_unique, item) for item in unique_asm_items]
            assembled_items = [f.result() for f in futs]
        assembled_cache = dict(assembled_items)
    prepared_objects = [
        {
            key: assembled_cache[_asm_key(kernel, key, template)]
            for key, template in kernel.templates.items()
        }
        for kernel in admission.kernels
    ]
    actual = None
    children = []
    from tspc.loader import _claim
    claim = _claim(reservation)
    try:
        actual = _create_graph_device(
            device_driver, config.asm_name, admission.allocation, admission.topology, loader.system_options
        )
        validate_device(actual)
        if not callable(getattr(actual, 'replace_objects', None)):
            raise AdmissionError('tensor graph requires device program replacement capability')
        images = []
        for node, kernel, objects_by_key in zip(data['nodes'], admission.kernels, prepared_objects):
            key = kernel.manifest.data['stages'][0]['tmpl_key']
            actual.replace_objects(objects_by_key[key])
            proxy = _ImageDevice(actual)
            def factory(*args, **kwargs):
                return proxy
            bindings = {item['name']: weights[item['value']] for item in node['input_specs'] if item['role'] == 'weight'}
            class PreparedLoader(type(loader)):
                def _assemble(self, child_bundle, template):
                    return objects_by_key[key]
            child = PreparedLoader(loader.ots_asm, **loader.system_options).load(kernel, bindings.__getitem__, factory)
            children.append(child)
            proxy.freeze(len(admission.allocation))
            images.append(proxy)
        if reservation is not None and reservation.status == 'provisioning':
            reservation.transition('ready')
        return GraphExecutor(data, actual, children, images, weights, reservation=reservation, claim=claim)
    except Exception:
        try:
            for child in reversed(children):
                child.close()
        finally:
            if actual is not None:
                close = getattr(actual, 'close', None)
                if close:
                    close()
            actual = None
            if reservation is not None:
                with suppress(ValueError, DeviceFault):
                    reservation.transition('fenced')
        raise


class GraphExecutor:
    def __init__(self, data, device, children, images, weights, *, reservation=None, claim=()):
        self.data, self.device = data, device
        self.children, self.images, self.weights = children, images, weights
        self._reservation, self._claim = reservation, claim
        self.replicas = {0: self}
        self.failed = False
        self.last_metrics = None
        self.uses = Counter(edge for node in data['nodes'] for edge in node['inputs'])
        self.uses.update(data['outputs'])

    @property
    def capabilities(self):
        return {'execution_kind': 'tensor_graph', 'contract_version': (0, 2), 'profile': self.data['profile'],
                'allocation': list(self.data['allocation']), 'kernels': len(self.children)}

    def invoke_replica(self, rank, inputs):
        from tspc.executor import _index
        if not _index(rank) or rank != 0:
            raise ValueError('invalid graph replica rank')
        return self.invoke(inputs)

    def invoke(self, inputs):
        import numpy as np
        from collections.abc import Mapping
        dtypes = {'f32': np.float32, 'f16': np.float16, 'i32': np.int32, 'i8': np.int8, 'i1': np.bool_}
        if self.failed or self.device is None:
            raise DeviceFault('CHIP_EXECUTION_ERROR', 'graph executor is closed or faulted', scope='replica',
                              recoverable=False, pre_side_effect=True)
        arguments = [a for a in self.data['arguments'] if a['role'] == 'runtime']
        if not isinstance(inputs, Mapping) or set(inputs) != {a['name'] for a in arguments}:
            raise ValueError('graph invocation requires exactly the declared inputs')
        values = dict(self.weights)
        for item in arguments:
            value = inputs[item['name']]
            if not isinstance(value, np.ndarray) or value.dtype != dtypes[item['dtype']] or list(value.shape) != item['shape']:
                raise ValueError(f"wrong graph input shape/dtype: {item['name']}")
            values[item['id']] = value
        reservation, invocation = self._reservation, f'graph:{uuid4().hex}'
        if reservation is not None:
            reservation.begin_invocation(invocation)
        try:
            return self._run(values)
        finally:
            if reservation is not None:
                reservation.end_invocation(invocation)

    def _run(self, values):
        import numpy as np
        from tspc.executor import TensorResult
        dtypes = {'f32': np.float32, 'f16': np.float16, 'i32': np.int32, 'i8': np.int8, 'i1': np.bool_}
        uses, cycles = self.uses.copy(), 0
        self.last_metrics = None
        traffic = Counter()
        live = peak = sum(v.nbytes for v in values.values())
        try:
            for node, child, image in zip(self.data['nodes'], self.children, self.images):
                ports = {item['name']: values[item['value']].astype(dtypes[item['transport_dtype']], copy=False)
                         for item in node['input_specs'] if item['role'] == 'runtime'}
                image.activate()
                result = child.invoke_replica(0, ports)
                cycles += result.cycles
                traffic['runtime_input_bytes'] += sum(v.nbytes for v in ports.values())
                traffic['runtime_output_bytes'] += sum(v.nbytes for v in result.outputs.values())
                traffic['replayed_program_bytes'] += sum(len(v) for v in image.objects.values())
                traffic['replayed_resident_bytes'] += sum(len(v[-1]) for v in image.words)
                for index, (identity, item) in enumerate(zip(node['outputs'], node['output_specs'])):
                    values[identity] = result.outputs[f'output_{index}'].astype(dtypes[item['dtype']], copy=False)
                    live += values[identity].nbytes
                peak = max(peak, live)
                for identity in node['inputs']:
                    uses[identity] -= 1
                    if not uses[identity]:
                        live -= values.pop(identity).nbytes
            self.last_metrics = dict(traffic, cycles=cycles, peak_logical_bytes=peak, kernels=len(self.children))
            return TensorResult({name: (values[identity].astype(np.int64) if name in self.data['index_outputs']
                                        else values[identity].copy()) for name, identity in
                                 zip(self.data['output_names'], self.data['outputs'])}, cycles)
        except Exception as error:
            self.failed = True
            try:
                self.close()
            except Exception:
                pass
            if isinstance(error, DeviceFault):
                raise error.after_side_effects(scope='replica') from error
            raise DeviceFault('CHIP_EXECUTION_ERROR', f'graph kernel execution failed: {error}', scope='replica',
                              recoverable=False, pre_side_effect=False, failing_chips=self.data['allocation']) from error

    def close(self):
        if any(replica.busy for child in self.children for replica in child.replicas.values()):
            raise DeviceFault('UNDRAINED_DEVICE', 'cannot close a graph with an active invocation', scope='cluster',
                              recoverable=False, pre_side_effect=True)
        self.failed = True
        children, self.children = self.children, []
        device, self.device = self.device, None
        reservation, self._reservation = getattr(self, '_reservation', None), None
        self.replicas = {}
        try:
            for child in reversed(children):
                child.close()
        finally:
            try:
                if device is not None:
                    close = getattr(device, 'close', None)
                    if close:
                        close()
            finally:
                device = None
                if reservation is not None:
                    with suppress(ValueError, DeviceFault):
                        reservation.unclaim(self._claim)
