"""Typed, bounded specializations for reusable compiled collective programs.

Chip order is rank order. Vector counts specialize the static program; changing
counts never mutates an existing device layout. Runtime I/O uses f16/f32 vectors
rather than changing decoder/tensor deployment contracts.
"""
from dataclasses import dataclass, field
import re
from math import prod
from pathlib import Path

from tspc import collectives, machine


_MAX_IO_VECTORS = 65536


def _positive(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f'{name} must be an integer in [1, {maximum}]')


def _tuple(value, name):
    if isinstance(value, (str, bytes)):
        raise ValueError(f'{name} must be a sequence of integers')
    try:
        return tuple(value)
    except TypeError as error:
        raise ValueError(f'{name} must be a sequence of integers') from error


@dataclass(frozen=True)
class CollectiveSpec:
    operation: str
    chips: tuple[int, ...]
    vectors: int
    dtype: str = 'f32'
    profile: str = 'ref'
    counts: tuple[int, ...] | None = None
    kind: str | None = None
    tree: str | None = None
    algorithm: str = 'auto'
    _lanes: int = field(init=False, repr=False)
    _machine_digest: str = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.operation, str) or self.operation not in collectives._ALGORITHMS:
            raise ValueError('operation must be all_reduce, reduce_scatter, all_gather or all_to_all')
        chips = _tuple(self.chips, 'chips')
        if (not chips or any(type(chip) is not int or not 0 <= chip < 512 for chip in chips)
                or len(set(chips)) != len(chips)):
            raise ValueError('chips must be nonempty unique local chip IDs in [0, 511], in rank order')
        _positive(self.vectors, 'vectors', _MAX_IO_VECTORS)
        total = len(chips) * self.vectors
        if self.operation == 'all_to_all': total *= len(chips)
        if total > _MAX_IO_VECTORS:
            raise ValueError(f'collective I/O expansion exceeds {_MAX_IO_VECTORS} vectors')
        if self.dtype not in ('f16', 'f32'):
            raise ValueError('collective dtype must be f16 or f32')
        if self.algorithm not in collectives._ALGORITHMS[self.operation]:
            raise ValueError(f'invalid algorithm for {self.operation}')
        reduction = self.operation in ('all_reduce', 'reduce_scatter')
        if reduction:
            kind = 'add' if self.kind is None else self.kind
            tree = 'balanced' if self.tree is None else self.tree
            if kind not in ('add', 'max') or tree not in ('linear', 'balanced'):
                raise ValueError('reduction kind must be add/max and tree linear/balanced')
            object.__setattr__(self, 'kind', kind)
            object.__setattr__(self, 'tree', tree)
        elif self.kind is not None or self.tree is not None:
            raise ValueError('non-reducing collectives do not accept kind or tree')
        counts = None
        if self.operation in ('reduce_scatter', 'all_gather'):
            if self.counts is None:
                quotient, remainder = divmod(self.vectors, len(chips))
                counts = tuple(quotient + (rank < remainder) for rank in range(len(chips)))
            else:
                counts = _tuple(self.counts, 'counts')
            if (len(counts) != len(chips) or any(type(count) is not int or count < 0 for count in counts)
                    or sum(counts) != self.vectors):
                raise ValueError('counts must be nonnegative integers per rank summing to vectors')
        elif self.counts is not None:
            raise ValueError('counts only apply to reduce_scatter and all_gather')
        if not isinstance(self.profile, str) or not re.fullmatch(r'[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*', self.profile):
            raise ValueError('invalid collective profile name')
        try:
            config = machine.load(self.profile)
        except (OSError, ValueError) as error:
            raise ValueError(f'cannot load collective profile {self.profile}') from error
        if config.planes_per_hemisphere < 2 or not machine.supports_placement(config.slices_per_hemisphere):
            raise ValueError('collective profile is below the supported compiler floor')
        object.__setattr__(self, 'chips', chips)
        object.__setattr__(self, 'counts', counts)
        object.__setattr__(self, '_lanes', config.vlanes)
        object.__setattr__(self, '_machine_digest', config.sha256)

    @property
    def input_shapes(self):
        ranks, count, lanes = len(self.chips), self.vectors, self._lanes
        if self.operation == 'all_to_all': return ((ranks, count, lanes),) * ranks
        if self.operation == 'all_gather': return tuple((count, lanes) for count in self.counts)
        return ((count, lanes),) * ranks

    @property
    def output_shapes(self):
        if self.operation == 'reduce_scatter': return tuple((count, self._lanes) for count in self.counts)
        if self.operation == 'all_gather': return ((self.vectors, self._lanes),) * len(self.chips)
        return self.input_shapes

    def to_dict(self):
        return dict(operation=self.operation, chips=list(self.chips), vectors=self.vectors, dtype=self.dtype,
                    profile=self.profile, counts=None if self.counts is None else list(self.counts),
                    kind=self.kind, tree=self.tree, algorithm=self.algorithm)

    @classmethod
    def from_dict(cls, value):
        fields = {'operation', 'chips', 'vectors', 'dtype', 'profile', 'counts', 'kind', 'tree', 'algorithm'}
        if not isinstance(value, dict) or value.keys() - fields:
            raise ValueError('invalid collective specialization fields')
        try:
            return cls(**value)
        except TypeError as error:
            raise ValueError('incomplete collective specialization') from error

    def to_ir(self):
        options = dict(lanes=self._lanes, dtype=self.dtype, algorithm=self.algorithm)
        if self.kind is not None: options.update(kind=self.kind, tree=self.tree)
        if self.counts is not None: options['counts'] = self.counts
        return getattr(collectives, self.operation)(self.chips, self.vectors, **options)


def _source(spec):
    import json
    text = spec.to_ir()
    inputs = sum(prod(shape[:-1]) for shape in spec.input_shapes)
    descriptors = [[f'a{i}', '0', '0', '0'] for i in range(inputs)]
    text = text.replace('module {', f'module attributes {{tsp_tile.machine_sha256 = "{spec._machine_digest}"}} {{', 1)
    return text.replace(') {\n', ') attributes {tsp_tile.args = ' + json.dumps(descriptors) + '} {\n', 1)


def _descriptor(spec, topology, provenance):
    from tspc.artifact_cache import artifact_key
    return {'policy_version': 1, 'spec': spec.to_dict(), 'topology': topology,
            'machine_sha256': spec._machine_digest, 'provenance': provenance,
            'source_sha256': artifact_key(_source(spec)),
            'compiler_options': {'groups': 1, 'weight_banks': 1, 'max_chips': topology['chips']}}


class CollectiveLibrary:
    """Compile bounded static count specializations, then load exclusive communicators."""

    def __init__(self, cache_dir, *, tspc_opt, tspc_sched, ots_asm, max_specializations=32, max_vectors=256):
        from tspc.artifact_cache import ArtifactCache
        from tspc.compilation import executable_path
        if type(max_specializations) is not int or max_specializations < 1:
            raise ValueError('max_specializations must be a positive integer')
        _positive(max_vectors, 'max_vectors', _MAX_IO_VECTORS)
        self.tools = {name: executable_path(value) for name, value in
                      (('tspc_opt', tspc_opt), ('tspc_sched', tspc_sched), ('ots_asm', ots_asm))}
        self.cache = ArtifactCache(cache_dir, max_entries=max_specializations)
        self.max_vectors = max_vectors

    def compile(self, spec, *, topology=None):
        from copy import deepcopy
        import json
        from tspc.artifact_cache import artifact_key
        from tspc.compilation import file_digest, sdk_identity, python_identity
        from tspc import loader, topology as fabric
        if not isinstance(spec, CollectiveSpec) or spec.vectors > self.max_vectors:
            raise ValueError('collective specialization exceeds the library vector-count bound')
        config = machine.load(spec.profile)
        if config.sha256 != spec._machine_digest:
            raise ValueError('collective machine changed after specialization')
        graph = deepcopy(topology) if topology is not None else fabric.dragonfly_topology(
            max(spec.chips) + 1, links=config.c2c['links'])
        loader._topology_links(graph, config.c2c['links'])
        if not max(spec.chips) < graph['chips'] <= 512:
            raise ValueError('collective topology must contain every rank and at most 512 chips')
        graph['links'] = sorted(({'a': list(min(tuple(edge['a']), tuple(edge['b']))),
                                  'b': list(max(tuple(edge['a']), tuple(edge['b'])))}
                                 for edge in graph['links']), key=lambda edge: (edge['a'], edge['b']))
        provenance = {'tools': {name: file_digest(path) for name, path in self.tools.items()},
                      'sdk': sdk_identity(spec.profile), 'python_compiler': python_identity()}
        descriptor = _descriptor(spec, graph, provenance)
        key = artifact_key(descriptor)

        def build(directory):
            from tspc.staged import _run_checked
            (directory/'topology.json').write_text(json.dumps(graph))
            lowered = _run_checked([str(self.tools['tspc_opt']), f'--tspc-machine={spec.profile}',
                                    '--mlir-print-op-generic'], _source(spec)).stdout
            (directory/'program.l1.mlir').write_text(lowered)
            _run_checked([str(self.tools['tspc_sched']), '--system', str(directory/'program.l1.mlir'),
                f'--machine={spec.profile}', '--groups=1', '--weight-banks=1', f'--max-chips={graph["chips"]}',
                f'--topology={directory/"topology.json"}', '--ots-asm', str(self.tools['ots_asm']),
                '-o', str(directory/'program'), '--manifest', str(directory/'system.json'),
                f'--emit-plan={directory/"stage_plan.json"}'])
            current = {'tools': {name: file_digest(path) for name, path in self.tools.items()},
                       'sdk': sdk_identity(spec.profile), 'python_compiler': python_identity()}
            if current != provenance or machine.load(spec.profile).sha256 != spec._machine_digest:
                raise ValueError('compiler environment changed during collective compilation')
            system = json.loads((directory/'system.json').read_text())
            # Capture the scheduler's ordinal map before relocating the system.
            (directory/'returns.json').write_text(json.dumps({'key': key, 'results': system['results']}))
            for chip in system['chip']:
                path = Path(chip['ots']).resolve()
                chip['ots'] = path.relative_to(directory).as_posix()
            (directory/'system.json').write_text(json.dumps(system, indent=2))
            inputs = sum(prod(shape[:-1]) for shape in spec.input_shapes)
            outputs = sum(prod(shape[:-1]) for shape in spec.output_shapes)
            template = {'chips': system['chips'], 'system_manifest': 'system.json',
                        'l1_mlir': 'program.l1.mlir', 'stage_plan': 'stage_plan.json',
                        'arg_specs': [[f'a{i}', [spec._lanes], spec.dtype, 'runtime'] for i in range(inputs)],
                        'out_specs': [[[spec._lanes], spec.dtype] for _ in range(outputs)]}
            artifacts = {path.relative_to(directory).as_posix(): file_digest(path)
                         for path in directory.iterdir() if path.is_file()}
            metadata = {'artifact_kind': 'collective', 'version': 1, 'key': key, 'descriptor': descriptor,
                        'spec': spec.to_dict(), 'profile': spec.profile, 'rows': 1, 'page_size': 16,
                        'topology': 'topology.json', 'template': template, 'artifacts': artifacts}
            (directory/'collective.json').write_text(json.dumps(metadata, indent=2))

        def validate(index):
            admission = loader.admit_collective(index)
            if admission._bundle.data['key'] != key:
                raise loader.AdmissionError('collective cache entry does not match requested specialization')
        return self.cache.get_or_build(key, 'collective.json', build, validate)

    def load(self, artifact, **options):
        return load_collective(artifact, self.tools['ots_asm'], **options)


@dataclass(frozen=True)
class CollectiveResult:
    outputs: tuple
    cycles: int


class Communicator:
    """One synchronously loaded static collective and its exclusive workspace."""

    def __init__(self, admission, runtime, run_cycles):
        from threading import Lock
        self.spec = admission.spec
        self._allocation = admission.allocated_chips
        self._runtime = runtime
        self._cycles = run_cycles
        self._closed = False
        self._failed = False
        self._lock = Lock()

    @property
    def capabilities(self):
        return {'artifact_version': 1, 'profile': self.spec.profile, 'spec': self.spec.to_dict(),
                'input_shapes': self.spec.input_shapes, 'output_shapes': self.spec.output_shapes,
                'allocated_chips': list(self._allocation), 'run_cycles': self._cycles,
                'synchronous': True, 'faults': ['INVALID_COLLECTIVE_BUFFER', 'COLLECTIVE_CLOSED',
                'COLLECTIVE_FAILED', 'CHIP_EXECUTION_ERROR', 'C2C_LINK_ERROR', 'TIMING_MISMATCH']}

    def _fault(self, code, message, *, before=True):
        from tspc.faults import DeviceFault
        return DeviceFault(code, message, scope='request' if before else 'replica',
                           recoverable=code=='INVALID_COLLECTIVE_BUFFER', pre_side_effect=before,
                           failing_chips=() if before else self._allocation)

    def invoke(self, buffers, *, max_cycles=50_000_000):
        import math
        import numpy as np
        from tspc import runtime as runtime_module
        if not self._lock.acquire(blocking=False):
            raise self._fault('INVALID_COLLECTIVE_BUFFER', 'collective calls must be serialized')
        try:
            if self._closed: raise self._fault('COLLECTIVE_CLOSED', 'collective communicator is closed')
            if self._failed: raise self._fault('COLLECTIVE_FAILED', 'collective communicator must be reloaded')
            if type(max_cycles) is not int or not 1 <= max_cycles <= 2**64-2:
                raise self._fault('INVALID_COLLECTIVE_BUFFER', 'max_cycles must be an integer in [1, 2**64-2]')
            if not isinstance(buffers, (tuple, list)) or len(buffers) != len(self.spec.chips):
                raise self._fault('INVALID_COLLECTIVE_BUFFER', 'one typed buffer per rank is required')
            dtype = np.dtype(self.spec.dtype.replace('f', 'float', 1))
            for buffer, shape in zip(buffers, self.spec.input_shapes):
                if not isinstance(buffer, np.ndarray) or buffer.dtype != dtype or buffer.shape != shape:
                    raise self._fault('INVALID_COLLECTIVE_BUFFER', 'rank buffer shape or dtype disagrees with specialization')
            snapshots = [np.array(buffer, copy=True, order='C', subok=False) for buffer in buffers]
            arguments = [vector for buffer in snapshots for vector in buffer.reshape(-1, self.spec._lanes)]
            try:
                raw, cycles = self._runtime.step(arguments, [None], max_cycles=max_cycles)
                if type(cycles) is not int or cycles < 0:
                    raise RuntimeError('driver returned an invalid cycle count')
                if cycles != self._cycles:
                    raise self._fault('TIMING_MISMATCH', f'expected {self._cycles} cycles, got {cycles}', before=False)
                expected = sum(math.prod(shape[:-1]) for shape in self.spec.output_shapes)
                if len(raw) != expected or any(value.dtype != dtype or value.shape != (self.spec._lanes,) for value in raw):
                    raise RuntimeError('driver returned an invalid collective result')
                outputs, offset = [], 0
                for shape in self.spec.output_shapes:
                    count = math.prod(shape[:-1])
                    output = np.stack(raw[offset:offset+count]).reshape(shape).copy() if count else np.empty(shape, dtype)
                    outputs.append(output); offset += count
                return CollectiveResult(tuple(outputs), cycles)
            except Exception as error:
                self._failed = True
                from tspc.faults import DeviceFault
                if isinstance(error, DeviceFault): raise error.after_side_effects(scope='replica') from error
                code = 'C2C_LINK_ERROR' if isinstance(error, runtime_module.RunStopped) and 'link' in str(error).lower() else 'CHIP_EXECUTION_ERROR'
                raise self._fault(code, f'collective execution failed: {error}', before=False) from error
        finally:
            self._lock.release()

    def close(self):
        with self._lock:
            if self._closed: return
            self._closed = True
            runtime, self._runtime = self._runtime, None
            close = getattr(runtime.sys, 'close', None)
            if close is not None: close()


def load_collective(artifact, ots_asm, *, allocated_chips=None, topology=None, device_driver=None,
                    system_options=None, expected_execution_sha256=None):
    from copy import deepcopy
    import numpy as np
    from tspc import iss, loader, runtime
    from tspc.compilation import executable_path, file_digest, sdk_identity, python_identity
    from tspc.driver import validate_device
    from tspc.faults import AdmissionError, DeviceFault
    admission = loader.admit_collective(artifact, allocated_chips=allocated_chips, topology=topology,
                                        expected_execution_sha256=expected_execution_sha256)
    bundle, template, config = admission._bundle, admission._template, admission._config
    try:
        assembler = executable_path(ots_asm)
    except (OSError, TypeError, ValueError) as error:
        raise AdmissionError(f'collective assembler is unavailable: {error}') from error
    provenance = bundle.data['descriptor']['provenance']
    def check_environment():
        try:
            unchanged = (file_digest(assembler) == provenance['tools']['ots_asm'] and
                         sdk_identity(admission.spec.profile) == provenance['sdk'] and
                         python_identity() == provenance['python_compiler'] and
                         machine.load(admission.spec.profile).sha256 == config.sha256)
        except (OSError, ValueError, ImportError) as error:
            raise AdmissionError(f'cannot validate collective environment: {error}') from error
        if not unchanged:
            raise AdmissionError('collective assembler/SDK/machine identity changed')
    check_environment()
    if device_driver is None and not loader._default_iss_topology(template, config.c2c['links']):
        raise AdmissionError('custom collective topology requires a topology-aware driver')
    objects = [iss.assemble(loader._artifact_bytes(bundle, path, digest).decode(), str(assembler))
               for path, digest in template.assembly]
    check_environment()
    options = dict(system_options or {})
    device = None
    try:
        device = (iss.create_system(config.asm_name, template.manifest['chips'], **options)
                  if device_driver is None else device_driver(config.asm_name, admission.allocated_chips,
                                                              deepcopy(template.manifest['topology']), **options))
        validate_device(device)
        rt = runtime.Runtime(deepcopy(template.manifest), {}, str(assembler), objects=objects, device=device,
                             machine_config=config)
        dtype = np.dtype(admission.spec.dtype.replace('f', 'float', 1))
        inputs = sum(prod(shape[:-1]) for shape in admission.spec.input_shapes)
        with iss.calibration():
            _, cycles = rt.step([np.zeros(admission.spec._lanes, dtype) for _ in range(inputs)], [None])
        if type(cycles) is not int or cycles < 0:
            raise RuntimeError('driver returned an invalid calibration cycle count')
        return Communicator(admission, rt, cycles)
    except Exception as error:
        close = getattr(device, 'close', None)
        if close is not None:
            try: close()
            except Exception: pass
        if isinstance(error, DeviceFault): raise error.after_side_effects(scope='replica') from error
        raise DeviceFault('CHIP_EXECUTION_ERROR', f'collective load failed: {error}', scope='replica',
                          recoverable=False, pre_side_effect=False, failing_chips=admission.allocated_chips) from error
