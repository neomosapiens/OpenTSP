"""Bounded exact-shape families of ordinary, stateless tensor deployments."""
from collections.abc import Mapping
from copy import deepcopy
from math import prod
from pathlib import Path
import json
import re
from threading import Lock

from tspc import machine
from tspc.artifact_cache import ArtifactCache, artifact_key
from tspc.compilation import executable_path, file_digest, sdk_identity, python_identity


def _shape_key(shapes, maximum):
    if not isinstance(shapes, Mapping) or not shapes:
        raise ValueError('shapes require a nonempty named mapping')
    result = []
    for name, dimensions in shapes.items():
        if not isinstance(name, str) or not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', name):
            raise ValueError('shape names must be identifiers')
        if isinstance(dimensions, (str, bytes)):
            raise ValueError('shape dimensions must be positive integers')
        try:
            dimensions = tuple(dimensions)
        except TypeError as error:
            raise ValueError('shape dimensions must be positive integers') from error
        if any(type(dim) is not int or dim < 1 for dim in dimensions):
            raise ValueError('shape dimensions must be positive integers')
        result.append((name, dimensions))
    if sum(prod(dimensions) for _, dimensions in result) > maximum:
        raise ValueError('shape family input element bound exceeded')
    return tuple(sorted(result))


def _preflight(source, shapes):
    from mlir import ir
    from mlir.dialects import stablehlo
    if not isinstance(source, str):
        raise ValueError('source factory must return static MLIR text')
    with ir.Context() as context:
        stablehlo.register_dialect(context)
        context.allow_unregistered_dialects = True
        try:
            module = ir.Module.parse(source)
            entries = [op for op in module.body.operations if op.operation.name == 'func.func' and
                       ir.StringAttr(op.attributes['sym_name']).value == 'main']
            if len(entries) != 1: raise ValueError('source needs exactly one main entry')
            entry = entries[0]
            function = ir.FunctionType(ir.TypeAttr(entry.attributes['function_type']).value)
            attrs = ir.ArrayAttr(entry.attributes['arg_attrs'])
            if len(attrs) != len(function.inputs): raise ValueError('source argument metadata length mismatch')
            actual = {}
            for ty, attributes in zip(function.inputs, attrs):
                attributes = ir.DictAttr(attributes)
                if ir.StringAttr(attributes['opentsp.role']).value != 'runtime':
                    raise ValueError('shape family source arguments must all be runtime tensors')
                name = ir.StringAttr(attributes['opentsp.name']).value
                tensor = ir.RankedTensorType(ty)
                if str(tensor.element_type) != 'f32' or name in actual:
                    raise ValueError('source runtime arguments require unique names and f32 tensors')
                actual[name] = tuple(tensor.shape)
            if actual != shapes: raise ValueError('source static input signature disagrees with requested shapes')
            def walk(operation):
                name = operation.operation.name
                allowed = name in ('builtin.module', 'func.func', 'func.call', 'func.return') or name.startswith('stablehlo.')
                blocked = name in ('stablehlo.if', 'stablehlo.case', 'stablehlo.while', 'stablehlo.custom_call',
                                   'stablehlo.infeed', 'stablehlo.outfeed', 'stablehlo.send', 'stablehlo.recv',
                                   'stablehlo.create_token', 'stablehlo.after_all') or name.startswith(
                                       ('stablehlo.dynamic_', 'stablehlo.rng'))
                if not allowed or blocked:
                    raise ValueError(f'unsupported shape family source operation: {name}')
                for region in operation.regions:
                    for block in region.blocks:
                        for child in block.operations: walk(child)
            walk(module.operation)
        except (ir.MLIRError, KeyError, TypeError) as error:
            raise ValueError(f'invalid shape family source: {error}') from error


class TensorFamily:
    """Select declared f32 input shapes; compile only pure static specializations."""

    def __init__(self, source_factory, shapes, *, cache_dir, tspc_opt, tspc_sched, ots_asm,
                 profile='ref', output_names=None, chip_budget=1, max_specializations=8, max_elements=32768):
        if not callable(source_factory): raise ValueError('source_factory must be callable')
        if type(max_elements) is not int or max_elements < 1:
            raise ValueError('max_elements must be a positive integer')
        if type(max_specializations) is not int or max_specializations < 1:
            raise ValueError('max_specializations must be a positive integer')
        if type(chip_budget) is not int or not 1 <= chip_budget <= 512:
            raise ValueError('chip_budget must be an integer in [1, 512]')
        declarations = tuple(_shape_key(shape, max_elements) for shape in shapes)
        if not declarations or len(declarations) > max_specializations or len(set(declarations)) != len(declarations):
            raise ValueError('shape declarations must be nonempty, unique and within the specialization bound')
        if len({tuple(name for name, _ in shape) for shape in declarations}) != 1:
            raise ValueError('all shape declarations must have identical input names')
        self._shapes = frozenset(declarations)
        self._max_elements = max_elements
        self._factory = source_factory
        if not isinstance(profile,str) or not re.fullmatch(r'[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*',profile):
            raise ValueError('invalid shape family profile')
        self._profile = profile
        self._config = machine.load(profile)
        self._names = None if output_names is None else tuple(output_names)
        if self._names is not None and (not self._names or any(not isinstance(name, str) or not name for name in self._names)
                                        or len(set(self._names)) != len(self._names)):
            raise ValueError('output_names must be unique nonempty strings')
        self._chips = chip_budget
        self._tools = {name: executable_path(value) for name, value in
                       (('tspc_opt',tspc_opt),('tspc_sched',tspc_sched),('ots_asm',ots_asm))}
        self.cache = ArtifactCache(cache_dir, max_entries=max_specializations)

    def select(self, shapes):
        key = _shape_key(shapes, self._max_elements)
        if key not in self._shapes: raise ValueError('undeclared input shapes')
        return dict(key)

    def _identity(self):
        if machine.load(self._profile).sha256 != self._config.sha256:
            raise ValueError('shape family machine changed after declaration')
        return {'tools':{name:file_digest(path) for name,path in self._tools.items()},
                'sdk':sdk_identity(self._profile),'machine_sha256':self._config.sha256,'python_compiler':python_identity()}

    def specialize(self, shapes):
        from tspc import tensor
        selected = self.select(shapes)
        source = self._factory(deepcopy(selected))
        _preflight(source, selected)
        identity = self._identity()
        descriptor = {'policy_version':1, 'source':source, 'shapes':{name:list(shape) for name,shape in selected.items()},
                      'profile':self._profile,'output_names':self._names,'chip_budget':self._chips,'identity':identity}
        # Use JSON-native lists both in memory and after serialization.
        descriptor = json.loads(json.dumps(descriptor))
        key = artifact_key(descriptor)

        def validate(index):
            from tspc.loader import DeploymentManifest, admit_cluster
            from tspc.faults import AdmissionError
            try:
                data = json.loads(index.read_text())
                if (type(data['version']) is not int or data['version'] != 1 or data['key'] != key or
                        data['descriptor'] != descriptor):
                    raise AdmissionError('shape specialization identity mismatch')
                path = (index.parent/data['bundle']).resolve()
                if Path(data['bundle']).is_absolute() or not path.is_relative_to(index.parent):
                    raise AdmissionError('shape specialization bundle escapes cache entry')
                if file_digest(path) != data['bundle_sha256']:
                    raise AdmissionError('shape specialization bundle digest mismatch')
                bundle = DeploymentManifest.read(path)
                graph = bundle.topology()
                admitted = admit_cluster(bundle, range(graph['chips']), graph, profile=self._profile)
                signature = bundle.tensor_signature()
                actual = signature['inputs']
                if bundle.data['execution_kind'] == 'tensor_graph':
                    has_residents = any(arg['role'] != 'runtime' for arg in bundle.data['arguments'])
                else:
                    has_residents = any(arg[3] != 'runtime' for template in admitted.templates.values()
                                        for arg in template.arg_specs)
                if ({value['name']:tuple(value['shape']) for value in actual} != selected or
                        any(value['dtype'] != 'f32' for value in actual) or len(actual) != len(selected) or
                        has_residents):
                    raise AdmissionError('shape specialization compiled signature mismatch')
                if self._names is not None and [v['name'] for v in signature['outputs']] != list(self._names):
                    raise AdmissionError('shape specialization output names mismatch')
            except AdmissionError:
                raise
            except (OSError, KeyError, ValueError, TypeError) as error:
                raise AdmissionError(f'invalid shape specialization: {error}') from error

        def build(directory):
            bundle = tensor.compile_tensor_program(source,self._tools['tspc_opt'],self._tools['tspc_sched'],
                self._tools['ots_asm'],work_dir=directory/'program',profile=self._profile,
                output_names=self._names,chip_budget=self._chips)
            if self._identity() != identity: raise ValueError('shape family compiler environment changed during compilation')
            data = {'version':1,'key':key,'descriptor':descriptor,'bundle':bundle.relative_to(directory).as_posix(),
                    'bundle_sha256':file_digest(bundle)}
            (directory/'specialization.json').write_text(json.dumps(data,indent=2))

        index = self.cache.get_or_build(key,'specialization.json',build,validate)
        return index.parent/json.loads(index.read_text())['bundle']

    def runner(self, *, device_driver=None, system_options=None):
        return FamilyRunner(self,device_driver=device_driver,system_options=system_options)


class FamilyRunner:
    """One exclusive active variant; no automatic recovery after device failures."""

    def __init__(self, family, *, device_driver=None, system_options=None):
        self._family, self._driver = family, device_driver
        self._options = dict(system_options or {})
        self._active, self._shape = None, None
        self._closed = self._failed = False
        self._lock = Lock()

    def _fault(self, message):
        from tspc.faults import DeviceFault
        return DeviceFault('SPECIALIZATION_FAILED',message,scope='replica',recoverable=False,pre_side_effect=True)

    def invoke(self, inputs):
        import numpy as np
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        from tspc.faults import DeviceFault
        if not self._lock.acquire(blocking=False): raise ValueError('shape family invocations must be serialized')
        try:
            if self._closed or self._failed: raise self._fault('shape family runner is closed or must be reloaded')
            if not isinstance(inputs, Mapping) or any(not isinstance(value,np.ndarray) or value.dtype != np.float32
                                                      for value in inputs.values()):
                raise ValueError('shape family inputs must be named f32 ndarrays')
            selected = self._family.select({name:tuple(value.shape) for name,value in inputs.items()})
            shape = tuple(sorted(selected.items()))
            if shape != self._shape:
                # Compile/admit while the old workspace is still usable. No device
                # factory runs until the old allocation has been released.
                bundle = DeploymentManifest.read(self._family.specialize(selected))
                graph = bundle.topology()
                admission = admit_cluster(bundle,range(graph['chips']),graph,profile=self._family._profile)
                active, self._active = self._active, None
                self._shape = None
                try:
                    if active is not None: active.close()
                    self._active = BundleLoader(str(self._family._tools['ots_asm']),**self._options).load(
                        admission,lambda _:None,device_driver=self._driver)
                    self._shape = shape
                except Exception:
                    self._failed = True
                    raise
            try:
                return self._active.invoke_replica(0,inputs)
            except DeviceFault as error:
                if not error.pre_side_effect: self._failed = True
                raise
        finally:
            self._lock.release()

    def close(self):
        with self._lock:
            if self._closed: return
            self._closed = True
            active, self._active = self._active, None
            if active is not None: active.close()
