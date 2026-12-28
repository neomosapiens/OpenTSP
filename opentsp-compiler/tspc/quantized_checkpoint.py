"""Model-independent W4 artifact preparation and exact I8 resident binding.

Preparation is offline. Online callers consume immutable named resident arrays;
there is no dequantized floating matrix or numerical inference fallback here.
"""
from hashlib import sha256
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from tspc.quantization import (
    QuantizationSpec,
    _as_real_f32_array,
    quantize_activations,
    quantize_weights,
    unpack_int4,
)


def _strict_json_loads(payload: bytes, *, context: str):
    def _reject_dup_keys(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f'duplicate JSON key {k!r} in {context}')
            out[k] = v
        return out

    def _reject_constant(token: str):
        raise ValueError(f'non-standard JSON constant {token!r} in {context}')

    return json.loads(payload.decode('utf-8'), object_pairs_hook=_reject_dup_keys, parse_constant=_reject_constant)


def _is_sha256_hex(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _digest(path):
    with path.open('rb') as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_checkpoint(destination, tensors, activation_scales, spec, *, provenance, exception_dtypes=None):
    """Atomically publish packed matrices, f32 exceptions, scales and identities.

    `tensors` may be a lazy Mapping; matrices are materialized one at a time.
    Activation keys explicitly select the matrices to quantize. Unselected tensors
    default to f32; exception_dtypes explicitly selects f16/f32 artifact storage.
    Scale bindings
    use `<name>_scales` [groups, outputs] and `<name>_activation` [2],
    containing the scale and its exact f32 reciprocal.
    """
    if not isinstance(spec, QuantizationSpec) or not isinstance(provenance, dict):
        raise ValueError('checkpoint requires validated quantization and provenance')
    names = set(tensors)
    if not names or any(not isinstance(n, str) or not n for n in names) or not set(activation_scales) <= names:
        raise ValueError('checkpoint tensors and activation names disagree')
    exception_dtypes = {} if exception_dtypes is None else exception_dtypes
    if (not isinstance(exception_dtypes, dict) or not set(exception_dtypes) <= names-set(activation_scales)
            or any(dtype not in ('f16', 'f32') for dtype in exception_dtypes.values())):
        raise ValueError('invalid checkpoint precision exceptions')
    generated = [suffix for n in activation_scales for suffix in (n+'_scales', n+'_activation')]
    if len(set(generated)) != len(generated) or names.intersection(generated):
        raise ValueError('quantized resident name collision')
    for scale in activation_scales.values():
        if spec.version == 1:
            quantize_activations(np.zeros(1, np.float32), scale)
        elif scale is not None:
            raise ValueError('dynamic activation preparation does not accept static scales')
    # Validate serializable provenance before writing payloads.
    json.dumps(provenance, allow_nan=False)
    raw_dest = Path(destination)
    if os.path.lexists(raw_dest):
        raise ValueError('checkpoint destination already exists')
    destination = raw_dest.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError('checkpoint destination already exists')
    with tempfile.TemporaryDirectory(prefix=destination.name+'.prepare-', dir=destination.parent) as temp:
        root = Path(temp)/'checkpoint'
        root.mkdir()
        bindings = {}

        def save(name, array, kind, logical_shape):
            path = root/f'{len(bindings):05d}.npy'
            array = np.ascontiguousarray(array)
            np.save(path, array, allow_pickle=False)
            bindings[name] = {'file': path.name, 'sha256': _digest(path), 'kind': kind,
                              'shape': list(logical_shape), 'stored_shape': list(array.shape),
                              'stored_dtype': str(array.dtype)}

        for name in sorted(names):
            array = _as_real_f32_array(tensors[name], label=f'checkpoint tensor {name!r}')
            if not array.ndim or min(array.shape) < 1 or not np.isfinite(array).all():
                raise ValueError(f'invalid checkpoint tensor {name!r}')
            if name in activation_scales:
                packed, scales = quantize_weights(array, spec)
                save(name, packed, 'packed_w4', array.shape)
                save(name+'_scales', scales.T, 'f32', scales.T.shape)
                if spec.version == 1:
                    scale = np.float32(activation_scales[name])
                    activation = np.asarray([scale, np.float32(1)/scale], np.float32)
                    save(name+'_activation', activation, 'f32', activation.shape)
            else:
                dtype = exception_dtypes.get(name, 'f32')
                with np.errstate(over='ignore'):
                    stored = array.astype(np.float16) if dtype == 'f16' else array
                if not np.isfinite(stored).all():
                    raise ValueError(f'checkpoint precision overflow: nonfinite {name!r}')
                save(name, stored, dtype, array.shape)
        manifest = {'version': 1, 'quantization': spec.to_json(), 'provenance': provenance,
                    'bindings': bindings}
        (root/'quantization.json').write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False)+'\n')
        # The manifest and payloads become visible together.
        root.rename(destination)


class QuantizedCheckpoint:
    def __init__(self, root):
        self.root = Path(root).resolve()
        payload = (self.root/'quantization.json').read_bytes()
        self.identity = sha256(payload).hexdigest()
        self._manifest = _strict_json_loads(payload, context='quantization.json')
        if (set(self._manifest) != {'version', 'quantization', 'provenance', 'bindings'}
                or type(self._manifest['version']) is not int or self._manifest['version'] != 1
                or not isinstance(self._manifest['provenance'], dict)
                or not isinstance(self._manifest['bindings'], dict) or not self._manifest['bindings']):
            raise ValueError('invalid quantized checkpoint manifest')
        self.spec = QuantizationSpec.from_json(self._manifest['quantization'])
        self._paths = {}
        seen_files = {}
        for name, binding in self._manifest['bindings'].items():
            if (not isinstance(name, str) or not name or not isinstance(binding, dict)
                    or set(binding) != {'file', 'sha256', 'kind', 'shape', 'stored_shape', 'stored_dtype'}):
                raise ValueError('invalid quantized resident binding')
            filename = binding['file']
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError('invalid checkpoint payload path')
            candidate = self.root/filename
            if candidate.is_symlink():
                raise ValueError('checkpoint payload path must not be a symlink')
            path = candidate.resolve()
            if path.parent != self.root:
                raise ValueError('checkpoint payload path escapes root')
            if (not _is_sha256_hex(binding['sha256'])
                    or binding['kind'] not in ('packed_w4', 'f16', 'f32')):
                raise ValueError('invalid checkpoint payload descriptor')
            for field in ('shape', 'stored_shape'):
                shape = binding[field]
                if not isinstance(shape, list) or not shape or any(type(d) is not int or d < 1 for d in shape):
                    raise ValueError('invalid checkpoint tensor shape')
            logical, stored = binding['shape'], binding['stored_shape']
            packed = binding['kind'] == 'packed_w4'
            if (binding['stored_dtype'] != ('uint8' if packed else 'float16' if binding['kind'] == 'f16' else 'float32')
                    or (packed and (len(logical) != 2 or stored != [logical[0], (logical[1]+1)//2]))
                    or (not packed and stored != logical)):
                raise ValueError('inconsistent checkpoint tensor descriptor')
            meta = (binding['sha256'], binding['kind'], tuple(stored), binding['stored_dtype'])
            if filename in seen_files and seen_files[filename] != meta:
                raise ValueError(f'conflicting descriptors for shared checkpoint payload: {filename}')
            seen_files[filename] = meta
            self._paths[name] = path
        for name, binding in self._manifest['bindings'].items():
            if binding['kind'] == 'packed_w4':
                rows, cols = binding['shape']
                auxiliaries = [('_scales', [(cols+self.spec.group_size-1)//self.spec.group_size, rows])]
                if self.spec.version == 1:
                    auxiliaries.append(('_activation', [2]))
                elif name+'_activation' in self._manifest['bindings']:
                    raise ValueError('dynamic activation checkpoint contains static activation parameters')
                for suffix, shape in auxiliaries:
                    other = self._manifest['bindings'].get(name+suffix)
                    if not other or other['kind'] != 'f32' or other['shape'] != shape:
                        raise ValueError('quantized matrix is missing compatible scale bindings')

    @property
    def manifest(self):
        return deepcopy(self._manifest)

    def resident(self, name):
        """Verify bytes before returning an exact immutable resident array."""
        binding, path = self._manifest['bindings'][name], self._paths[name]
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != binding['sha256']:
            raise ValueError(f'checkpoint payload digest mismatch: {name}')
        stored = np.load(BytesIO(payload), allow_pickle=False)
        if list(stored.shape) != binding['stored_shape'] or str(stored.dtype) != binding['stored_dtype']:
            raise ValueError(f'checkpoint payload shape/dtype mismatch: {name}')
        if binding['kind'] == 'packed_w4':
            result = unpack_int4(stored, binding['shape'])
            if np.any(result < -7):
                raise ValueError('symmetric W4 payload contains reserved -8 value')
        else:
            result = stored
            if not np.isfinite(result).all():
                raise ValueError('checkpoint payload contains nonfinite values')
            if any(name == n+'_scales' for n, d in self._manifest['bindings'].items() if d['kind'] == 'packed_w4'):
                if np.any(result <= 0):
                    raise ValueError('weight scales must be positive')
            if any(name == n+'_activation' for n, d in self._manifest['bindings'].items() if d['kind'] == 'packed_w4'):
                quantize_activations(np.zeros(1, np.float32), result[0])
                if result[1] != np.float32(1)/result[0]:
                    raise ValueError('activation reciprocal does not match scale')
        result.flags.writeable = False
        return result


def package_checkpoint(checkpoint, destination, metadata):
    """Publish an offline model package with unchanged precision identity.

    Payload copies are checked against the admitted manifest before publication.
    Model configuration/tokenizer/license bytes are separate named metadata; they
    cannot replace numerical payloads. No weights are dequantized here.
    """
    if not isinstance(checkpoint, QuantizedCheckpoint) or not isinstance(metadata, dict):
        raise ValueError('serving package requires a checkpoint and metadata bytes')
    manifest = checkpoint.manifest
    reserved = {'quantization.json', 'serving-package.json'} | {b['file'] for b in manifest['bindings'].values()}
    if any(not isinstance(name, str) or not name or name in ('.', '..') or Path(name).name != name or
           name in reserved or not isinstance(value, bytes) for name, value in metadata.items()):
        raise ValueError('invalid serving package metadata')
    raw_dest = Path(destination)
    if os.path.lexists(raw_dest):
        raise ValueError('serving package destination already exists')
    destination = raw_dest.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError('serving package destination already exists')
    descriptor = (checkpoint.root/'quantization.json').read_bytes()
    if sha256(descriptor).hexdigest() != checkpoint.identity:
        raise ValueError('checkpoint manifest digest changed before packaging')
    with tempfile.TemporaryDirectory(prefix=destination.name+'.prepare-', dir=destination.parent) as temp:
        root = Path(temp)/'package'
        root.mkdir()
        (root/'quantization.json').write_bytes(descriptor)
        copied = {}
        for binding in manifest['bindings'].values():
            name, expected = binding['file'], binding['sha256']
            if name in copied:
                if copied[name] != expected:
                    raise ValueError('shared checkpoint payload has conflicting digests')
                continue
            digest = sha256()
            with (checkpoint.root/name).open('rb') as source, (root/name).open('wb') as target:
                for block in iter(lambda: source.read(1024*1024), b''):
                    digest.update(block)
                    target.write(block)
            if digest.hexdigest() != expected:
                raise ValueError(f'checkpoint payload digest mismatch while packaging: {name}')
            copied[name] = expected
        metadata_digests = {}
        for name, payload in metadata.items():
            (root/name).write_bytes(payload)
            metadata_digests[name] = sha256(payload).hexdigest()
        (root/'serving-package.json').write_text(json.dumps({
            'version': 1, 'checkpoint_identity': checkpoint.identity, 'metadata_sha256': metadata_digests,
        }, sort_keys=True, indent=2)+'\n')
        root.rename(destination)


def package_metadata(root):
    """Return the same verified metadata bytes that a model parser consumes."""
    checkpoint = QuantizedCheckpoint(root)
    descriptor = _strict_json_loads(
        (checkpoint.root/'serving-package.json').read_bytes(), context='serving-package.json'
    )
    if (not isinstance(descriptor, dict) or set(descriptor) != {'version', 'checkpoint_identity', 'metadata_sha256'} or
            type(descriptor['version']) is not int or descriptor['version'] != 1 or
            descriptor['checkpoint_identity'] != checkpoint.identity or not isinstance(descriptor['metadata_sha256'], dict)):
        raise ValueError('invalid serving package descriptor or checkpoint identity')
    result = {}
    for name, expected in descriptor['metadata_sha256'].items():
        if not isinstance(name, str) or not name or name in ('.', '..') or Path(name).name != name:
            raise ValueError('invalid serving package metadata path')
        if not _is_sha256_hex(expected):
            raise ValueError(f'invalid serving package metadata digest: {name}')
        candidate = checkpoint.root/name
        if candidate.is_symlink():
            raise ValueError(f'serving package metadata path must not be a symlink: {name}')
        path = candidate.resolve()
        if path.parent != checkpoint.root:
            raise ValueError('serving package metadata path escapes root')
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f'serving package metadata digest mismatch: {name}')
        result[name] = payload
    return result
