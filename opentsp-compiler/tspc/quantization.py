"""Versioned quantization semantics shared by preparation, compilation and admission.

Artifact precision and resident precision are separate: version 1 stores signed
four-bit values in the artifact and expands them to exact INT8 values at load
time. Matrix arithmetic consumes INT8 activations and accumulates INT32. NumPy is
loaded only by checkpoint/reference helpers; descriptor import is stdlib-only.
"""
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import json
import math


@dataclass(frozen=True)
class QuantizationSpec:
    version: int = 1
    weight_bits: int = 4
    activation_bits: int = 8
    resident_weight_bits: int = 8
    accumulator_bits: int = 32
    group_size: int = 320
    group_axis: int = 1
    scheme: str = 'symmetric'
    activation: str = 'static_symmetric'
    activation_scaling: str = 'multiply_f32_reciprocal'
    rounding: str = 'nearest_even'
    packing: str = 'signed_low_even_nibble_v1'
    scale_dtype: str = 'f32'

    def __post_init__(self):
        if type(self.version) is not int or self.version not in (1, 2, 3):
            raise ValueError(f'unsupported quantization version: {self.version!r}')
        fixed = {'weight_bits': 4, 'activation_bits': 8,
                 'resident_weight_bits': 8, 'accumulator_bits': 32, 'group_axis': 1}
        for name, expected in fixed.items():
            if type(getattr(self, name)) is not int or getattr(self, name) != expected:
                raise ValueError(f'unsupported quantization {name}: {getattr(self, name)!r}')
        if type(self.group_size) is not int or self.group_size < 1:
            raise ValueError('quantization group_size must be a positive integer')
        activation = {1: ('static_symmetric', 'multiply_f32_reciprocal'),
                      2: ('dynamic_symmetric_per_row', 'square_rsqrt_f32'),
                      3: ('dynamic_symmetric_per_input_group', 'square_rsqrt_f32')}[self.version]
        for name, expected in (('scheme', 'symmetric'), ('activation', activation[0]),
                               ('activation_scaling', activation[1]),
                               ('rounding', 'nearest_even'), ('packing', 'signed_low_even_nibble_v1'),
                               ('scale_dtype', 'f32')):
            if getattr(self, name) != expected:
                raise ValueError(f'unsupported quantization {name}: {getattr(self, name)!r}')

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, value):
        if not isinstance(value, dict) or set(value) != {field.name for field in fields(cls)}:
            raise ValueError('quantization descriptor must contain exactly the versioned fields')
        return cls(**value)

    @property
    def identity(self):
        return sha256(json.dumps(self.to_json(), sort_keys=True, separators=(',', ':'),
                                 allow_nan=False).encode()).hexdigest()


def pack_int4(values):
    """Pack a signed INT8 matrix of values in [-8,7], even column in low nibble."""
    import numpy as np
    if (not isinstance(values, np.ndarray) or values.dtype != np.int8 or values.ndim != 2
            or min(values.shape) < 1 or np.any(values < -8) or np.any(values > 7)):
        raise ValueError('INT4 packing requires a nonempty INT8 matrix with values in [-8,7]')
    result = (values[:, ::2].astype(np.uint8) & 15).copy()
    result[:, :values.shape[1] // 2] |= (values[:, 1::2].astype(np.uint8) & 15) << 4
    return result


def unpack_int4(packed, shape):
    """Expand packed bits to exact signed integers; reject noncanonical odd tails."""
    import numpy as np
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(type(dim) is not int or dim < 1 for dim in shape)
            or not isinstance(packed, np.ndarray) or packed.dtype != np.uint8
            or packed.shape != (shape[0], (shape[1] + 1) // 2)):
        raise ValueError('packed INT4 shape or dtype mismatch')
    if shape[1] % 2 and np.any(packed[:, -1] & 0xf0):
        raise ValueError('packed INT4 has nonzero padding nibbles')
    result = np.empty(shape, np.int8)
    low = (packed & 15).astype(np.int8)
    high = (packed >> 4).astype(np.int8)
    result[:, ::2] = (low ^ 8) - 8
    result[:, 1::2] = ((high ^ 8) - 8)[:, :shape[1] // 2]
    return result


def _as_real_f32_array(values, *, label):
    import numpy as np
    arr = np.asarray(values)
    dt = arr.dtype
    is_real = dt.kind in ('i', 'u', 'f')
    if not is_real and dt.kind == 'V' and dt.fields is None and (
        dt.name == 'bfloat16' or dt.name.startswith(('float4_', 'float8_'))
    ):
        try:
            import ml_dtypes
            is_real = hasattr(ml_dtypes, dt.name) and dt == np.dtype(getattr(ml_dtypes, dt.name))
        except Exception:
            is_real = False
    if not is_real:
        raise ValueError(f'{label} must be a real numeric array, got dtype {dt}')
    with np.errstate(over='ignore'):
        return arr.astype(np.float32)


def quantize_weights(weights, spec):
    """Per-output-row, contiguous-input-group symmetric W4, f32 scales and RNE."""
    import numpy as np
    if not isinstance(spec, QuantizationSpec):
        raise ValueError('weights require a validated quantization descriptor')
    weights = _as_real_f32_array(weights, label='quantized weights')
    if weights.ndim != 2 or min(weights.shape) < 1 or not np.isfinite(weights).all():
        raise ValueError('quantized weights must be a finite nonempty matrix')
    rows, columns = weights.shape
    integers = np.empty(weights.shape, np.int8)
    scales = np.empty((rows, (columns + spec.group_size - 1) // spec.group_size), np.float32)
    for group, start in enumerate(range(0, columns, spec.group_size)):
        part = weights[:, start:start + spec.group_size]
        maximum = np.max(np.abs(part), axis=1)
        scale = maximum / np.float32(7)
        # Zero and subnormal groups need a representable positive scale.
        scale = np.where(scale > 0, scale, np.float32(1)).astype(np.float32)
        scales[:, group] = scale
        integers[:, start:start + spec.group_size] = np.clip(
            np.rint(part / scale[:, None]), -7, 7).astype(np.int8)
    return pack_int4(integers), scales


def quantize_activations(values, scale):
    """Static A8: multiply by the f32 reciprocal, RNE and clip to [-127,127]."""
    import numpy as np
    if (isinstance(scale, (bool, np.bool_))
            or not isinstance(scale, (int, float, np.floating)) or not math.isfinite(float(scale))
            or not 0 < float(scale) <= float(np.finfo(np.float32).max)):
        raise ValueError('activation scale must be finite, positive and representable as f32')
    scale = np.float32(scale)
    if scale == 0:
        raise ValueError('activation scale underflows f32')
    with np.errstate(over='ignore'):
        inverse = np.float32(1) / scale
    if not np.isfinite(inverse):
        raise ValueError('activation reciprocal must be representable as f32')
    values = _as_real_f32_array(values, label='activation reference')
    if not np.isfinite(values).all():
        raise ValueError('activation reference requires finite inputs')
    with np.errstate(over='ignore'):
        scaled = values * inverse
    return np.clip(np.rint(scaled), -127, 127).astype(np.int8)


def dynamic_activation_parameters(values):
    """Version 2 A8 parameters: row maximum, positive floor, squared f32 rsqrt.

    Every indicated operation rounds to f32. Squaring the rounded reciprocal
    square root is an explicit numerical policy, rather than an implicit claim
    that the target implements an IEEE division instruction.
    """
    import numpy as np
    values = _as_real_f32_array(values, label='dynamic activation reference')
    if values.ndim < 1 or values.shape[-1] < 1 or not np.isfinite(values).all():
        raise ValueError('dynamic activation reference requires finite nonempty rows')
    maximum = np.max(np.abs(values), axis=-1, keepdims=True)
    scale = np.maximum(maximum*np.float32(1/127), np.float32(2.**-120))
    root = (1/np.sqrt(scale.astype(np.float64))).astype(np.float32)
    return scale, (root*root).astype(np.float32)
