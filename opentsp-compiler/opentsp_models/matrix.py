"""The matrices of a model, stored in f16, in fp8 or in quantized integers.

The step functions of the models project with `linear` and read tables with `rows`. Neither they nor their sources know
how a matrix is stored: `QuantizedSource` turns any source into one whose matrices are W4 with A8 activations.
"""
import json
import re
from hashlib import sha256

import numpy as np
import torch

from tspc import ops
from tspc.quantization import QuantizationSpec, quantize_weights, unpack_int4


class Quantized:
    """A matrix [rows, columns] of integers with a scale for each group of columns: weight [rows, columns] i8, scales
    [groups, rows]. `activation` holds the static input scale and its reciprocal (version 1), and `row_scales` the
    transposed scales of a matrix that is also read by rows."""

    def __init__(self, spec, weight, scales, activation=None, row_scales=None):
        self.spec, self.weight, self.scales = spec, weight, scales
        self.activation, self.row_scales = activation, row_scales

    def __getitem__(self, part):
        """Some of the rows, which is a part of the outputs."""
        return Quantized(self.spec, self.weight[part], self.scales[:, part], self.activation)

    def linear(self, x):
        if self.spec.version == 1:
            return ops.quantized_linear(x, self.weight, self.scales, self.activation, self.spec.group_size)
        project = ops.quantized_linear_dynamic if self.spec.version == 2 else ops.quantized_linear_groupwise
        return project(x, self.weight, self.scales, self.spec.group_size)

    def rows(self, ids):
        values, group = ops.read_rows(self.weight, ids).float(), self.spec.group_size
        scales = ops.read_rows(self.row_scales, ids)
        return torch.cat([values[:, start:start + group] * scales[:, g:g + 1]
                          for g, start in enumerate(range(0, values.shape[1], group))], dim=-1)


def linear(x, w, bias=None, f16=True):
    """x times the matrix `w`, plus `bias`. The operands are rounded to the type of the matrix, products and sums are f32."""
    if isinstance(w, Quantized):
        y = w.linear(x)
    else:
        if f16:
            x = x.to(torch.float8_e4m3fn).float() if w.dtype == torch.float8_e4m3fn else x.half().float()
        y = torch.nn.functional.linear(x, w.float())
    return y if bias is None else y + bias


def rows(table, ids):
    return table.rows(ids) if isinstance(table, Quantized) else ops.read_rows(table, ids).float()


def quantized_args(name, shape, role, spec):
    """The arguments that hold the f16 matrix `name` when it is quantized."""
    groups = (shape[1] + spec.group_size - 1) // spec.group_size
    args = [(name, shape, "i8", role), (name + "_scales", [groups, shape[0]], "f32", role)]
    return args + [(name + "_activation", [2], "f32", role)] if spec.version == 1 else args


def quantized_residents(weights, specs, spec, activation_scales=None):
    """The resident arrays for a quantized step with the arguments `specs`, from the unquantized `weights`."""
    out = {}
    for name, _, dtype, role in specs:
        if role == "weight" and name in weights and dtype != "i8":
            out[name] = weights[name]
        elif role == "weight" and dtype == "i8":
            packed, scales = quantize_weights(weights[name], spec)
            out[name] = unpack_int4(packed, weights[name].shape)
            out[name + "_scales"] = np.ascontiguousarray(scales.T)
            if spec.version == 1:
                scale = np.float32(activation_scales[name])
                out[name + "_activation"] = np.array([scale, np.float32(1) / scale], np.float32)
    for name, *_ in specs:
        if name.endswith("_row_scales"):
            out[name] = np.ascontiguousarray(out[name.replace("_row_scales", "_scales")].T)
    return out


def stage_exceptions(exceptions, first, end):
    """The precision exceptions of the layers from `first` to `end`, under the names that they have in a stage."""
    kept = {}
    for name, dtype in exceptions.items():
        layer = re.match(r"l(\d+)(_.*)", name)
        if layer is None:
            kept[name] = dtype
        elif first <= int(layer[1]) < end:
            kept[f"l{int(layer[1]) - first}{layer[2]}"] = dtype
    return kept


class QuantizedStep(torch.nn.Module):
    """A step whose matrices are quantized, except those in `kept`."""

    def __init__(self, step, spec, kept):
        super().__init__()
        self.inner, self.spec = step, spec
        tables = getattr(step, "tables", ())
        self.matrices = frozenset(name for name, shape, dtype, role in step.specs
                                  if is_matrix(shape, dtype, role) and name not in kept)
        self.specs = [arg for name, shape, dtype, role in step.specs for arg in (
            quantized_args(name, shape, role, spec) if name in self.matrices else [(name, shape, dtype, role)])]
        self.specs += [(name + "_row_scales", [shape[0], (shape[1] + spec.group_size - 1) // spec.group_size], "f32", role)
                       for name, shape, _, role in step.specs if name in self.matrices and name in tables]

    def forward(self, *args):
        a = dict(zip([name for name, *_ in self.specs], args, strict=True))
        return self.inner(*(Quantized(self.spec, a[name], a[name + "_scales"], a.get(name + "_activation"),
                                      a.get(name + "_row_scales")) if name in self.matrices else a[name]
                            for name, *_ in self.inner.specs))


def is_matrix(shape, dtype, role):
    return role == "weight" and dtype == "f16" and len(shape) == 2


class QuantizedSource:
    """A model source with W4A8 matrices. These stay in f16: the matrices that `precision_exceptions` names, the weights
    of the experts, for which the machine has no integer kernel, and the matrices that select experts."""

    def __init__(self, source, quantization, precision_exceptions=None):
        if not isinstance(quantization, QuantizationSpec):
            raise ValueError("quantized model provider requires a validated descriptor")
        self.source, self.quantization = source, quantization
        self.precision_exceptions = exceptions = dict(precision_exceptions or {})
        layers = len(source.layer_types)
        matrices = {name for name, shape, dtype, role in source.stage_step(0, layers, 1, 1, 16, 1, True, False).specs
                    if is_matrix(shape, dtype, role)}
        if not set(exceptions) <= matrices or set(exceptions.values()) - {"f16"}:
            raise ValueError(f"invalid precision exceptions: {sorted(set(exceptions) - matrices) or exceptions}")
        semantics = json.dumps([quantization.to_json(), exceptions], sort_keys=True)
        self.signature = f"{source.signature}|quantized={sha256(semantics.encode()).hexdigest()}"

    def __getattr__(self, name):
        if name == "source":
            raise AttributeError(name)
        return getattr(self.source, name)

    def _quantized(self, step, exceptions):
        return QuantizedStep(step, self.quantization, set(exceptions) | {
            name for name, *_ in step.specs if re.sub(r"^l\d+_", "", name) in self.source.replicated_weights})

    def layer_step(self, layer_type, *shape):
        return self._quantized(self.source.layer_step(layer_type, *shape), {})

    def head_step(self, rows, vocab_argmax):
        return self._quantized(self.source.head_step(rows, vocab_argmax), stage_exceptions(self.precision_exceptions, 0, 0))

    def stage_step(self, first, end, *shape):
        return self._quantized(self.source.stage_step(first, end, *shape),
                               stage_exceptions(self.precision_exceptions, first, end))

    def repeats_layer(self, first, end):
        return self.source.repeats_layer(first, end) and not any(
            re.match(r"l\d+_", name) for name in stage_exceptions(self.precision_exceptions, first, end))
