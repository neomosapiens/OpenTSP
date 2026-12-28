"""ONNX graph import into the general StableHLO/tensor compilation path.

No model recognition or decoder-spine discovery is involved. Runtime shape
specialization precedes shape inference; model
and specialization identities remain separate from operator support.
"""
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import struct

import numpy as np

from tspc.frontend import B, fl, format_scalar, t


from tspc.onnx_contract import ATTRIBUTES as _ATTRIBUTES, EXTENSIONS, validate_operands

_TYPES = {1: 'f32', 10: 'f16', 3: 'i8', 6: 'i32', 7: 'i64', 9: 'i1'}


def _integer_power(base, exponent):
    """Preserve every exponent bit, including INT64_MIN, during folding."""
    x, n = np.broadcast_arrays(base.astype(np.float64), exponent)
    with np.errstate(all='ignore'):
        factor = np.where(n < 0, 1.0/x, x)
        unsigned = n.astype(np.uint64)
        remaining = np.where(n < 0, -unsigned, unsigned)
        result = np.ones_like(x)
        while remaining.any():
            result = np.where(remaining & 1, result*factor, result)
            factor = factor*factor
            remaining >>= 1
        return result.astype(base.dtype)


def _mlir_string(value):
    """Quote UTF-8 bytes using MLIR escapes, preserving external tensor names."""
    return '"' + ''.join(chr(byte) if 32 <= byte < 127 and byte not in (34, 92)
                         else f'\\{byte:02X}' for byte in value.encode('utf-8')) + '"'


@dataclass
class OnnxProgram:
    source: str
    weights: dict
    input_names: tuple
    output_names: tuple
    input_shapes: dict
    nodes: tuple
    identity: dict
    index_outputs: tuple = ()
    defaults: dict = field(default_factory=dict)

    def compile(self, tspc_opt, tspc_sched, ots_asm, *, work_dir, profile='ref', chip_budget=1,
                compilation_mode='auto', topology_path=None):
        if self.index_outputs:
            if compilation_mode not in ('auto', 'functional'):
                raise ValueError('bounded I64 result transport requires graph compilation')
            from tspc.graph import compile_tensor_graph
            return compile_tensor_graph(self.source, tspc_opt, tspc_sched, ots_asm, work_dir=work_dir,
                profile=profile, output_names=self.output_names, chip_budget=chip_budget,
                topology_path=topology_path, index_outputs=self.index_outputs)
        from tspc.tensor import compile_tensor_program
        return compile_tensor_program(self.source, tspc_opt, tspc_sched, ots_asm,
                                      work_dir=work_dir, profile=profile,
                                      output_names=self.output_names, chip_budget=chip_budget,
                                      compilation_mode=compilation_mode, topology_path=topology_path)


class _Emitter:
    def __init__(self, model):
        self.b = B()
        self.values = {}
        self.constants = {}
        self.weights = {}
        self.parameters = []
        self.functions = []
        # Logical types come from the source, independently of the physical SSA type.
        self.inferred = {v.name: v.type.tensor_type for v in (*model.graph.value_info, *model.graph.output)}
        self.bounded = set()

    def bind_results(self, node, value, attrs=None):
        """Check every result against source inference, including internal edges."""
        results = value if isinstance(value, tuple) else (value,)
        if len(node.output) != len(results) or not all(node.output):
            raise ValueError('result arity is not implemented')
        for slot, (name, result) in enumerate(zip(node.output, results)):
            inferred = self.inferred.get(name)
            shape, dtype = self.b.shape(self.b.ty(result))
            logical = _TYPES.get(inferred.elem_type) if inferred and inferred.elem_type else dtype
            if inferred and inferred.HasField('shape'):
                dims = inferred.shape.dim
                if len(dims) != len(shape) or any(d.HasField('dim_value') and d.dim_value != n
                                                  for d, n in zip(dims, shape)):
                    raise ValueError(f'result {name!r} shape {shape} differs from ONNX inference')
            if logical == 'i64' and dtype == 'i32':
                # Only a proven bounded source or a range-preserving transfer may
                # use this representation. Gather transfers the table's range,
                # independently of its index operand.
                selection = (node.op_type, slot) in (('ArgMax', 0), ('TopK', 1))
                if not selection and not self.preserves_range(node, attrs):
                    raise ValueError(f'unproven I64 representation for {name!r}')
                self.bounded.add(name)
            elif dtype != logical:
                raise ValueError(f'result {name!r} dtype {dtype} differs from ONNX {logical}')
            self.values[name] = result

    def preserves_range(self, node, attrs=None):
        if node.op_type in ('Concat', 'Where'):
            values = node.input[1:] if node.op_type == 'Where' else node.input
            # Every result is one unmodified element from a data operand.
            # Keep the predicate out of the proof. Never truncate a wide arm.
            return bool(values) and all(
                v in self.bounded or (v in self.constants and self.constants[v].dtype == np.int64
                    and np.all(self.constants[v] >= -2**31) and np.all(self.constants[v] < 2**31))
                for v in values)
        if node.op_type in ('ReduceSum', 'ReduceMean', 'ReduceMax', 'ReduceMin') and attrs is not None:
            if not attrs.get('noop_with_empty_axes', 0) or attrs.get('axes'):
                return False
            axes_slot = node.input[1] if len(node.input) > 1 else ''
            if axes_slot:
                if axes_slot in self.bounded:
                    return False
                axes_val = self.constants.get(axes_slot)
                if axes_val is None or axes_val.size != 0:
                    return False
            return bool(node.input) and node.input[0] in self.bounded
        return (node.op_type in ('Gather', 'Identity', 'Cast', 'Transpose', 'Reshape', 'Squeeze',
                                 'Unsqueeze', 'Flatten', 'Expand', 'Slice')
                and node.input[0] in self.bounded)

    def public_result(self, name):
        value = self.values[name]
        if self.b.shape(self.b.ty(value))[1] == 'i64' and name in self.constants:
            array = self.constants[name]
            if np.all((array >= -2**31) & (array < 2**31)):
                self.bounded.add(name)
                return self.literal(None, array.astype(np.int32))
        return value

    def parameter(self, name, shape, dtype, role, original):
        value = '%a' + str(len(self.parameters))
        ty = t(shape, dtype)
        self.parameters.append(f'{value}: {ty} {{opentsp.name = {_mlir_string(original)}, '
                               f'opentsp.role = "{role}"}}')
        self.b.types[value] = ty
        self.values[name] = value
        return value

    def literal(self, name, array):
        array = np.asarray(array)
        array = np.ascontiguousarray(array).reshape(array.shape)
        dtype = {np.dtype('float32'): 'f32', np.dtype('float16'): 'f16', np.dtype('int8'): 'i8',
                 np.dtype('int32'): 'i32', np.dtype('int64'): 'i64', np.dtype('bool'): 'i1'}.get(array.dtype)
        if dtype is None:
            raise ValueError(f'ONNX literal {name!r} has unsupported dtype {array.dtype}')
        ty = t(array.shape, dtype)
        if dtype == 'i1':
            if array.size == 0:
                value = self.b.emit(f'stablehlo.constant dense<"0x"> : {ty}', ty)
            else:
                def _fmt_bool(a):
                    if a.ndim == 0:
                        return 'true' if bool(a) else 'false'
                    return '[' + ', '.join(_fmt_bool(x) for x in a) + ']'
                value = self.b.emit(f'stablehlo.constant dense<{_fmt_bool(array)}> : {ty}', ty)
        else:
            data = array.tobytes()
            value = self.b.emit(f'stablehlo.constant dense<"0x{data.hex()}"> : {ty}', ty)
        if name is not None:
            self.values[name] = value
            self.constants[name] = array
        return value

    @staticmethod
    def axis(axis, rank, *, allow_end=False):
        maximum = rank if allow_end else rank-1
        if type(axis) is not int or not -rank <= axis <= maximum:
            raise ValueError(f'axis {axis!r} is outside rank {rank}')
        return axis+rank if axis < 0 else axis

    def shape(self, value):
        return self.b.shape(self.b.ty(value))[0]

    def broadcast(self, value, shape):
        old = self.shape(value)
        if old == list(shape):
            return value
        if len(old) > len(shape):
            raise ValueError('invalid ONNX broadcast rank')
        return self.b.bcast(value, shape, range(len(shape) - len(old), len(shape)))

    def binary(self, op, left, right):
        shape = np.broadcast_shapes(tuple(self.shape(left)), tuple(self.shape(right)))
        return self.b.ew(op, self.broadcast(left, shape), self.broadcast(right, shape))

    def transpose(self, value, permutation):
        shape, dtype = self.b.shape(self.b.ty(value))
        ty = t([shape[i] for i in permutation], dtype)
        return self.b.emit(f'stablehlo.transpose {value}, dims = [{", ".join(map(str, permutation))}] '
                           f': ({self.b.ty(value)}) -> {ty}', ty)

    def matmul(self, left, right):
        ls, rs = self.shape(left), self.shape(right)
        if not ls or not rs:
            raise ValueError('ONNX MatMul does not accept scalar operands')
        lv, rv = len(ls) == 1, len(rs) == 1
        if lv:
            left = self.b.reshape(left, [1, ls[0]])
        if rv:
            right = self.b.reshape(right, [rs[0], 1])
        ls, rs = self.shape(left), self.shape(right)
        if ls[-1] != rs[-2]:
            raise ValueError('ONNX MatMul contracting dimensions disagree')
        batch = list(np.broadcast_shapes(tuple(ls[:-2]), tuple(rs[:-2])))
        left = self.broadcast(left, batch + ls[-2:])
        right = self.broadcast(right, batch + rs[-2:])
        rank = len(batch)
        result = self.b.dot(left, right, batch + [ls[-2], rs[-1]],
                            [rank + 1], [rank], range(rank), range(rank))
        result_shape = batch + ([] if lv else [ls[-2]]) + ([] if rv else [rs[-1]])
        return self.b.reshape(result, result_shape) if lv or rv else result

    def reduce(self, value, axes, kind, keepdims, noop=False):
        shape = self.shape(value)
        if not axes and noop:
            return value
        axes = list(range(len(shape))) if not axes else [self.axis(a, len(shape)) for a in axes]
        if len(set(axes)) != len(axes):
            raise ValueError('ONNX reduction axes must be distinct')
        if not axes and not shape and kind == 'add' and self.b.shape(self.b.ty(value))[1] in ('f16', 'f32'):
            # Full rank-0 sum/mean (noop=0) seeds accumulation with +0.0 per
            # DeviceFold.cpp:445,454 and Reference/Reduction.cpp:139-140,174-184.
            return self.binary('add', value, self.b.scalar_as('0.0', value))
        widen_f16 = bool(axes) and kind == 'add' and self.b.shape(self.b.ty(value))[1] == 'f16'
        if widen_f16 and len(axes) == 1:
            # Keep the source-typed zero genuinely live as the converted initializer
            # for single-axis f16 sums (matches DeviceFold F32 accumulation and test_onnx_graphs.py:43-52).
            result = self.b.convert(value, 'f32')
            init_f32 = self.b.convert(self.b.const('0.0', 'f16'), 'f32')
            axis = axes[0]
            out = [d for i, d in enumerate(shape) if i != axis]
            typ = t(out, 'f32')
            result = self.b.emit(
                f'stablehlo.reduce({result} init: {init_f32}) applies stablehlo.add across dimensions = [{axis}] : '
                f'({self.b.ty(result)}, tensor<f32>) -> {typ}',
                typ,
            )
            if keepdims:
                result = self.b.reshape(result, [1 if i in axes else n for i, n in enumerate(shape)])
            return self.b.convert(result, 'f16')
        result = self.b.convert(value, 'f32') if widen_f16 else value
        for axis in sorted(axes, reverse=True):
            result = self.b.reduce(result, axis, kind)
        if keepdims:
            result = self.b.reshape(result, [1 if i in axes else n for i, n in enumerate(shape)])
        return self.b.convert(result, 'f16') if widen_f16 else result

    def integer_mean(self, data, axes, keep, count):
        """Accumulate quotient and remainder separately without I32 overflow."""
        b = self.b
        def split(value):
            divisor = b.scalar_as(str(count), value)
            quotient = b.ew('divide', value, divisor)
            return quotient, b.ew('subtract', value, b.ew('multiply', quotient, divisor))

        q, r = split(data)
        whole = self.reduce(q, axes, 'add', keep)
        # At most count-1 per residual. Reduce bounded groups, carrying
        # whole multiples of the denominator into the final sum at each level.
        width = (2**31-1)//(count-1)
        if count > width:
            shape = self.shape(data)
            order = [i for i in range(len(shape)) if i not in axes]+axes
            if order != list(range(len(shape))):
                r = self.transpose(r, order)
            outer = self.shape(whole)
            r = b.reshape(r, outer+[count])
            if width < 2:
                raise ValueError('integer mean extent exceeds supported device indexing')
            while self.shape(r)[-1] > width:
                chunks = []
                for start in range(0, self.shape(r)[-1], width):
                    part = b.slice(r, [0]*len(outer)+[start], outer+[min(start+width, self.shape(r)[-1])])
                    chunks.append(self.reduce(part, [len(outer)], 'add', True))
                target = t(outer+[len(chunks)], 'i32')
                joined = b.emit(f'stablehlo.concatenate {", ".join(chunks)}, dim = {len(outer)} : '
                                f'({", ".join(map(b.ty, chunks))}) -> {target}', target)
                extra, r = split(joined)
                whole = b.ew('add', whole, self.reduce(extra, [len(outer)], 'add', False))
            residual = self.reduce(r, [len(outer)], 'add', False)
        else:
            residual = self.reduce(r, axes, 'add', keep)
        extra, tail = split(residual)
        whole = b.ew('add', whole, extra)
        zero = b.scalar_as('0', whole)
        one = b.scalar_as('1', whole)
        def positive(value):
            ty = b.ty(value)
            pred = t(self.shape(value), 'i1')
            return b.emit(f'stablehlo.compare GT, {value}, {zero}, SIGNED : ({ty}, {ty}) -> {pred}', pred)
        # The remaining fraction has magnitude <1. Opposite signs require
        # one unit of correction for truncation toward zero.
        pos_tail = b.select(positive(tail), one, zero)
        neg_tail = b.select(positive(b.ew('negate', tail)), one, zero)
        below = b.select(positive(whole), b.ew('subtract', whole, neg_tail), whole)
        ty = b.ty(whole)
        pred = t(self.shape(whole), 'i1')
        negative = b.emit(f'stablehlo.compare LT, {whole}, {zero}, SIGNED : ({ty}, {ty}) -> {pred}', pred)
        return b.select(negative, b.ew('add', whole, pos_tail), below)

    def read_rows(self, table, indices):
        """Device row lookup; the plain decomposition retains ONNX valid-index semantics."""
        table_ty, index_ty = self.b.ty(table), self.b.ty(indices)
        shape, dtype = B.shape(table_ty)
        count = B.shape(index_ty)[0][0]
        if B.shape(index_ty)[1] != 'i32':
            raise ValueError('runtime Gather indices currently require i32 tensor data')
        if dtype not in ('f32', 'f16', 'i32'):
            raise ValueError('runtime Gather currently requires f16/f32/i32 table data')
        target = t([count, shape[1]], dtype)
        name = f'onnx_read_rows_{len(self.functions)}'
        d = B()
        d.types.update({'%table': table_ty, '%indices': index_ty})
        zero = d.scalar_as('0', '%indices')
        pred = d.emit(f'stablehlo.compare LT, %indices, {zero}, SIGNED : ({index_ty}, {index_ty}) -> '
                      f'{t([count], "i1")}', t([count], 'i1'))
        wrapped = d.ew('add', '%indices', d.scalar_as(str(shape[0]), '%indices'))
        normalized = d.emit(f'stablehlo.select {pred}, {wrapped}, %indices : {d.ty(pred)}, {index_ty}', index_ty)
        result = d.gather_rows('%table', normalized)
        self.functions.append(f'  func.func private @{name}(%table: {table_ty}, %indices: {index_ty}) '
            f'-> {target} {{\n'+'\n'.join(d.lines)+f'\n    return {result} : {target}\n  }}')
        return self.b.composite('opentsp.read_rows', name, [table, indices], [target])[0]

    def static_gather(self, table, indices, axis):
        shape = self.shape(table)
        if indices.dtype not in (np.dtype('int32'), np.dtype('int64')):
            raise ValueError('Gather indices require i32/i64')
        if np.any(indices < -shape[axis]) or np.any(indices >= shape[axis]):
            raise ValueError('Gather index out of bounds')
        indices = np.where(indices < 0, indices+shape[axis], indices)
        index_rank = indices.ndim
        iv = self.literal(None, indices.reshape(*indices.shape, 1))
        sizes = shape.copy()
        sizes[axis] = 1
        output = shape[:axis]+list(indices.shape)+shape[axis+1:]
        offsets = list(range(axis))+list(range(axis+index_rank, len(output)))
        dtype = self.b.shape(self.b.ty(table))[1]
        target = t(output, dtype)
        return self.b.emit(f'"stablehlo.gather"({table}, {iv}) {{dimension_numbers = '
            f'#stablehlo.gather<offset_dims = {offsets}, collapsed_slice_dims = [{axis}], '
            f'start_index_map = [{axis}], index_vector_dim = {index_rank}>, '
            f'slice_sizes = array<i64: {", ".join(map(str, sizes))}>, indices_are_sorted = false}} : '
            f'({self.b.ty(table)}, {self.b.ty(iv)}) -> {target}', target)

    def runtime_gather(self, table, indices, axis):
        shape = self.shape(table)
        index_shape = self.shape(indices)
        # Put the selected dimension first; all remaining dimensions form a row.
        permutation = [axis]+[i for i in range(len(shape)) if i != axis]
        table = self.transpose(table, permutation) if axis else table
        remainder = shape[:axis]+shape[axis+1:]
        table = self.b.reshape(table, [shape[axis], int(np.prod(remainder, dtype=np.int64))])
        indices = self.b.reshape(indices, [int(np.prod(index_shape, dtype=np.int64))])
        result = self.read_rows(table, indices)
        result = self.b.reshape(result, index_shape+remainder)
        # Canonical lookup produces indices, prefix, suffix. ONNX places the
        # index dimensions between the unselected prefix and suffix.
        ni = len(index_shape)
        order = list(range(ni, ni+axis))+list(range(ni))+list(range(ni+axis, ni+len(remainder)))
        return self.transpose(result, order) if order != list(range(len(order))) else result

    @staticmethod
    def window_geometry(spatial, kernel, attrs):
        rank = len(spatial)
        strides = list(attrs.get('strides', [1]*rank))
        dilation = list(attrs.get('dilations', [1]*rank))
        pads = list(attrs.get('pads', [0]*(2*rank)))
        if (len(kernel) != rank or len(strides) != rank or len(dilation) != rank or len(pads) != 2*rank or
                any(type(n) is not int or n < 1 for n in [*kernel, *strides, *dilation])):
            raise ValueError('invalid static window geometry')
        auto = attrs.get('auto_pad', b'NOTSET')
        auto = auto.decode() if isinstance(auto, bytes) else auto
        if auto not in ('NOTSET', 'VALID', 'SAME_UPPER', 'SAME_LOWER'):
            raise ValueError('unsupported auto_pad policy')
        if auto != 'NOTSET' and 'pads' in attrs:
            raise ValueError('auto_pad and explicit pads are mutually exclusive')
        result, nominal = [], pads.copy()
        for d, (n, k, step, dilate) in enumerate(zip(spatial, kernel, strides, dilation)):
            effective = (k-1)*dilate+1
            if auto.startswith('SAME_'):
                count = (n+step-1)//step
                total = max(0, (count-1)*step+effective-n)
                pads[d] = (total+int(auto == 'SAME_LOWER'))//2
                pads[d+rank] = total-pads[d]
            elif auto == 'VALID':
                pads[d] = pads[d+rank] = 0
            nominal[d], nominal[d+rank] = pads[d], pads[d+rank]
            extent = n+pads[d]+pads[d+rank]-effective
            count = (extent+step-1)//step+1 if attrs.get('ceil_mode', 0) else extent//step+1
            if attrs.get('ceil_mode', 0) and (count-1)*step >= n+pads[d]:
                count -= 1
            if count <= 0:
                raise ValueError('window produces an empty tensor; empty tensor ABI is not implemented')
            # A ceil window can extend beyond the explicit high padding.
            pads[d+rank] = max(pads[d+rank], (count-1)*step+effective-n-pads[d])
            result.append(count)
        return strides, dilation, pads, result, nominal

    def window_reduce(self, value, kernel, strides, dilation, pads, output, kind):
        rank = len(kernel)
        initial = self.b.const('0xFF800000' if kind == 'maximum' else '0.0')
        target = t(output, 'f32')
        padding = [[0, 0], [0, 0]]+[[pads[d], pads[d+rank]] for d in range(rank)]
        return self.b.emit(f'"stablehlo.reduce_window"({value}, {initial}) ({{\n'
            '      ^bb0(%a: tensor<f32>, %b: tensor<f32>):\n'
            f'        %r = stablehlo.{kind} %a, %b : tensor<f32>\n'
            '        stablehlo.return %r : tensor<f32>\n'
            f'    }}) {{window_dimensions = array<i64: {", ".join(map(str, [1, 1]+kernel))}>, '
            f'window_strides = array<i64: {", ".join(map(str, [1, 1]+strides))}>, '
            f'window_dilations = array<i64: {", ".join(map(str, [1, 1]+dilation))}>, '
            f'padding = dense<{padding}> : tensor<{rank+2}x2xi64>}} : '
            f'({self.b.ty(value)}, tensor<f32>) -> {target}', target)

    def window(self, op, args, attrs):
        shape, dtype = B.shape(self.b.ty(args[0]))
        if dtype != 'f32' or not 3 <= len(shape) <= 5:
            raise ValueError('native windows currently require f32 with one to three spatial dimensions')
        rank = len(shape)-2
        if op == 'Conv':
            weights, wdtype = B.shape(self.b.ty(args[1]))
            if wdtype != dtype or len(weights) != len(shape):
                raise ValueError('convolution source and kernel types disagree')
            kernel = weights[2:]
            if list(attrs.get('kernel_shape', kernel)) != kernel:
                raise ValueError('kernel_shape disagrees with weight tensor')
            groups = attrs.get('group', 1)
            if groups <= 0 or shape[1] != groups*weights[1] or weights[0] % groups:
                raise ValueError('convolution group geometry disagrees with input and kernel')
            strides, dilation, pads, spatial, nominal = self.window_geometry(shape[2:], kernel, attrs)
            output = [shape[0], weights[0], *spatial]
            dims = ', '.join(map(str, range(rank)))
            target = t(output, dtype)
            padding = [[pads[d], pads[d+rank]] for d in range(rank)]
            result = self.b.emit(f'stablehlo.convolution({args[0]}, {args[1]}) '
                f'dim_numbers = [b, f, {dims}]x[o, i, {dims}]->[b, f, {dims}], '
                f'window = {{stride = {strides}, pad = {padding}, rhs_dilate = {dilation}}} '
                f'{{feature_group_count = {groups} : i64, batch_group_count = 1 : i64}} : '
                f'({self.b.ty(args[0])}, {self.b.ty(args[1])}) -> {target}', target)
            if len(args) == 3:
                bias = self.b.reshape(args[2], [1, weights[0]]+[1]*rank)
                result = self.binary('add', result, bias)
            return result
        kernel = list(attrs['kernel_shape'])
        strides, dilation, pads, spatial, nominal = self.window_geometry(shape[2:], kernel, attrs)
        output = shape[:2]+spatial
        result = self.window_reduce(args[0], kernel, strides, dilation, pads, output,
                                    'maximum' if op == 'MaxPool' else 'add')
        if op == 'AveragePool':
            if attrs.get('count_include_pad', 0) and nominal == pads:
                denominator = self.b.scalar_as(fl(np.prod(kernel)), result)
            elif attrs.get('count_include_pad', 0):
                # Explicit padding counts; the extra extent needed only for a
                # ceil window does not. Count over the explicitly padded domain.
                counted = shape[:2]+[n+nominal[d]+nominal[d+rank] for d, n in enumerate(shape[2:])]
                ones = self.b.bcast(self.b.const('1.0'), counted, [])
                extra = [0]*rank+[pads[d+rank]-nominal[d+rank] for d in range(rank)]
                denominator = self.window_reduce(ones, kernel, strides, dilation, extra, output, 'add')
            else:
                ones = self.b.scalar_as('1.0', args[0])
                denominator = self.window_reduce(ones, kernel, strides, dilation, pads, output, 'add')
            result = self.binary('divide', result, denominator)
        return result

    def emit_node(self, node, attrs, version):
        from onnx import numpy_helper
        op = node.op_type
        args = [self.values[name] for name in node.input if name]
        if op in ('Concat', 'Where') and self.preserves_range(node):
            for i, name in enumerate(node.input):
                if name in self.constants and (op != 'Where' or i != 0):
                    args[i] = self.literal(None, self.constants[name].astype(np.int32))
        binary = {'Add': 'add', 'Sub': 'subtract', 'Mul': 'multiply', 'Div': 'divide'}
        unary = {'Neg': 'negate', 'Abs': 'abs', 'Exp': 'exponential', 'Log': 'log', 'Sqrt': 'sqrt', 'Tanh': 'tanh'}
        if op == 'Cast':
            dtype = _TYPES.get(attrs['to'])
            if dtype == 'i64' and node.input[0] in self.bounded:
                return args[0]
            if dtype is None:
                raise ValueError('Cast target type is not implemented')
            return self.b.convert(args[0], dtype)
        if op == 'CastLike':
            dtype = B.shape(self.b.ty(args[1]))[1]
            if node.input[0] in self.constants:
                storage = {'f32': np.float32, 'f16': np.float16, 'i32': np.int32,
                           'i64': np.int64, 'i8': np.int8, 'i1': np.bool_}[dtype]
                return self.literal(node.output[0], self.constants[node.input[0]].astype(storage))
            return self.b.convert(args[0], dtype)
        if op == 'Reciprocal':
            return self.binary('divide', self.b.scalar_as('1.0', args[0]), args[0])
        if op == 'Size':
            return self.literal(node.output[0], np.array(np.prod(self.shape(args[0]), dtype=np.int64), np.int64))
        if op in ('ConstantOfShape', 'Range', 'Ceil'):
            raise ValueError(f'{op} currently requires compile-time metadata inputs')
        if op == 'Pow':
            exponent = self.constants.get(node.input[1])
            if exponent is None or not exponent.size or not np.isfinite(exponent).all() or not np.all(exponent == exponent.flat[0]):
                raise ValueError('Pow currently requires a uniform compile-time exponent')
            value = exponent.flat[0].item()
            if isinstance(value, float) and not value.is_integer():
                raise ValueError('Pow currently requires an integer-valued compile-time exponent')
            shape = np.broadcast_shapes(tuple(self.shape(args[0])), tuple(exponent.shape))
            base = self.broadcast(args[0], shape)
            dtype = B.shape(self.b.ty(base))[1]
            # Pow is one source operation: synthesized multiplies must not
            # introduce additional half-precision source rounding boundaries.
            if dtype == 'f16':
                base = self.b.convert(base, 'f32')
            result = self.b.scalar_as('1.0' if dtype.startswith('f') else '1', base)
            if value < 0 and dtype.startswith('f'):
                # Powering first may overflow, erasing a representable reciprocal.
                # Dynamic F32 division uses two reciprocal-root products.
                # One residual correction restores exact dyadic reciprocals.
                # Keep the original for zero, infinity, NaN or overflow.
                inverse = self.binary('divide', result, base)
                residual = self.binary('subtract', result, self.binary('multiply', base, inverse))
                corrected = self.binary('add', inverse, self.binary('multiply', inverse, residual))
                from tspc._onnx_decompose import _compare
                finite = _compare(self.b, 'LT', self.b.ew('abs', residual), result)
                base = self.b.select(finite, corrected, inverse)
            power = abs(int(value))
            while power:
                if power & 1: result = self.binary('multiply', result, base)
                power >>= 1
                if power: base = self.binary('multiply', base, base)
            if value < 0 and not dtype.startswith('f'):
                result = self.binary('divide', self.b.scalar_as('1.0' if dtype.startswith('f') else '1', result), result)
            return self.b.convert(result, dtype) if dtype == 'f16' else result
        if op == 'Expand':
            target = self.constants[node.input[1]].reshape(-1).tolist()
            if any(n < 0 for n in target):
                raise ValueError('Expand requires non-negative static output dimensions')
            shape = np.broadcast_shapes(tuple(self.shape(args[0])), tuple(target))
            return self.broadcast(args[0], shape)
        if op == 'Slice':
            shape, dtype = B.shape(self.b.ty(args[0]))
            def metadata(index, name, default=None):
                return (self.constants[node.input[index]].reshape(-1).tolist()
                        if len(node.input) > index and node.input[index] else attrs.get(name, default))
            starts, ends = metadata(1, 'starts'), metadata(2, 'ends')
            axes = metadata(3, 'axes', list(range(len(starts))))
            steps = metadata(4, 'steps', [1]*len(starts))
            if not len(starts) == len(ends) == len(axes) == len(steps):
                raise ValueError('Slice index metadata lengths disagree')
            axes = [self.axis(axis, len(shape)) for axis in axes]
            if len(set(axes)) != len(axes):
                raise ValueError('Slice axes must be distinct')
            begin, limit, stride, out, reverse = [0]*len(shape), shape.copy(), [1]*len(shape), shape.copy(), []
            for axis, start, end, step in zip(axes, starts, ends, steps):
                if step == 0:
                    raise ValueError('Slice step cannot be zero')
                first, stop, step = slice(start, end, step).indices(shape[axis])
                count = len(range(first, stop, step))
                if count == 0:
                    raise ValueError('empty Slice result requires the empty tensor ABI')
                if step < 0:
                    reverse.append(axis)
                    first, step = shape[axis]-1-first, -step
                begin[axis], stride[axis], out[axis] = first, step, count
                limit[axis] = first+(count-1)*step+1
            value = args[0]
            if reverse:
                value = self.b.emit(f'stablehlo.reverse {value}, dims = {reverse} : {self.b.ty(value)}', self.b.ty(value))
            target = t(out, dtype)
            array = lambda xs: 'array<i64: '+', '.join(map(str, xs))+'>'
            return self.b.emit(f'"stablehlo.slice"({value}) {{start_indices = {array(begin)}, '
                f'limit_indices = {array(limit)}, strides = {array(stride)}}} : ({self.b.ty(value)}) -> {target}', target)
        if op == 'Pad':
            shape, dtype = B.shape(self.b.ty(args[0]))
            mode = attrs.get('mode', b'constant')
            mode = mode.decode() if isinstance(mode, bytes) else mode
            if mode != 'constant':
                raise ValueError('nonconstant Pad modes need a device indexing lowering')
            pads = (self.constants[node.input[1]].reshape(-1).tolist() if len(node.input) > 1 else list(attrs['pads']))
            axes = (self.constants[node.input[3]].reshape(-1).tolist() if len(node.input) > 3 and node.input[3]
                    else list(range(len(shape))))
            axes = [self.axis(axis, len(shape)) for axis in axes]
            if len(set(axes)) != len(axes) or len(pads) != 2*len(axes):
                raise ValueError('Pad axes and padding metadata disagree')
            low, high = [0]*len(shape), [0]*len(shape)
            for index, axis in enumerate(axes):
                low[axis], high[axis] = pads[index], pads[index+len(axes)]
            target_shape = [n+l+h for n, l, h in zip(shape, low, high)]
            if any(n < 0 for n in target_shape):
                raise ValueError('Pad requires non-negative static output dimensions')
            if len(node.input) > 2 and node.input[2]:
                fill = self.values[node.input[2]]
            else:
                value = attrs.get('value', 0)
                if dtype == 'f32':
                    fill = self.b.const('0x' + struct.pack('>f', float(value)).hex().upper(), dtype)
                elif dtype == 'f16':
                    fill = self.b.const('0x' + np.asarray(value, dtype='>f2').tobytes().hex().upper(), dtype)
                else:
                    fill = self.b.const(format_scalar(value, dtype), dtype)
            array = lambda xs: 'array<i64: '+', '.join(map(str, xs))+'>'
            target = t(target_shape, dtype)
            return self.b.emit(f'"stablehlo.pad"({args[0]}, {fill}) {{edge_padding_low = {array(low)}, '
                f'edge_padding_high = {array(high)}, interior_padding = {array([0]*len(shape))}}} : '
                f'({self.b.ty(args[0])}, {self.b.ty(fill)}) -> {target}', target)
        if op in ('Conv', 'MaxPool', 'AveragePool'):
            return self.window(op, args, attrs)
        if op in ('Equal', 'Less', 'LessOrEqual', 'Greater', 'GreaterOrEqual'):
            shape = np.broadcast_shapes(tuple(self.shape(args[0])), tuple(self.shape(args[1])))
            left, right = (self.broadcast(arg, shape) for arg in args)
            direction = {'Equal': 'EQ', 'Less': 'LT', 'LessOrEqual': 'LE', 'Greater': 'GT', 'GreaterOrEqual': 'GE'}[op]
            domain = 'FLOAT' if B.shape(self.b.ty(left))[1].startswith('f') else 'SIGNED'
            target = t(shape, 'i1')
            return self.b.emit(f'stablehlo.compare {direction}, {left}, {right}, {domain} : '
                f'({self.b.ty(left)}, {self.b.ty(right)}) -> {target}', target)
        if op == 'Where':
            shape = np.broadcast_shapes(*(tuple(self.shape(arg)) for arg in args))
            return self.b.select(*(self.broadcast(arg, shape) for arg in args))
        if op == 'Identity':
            return args[0]
        if op == 'Gather':
            shape = self.shape(args[0])
            axis = self.axis(attrs.get('axis', 0), len(shape))
            if node.input[1] not in self.constants:
                return self.runtime_gather(args[0], args[1], axis)
            indices = self.constants[node.input[1]]
            return self.static_gather(args[0], indices, axis)
        if op in binary:
            return self.binary(binary[op], *args)
        if op in unary:
            return self.b.ew(unary[op], args[0])
        if op == 'Sigmoid':
            return self.b.ew('logistic', args[0])
        if op == 'Relu':
            dtype = B.shape(self.b.ty(args[0]))[1]
            return self.binary('maximum', args[0], self.b.scalar_as('0.0' if dtype.startswith('f') else '0', args[0]))
        if op in ('Sum', 'Max', 'Min'):
            result = args[0]
            for value in args[1:]:
                result = self.binary({'Sum': 'add', 'Max': 'maximum', 'Min': 'minimum'}[op], result, value)
            return result
        if op == 'MatMul':
            return self.matmul(*args)
        if op == 'Gemm':
            left = self.transpose(args[0], [1, 0]) if attrs.get('transA', 0) else args[0]
            right = self.transpose(args[1], [1, 0]) if attrs.get('transB', 0) else args[1]
            result = self.matmul(left, right)
            result = self.binary('multiply', result, self.b.scalar_as(fl(attrs.get('alpha', 1)), result))
            if len(args) > 2:
                bias = self.binary('multiply', args[2], self.b.scalar_as(fl(attrs.get('beta', 1)), args[2]))
                result = self.binary('add', result, bias)
            return result
        if op.startswith('Reduce'):
            axes = (self.constants[node.input[1]].reshape(-1).tolist() if len(node.input) > 1 and node.input[1]
                    else attrs.get('axes', []))
            kind = {'ReduceSum': 'add', 'ReduceMean': 'add', 'ReduceMax': 'maximum', 'ReduceMin': 'minimum'}[op]
            keep = attrs.get('keepdims', 1)
            if not axes and attrs.get('noop_with_empty_axes', 0):
                return args[0]
            if op != 'ReduceMean':
                return self.reduce(args[0], axes, kind, keep)
            shape, dtype = B.shape(self.b.ty(args[0]))
            dims = [self.axis(a, len(shape)) for a in axes] if axes else list(range(len(shape)))
            count = int(np.prod([shape[i] for i in dims], dtype=np.int64))
            if count == 0:
                out_shape = ([1 if i in dims else n for i, n in enumerate(shape)] if keep
                             else [n for i, n in enumerate(shape) if i not in dims])
                if int(np.prod(out_shape, dtype=np.int64)) == 0:
                    np_dtype = {'f32': np.float32, 'f16': np.float16, 'i8': np.int8,
                                'i32': np.int32, 'i64': np.int64, 'i1': np.bool_}[dtype]
                    return self.literal(None, np.empty(out_shape, dtype=np_dtype))
                if dtype.startswith('i'):
                    raise ValueError('ReduceMean on an empty integer axis is undefined')
                data = self.b.convert(args[0], 'f32') if dtype == 'f16' else args[0]
                result = self.reduce(data, axes, kind, keep)
                result = self.binary('divide', result, self.b.scalar_as('0.0', result))
                return self.b.convert(result, 'f16') if dtype == 'f16' else result
            if dtype == 'i32' and count > 1:
                return self.integer_mean(args[0], dims, keep, count)
            data = self.b.convert(args[0], 'f32') if dtype == 'f16' else args[0]
            result = self.reduce(data, axes, kind, keep)
            if dtype.startswith('i'):
                return self.binary('divide', result, self.b.scalar_as(str(count), result))
            result = self.binary('divide', result, self.b.scalar_as(fl(count, 'f32'), result))
            return self.b.convert(result, 'f16') if dtype == 'f16' else result
        if op == 'Softmax':
            value = args[0]
            original = self.shape(value)
            axis = attrs.get('axis', -1 if version >= 13 else 1)
            axis = self.axis(axis, len(original))
            if version < 13:
                value = self.b.reshape(value, [int(np.prod(original[:axis])), int(np.prod(original[axis:]))])
                axis = 1
            maximum = self.reduce(value, [axis], 'maximum', True)
            exponential = self.b.ew('exponential', self.binary('subtract', value, maximum))
            total = self.reduce(exponential, [axis], 'add', True)
            result = self.binary('divide', exponential, total)
            return self.b.reshape(result, original)
        if op == 'Transpose':
            return self.transpose(args[0], attrs.get('perm', list(reversed(range(len(self.shape(args[0])))))))
        if op in ('Reshape', 'Flatten', 'Squeeze', 'Unsqueeze'):
            shape = self.shape(args[0])
            if op == 'Flatten':
                axis = attrs.get('axis', 1)
                axis = self.axis(axis, len(shape), allow_end=True)
                target = [int(np.prod(shape[:axis])), int(np.prod(shape[axis:]))]
            elif op == 'Reshape':
                target = self.constants[node.input[1]].reshape(-1).tolist()
                target = [shape[i] if d == 0 and not attrs.get('allowzero', 0) else d for i, d in enumerate(target)]
                if -1 in target:
                    known = -int(np.prod(target, dtype=np.int64))
                    target[target.index(-1)] = int(np.prod(shape, dtype=np.int64)) // known
            else:
                axes = (self.constants[node.input[1]].reshape(-1).tolist() if len(node.input) > 1 and node.input[1]
                        else attrs.get('axes', []))
                if op == 'Squeeze':
                    axes = [self.axis(a, len(shape)) for a in axes] if axes else [i for i, d in enumerate(shape) if d == 1]
                    if any(shape[i] != 1 for i in axes):
                        raise ValueError('ONNX Squeeze axis has extent other than one')
                    target = [d for i, d in enumerate(shape) if i not in axes]
                else:
                    rank = len(shape) + len(axes)
                    axes = [self.axis(a, rank) for a in axes]
                    if len(set(axes)) != len(axes):
                        raise ValueError('Unsqueeze axes must be distinct')
                    iterator = iter(shape)
                    target = [1 if i in axes else next(iterator) for i in range(rank)]
            return self.b.reshape(args[0], target)
        if op == 'Concat':
            shape = self.shape(args[0]).copy()
            axis = self.axis(attrs['axis'], len(shape))
            shape[axis] = sum(self.shape(arg)[axis] for arg in args)
            dtype = self.b.shape(self.b.ty(args[0]))[1]
            target = t(shape, dtype)
            return self.b.emit(f'stablehlo.concatenate {", ".join(args)}, dim = {axis} : '
                               f'({", ".join(self.b.ty(arg) for arg in args)}) -> {target}', target)
        if op == 'Shape':
            shape = self.shape(args[0])
            return self.literal(node.output[0], np.asarray(shape[attrs.get('start', 0):attrs.get('end', len(shape))], np.int64))
        if op == 'Constant':
            if 'value' in attrs:
                array = numpy_helper.to_array(attrs['value'])
            else:
                key = next(k for k in ('value_float', 'value_floats', 'value_int', 'value_ints') if k in attrs)
                array = np.asarray(attrs[key], np.float32 if 'float' in key else np.int64)
            return self.literal(node.output[0], array)
        raise ValueError(f'no ONNX lowering for {op}')


def _fold(node, attrs, versions, constants):
    """Evaluate every known result before choosing a runtime lowering."""
    from onnx.reference import ReferenceEvaluator
    feeds = {name: constants[name] for name in node.input if name}
    # A source transcendental is one rounding boundary. Some host
    # NumPy half fast paths return a different half result; fold in
    # a wide arithmetic domain and round only the source result.
    half_math = (node.op_type in ('Exp', 'Log', 'Tanh', 'Sigmoid', 'Sqrt', 'Reciprocal', 'Pow')
                 and feeds[node.input[0]].dtype == np.float16)
    if half_math:
        feeds = {name: value.astype(np.float64) if value.dtype == np.float16 else value
                 for name, value in feeds.items()}
    if node.op_type in ('ReduceSum', 'ReduceMean', 'ReduceMax', 'ReduceMin'):
        data = feeds[node.input[0]]
        raw_axes = (feeds[node.input[1]] if len(node.input) > 1 and node.input[1]
                    else attrs.get('axes', ()))
        axes = tuple(int(a) for a in np.asarray(raw_axes).reshape(-1).tolist())
        if not axes and attrs.get('noop_with_empty_axes', 0):
            return [data.copy()]
        if node.op_type == 'ReduceMean' and data.dtype in (np.float16, np.int32, np.int64):
            norm_axes = tuple(_Emitter.axis(a, data.ndim) for a in axes) if axes else None
            if norm_axes is not None and len(set(norm_axes)) != len(norm_axes):
                raise ValueError('ONNX reduction axes must be distinct')
            keep = bool(attrs.get('keepdims', 1))
            dims = list(range(data.ndim)) if norm_axes is None else list(norm_axes)
            count = int(np.prod([data.shape[i] for i in dims], dtype=np.int64))
            if count == 0 and data.dtype.kind == 'i':
                out_shape = ([1 if i in dims else n for i, n in enumerate(data.shape)] if keep
                             else [n for i, n in enumerate(data.shape) if i not in dims])
                if int(np.prod(out_shape, dtype=np.int64)) == 0:
                    return [np.empty(out_shape, dtype=data.dtype)]
                raise ValueError('ReduceMean on an empty integer axis is undefined')
            if data.dtype == np.int64:
                # Mirror DeviceFold.cpp:166-207 & test_operator_types.py:222-262:
                # wrap sum at signed 64-bit, then truncate rational quotient toward zero via exact int math.
                summed = np.asarray(data.sum(axis=norm_axes, keepdims=keep, dtype=np.int64), dtype=np.int64)
                flat = [int(v) for v in summed.reshape(-1)]
                quot = [-(abs(v) // count) if v < 0 else (v // count) for v in flat]
                return [np.asarray(quot, dtype=np.int64).reshape(summed.shape)]
            # Match the widened reduction policy for fixed inputs.
            mean = data.mean(axis=norm_axes, keepdims=keep,
                             dtype=np.float32 if data.dtype == np.float16 else np.float64)
            return [mean.astype(data.dtype)]
        if node.op_type == 'ReduceSum' and data.dtype == np.float16:
            norm_axes = tuple(_Emitter.axis(a, data.ndim) for a in axes) if axes else None
            if norm_axes is not None and len(set(norm_axes)) != len(norm_axes):
                raise ValueError('ONNX reduction axes must be distinct')
            total = data.sum(axis=norm_axes, keepdims=bool(attrs.get('keepdims', 1)),
                             dtype=np.float32)
            return [total.astype(np.float16)]
    if node.op_type == 'Softmax':
        # onnx.reference.ReferenceEvaluator ignores `opsets` for NodeProto and
        # op_softmax.py drops pre-13 2-D flattening (and uses `axis or self.axis`).
        data = feeds[node.input[0]]
        version = versions.get(node.domain, versions.get('ai.onnx', versions.get('')))
        axis = _Emitter.axis(attrs.get('axis', -1 if version >= 13 else 1), data.ndim)
        if data.size == 0:
            return [data.copy()]
        if version < 13:
            work = data.reshape((int(np.prod(data.shape[:axis], dtype=np.int64)),
                                 int(np.prod(data.shape[axis:], dtype=np.int64))))
            norm_axis = 1
        else:
            work = data
            norm_axis = axis
        # Mirror DeviceProbability.cpp:115-161 & Reference/Reduction.cpp:66-82:
        # round peak/diff/exp/total to source dtype, accumulating exp sum in f32 for f16.
        peak = np.max(work, axis=norm_axis, keepdims=True)
        shifted = (work - peak).astype(data.dtype)
        exp_val = np.exp(shifted.astype(np.float32) if data.dtype == np.float16 else shifted).astype(data.dtype)
        total = np.sum(
            exp_val,
            axis=norm_axis,
            keepdims=True,
            dtype=np.float32 if data.dtype == np.float16 else data.dtype,
        ).astype(data.dtype)
        out = (exp_val / total).astype(data.dtype)
        return [out.reshape(data.shape)]
    if node.op_type == 'Pow' and feeds[node.input[1]].dtype.kind == 'i':
        base, exponent = (feeds[name] for name in node.input)
        # Keep all exponent bits for (-1)**odd, including > 2**53.
        if base.dtype.kind == 'f':
            result = [_integer_power(base, exponent)]
        else:
            result = [np.power(base, exponent).astype(base.dtype)]
    else:
        result = ReferenceEvaluator(node, opsets=versions).run(None, feeds)
    if half_math:
        result = [value.astype(np.float16) for value in result]
    return result


def import_onnx(model, *, input_shapes=None):
    """Import a valid ONNX graph independently of model family; specialize input shapes."""
    import onnx
    from onnx import helper, numpy_helper, inliner
    original = onnx.load(str(model), load_external_data=True) if isinstance(model, (str, Path)) else deepcopy(model)
    identity = sha256(original.SerializeToString(deterministic=True)).hexdigest()
    model = inliner.inline_local_functions(original)
    from tspc._onnx_functions import expand_schema_functions
    model, schema_functions = expand_schema_functions(model, _ATTRIBUTES)
    versions = {item.domain: item.version for item in model.opset_import}

    def _opset_for(domain):
        if domain in versions:
            return versions[domain]
        if domain == '':
            return versions.get('ai.onnx')
        return None

    for node in model.graph.node:
        version = _opset_for(node.domain)
        if node.domain not in ('', 'ai.onnx') or node.op_type not in _ATTRIBUTES:
            raise ValueError(f'unsupported ONNX node {node.name!r}: {node.domain or "ai.onnx"} '
                             f'{node.op_type} opset {version}')
        attributes = {a.name for a in node.attribute}
        if not attributes <= _ATTRIBUTES[node.op_type]:
            raise ValueError(f'unsupported ONNX attributes on {node.op_type}: {sorted(attributes - _ATTRIBUTES[node.op_type])}')
    from tspc._shapes import bind_dimensions
    bind_dimensions(model, input_shapes)
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    emitter = _Emitter(model)
    initializers = {value.name: value for value in model.graph.initializer}
    inputs, shapes, defaults = [], {}, {}
    for value in model.graph.input:
        init = initializers.pop(value.name, None)
        dims = value.type.tensor_type.shape.dim
        if any(not d.HasField('dim_value') for d in dims):
            raise ValueError(f'ONNX input {value.name!r} requires input_shapes specialization')
        shape = tuple(d.dim_value for d in dims)
        elem_type = value.type.tensor_type.elem_type
        dtype = _TYPES.get(elem_type)
        if dtype is None:
            raise ValueError(f'unsupported ONNX input dtype for {value.name!r}')
        if init is not None:
            # Legacy ONNX permits overriding initializers. Preserve the graph
            # input as a runtime port and carry its owned default bytes separately.
            if init.data_type != elem_type:
                raise ValueError(f'ONNX default initializer {value.name!r} dtype disagrees with graph input')
            if tuple(init.dims) != shape:
                raise ValueError(f'ONNX default initializer {value.name!r} shape disagrees with graph input')
            raw_default = numpy_helper.to_array(init)
            if raw_default.dtype.kind in ('U', 'S', 'O'):
                raise ValueError(f'unsupported ONNX default initializer dtype for {value.name!r}')
            expected_np = np.dtype(helper.tensor_dtype_to_np_dtype(elem_type))
            owned = np.array(raw_default, dtype=expected_np, copy=True, order='C')
            if owned.shape != shape:
                raise ValueError(f'ONNX default initializer {value.name!r} shape disagrees with graph input')
            owned.flags.writeable = False
            defaults[value.name] = owned
        emitter.parameter(value.name, shape, dtype, 'runtime', value.name)
        inputs.append(value.name)
        shapes[value.name] = shape
    for index, (name, value) in enumerate(initializers.items()):
        array = numpy_helper.to_array(value)
        if np.issubdtype(array.dtype, np.floating) and array.ndim:
            external = 'initializer_' + str(index)
            while external in shapes or external in emitter.weights:
                external += '_'
            # Immutability is a source property, independent of resident storage.
            emitter.constants[name] = array
            emitter.weights[external] = np.ascontiguousarray(array)
            emitter.parameter(name, array.shape, _TYPES[value.data_type], 'weight', external)
        else:
            emitter.literal(name, array)
    nodes = []
    for node in model.graph.node:
        # Preserve interior slots. ONNX permits trailing optional slots to be
        # either absent or explicitly empty, including unused pool indices.
        while node.output and not node.output[-1]:
            node.output.pop()
        while node.input and not node.input[-1]:
            node.input.pop()
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        version = _opset_for(node.domain)
        try:
            # Shape computation is an ordinary ONNX DAG too. Propagate
            # compile-time values across its operators rather than requiring
            # axes/shapes to appear as direct initializer nodes.
            validate_operands(node, emitter.constants, version)
            if any(name in emitter.bounded for name in node.input) and not (
                    emitter.preserves_range(node, attrs) or node.op_type in ('Gather', 'Shape', 'Size')):
                raise ValueError('bounded I64 indices require an explicit cast before arithmetic')
            if node.input and all(not name or name in emitter.constants for name in node.input):
                result = _fold(node, attrs, versions, emitter.constants)
                value = tuple(emitter.literal(name, array)
                              for name, array in zip(node.output, result, strict=True))
            elif node.op_type in EXTENSIONS:
                from tspc._onnx_decompose import decompose
                value = decompose(emitter, node, attrs)
            else:
                value = emitter.emit_node(node, attrs, version)
            emitter.bind_results(node, value, attrs)
        except (KeyError, IndexError, StopIteration, ValueError) as error:
            raise ValueError(f'ONNX node {node.name or node.op_type!r} ({node.op_type}, opset {version}): {error}') from error
        nodes.append({'op_type': node.op_type, 'domain': node.domain, 'opset': version, 'name': node.name})
    output_names = tuple(value.name for value in model.graph.output)
    results = [emitter.public_result(name) for name in output_names]
    result_types = ', '.join(emitter.b.ty(value) for value in results)
    source = ('module {\n'+'\n'.join(emitter.functions)+'\n  func.func @main(' + ', '.join(emitter.parameters) + ') -> (' + result_types + ') {\n'
              + '\n'.join(emitter.b.lines) + '\n    return ' + ', '.join(results) + ' : ' + result_types + '\n  }\n}\n')
    return OnnxProgram(source, emitter.weights, tuple(inputs), output_names, shapes, tuple(nodes),
                       {'onnx_sha256': identity, 'input_shapes': shapes, 'import_contract_version': 1,
                        'opsets': versions, 'schema_functions_inlined': schema_functions,
                        'onnx_library_version': onnx.__version__},
                       tuple(name for name in output_names if name in emitter.bounded),
                       defaults=defaults)
