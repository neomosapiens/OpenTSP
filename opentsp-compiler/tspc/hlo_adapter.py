"""Typed StableHLO boundary shared by the direct and torch.export frontends."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from onnx import numpy_helper

from .contracts import CompilationError, Operation, SemanticProgram, Tensor, digest
from .semantic import TensorStore

_TYPES = {
    "i1": "bool",
    "i8": "int8",
    "i32": "int32",
    "i64": "int64",
    "f32": "float32",
    "f16": "float16",
}
# Explicit weight storage override vocabulary accepted by the native ABI (`ServingABI.h`)
# plus `f8E4M3FN` already covered by `test_hlo_adapter_contracts.py` (parity note in report).
_EXPLICIT_STORAGE_DTYPES = frozenset(("f16", "f32", "e4m3", "i8", "f8E4M3FN"))
_STORAGE_TYPES = {"e4m3": "uint8", "f8E4M3FN": "uint8", **_TYPES}
_OPS = dict(
    add="Add",
    subtract="Sub",
    multiply="Mul",
    divide="Div",
    maximum="Max",
    minimum="Min",
    negate="Neg",
    abs="Abs",
    exponential="Exp",
    log="Log",
    tanh="Tanh",
    select="Where",
    convert="Cast",
    reshape="Reshape",
    transpose="Transpose",
    concatenate="Concat",
)


def _reject(message):
    raise CompilationError("UnsupportedSignature", "stablehlo", message)


def _meta_field(ir, metadata, key):
    """Read a string metadata field across opentsp./porbeagle., rejecting conflicting dual declarations."""
    vals = []
    for prefix in ("opentsp.", "porbeagle."):
        full = prefix + key
        if full in metadata:
            attr = metadata[full]
            if not isinstance(attr, ir.StringAttr):
                raise ValueError(f"invalid {full} metadata")
            vals.append(attr.value)
    if len(set(vals)) > 1:
        raise ValueError(f"conflicting {key} metadata across opentsp./porbeagle.")
    return vals[0] if vals else None


def _validate_dtype_attr(ir, metadata, role):
    """Validate optional `opentsp.dtype` weight storage override across all roles.

    Checks non-string values and dual-prefix conflicts first so existing conflict
    diagnostics are preserved, then rejects empty strings, unnormalized legacy
    `porbeagle.dtype`, non-weight targets, and unsupported override vocabularies.
    """
    raw = _meta_field(ir, metadata, "dtype")
    if raw is None:
        return None
    if not raw:
        raise ValueError("invalid dtype metadata: empty string")
    if "porbeagle.dtype" in metadata:
        raise ValueError("unsupported porbeagle.dtype metadata; use opentsp.dtype")
    if role != "weight":
        raise ValueError("invalid opentsp.dtype metadata: requires weight role")
    if raw not in _EXPLICIT_STORAGE_DTYPES:
        raise ValueError(f"unsupported opentsp.dtype metadata: {raw}")
    return raw


def _normalize_legacy_dtype(text):
    """Rewrite unambiguous valid weight `porbeagle.dtype` to canonical `opentsp.dtype` in MLIR.

    Conflicts, empty strings, non-string attributes, unsupported values, and non-weight
    targets are left untouched so downstream validation fails closed without ambiguity.
    """
    if "porbeagle.dtype" not in text:
        return text
    from mlir import ir
    from mlir.dialects import stablehlo

    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        ctx.allow_unregistered_dialects = True
        try:
            module = ir.Module.parse(text)
        except ir.MLIRError:
            return text
        mains = [
            op
            for op in module.body.operations
            if op.operation.name == "func.func"
            and "sym_name" in op.attributes
            and isinstance(op.attributes["sym_name"], ir.StringAttr)
            and op.attributes["sym_name"].value == "main"
        ]
        if len(mains) != 1 or "arg_attrs" not in mains[0].attributes:
            return text
        main = mains[0]
        arg_attrs = ir.ArrayAttr(main.attributes["arg_attrs"])
        changed = False
        new_attrs = []
        for entry in arg_attrs:
            d = ir.DictAttr(entry)
            if "porbeagle.dtype" not in d:
                new_attrs.append(entry)
                continue
            porb = d["porbeagle.dtype"]
            if (
                not isinstance(porb, ir.StringAttr)
                or not porb.value
                or porb.value not in _EXPLICIT_STORAGE_DTYPES
            ):
                new_attrs.append(entry)
                continue
            roles = []
            valid_role = True
            for rkey in ("opentsp.role", "porbeagle.role"):
                if rkey in d:
                    ra = d[rkey]
                    if not isinstance(ra, ir.StringAttr):
                        valid_role = False
                        break
                    roles.append(ra.value)
            if not valid_role or len(set(roles)) != 1 or roles[0] != "weight":
                new_attrs.append(entry)
                continue
            if "opentsp.dtype" in d:
                canon = d["opentsp.dtype"]
                if not isinstance(canon, ir.StringAttr) or canon.value != porb.value:
                    new_attrs.append(entry)
                    continue
            items = {na.name: na.attr for na in d if na.name != "porbeagle.dtype"}
            items["opentsp.dtype"] = porb
            new_attrs.append(ir.DictAttr.get(items))
            changed = True
        if not changed:
            return text
        main.attributes["arg_attrs"] = ir.ArrayAttr.get(new_attrs)
        return str(module)


@dataclass(frozen=True)
class Source:
    text: str
    weights: dict
    outputs: tuple | None
    quantization: object | None

    @property
    def identity(self):
        return dict(
            module=sha256(self.text.encode()).hexdigest(),
            outputs=self.outputs,
            quantization=self.quantization,
            weights={
                k: (v.dtype.str, v.shape, sha256(v.tobytes()).hexdigest())
                for k, v in self.weights.items()
            },
        )

    def compile(self, *tools, **kwargs):
        from .tensor import compile_tensor_program

        return compile_tensor_program(
            self.text, *tools, output_names=self.outputs, quantization=self.quantization, **kwargs
        )


def validate_native_inputs(source):
    """Keep the tensor loader from zero-initializing state or recasting weights."""
    from mlir import ir
    from mlir.dialects import stablehlo

    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        module = ir.Module.parse(source.text)
        (main,) = [
            op
            for op in module.body.operations
            if op.operation.name == "func.func"
            and ir.StringAttr(op.attributes["sym_name"]).value == "main"
        ]
        function = ir.FunctionType(ir.TypeAttr(main.attributes["function_type"]).value)
        attrs = ir.ArrayAttr(main.attributes["arg_attrs"]) if "arg_attrs" in main.attributes else []
        if len(attrs) != len(function.inputs):
            _reject("native arguments require explicit names and roles")
        names = set()
        weights = set()
        for ty, attr in zip(function.inputs, attrs, strict=True):
            metadata = ir.DictAttr(attr)
            name = _meta_field(ir, metadata, "name")
            role = _meta_field(ir, metadata, "role")
            if "opentsp.name" not in metadata or "opentsp.role" not in metadata:
                _reject("native arguments require explicit names and roles")
            if name in names or not name:
                raise ValueError("duplicate or empty argument name")
            names.add(name)
            raw_dtype = _validate_dtype_attr(ir, metadata, role)
            if role == "runtime":
                continue
            if role != "weight":
                _reject("native tensor routes require stateless arguments")
            tensor = ir.RankedTensorType(ty)
            storage = raw_dtype if raw_dtype is not None else str(tensor.element_type)
            dtype = _STORAGE_TYPES.get(storage)
            value = source.weights.get(name)
            if (
                value is None
                or value.shape != tuple(tensor.shape)
                or not dtype
                or value.dtype != np.dtype(dtype)
            ):
                raise ValueError(f"weight signature mismatch for {name}")
            weights.add(name)
        if weights != set(source.weights):
            raise ValueError("weight bindings differ from native signature")


def adapt(text, weights, outputs, quantization):
    from .quantization import QuantizationSpec

    if quantization is not None and not isinstance(quantization, QuantizationSpec):
        raise ValueError("expected a QuantizationSpec")
    if outputs is not None and (
        isinstance(outputs, str)
        or any(type(k) is not str or not k for k in outputs)
        or len(set(outputs)) != len(outputs)
    ):
        raise ValueError("invalid output names")
    arrays = {k: np.array(v, copy=True, order="C") for k, v in (weights or {}).items()}
    normalized = _normalize_legacy_dtype(text)
    return Source(normalized, arrays, None if outputs is None else tuple(outputs), quantization)


def import_module(source):
    from mlir import ir
    from mlir.dialects import func, stablehlo

    if source.quantization is not None:
        _reject("quantized composite requires the native precision contract")
    store = TensorStore(None)
    values = {}
    refs = {}
    inputs = []
    outputs = []
    ops = []

    def spec(v, name):
        t = ir.RankedTensorType(v.type)
        dtype = _TYPES.get(str(t.element_type))
        if not dtype or any(d < 0 for d in t.shape):
            _reject("requires a static typed tensor")
        if name in values:
            raise ValueError("duplicate value name")
        result = Tensor(name, tuple(t.shape), dtype)
        values[name] = result
        refs[v] = name
        return result

    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        module = ir.Module.parse(source.text)
        if not module.operation.verify():
            raise ValueError("invalid module")
        (main,) = [
            o
            for o in module.body.operations
            if isinstance(o, func.FuncOp) and o.name.value == "main"
        ]
        (block,) = main.regions[0].blocks
        attrs = (
            main.attributes["arg_attrs"]
            if "arg_attrs" in main.attributes
            else [{}] * len(block.arguments)
        )
        for i, (v, ann) in enumerate(zip(block.arguments, attrs, strict=True)):
            raw_name = _meta_field(ir, ann, "name")
            raw_role = _meta_field(ir, ann, "role")
            if raw_name is not None and not raw_name:
                raise ValueError("duplicate or empty argument name")
            role = "runtime" if raw_role is None else raw_role
            raw_dtype = _validate_dtype_attr(ir, ann, role)
            t = spec(v, f"input_{i}" if raw_name is None else raw_name)
            if role == "runtime":
                inputs.append(t)
            elif role == "weight":
                elem = str(ir.RankedTensorType(v.type).element_type)
                if raw_dtype is not None and raw_dtype != elem:
                    _reject("storage dtype override requires the native route")
                a = source.weights.get(t.name)
                if a is None or a.dtype.name != t.dtype or a.shape != t.shape:
                    raise ValueError("weight signature")
                store.add(numpy_helper.from_array(a, t.name))
            else:
                _reject("requires explicit state effects")
        if set(source.weights) != set(store.hashes):
            raise ValueError("weight bindings")
        for i, op in enumerate(block.operations):
            kind = op.operation.name
            args = tuple(refs[v] for v in op.operands)
            if kind == "func.return":
                names = source.outputs or tuple(f"output_{j}" for j in range(len(args)))
                for k, name in zip(args, names, strict=True):
                    t = values[k]
                    if name != k:
                        if name in values:
                            raise ValueError("output name collides with an existing value")
                        ops.append(Operation("Identity", (k,), (name,), (), i))
                        values[name] = Tensor(name, t.shape, t.dtype)
                    outputs.append(values[name])
                continue
            if not kind.startswith("stablehlo.") or len(op.results) != 1:
                _reject(kind)
            name = f"@internal/{i}"
            t = spec(op.results[0], name)
            if kind == "stablehlo.constant":
                data = np.array(ir.DenseElementsAttr(op.attributes["value"]), copy=True).reshape(
                    t.shape
                )
                store.add(numpy_helper.from_array(data.astype(t.dtype), name))
                continue
            code = _OPS.get(kind.split(".")[1])
            if not code:
                _reject(kind)
            params = ()
            if code == "Transpose":
                params = (("perm", tuple(ir.DenseI64ArrayAttr(op.attributes["permutation"]))),)
            elif code == "Concat":
                params = (("axis", ir.IntegerAttr(op.attributes["dimension"]).value),)
            ops.append(Operation(code, args, (name,), params, i))
    return SemanticProgram(
        digest(source.identity),
        18,
        tuple(inputs),
        tuple(outputs),
        tuple(values.values()),
        tuple(ops),
        tuple(sorted(store.hashes.items())),
    ), store
