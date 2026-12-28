"""Static named-tensor programs over the shared compiler, bundle, and driver."""
import math
from pathlib import Path
import subprocess

from tspc._tensor_contract import TensorTransportRequired


def _prefer_tiled_permutation(source, profile):
    """Avoid an expensive whole-kernel search for a wide standalone transpose."""
    if 'stablehlo.transpose' not in source:
        return False
    from mlir import ir
    import importlib
    from mlir.dialects import stablehlo
    importlib.import_module("mlir.dialects.func")
    from tspc import machine
    with ir.Context() as context:
        stablehlo.register_dialect(context)
        context.allow_unregistered_dialects = True
        try:
            module = ir.Module.parse(source)
        except ir.MLIRError:
            return False
        for fn in module.body.operations:
            if fn.operation.name != 'func.func' or ir.StringAttr(fn.attributes['sym_name']).value != 'main':
                continue
            if len(fn.regions[0].blocks) != 1:
                return False
            ops = list(fn.regions[0].blocks[0].operations)
            if len(ops) == 2 and ops[0].operation.name == 'stablehlo.transpose':
                ty = ir.RankedTensorType(ops[0].results[0].type)
                m = machine.load(profile)
                limit = 64 * m.vlanes if m.vlanes <= 32 else 8 * m.vlanes
                return math.prod(ty.shape) > limit
    return False


def compile_tensor_program(l0_text, tspc_opt, tspc_sched, ots_asm, *, work_dir, profile='ref', output_names=None,
                           chip_budget=1, quantization=None, weight_banks=1, topology_path=None,
                           compilation_mode='auto'):
    """Compile optimized whole-graph code or a functional native-kernel sequence.

    Auto preserves the native failure and tries the compositional route. Kernel
    compilation itself always uses optimized mode, so fallback cannot recurse.
    """
    if compilation_mode not in ('auto', 'optimized', 'functional'):
        raise ValueError('compilation_mode must be auto, optimized, or functional')
    kwargs = dict(work_dir=work_dir, profile=profile, output_names=output_names, chip_budget=chip_budget,
                  quantization=quantization, weight_banks=weight_banks, topology_path=topology_path)
    if compilation_mode == 'functional':
        from tspc.graph import compile_tensor_graph
        return compile_tensor_graph(l0_text, tspc_opt, tspc_sched, ots_asm, **kwargs)
    from tspc.compilation import NativeCompilationError, StageCompilationError
    if compilation_mode == 'auto' and _prefer_tiled_permutation(l0_text, profile):
        from tspc.graph import compile_tensor_graph
        try:
            return compile_tensor_graph(l0_text, tspc_opt, tspc_sched, ots_asm, **kwargs)
        except (NativeCompilationError, StageCompilationError, TensorTransportRequired, ValueError):
            return _compile_tensor_program(l0_text, tspc_opt, tspc_sched, ots_asm, **kwargs)
    try:
        return _compile_tensor_program(l0_text, tspc_opt, tspc_sched, ots_asm, **kwargs)
    except (NativeCompilationError, StageCompilationError, TensorTransportRequired) as error:
        if compilation_mode == 'optimized':
            raise
        from tspc.graph import compile_tensor_graph
        return compile_tensor_graph(l0_text, tspc_opt, tspc_sched, ots_asm,
                                    optimized_failure=error, **kwargs)


def _compile_tensor_program(l0_text, tspc_opt, tspc_sched, ots_asm, *, work_dir, profile='ref', output_names=None,
                           chip_budget=1, quantization=None, weight_banks=1, topology_path=None,
                           tile_plan=None):
    """Compile f32/i32 tensors with fixed logical shapes and named, possibly multiple results.

    The public signature preserves logical ranks. The native calling convention
    packs each tensor into one row before the existing static lowering pipeline.
    Weight ranks above three use a two-dimensional resident ABI and reshape back
    before source legalization. Other resident arguments retain their shapes.
    The cutter may use up to chip_budget chips; the default is a single chip.
    """
    if type(chip_budget) is not int or not 1 <= chip_budget <= 512:
        raise ValueError('chip_budget must be an integer in [1, 512]')
    if type(weight_banks) is not int or weight_banks not in (1, 2):
        raise ValueError('weight_banks must be 1 or 2')
    from mlir import ir
    from mlir.dialects import stablehlo
    from tspc import staged

    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(l0_text)
        entry = next(op for op in module.body.operations
                     if op.operation.name == 'func.func' and ir.StringAttr(op.attributes['sym_name']).value == 'main')
        function = ir.FunctionType(ir.TypeAttr(entry.attributes['function_type']).value)
        if function.inputs and 'arg_attrs' not in entry.attributes:
            raise ValueError('tensor programs require named arguments with explicit roles')
        attrs = ir.ArrayAttr(entry.attributes['arg_attrs']) if function.inputs else []
        arguments, setup, operands, call_types, inputs = [], [], [], [], []
        seen_names = set()
        for index, (ty, metadata) in enumerate(zip(function.inputs, attrs)):
            tensor = ir.RankedTensorType(ty)
            shape = list(tensor.shape)
            if any(dim < 1 for dim in shape):
                raise ValueError('tensor programs require positive static dimensions')
            metadata = ir.DictAttr(metadata)
            role = ir.StringAttr(metadata['opentsp.role']).value
            name = ir.StringAttr(metadata['opentsp.name']).value
            if not name or name in seen_names:
                raise ValueError('tensor argument names must be unique nonempty strings')
            seen_names.add(name)
            if role not in ('runtime', 'weight', 'state'):
                raise ValueError('tensor argument role must be runtime, weight, or state')
            public_type = str(ty)
            if role == 'runtime':
                dtype = str(tensor.element_type)
                if dtype not in ('f32', 'i32', 'f16'):
                    if dtype in ('f16', 'i8', 'i1'):
                        raise TensorTransportRequired(f'logical {dtype} runtime inputs require graph transport')
                    raise ValueError('tensor runtime inputs require a supported logical tensor type')
                public_type = f'tensor<1x{math.prod(shape)}x{dtype}>'
                inputs.append({'name': name, 'shape': shape, 'dtype': dtype})
                setup.append(f'%logical{index} = stablehlo.reshape %a{index} : ({public_type}) -> {ty}')
                operands.append(f'%logical{index}')
            elif role == 'weight' and len(shape) > 3:
                public_type = f'tensor<{math.prod(shape[:-1])}x{shape[-1]}x{tensor.element_type}>'
                setup.append(f'%logical{index} = stablehlo.reshape %a{index} : ({public_type}) -> {ty}')
                operands.append(f'%logical{index}')
            else:
                operands.append(f'%a{index}')
            arguments.append(f'%a{index}: {public_type} {metadata}')
            call_types.append(str(ty))
        outputs = []
        result_types, flat_types = [], []
        names = list(output_names) if output_names is not None else [f'output_{i}' for i in range(len(function.results))]
        if len(names) != len(function.results) or len(set(names)) != len(names) or not names:
            raise ValueError('one unique output name per result is required')
        for name, ty in zip(names, function.results):
            tensor = ir.RankedTensorType(ty)
            shape = list(tensor.shape)
            dtype = str(tensor.element_type)
            if not isinstance(name, str) or not name or any(d < 1 for d in shape):
                raise ValueError('outputs require names and positive static shapes')
            if dtype not in ('f32', 'i32', 'f16'):
                if dtype in ('f16', 'i8', 'i1'):
                    raise TensorTransportRequired(f'logical {dtype} results require graph transport')
                raise ValueError('outputs require a supported logical tensor type')
            outputs.append({'name': name, 'shape': shape, 'dtype': dtype})
            result_types.append(str(ty))
            flat_types.append(f'tensor<1x{math.prod(shape)}x{dtype}>')
        symbols = {ir.StringAttr(op.attributes['sym_name']).value for op in module.body.operations
                   if 'sym_name' in op.attributes}
        body_name = 'tensor_body'
        while body_name in symbols:
            body_name += '_'
        entry.attributes['sym_name'] = ir.StringAttr.get(body_name)
        entry.attributes['sym_visibility'] = ir.StringAttr.get('private')
        count = len(outputs)
        body = '\n'.join(setup)
        body += f'\n%r:{count} = func.call @{body_name}({", ".join(operands)}) : ({", ".join(call_types)}) -> ({", ".join(result_types)})\n'
        for i, (ty, flat) in enumerate(zip(result_types, flat_types)):
            body += f'%flat{i} = stablehlo.reshape %r#{i} : ({ty}) -> {flat}\n'
        body += f'return {", ".join(f"%flat{i}" for i in range(count))} : {", ".join(flat_types)}'
        wrapper = f'func.func @main({", ".join(arguments)}) -> ({", ".join(flat_types)}) {{\n{body}\n}}'
        combined = str(module).rstrip()[:-1] + '\n' + wrapper + '\n}'
    inline = subprocess.run([str(tspc_opt), '--inline', '--canonicalize', '--cse', '--symbol-dce'], input=combined,
                            text=True, capture_output=True, check=True).stdout
    # Ordinary native canonicalization leaves these StableHLO reshape chains
    # intact. Collapse the ABI's exact view chains in the typed frontend
    # before they acquire physical layouts and become unnecessary permutations.
    from tspc._functional_movement import collapse_reshape_chains
    with ir.Context() as context:
        stablehlo.register_dialect(context)
        context.allow_unregistered_dialects = True
        normalized = ir.Module.parse(inline)
        collapse_reshape_chains(normalized.body)
        inline = str(normalized)
    plan = {'version': 1, 'profile': profile, 'execution_kind': 'tensor', 'rows': 1, 'slots': 0, 'weight_banks': weight_banks,
            'tensor_signature': {'inputs': inputs, 'outputs': outputs},
            'meshes': [{'name': 'm', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [0]}],
            'stages': [{'id': 0, 'mesh': 'm', 'mode': 'cutter', 'chips': list(range(chip_budget))}]}
    plan['required_capabilities'] = []
    if any(entry['dtype'] == 'i32' for entry in outputs):
        plan['required_capabilities'].append('integer_tensor_results')
    if any(entry['dtype'] == 'f16' for entry in inputs+outputs):
        plan['required_capabilities'].append('f16_tensor_io')
    if quantization is not None:
        from tspc.quantization import QuantizationSpec
        if not isinstance(quantization, QuantizationSpec):
            raise ValueError('tensor precision requires a validated quantization descriptor')
        plan.update(weight_dtype='w4a8', quantization=quantization.to_json(),
                    required_capabilities=plan.get('required_capabilities', [])+[f'quantized_w4a8_v{quantization.version}'])
    return Path(staged.compile_deployment(inline, plan, tspc_opt, tspc_sched, ots_asm,
                                         work_dir=work_dir, model_id='tensor_program', vocab_size=1, layers=1,
                                         topology_path=topology_path, **({'tile_plan': tile_plan} if tile_plan else {})))
