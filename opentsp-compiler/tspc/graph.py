"""Functional static dataflow compilation over the general tensor backend.

The graph route outlines device kernels; it is not an online numerical interpreter.
All numerical operations remain in the source IR and native kernel programs.
"""
from hashlib import sha256


from tspc._graph_contract import _QUANTIZED_COMPOSITES, _TRANSPORT, _seal


def _tile_row_lookups(module, block, lanes):
    """Bound each lookup's output width before independently outlining kernels.

    Table slices remain native operations. Host execution only transports their
    results, including all raw f16 bits; no host indexing performs the lookup.
    """
    from mlir import ir
    from tspc.frontend import B, t
    serial = 0
    existing = {ir.StringAttr(op.attributes['sym_name']).value for op in module.body.operations
                if 'sym_name' in op.attributes}
    for operation in list(block.operations):
        if (operation.operation.name != 'stablehlo.composite' or
                ir.StringAttr(operation.attributes['name']).value not in ('opentsp.read_rows', 'porbeagle.read_rows')):
            continue
        table, indices = operation.operands
        table_type, index_type = ir.RankedTensorType(table.type), ir.RankedTensorType(indices.type)
        rows, columns = table_type.shape
        if columns <= lanes:
            continue
        pieces = []
        with ir.InsertionPoint(operation):
            for first in range(0, columns, lanes):
                width = min(lanes, columns-first)
                ty = ir.RankedTensorType.get([rows, width], table_type.element_type)
                result_ty = ir.RankedTensorType.get([index_type.shape[0], width], table_type.element_type)
                sliced = ir.Operation.create('stablehlo.slice', operands=[table], results=[ty], attributes={
                    'start_indices': ir.DenseI64ArrayAttr.get([0, first]),
                    'limit_indices': ir.DenseI64ArrayAttr.get([rows, first+width]),
                    'strides': ir.DenseI64ArrayAttr.get([1, 1])}).results[0]
                name = f'__graph_read_rows_{serial}'
                serial += 1
                while name in existing:
                    name += '_'
                existing.add(name)
                b = B()
                b.types.update({'%table': str(ty), '%indices': str(indices.type)})
                zero = b.scalar_as('0', '%indices')
                pred_type = t(index_type.shape, 'i1')
                negative = b.emit(f'stablehlo.compare LT, %indices, {zero}, SIGNED : '
                                  f'({indices.type}, {indices.type}) -> {pred_type}', pred_type)
                wrapped = b.ew('add', '%indices', b.scalar_as(str(rows), '%indices'))
                normalized = b.select(negative, wrapped, '%indices')
                result = b.gather_rows('%table', normalized)
                source = (f'module {{ func.func private @{name}(%table: {ty}, %indices: {indices.type}) '
                          f'-> {result_ty} {{\n'+'\n'.join(b.lines)+f'\n return {result} : {result_ty}\n}} }}')
                decomposition = ir.Module.parse(source)
                list(decomposition.body.operations)[0].operation.clone(ip=ir.InsertionPoint(module.body))
                attributes = {name: operation.attributes[name] for name in operation.attributes}
                attributes['decomposition'] = ir.FlatSymbolRefAttr.get(name)
                piece = ir.Operation.create('stablehlo.composite', operands=[sliced, indices],
                                            results=[result_ty], attributes=attributes)
                pieces.append(piece.results[0])
            joined = ir.Operation.create('stablehlo.concatenate', operands=pieces,
                results=[operation.results[0].type], attributes={'dimension': ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 1)})
        operation.results[0].replace_all_uses_with(joined.results[0])
        operation.operation.erase()


_STORAGE_DTYPES = frozenset(('f16', 'f32', 'e4m3', 'i8'))


def _graph_tensor_spec(ir, ty):
    ty = ir.RankedTensorType(ty)
    shape, dtype = list(ty.shape), str(ty.element_type)
    if any(n < 1 for n in shape):
        raise ValueError('functional graph requires positive static tensor dimensions')
    if dtype not in _TRANSPORT:
        raise ValueError(f'functional graph transport is not implemented for {dtype}')
    return {'shape': shape, 'dtype': dtype, 'transport_dtype': _TRANSPORT[dtype]}


def _graph_main_of(ir, module):
    matches = [op for op in module.body.operations if op.operation.name == 'func.func'
               and ir.StringAttr(op.attributes['sym_name']).value == 'main']
    if len(matches) != 1 or len(matches[0].regions[0].blocks) != 1:
        raise ValueError('functional graph requires one main function with one block')
    return matches[0]


def _parse_graph_arguments(source):
    """Parse and validate `main`'s argument signature and canonical `opentsp.dtype` metadata."""
    from mlir import ir
    from mlir.dialects import stablehlo

    def storage_dtype_attr(attributes, role):
        if 'porbeagle.dtype' in attributes:
            raise ValueError('graph arguments do not support porbeagle.dtype; use opentsp.dtype')
        if 'opentsp.dtype' not in attributes:
            return None
        raw = attributes['opentsp.dtype']
        if not isinstance(raw, ir.StringAttr):
            raise ValueError('graph argument opentsp.dtype must be a string')
        value = raw.value
        if role != 'weight':
            raise ValueError('opentsp.dtype is only valid on weight arguments')
        if value not in _STORAGE_DTYPES:
            raise ValueError(f'unsupported graph weight opentsp.dtype {value!r}')
        return value

    def text_attr(attributes, key):
        canonical, legacy = 'opentsp.'+key, 'porbeagle.'+key
        values = [ir.StringAttr(attributes[name]).value for name in (canonical, legacy) if name in attributes]
        if not values or len(set(values)) != 1:
            raise ValueError(f'graph arguments require unambiguous {canonical}')
        return values[0]

    with ir.Context() as context, ir.Location.unknown():
        stablehlo.register_dialect(context)
        context.allow_unregistered_dialects = True
        original = ir.Module.parse(source)
        original_main = _graph_main_of(ir, original)
        if original_main.regions[0].blocks[0].arguments and 'arg_attrs' not in original_main.attributes:
            raise ValueError('graph arguments require explicit names and roles')
        arg_attrs = ir.ArrayAttr(original_main.attributes['arg_attrs']) if original_main.regions[0].blocks[0].arguments else []
        arguments = []
        names = set()
        for index, (value, attrs) in enumerate(zip(original_main.regions[0].blocks[0].arguments, arg_attrs)):
            attrs = ir.DictAttr(attrs)
            role, name = text_attr(attrs, 'role'), text_attr(attrs, 'name')
            if role not in ('runtime', 'weight'):
                raise ValueError('functional graph supports stateless runtime and immutable weight arguments')
            if not name or name in names:
                raise ValueError('graph arguments require unique nonempty names')
            names.add(name)
            entry = dict(_graph_tensor_spec(ir, value.type), id=f'arg:{index}', name=name, role=role)
            storage_dtype = storage_dtype_attr(attrs, role)
            if storage_dtype is not None:
                entry['storage_dtype'] = storage_dtype
            arguments.append(entry)
        if len(arguments) != len(original_main.regions[0].blocks[0].arguments):
            raise ValueError('graph arguments require explicit names and roles')
        return arguments


def _outline_normalized_graph(source, normalized, arguments, *, profile='ref'):
    """Tile movement/divisions and outline typed primitive kernels from legalized MLIR."""
    from mlir import ir
    from mlir.dialects import func, stablehlo

    def tensor_spec(ty):
        return _graph_tensor_spec(ir, ty)

    with ir.Context() as context, ir.Location.unknown():
        stablehlo.register_dialect(context)
        context.allow_unregistered_dialects = True
        module = ir.Module.parse(normalized)
        main = _graph_main_of(ir, module)
        block = main.regions[0].blocks[0]
        from tspc import machine
        _tile_row_lookups(module, block, machine.load(profile).vlanes)
        from tspc._functional_movement import tile_concatenations, tile_permutations, tile_integer_divisions
        tile_integer_divisions(block, machine.load(profile).vlanes)
        tile_concatenations(block, machine.load(profile).vlanes)
        tile_permutations(block, machine.load(profile).vlanes)
        normalized = str(module)
        if len(block.arguments) != len(arguments):
            raise ValueError('canonicalization changed the graph input contract')
        values = {value: argument['id'] for value, argument in zip(block.arguments, arguments)}
        roots = {argument['id']: argument for argument in arguments}
        constants = {}
        operations = list(block.operations)
        for op in operations:
            if op.operation.name == 'stablehlo.constant':
                for result in op.results:
                    constants[result] = op
        nodes = []

        def physical_type(logical):
            logical = ir.RankedTensorType(logical)
            dtype = _TRANSPORT.get(str(logical.element_type))
            if dtype is None:
                raise ValueError(f'functional graph transport is not implemented for {logical.element_type}')
            element = (ir.F32Type.get() if dtype == 'f32' else ir.F16Type.get() if dtype == 'f16'
                       else ir.IntegerType.get_signless(32))
            return ir.RankedTensorType.get(logical.shape, element)

        def constant(ty, number):
            element = ir.RankedTensorType(ty).element_type
            scalar = ir.IntegerAttr.get(element, number)
            return ir.Operation.create('stablehlo.constant', results=[ty],
                attributes={'value': ir.DenseElementsAttr.get_splat(ty, scalar)}).results[0]

        def conversion(value, ty):
            return ir.Operation.create('stablehlo.convert', operands=[value], results=[ty]).results[0]

        def decode(value, ty):
            dtype = str(ir.RankedTensorType(ty).element_type)
            if dtype == 'i1':
                zero = constant(value.type, 0)
                return ir.Operation.create('stablehlo.compare', operands=[value, zero], results=[ty], attributes={
                    'comparison_direction': ir.Attribute.parse('#stablehlo<comparison_direction NE>'),
                    'compare_type': ir.Attribute.parse('#stablehlo<comparison_type SIGNED>')}).results[0]
            return value if value.type == ty else conversion(value, ty)

        def encode(value):
            ty = physical_type(value.type)
            if str(ir.RankedTensorType(value.type).element_type) == 'i1':
                one, zero = constant(ty, 1), constant(ty, 0)
                return ir.Operation.create('stablehlo.select', operands=[value, one, zero], results=[ty]).results[0]
            return value if value.type == ty else conversion(value, ty)

        # Index the complete module once. Unknown dialect symbol encodings
        # conservatively retain all candidates until native symbol DCE.
        helpers = {ir.StringAttr(op.attributes['sym_name']).value: op for op in module.body.operations
                   if op.operation != main.operation and 'sym_name' in op.attributes}

        def references(attribute):
            if isinstance(attribute, ir.FlatSymbolRefAttr):
                yield attribute.value
            elif isinstance(attribute, ir.SymbolRefAttr):
                yield attribute.value[0]
            elif isinstance(attribute, ir.ArrayAttr):
                for value in attribute:
                    yield from references(value)
            elif isinstance(attribute, ir.DictAttr):
                for item in attribute:
                    yield from references(item.attr)
            elif not isinstance(attribute, (ir.DenseElementsAttr, ir.StringAttr)) and '@' in str(attribute):
                yield from helpers

        def uses(op):
            for item in op.attributes:
                yield from references(op.attributes[item])
            for region in op.regions:
                for subblock in region.blocks:
                    for child in subblock.operations:
                        yield from uses(child)

        dependencies = {name: set(uses(op)) for name, op in helpers.items()}
        closures = {}

        def required_helpers(op):
            roots = frozenset(uses(op)) if helpers else frozenset()
            if roots not in closures:
                live, pending = set(), list(roots)
                while pending:
                    name = pending.pop()
                    if name in helpers and name not in live:
                        live.add(name)
                        pending.extend(dependencies[name])
                closures[roots] = [helpers[name] for name in sorted(live)]
            return closures[roots]

        helper_clones = 0

        def outline(op):
            nonlocal helper_clones
            # Movement preserves the canonical I32 transport encoding of narrow
            # values. Decoding/re-encoding every lane adds arithmetic unrelated
            # to movement and can exhaust native text for an otherwise tiny join.
            transport_movement = op.operation.name in {
                'stablehlo.reshape', 'stablehlo.transpose', 'stablehlo.concatenate',
                'stablehlo.slice', 'stablehlo.broadcast_in_dim', 'stablehlo.gather',
                'stablehlo.reverse', 'stablehlo.pad', 'stablehlo.dynamic_slice',
                'stablehlo.dynamic_update_slice'} and any(
                    str(ir.RankedTensorType(value.type).element_type) in ('i1', 'i8') for value in op.results)
            def moved_type(ty):
                return physical_type(ty) if str(ir.RankedTensorType(ty).element_type) in ('i1', 'i8') else ty
            dynamic = []
            for operand in op.operands:
                if operand not in constants and operand not in dynamic:
                    if operand not in values:
                        raise ValueError(f'graph node {op.operation.name} has an unavailable producer')
                    dynamic.append(operand)
            inputs = []
            for index, value in enumerate(dynamic):
                identity = values[value]
                role = roots[identity]['role'] if identity in roots else 'runtime'
                spec = tensor_spec(value.type)
                if role == 'weight':
                    spec['transport_dtype'] = spec['dtype']
                    if identity in roots and 'storage_dtype' in roots[identity]:
                        spec['storage_dtype'] = roots[identity]['storage_dtype']
                inputs.append(dict(spec, value=identity, name=f'a{index}', role=role))
            kernel = ir.Module.create()
            # Composite decompositions remain source functions. The native
            # backend owns their verification and lowering.
            for other in required_helpers(op):
                helper_clones += 1
                cloned = other.operation.clone(ip=ir.InsertionPoint(kernel.body))
                if cloned.operation.name == 'func.func':
                    cloned.attributes['sym_visibility'] = ir.StringAttr.get('private')
            input_types = [value.type if spec['role'] == 'weight' else physical_type(value.type)
                           for value, spec in zip(dynamic, inputs)]
            output_types = [physical_type(value.type) for value in op.results]
            function = func.FuncOp('main', (input_types, output_types), ip=ir.InsertionPoint(kernel.body))
            function.attributes['arg_attrs'] = ir.ArrayAttr.get([ir.DictAttr.get({
                'opentsp.name': ir.StringAttr.get(spec['name']),
                'opentsp.role': ir.StringAttr.get(spec['role']),
                **({'opentsp.dtype': ir.StringAttr.get(spec['storage_dtype'])} if 'storage_dtype' in spec else {})})
                for spec in inputs])
            entry = function.add_entry_block()
            with ir.InsertionPoint(entry):
                mapping = {value: (argument if spec['role'] == 'weight' or transport_movement
                                  else decode(argument, value.type))
                           for value, argument, spec in zip(dynamic, entry.arguments, inputs)}
                if transport_movement:
                    mapping = {value: argument if argument.type == moved_type(value.type)
                               else conversion(argument, moved_type(value.type)) for value, argument in mapping.items()}
                for operand in op.operands:
                    if operand in constants and operand not in mapping:
                        copied = constants[operand].operation.clone()
                        mapping.update(zip(constants[operand].results, copied.results))
                        if transport_movement:
                            mapping.update({value: conversion(result, moved_type(value.type))
                                for value, result in zip(constants[operand].results, copied.results)
                                if result.type != moved_type(value.type)})
                if transport_movement:
                    copied = ir.Operation.create(op.operation.name, operands=[mapping[value] for value in op.operands],
                        results=[moved_type(value.type) for value in op.results],
                        attributes={name: op.attributes[name] for name in op.attributes})
                else:
                    copied = op.operation.clone()
                    for index, operand in enumerate(op.operands):
                        copied.operands[index] = mapping[operand]
                encoded = [encode(value) for value in copied.results]
                func.ReturnOp(encoded)
            # Let MLIR remove any conservatively retained symbols.
            from mlir.passmanager import PassManager
            PassManager.parse('builtin.module(symbol-dce)').run(kernel.operation)
            if not kernel.operation.verify():
                raise ValueError(f'outlined graph kernel failed verification: {op.operation.name}')
            node_id = len(nodes)
            outputs = [f'node:{node_id}:{index}' for index in range(len(op.results))]
            values.update(zip(op.results, outputs))
            nodes.append({'id': node_id, 'op': op.operation.name, 'inputs': [item['value'] for item in inputs],
                          'outputs': outputs, 'input_specs': inputs,
                          'output_specs': [tensor_spec(value.type) for value in op.results], 'source': str(kernel)})
            if op.operation.name == 'stablehlo.composite':
                nodes[-1]['semantic_name'] = ir.StringAttr(op.attributes['name']).value

        for op in operations:
            if op.operation.name in ('stablehlo.constant', 'func.return'):
                continue
            if not op.results or not op.operation.name.startswith('stablehlo.'):
                raise ValueError(f'functional graph requires tensor computation nodes: {op.operation.name}')
            outline(op)
        returned = list(operations[-1].operands)
        if operations[-1].operation.name != 'func.return':
            raise ValueError('functional graph requires ordinary tensor results')
        for value in returned:
            if value in constants and value not in values:
                outline(constants[value])
        if any(value not in values for value in returned):
            raise ValueError('graph result has no producer')
        return {'version': 1, 'execution_kind': 'tensor_graph', 'profile': profile,
                'source_sha256': sha256(source.encode()).hexdigest(),
                'normalized_ir': normalized, 'helper_clones': helper_clones,
                'normalized_sha256': sha256(normalized.encode()).hexdigest(), 'arguments': arguments,
                'nodes': nodes, 'outputs': [values[value] for value in returned],
                'output_specs': [tensor_spec(value.type) for value in returned]}


def outline_tensor_graph(source, tspc_opt, *, profile='ref'):
    """Outline a stateless, unassigned tensor DAG into typed primitive kernels.

    Apply the shared structural legalizer before outlining. Literal constants
    stay inside their consumers; runtime values and immutable weights retain
    separate bindings. This function performs no device provisioning.
    """
    from tspc.staged import _run_checked

    arguments = _parse_graph_arguments(source)
    normalized = _run_checked([str(tspc_opt), '--inline', '--canonicalize', '--cse',
        '--tspc-legalize-tensors', '--canonicalize', '--cse', '--symbol-dce'], source).stdout
    return _outline_normalized_graph(source, normalized, arguments, profile=profile)


def compile_tensor_graph(source, tspc_opt, tspc_sched, ots_asm, *, work_dir, profile='ref',
                         chip_budget=1, output_names=None, quantization=None, weight_banks=1,
                         optimized_failure=None, topology_path=None, index_outputs=()):
    """Compile a fixed sequence of stateless device kernels on one allocation.

    Each kernel uses the complete allocation's topology, including idle program
    images. The artifact is published only after all native kernels compile.
    """
    import json
    import tempfile
    from pathlib import Path
    from tspc import machine, topology
    from tspc.tensor import compile_tensor_program
    if type(chip_budget) is not int or not 1 <= chip_budget <= 512:
        raise ValueError('chip_budget must be an integer in [1, 512]')
    config = machine.load(profile)
    topo = (topology.dragonfly_topology(chip_budget, config.c2c['links']) if topology_path is None
            else topology.load_topology(topology_path))
    if type(topo['chips']) is not int or not 1 <= topo['chips'] <= chip_budget:
        raise ValueError('functional topology requires a positive chip count within chip_budget')
    from tspc.loader import _topology_links
    _topology_links(topo, config.c2c['links'])
    # Every phase initializes the complete supplied allocation. The budget may
    # exceed a supplied topology, but must not invent additional physical chips.
    allocation_count = topo['chips']
    graph = outline_tensor_graph(source, tspc_opt, profile=profile)
    names = list(output_names) if output_names is not None else [f'output_{i}' for i in range(len(graph['outputs']))]
    if len(names) != len(graph['outputs']) or not names or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError('one unique nonempty output name per graph result is required')
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix='graph-', dir=root))
    topo_path = build/'topology.json'
    topo_path.write_text(json.dumps(topo))
    graph.update(contract_version='0.2', required_capabilities=['native_program_replacement', 'typed_graph_transport_v1'], output_names=names, allocation=list(range(allocation_count)),
                 topology=topo_path.relative_to(root).as_posix(), artifacts={},
                 machine_sha256=config.sha256)
    graph['index_outputs'] = list(index_outputs)
    if quantization is not None:
        from tspc.quantization import QuantizationSpec
        if not isinstance(quantization, QuantizationSpec):
            raise ValueError('graph precision requires a validated quantization descriptor')
        graph['quantization'] = quantization.to_json()
        graph['required_capabilities'].append(f'quantized_w4a8_v{quantization.version}')
    def record(path):
        name = path.relative_to(root).as_posix()
        graph['artifacts'][name] = sha256(path.read_bytes()).hexdigest()
        return name
    record(topo_path)
    if optimized_failure is not None:
        diagnostic = build/'optimized-failure.txt'
        diagnostic.write_text(str(optimized_failure))
        graph['optimized_failure'] = record(diagnostic)
    source_path = build/'source.mlir'
    source_path.write_text(source)
    graph['source'] = record(source_path)
    node_keys = []
    unique_specs = {}
    for node in graph['nodes']:
        kernel = node.pop('source')
        use_quant = node.get('semantic_name') in _QUANTIZED_COMPOSITES
        key = (kernel, use_quant)
        node_keys.append(key)
        unique_specs.setdefault(key, node['id'])
    unique_items = list(unique_specs.items())
    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor
    env_jobs = os.environ.get('TSPC_GRAPH_JOBS')
    default_jobs = min(8, max(1, len(os.sched_getaffinity(0)) // 2))
    workers = min(len(unique_items), max(1, int(env_jobs) if env_jobs is not None else default_jobs))
    abort_event = threading.Event()
    def _compile_unique(item):
        (kernel, use_quant), cid = item
        if abort_event.is_set():
            return None
        directory = build/f"node-{cid}"
        try:
            manifest = compile_tensor_program(kernel, tspc_opt, tspc_sched, ots_asm, work_dir=directory,
                profile=profile, chip_budget=allocation_count, topology_path=topo_path,
                quantization=quantization if use_quant else None,
                weight_banks=weight_banks, compilation_mode='optimized')
            kernel_path = directory/'source.mlir'
            kernel_path.write_text(kernel)
        except BaseException:
            abort_event.set()
            raise
        return ((kernel, use_quant), manifest, kernel_path)
    if workers <= 1:
        compiled_items = [_compile_unique(item) for item in unique_items]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_compile_unique, item) for item in unique_items]
            compiled_items = [f.result() for f in futs]
    compiled_records = {k: (record(manifest), record(kernel_path)) for k, manifest, kernel_path in compiled_items}
    for node, key in zip(graph['nodes'], node_keys):
        node['deployment'], node['source'] = compiled_records[key]
    from tspc._graph_contract import execution_record, verify_wiring
    normalized = graph.pop('normalized_ir')
    verify_wiring(normalized, graph)
    normalized_path = build/'normalized.mlir'
    normalized_path.write_text(normalized)
    graph['normalized'] = record(normalized_path)
    witness = build/'execution.json'
    witness.write_text(json.dumps(execution_record(graph), sort_keys=True))
    graph['execution_record'] = record(witness)
    graph['contract_sha256'] = _seal(graph)
    target = root/'deployment.json'
    from tspc.loader import _write_json_atomic
    _write_json_atomic(target, graph)
    return target
