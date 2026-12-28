"""Independent SSA checks for the logical-to-physical graph boundary."""
from hashlib import sha256
import importlib
from tspc.artifact_cache import artifact_key
from tspc.faults import AdmissionError


def verify_wiring(normalized, graph):
    """Recover the ordered nonliteral inputs and return ports from normalized IR."""
    from mlir import ir
    from mlir.dialects import stablehlo
    importlib.import_module("mlir.dialects.func")
    try:
        with ir.Context() as context:
            stablehlo.register_dialect(context)
            context.allow_unregistered_dialects = True
            module = ir.Module.parse(normalized)
            main, = [op for op in module.body.operations if op.operation.name == 'func.func'
                     and ir.StringAttr(op.attributes['sym_name']).value == 'main']
            block, = main.regions[0].blocks
            attrs = main.attributes['arg_attrs'] if block.arguments else []
            ids = {}
            for i, (arg, attr, item) in enumerate(zip(block.arguments, attrs, graph['arguments'], strict=True)):
                ids[arg] = f'arg:{i}'
                for field in ('name', 'role'):
                    names = [ir.StringAttr(attr[key]).value for key in ('opentsp.'+field, 'porbeagle.'+field)
                             if key in attr]
                    if set(names) != {item[field]}:
                        raise AdmissionError('normalized graph argument mismatch')
                if 'porbeagle.dtype' in attr:
                    raise AdmissionError('normalized graph argument uses unsupported porbeagle.dtype')
                has_dt = 'opentsp.dtype' in attr
                exp_dt = item.get('storage_dtype')
                if has_dt != (exp_dt is not None):
                    raise AdmissionError('normalized graph argument storage dtype mismatch')
                if has_dt and ir.StringAttr(attr['opentsp.dtype']).value != exp_dt:
                    raise AdmissionError('normalized graph argument storage dtype mismatch')
            *body, terminator = block.operations
            if terminator.operation.name != 'func.return':
                raise AdmissionError('missing normalized return')
            literals = {op.results[0]: op for op in body if op.operation.name == 'stablehlo.constant'}
            ordered = [op for op in body if op.operation.name != 'stablehlo.constant']
            ordered.extend(literals[v] for v in dict.fromkeys(terminator.operands) if v in literals)
            for i, (op, node) in enumerate(zip(ordered, graph['nodes'], strict=True)):
                edges = list(dict.fromkeys(ids[x] for x in op.operands if x not in literals))
                results = [f'node:{i}:{p}' for p in range(len(op.results))]
                semantic = (ir.StringAttr(op.attributes['name']).value
                            if op.operation.name == 'stablehlo.composite' else None)
                if (node['op'] != op.operation.name or node.get('semantic_name') != semantic or
                        edges != node['inputs'] or results != node['outputs']):
                    raise AdmissionError(f'graph operation or ordered edges disagree with normalized node {i}')
                ids.update(zip(op.results, results))
            if graph['outputs'] != [ids[x] for x in terminator.operands]:
                raise AdmissionError('graph result binding disagrees with normalized return')
    except (ir.MLIRError, ValueError, KeyError, IndexError, TypeError) as error:
        raise AdmissionError(f'invalid normalized graph: {error}') from error


def execution_record(graph):
    """Bind the verified interface to the exact ordered kernel payloads."""
    return {'abi': artifact_key({k: graph[k] for k in ('source_sha256', 'normalized_sha256', 'arguments',
            'output_names', 'output_specs', 'outputs', 'nodes', 'index_outputs')}),
            'kernels': [[graph['artifacts'][node[k]] for k in ('source', 'deployment')]
                        for node in graph['nodes']]}


_QUANTIZED_COMPOSITES = {f'{namespace}.{name}': version for namespace in ('opentsp', 'porbeagle')
    for version, name in ((1, 'quantized_linear'), (2, 'quantized_linear_dynamic'), (3, 'quantized_linear_groupwise'))}


_TRANSPORT = {'f32': 'f32', 'i32': 'i32', 'f16': 'f16', 'i8': 'i32', 'i1': 'i32'}


def _seal(data):
    import json
    return sha256(json.dumps({k: v for k, v in data.items() if k != 'contract_sha256'},
                             sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
