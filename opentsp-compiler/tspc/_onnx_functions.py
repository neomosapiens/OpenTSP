"""Expand standard ONNX functions while preserving the compiler's primitive ops."""

def expand_schema_functions(model, primitive_ops):
    import onnx
    from onnx import defs, helper, inliner
    versions = {item.domain: item.version for item in model.opset_import}

    def _opset_for(domain):
        if domain in versions:
            return versions[domain]
        if domain == '':
            return versions.get('ai.onnx')
        if domain == 'ai.onnx':
            return versions.get('')
        return None

    functions = []
    for node in model.graph.node:
        if node.domain not in ('', 'ai.onnx') or node.op_type in primitive_ops:
            continue
        ver = _opset_for(node.domain)
        if ver is None:
            continue
        schema_domain = '' if node.domain == 'ai.onnx' else node.domain
        try:
            schema = defs.get_schema(node.op_type, ver, schema_domain)
        except defs.SchemaError:
            continue
        if schema.has_function or schema.has_context_dependent_function:
            functions.append({'op_type': node.op_type, 'opset': ver})
            present = {attribute.name for attribute in node.attribute}
            for name, attribute in schema.attributes.items():
                default = attribute.default_value
                if name not in present and default.type != onnx.AttributeProto.UNDEFINED:
                    node.attribute.append(default)
    if not functions:
        return model, []
    onnx.checker.check_model(model)
    known = {value.name: value.type for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]
             if value.type.HasField('tensor_type') and value.type.tensor_type.elem_type}
    # ONNX's inliner needs initializer types in value_info. Initializers alone
    # are insufficient, even when the public graph has complete input types.
    for value in model.graph.initializer:
        if value.name not in known:
            info = helper.make_tensor_value_info(value.name, value.data_type, value.dims)
            model.graph.value_info.append(info)
            known[value.name] = info.type
    # Some schema shape-inference implementations omit a function's output type.
    # Type-variable binding is sufficient for a context-dependent function body;
    # actual dimensions are still inferred from primitives by the tensor emitter.
    for node in model.graph.node:
        ver = _opset_for(node.domain)
        if ver is None:
            continue
        schema_domain = '' if node.domain == 'ai.onnx' else node.domain
        try:
            schema = defs.get_schema(node.op_type, ver, schema_domain)
        except defs.SchemaError:
            continue
        bindings = {}
        for index, name in enumerate(node.input):
            parameter = schema.inputs[min(index, len(schema.inputs)-1)] if schema.inputs else None
            if parameter and name in known:
                bindings[parameter.type_str] = known[name]
        for index, name in enumerate(node.output):
            if not name or name in known or index >= len(schema.outputs):
                continue
            source = bindings.get(schema.outputs[index].type_str)
            if source is not None:
                value = onnx.ValueInfoProto(name=name)
                # A shared type variable promises an element type, not an equal
                # shape. Copying the shape would miscompile shape-changing ops.
                value.type.tensor_type.elem_type = source.tensor_type.elem_type
                model.graph.value_info.append(value)
                known[name] = value.type
    preserved = [(domain, name) for domain in ('', 'ai.onnx') for name in primitive_ops]
    try:
        expanded = inliner.inline_selected_functions(model, preserved, exclude=True, inline_schema_functions=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError('standard ONNX function expansion requires typed inputs and ONNX schema inlining support') from error
    return expanded, functions
