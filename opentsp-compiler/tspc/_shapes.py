"""Specialize static ONNX tensor shapes without losing global equalities."""


def bind_dimensions(model, input_shapes):
    given = input_shapes or {}
    if set(given) - {value.name for value in model.graph.input}:
        raise ValueError("ONNX input_shapes names do not match graph inputs")
    symbols = {}
    for value in model.graph.input:
        if value.name in given:
            shape = given[value.name]
            if len(shape) != len(value.type.tensor_type.shape.dim) or any(
                type(d) is not int or d < 0 for d in shape
            ):
                raise ValueError(f"invalid ONNX shape specialization for {value.name!r}")
            for old, dim in zip(value.type.tensor_type.shape.dim, shape):
                if old.HasField("dim_value") and old.dim_value != dim:
                    raise ValueError(
                        f"ONNX shape specialization contradicts fixed dimension of {value.name!r}"
                    )
                if old.dim_param and symbols.setdefault(old.dim_param, dim) != dim:
                    raise ValueError(f"conflicting ONNX shape bindings for {old.dim_param!r}")
                old.dim_value = dim
    # Bind every remaining occurrence (including Sequence/Optional/Map element types and nested
    # GraphProto subgraphs such as If/Loop/Scan per ONNX 1.23.2 docs/IR.md L392-L398)
    # before inference can replace an equality constraint with an otherwise valid broadcast.
    def _bind_type_proto(tp):
        if tp.HasField("tensor_type"):
            for dim in tp.tensor_type.shape.dim:
                if dim.dim_param in symbols:
                    dim.dim_value = symbols[dim.dim_param]
        elif tp.HasField("sequence_type") and tp.sequence_type.HasField("elem_type"):
            _bind_type_proto(tp.sequence_type.elem_type)
        elif tp.HasField("optional_type") and tp.optional_type.HasField("elem_type"):
            _bind_type_proto(tp.optional_type.elem_type)
        elif tp.HasField("map_type") and tp.map_type.HasField("value_type"):
            _bind_type_proto(tp.map_type.value_type)

    def _bind_graph(graph):
        for value in (*graph.input, *graph.value_info, *graph.output):
            _bind_type_proto(value.type)
        for node in graph.node:
            for attr in node.attribute:
                if attr.HasField("g"):
                    _bind_graph(attr.g)
                for sub in attr.graphs:
                    _bind_graph(sub)

    if symbols:
        _bind_graph(model.graph)
