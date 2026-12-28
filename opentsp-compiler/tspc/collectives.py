"""Construct reusable static collective IR modules without scheduler internals.

Each emitter returns a complete ``module`` with a ``func.func @tile``. Arguments
and results are rank-one, equally typed f16/f32 vectors. ``chips`` order defines
rank order. Compile the returned text with tspc-opt, then tspc-sched --system.
The selected machine must support ``lanes`` and the allocated topology/chip IDs.

This is a static IR construction API. It has no communicator, asynchronous work
handle, dynamically sized buffers, runtime transport, or relocatable kernel ABI.
"""

__all__ = ["all_reduce", "reduce_scatter", "all_gather", "all_to_all"]

_ALGORITHMS = {"all_reduce": ("auto", "one_shot", "two_phase", "tree"),
               "reduce_scatter": ("auto", "direct", "tree"),
               "all_gather": ("auto", "direct", "tree"),
               "all_to_all": ("auto", "direct")}


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def describe(op, chips, vectors, lanes, dtype, algorithm="auto", *, kind=None, tree=None, counts=None):
    if op not in _ALGORITHMS:
        raise ValueError(f"op must be one of {tuple(_ALGORITHMS)}")
    chips = tuple(chips)
    if not chips or any(type(chip) is not int or chip < 0 for chip in chips) or len(set(chips)) != len(chips):
        raise ValueError("chips must be nonempty, unique nonnegative integer IDs in rank order")
    _integer(vectors, "vectors")
    _integer(lanes, "lanes")
    if dtype not in ("f16", "f32"):
        raise ValueError("static collective vectors support only f16/f32")
    if algorithm not in _ALGORITHMS[op]:
        raise ValueError(f"{op} algorithm must be one of {_ALGORITHMS[op]}")
    attributes = f"chips [{', '.join(map(str, chips))}]"
    if op in ("all_reduce", "reduce_scatter"):
        kind = "add" if kind is None else kind
        tree = "balanced" if tree is None else tree
        if kind not in ("add", "max") or tree not in ("linear", "balanced"):
            raise ValueError("reduction kind must be add/max and tree linear/balanced")
        attributes += f' kind "{kind}" tree "{tree}"'
    elif kind is not None or tree is not None:
        raise ValueError(f"{op} does not accept kind or tree")
    if counts is not None:
        if op not in ("reduce_scatter", "all_gather"):
            raise ValueError(f"{op} does not accept counts")
        counts = tuple(counts)
        if (len(counts) != len(chips) or any(type(count) is not int or count < 0 for count in counts)
                or sum(counts) != vectors):
            raise ValueError("counts must be nonnegative integer ownership counts, one per rank, summing to vectors")
        attributes += f" counts [{', '.join(map(str, counts))}]"
    attributes += f' algo "{algorithm}"'
    ranks = len(chips)
    inputs, outputs = {"all_reduce": (ranks * vectors, ranks * vectors),
                       "reduce_scatter": (ranks * vectors, vectors),
                       "all_gather": (vectors, ranks * vectors),
                       "all_to_all": (ranks * ranks * vectors, ranks * ranks * vectors)}[op]
    return attributes, inputs, outputs


def _module(op, chips, vectors, lanes, dtype, algorithm, **kwargs):
    attributes, inputs, outputs = describe(op, chips, vectors, lanes, dtype, algorithm, **kwargs)
    vector = f"vector<{lanes}x{dtype}>"
    parameters = ", ".join(f"%a{i}: {vector}" for i in range(inputs))
    operands = ", ".join(f"%a{i}" for i in range(inputs))
    returns = ", ".join(f"%r#{i}" for i in range(outputs)) if outputs > 1 else "%r"
    input_types, output_types = ", ".join([vector] * inputs), ", ".join([vector] * outputs)
    result = f"%r:{outputs}" if outputs > 1 else "%r"
    return (f"module {{\n  func.func @tile({parameters}) -> ({output_types}) {{\n"
            f"    {result} = tsp_part.{op} {operands} {attributes} : ({input_types}) -> ({output_types})\n"
            f"    return {returns} : {output_types}\n  }}\n}}\n")


def all_reduce(chips, vectors, *, lanes, dtype="f32", kind="add", tree="balanced", algorithm="auto"):
    """Reduce ``vectors`` per rank and return the reduction at every rank.

    Input/output order is ``[rank][vector]``. The reduction tree fixes floating
    point evaluation order; changing chip order may change rounded sums.
    """
    return _module("all_reduce", chips, vectors, lanes, dtype, algorithm, kind=kind, tree=tree)


def reduce_scatter(chips, vectors, *, lanes, dtype="f32", kind="add", tree="balanced", counts=None, algorithm="auto"):
    """Reduce ``vectors`` per rank into ``vectors`` total results.

    Inputs are ``[rank][vector]``. Results are the contiguous reduced segments
    owned by each rank, with optional explicit per-rank vector ``counts``.
    Zero-count ranks are allowed; zero total vectors are rejected.
    """
    return _module("reduce_scatter", chips, vectors, lanes, dtype, algorithm,
                   kind=kind, tree=tree, counts=counts)


def all_gather(chips, vectors, *, lanes, dtype="f32", counts=None, algorithm="auto"):
    """Replicate ``vectors`` total owned input vectors at every rank.

    Inputs concatenate per-rank contiguous segments described by ``counts``;
    outputs are ``[destination rank][input vector]``. Absent counts use the
    native dialect's deterministic partition of the total vector count.
    """
    return _module("all_gather", chips, vectors, lanes, dtype, algorithm, counts=counts)


def all_to_all(chips, vectors, *, lanes, dtype="f32", algorithm="auto"):
    """Transpose ``vectors`` per ordered rank pair.

    Input order is ``[source][destination][vector]``; result order is
    ``[destination][source][vector]``. Counts are fixed and equal per pair.
    """
    return _module("all_to_all", chips, vectors, lanes, dtype, algorithm)
