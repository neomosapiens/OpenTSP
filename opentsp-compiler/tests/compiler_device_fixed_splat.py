"""A declared output extent remains a live device guard, including zero volume."""
import numpy as np
from compiler_device_exact import run
from compiler_upstream_execution import inventory


def cases():
    for name, group, graph, (xs, ys) in inventory():
        if group != "numeric" or graph.graph.node[0].op_type != "ConstantOfShape":
            continue
        shape, = xs
        key = graph.graph.input[0].name
        expected = {graph.graph.output[0].name: ys[0]}
        bad = np.asarray(shape, np.int64).copy()
        bad[0] += 2**32
        yield name, graph, [({key: shape}, expected, 0), ({key: bad}, expected, 2)]


if __name__ == "__main__":
    inputs = list(cases())
    assert len(inputs) == 9
    run(inputs, {r[0] for r in inputs}, codes={"success": 0, "invalid_shape": 2})
