"""A rank-preserving path shares its volume constraint with its source."""
import numpy as np
from onnx import helper as h, TensorProto as T
from compiler_onnx_import_check import model, tensor
from compiler_device_exact import run


def cases():
    for name in ("join", "independent"):
        inputs = [tensor("x", [6]), tensor("p", [2], T.INT64)]
        nodes = [h.make_node("Reshape", ["x", "p"], ["a"])]
        if name == "independent":
            inputs.append(tensor("q", [2], T.INT64))
            nodes.append(h.make_node("Reshape", ["x", "q"], ["b"]))
        nodes.extend([h.make_node("Neg", ["b" if name == "independent" else "a"], ["negative"]),
                      h.make_node("Cast", ["negative"], ["half"], to=T.FLOAT16),
                      h.make_node("CastLike", ["half", "x"], ["restored"]),
                      h.make_node("Sub", ["a", "restored"], ["out"])])
        graph = model(nodes, inputs, [tensor("out", [None, None])])
        samples = []
        for width in (1, 2, 3, 6):
            x = np.arange(6, dtype=np.float32) - width
            dims = [width, 6 // width]
            args = dict(x=x, p=np.array(dims, np.int64))
            other = dims
            if name == "independent":
                other = dims[::-1] if width in (1, 6) else dims
                args["q"] = np.array(other, np.int64)
            samples.append((args, dict(out=x.reshape(dims) + x.reshape(other)), 0))
        yield name, graph, samples


if __name__ == "__main__":
    run(cases(), {"join", "independent"}, codes={"success": 0, "invalid_shape": 2},
        varying=lambda name, _: {0: ([-1, -1], 6 if name == "join" else 36)})
