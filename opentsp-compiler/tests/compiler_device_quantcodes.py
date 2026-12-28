"""Expose every A8 decision at the output with a full set of unit basis weights."""
import torch

from compiler_device_serving import capture, run


def basis():
    # Every dynamic group contains a fixed extremum, so known powers
    # of two determine the scale independently of the code under test.
    for name in ("quantized_linear", "quantized_linear_dynamic", "quantized_linear_groupwise"):
        for scale in (1., .25, 2.**-120):
            x = torch.tensor([[127., 2.5, -3.5, 5.5, -127., 126.5, -126.5, -.5],
                              [-127., 1.5, -2.5, .5, 127., -125.5, 11.5, 12.5]]) * scale
            weights = torch.eye(8, dtype=torch.int8)
            scales = torch.full((2, 8), 1/scale)
            fixed = [torch.tensor([scale, 1/scale])] if name == "quantized_linear" else []
            step, inputs = capture("opentsp", name, [x, weights, scales, *fixed, 4])
            assert torch.equal(step(*inputs), torch.round(x / scale))
            yield f"basis/{name}/{scale}", "export", step, inputs


def neighbors(step, inputs):
    x = inputs[0]
    yield inputs
    for sign in (-1, 1):
        changed = x.nextafter(torch.full_like(x, sign * torch.inf))
        changed[:, ::4] = x[:, ::4]
        yield changed, *inputs[1:]


if __name__ == "__main__":
    run(basis(), 9, neighbors)
