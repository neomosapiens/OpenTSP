"""Nearest sampling uses the true side of each half-integer, including reflected ties."""
from fractions import Fraction

import numpy as np
from onnx import helper as h

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for align, padding in ((0, "reflection"), (1, "reflection"), (0, "border"), (0, "zeros")):
        graph = model([h.make_node("GridSample", ["x", "g"], ["out"], align_corners=align,
                                   padding_mode=padding, mode="nearest")],
                      [tensor("x", [2, 2, 4]), tensor("g", [2, 8, 1])], [tensor("out", [2, 2, 8])], version=21)
        samples = []
        for change in (-1, 0, 1):
            grid = np.arange(-8, 8).astype(np.float32).reshape(2, 8, 1) / 2
            if change:
                grid = np.nextafter(grid, np.float32(change * np.inf))
            x = np.arange(16, dtype=np.float32).reshape(2, 2, 4) - 4 + change
            x[1, 0, 0] = -0.
            result = np.zeros((2, 2, 8), np.float32)
            for b in range(2):
                for t, value in enumerate(grid[b, :, 0]):
                    index = round((Fraction(float(value)) * (4 - align) + 3) / 2)
                    if padding == "reflection":
                        period = 2 * (4 - align)
                        index %= period
                        if index >= 4:
                            index = period - index - (1 - align)
                    if padding == "border":
                        index = min(max(index, 0), 3)
                    if 0 <= index < 4:
                        result[b, :, t] = x[b, :, index]
            samples.append((dict(x=x, g=grid), dict(out=result), None))
        yield f"{align}-{padding}", graph, samples


if __name__ == "__main__":
    run(cases(), {"0-reflection", "1-reflection", "0-border", "0-zeros"})
