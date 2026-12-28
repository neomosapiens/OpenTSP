"""Batched matrix determinants with partial pivoting, empty domains and float precision."""
from fractions import Fraction
import numpy as np
from onnx import helper as h, TensorProto as T
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def exact_det(mat):
    n = len(mat)
    if n == 0:
        return Fraction(1)
    a = [[Fraction(float(v)) for v in row] for row in mat]
    det = Fraction(1)
    for k in range(n):
        piv = max(range(k, n), key=lambda r: abs(a[r][k]))
        if a[piv][k] == 0:
            return Fraction(0)
        if piv != k:
            a[k], a[piv] = a[piv], a[k]
            det = -det
        det *= a[k][k]
        for r in range(k + 1, n):
            ratio = a[r][k] / a[k][k]
            for c in range(k + 1, n):
                a[r][c] -= ratio * a[k][c]
    return det


def cases():
    dtypes = [
        ("f16", T.FLOAT16, np.float16, 11),
        ("f32", T.FLOAT, np.float32, 24),
        ("f64", T.DOUBLE, np.float64, 53),
    ]
    for tag, onnx_ty, np_ty, prec in dtypes:
        eps = 2.0 ** (-prec)
        m_swap = [[0, 1], [1, 0]]
        m_sing = [[1, 2], [2, 4]]
        m_piv = [[eps, 1], [1, 1]]
        m_diag = [[2, 0], [0, -3]]
        batch2 = np.array([m_swap, m_sing, m_piv, m_diag], dtype=np_ty)
        y2 = np.array([float(exact_det(m)) for m in batch2], dtype=np_ty)
        g2 = model([h.make_node("Det", ["x"], ["y"])],
                   [tensor("x", [4, 2, 2], onnx_ty)], [tensor("y", [4], onnx_ty)], version=21)
        yield f"{tag}-2x2", g2, [(dict(x=batch2), dict(y=y2), None)]

        # 3x3 batched: permutation, rank-deficient power-of-two rows, general integer pivots.
        batch3 = np.array([
            [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
            [[1, 2, 3], [2, 4, 6], [7, 8, 9]],
            [[2, 1, -1], [-4, 1, 2], [0, 3, -1]],
        ], dtype=np_ty)
        y3 = np.array([float(exact_det(m)) for m in batch3], dtype=np_ty)
        g3 = model([h.make_node("Det", ["x"], ["y"])],
                   [tensor("x", [3, 3, 3], onnx_ty)], [tensor("y", [3], onnx_ty)], version=21)
        yield f"{tag}-3x3", g3, [(dict(x=batch3), dict(y=y3), None)]

    # 4x4, 1x1, 0x0 and empty batch checks on f32 and f64.
    for tag, onnx_ty, np_ty in [("f32", T.FLOAT, np.float32), ("f64", T.DOUBLE, np.float64)]:
        m4 = np.array([
            [[0, 2, 1, 0], [1, 0, 3, -1], [0, 0, 2, 4], [0, 0, 1, 5]],
            [[1, 2, 0, 1], [0, 1, 1, 0], [2, 4, 0, 2], [2, 0, 1, 3]],
        ], dtype=np_ty)
        y4 = np.array([float(exact_det(m)) for m in m4], dtype=np_ty)
        yield f"{tag}-4x4", model([h.make_node("Det", ["x"], ["y"])],
                                  [tensor("x", [2, 4, 4], onnx_ty)], [tensor("y", [2], onnx_ty)], version=21), [
            (dict(x=m4), dict(y=y4), None)
        ]

        m1 = np.array([[[-7.5]], [[0.0]], [[3.25]]], dtype=np_ty)
        y1 = np.array([-7.5, 0.0, 3.25], dtype=np_ty)
        yield f"{tag}-1x1", model([h.make_node("Det", ["x"], ["y"])],
                                  [tensor("x", [3, 1, 1], onnx_ty)], [tensor("y", [3], onnx_ty)], version=21), [
            (dict(x=m1), dict(y=y1), None)
        ]

        m0 = np.empty((2, 0, 0), dtype=np_ty)
        y0 = np.array([1.0, 1.0], dtype=np_ty)
        yield f"{tag}-0x0", model([h.make_node("Det", ["x"], ["y"])],
                                  [tensor("x", [2, 0, 0], onnx_ty)], [tensor("y", [2], onnx_ty)], version=21), [
            (dict(x=m0), dict(y=y0), None)
        ]

        me = np.empty((0, 2, 2), dtype=np_ty)
        ye = np.empty((0,), dtype=np_ty)
        yield f"{tag}-empty", model([h.make_node("Det", ["x"], ["y"])],
                                    [tensor("x", [0, 2, 2], onnx_ty)], [tensor("y", [0], onnx_ty)], version=21), [
            (dict(x=me), dict(y=ye), None)
        ]


if __name__ == "__main__":
    names = {f"{t}-{k}" for t in ("f16", "f32", "f64") for k in ("2x2", "3x3")} | {
        f"{t}-{k}" for t in ("f32", "f64") for k in ("4x4", "1x1", "0x0", "empty")
    }
    run(cases(), names)
