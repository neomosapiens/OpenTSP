"""Machine-model check of the MXM path (east plane 2, f16): install a 160 x 320 block with 20 LW + IW,
ABC on an f16 activation, ACC (replace) out on the W row, store in east quad 0; must equal
tile_ref.matvec bit for bit.

Weight layout (assembly.md "LW row order", "Striping over slices"): row 8j + i of the block is the
stream pair (2i, 2i + 1) of the j-th LW; plane k (k = 0 low byte, 1 high byte) of that row is word
BASE + j of slice WS[2i + k], WS = east quads 0..3 (slices 44..59, E-row gaps 24..27). The east MXM
reads the E row at gap 43: a read dispatched at d from gap g is there at d + 5 + (43 - g).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tspc import iss, tile_ref as T  # noqa: E402

GAP = lambda s: (24 + (s - 44) // 4) if s >= 44 else (18 - s // 4)   # noqa: E731  E-row gap of a slice
WS = list(range(44, 60))
XS = [60, 61]                     # the activation: east quad 4, gap 28
BASE, XA, OUT = 0x100, 0x40, 0x30
L0 = 100                          # first LW


def program(rows):
    lws = (rows + 7) // 8
    b = {}

    def at(c, q, ins):
        b.setdefault(c, []).append(f"  {q}: {ins}")
    for j in range(lws):
        L = L0 + j
        for st, s in enumerate(WS):
            at(L - 5 - (43 - GAP(s)), f"MEM[{s}]", f"read {BASE + j:#x}, E:{st}, 0x0")
        at(L, "MXM[2].LW", "lw.f16 E:0")
    IW = L0 + lws - 1 + 20
    at(IW, "MXM[2].LW", "iw.f16")
    A = IW + 1
    for k, s in enumerate(XS):
        at(A - 5 - (43 - GAP(s)), f"MEM[{s}]", f"read {XA:#x}, E:{16 + k}, 0x0")
    at(A, "MXM[2].ABC", "abc.f16 E:16")
    C = A + 20
    at(C, "MXM[2].ACC", "acc.f32 W:0, replace, 0")
    # ACC commits at C + 20 at gap 2 of the W row; east quad 0 is at W-row gap 18
    Wc = C + 20 + (18 - 2)
    for k in range(4):
        at(Wc, f"MEM[{44 + k}]", f"write {OUT:#x}, W:{k}, 0x0")
    text = ".arch opentsp-tsa\n.profile ref\n.section text\n"
    for c in sorted(b):
        text += f"bundle @cycle={c} {{\n" + "\n".join(b[c]) + "\n}\n"
    return text


def main():
    asm = sys.argv[1]
    rng = np.random.default_rng(1)
    for rows in (160, 128):
        W = (rng.standard_normal((rows, 320)) * 0.05).astype(np.float16)
        x = rng.standard_normal(320).astype(np.float16)
        m = iss.Machine()
        for r in range(rows):
            j, i = divmod(r, 8)
            lo, hi = iss.planes(W[r])
            m.write_words(WS[2 * i], BASE + j, lo)
            m.write_words(WS[2 * i + 1], BASE + j, hi)
        m.write_vec(XS, XA, x)
        res = m.run(iss.assemble(program(rows), asm))
        y = m.read_vec([44, 45, 46, 47], OUT, np.float32)
        want = T.matvec(W, x)
        print(f"rows {rows}: cycles {res[1]}, ISS == tile_ref.matvec: {np.array_equal(y.view(np.uint32), want.view(np.uint32))}")


if __name__ == "__main__":
    main()
