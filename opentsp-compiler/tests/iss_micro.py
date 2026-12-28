"""Machine-model check: a hand-scheduled f32 add (the code shape tspc's v0 scheduler emits), assembled
with ots-asm and run on the ISS, must equal tile_ref.add bit for bit.

  a: west quad 0 (slices 0..3), addr 0x10 -> E row streams 0..3 (gap 18)
  b: west quad 1 (slices 4..7), addr 0x10 -> E row streams 4..7 (gap 17)
  c = a + b on VXM[0] (gap 21), written to E:8..11 -> east quad 0 (slices 44..47, gap 24), addr 0x20
Timing (ref): MEM d_func 5; VXM d_func 5, d_skew 2. A read dispatched at d from gap g is at gap 21 at
d + 5 + (21 - g); the VXM dispatched at v reads at v + 2; it commits at v + 5, reaching gap 24 at v + 8.
"""
import os
import sys
import argparse
import shutil

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tspc import iss, tile_ref as T  # noqa: E402

V = 40
RA = V + 2 - 5 - (21 - 18)      # quad 0 at gap 18
RB = V + 2 - 5 - (21 - 17)      # quad 1 at gap 17
W = V + 5 + (24 - 21)

PROG = f""".arch opentsp-tsa
.profile ref
.section text
bundle @cycle={RB} {{
""" + "".join(f"  MEM[{4 + k}]: read 0x10, E:{4 + k}, 0x0\n" for k in range(4)) + f"""}}
bundle @cycle={RA} {{
""" + "".join(f"  MEM[{k}]: read 0x10, E:{k}, 0x0\n" for k in range(4)) + f"""}}
bundle @cycle={V} {{
  VXM[0]: add.f32 E:8, E:0, E:4
}}
bundle @cycle={W} {{
""" + "".join(f"  MEM[{44 + k}]: write 0x20, E:{8 + k}, 0x0\n" for k in range(4)) + "}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asm")
    asm = parser.parse_args().asm
    if not shutil.which(asm):
        parser.error(f"missing assembler: {asm}")
    elf = iss.assemble(PROG, asm)
    m = iss.Machine()
    rng = np.random.default_rng(0)
    a = rng.standard_normal(320).astype(np.float32)
    b = rng.standard_normal(320).astype(np.float32)
    m.write_vec([0, 1, 2, 3], 0x10, a)
    m.write_vec([4, 5, 6, 7], 0x10, b)
    res = m.run(elf)
    if isinstance(res, tuple) and len(res) >= 3 and res[2]:
        raise AssertionError(f"ISS emitted diagnostics: {res[2]}")
    c = m.read_vec([44, 45, 46, 47], 0x20, np.float32)
    # The source arithmetic oracle must not share tile_ref's implementation.
    want = np.add(a, b, dtype=np.float32)
    np.testing.assert_array_equal(T.add(a, b).view(np.uint32), want.view(np.uint32))
    print("cycles/result:", res[1] if isinstance(res, tuple) else res)
    np.testing.assert_array_equal(c.view(np.uint32), want.view(np.uint32))
    print("ISS == independent f32 add oracle: True")


if __name__ == "__main__":
    main()
