"""Generate the machine descriptions of tspc (compiler/machines/<profile>.json): every fact of an OpenTSP profile
the compiler, the L1 interpreter and the runtime use, read from OpenTSP's own tables (opentsp_tools.profile /
stations / the reference assembler), so neither the C++ passes nor the Python side carry hand-copied numbers.

One file per profile of opentsp-arch-spec/config (ref, mini, and tang138k when present) and config/test (the variants). The C++ tools load
one with --machine; tspc/machine.py loads the same file.

usage (OpenTSP Python packages on PYTHONPATH): gen_machine.py OUTDIR [PROFILE ...]   (default: every profile)
"""
import glob
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

from opentsp_tools import profile, refasm, stations

VXM_OPS = ["add", "sub", "mul", "max", "min", "exp", "log", "rsqrt", "tanh", "select", "mask", "neg", "abs", "relu",
           "and", "or", "xor", "not", "cmp", "reduce", "conv_f32_f16", "conv_f16_f32", "conv_f16_i8", "conv_f32_i8",
           "conv_i8_f16", "conv_i8_f32", "conv_i32_i8", "conv_i8_i32", "convert", "add_mod", "sub_mod", "mul_mod",
           "add_sat", "sub_sat", "mul_sat"]
OTHER_OPS = ["read", "write", "gather", "scatter", "ifetch", "ifetchm", "lw", "iw", "iws", "abc", "acc", "shift",
             "permute", "distribute", "transpose", "rotate", "selects", "loadmap", "loadmapwide", "send", "receive",
             "nop"]


def timing(p, name, dtype=None):
    for args in ((name, dtype) if dtype else (name,), (f"{name}.{dtype}",) if dtype else ()):
        if not args:
            continue
        try:
            f, s = p.timing(*args)[:2]
            return [int(f), int(s)]
        except Exception:
            continue
    try:                                         # an entry the profile gives no typed row for
        f, s = p.timing(name, "")[:2]
        return [int(f), int(s)]
    except Exception:
        return None


def describe(name):
    p = profile.load(name)
    tsp = refasm.load()
    cfg = p.cfg
    m = {"profile": p.name, "asm_name": p.asm_name, "is_test": bool(p.is_test),
         "source": "opentsp-arch-spec/" + p.path.split("opentsp-arch-spec/")[-1],
         "superlanes": p.superlanes, "vlanes": p.vlanes, "streams": p.streams,
         "slices_per_hemisphere": p.slices_per_hemisphere, "positions": p.positions,
         "words": p.words, "bank_bit": p.bank_bit, "addr_bits": p.addr_bits,
         "mxm": cfg["mxm"], "layout": cfg["layout"], "icu": cfg["icu"], "c2c": cfg["c2c"], "host": cfg["host"],
         "extensions": cfg.get("extensions", []),
         "sxm_map_ready": int(cfg["timing"]["sxm_map_ready"]),
         "abc_occupancy_f16": int(cfg["timing"]["mxm_abc"].get("occupancy_f16", 1)),
         "iq_units": cfg["icu"]["iq_depth"] // 4, "fetch_block": p.vlanes // 2,
         "fetch_rate": cfg["icu"]["fetch_bytes_per_cycle"] // 4, "fetch_latency": cfg["icu"]["fetch_latency"],
         "nop_max": tsp.NOP_MAX}
    t = {}
    for op in OTHER_OPS:
        v = timing(p, op)
        if v:
            t[op] = v
    for op in VXM_OPS:
        # Convert timing is keyed by its source type, including FP8. Falling
        # back to the f32 row is incorrect when that row has an override.
        dtypes = ("f32", "f16", "i32", "i8", "u8", "e4m3") if op == "convert" else ("f32", "f16", "i32", "i8", "u8")
        for dt in dtypes:
            v = timing(p, op, dt)
            if v:
                t[f"{op}.{dt}"] = v
    m["timing"] = t
    queues = []
    for q in range(144):
        try:
            qn = tsp.queue_name(q)
        except Exception:
            continue
        g = []
        for row in "EW":
            for kind in ("read", "write"):
                try:
                    v = stations.gap(p, q, row, kind)
                except Exception:
                    v = None
                g.append(-1 if v is None else int(v))
        queues.append([q, qn] + g)
    # The sequencer belongs to the board package, outside ISA 0.1.
    if p.name == "tang138k":
        m["external_io"] = "indexed-dma-v1"
        m["profile_sha256"] = sha256(Path(p.path).read_bytes()).hexdigest()
        # Xlb3 calibration from tools/calibrate_indexed.py. Free quads,
        # first IWS, ACC delay, fetch phase and one slice per IWS stream.
        m["stream_placement"] = dict(ingress="EWEE", assignment=[
            8, 48, 66, 31, 25, 55, 52, 0, 53, 45, 44, 46, 1, 3, 54, 6, 5, 4, 47, 2, 7,
        ])
    m["queues"] = queues          # id, name, E read, E write, W read, W write (-1: no station; an absent slice: all -1)
    return m


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    names = sys.argv[2:]
    if not names:
        root = os.path.dirname(profile.load("ref").path)
        names = ["ref", "mini"]
        if os.path.isfile(os.path.join(root, "tang138k.json")):
            names.append("tang138k")
        names += ["test/" + os.path.basename(f)[:-5] for f in sorted(glob.glob(os.path.join(root, "test", "*.json")))]
    for n in names:
        try:
            m = describe(n)
        except Exception as e:                   # a profile OpenTSP's tools refuse
            print(f"skip {n}: {e}", file=sys.stderr)
            continue
        path = os.path.join(out, n.replace("/", "_") + ".json")
        with open(path, "w") as f:
            json.dump(m, f, indent=1)
        print(path)


if __name__ == "__main__":
    main()
