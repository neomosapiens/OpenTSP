# SPDX-License-Identifier: Apache-2.0
"""An independent NumPy model of the TinyStories program, compared bit for bit with the SRAM of the simulated chip.

usage: reference.py CHECKPOINT_DIR DUMP TOKEN...

DUMP comes from `tang-sim --dump`; TOKEN... are the input tokens of that run, prompt first. The model works on whole matrices and
knows nothing of stages, blocks or schedules; it shares only the order of the f32 additions with the program, which is part of the
result. A dot product of 32 lanes is one exact sum rounded once to f32; here it is an f64 sum, rounded to f32.
"""
import sys

import numpy as np

SLICES = list(range(12)) + list(range(44, 56))
STEP = 16 + len(SLICES) * 256 * 32
F16, F32, F64 = np.float16, np.float32, np.float64


def product(w, x):
    """w x in blocks of 32 columns, one f32 accumulation per block."""
    acc = None
    for j in range(0, w.shape[1], 32):
        p = (w[:, j:j + 32].astype(F64) @ x[j:j + 32].astype(F64)).astype(F32)
        acc = p if acc is None else acc + p
    return acc


def halves(v, op):
    """The tree of the vector loops over axis 0: the first half against the second, until one vector is left."""
    while len(v) > 1:
        v = op(v[:len(v) // 2], v[len(v) // 2:])
    return v[0]


def total(v):
    """The sum of 32 lanes: each superlane in ascending order, then the two superlanes."""
    s = []
    for g in (0, 16):
        acc = v[g]
        for x in v[g + 1:g + 16]:
            acc = acc + x
        s.append(acc)
    return s[0] + s[1]


def rounded(fn, v):
    return fn(v.astype(F64)).astype(F32)


def rsqrt(v):
    return rounded(lambda a: 1 / np.sqrt(a), v)


def layer_norm(x, gain, bias):
    n = F32(1 / 256)
    y = x - total(halves(x.reshape(8, 32), np.add)) * n
    var = total(halves((y * y).reshape(8, 32), np.add)) * n + F32(1e-5)
    return (y * rsqrt(var) * gain + bias).astype(F16)


class Model:
    def __init__(self, tensors):
        self.p = {k.removeprefix("transformer."): v for k, v in tensors.items()}
        self.w = {k: v.astype(F16) for k, v in self.p.items() if v.ndim == 2 and k != "wpe.weight"}
        self.k = np.zeros((8, 256, 256), F16)
        self.v = np.zeros((8, 256, 256), F16)

    def token(self, token, position, predict):
        """Yields (stage, layer, {name: value}) in program order; the last value has the next token."""
        p, w, t = self.p, self.w, position
        x = w["wte.weight"][token].astype(F32) + p["wpe.weight"][t]
        yield "embed", 0, {"x": x}
        for i in range(8):
            h = f"h.{i}."
            a = h + "attn.attention."
            y = layer_norm(x, p[h + "ln_1.weight"], p[h + "ln_1.bias"])
            yield ("norm_1", i - 1, {"x": x, "input": y}) if i else ("norm_0", 0, {"input": y})
            q, k, v = [product(w[a + n + "_proj.weight"], y) for n in "qkv"]
            yield "queries", i, {"result": np.concatenate([q, k, v])}
            q, self.k[i, t], self.v[i, t] = q.astype(F16), k.astype(F16), v.astype(F16)
            out = np.zeros(256, F32)
            for g in range(16):
                part = slice(16 * g, 16 * g + 16)
                s = (self.k[i][:, part].astype(F64) @ q[part].astype(F64)).astype(F32)
                s[t + 1:] = -np.inf
                e = rounded(np.exp, s - s.max())
                inv = rsqrt(total(halves(e.reshape(8, 32), np.add)))
                share = (e * (inv * inv)).astype(F16)
                out[part] = product(self.v[i][:, part].T, share)
            y = out.astype(F16)
            yield "join", i, {"input": y}
            o = product(w[a + "out_proj.weight"], y)
            yield "out", i, {"result": o}
            x = x + (o + p[a + "out_proj.bias"])
            y = layer_norm(x, p[h + "ln_2.weight"], p[h + "ln_2.bias"])
            yield "norm_2", i, {"x": x, "input": y}
            f = product(w[h + "mlp.c_fc.weight"], y)
            yield "expand", i, {"result": f}
            f = f + p[h + "mlp.c_fc.bias"]
            u = (f * f * F32(0.044715) + F32(1)) * f
            y = ((rounded(np.tanh, u * F32(np.sqrt(2 / np.pi))) + F32(1)) * f * F32(0.5)).astype(F16)
            yield "gelu", i, {"input": y}
            f = product(w[h + "mlp.c_proj.weight"], y)
            yield "contract", i, {"result": f}
            x = x + (f + p[h + "mlp.c_proj.bias"])
        y = layer_norm(x, p["ln_f.weight"], p["ln_f.bias"])
        yield "norm_1", 7, {"x": x, "input": y}
        if predict:
            yield "pick", 0, {"token": int(np.argmax(product(w["wte.weight"], y)))}


def read(record, slices, base, n, dtype):
    sram = np.frombuffer(record, np.uint8, offset=16).reshape(len(SLICES), 256, 32)
    planes = np.stack([sram[SLICES.index(s), base:base + n] for s in slices], -1)
    return planes.reshape(-1, len(slices)).copy().view(dtype)[:, 0]


def value(record, name, n):
    if name == "x":                                                # tinystories.Fixed.x
        return np.concatenate([read(record, (4, 5, 6, 7), 160, 4, "<f4"), read(record, (48, 49, 50, 51), 160, 4, "<f4")])
    if name == "input":
        return read(record, (47, 51), 0, n // 32, "<f2")
    return read(record, (2, 3, 7, 10), 0, n // 32, "<f4")


def compare(tensors, dump, tokens):
    """(tokens, arrays, values compared, list of differences) of a dump."""
    model, checked, values, wrong = Model(tensors), 0, 0, []
    with open(dump, "rb") as f:
        position = -1
        steps = {}
        while record := f.read(STEP):
            name, layer = record[:12].decode().strip(), int(record[12:16])
            if name == "embed":
                position += 1
                steps = {(n, i): v for n, i, v in model.token(tokens[position], position, True)}
            for key, want in steps.get((name, layer), {}).items():
                if key == "token":
                    if position + 1 < len(tokens) and tokens[position + 1] != want:
                        wrong.append(f"position {position}: next token {tokens[position + 1]}, model {want}")
                    continue
                got = value(record, key, want.size)
                bits = np.uint16 if want.dtype == F16 else np.uint32
                bad = int((got.view(bits) != want.view(bits)).sum())
                checked, values = checked + 1, values + want.size
                if bad:
                    wrong.append(f"position {position} {name} {layer} {key}: {bad} of {want.size} differ")
    return position + 1, checked, values, wrong


def main(checkpoint, dump, *tokens):
    from tinystories import load
    count, checked, values, wrong = compare(load(checkpoint), dump, [int(t) for t in tokens])
    print(f"{count} tokens, {checked} arrays, {values} values: {len(wrong)} differ")
    print("\n".join(wrong[:12]))
    return bool(wrong) or not checked


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
