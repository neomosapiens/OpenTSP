# SPDX-License-Identifier: Apache-2.0
"""One actual GPT-Neo TinyStories-8M step with 16 state in/out pairs, greedy, position limit 256.

ONNX opset 18. Matrix operands are fp16 values carried in fp32. This defines a
portable functional graph, it does not promise the FPGA's reduction order.
"""
import argparse
from pathlib import Path
import hashlib
import numpy as np
import onnx
from onnx import helper as H, TensorProto as T, numpy_helper as NH


class Graph:
    def __init__(self):
        self.nodes, self.inputs, self.outputs, self.initializers, self.names = [], [], [], [], set()
        self.prefix = 'step'

    def op(self, kind, *args, out=None, **attrs):
        name = out or f'{self.prefix}_{len(self.nodes)}_{kind}'
        self.nodes.append(H.make_node(kind, list(args), [name], name=name, **attrs))
        return name

    def arg(self, name, ty, shape):
        self.inputs.append(H.make_tensor_value_info(name, ty, shape))
        return name

    def const(self, name, value):
        if name not in self.names:
            self.initializers.append(NH.from_array(np.asarray(value), name))
            self.names.add(name)
        return name

    def shape(self, x, *dims):
        return self.op('Reshape', x, self.const('shape_' + '_'.join(map(str, dims)), np.array(dims, np.int64)))

    def add_result(self, name, ty, shape):
        self.outputs.append(H.make_tensor_value_info(name, ty, shape))

    def model(self):
        graph = H.make_graph(self.nodes, 'TinyStories8M_GPTNeo_step', self.inputs, self.outputs, self.initializers)
        model = H.make_model(graph, opset_imports=[H.make_opsetid('', 18)], producer_name='opentsp-tang138k-experiment')
        onnx.checker.check_model(model, full_check=True)
        return model


def build(weights, include_head=True, depth=8, vocab=50257, window=256, logits=False):
    g = Graph()
    op = g.op
    const = g.const
    token = g.arg('token', T.INT32, [1])
    pos = g.arg('position', T.INT32, [1])

    def weight(n):
        w = weights[n][:vocab] if n == 'wte.weight' else weights[n]
        return const(n, w.astype(np.float32, copy=False))

    def real(n):
        return const('scalar_' + str(n), np.float32(n))

    def half(x, name=None):
        return op('Cast', x, to=T.FLOAT16, out=name)

    def widen(x):
        return op('Cast', x, to=T.FLOAT)

    def round16(x):
        return widen(half(x))

    def linear(x, n):
        return op('Gemm', x, weight(n+'.weight'), transB=1)

    def reduce(opname, x):
        return op(opname, x, const('last_axis', np.array([-1], np.int64)), keepdims=1)

    def invsqrt(x):
        return op('Div', real(1.), op('Sqrt', x))

    def norm(x, n):
        y = op('Sub', x, reduce('ReduceMean', x))
        var = op('Add', reduce('ReduceMean', op('Mul', y, y)), real(1.e-5))
        s = op('Mul', op('Mul', y, invsqrt(var)), weight(n+'.weight'))
        return round16(op('Add', s, weight(n+'.bias')))

    x = op('Add', op('Gather', weight('wte.weight'), token, axis=0),
           op('Gather', weight('wpe.weight'), pos, axis=0))
    indexes = const('positions', np.arange(window, dtype=np.int32))
    update = g.shape(op('Equal', indexes, pos), 1, window, 1)
    keep = g.shape(op('LessOrEqual', indexes, pos), 1, 1, window)
    state = [16, window, 16]
    for i in range(depth):
        h = g.prefix = f'h.{i}.'
        att = h+'attn.attention.'
        y = norm(x, h+'ln_1')
        q, k, v = [half(g.shape(linear(y, att+n+'_proj'), 16, 1, 16)) for n in 'qkv']
        both = []
        for key, val in zip(('k','v'), (k,v)):
            old = g.arg(f'{key}{i}', T.FLOAT16, state)
            name = f'updated_{key}{i}'
            both.append(op('Where', update, val, old, out=name))
            g.add_result(name, T.FLOAT16, state)
        keys, values = both
        scores = op('MatMul', widen(q), op('Transpose', widen(keys), perm=[0,2,1]))
        masked = op('Where', keep, scores, real(-np.inf))
        ex = op('Exp', op('Sub', masked, reduce('ReduceMax', masked)))
        inv = invsqrt(reduce('ReduceSum', ex))
        attn = round16(op('Mul', ex, op('Mul', inv, inv)))
        y = round16(g.shape(op('MatMul', attn, widen(values)), 1, 256))
        x = op('Add', x, op('Add', linear(y, att+'out_proj'), weight(att+'out_proj.bias')))
        y = norm(x, h+'ln_2')
        f = op('Add', linear(y, h+'mlp.c_fc'), weight(h+'mlp.c_fc.bias'))
        u = op('Mul', op('Add', op('Mul', op('Mul', f, f), real(.044715)), real(1.)), f)
        a = op('Tanh', op('Mul', u, real(np.sqrt(2/np.pi))))
        y = round16(op('Mul', op('Mul', op('Add', a, real(1.)), f), real(.5)))
        x = op('Add', x, op('Add', linear(y, h+'mlp.c_proj'), weight(h+'mlp.c_proj.bias')))
    g.prefix = 'final'
    if include_head:
        y = norm(x, 'ln_f')
        pred = linear(y, 'wte')
        if logits:
            g.add_result(pred, T.FLOAT, [1,vocab])
        idx = op('ArgMax', pred, axis=1, keepdims=0, select_last_index=0)
        g.add_result(op('Cast', idx, to=T.INT32, out='next_token'), T.INT32, [1])
    return g.model()


def checkpoint(path, window=256):
    """Read local Hugging Face weights. No downloads or model code execution."""
    path = Path(path)
    safe = path / "model.safetensors" if path.is_dir() else path
    if safe.suffix == ".safetensors" and safe.is_file():
        from safetensors.numpy import load_file

        tensors = load_file(str(safe))
    else:
        import torch

        file = path / "pytorch_model.bin" if path.is_dir() else path
        values = torch.load(file, weights_only=True, map_location="cpu")
        tensors = {k: v.float().numpy() for k, v in values.items() if v.is_floating_point()}
    weights = {k.removeprefix("transformer."): np.asarray(v, dtype=np.float32)
               for k, v in tensors.items()}
    table = weights["wte.weight"]
    if table.shape != (50257, 256) or weights["wpe.weight"].shape[0] < window:
        raise ValueError("expected the TinyStories-8M embedding tables")
    if "lm_head.weight" in weights and not np.array_equal(weights["lm_head.weight"], table):
        raise ValueError("expected tied input/output embeddings")
    weights["wpe.weight"] = weights["wpe.weight"][:window]
    for key, v in weights.items():
        if v.ndim == 2 and key != "wpe.weight":
            weights[key] = v.astype(np.float16)
    return weights


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path, help="new ONNX file")
    cli.add_argument("--prefill", action="store_true", help="only return KV updates")
    args = cli.parse_args()
    model = build(checkpoint(args.checkpoint), include_head=not args.prefill)
    payload = model.SerializeToString()
    with args.output.open("xb") as f:
        f.write(payload)
    print(f"{args.output}  nodes={len(model.graph.node)}  sha256={hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
