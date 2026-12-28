"""Verify ONNX RNN, GRU, LSTM, CausalConvWithState, and LinearAttention edge semantics on the ISS."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

import compiler_device_execution as d
from compiler_device_state import options
from compiler_onnx_import_check import model, tensor


def approx(rtol, atol):
    def check(slot, actual, expected):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, (
            slot,
            actual.dtype,
            expected.dtype,
            actual.shape,
            expected.shape,
        )
        a = actual.astype(np.float64)
        e = expected.astype(np.float64)
        np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True)

    return check


def run_ref(graph, feeds):
    onnx.checker.check_model(graph, full_check=True)
    vals = ReferenceEvaluator(graph).run(None, feeds)
    out_names = [o.name for o in graph.graph.output if o.name]
    return {name: np.asarray(val) for name, val in zip(out_names, vals, strict=True)}


_DEFAULT_ACTIVATIONS = {
    "RNN": ["Tanh"],
    "GRU": ["Sigmoid", "Tanh"],
    "LSTM": ["Sigmoid", "Tanh", "Tanh"],
}


def _apply_activation(name, x, alpha, beta):
    if name == "Sigmoid":
        return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
    if name == "Tanh":
        return np.tanh(x)
    if name == "Relu":
        return np.maximum(0.0, x)
    if name == "Affine":
        a = 1.0 if alpha is None else alpha
        b = 0.0 if beta is None else beta
        return a * x + b
    if name == "LeakyRelu":
        a = 0.01 if alpha is None else alpha
        return np.where(x < 0.0, a * x, x)
    if name == "ThresholdedRelu":
        a = 1.0 if alpha is None else alpha
        return np.where(x > a, x, 0.0)
    if name == "ScaledTanh":
        a = 1.0 if alpha is None else alpha
        b = 1.0 if beta is None else beta
        return a * np.tanh(b * x)
    if name == "HardSigmoid":
        a = 0.2 if alpha is None else alpha
        b = 0.5 if beta is None else beta
        return np.clip(a * x + b, 0.0, 1.0)
    if name == "Elu":
        a = 1.0 if alpha is None else alpha
        return np.where(x < 0.0, a * np.expm1(np.minimum(x, 0.0)), x)
    if name == "Softsign":
        return x / (1.0 + np.abs(x))
    if name == "Softplus":
        return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))
    raise ValueError(f"Unsupported activation: {name}")


def _attr_map(node):
    attrs = {}
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.INT:
            attrs[attr.name] = attr.i
        elif attr.type == onnx.AttributeProto.FLOAT:
            attrs[attr.name] = attr.f
        elif attr.type == onnx.AttributeProto.STRING:
            attrs[attr.name] = attr.s.decode("utf-8")
        elif attr.type == onnx.AttributeProto.STRINGS:
            attrs[attr.name] = [s.decode("utf-8") for s in attr.strings]
        elif attr.type == onnx.AttributeProto.FLOATS:
            attrs[attr.name] = list(attr.floats)
    return attrs


def run_recurrent_ref(graph, feeds):
    onnx.checker.check_model(graph, full_check=True)
    assert len(graph.graph.node) == 1
    node = graph.graph.node[0]
    op = node.op_type
    assert op in _DEFAULT_ACTIVATIONS, op
    attrs = _attr_map(node)

    def opt(idx):
        if idx < len(node.input) and node.input[idx]:
            return feeds[node.input[idx]]
        return None

    x_raw = opt(0)
    out_dtype = x_raw.dtype
    x = np.asarray(x_raw, dtype=np.float64)
    w = np.asarray(opt(1), dtype=np.float64)
    r = np.asarray(opt(2), dtype=np.float64)
    b_raw = opt(3)
    b = None if b_raw is None else np.asarray(b_raw, dtype=np.float64)
    seq_raw = opt(4)
    init_h_raw = opt(5)
    init_c_raw = opt(6) if op == "LSTM" else None
    p_raw = opt(7) if op == "LSTM" else None

    layout = int(attrs.get("layout", 0))
    if layout == 1:
        x = np.transpose(x, (1, 0, 2))
    seq_len, batch, _ = x.shape
    num_dirs = w.shape[0]
    gates = {"RNN": 1, "GRU": 3, "LSTM": 4}[op]
    hidden = w.shape[1] // gates
    assert attrs.get("hidden_size", hidden) == hidden

    direction = attrs.get("direction", "forward")
    dir_modes = (
        ["forward"] if direction == "forward"
        else ["reverse"] if direction == "reverse"
        else ["forward", "reverse"]
    )
    assert len(dir_modes) == num_dirs

    clip = attrs.get("clip", None)
    if clip is not None:
        assert clip >= 0.0 and not np.isnan(clip)

    def clip_val(v):
        return np.clip(v, -clip, clip) if clip is not None else v

    default_acts = _DEFAULT_ACTIVATIONS[op]
    acts = list(attrs.get("activations", default_acts * num_dirs))
    alphas = list(attrs.get("activation_alpha", []))
    betas = list(attrs.get("activation_beta", []))

    def act_at(d, g_idx, v):
        idx = d * len(default_acts) + g_idx
        alpha = alphas[idx] if idx < len(alphas) else None
        beta = betas[idx] if idx < len(betas) else None
        return _apply_activation(acts[idx], v, alpha, beta)

    seq_lens = (
        np.full((batch,), seq_len, dtype=np.int64)
        if seq_raw is None
        else np.asarray(seq_raw, dtype=np.int64).reshape(batch)
    )
    if init_h_raw is not None:
        h0 = np.asarray(init_h_raw, dtype=np.float64)
        if layout == 1:
            h0 = np.transpose(h0, (1, 0, 2))
    else:
        h0 = np.zeros((num_dirs, batch, hidden), dtype=np.float64)

    if op == "LSTM":
        if init_c_raw is not None:
            c0 = np.asarray(init_c_raw, dtype=np.float64)
            if layout == 1:
                c0 = np.transpose(c0, (1, 0, 2))
        else:
            c0 = np.zeros((num_dirs, batch, hidden), dtype=np.float64)
        p = np.zeros((num_dirs, 3 * hidden), dtype=np.float64) if p_raw is None else np.asarray(p_raw, dtype=np.float64)

    y_all = np.zeros((seq_len, num_dirs, batch, hidden), dtype=np.float64)
    yh_all = np.zeros((num_dirs, batch, hidden), dtype=np.float64)
    yc_all = np.zeros((num_dirs, batch, hidden), dtype=np.float64) if op == "LSTM" else None

    lbr = int(attrs.get("linear_before_reset", 0))
    input_forget = int(attrs.get("input_forget", 0))

    for dir_idx, mode in enumerate(dir_modes):
        wd = w[dir_idx]
        rd = r[dir_idx]
        wb = b[dir_idx, : gates * hidden] if b is not None else np.zeros((gates * hidden,), dtype=np.float64)
        rb = b[dir_idx, gates * hidden :] if b is not None else np.zeros((gates * hidden,), dtype=np.float64)
        for bi in range(batch):
            valid = int(seq_lens[bi])
            assert 0 <= valid <= seq_len, valid
            h_cur = h0[dir_idx, bi].copy()
            c_cur = c0[dir_idx, bi].copy() if op == "LSTM" else None
            indices = range(valid) if mode == "forward" else range(valid - 1, -1, -1)
            for t in indices:
                x_lin = x[t, bi] @ wd.T + wb
                if op == "RNN":
                    z = clip_val(x_lin + h_cur @ rd.T + rb)
                    h_cur = act_at(dir_idx, 0, z)
                elif op == "GRU":
                    xz, xr, xh = np.split(x_lin, 3)
                    rz, rr, rh = np.split(rd, 3, axis=0)
                    rbz, rbr, rbh = np.split(rb, 3)
                    z_gate = act_at(dir_idx, 0, clip_val(xz + h_cur @ rz.T + rbz))
                    r_gate = act_at(dir_idx, 0, clip_val(xr + h_cur @ rr.T + rbr))
                    if lbr:
                        h_pre = xh + r_gate * (h_cur @ rh.T + rbh)
                    else:
                        h_pre = xh + (r_gate * h_cur) @ rh.T + rbh
                    h_cand = act_at(dir_idx, 1, clip_val(h_pre))
                    h_cur = (1.0 - z_gate) * h_cand + z_gate * h_cur
                else:
                    xi, xo, xf, xc = np.split(x_lin, 4)
                    hr = h_cur @ rd.T + rb
                    hi, ho, hf, hc = np.split(hr, 4)
                    pi, po, pf = np.split(p[dir_idx], 3)
                    i_gate = act_at(dir_idx, 0, clip_val(xi + hi + pi * c_cur))
                    f_gate = (
                        1.0 - i_gate
                        if input_forget
                        else act_at(dir_idx, 0, clip_val(xf + hf + pf * c_cur))
                    )
                    c_cand = act_at(dir_idx, 1, clip_val(xc + hc))
                    c_cur = f_gate * c_cur + i_gate * c_cand
                    o_gate = act_at(dir_idx, 0, clip_val(xo + ho + po * c_cur))
                    h_cur = o_gate * act_at(dir_idx, 2, c_cur)
                y_all[t, dir_idx, bi] = h_cur
            yh_all[dir_idx, bi] = h_cur
            if op == "LSTM":
                yc_all[dir_idx, bi] = c_cur

    if layout == 1:
        y_all = np.transpose(y_all, (2, 0, 1, 3))
        yh_all = np.transpose(yh_all, (1, 0, 2))
        if yc_all is not None:
            yc_all = np.transpose(yc_all, (1, 0, 2))

    computed = [y_all.astype(out_dtype), yh_all.astype(out_dtype)]
    if yc_all is not None:
        computed.append(yc_all.astype(out_dtype))
    by_name = {
        node.output[i]: computed[i]
        for i in range(len(node.output))
        if node.output[i]
    }
    return {o.name: by_name[o.name] for o in graph.graph.output if o.name}


def _verify_recurrent_oracle():
    rng = np.random.default_rng(7701)
    g_gru = model(
        [
            h.make_node(
                "GRU",
                ["X", "W", "R", "B", "", "initial_h"],
                ["Y", "Y_h"],
                hidden_size=4,
                direction="bidirectional",
                linear_before_reset=1,
            )
        ],
        [
            tensor("X", [3, 2, 3]),
            tensor("W", [2, 12, 3]),
            tensor("R", [2, 12, 4]),
            tensor("B", [2, 24]),
            tensor("initial_h", [2, 2, 4]),
        ],
        [tensor("Y", [3, 2, 2, 4]), tensor("Y_h", [2, 2, 4])],
        version=18,
    )
    feeds_gru = {
        "X": rng.standard_normal((3, 2, 3)).astype(np.float32),
        "W": (0.4 * rng.standard_normal((2, 12, 3))).astype(np.float32),
        "R": (0.4 * rng.standard_normal((2, 12, 4))).astype(np.float32),
        "B": (0.2 * rng.standard_normal((2, 24))).astype(np.float32),
        "initial_h": rng.standard_normal((2, 2, 4)).astype(np.float32),
    }
    ref_gru = run_ref(g_gru, feeds_gru)
    ours_gru = run_recurrent_ref(g_gru, feeds_gru)
    for k in ref_gru:
        np.testing.assert_allclose(ours_gru[k], ref_gru[k], rtol=1e-5, atol=1e-6)

    g_lstm = model(
        [
            h.make_node(
                "LSTM",
                ["X", "W", "R", "B", "", "initial_h", "initial_c", "P"],
                ["Y", "Y_h", "Y_c"],
                hidden_size=3,
            )
        ],
        [
            tensor("X", [3, 2, 4]),
            tensor("W", [1, 12, 4]),
            tensor("R", [1, 12, 3]),
            tensor("B", [1, 24]),
            tensor("initial_h", [1, 2, 3]),
            tensor("initial_c", [1, 2, 3]),
            tensor("P", [1, 9]),
        ],
        [
            tensor("Y", [3, 1, 2, 3]),
            tensor("Y_h", [1, 2, 3]),
            tensor("Y_c", [1, 2, 3]),
        ],
        version=18,
    )
    feeds_lstm = {
        "X": rng.standard_normal((3, 2, 4)).astype(np.float32),
        "W": (0.4 * rng.standard_normal((1, 12, 4))).astype(np.float32),
        "R": (0.4 * rng.standard_normal((1, 12, 3))).astype(np.float32),
        "B": (0.2 * rng.standard_normal((1, 24))).astype(np.float32),
        "initial_h": rng.standard_normal((1, 2, 3)).astype(np.float32),
        "initial_c": rng.standard_normal((1, 2, 3)).astype(np.float32),
        "P": (0.3 * rng.standard_normal((1, 9))).astype(np.float32),
    }
    ref_lstm = run_ref(g_lstm, feeds_lstm)
    ours_lstm = run_recurrent_ref(g_lstm, feeds_lstm)
    for k in ref_lstm:
        np.testing.assert_allclose(ours_lstm[k], ref_lstm[k], rtol=1e-5, atol=1e-6)


def population():
    _verify_recurrent_oracle()
    # 1. RNN reverse + clip + Relu + runtime sequence_lens (including zero-length batch element) + initial_h
    g_rnn = model(
        [
            h.make_node(
                "RNN",
                ["X", "W", "R", "B", "sequence_lens", "initial_h"],
                ["Y", "Y_h"],
                hidden_size=5,
                direction="reverse",
                clip=1.5,
                activations=["Relu"],
            )
        ],
        [
            tensor("X", [3, 3, 4]),
            tensor("W", [1, 5, 4]),
            tensor("R", [1, 5, 5]),
            tensor("B", [1, 10]),
            tensor("sequence_lens", [3], T.INT32),
            tensor("initial_h", [1, 3, 5]),
        ],
        [
            tensor("Y", [3, 1, 3, 5]),
            tensor("Y_h", [1, 3, 5]),
        ],
        version=18,
    )
    rng = np.random.default_rng(1101)
    samples_rnn = []
    for lens in ([0, 2, 3], [1, 3, 2]):
        feeds = {
            "X": rng.standard_normal((3, 3, 4)).astype(np.float32),
            "W": (0.4 * rng.standard_normal((1, 5, 4))).astype(np.float32),
            "R": (0.4 * rng.standard_normal((1, 5, 5))).astype(np.float32),
            "B": (0.2 * rng.standard_normal((1, 10))).astype(np.float32),
            "sequence_lens": np.asarray(lens, dtype=np.int32),
            "initial_h": rng.standard_normal((1, 3, 5)).astype(np.float32),
        }
        samples_rnn.append((feeds, run_recurrent_ref(g_rnn, feeds)))
    yield "rnn-rev-clip-relu-seqlens", g_rnn, approx(1e-4, 1e-5), samples_rnn

    # 2. GRU bidirectional + layout=1 + linear_before_reset=1 + sequence_lens + HardSigmoid/ScaledTanh/ThresholdedRelu/Softplus
    g_gru = model(
        [
            h.make_node(
                "GRU",
                ["X", "W", "R", "B", "sequence_lens", "initial_h"],
                ["Y", "Y_h"],
                hidden_size=4,
                direction="bidirectional",
                layout=1,
                linear_before_reset=1,
                activations=["HardSigmoid", "ScaledTanh", "ThresholdedRelu", "Softplus"],
                activation_alpha=[0.25, 1.2, 0.1, 1.0],
                activation_beta=[0.4, 0.8, 0.0, 0.0],
            )
        ],
        [
            tensor("X", [2, 3, 3]),
            tensor("W", [2, 12, 3]),
            tensor("R", [2, 12, 4]),
            tensor("B", [2, 24]),
            tensor("sequence_lens", [2], T.INT32),
            tensor("initial_h", [2, 2, 4]),
        ],
        [
            tensor("Y", [2, 3, 2, 4]),
            tensor("Y_h", [2, 2, 4]),
        ],
        version=18,
    )
    rng = np.random.default_rng(1102)
    samples_gru = []
    for lens in ([3, 1], [2, 3]):
        feeds = {
            "X": rng.standard_normal((2, 3, 3)).astype(np.float32),
            "W": (0.3 * rng.standard_normal((2, 12, 3))).astype(np.float32),
            "R": (0.3 * rng.standard_normal((2, 12, 4))).astype(np.float32),
            "B": (0.2 * rng.standard_normal((2, 24))).astype(np.float32),
            "sequence_lens": np.asarray(lens, dtype=np.int32),
            "initial_h": rng.standard_normal((2, 2, 4)).astype(np.float32),
        }
        samples_gru.append((feeds, run_recurrent_ref(g_gru, feeds)))
    yield "gru-lbr-bidir-acts", g_gru, approx(1e-3, 1e-4), samples_gru

    # 3. LSTM input_forget=1 + clip + peepholes + Elu/Softsign/Affine + all 3 outputs [Y, Y_h, Y_c]
    g_lstm = model(
        [
            h.make_node(
                "LSTM",
                ["X", "W", "R", "B", "sequence_lens", "initial_h", "initial_c", "P"],
                ["Y", "Y_h", "Y_c"],
                hidden_size=4,
                input_forget=1,
                clip=2.0,
                activations=["Elu", "Softsign", "Affine"],
                activation_alpha=[0.5, 1.0, 0.7],
                activation_beta=[0.0, 0.0, 0.1],
            )
        ],
        [
            tensor("X", [3, 2, 3]),
            tensor("W", [1, 16, 3]),
            tensor("R", [1, 16, 4]),
            tensor("B", [1, 32]),
            tensor("sequence_lens", [2], T.INT32),
            tensor("initial_h", [1, 2, 4]),
            tensor("initial_c", [1, 2, 4]),
            tensor("P", [1, 12]),
        ],
        [
            tensor("Y", [3, 1, 2, 4]),
            tensor("Y_h", [1, 2, 4]),
            tensor("Y_c", [1, 2, 4]),
        ],
        version=18,
    )
    rng = np.random.default_rng(1103)
    samples_lstm = []
    for lens in ([3, 2], [1, 3]):
        feeds = {
            "X": rng.standard_normal((3, 2, 3)).astype(np.float32),
            "W": (0.3 * rng.standard_normal((1, 16, 3))).astype(np.float32),
            "R": (0.3 * rng.standard_normal((1, 16, 4))).astype(np.float32),
            "B": (0.2 * rng.standard_normal((1, 32))).astype(np.float32),
            "sequence_lens": np.asarray(lens, dtype=np.int32),
            "initial_h": rng.standard_normal((1, 2, 4)).astype(np.float32),
            "initial_c": rng.standard_normal((1, 2, 4)).astype(np.float32),
            "P": (0.3 * rng.standard_normal((1, 12))).astype(np.float32),
        }
        samples_lstm.append((feeds, run_recurrent_ref(g_lstm, feeds)))
    yield "lstm-coupled-peep-3out", g_lstm, approx(1e-4, 1e-5), samples_lstm

    # 4. RNN binary64 (f64) + LeakyRelu
    g_f64 = model(
        [
            h.make_node(
                "RNN",
                ["X", "W", "R"],
                ["Y", "Y_h"],
                hidden_size=3,
                activations=["LeakyRelu"],
                activation_alpha=[0.2],
            )
        ],
        [
            tensor("X", [2, 2, 3], T.DOUBLE),
            tensor("W", [1, 3, 3], T.DOUBLE),
            tensor("R", [1, 3, 3], T.DOUBLE),
        ],
        [
            tensor("Y", [2, 1, 2, 3], T.DOUBLE),
            tensor("Y_h", [1, 2, 3], T.DOUBLE),
        ],
        version=18,
    )
    rng = np.random.default_rng(1104)
    samples_f64 = []
    for _ in range(2):
        feeds = {
            "X": rng.standard_normal((2, 2, 3)).astype(np.float64),
            "W": (0.4 * rng.standard_normal((1, 3, 3))).astype(np.float64),
            "R": (0.4 * rng.standard_normal((1, 3, 3))).astype(np.float64),
        }
        samples_f64.append((feeds, run_recurrent_ref(g_f64, feeds)))
    yield "rnn-f64-leaky", g_f64, approx(1e-10, 1e-12), samples_f64

    # 5. CausalConvWithState f16 + silu + short input (L=2 < carry=3) + state chaining across calls
    g_conv = model(
        [
            h.make_node(
                "CausalConvWithState",
                ["input", "weight", "bias", "past_state"],
                ["output", "present_state"],
                activation="silu",
            )
        ],
        [
            tensor("input", [2, 4, 2], T.FLOAT16),
            tensor("weight", [4, 1, 4], T.FLOAT16),
            tensor("bias", [4], T.FLOAT16),
            tensor("past_state", [2, 4, 3], T.FLOAT16),
        ],
        [
            tensor("output", [2, 4, 2], T.FLOAT16),
            tensor("present_state", [2, 4, 3], T.FLOAT16),
        ],
        version=27,
    )
    rng = np.random.default_rng(1105)
    w_conv = (0.4 * rng.standard_normal((4, 1, 4))).astype(np.float16)
    b_conv = (0.2 * rng.standard_normal((4,))).astype(np.float16)
    p0 = rng.standard_normal((2, 4, 3)).astype(np.float16)
    feeds_conv_1 = {
        "input": rng.standard_normal((2, 4, 2)).astype(np.float16),
        "weight": w_conv,
        "bias": b_conv,
        "past_state": p0,
    }
    ref_conv_1 = run_ref(g_conv, feeds_conv_1)
    feeds_conv_2 = {
        "input": rng.standard_normal((2, 4, 2)).astype(np.float16),
        "weight": w_conv,
        "bias": b_conv,
        "past_state": ref_conv_1["present_state"],
    }
    ref_conv_2 = run_ref(g_conv, feeds_conv_2)
    yield "causal-conv-f16-silu-chain", g_conv, approx(5e-3, 5e-3), [
        (feeds_conv_1, ref_conv_1),
        (feeds_conv_2, ref_conv_2),
    ]

    # 6. LinearAttention f16 inputs with f32 state (gated_delta + GQA) chained across two calls
    g_lin = model(
        [
            h.make_node(
                "LinearAttention",
                ["query", "key", "value", "past_state", "decay", "beta"],
                ["output", "present_state"],
                q_num_heads=4,
                kv_num_heads=2,
                update_rule="gated_delta",
            )
        ],
        [
            tensor("query", [1, 2, 16], T.FLOAT16),
            tensor("key", [1, 2, 8], T.FLOAT16),
            tensor("value", [1, 2, 8], T.FLOAT16),
            tensor("past_state", [1, 2, 4, 4], T.FLOAT),
            tensor("decay", [1, 2, 8], T.FLOAT16),
            tensor("beta", [1, 2, 2], T.FLOAT16),
        ],
        [
            tensor("output", [1, 2, 16], T.FLOAT16),
            tensor("present_state", [1, 2, 4, 4], T.FLOAT),
        ],
        version=27,
    )
    rng = np.random.default_rng(1106)
    s0 = rng.standard_normal((1, 2, 4, 4)).astype(np.float32)
    feeds_lin_1 = {
        "query": rng.standard_normal((1, 2, 16)).astype(np.float16),
        "key": (0.5 * rng.standard_normal((1, 2, 8))).astype(np.float16),
        "value": rng.standard_normal((1, 2, 8)).astype(np.float16),
        "past_state": s0,
        "decay": (-np.abs(rng.standard_normal((1, 2, 8)))).astype(np.float16),
        "beta": rng.uniform(0.1, 0.9, size=(1, 2, 2)).astype(np.float16),
    }
    ref_lin_1 = run_ref(g_lin, feeds_lin_1)
    feeds_lin_2 = {
        "query": rng.standard_normal((1, 2, 16)).astype(np.float16),
        "key": (0.5 * rng.standard_normal((1, 2, 8))).astype(np.float16),
        "value": rng.standard_normal((1, 2, 8)).astype(np.float16),
        "past_state": ref_lin_1["present_state"],
        "decay": (-np.abs(rng.standard_normal((1, 2, 8)))).astype(np.float16),
        "beta": rng.uniform(0.1, 0.9, size=(1, 2, 2)).astype(np.float16),
    }
    ref_lin_2 = run_ref(g_lin, feeds_lin_2)
    yield "linear-attn-f16-f32state-gqa", g_lin, approx(5e-3, 5e-3), [
        (feeds_lin_1, ref_lin_1),
        (feeds_lin_2, ref_lin_2),
    ]


def check(item):
    name, graph, comp, samples = item
    blob = graph.SerializeToString(deterministic=True)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{name}/{profile}/{mode}",
                source=d.digest(blob),
                calls=[
                    dict(
                        required=0,
                        feeds=[d.digest(v.tobytes()) for v in data.values()],
                        expected=[d.digest(v.tobytes()) for v in ref.values()],
                    )
                    for data, ref in samples
                ],
            )
            try:
                elf, manifest, info = d.compile_program(args, profile, mode, blob)
                row.update(info)
                for (data, ref), entry in zip(samples, row["calls"], strict=True):
                    port_records = [None] * len(ref)

                    def record_compare(slot, actual, expected, entry=entry, port_records=port_records, ref=ref):
                        comp(slot, actual, expected)
                        idx = list(ref.keys()).index(slot)
                        max_abs = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))) if actual.size else 0.0
                        rec = dict(
                            name=slot,
                            max_abs=max_abs,
                            reference=expected.tobytes().hex(),
                            execution=actual.tobytes().hex(),
                            dtype=actual.dtype.str,
                        )
                        port_records[idx] = rec
                        if idx == 0:
                            entry.update(
                                max_abs=rec["max_abs"],
                                reference=rec["reference"],
                                execution=rec["execution"],
                                dtype=rec["dtype"],
                            )

                    result = d.execute(profile, elf, manifest, data, ref, comparator=record_compare)
                    entry["ports"] = port_records
                    entry.update(
                        cycles=result["cycles"],
                        observed=result.get("observed", []),
                        status=result["status"],
                    )
            except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    return rows


if __name__ == "__main__":
    args = options()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for result in pool.map(check, list(population())) for row in result]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["id"] for r in rows}) == len(rows) == 6 * d.VARIANTS_PER_CASE, len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(c["cycles"] > 0 for r in rows for c in r["calls"])
