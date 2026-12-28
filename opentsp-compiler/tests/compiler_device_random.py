"""Verify ONNX and StableHLO random stream identities, distributions, counters, and faults on the ISS."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import struct

from ml_dtypes import bfloat16
import numpy as np
from onnx import TensorProto as T, helper as h

import compiler_device_execution as d
from compiler_device_state import options
from compiler_device_uprandom import philox4x32, uniform_f32, uniform_f64
from compiler_onnx_import_check import model, tensor


def threefry2x32(key_lo, key_hi, ctr_lo, ctr_hi=0):
    rotations = (13, 15, 26, 6, 17, 29, 16, 24)
    k = [key_lo & 0xFFFFFFFF, key_hi & 0xFFFFFFFF]
    k.append((k[0] ^ k[1] ^ 0x1BD11BDA) & 0xFFFFFFFF)
    x = (ctr_lo + k[0]) & 0xFFFFFFFF
    y = (ctr_hi + k[1]) & 0xFFFFFFFF
    for r_idx in range(20):
        x = (x + y) & 0xFFFFFFFF
        r = rotations[r_idx % 8]
        y = (((y << r) | (y >> (32 - r))) & 0xFFFFFFFF) ^ x
        if (r_idx + 1) % 4 == 0:
            inj = (r_idx + 1) // 4
            x = (x + k[inj % 3]) & 0xFFFFFFFF
            y = (y + k[(inj + 1) % 3] + inj) & 0xFFFFFFFF
    return x, y


def gaussian_f32(seed, count):
    out = np.empty(count, dtype=np.float32)
    scale = np.float32(2.0 ** -24)
    half_pi = math.pi / 2.0
    for i in range(count):
        w0, _, w2, _ = philox4x32(seed, 0, i, 0)
        u1 = ((w0 >> 8) + 0.5) * float(scale)
        q = w2 >> 30
        frac = ((w2 >> 6) & 0xFFFFFF) * float(scale)
        angle = q * half_pi + (frac - 0.5) * half_pi
        out[i] = np.float32(math.sqrt(-2.0 * math.log(u1)) * math.cos(angle))
    return out


def gaussian_f64(seed, count):
    out = np.empty(count, dtype=np.float64)
    half_pi = math.pi / 2.0
    for i in range(count):
        w0, w1, w2, w3 = philox4x32(seed, 0, i, 0)
        u1_raw = struct.unpack("<d", struct.pack("<II", w1, 0x3FF00000 | (w0 >> 12)))[0] - 1.0
        u1 = u1_raw + (2.0 ** -53)
        q = w2 >> 30
        frac_w0 = (w2 << 2) & 0xFFFFFFFF
        frac = struct.unpack("<d", struct.pack("<II", w3, 0x3FF00000 | (frac_w0 >> 12)))[0] - 1.0
        angle = q * half_pi + (frac - 0.5) * half_pi
        out[i] = math.sqrt(-2.0 * math.log(u1)) * math.cos(angle)
    return out


def multinomial_oracle(logits, sample_size, seed, out_dtype=np.int64):
    rows, classes = logits.shape
    out = np.empty((rows, sample_size), dtype=out_dtype)
    for r in range(rows):
        row = logits[r].astype(np.float32)
        peak = np.max(row)
        weights = np.where(np.isneginf(row), np.float32(0.0), np.exp(row - peak))
        cdf = np.cumsum(weights, dtype=np.float32)
        mass = float(cdf[-1])
        scale = np.float32(2.0 ** -24)
        for s in range(sample_size):
            w0, _, _, _ = philox4x32(seed, 0, r * sample_size + s, 0)
            target = np.float32(w0 >> 8) * scale * np.float32(mass)
            chosen = min(classes - 1, int(np.sum(cdf <= target)))
            out[r, s] = chosen
    return out


def approx(rtol, atol, exact_ports=(), bf16_tol=None):
    def check(slot, actual, expected):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, (
            slot,
            actual.dtype,
            expected.dtype,
            actual.shape,
            expected.shape,
        )
        if (rtol == 0 and atol == 0) or slot in exact_ports or np.issubdtype(expected.dtype, np.integer) or expected.dtype == np.bool_:
            np.testing.assert_array_equal(
                np.frombuffer(np.ascontiguousarray(actual).tobytes(order="C"), np.uint8),
                np.frombuffer(expected.tobytes(order="C"), np.uint8),
                err_msg=str(slot),
            )
        else:
            r, a = bf16_tol if (bf16_tol and expected.dtype == bfloat16) else (rtol, atol)
            np.testing.assert_allclose(
                actual.astype(np.float64), expected.astype(np.float64), rtol=r, atol=a, equal_nan=True
            )

    return check


def population():
    status_shape = {"success": 0, "invalid_shape": 2}

    # 1. Seeded & unseeded stream identity across ONNX random primitives
    g1 = model(
        [
            h.make_node("RandomUniform", [], ["u0"], shape=[32], low=-3.0, high=2.0, seed=19.0),
            h.make_node("RandomUniformLike", ["x"], ["u1"], low=-3.0, high=2.0, seed=19.0),
            h.make_node("RandomNormal", [], ["n0"], shape=[32], mean=2.0, scale=0.5, seed=19.0),
            h.make_node("RandomNormalLike", ["x"], ["n1"], mean=2.0, scale=0.5, seed=19.0),
            h.make_node("Bernoulli", ["p"], ["b0"], seed=19.0),
            h.make_node("RandomUniformLike", ["x"], ["ua"]),
            h.make_node("RandomUniformLike", ["x"], ["ub"]),
        ],
        [tensor("x", [32]), tensor("p", [32])],
        [tensor(k, [32]) for k in ("u0", "u1", "n0", "n1", "b0", "ua", "ub")],
    )
    x1 = np.zeros(32, dtype=np.float32)
    p1 = (np.arange(32, dtype=np.float32) / 31.0).astype(np.float32)
    u_s = (np.float32(-3.0) + np.float32(5.0) * uniform_f32(19, 32)).astype(np.float32)
    n_s = (np.float32(2.0) + np.float32(0.5) * gaussian_f32(19, 32)).astype(np.float32)
    b_s = (p1 > uniform_f32(19, 32)).astype(np.float32)
    samples1 = []
    for nonce in (1153, 7777):
        ref1 = dict(
            u0=u_s,
            u1=u_s,
            n0=n_s,
            n1=n_s,
            b0=b_s,
            ua=uniform_f32(nonce + 5, 32),
            ub=uniform_f32(nonce + 6, 32),
        )
        assert not np.array_equal(ref1["ua"], ref1["ub"])
        samples1.append((dict(x=x1, p=p1), ref1, 0, nonce))
    yield "streams-seeded-and-unseeded", g1, "onnx", approx(1e-4, 1e-5, ("u0", "u1", "b0", "ua", "ub")), status_shape, samples1

    # 2. Bernoulli endpoints on float16 + out-of-range / NaN faults (code=2)
    g2 = model([h.make_node("Bernoulli", ["p"], ["y"], seed=33.0)], [tensor("p", [64], T.FLOAT16)], [tensor("y", [64], T.FLOAT16)])
    u2 = uniform_f32(33, 64)
    samples2 = []
    for p_arr, code in (
        (np.zeros(64, dtype=np.float16), 0),
        (np.ones(64, dtype=np.float16), 0),
        (np.linspace(0.0, 1.0, 64, dtype=np.float16), 0),
        (np.full(64, -0.01, dtype=np.float16), 2),
        (np.full(64, 1.01, dtype=np.float16), 2),
        (np.full(64, np.nan, dtype=np.float16), 2),
    ):
        ref2 = {"y": (np.zeros(64, dtype=np.float16) if code else (p_arr.astype(np.float32) > u2).astype(np.float16))}
        samples2.append((dict(p=p_arr), ref2, code, None))
    assert np.all(samples2[0][1]["y"] == 0) and np.all(samples2[1][1]["y"] == 1)
    yield "bernoulli-endpoints-and-fault", g2, "onnx", approx(0, 0), status_shape, samples2

    # 3. Dropout runtime training_mode, runtime ratio, zero ratio, and invalid ratio faults (code=2)
    g3 = model(
        [h.make_node("Dropout", ["x", "r", "t"], ["y", "m"], seed=42)],
        [tensor("x", [4, 8]), tensor("r", [], T.FLOAT), tensor("t", [], T.BOOL)],
        [tensor("y", [4, 8]), tensor("m", [4, 8], T.BOOL)],
        version=18,
    )
    x3 = ((np.arange(32, dtype=np.float32) - 15.0) * 0.25).reshape(4, 8)
    u3 = uniform_f32(42, 32).reshape(4, 8)
    samples3 = []
    for r_val, tr_val, code in (
        (0.5, True, 0),
        (0.3, True, 0),
        (0.3, False, 0),
        (0.0, True, 0),
        (-0.1, True, 2),
        (1.0, False, 2),
        (np.nan, True, 2),
    ):
        if code:
            ref3 = {"y": np.zeros_like(x3), "m": np.zeros_like(x3, dtype=np.bool_)}
        elif not tr_val or r_val == 0.0:
            ref3 = {"y": x3, "m": np.ones_like(x3, dtype=np.bool_)}
        else:
            r32 = np.float32(r_val)
            m3 = u3 >= r32
            y3 = np.where(m3, x3 / (np.float32(1.0) - r32), np.float32(0.0)).astype(np.float32)
            ref3 = {"y": y3, "m": m3}
        samples3.append((dict(x=x3, r=np.array(r_val, np.float32), t=np.array(tr_val, np.bool_)), ref3, code, None))
    yield "dropout-live-mode-ratio-and-fault", g3, "onnx", approx(1e-4, 1e-5, ("m",)), status_shape, samples3

    # 4. Multinomial categorical sampling (-inf masked, NaN / all -inf faults code=2)
    g4 = model(
        [h.make_node("Multinomial", ["x"], ["y"], sample_size=64, seed=77.0, dtype=T.INT64)],
        [tensor("x", [2, 3])],
        [tensor("y", [2, 64], T.INT64)],
        version=18,
    )
    l_valid = np.array([[1.0, 0.0, -1.0], [0.0, -np.inf, 1.0]], dtype=np.float32)
    y_valid = multinomial_oracle(l_valid, 64, 77, np.int64)
    assert not (y_valid[1] == 1).any()
    samples4 = [
        (dict(x=l_valid), dict(y=y_valid), 0, None),
        (dict(x=np.array([[-np.inf, -np.inf, -np.inf], [0.0, 0.0, 0.0]], np.float32)), dict(y=np.zeros((2, 64), np.int64)), 2, None),
        (dict(x=np.array([[np.nan, 0.0, 0.0], [0.0, 0.0, 0.0]], np.float32)), dict(y=np.zeros((2, 64), np.int64)), 2, None),
    ]
    yield "multinomial-categorical-and-fault", g4, "onnx", approx(0, 0), status_shape, samples4

    # 5. Double-precision (f64) and BF16 random draws
    g5 = model(
        [
            h.make_node("RandomUniform", [], ["uf64"], shape=[16], low=-2.0, high=5.0, dtype=T.DOUBLE, seed=55.0),
            h.make_node("RandomNormal", [], ["nf64"], shape=[16], mean=-1.0, scale=2.0, dtype=T.DOUBLE, seed=55.0),
            h.make_node("Bernoulli", ["pf32"], ["bbf16"], dtype=T.BFLOAT16, seed=55.0),
            h.make_node("Dropout", ["xf64", "rf64", "tr"], ["df64", "dm"], seed=55),
            h.make_node("Dropout", ["xbf16", "rf32", "tr"], ["dbf16", "dbm"], seed=55),
        ],
        [
            tensor("pf32", [16], T.FLOAT),
            tensor("xf64", [16], T.DOUBLE),
            tensor("rf64", [], T.DOUBLE),
            tensor("tr", [], T.BOOL),
            tensor("xbf16", [16], T.BFLOAT16),
            tensor("rf32", [], T.FLOAT),
        ],
        [
            tensor("uf64", [16], T.DOUBLE),
            tensor("nf64", [16], T.DOUBLE),
            tensor("bbf16", [16], T.BFLOAT16),
            tensor("df64", [16], T.DOUBLE),
            tensor("dm", [16], T.BOOL),
            tensor("dbf16", [16], T.BFLOAT16),
            tensor("dbm", [16], T.BOOL),
        ],
        version=18,
    )
    p5 = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    x5 = (np.arange(16, dtype=np.float64) - 7.5) * 0.5
    r5 = np.array(0.25, dtype=np.float64)
    x5_bf16 = ((np.arange(16, dtype=np.float32) - 7.5) * 0.5).astype(bfloat16)
    r5_f32 = np.array(0.25, dtype=np.float32)
    u5_d = uniform_f64(55, 16)
    u5_f = uniform_f32(55, 16)
    m5 = u5_d >= r5
    m5_bf16 = u5_f >= r5_f32
    ref5 = dict(
        uf64=(-2.0 + 7.0 * u5_d).astype(np.float64),
        nf64=(-1.0 + 2.0 * gaussian_f64(55, 16)).astype(np.float64),
        bbf16=(p5 > u5_f).astype(bfloat16),
        df64=np.where(m5, x5 / (1.0 - r5), 0.0).astype(np.float64),
        dm=m5,
        dbf16=np.where(m5_bf16, (x5_bf16.astype(np.float32) / np.float32(1.0 - 0.25)), np.float32(0.0)).astype(bfloat16),
        dbm=m5_bf16,
    )
    samples5 = [
        (dict(pf32=p5, xf64=x5, rf64=r5, tr=np.array(True, np.bool_), xbf16=x5_bf16, rf32=r5_f32), ref5, 0, None)
    ]
    yield "random-f64-and-bf16", g5, "onnx", approx(1e-10, 1e-12, ("uf64", "bbf16", "dm", "dbm"), bf16_tol=(2e-2, 2e-2)), status_shape, samples5

    # 6. CSE merge invariance, If branch stream isolation, and Loop counter progression
    then_g = h.make_graph([h.make_node("RandomUniform", [], ["yt"], shape=[8])], "then_g", [], [tensor("yt", [8])])
    else_g = h.make_graph([h.make_node("RandomUniform", [], ["ye"], shape=[8])], "else_g", [], [tensor("ye", [8])])
    loop_g = h.make_graph(
        [
            h.make_node("RandomUniform", [], ["row"], shape=[5], seed=31.0),
            h.make_node("Identity", ["go"], ["again"]),
        ],
        "loop_g",
        [tensor("i", [], T.INT64), tensor("go", [], T.BOOL)],
        [tensor("again", [], T.BOOL), tensor("row", [5])],
    )
    g6 = model(
        [
            h.make_node("Add", ["x", "x"], ["a"]),
            h.make_node("Add", ["x", "x"], ["b"]),
            h.make_node("RandomUniformLike", ["b"], ["r"]),
            h.make_node("If", ["pick"], ["branch_out"], then_branch=then_g, else_branch=else_g),
            h.make_node("Loop", ["n", "go_in"], ["loop_out"], body=loop_g),
        ],
        [tensor("x", [4]), tensor("pick", [], T.BOOL), tensor("n", [], T.INT64), tensor("go_in", [], T.BOOL)],
        [tensor("a", [4]), tensor("b", [4]), tensor("r", [4]), tensor("branch_out", [8]), tensor("loop_out", [3, 5])],
        version=18,
    )
    x6 = np.array([1.5, -2.0, 0.5, 4.0], dtype=np.float32)
    loop_ref = uniform_f32(31, 15).reshape(3, 5)
    samples6 = []
    for pick, nonce in ((False, 1153), (True, 1153), (True, 2029)):
        # Node tokens verified in IR-2: RandomUniformLike=2, else_g RandomUniform=4, then_g RandomUniform=6.
        branch_seed = nonce + (6 if pick else 4)
        ref6 = dict(
            a=x6 + x6,
            b=x6 + x6,
            r=uniform_f32(nonce + 2, 4),
            branch_out=uniform_f32(branch_seed, 8),
            loop_out=loop_ref,
        )
        feeds6 = dict(x=x6, pick=np.array(pick, np.bool_), n=np.array(3, np.int64), go_in=np.array(True, np.bool_))
        samples6.append((feeds6, ref6, 0, nonce))
    status_loop = {"success": 0, "invalid_shape": 2, "capacity_exceeded": 3}
    yield "random-loop-branch-and-merge", g6, "onnx", approx(0, 0), status_loop, samples6

    # 7. StableHLO explicit rng_bit_generator (THREE_FRY, PHILOX with carry, DEFAULT bytes)
    st7 = """module {
  func.func @main(%k3: tensor<2xui64>, %kp: tensor<3xui64>, %kd: tensor<2xui64>) -> (tensor<2xui64>, tensor<2x2xui64>, tensor<3xui64>, tensor<8xui32>, tensor<2xui64>, tensor<13xui8>) {
    %s3, %b3 = stablehlo.rng_bit_generator %k3, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<2x2xui64>)
    %sp, %bp = stablehlo.rng_bit_generator %kp, algorithm = PHILOX : (tensor<3xui64>) -> (tensor<3xui64>, tensor<8xui32>)
    %sd, %bd = stablehlo.rng_bit_generator %kd, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<13xui8>)
    return %s3, %b3, %sp, %bp, %sd, %bd : tensor<2xui64>, tensor<2x2xui64>, tensor<3xui64>, tensor<8xui32>, tensor<2xui64>, tensor<13xui8>
  }
}"""
    three_expected = np.array(
        [9236835810183407956, 16087790271692313299, 18212823393184779219, 2658481902456610144], np.uint64
    ).reshape(2, 2)
    carry_expected = np.array(
        [4090393677, 3753482255, 1518119633, 634470994, 2219120097, 4035800746, 253345875, 2214098416], np.uint32
    )
    philox_bytes = np.array(
        [1713891541, 3781805453, 3159862348, 2600524760, 4175744164, 1555169499, 2980410603, 159317863], np.uint32
    ).view(np.uint8)[:13]
    feeds7 = {
        0: np.array([1, 2], np.uint64),
        1: np.array([0, 2**64 - 1, 0], np.uint64),
        2: np.array([0, 0], np.uint64),
    }
    ref7 = {
        0: np.array([1, 6], np.uint64),
        1: three_expected,
        2: np.array([0, 1, 1], np.uint64),
        3: carry_expected,
        4: np.array([0, 1], np.uint64),
        5: philox_bytes,
    }
    yield "stablehlo-rng-bit-generator", st7.encode(), "stablehlo", approx(0, 0), None, [(feeds7, ref7, None, None)]

    # 8. StableHLO implicit rng (UNIFORM f64/i32, NORMAL f32, parameter faults code=2)
    st8 = """module {
  func.func @main(%a_f: tensor<f64>, %b_f: tensor<f64>, %a_i: tensor<i32>, %b_i: tensor<i32>, %a_n: tensor<f32>, %b_n: tensor<f32>) -> (tensor<8xf64>, tensor<8xi32>, tensor<8xf32>) {
    %s = stablehlo.constant dense<[8]> : tensor<1xi64>
    %u = stablehlo.rng %a_f, %b_f, %s, distribution = UNIFORM : (tensor<f64>, tensor<f64>, tensor<1xi64>) -> tensor<8xf64>
    %i = stablehlo.rng %a_i, %b_i, %s, distribution = UNIFORM : (tensor<i32>, tensor<i32>, tensor<1xi64>) -> tensor<8xi32>
    %n = stablehlo.rng %a_n, %b_n, %s, distribution = NORMAL : (tensor<f32>, tensor<f32>, tensor<1xi64>) -> tensor<8xf32>
    return %u, %i, %n : tensor<8xf64>, tensor<8xi32>, tensor<8xf32>
  }
}"""
    samples8 = []
    for a_f, b_f, a_i, b_i, a_n, b_n, nonce, code in (
        (-4.0, 3.0, -9, 5, 3.0, 1.5, 1, 0),
        (1.5, 2.5, -100, 100, -2.0, 0.25, 87, 0),
        (3.0, 3.0, -9, 5, 3.0, 1.5, 1, 2),
        (-4.0, 3.0, -9, 5, 3.0, -0.5, 1, 2),
    ):
        feeds8 = {
            0: np.array(a_f, np.float64),
            1: np.array(b_f, np.float64),
            2: np.array(a_i, np.int32),
            3: np.array(b_i, np.int32),
            4: np.array(a_n, np.float32),
            5: np.array(b_n, np.float32),
        }
        if code:
            ref8 = {0: np.zeros(8, np.float64), 1: np.zeros(8, np.int32), 2: np.zeros(8, np.float32)}
        else:
            u_vals = (a_f + (b_f - a_f) * uniform_f64(nonce + 1, 8)).astype(np.float64)
            u_vals = np.where(u_vals >= b_f, a_f, u_vals)
            span = (b_i - a_i) & 0xFFFFFFFF
            i_vals = np.array([a_i + ((philox4x32(nonce + 2, 0, j, 0)[0] * span) >> 32) for j in range(8)], np.int32)
            assert np.all((i_vals >= a_i) & (i_vals < b_i))
            n_vals = (np.float32(a_n) + np.float32(b_n) * gaussian_f32(nonce + 3, 8)).astype(np.float32)
            ref8 = {0: u_vals, 1: i_vals, 2: n_vals}
        samples8.append((feeds8, ref8, code, nonce))
    yield "stablehlo-rng-implicit", st8.encode(), "stablehlo", approx(1e-4, 1e-5, (0, 1)), status_shape, samples8


def check(item):
    name, source, fmt, comp, codes, samples = item
    blob = source if isinstance(source, bytes) else source.SerializeToString(deterministic=True)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{name}/{profile}/{mode}",
                source=d.digest(blob),
                calls=[
                    dict(
                        required=code or 0,
                        feeds=[d.digest(v.tobytes()) for v in data.values()],
                        expected=[] if code else [d.digest(v.tobytes()) for v in ref.values()],
                    )
                    for data, ref, code, _ in samples
                ],
            )
            try:
                elf, manifest, info = d.compile_program(args, profile, mode, blob, format_name=fmt)
                row.update(info)
                for (data, ref, code, r_seed), entry in zip(samples, row["calls"], strict=True):
                    port_records = [None] * len(ref)

                    def record_compare(slot, actual, expected, entry=entry, port_records=port_records, ref=ref):
                        comp(slot, actual, expected)
                        idx = list(ref.keys()).index(slot)
                        rec = dict(
                            name=str(slot),
                            max_abs=float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
                            if actual.size
                            else 0.0,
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

                    result = d.execute(
                        profile, elf, manifest, data, ref, code, codes, comparator=record_compare, random_seed=r_seed
                    )
                    entry["ports"] = [] if code else port_records
                    entry.update(cycles=result["cycles"], observed=result.get("observed", []), status=result["status"])
                if name == "streams-seeded-and-unseeded":
                    p0, p1 = row["calls"][0]["ports"], row["calls"][1]["ports"]
                    for k in range(5):
                        assert p0[k]["execution"] == p1[k]["execution"]
                    assert p0[0]["execution"] == p0[1]["execution"]
                    assert p0[2]["execution"] == p0[3]["execution"]
                    assert p0[5]["execution"] != p0[6]["execution"]
                    assert p0[5]["execution"] != p1[5]["execution"]
                    assert p0[6]["execution"] != p1[6]["execution"]
            except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    for prof in d.PROFILES:
        pair = [r for r in rows if r["id"].startswith(f"{name}/{prof}/")]
        if len(pair) == 2 and all("failure" not in r for r in pair) and name == "random-loop-branch-and-merge":
            assert pair[0]["calls"][-1]["observed"] == pair[1]["calls"][-1]["observed"]
            for c0, c1 in zip(pair[0]["calls"], pair[1]["calls"], strict=True):
                assert c0["observed"] == c1["observed"]
    return rows


if __name__ == "__main__":
    args = options()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for result in pool.map(check, list(population())) for row in result]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["id"] for r in rows}) == len(rows) == 8 * d.VARIANTS_PER_CASE, len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(c["cycles"] > 0 for r in rows for c in r["calls"])
