"""Verify ONNX DFT, STFT, and BF16/F64 Softmax/LogSoftmax edge semantics on the ISS."""
from concurrent.futures import ThreadPoolExecutor
import json

from ml_dtypes import bfloat16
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


def population():
    status_shape = {"success": 0, "invalid_shape": 2}

    # 1. DFT opset 20 runtime axis switching + invalid component-axis fault
    g_dft_axis = model(
        [h.make_node("DFT", ["X", "", "axis"], ["Y"])],
        [tensor("X", [1, 4, 4, 1]), tensor("axis", [], T.INT64)],
        [tensor("Y", [1, 4, 4, 2])],
        version=20,
    )
    rng = np.random.default_rng(1301)
    x_dft_axis = rng.standard_normal((1, 4, 4, 1)).astype(np.float32)
    samples_dft_axis = []
    for ax, code in ((1, 0), (-2, 0), (3, 2)):
        feeds = {"X": x_dft_axis, "axis": np.array(ax, dtype=np.int64)}
        ref = {"Y": np.zeros((1, 4, 4, 2), dtype=np.float32)} if code else run_ref(g_dft_axis, feeds)
        samples_dft_axis.append((feeds, ref, code))
    yield "dft-runtime-axis-switch", g_dft_axis, approx(1e-4, 1e-5), status_shape, samples_dft_axis

    # 2. DFT opset 20 onesided f64 even/odd zero-padded rfft + mismatch length fault
    g_dft_rfft = model(
        [h.make_node("DFT", ["X", "dft_length", "axis"], ["Y"], onesided=1)],
        [tensor("X", [1, 5, 1], T.DOUBLE), tensor("dft_length", [], T.INT64), tensor("axis", [], T.INT64)],
        [tensor("Y", [1, 5, 2], T.DOUBLE)],
        version=20,
    )
    rng = np.random.default_rng(1302)
    x_rfft = rng.standard_normal((1, 5, 1)).astype(np.float64)
    samples_rfft = []
    for dft_len, code in ((8, 0), (9, 0), (7, 2)):
        feeds = {
            "X": x_rfft,
            "dft_length": np.array(dft_len, dtype=np.int64),
            "axis": np.array(1, dtype=np.int64),
        }
        ref = {"Y": np.zeros((1, 5, 2), dtype=np.float64)} if code else run_ref(g_dft_rfft, feeds)
        samples_rfft.append((feeds, ref, code))
    yield "dft-rfft-pad-odd-f64", g_dft_rfft, approx(1e-10, 1e-12), status_shape, samples_rfft

    # 3. DFT opset 19 inverse onesided irfft in float16
    g_irfft = model(
        [h.make_node("DFT", ["X"], ["Y"], inverse=1, onesided=1, axis=1)],
        [tensor("X", [2, 4, 2], T.FLOAT16)],
        [tensor("Y", [2, 6, 1], T.FLOAT16)],
        version=19,
    )
    rng = np.random.default_rng(1303)
    samples_irfft = []
    for _ in range(2):
        sig = rng.standard_normal((2, 6)).astype(np.float32)
        spec = np.fft.rfft(sig, axis=1)
        x_spec = np.stack([spec.real, spec.imag], axis=-1).astype(np.float16)
        feeds = {"X": x_spec}
        samples_irfft.append((feeds, run_ref(g_irfft, feeds), None))
    yield "dft-irfft-f16", g_irfft, approx(5e-3, 5e-3), None, samples_irfft

    # 4. STFT complex signal, runtime frame_step, custom window, and invalid hop fault
    g_stft = model(
        [h.make_node("STFT", ["signal", "frame_step", "window"], ["Y"], onesided=0)],
        [tensor("signal", [1, 14, 2]), tensor("frame_step", [], T.INT64), tensor("window", [4])],
        [tensor("Y", [1, 3, 4, 2])],
        version=17,
    )
    rng = np.random.default_rng(1304)
    sig_stft = rng.standard_normal((1, 14, 2)).astype(np.float32)
    win_stft = rng.uniform(0.2, 1.0, size=(4,)).astype(np.float32)
    samples_stft = []
    for step, code in ((4, 0), (5, 0), (3, 2)):
        feeds = {
            "signal": sig_stft,
            "frame_step": np.array(step, dtype=np.int64),
            "window": win_stft,
        }
        ref = {"Y": np.zeros((1, 3, 4, 2), dtype=np.float32)} if code else run_ref(g_stft, feeds)
        samples_stft.append((feeds, ref, code))
    yield "stft-live-hop-complex-window", g_stft, approx(1e-4, 1e-5), status_shape, samples_stft

    # 5. BF16 Softmax + LogSoftmax on axis=-1
    g_bf16 = model(
        [
            h.make_node("Softmax", ["X"], ["P"], axis=-1),
            h.make_node("LogSoftmax", ["X"], ["L"], axis=-1),
        ],
        [tensor("X", [2, 3, 5], T.BFLOAT16)],
        [tensor("P", [2, 3, 5], T.BFLOAT16), tensor("L", [2, 3, 5], T.BFLOAT16)],
        version=18,
    )
    rng = np.random.default_rng(1305)
    samples_bf16 = []
    for shift in (0.0, -100.0):
        feeds = {"X": (rng.standard_normal((2, 3, 5)).astype(np.float32) + shift).astype(bfloat16)}
        samples_bf16.append((feeds, run_ref(g_bf16, feeds), None))
    yield "softmax-bf16-axis", g_bf16, approx(2e-2, 2e-2), None, samples_bf16

    # 6. F64 Softmax + LogSoftmax on axis=1 with large positive shift
    g_f64 = model(
        [
            h.make_node("Softmax", ["X"], ["P"], axis=1),
            h.make_node("LogSoftmax", ["X"], ["L"], axis=1),
        ],
        [tensor("X", [2, 4, 3], T.DOUBLE)],
        [tensor("P", [2, 4, 3], T.DOUBLE), tensor("L", [2, 4, 3], T.DOUBLE)],
        version=18,
    )
    rng = np.random.default_rng(1306)
    samples_f64 = []
    for shift in (0.0, 1000.0):
        feeds = {"X": (rng.standard_normal((2, 4, 3)) + shift).astype(np.float64)}
        samples_f64.append((feeds, run_ref(g_f64, feeds), None))
    yield "softmax-f64-axis", g_f64, approx(1e-10, 1e-12), None, samples_f64


def check(item):
    name, graph, comp, codes, samples = item
    blob = graph.SerializeToString(deterministic=True)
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
                    for data, ref, code in samples
                ],
            )
            try:
                elf, manifest, info = d.compile_program(args, profile, mode, blob)
                row.update(info)
                for (data, ref, code), entry in zip(samples, row["calls"], strict=True):
                    port_records = [None] * len(ref)

                    def record_compare(slot, actual, expected, entry=entry, port_records=port_records, ref=ref):
                        comp(slot, actual, expected)
                        idx = list(ref.keys()).index(slot)
                        rec = dict(
                            name=slot,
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

                    result = d.execute(profile, elf, manifest, data, ref, code, codes, comparator=record_compare)
                    entry["ports"] = [] if code else port_records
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
