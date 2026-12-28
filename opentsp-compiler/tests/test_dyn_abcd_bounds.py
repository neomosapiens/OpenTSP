"""Self-contained public API + raw-byte regressions for dynamic-shape cases A, B, C, D.

Covers:
- A: If([3,0,1],[1,2,1]) -> Compress(axis=2) -> ReduceSum([1,2]) (+ transposed, axis=1, mask=F, keepdims=1, controls)
- B: Shape(x)+[0,1] -> 2x Reshape (allowzero=1, axis-swap, allowzero=0 rank-2 copy-5, controls) & scalar NonZero
- C: Gather(w=[10,20], If([1,4],[4,1])) (+ [0,3] vs [1,1], rank-3 indices, axis=1 & rank-1 controls)
- D: Gather(w=[10,20], [N,0] N in [4095,4096]) -> ReduceSum(axis=0) (+ [1,4096], direct & 4094..4095 controls)

Self-contained dynamic-bounds regression cases.
"""
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

V, N, I, L, B = h.make_tensor_value_info, h.make_node, T.INT32, T.INT64, T.BOOL


def _arm(name, shape):
    out = f"{name}_out"
    return h.make_graph([N("Identity", [name], [out])], name, [], [V(out, I, list(shape))])


def _choose(a, b):
    return N("If", ["c"], ["r"], then_branch=_arm("a", a), else_branch=_arm("b", b))


def _c_i64(name, vals):
    return h.make_tensor(name, L, [len(vals)], vals)


def _model(name, ops, ins, outs, init=(), vi=()):
    m = h.make_model(
        h.make_graph(list(ops), name, list(ins), list(outs), list(init), value_info=list(vi)),
        opset_imports=[h.make_opsetid("", 21)],
        ir_version=10,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


def _arr(shape, vals=None):
    vol = int(np.prod(shape, dtype=np.int64))
    if vol == 0:
        return np.empty(shape, dtype=np.int32)
    if vals is not None:
        return np.array(vals, dtype=np.int32).reshape(shape)
    return np.arange(1, vol + 1, dtype=np.int32).reshape(shape)


def _check_bytes(tc, got, want):
    tc.assertEqual(list(got), list(want))
    for k, exp in want.items():
        act = np.asarray(got[k])
        tc.assertEqual(
            (act.dtype, act.shape, act.tobytes()),
            (exp.dtype, exp.shape, exp.tobytes()),
            msg=f"{k}: got {act.dtype}{list(act.shape)}={act.tobytes().hex()} exp {exp.dtype}{list(exp.shape)}={exp.tobytes().hex()}",
        )


def _cases():
    z = np.empty(0, dtype=np.int32)
    out = []

    def add_a(cid, a_sh, b_sh, b_vals, c_ax, r_ax, mask, kd=0, with_c=True):
        a, b = _arr(a_sh), _arr(b_sh, b_vals)
        ins = [V("c", B, []), V("a", I, list(a_sh)), V("b", I, list(b_sh))]
        ops = [_choose(a_sh, b_sh)]
        vi = []
        if with_c:
            ins.append(V("m", B, [len(mask)]))
            ops.append(N("Compress", ["r", "m"], ["q"], axis=c_ax))
            src = "q"
            vi = [V("q", I, [None] * len(a_sh))]
        else:
            src = "r"
        ops += [N("ReduceSum", [src, "ax"], ["y"], keepdims=kd), N("Shape", [src], ["s"])]
        orank = len(a_sh) if kd else len(a_sh) - len(r_ax)
        m = _model(cid, ops, ins, [V("y", I, [None] * orank), V("s", L, [len(a_sh)])], [_c_i64("ax", r_ax)], vi)
        runs = []
        for flag, arr in ((True, a), (False, b)):
            feeds = {"c": np.array(flag), "a": a, "b": b}
            q = arr
            if with_c:
                feeds["m"] = np.array(mask, dtype=bool)
                kept = [j for j in range(min(len(mask), arr.shape[c_ax])) if mask[j]]
                q = np.take(arr, kept, axis=c_ax)
            y = np.sum(q.astype(np.int64), axis=tuple(sorted(r_ax)), keepdims=bool(kd)).astype(np.int32)
            runs.append((f"flag={flag}", feeds, {"y": y, "s": np.array(q.shape, dtype=np.int64)}))
        out.append((cid, m, {}, runs))

    add_a("A_exact", (3, 0, 1), (1, 2, 1), [5, 7], 2, [1, 2], [True])
    add_a("A_transpose_01", (0, 3, 1), (2, 1, 1), [5, 7], 2, [0, 2], [True])
    add_a("A_compress_axis1", (3, 1, 0), (1, 1, 2), [5, 7], 1, [1, 2], [True])
    add_a("A_mask_false", (3, 0, 1), (1, 2, 1), [5, 7], 2, [1, 2], [False])
    add_a("A_keepdims1", (3, 0, 1), (1, 2, 1), [5, 7], 2, [1, 2], [True], kd=1)
    add_a("A_ctrl_no_compress", (3, 0, 1), (1, 2, 1), [5, 7], 2, [1, 2], [True], with_c=False)
    add_a("A_ctrl_all_pos_cap", (3, 1, 1), (1, 2, 1), [5, 7], 2, [1, 2], [True])

    def add_b(cid, x_sh, x_b, z_sh, delta, az=1, two=True):
        ops = [N("Shape", ["x"], ["u"]), N("Add", ["u", "d"], ["p"]),
               N("Reshape", ["z", "p"], ["q"], allowzero=az), N("Shape", ["q"], ["s"])]
        outs = [V("s", L, [len(x_sh)])]
        if two:
            ops += [N("Reshape", ["z", "s"], ["v"], allowzero=az), N("Shape", ["v"], ["t"])]
            outs += [V("t", L, [len(x_sh)])]
        m = _model(cid, ops, [V("x", I, list(x_sh)), V("z", I, list(z_sh))], outs, [_c_i64("d", delta)])
        runs = []
        for n in (2, 3):
            cx = tuple(n if isinstance(d, str) else d for d in x_sh)
            req = [cx[i] + delta[i] for i in range(len(cx))]
            eff = [z_sh[i] if (rv == 0 and az == 0 and i < len(z_sh)) else rv for i, rv in enumerate(req)]
            exp = {"s": np.array(eff, dtype=np.int64)}
            if two:
                exp["t"] = np.array(eff, dtype=np.int64)
            runs.append((f"n={n}", {"x": _arr(cx), "z": _arr(z_sh)}, exp))
        out.append((cid, m, x_b, runs))

    add_b("B_exact", (0, "n"), {"x": [0, (2, 3)]}, (0,), [0, 1], az=1)
    add_b("B_swap_zero_axis1", ("n", 0), {"x": [(2, 3), 0]}, (0,), [1, 0], az=1)
    add_b("B_ctrl_allowzero0_rank1", (0, "n"), {"x": [0, (2, 3)]}, (0,), [0, 1], az=0)
    add_b("B_allowzero0_rank2_copy5", (0, "n"), {"x": [0, (2, 3)]}, (0, 5), [0, 1], az=0)
    add_b("B_ctrl_one_reshape", (0, "n"), {"x": [0, (2, 3)]}, (0,), [0, 1], az=1, two=False)
    m_pos = _model(
        "B_ctrl_pos_cap",
        [N("Shape", ["x"], ["u"]), N("Add", ["u", "d"], ["p"]),
         N("Reshape", ["z", "p"], ["q"], allowzero=1), N("Shape", ["q"], ["s"]),
         N("Reshape", ["z", "s"], ["v"], allowzero=1), N("Shape", ["v"], ["t"])],
        [V("x", I, [1, "n"]), V("z", I, [1, "n"])],
        [V("s", L, [2]), V("t", L, [2])],
        [_c_i64("d", [0, 0])],
    )
    out.append((
        "B_ctrl_pos_cap",
        m_pos,
        {"x": [1, (2, 3)], "z": [1, (2, 3)]},
        [(f"n={n}", {"x": _arr((1, n)), "z": _arr((1, n))},
          {"s": np.array([1, n], np.int64), "t": np.array([1, n], np.int64)}) for n in (2, 3)],
    ))
    m_dir = _model(
        "B_ctrl_direct_shape",
        [N("Shape", ["x"], ["u"]),
         N("Reshape", ["z", "u"], ["q"], allowzero=1), N("Shape", ["q"], ["s"]),
         N("Reshape", ["z", "s"], ["v"], allowzero=1), N("Shape", ["v"], ["t"])],
        [V("x", I, [0, "n"]), V("z", I, [0])],
        [V("s", L, [2]), V("t", L, [2])],
    )
    out.append((
        "B_ctrl_direct_shape",
        m_dir,
        {"x": [0, (2, 3)]},
        [(f"n={n}", {"x": _arr((0, n)), "z": z},
          {"s": np.array([0, n], np.int64), "t": np.array([0, n], np.int64)}) for n in (2, 3)],
    ))
    m_nz = _model(
        "B_probe_scalar_nonzero",
        [N("NonZero", ["x"], ["nz"]), N("Shape", ["nz"], ["s"]),
         N("Reshape", ["z", "s"], ["v"], allowzero=1), N("Shape", ["v"], ["t"])],
        [V("x", I, []), V("z", I, [0])],
        [V("s", L, [2]), V("t", L, [2])],
    )
    out.append((
        "B_probe_scalar_nonzero",
        m_nz,
        {},
        [(f"x={v}", {"x": np.array(v, np.int32), "z": z},
          {"s": np.array([0, int(v != 0)], np.int64), "t": np.array([0, int(v != 0)], np.int64)}) for v in (0, 7)],
    ))

    def add_c(cid, a_sh, b_sh, a_v, b_v, w_v, axis=0):
        a, b, w = _arr(a_sh, a_v), _arr(b_sh, b_v), np.array(w_v, np.int32)
        orank = len(w.shape) - 1 + len(a_sh)
        m = _model(
            cid,
            [_choose(a_sh, b_sh), N("Gather", ["w", "r"], ["g"], axis=axis), N("Shape", ["g"], ["s"])],
            [V("c", B, []), V("a", I, list(a_sh)), V("b", I, list(b_sh)), V("w", I, list(w.shape))],
            [V("s", L, [orank]), V("g", I, [None] * orank)],
        )
        runs = []
        for flag, idx in ((True, a), (False, b)):
            g = np.take(w, idx, axis=axis)
            runs.append((f"flag={flag}", {"c": np.array(flag), "a": a, "b": b, "w": w},
                         {"s": np.array(g.shape, np.int64), "g": g}))
        out.append((cid, m, {}, runs))

    add_c("C_exact", (1, 4), (4, 1), [0, 1, 1, 0], [1, 0, 1, 0], [10, 20], 0)
    add_c("C_0x3_vs_1x1", (0, 3), (1, 1), [], [1], [10, 20], 0)
    add_c("C_rank3_indices", (1, 1, 4), (4, 1, 1), [0, 1, 1, 0], [1, 0, 1, 0], [10, 20], 0)
    add_c("C_ctrl_gather_axis1", (1, 4), (4, 1), [0, 1, 1, 0], [1, 0, 1, 0], [[10, 20], [30, 40]], 1)
    add_c("C_ctrl_rank1_indices", (1,), (4,), [1], [1, 0, 1, 0], [10, 20], 0)

    def add_d(cid, lo, hi, vals, use_gather=True):
        w = np.array([10, 20], np.int32)
        if use_gather:
            ins = [V("r", I, ["n", 0]), V("w", I, [2])]
            ops = [N("Gather", ["w", "r"], ["g"], axis=0), N("Shape", ["g"], ["s"]), N("ReduceSum", ["g", "ax"], ["y"], keepdims=0)]
        else:
            ins = [V("r", I, ["n", 0])]
            ops = [N("Shape", ["r"], ["s"]), N("ReduceSum", ["r", "ax"], ["y"], keepdims=0)]
        m = _model(cid, ops, ins, [V("s", L, [2]), V("y", I, [0])], [_c_i64("ax", [0])])
        runs = []
        for n in vals:
            feeds = {"r": np.empty((n, 0), np.int32)}
            if use_gather:
                feeds["w"] = w
            runs.append((f"n={n}", feeds, {"s": np.array([n, 0], np.int64), "y": z}))
        out.append((cid, m, {"r": [(lo, hi), 0]}, runs))

    add_d("D_exact", 4095, 4096, (4095, 4096), True)
    add_d("D_lo1_hi4096", 1, 4096, (1, 4096), True)
    add_d("D_ctrl_direct_reduce", 4095, 4096, (4095, 4096), False)
    add_d("D_ctrl_boundary_4095", 4094, 4095, (4094, 4095), True)

    # --- Positive-capacity mixed allowzero=0 Reshape([0,3]/[1,2], [0,1]/[2,1]) ---
    def _if2(a1_sh, a2_sh, b1_sh, b2_sh, name):
        t_g = h.make_graph(
            [N("Identity", ["x1"], ["tx"]), N("Identity", ["z1"], ["tz"])],
            f"{name}_t", [], [V("tx", I, list(a1_sh)), V("tz", I, list(a2_sh))],
        )
        e_g = h.make_graph(
            [N("Identity", ["x2"], ["ex"]), N("Identity", ["z2"], ["ez"])],
            f"{name}_e", [], [V("ex", I, list(b1_sh)), V("ez", I, list(b2_sh))],
        )
        return N("If", ["c"], ["x", "z"], then_branch=t_g, else_branch=e_g)

    m_s2 = _model(
        "B_poscap_mixed_az0",
        [
            _if2((0, 3), (0, 1), (1, 2), (2, 1), "s2"),
            N("Shape", ["x"], ["u"]),
            N("Reshape", ["z", "u"], ["q"], allowzero=0),
            N("Shape", ["q"], ["s"]),
            N("ReduceSum", ["q", "ax"], ["y"], keepdims=0),
        ],
        [V("c", B, []), V("x1", I, [0, 3]), V("z1", I, [0, 1]), V("x2", I, [1, 2]), V("z2", I, [2, 1])],
        [V("s", L, [2]), V("y", I, [])],
        [_c_i64("ax", [0, 1])],
        [V("q", I, [None, None])],
    )
    out.append((
        "B_poscap_mixed_az0",
        m_s2,
        {},
        [
            ("flag=True", {"c": np.array(True), "x1": _arr((0, 3)), "z1": _arr((0, 1)),
                           "x2": _arr((1, 2)), "z2": _arr((2, 1), [7, 9])},
             {"s": np.array([0, 3], np.int64), "y": np.array(0, np.int32)}),
            ("flag=False", {"c": np.array(False), "x1": _arr((0, 3)), "z1": _arr((0, 1)),
                            "x2": _arr((1, 2)), "z2": _arr((2, 1), [7, 9])},
             {"s": np.array([1, 2], np.int64), "y": np.array(16, np.int32)}),
        ],
    ))

    # --- Empty-history Reshape([0,5], [0,n-1], allowzero=0) -> Transpose -> Shape -> Reshape(az=1) -> Shape ---
    m_s3_perm = _model(
        "B_empty_hist_permute_chain",
        [
            N("Shape", ["x"], ["u"]),
            N("Add", ["u", "d"], ["p"]),
            N("Reshape", ["z", "p"], ["q"], allowzero=0),
            N("Transpose", ["q"], ["tr"], perm=[1, 0]),
            N("Shape", ["tr"], ["s"]),
            N("Reshape", ["z", "s"], ["v"], allowzero=1),
            N("Shape", ["v"], ["t"]),
        ],
        [V("x", I, [0, "n"]), V("z", I, [0, 5])],
        [V("s", L, [2]), V("t", L, [2])],
        [_c_i64("d", [0, -1])],
    )
    out.append((
        "B_empty_hist_permute_chain",
        m_s3_perm,
        {"x": [0, (1, 2)]},
        [(f"n={n}", {"x": _arr((0, n)), "z": _arr((0, 5))},
          {"s": np.array([5 if n == 1 else 1, 0], np.int64),
           "t": np.array([5 if n == 1 else 1, 0], np.int64)}) for n in (1, 2)],
    ))

    # --- Empty-history Reshape([0,5], [0,n-1], allowzero=0) -> Transpose([1,0]) -> Scan(axis=0) ---
    # Note: Transpose keeps the exact same iteration axis semantics while avoiding onnx.reference
    # op_scan.py:48 ("Scan is not implemented for other input axes than 0.").
    scan_body = h.make_graph(
        [N("Add", ["st", "one"], ["st_out"]), N("Identity", ["st_out"], ["ys"])],
        "scan_cnt_body",
        [V("st", I, []), V("xi", I, [0])],
        [V("st_out", I, []), V("ys", I, [])],
        [h.make_tensor("one", I, [], [1])],
    )
    m_s3_scan = _model(
        "B_empty_hist_scan",
        [
            N("Shape", ["x"], ["u"]),
            N("Add", ["u", "d"], ["p"]),
            N("Reshape", ["z", "p"], ["q"], allowzero=0),
            N("Transpose", ["q"], ["qt"], perm=[1, 0]),
            N("Scan", ["init_st", "qt"], ["final_st", "ys_all"],
              body=scan_body, num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0]),
        ],
        [V("x", I, [0, "n"]), V("z", I, [0, 5]), V("init_st", I, [])],
        [V("final_st", I, []), V("ys_all", I, [None])],
        [_c_i64("d", [0, -1])],
        [V("q", I, [0, None]), V("qt", I, [None, 0])],
    )
    out.append((
        "B_empty_hist_scan",
        m_s3_scan,
        {"x": [0, (1, 2)]},
        [(f"n={n}", {"x": _arr((0, n)), "z": _arr((0, 5)), "init_st": np.array(0, np.int32)},
          {"final_st": np.array(5 if n == 1 else 1, np.int32),
           "ys_all": np.arange(1, (5 if n == 1 else 1) + 1, dtype=np.int32)}) for n in (1, 2)],
    ))

    # --- Control: allowzero=0 with no matching source axis and strictly positive [2,3] (no zero supplied) ---
    m_s3_noheld = _model(
        "B_az0_no_held_axis",
        [
            N("Shape", ["x"], ["u"]),
            N("Add", ["u", "d"], ["p"]),
            N("Reshape", ["z", "p"], ["q"], allowzero=0),
            N("Shape", ["q"], ["s"]),
        ],
        [V("x", I, [0, "n"]), V("z", I, [0])],
        [V("s", L, [2])],
        [_c_i64("d", [0, 1])],
    )
    out.append((
        "B_az0_no_held_axis",
        m_s3_noheld,
        {"x": [0, (1, 2)]},
        [(f"n={n}", {"x": _arr((0, n)), "z": z}, {"s": np.array([0, n + 1], np.int64)}) for n in (1, 2)],
    ))
    return out


class DynABCDBoundsTest(unittest.TestCase):
    def _run_cases(self, predicate):
        import sys
        import traceback

        unraisables = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = lambda a: unraisables.append(
            "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback))
        )
        try:
            matched = 0
            for cid, model, bounds, runs in _cases():
                if not predicate(cid):
                    continue
                matched += 1
                out_names = [o.name for o in model.graph.output]
                ref = ReferenceEvaluator(model)
                verified_runs = []
                for label, feeds, want in runs:
                    self.assertEqual(list(want), out_names)
                    got_ref = dict(zip(out_names, ref.run(out_names, feeds), strict=True))
                    _check_bytes(self, got_ref, want)
                    verified_runs.append((label, feeds, want))
                for profile in ("mini", "ref"):
                    for optimize in (False, True):
                        with self.subTest(case=cid, profile=profile, optimize=optimize):
                            with tempfile.TemporaryDirectory() as td:
                                dep = compile_onnx(
                                    model,
                                    work_dir=td,
                                    input_shapes=bounds,
                                    config=DeploymentConfig(profile=profile, optimize=optimize),
                                )
                                with load(dep) as handle:
                                    for label, feeds, want in verified_runs:
                                        with self.subTest(case=cid, run=label, profile=profile, optimize=optimize):
                                            _check_bytes(self, handle.invoke(feeds).outputs, want)
            self.assertGreater(matched, 0)
        finally:
            sys.unraisablehook = old_hook
        self.assertEqual(unraisables, [])

    def test_b_exact_silent_extent_loss(self):
        self._run_cases(lambda cid: cid == "B_exact")

    def test_all_fast_abcd_and_s3_cases_public_and_raw_bytes(self):
        self._run_cases(lambda cid: cid not in ("B_exact", "D_lo1_hi4096"))

    def test_d_lo1_hi4096_large_variants_public_and_raw_bytes(self):
        self._run_cases(lambda cid: cid == "D_lo1_hi4096")

    def test_positive_volume_reshape_unknown_shape_scan(self):
        from tspc.faults import DeviceFault

        del DeviceFault
        for use_const in (False, True):
            for axis in (0, 1):
                nodes = []
                ins = [V("sh", L, [2]), V("init_st", I, [])]
                base_feed = {}
                if use_const:
                    nodes.append(
                        N(
                            "Constant",
                            [],
                            ["z"],
                            value=onnx.numpy_helper.from_array(np.arange(1, 7, dtype=np.int32)),
                        )
                    )
                else:
                    ins.insert(0, V("z", I, [6]))
                    base_feed["z"] = np.arange(1, 7, dtype=np.int32)
                scan_body = h.make_graph(
                    [N("Add", ["st", "one"], ["st_out"]), N("Identity", ["st_out"], ["ys"])],
                    f"posvol_cnt_c{int(use_const)}_a{axis}",
                    [V("st", I, []), V("xi", I, [None])],
                    [V("st_out", I, []), V("ys", I, [])],
                    [h.make_tensor("one", I, [], [1])],
                )
                nodes += [
                    N("Reshape", ["z", "sh"], ["q"], allowzero=0),
                    N(
                        "Scan",
                        ["init_st", "q"],
                        ["final_st", "ys_all"],
                        body=scan_body,
                        num_scan_inputs=1,
                        scan_input_axes=[axis],
                        scan_output_axes=[0],
                    ),
                ]
                model = _model(
                    f"posvol_reshape_scan_c{int(use_const)}_ax{axis}",
                    nodes,
                    ins,
                    [V("final_st", I, []), V("ys_all", I, [None])],
                    vi=[V("q", I, [None, None])],
                )
                ref = ReferenceEvaluator(model) if axis == 0 else None
                for profile in ("mini", "ref"):
                    for optimize in (False, True):
                        with self.subTest(const=use_const, axis=axis, profile=profile, optimize=optimize):
                            with tempfile.TemporaryDirectory() as td:
                                dep = compile_onnx(
                                    model,
                                    work_dir=td,
                                    config=DeploymentConfig(profile=profile, optimize=optimize),
                                )
                                with load(dep) as handle:
                                    for sh in ([2, 3], [1, 6], [6, 1]):
                                        feed = dict(
                                            base_feed,
                                            sh=np.array(sh, dtype=np.int64),
                                            init_st=np.array(0, dtype=np.int32),
                                        )
                                        want_n = sh[axis]
                                        want = {
                                            "final_st": np.array(want_n, dtype=np.int32),
                                            "ys_all": np.arange(1, want_n + 1, dtype=np.int32),
                                        }
                                        if ref is not None:
                                            got_ref = dict(zip(["final_st", "ys_all"], ref.run(None, feed), strict=True))
                                            _check_bytes(self, got_ref, want)
                                        with self.subTest(shape=sh):
                                            _check_bytes(self, handle.invoke(feed).outputs, want)

    def test_az0_no_held_axis_genuine_mixed_zero(self):
        from tspc.faults import DeviceFault

        z = np.empty(0, dtype=np.int32)
        model = _model(
            "B_az0_no_held_axis_mixed_zero",
            [
                N("Shape", ["x"], ["u"]),
                N("Add", ["u", "d"], ["p"]),
                N("Reshape", ["z", "p"], ["q"], allowzero=0),
                N("Shape", ["q"], ["s"]),
            ],
            [V("x", I, [0, "n"]), V("z", I, [0])],
            [V("s", L, [2])],
            [_c_i64("d", [0, -1])],
        )
        bounds = {"x": [0, (1, 2)]}
        ref = ReferenceEvaluator(model)
        # Valid n=2 -> requested [0, 1] -> output [0, 1]
        feed_ok = {"x": _arr((0, 2)), "z": z}
        want_ok = {"s": np.array([0, 1], np.int64)}
        _check_bytes(self, dict(zip(["s"], ref.run(["s"], feed_ok), strict=True)), want_ok)
        # Invalid n=1 -> requested [0, 0] with allowzero=0 and no held axis 1 -> status 2
        feed_bad = {"x": _arr((0, 1)), "z": z}
        with self.assertRaises(Exception):
            ref.run(["s"], feed_bad)
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize):
                    with tempfile.TemporaryDirectory() as td:
                        dep = compile_onnx(
                            model,
                            work_dir=td,
                            input_shapes=bounds,
                            config=DeploymentConfig(profile=profile, optimize=optimize),
                        )
                        with load(dep) as handle:
                            _check_bytes(self, handle.invoke(feed_ok).outputs, want_ok)
                            with self.assertRaises(DeviceFault) as ctx:
                                handle.invoke(feed_bad)
                            self.assertIn("native execution status 2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
