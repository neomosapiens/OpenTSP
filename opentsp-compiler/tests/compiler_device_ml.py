"""Verify TfIdfVectorizer, preview training optimizers, and ML estimator edge semantics on the ISS."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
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
        if rtol == 0 and atol == 0:
            np.testing.assert_array_equal(a, e)
        else:
            np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True)

    return check


def run_ref(graph, feeds):
    onnx.checker.check_model(graph, full_check=True)
    vals = ReferenceEvaluator(graph).run(None, feeds)
    return {
        o.name: np.asarray(val, dtype=h.tensor_dtype_to_np_dtype(o.type.tensor_type.elem_type))
        for o, val in zip(graph.graph.output, vals, strict=True)
        if o.name
    }


def domain_model(nodes, inputs, outputs, domain, dom_version=1):
    return h.make_model(
        h.make_graph(nodes, "source", inputs, outputs),
        opset_imports=[h.make_opsetid(domain, dom_version), h.make_opsetid("", 21)],
    )


def tfidf_ref(
    x,
    *,
    mode,
    min_gram_length,
    max_gram_length,
    max_skip_count,
    ngram_counts,
    ngram_indexes,
    pool_int64s,
    weights=None,
):
    rows = x.shape[0] if x.ndim == 2 else 1
    tokens = x.shape[-1]
    cols = max(ngram_indexes) + 1
    out = np.zeros((rows, cols), dtype=np.float32)
    offsets = list(ngram_counts) + [len(pool_int64s)]
    term = 0
    for size in range(1, len(offsets)):
        start_off, end_off = offsets[size - 1], offsets[size]
        for a in range(start_off, end_off, size):
            gram = pool_int64s[a : a + size]
            if min_gram_length <= size <= max_gram_length and size <= tokens:
                max_skip = 0 if size == 1 else min(max_skip_count, (tokens - size) // (size - 1))
                for b in range(rows):
                    row_vals = x[b] if x.ndim == 2 else x
                    count = 0
                    for step in range(1, max_skip + 2):
                        for s in range(tokens - (size - 1) * step):
                            if all(int(row_vals[s + j * step]) == int(gram[j]) for j in range(size)):
                                count += 1
                    w = 1.0 if (weights is None or mode == "TF") else float(weights[term])
                    val = w * (1 if mode == "IDF" and count != 0 else 0 if mode == "IDF" else count)
                    out[b, ngram_indexes[term]] = np.float32(out[b, ngram_indexes[term]] + np.float32(val))
            term += 1
    assert term == len(ngram_indexes)
    return out if x.ndim == 2 else out[0]


def tree_ensemble_ref(
    x,
    *,
    tree_roots,
    n_targets,
    aggregate_function,
    post_transform,
    nodes_featureids,
    nodes_modes,
    nodes_splits,
    nodes_trueleafs,
    nodes_falseleafs,
    nodes_truenodeids,
    nodes_falsenodeids,
    nodes_missing_value_tracks_true,
    leaf_targetids,
    leaf_weights,
    membership_values=None,
):
    x64 = np.asarray(x, dtype=np.float64)
    rows = x64.shape[0]
    out = np.zeros((rows, n_targets), dtype=x.dtype)
    n_trees = len(tree_roots)
    bound = np.finfo(x.dtype).max
    for r in range(rows):
        init = float(bound) if aggregate_function == 2 else float(-bound) if aggregate_function == 3 else 0.0
        scores = [init] * n_targets
        for root in tree_roots:
            n = root
            while True:
                if nodes_trueleafs[n] and nodes_falseleafs[n] and nodes_truenodeids[n] == nodes_falsenodeids[n]:
                    n = nodes_truenodeids[n]
                    break
                v = float(x64[r, nodes_featureids[n]])
                b = float(nodes_splits[n])
                if np.isnan(v):
                    take = bool(nodes_missing_value_tracks_true[n])
                else:
                    mode = int(nodes_modes[n])
                    if mode == 0:
                        take = v <= b
                    elif mode == 1:
                        take = v < b
                    elif mode == 2:
                        take = v >= b
                    elif mode == 3:
                        take = v > b
                    elif mode == 4:
                        take = v == b
                    elif mode == 5:
                        take = v != b
                    else:
                        raise ValueError(f"Unsupported mode {mode}")
                leaf = nodes_trueleafs[n] if take else nodes_falseleafs[n]
                n = nodes_truenodeids[n] if take else nodes_falsenodeids[n]
                if leaf:
                    break
            t = leaf_targetids[n]
            w = float(leaf_weights[n])
            if aggregate_function == 2:
                scores[t] = min(scores[t], w)
            elif aggregate_function == 3:
                scores[t] = max(scores[t], w)
            elif aggregate_function == 0:
                scores[t] += w / n_trees
            else:
                scores[t] += w
        s = np.array(scores, dtype=np.float64)
        if post_transform in (1, 3):
            hi = np.max(s)
            if post_transform == 3:
                e = np.where(np.abs(s) <= 1e-7, s * np.exp(-hi), np.exp(s - hi))
            else:
                e = np.exp(s - hi)
            den = np.sum(e)
            s = np.full_like(s, 0.5) if den == 0 else e / den
        elif post_transform == 2:
            s = 1.0 / (1.0 + np.exp(-s))
        out[r] = s.astype(x.dtype)
    return out


def _verify_ml_oracles():
    # Cross-check tfidf_ref against ReferenceEvaluator on injective ngram_indexes.
    tf_ctrl = dict(
        min_gram_length=1,
        max_gram_length=2,
        max_skip_count=1,
        ngram_counts=[0, 2],
        ngram_indexes=[0, 1, 2, 3, 4],
        pool_int64s=[10, 20, 10, 20, 20, 30, 10, 30],
        weights=[0.5, 1.5, 2.0, 0.75, 1.25],
    )
    x_tf = np.array([[10, 20, 30, 10, 20, 30], [99, 10, 99, 20, 10, 30]], dtype=np.int64)
    for m_name in ("TF", "IDF", "TFIDF"):
        g_ctrl = model(
            [h.make_node("TfIdfVectorizer", ["X"], ["Y"], mode=m_name, **tf_ctrl)],
            [tensor("X", [2, 6], T.INT64)],
            [tensor("Y", [2, 5])],
            version=21,
        )
        np.testing.assert_allclose(
            tfidf_ref(x_tf, mode=m_name, **tf_ctrl),
            run_ref(g_ctrl, {"X": x_tf})["Y"],
            rtol=1e-6,
            atol=1e-7,
        )

    # Cross-check tree_ensemble_ref against ReferenceEvaluator on non-NaN post_transform=0.
    tree_ctrl = dict(
        tree_roots=[0, 3],
        n_targets=2,
        aggregate_function=0,
        post_transform=0,
        nodes_featureids=[0, 1, 0, 1, 0, 1],
        nodes_modes=[0, 1, 2, 3, 4, 5],
        nodes_splits=[0.5, -0.5, 1.5, 0.0, 2.0, -1.0],
        nodes_trueleafs=[0, 1, 1, 0, 1, 1],
        nodes_falseleafs=[0, 1, 1, 0, 1, 1],
        nodes_truenodeids=[1, 0, 2, 4, 4, 6],
        nodes_falsenodeids=[2, 1, 3, 5, 5, 7],
        nodes_missing_value_tracks_true=[1, 0, 1, 0, 1, 0],
        leaf_targetids=[0, 1, 0, 1, 0, 1, 0, 1],
        leaf_weights=[1.2, -0.4, 0.8, 1.5, -0.6, 0.9, 2.1, -1.1],
    )
    g_tree_ctrl = domain_model(
        [
            h.make_node(
                "TreeEnsemble",
                ["X"],
                ["Y"],
                domain="ai.onnx.ml",
                **{
                    k: (
                        nh.from_array(np.array(v, dtype=np.uint8))
                        if k == "nodes_modes"
                        else nh.from_array(np.array(v, dtype=np.float32))
                        if k in ("nodes_splits", "leaf_weights")
                        else v
                    )
                    for k, v in tree_ctrl.items()
                },
            )
        ],
        [tensor("X", [3, 2])],
        [tensor("Y", [3, 2])],
        "ai.onnx.ml",
        5,
    )
    x_tr = np.array([[0.5, -0.5], [1.5, 0.1], [2.0, -1.0]], dtype=np.float32)
    np.testing.assert_allclose(
        tree_ensemble_ref(x_tr, **tree_ctrl),
        run_ref(g_tree_ctrl, {"X": x_tr})["Y"],
        rtol=1e-6,
        atol=1e-7,
    )


def population():
    _verify_ml_oracles()

    # 1. TfIdfVectorizer (IDF + TFIDF) on INT64 input with weights, skips, and duplicate column targets
    tfidf_attrs = dict(
        min_gram_length=1,
        max_gram_length=2,
        max_skip_count=1,
        ngram_counts=[0, 2],
        ngram_indexes=[0, 1, 0, 2, 3],
        pool_int64s=[10, 20, 10, 20, 20, 30, 10, 30],
        weights=[0.5, 1.5, 2.0, 0.75, 1.25],
    )
    g_tfidf = model(
        [
            h.make_node("TfIdfVectorizer", ["X"], ["Y_idf"], mode="IDF", **tfidf_attrs),
            h.make_node("TfIdfVectorizer", ["X"], ["Y_tfidf"], mode="TFIDF", **tfidf_attrs),
        ],
        [tensor("X", [2, 6], T.INT64)],
        [tensor("Y_idf", [2, 4]), tensor("Y_tfidf", [2, 4])],
        version=21,
    )
    samples_tfidf = []
    for arr in (
        np.array([[10, 20, 30, 10, 20, 30], [20, 20, 10, 30, 10, 20]], dtype=np.int64),
        np.array([[99, 10, 99, 20, 10, 30], [10, 10, 20, 20, 30, 30]], dtype=np.int64),
    ):
        onnx.checker.check_model(g_tfidf, full_check=True)
        feeds = {"X": arr}
        ref = {
            "Y_idf": tfidf_ref(arr, mode="IDF", **tfidf_attrs),
            "Y_tfidf": tfidf_ref(arr, mode="TFIDF", **tfidf_attrs),
        }
        samples_tfidf.append((feeds, ref, None))
    yield "tfidf-idf-tfidf-weights-i64", g_tfidf, approx(1e-5, 1e-6), None, samples_tfidf

    # 2. Adam with runtime step T in {0, 1, 10} and norm_coefficient_post on the same compiled ELF
    g_adam = domain_model(
        [
            h.make_node(
                "Adam",
                ["R", "T", "X", "G", "V", "H"],
                ["X_new", "V_new", "H_new"],
                domain="ai.onnx.preview.training",
                alpha=0.9,
                beta=0.99,
                epsilon=1e-6,
                norm_coefficient=0.01,
                norm_coefficient_post=0.02,
            )
        ],
        [
            tensor("R", []),
            tensor("T", [], T.INT64),
            tensor("X", [4]),
            tensor("G", [4]),
            tensor("V", [4]),
            tensor("H", [4]),
        ],
        [tensor("X_new", [4]), tensor("V_new", [4]), tensor("H_new", [4])],
        "ai.onnx.preview.training",
    )
    rng = np.random.default_rng(1402)
    adam_base = dict(
        R=np.array(0.05, dtype=np.float32),
        T=None,
        X=rng.standard_normal(4).astype(np.float32),
        G=rng.standard_normal(4).astype(np.float32),
        V=rng.standard_normal(4).astype(np.float32),
        H=(np.abs(rng.standard_normal(4)) + 0.1).astype(np.float32),
    )
    samples_adam = []
    for step in (0, 1, 10):
        feeds = dict(adam_base, T=np.array(step, dtype=np.int64))
        samples_adam.append((feeds, run_ref(g_adam, feeds), None))
    yield "adam-runtime-step-zero-and-post", g_adam, approx(1e-4, 1e-5), None, samples_adam

    # 3. Adagrad in f64 with 2 parameter groups, decay_factor, and runtime T in {0, 5}
    g_adagrad = domain_model(
        [
            h.make_node(
                "Adagrad",
                ["R", "T", "X1", "X2", "G1", "G2", "H1", "H2"],
                ["X1_new", "X2_new", "H1_new", "H2_new"],
                domain="ai.onnx.preview.training",
                decay_factor=0.1,
                epsilon=1e-6,
                norm_coefficient=0.005,
            )
        ],
        [
            tensor("R", [], T.DOUBLE),
            tensor("T", [], T.INT64),
            tensor("X1", [2], T.DOUBLE),
            tensor("X2", [3], T.DOUBLE),
            tensor("G1", [2], T.DOUBLE),
            tensor("G2", [3], T.DOUBLE),
            tensor("H1", [2], T.DOUBLE),
            tensor("H2", [3], T.DOUBLE),
        ],
        [
            tensor("X1_new", [2], T.DOUBLE),
            tensor("X2_new", [3], T.DOUBLE),
            tensor("H1_new", [2], T.DOUBLE),
            tensor("H2_new", [3], T.DOUBLE),
        ],
        "ai.onnx.preview.training",
    )
    rng = np.random.default_rng(1403)
    ada_base = dict(
        R=np.array(0.25, dtype=np.float64),
        T=None,
        X1=rng.standard_normal(2).astype(np.float64),
        X2=rng.standard_normal(3).astype(np.float64),
        G1=rng.standard_normal(2).astype(np.float64),
        G2=rng.standard_normal(3).astype(np.float64),
        H1=(np.abs(rng.standard_normal(2)) + 0.05).astype(np.float64),
        H2=(np.abs(rng.standard_normal(3)) + 0.05).astype(np.float64),
    )
    samples_adagrad = []
    for step in (0, 5):
        feeds = dict(ada_base, T=np.array(step, dtype=np.int64))
        samples_adagrad.append((feeds, run_ref(g_adagrad, feeds), None))
    yield "adagrad-f64-decay-and-multi", g_adagrad, approx(1e-10, 1e-12), None, samples_adagrad

    # 4. Momentum (nesterov) with runtime T in {0, 1}
    g_mom = domain_model(
        [
            h.make_node(
                "Momentum",
                ["R", "T", "X", "G", "V"],
                ["X_new", "V_new"],
                domain="ai.onnx.preview.training",
                alpha=0.9,
                beta=0.25,
                mode="nesterov",
                norm_coefficient=0.01,
            )
        ],
        [
            tensor("R", []),
            tensor("T", [], T.INT64),
            tensor("X", [4]),
            tensor("G", [4]),
            tensor("V", [4]),
        ],
        [tensor("X_new", [4]), tensor("V_new", [4])],
        "ai.onnx.preview.training",
    )
    rng = np.random.default_rng(1404)
    mom_base = dict(
        R=np.array(0.1, dtype=np.float32),
        T=None,
        X=rng.standard_normal(4).astype(np.float32),
        G=rng.standard_normal(4).astype(np.float32),
        V=rng.standard_normal(4).astype(np.float32),
    )
    samples_mom = []
    for step in (0, 1):
        feeds = dict(mom_base, T=np.array(step, dtype=np.int64))
        samples_mom.append((feeds, run_ref(g_mom, feeds), None))
    yield "momentum-runtime-step-nesterov", g_mom, approx(1e-4, 1e-5), None, samples_mom

    # 5. ArrayFeatureExtractor with positive, negative wrap, and out-of-bounds fault (code=1)
    g_afe = domain_model(
        [h.make_node("ArrayFeatureExtractor", ["X", "I"], ["Y"], domain="ai.onnx.ml")],
        [tensor("X", [2, 5]), tensor("I", [3], T.INT64)],
        [tensor("Y", [2, 3])],
        "ai.onnx.ml",
        5,
    )
    x_afe = np.arange(10, dtype=np.float32).reshape(2, 5) * 0.5 - 2.0
    samples_afe = []
    for idx, code in (([0, 3, 4], 0), ([-1, -5, 2], 0), ([0, 5, 1], 1)):
        feeds = {"X": x_afe, "I": np.array(idx, dtype=np.int64)}
        ref = {"Y": np.zeros((2, 3), dtype=np.float32)} if code else run_ref(g_afe, feeds)
        samples_afe.append((feeds, ref, code))
    yield "afe-negative-and-oob-fault", g_afe, approx(0, 0), {"success": 0, "index_out_of_range": 1}, samples_afe

    # 6. TreeEnsemble (2 trees, n_targets=2, AVERAGE, SOFTMAX, NaN missing tracking, all 6 predicates)
    tree_attrs = dict(
        tree_roots=[0, 3],
        n_targets=2,
        aggregate_function=0,
        post_transform=1,
        nodes_featureids=[0, 1, 0, 1, 0, 1],
        nodes_modes=[0, 1, 2, 3, 4, 5],
        nodes_splits=[0.5, -0.5, 1.5, 0.0, 2.0, -1.0],
        nodes_trueleafs=[0, 1, 1, 0, 1, 1],
        nodes_falseleafs=[0, 1, 1, 0, 1, 1],
        nodes_truenodeids=[1, 0, 2, 4, 4, 6],
        nodes_falsenodeids=[2, 1, 3, 5, 5, 7],
        nodes_missing_value_tracks_true=[1, 0, 1, 0, 1, 0],
        leaf_targetids=[0, 1, 0, 1, 0, 1, 0, 1],
        leaf_weights=[1.2, -0.4, 0.8, 1.5, -0.6, 0.9, 2.1, -1.1],
    )
    g_tree = domain_model(
        [
            h.make_node(
                "TreeEnsemble",
                ["X"],
                ["Y"],
                domain="ai.onnx.ml",
                **{
                    k: (
                        nh.from_array(np.array(v, dtype=np.uint8))
                        if k == "nodes_modes"
                        else nh.from_array(np.array(v, dtype=np.float32))
                        if k in ("nodes_splits", "leaf_weights")
                        else v
                    )
                    for k, v in tree_attrs.items()
                },
            )
        ],
        [tensor("X", [4, 2])],
        [tensor("Y", [4, 2])],
        "ai.onnx.ml",
        5,
    )
    onnx.checker.check_model(g_tree, full_check=True)
    samples_tree = []
    for arr in (
        np.array([[0.5, -0.5], [1.5, 0.1], [2.0, -1.0], [np.nan, 0.0]], dtype=np.float32),
        np.array([[-1.0, 2.0], [0.25, -0.75], [3.0, -1.0], [0.5, np.nan]], dtype=np.float32),
    ):
        feeds = {"X": arr}
        samples_tree.append((feeds, {"Y": tree_ensemble_ref(arr, **tree_attrs)}, None))
    yield "tree-ensemble-multi-nan-post", g_tree, approx(1e-4, 1e-5), None, samples_tree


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
