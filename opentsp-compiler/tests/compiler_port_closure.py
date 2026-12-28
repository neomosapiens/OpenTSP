"""Exhaust the typed interface product, independently of shape/data legality.

Each witness is a real MLIR result connected to a concrete operand through
the production binding path. These are port-level tests. They cannot
establish semantic or physical feasibility of any particular graph.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

from onnx import defs

from compiler_formal_check import digest, population


def cases():
    for key, probe, _ in population():
        if key[-1].startswith("type/"):
            yield key, probe
    for version in (6, 8, 11, 13, 18, 21, 28):
        for ty in ("tensor(bool)", "tensor(int8)", "tensor(int32)", "tensor(int64)"):
            for side, pos in (("inputs", 2), ("outputs", 0)):
                yield (["", "Sum", version, side, pos, "extension/" + ty],
                       dict(domain="", op="Sum", version=version, inputs=[ty]*3, outputs=[ty]))


TENSOR_SPEC = {
    **{k: ("generate", v) for k, v in {
        "Constant": "literal", "ConstantOfShape": "splat", "Shape": "extents",
        "Size": "element_count", "Range": "rounded_recurrence",
        "EyeLike": "diagonal_indicator", "OneHot": "class_indicator",
        "AffineGrid": "affine_coordinates", "BlackmanWindow": "blackman_coefficients",
        "HammingWindow": "hamming_coefficients", "HannWindow": "hann_coefficients",
        "MelWeightMatrix": "mel_triangles",
    }.items()},
    **{k: ("reindex", v) for k, v in {
        "Concat": "segment", "Expand": "broadcast", "Flatten": "flatten", "Pad": "border",
        "Reshape": "linear", "Resize": "resample", "Slice": "strided", "Split": "partition",
        "Squeeze": "drop_units", "Transpose": "permute", "Unsqueeze": "insert_units",
        "BitCast": "reinterpret_bits", "CenterCropPad": "centered_border",
        "DepthToSpace": "channels_to_blocks", "SpaceToDepth": "blocks_to_channels",
        "ReverseSequence": "reverse_prefix", "Tile": "periodic",
        "Trilu": "triangular_mask", "Upsample": "scale_coordinates",
        "RotaryEmbedding": "rotate_pairs", "SwiGLU": "swish_gate", "Swish": "sigmoid_scale",
    }.items()},
    **{k: ("fold", v) for k, v in {
        "ArgMax": "arg_max", "ArgMin": "arg_min", "CumSum": "prefix_sum",
        "ReduceMax": "maximum", "ReduceMin": "minimum", "ReduceSum": "sum",
        "ReduceMean": "mean", "Softmax": "divide", "CumProd": "prefix_product",
        "Hardmax": "mark_first_maximum", "LogSoftmax": "log_probability",
        "ReduceL1": "absolute_sum", "ReduceL2": "root_sum_squares",
        "ReduceLogSum": "log_sum", "ReduceLogSumExp": "log_exp_sum",
        "ReduceProd": "product", "ReduceSumSquare": "sum_squares",
        "NegativeLogLikelihoodLoss": "indexed_log_loss",
        "SoftmaxCrossEntropyLoss": "normalized_log_loss",
    }.items()},
    **{k: ("indexed", v) for k, v in {
        "Gather": "take", "GatherElements": "take_elements",
        "ScatterElements": "update_elements", "TopK": "rank_pair",
        "Compress": "compact_true", "GatherND": "take_tuples",
        "NonZero": "compact_coordinates", "Unique": "deduplicate",
        "NonMaxSuppression": "filter_overlaps", "Scatter": "update_elements",
        "ScatterND": "update_tuples", "TensorScatter": "update_cache",
        "MaxUnpool": "place_maxima",
    }.items()},
    **{k: ("contract", v) for k, v in {
        "Einsum": "labeled_product", "Gemm": "affine_product", "MatMul": "batch_product",
        "MatMulInteger": "zero_adjusted_product", "QLinearMatMul": "rescaled_product",
        "Det": "pivot_eliminate",
    }.items()},
    **{k: ("window", v) for k, v in {
        "Conv": "cross_correlate", "ConvTranspose": "transpose_correlate",
        "AveragePool": "window_mean", "GlobalAveragePool": "spatial_mean",
        "MaxPool": "window_max", "Col2Im": "overlap_add",
        "ConvInteger": "zero_adjusted_correlate", "QLinearConv": "rescaled_correlate",
        "DeformConv": "offset_correlate", "GlobalMaxPool": "spatial_max",
        "GlobalLpPool": "spatial_norm", "GridSample": "sample_coordinates",
        "LpPool": "window_norm", "MaxRoiPool": "roi_max", "RoiAlign": "roi_sample",
    }.items()},
    **{k: ("normalize", v) for k, v in {
        "BatchNormalization": "batch_stats", "GroupNormalization": "group_stats",
        "InstanceNormalization": "instance_stats", "LayerNormalization": "suffix_stats",
        "LpNormalization": "axis_norm", "LRN": "channel_neighbors",
        "MeanVarianceNormalization": "axes_stats", "RMSNormalization": "suffix_rms",
    }.items()},
    "QuantizeLinear": ("quantize", "encode"),
    "DequantizeLinear": ("quantize", "decode"),
    "DynamicQuantizeLinear": ("quantize", "range_encode"),
    "If": ("branch", "conditional"),
    "Loop": ("loop", "while_carry"),
    "Scan": ("scan", "slice_carry"),
    "SequenceMap": ("sequence_map", "element_body"),
    **{k: ("container", v) for k, v in {
        "Optional": "package", "OptionalGetElement": "unwrap",
        "OptionalHasElement": "present", "SequenceAt": "item",
        "SequenceConstruct": "list", "SequenceEmpty": "empty_list",
        "SequenceErase": "remove", "SequenceInsert": "insert",
        "SequenceLength": "length", "ConcatFromSequence": "pack",
        "SplitToSequence": "unpack",
    }.items()},
    **{k: ("random", v) for k, v in {
        "Bernoulli": "threshold_uniform", "Dropout": "mask_and_scale",
        "Multinomial": "categorical", "RandomNormal": "gaussian",
        "RandomNormalLike": "shape_gaussian", "RandomUniform": "uniform",
        "RandomUniformLike": "shape_uniform",
    }.items()},
    **{k: ("recurrence", v) for k, v in {
        "RNN": "hidden_step", "GRU": "reset_update_step", "LSTM": "cell_hidden_step",
        "CausalConvWithState": "shift_correlate", "LinearAttention": "linear_key_value",
    }.items()},
    "Attention": ("attention", "scaled_similarity"),
    "DFT": ("transform", "fourier_sum"),
    "STFT": ("transform", "frame_fourier"),
    **{k: ("text", v) for k, v in {
        "StringConcat": "append_strings", "StringNormalizer": "normalize_words",
        "StringSplit": "split_fields", "RegexFullMatch": "match_whole",
        "TfIdfVectorizer": "count_ngrams", "ImageDecoder": "decode_pixels",
    }.items()},
}

ML_SPEC = {
    "ArrayFeatureExtractor": "select_features", "Binarizer": "threshold_features",
    "LabelEncoder": "lookup_labels", "TreeEnsemble": "traverse_trees",
    "TreeEnsembleClassifier": "classify_trees", "TreeEnsembleRegressor": "regress_trees",
    "LinearClassifier": "classify_linear", "LinearRegressor": "regress_linear",
    "SVMClassifier": "classify_support_vectors", "SVMRegressor": "regress_support_vectors",
    "CategoryMapper": "lookup_categories", "FeatureVectorizer": "concatenate_features",
    "DictVectorizer": "lookup_features", "Imputer": "replace_missing",
    "Normalizer": "normalize_row", "OneHotEncoder": "encode_categories",
    "Scaler": "scale_features", "CastMap": "map_to_tensor", "ZipMap": "label_columns",
}

TRAINING_SPEC = {
    "Adam": "moment_pair", "Adagrad": "gradient_square",
    "Momentum": "accumulate_velocity", "Gradient": "reverse_accumulate",
}


def expected_lowering(domain, op, since, probe):
    if domain == "ai.onnx.preview" and op == "FlexAttention":
        return "tsp_struct.attention", "modified_similarity"
    if domain == "ai.onnx.ml":
        return "tsp_struct.estimator", ML_SPEC[op]
    if domain == "ai.onnx.preview.training":
        return "tsp_struct.gradient", TRAINING_SPEC[op]
    if domain:
        raise KeyError((domain, op))
    if op == "Identity" and not probe["inputs"][0].startswith("tensor("):
        return "tsp_struct.container", "copy_descriptor"
    if op in TENSOR_SPEC:
        fam, leaf = TENSOR_SPEC[op]
        return "tsp_struct." + fam, leaf
    inputs = probe["inputs"]
    if op == "Clip" and since >= 11:
        if len(inputs) > 2 and inputs[2]:
            return "tsp_struct.map", "min"
        if len(inputs) > 1 and inputs[1]:
            return "tsp_struct.map", "max"
        return "tsp_struct.map", "copy"
    if op in ("Max", "Min", "Sum", "Mean"):
        if len(inputs) == 1:
            return "tsp_struct.map", "copy"
        return "tsp_struct.map", {"Max": "max", "Min": "min", "Sum": "add", "Mean": "div_count"}[op]
    scalar = {
        "Mish": "mul", "HardSwish": "mul", "Reciprocal": "div", "Softsign": "div",
        "Cast": "cast", "CastLike": "cast", "Identity": "copy",
        "Equal": "eq", "Greater": "gt", "GreaterOrEqual": "ge",
        "Less": "lt", "LessOrEqual": "le", "Where": "select",
    }
    return "tsp_struct.map", scalar.get(op, op.lower())


def requirements(rows):
    # The external registry fixes each identity, including distinct positions
    # sharing a type. An operation may occur in different version scopes.
    inputs = defaultdict(list)
    for i, (key, _) in enumerate(rows):
        if key[3] == "inputs":
            inputs[key[-1].split("/", 1)[1]].append((i, key[4]))
    for i, (key, probe) in enumerate(rows):
        ty = key[-1].split("/", 1)[1]
        family, leaf = expected_lowering(probe["domain"], probe["op"], probe["version"], probe)
        row = dict(probe=i, type=ty, position=key[4], direction=key[3],
                   since=defs.get_schema(key[1], key[2], key[0]).since_version,
                   family=family, leaf=leaf, guard="all")
        if key[3] == "outputs":
            pairs = b"".join(struct.pack("<4I", i, key[4], j, slot) for j, slot in inputs[ty])
            row.update(edges=len(inputs[ty]), witnesses=sha256(pairs).hexdigest())
        yield row


def mismatches(expected, actual):
    problems = []
    for i, (want, got) in enumerate(zip(expected, actual)):
        if not got or any(got.get(k) != v for k, v in want.items()):
            problems.append(i)
    problems.extend(range(min(len(expected), len(actual)), max(len(expected), len(actual))))
    return problems


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--binder", required=True)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    data = list(cases())
    required = list(requirements(data))
    assert len({tuple(k) for k, _ in data}) == len(data) == 15854
    assert len(set(tuple(k[:3]) for k, _ in data[:15798])) == 659
    probes = [dict(row, structured=key[3], position=key[4]) for key, row in data]
    proc = subprocess.run([args.binder], input=json.dumps(probes).encode(), capture_output=True, check=True)
    rows = json.loads(proc.stdout)
    actual = [(r or {}).get("transport") for r in rows]
    errors = mismatches(required, actual)
    if not errors:
        for field in ("type", "position", "edges", "witnesses", "guard", "leaf", "family"):
            copy = list(actual)
            i = next(i for i, r in enumerate(required) if r["direction"] == "outputs")
            copy[i] = {**actual[i], field: None}
            assert mismatches(required, copy) == [i], field
        i0 = 0
        fam_mut = list(actual)
        fam_mut[i0] = {**actual[i0], "family": "tsp_struct.unrelated"}
        assert mismatches(required, fam_mut) == [i0], "family-unrelated"
        leaf_mut = list(actual)
        leaf_mut[i0] = {**actual[i0], "leaf": "unrelated"}
        assert mismatches(required, leaf_mut) == [i0], "leaf-unrelated"
        mutated_all = [{**row, "family": "tsp_struct.unrelated", "leaf": "unrelated"} if row else row for row in actual]
        assert len(mismatches(required, mutated_all)) == len(required)
        assert mismatches(required, actual[:-1]) == [len(data)-1]
        assert mismatches(required, actual + [actual[0]]) == [len(data)]
    report = dict(probes=digest(probes), by_type=Counter(r["type"] for r in required),
                  edges=sum(r.get("edges", 0) for r in required), expected=required, actual=actual,
                  errors=[data[i][0] if i < len(data) else i for i in errors])
    args.report.write_text(json.dumps(report) + "\n")
    if errors:
        raise AssertionError(f"{len(errors)}/15854 missing or invalid typed lowering and edge observations")
