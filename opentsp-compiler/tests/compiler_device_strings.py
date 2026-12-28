"""Execute 8 custom on-chip ONNX string graphs with byte-exact, Unicode, regex, dynamic width, and fault checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import compiler_device_execution as d
from compiler_onnx_import_check import model, tensor


def stext(val):
    return np.asarray(val, dtype=object)


def options():
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + flag, required=True, type=Path)
    return p.parse_args()


def encode_bytes(v):
    return bytes(v) if isinstance(v, (bytes, bytearray, np.bytes_)) else str(v).encode("utf-8")


def digest_val(arr):
    if arr.dtype == object:
        parts = []
        for x in arr.reshape(-1):
            b = encode_bytes(x)
            parts.append(len(b).to_bytes(4, "little") + b)
        return d.digest(b"".join(parts))
    return d.digest(arr.tobytes())


def population():
    st_all = {"success": 0, "invalid_shape": 2, "capacity_exceeded": 3}

    # 1. Equal with embedded NUL, empty string, UTF-8, broadcasting, and input length faults
    g1 = model(
        [h.make_node("Equal", ["x", "y"], ["eq"])],
        [tensor("x", [2, 2], T.STRING), tensor("y", [1, 2], T.STRING)],
        [tensor("eq", [2, 2], T.BOOL)],
    )
    x1 = stext([[b"a\x00b", "🦊"], ["", "的"]])
    y1 = stext([[b"a\x00b", "的"]])
    ref1 = np.array([[True, False], [False, True]], np.bool_)
    x1_same_prefix = stext([[b"a\x00c", b"a"], ["", "🦊"]])
    y1_same_prefix = stext([[b"a\x00b", b"a\x00"]])
    ref1_p = np.array([[False, False], [False, False]], np.bool_)
    samples1 = [
        ({"x": x1, "y": y1}, {"eq": ref1}, 0, {}),
        ({"x": x1_same_prefix, "y": y1_same_prefix}, {"eq": ref1_p}, 0, {}),
        ({"x": x1, "y": y1}, {"eq": ref1}, 2, {"in_str_ovr": {0: [2, -1, 0, 3]}}),
        ({"x": x1, "y": y1}, {"eq": ref1}, 3, {"in_str_ovr": {1: [2, 9]}}),
    ]
    yield "string-equal-embedded-nul-and-utf8", g1, st_all, 8, None, {0: 8, 1: 8}, None, None, None, samples1

    # 2. StringConcat broadcasting, empty, UTF-8, embedded NUL, and length overflow
    g2 = model(
        [h.make_node("StringConcat", ["a", "b"], ["c"])],
        [tensor("a", [3], T.STRING), tensor("b", [1], T.STRING)],
        [tensor("c", [3], T.STRING)],
    )
    a2 = stext(["", b"a\x00", "的"])
    b2 = stext(["中"])
    ref2 = stext(["中", b"a\x00\xe4\xb8\xad", "的中"])
    samples2 = [
        ({"a": a2, "b": b2}, {"c": ref2}, 0, {}),
        ({"a": stext(["abcd", "x", ""]), "b": stext(["efgh"])}, {"c": stext(["abcdefgh", "xefgh", "efgh"])}, 0, {}),
        ({"a": stext(["abcde", "x", ""]), "b": stext(["fghi"])}, {"c": ref2}, 3, {}),
    ]
    yield "string-concat-broadcast-and-overflow", g2, st_all, 8, None, {0: 8, 1: 8}, {0: 8}, None, None, samples2

    # 3. StringNormalizer dynamic 1x? output + all-stopwords [""] + input overflow
    g3_dyn = model(
        [h.make_node("StringNormalizer", ["x"], ["y"],
                     case_change_action="LOWER", is_case_sensitive=0, stopwords=["Monday", "stop"])],
        [tensor("x", [1, 4], T.STRING)],
        [tensor("y", [1, "K"], T.STRING)],
    )
    samples3_dyn = [
        ({"x": stext([["Monday", "Tue", "STOP", "Wed"]])}, {"y": stext([["tue", "wed"]])}, 0, {}),
        ({"x": stext([["monday", "MONDAY", "Stop", "stop"]])}, {"y": stext([[""]])}, 0, {}),
        ({"x": stext([["A", "B", "C", "D"]])}, {"y": stext([["a", "b", "c", "d"]])}, 0, {}),
        ({"x": stext([["A", "B", "C", "D"]])}, {"y": stext([["a", "b", "c", "d"]])}, 3, {"in_str_ovr": {0: [1, 13, 1, 1]}}),
    ]
    yield "string-normalizer-dynamic-empty-and-case", g3_dyn, st_all, 12, None, {0: 12}, {0: 12}, None, {0: ([1, -1], 4)}, samples3_dyn

    # 4. StringSplit delimiter & whitespace & Unicode \u2003 & maxsplit + overflow/mismatch
    g4 = model(
        [
            h.make_node("StringSplit", ["x_d"], ["sub_d", "len_d"], delimiter="-", maxsplit=2),
            h.make_node("StringSplit", ["x_w"], ["sub_w", "len_w"]),
        ],
        [tensor("x_d", [2], T.STRING), tensor("x_w", [2], T.STRING)],
        [
            tensor("sub_d", [2, 3], T.STRING),
            tensor("len_d", [2], T.INT64),
            tensor("sub_w", [2, 3], T.STRING),
            tensor("len_w", [2], T.INT64),
        ],
        version=20,
    )
    ref4_ok = {
        "sub_d": stext([["a", "", "b-c"], ["x", "", ""]]),
        "len_d": np.array([3, 2], np.int64),
        "sub_w": stext([["p", "q", "r"], ["", "", ""]]),
        "len_w": np.array([3, 0], np.int64),
    }
    samples4 = [
        ({"x_d": stext(["a--b-c", "x-"]), "x_w": stext([" \tp\u2003q\nr ", " \u2003 "])}, ref4_ok, 0, {}),
        ({"x_d": stext(["a--b-c", "x-"]), "x_w": stext(["p q r s", "t"])}, ref4_ok, 3, {}),
        ({"x_d": stext(["abc", "x"]), "x_w": stext(["p q", "t"])}, ref4_ok, 2, {}),
    ]
    yield "string-split-delim-ws-unicode-maxsplit", g4, st_all, 12, None, {0: 12, 1: 12}, {0: 12, 2: 12}, None, None, samples4

    # 5. RegexFullMatch with boundaries, anchors, alternations, quantifiers, and UTF-8 \p{Han}+
    g5 = model(
        [
            h.make_node("RegexFullMatch", ["x"], ["m_word"], pattern=r"(foo|bar)_?[0-9]{1,2}\b"),
            h.make_node("RegexFullMatch", ["u"], ["m_han"], pattern=r"\p{Han}+"),
        ],
        [tensor("x", [4], T.STRING), tensor("u", [4], T.STRING)],
        [tensor("m_word", [4], T.BOOL), tensor("m_han", [4], T.BOOL)],
        version=20,
    )
    samples5 = [
        (
            {"x": stext(["foo7", "bar_42", "foo123", ""]), "u": stext(["中", "青山", "a山", ""])},
            {"m_word": np.array([True, True, False, False], np.bool_),
             "m_han": np.array([True, True, False, False], np.bool_)},
            0,
            {},
        ),
        (
            {"x": stext(["bar0", "foo_99", "baz1", "foo"]), "u": stext(["的", "中的", "的!", "12"])},
            {"m_word": np.array([True, True, False, False], np.bool_),
             "m_han": np.array([True, True, False, False], np.bool_)},
            0,
            {},
        ),
    ]
    yield "regex-full-match-boundaries-and-han", g5, st_all, 12, None, {0: 12, 1: 12}, None, None, None, samples5

    # 6. LabelEncoder: string -> i16 (tensor mapping), duplicate keys (last wins), string -> string
    g6 = model(
        [
            h.make_node(
                "LabelEncoder", ["xs"], ["yi16"], domain="ai.onnx.ml",
                keys_tensor=nh.from_array(stext(["a", "b", "c"])),
                values_tensor=nh.from_array(np.array([10, -20, 30], np.int16)),
                default_tensor=nh.from_array(np.array([-99], np.int16)),
            ),
            h.make_node(
                "LabelEncoder", ["xs"], ["yi64"], domain="ai.onnx.ml",
                keys_strings=["b", "b", "a"], values_int64s=[100, 200, 300], default_int64=-7,
            ),
            h.make_node(
                "LabelEncoder", ["xs"], ["ystr"], domain="ai.onnx.ml",
                keys_strings=["a", "🦊"], values_strings=["alpha", "fox"], default_string="other",
            ),
        ],
        [tensor("xs", [5], T.STRING)],
        [tensor("yi16", [5], T.INT16), tensor("yi64", [5], T.INT64), tensor("ystr", [5], T.STRING)],
        version=20,
    )
    g6.opset_import.append(h.make_opsetid("ai.onnx.ml", 4))
    xs6 = stext(["a", "b", "c", "🦊", ""])
    ref6 = {
        "yi16": np.array([10, -20, 30, -99, -99], np.int16),
        "yi64": np.array([300, 200, -7, -7, -7], np.int64),
        "ystr": stext(["alpha", "other", "other", "fox", "other"]),
    }
    yield "label-encoder-string-keys-tensors-dups-and-str-out", g6, st_all, 8, None, {0: 8}, {2: 8}, None, None, [({"xs": xs6}, ref6, 0, {})]

    # 7. Multi-op composed string pipeline + static StringNormalizer mismatch check
    g7 = model(
        [
            h.make_node("StringNormalizer", ["raw"], ["norm"],
                        case_change_action="LOWER", is_case_sensitive=0, stopwords=["skip"]),
            h.make_node("Constant", [], ["pfx"], value_string="ok:"),
            h.make_node("StringConcat", ["pfx", "norm"], ["tagged"]),
            h.make_node("Constant", [], ["target"], value_string="ok:alpha"),
            h.make_node("Equal", ["tagged", "target"], ["hit"]),
            h.make_node("Constant", [], ["fb"], value_string="fallback"),
            h.make_node("Where", ["hit", "tagged", "fb"], ["chosen"]),
            h.make_node("LabelEncoder", ["norm"], ["code"], domain="ai.onnx.ml",
                        keys_strings=["alpha", "beta"], values_int64s=[1, 2], default_int64=0),
        ],
        [tensor("raw", [4], T.STRING)],
        [tensor("tagged", [3], T.STRING), tensor("chosen", [3], T.STRING), tensor("code", [3], T.INT64)],
        version=20,
    )
    g7.opset_import.append(h.make_opsetid("ai.onnx.ml", 4))
    samples7 = [
        (
            {"raw": stext(["Alpha", "SKIP", "Beta", "Gamma"])},
            {"tagged": stext(["ok:alpha", "ok:beta", "ok:gamma"]),
             "chosen": stext(["ok:alpha", "fallback", "fallback"]),
             "code": np.array([1, 2, 0], np.int64)},
            0,
            {},
        ),
        (
            {"raw": stext(["SKIP", "skip", "Alpha", "Beta"])},
            {"tagged": stext(["ok:alpha", "ok:beta", "ok:alpha"]),
             "chosen": stext(["fallback", "fallback", "fallback"]),
             "code": np.array([0, 0, 0], np.int64)},
            2,
            {},
        ),
    ]
    yield "string-composed-pipeline-and-static-norm-fault", g7, st_all, 12, None, {0: 12}, {0: 12, 1: 12}, None, None, samples7

    # 8. Dynamic-width StringSplit exercising runtime widths 0, 1, 2, 3 + sequence-capacity overflow on single ELF
    g8 = model(
        [h.make_node("StringSplit", ["x"], ["sub", "lens"])],
        [tensor("x", [2], T.STRING)],
        [tensor("sub", [2, "W"], T.STRING), tensor("lens", [2], T.INT64)],
        version=20,
    )
    samples8 = [
        ({"x": stext(["", "   "])}, {"sub": stext([[], []]).reshape(2, 0), "lens": np.array([0, 0], np.int64)}, 0, {}),
        ({"x": stext(["solo", ""])}, {"sub": stext([["solo"], [""]]), "lens": np.array([1, 0], np.int64)}, 0, {}),
        ({"x": stext(["a b c", "d"])}, {"sub": stext([["a", "b", "c"], ["d", "", ""]]), "lens": np.array([3, 1], np.int64)}, 0, {}),
        ({"x": stext(["a b c d", "e"])}, {"sub": stext([["a", "b", "c"], ["d", "", ""]]), "lens": np.array([4, 1], np.int64)}, 3, {}),
    ]
    yield "string-dynamic-split-variable-width", g8, st_all, 12, 3, {0: 12}, {0: 12}, None, {0: ([2, -1], 6)}, samples8


def check(item):
    name, graph, codes, str_cap, seq_cap, in_str, out_str, in_dyn, out_dyn, samples = item
    onnx.checker.check_model(graph, full_check=True)
    blob = graph.SerializeToString(deterministic=True)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            first_ins = samples[0][0]
            first_ref = samples[0][1]
            row = dict(
                id=f"{name}/{profile}/{mode}",
                source=d.digest(blob),
                feeds=[digest_val(v) for v in first_ins.values()],
                expected=[digest_val(v) for v in first_ref.values()],
                calls=[],
            )
            try:
                elf, manifest, info = d.compile_program(
                    args, profile, mode, blob, sequence_capacity=seq_cap, string_capacity=str_cap
                )
                row.update(info)
                for ins, ref, code, extra in samples:
                    res = d.execute(
                        profile, elf, manifest, ins, ref, code, codes, out_dyn,
                        input_dynamic=in_dyn,
                        input_strings=in_str,
                        output_strings=out_str,
                        input_string_length_overrides=extra.get("in_str_ovr"),
                    )
                    call = dict(status=res["status"], cycles=res["cycles"], observed=res.get("observed", []))
                    if "dimensions" in res:
                        call["dimensions"] = res["dimensions"]
                    row["calls"].append(call)
                    if not code:
                        assert res["observed"] == [digest_val(v) for v in ref.values()]
            except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    if all("failure" not in r for r in rows):
        ref_obs = [c.get("observed") for c in rows[0]["calls"]]
        for r in rows[1:]:
            assert [c.get("observed") for c in r["calls"]] == ref_obs, (name, r["id"])
    return rows


if __name__ == "__main__":
    args = options()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [r for grp in pool.map(check, list(population())) for r in grp]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    ids = {f"{item[0]}/{p}/{m}" for item in population() for p in d.PROFILES for m in ("mandatory", "selected")}
    assert len(rows) == len(ids) == 8 * d.VARIANTS_PER_CASE and {r["id"] for r in rows} == ids
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
