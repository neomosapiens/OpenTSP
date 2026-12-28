"""Regression suite for composed string pipelines and control-flow joins.

Covers StringNormalizer -> StringConcat -> Equal -> Where + LabelEncoder with varying
runtime lengths, embedded NUL / empty UTF-8, dynamic row counts, static shape faults
(status [0, 2]), and nested If joins across differing string capacities and lengths
on mini/ref and mandatory/selected modes.
"""
import argparse
import os
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

import compiler_device_strings as s


def _stext(values):
    return np.asarray(values, dtype=object)


def _tensor(name, dims, elem=T.STRING):
    return h.make_tensor_value_info(name, elem, dims)


def _model(nodes, inputs, outputs, version=20):
    graph = h.make_graph(nodes, "c04_strings", inputs, outputs)
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=10)
    m.opset_import.append(h.make_opsetid("ai.onnx.ml", 4))
    onnx.checker.check_model(m, full_check=True)
    return m


def composed_string_population():
    st_all = {"success": 0, "invalid_shape": 2, "capacity_exceeded": 3}
    # 1. Composed string reproducer (composed StringNormalizer -> StringConcat -> Equal -> Where + LabelEncoder)
    yield next(item for item in s.population() if item[0].startswith("string-composed-pipeline"))

    # 2. Empty string, UTF-8 multibyte, and embedded NUL through composed string pipeline
    g_nul = _model(
        [
            h.make_node("StringNormalizer", ["raw"], ["norm"],
                        case_change_action="LOWER", is_case_sensitive=0, stopwords=["skip"]),
            h.make_node("Constant", [], ["pfx"], value_string="k:"),
            h.make_node("StringConcat", ["pfx", "norm"], ["tagged"]),
            h.make_node("Constant", [], ["tgt"], value_string="k:a\x00b"),
            h.make_node("Equal", ["tagged", "tgt"], ["hit"]),
            h.make_node("Constant", [], ["fb"], value_string=""),
            h.make_node("Where", ["hit", "tagged", "fb"], ["chosen"]),
            h.make_node("LabelEncoder", ["norm"], ["code"], domain="ai.onnx.ml",
                        keys_strings=["", "a\x00b"], values_int64s=[10, 20], default_int64=-1),
        ],
        [_tensor("raw", [4])],
        [_tensor("tagged", [3]), _tensor("chosen", [3]), _tensor("code", [3], T.INT64)],
    )
    samples_nul = [
        (
            {"raw": _stext(["A\x00B", "SKIP", "", "\u00e9"])},
            {
                "tagged": _stext(["k:a\x00b", "k:", "k:\u00e9"]),
                "chosen": _stext(["k:a\x00b", "", ""]),
                "code": np.array([20, 10, -1], np.int64),
            },
            0,
            {},
        ),
        (
            {"raw": _stext(["skip", "SKIP", "x", "y"])},
            {
                "tagged": _stext(["k:x", "k:y", "k:"]),
                "chosen": _stext(["", "", ""]),
                "code": np.array([-1, -1, -1], np.int64),
            },
            2,
            {},
        ),
    ]
    yield "str-composed-nul-empty-utf8", g_nul, st_all, 12, None, {0: 12}, {0: 12, 1: 12}, None, None, samples_nul

    # 3. Dynamic row count [N] -> composed StringNormalizer -> StringConcat -> Where
    # Bounded via element_capacity=4 inside compile_program (passed via test_c04 runner below).
    g_dyn = _model(
        [
            h.make_node("StringNormalizer", ["raw"], ["norm"],
                        case_change_action="UPPER", is_case_sensitive=0, stopwords=["drop"]),
            h.make_node("Constant", [], ["pfx"], value_string="p:"),
            h.make_node("StringConcat", ["pfx", "norm"], ["tagged"]),
            h.make_node("Constant", [], ["tgt"], value_string="p:OK"),
            h.make_node("Equal", ["tagged", "tgt"], ["hit"]),
            h.make_node("Constant", [], ["fb"], value_string="no"),
            h.make_node("Where", ["hit", "tagged", "fb"], ["out"]),
        ],
        [_tensor("raw", ["N"])],
        [_tensor("out", ["M"])],
    )
    samples_dyn = [
        ({"raw": _stext(["ok", "drop", "hi"])}, {"out": _stext(["p:OK", "no"])}, 0, {}),
        ({"raw": _stext(["drop", "ok"])}, {"out": _stext(["p:OK"])}, 0, {}),
        ({"raw": _stext(["drop", "DROP"])}, {"out": _stext(["no"])}, 0, {}),
        ({"raw": _stext([""])}, {"out": _stext(["no"])}, 0, {}),
        ({"raw": _stext(["ok", "hi", "ok", "ok"])}, {"out": _stext(["p:OK", "no", "p:OK", "p:OK"])}, 0, {}),
    ]
    yield "str-dynamic-row-composed-string", g_dyn, st_all, 12, 4, {0: 12}, {0: 12}, {0: ([-1], 4)}, {0: ([-1], 4)}, samples_dyn

    # 4. Nested If joining two string branches (same and differing capacities/lengths)
    then_g = h.make_graph(
        [h.make_node("Constant", [], ["pfx"], value_string="T:"),
         h.make_node("StringConcat", ["pfx", "x"], ["res"])],
        "then_b", [], [_tensor("res", [2])],
    )
    else_g = h.make_graph(
        [h.make_node("Constant", [], ["res"], value_strings=[b"long_else", b""])],
        "else_b", [], [_tensor("res", [2])],
    )
    g_if = _model(
        [h.make_node("If", ["cond"], ["y"], then_branch=then_g, else_branch=else_g)],
        [_tensor("cond", [], T.BOOL), _tensor("x", [2])],
        [_tensor("y", [2])],
    )
    samples_if = [
        ({"cond": np.array(True, bool), "x": _stext(["a", "b"])}, {"y": _stext(["T:a", "T:b"])}, 0, {}),
        ({"cond": np.array(False, bool), "x": _stext(["a", "b"])}, {"y": _stext(["long_else", ""])}, 0, {}),
    ]
    yield "str-if-string-join", g_if, st_all, 12, None, {1: 12}, {0: 12}, None, None, samples_if


class ComposedStringsTest(unittest.TestCase):
    def test_composed_strings_all_profiles_and_modes(self):
        import compiler_device_execution as d

        s.args = argparse.Namespace(
            driver=Path(os.environ["TSPC_IMPORT"]),
            opt=Path(os.environ["TSPC_OPT"]),
            sched=Path(os.environ["TSPC_SCHED"]),
        )
        rows = []
        for item in composed_string_population():
            name, graph, codes, str_cap, seq_cap, in_str, out_str, in_dyn, out_dyn, samples = item
            if name != "str-dynamic-row-composed-string":
                for row in s.check(item):
                    rows.append(row)
                    self.assertNotIn("failure", row, f"{row['id']}: {row.get('failure')}")
                continue
            onnx.checker.check_model(graph, full_check=True)
            blob = graph.SerializeToString(deterministic=True)
            for profile in d.PROFILES:
                for mode in ("mandatory", "selected"):
                    row = dict(id=f"{name}/{profile}/{mode}", calls=[])
                    try:
                        elf, manifest, info = d.compile_program(
                            s.args, profile, mode, blob,
                            sequence_capacity=seq_cap, element_capacity=4, string_capacity=str_cap,
                        )
                        row.update(info)
                        for ins, ref, code, extra in samples:
                            res = d.execute(
                                profile, elf, manifest, ins, ref, code, codes, out_dyn,
                                input_dynamic=in_dyn, input_strings=in_str, output_strings=out_str,
                                input_string_length_overrides=extra.get("in_str_ovr"),
                            )
                            row["calls"].append(dict(status=res["status"], cycles=res["cycles"], observed=res.get("observed", [])))
                            if not code:
                                self.assertEqual(res["observed"], [s.digest_val(v) for v in ref.values()])
                    except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                        row["failure"] = str(exc)[:700]
                    rows.append(row)
                    self.assertNotIn("failure", row, f"{row['id']}: {row.get('failure')}")
        self.assertEqual(len(rows), 4 * d.VARIANTS_PER_CASE)


if __name__ == "__main__":
    unittest.main()
