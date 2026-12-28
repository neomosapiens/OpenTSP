"""Source-only ONNX graphs. Expectations come from the input, never from tspc."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import onnx
from onnx import TensorProto as T, helper as h


def tensor(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def model(nodes, inputs, outputs, constants=(), version=21, **kwargs):
    return h.make_model(h.make_graph(nodes, "source", inputs, outputs, list(constants)),
                        opset_imports=[h.make_opsetid("", version)], **kwargs)


def fragments(data):
    return [line for line in data.splitlines() if 'kind = "' in line]


def branched():
    def branch(name, op):
        return h.make_graph([h.make_node(op, ["sum", "x"], [name])], name,
                            [], [tensor(name, ["batch", 3])])

    return model([h.make_node("Add", ["x", "x"], ["sum"]),
                  h.make_node("If", ["ok"], ["z"], then_branch=branch("yes", "Sub"),
                              else_branch=branch("no", "Mul"))],
                 [tensor("x", ["batch", 3]), tensor("ok", [], T.BOOL)],
                 [tensor("z", ["batch", 3]), tensor("sum", ["batch", 3])])


def clipped():
    return model([h.make_node("Clip", ["x", "", "limit"], ["clip"]),
                  h.make_node("ArgMin", ["clip"], ["min"], axis=1)],
                 [tensor("x", ["batch", 3])],
                 [tensor("min", ["batch", 1], T.INT64), tensor("clip", ["batch", 3])],
                 [h.make_tensor("limit", T.FLOAT, [], [2])])



def functions():
    def call(name, overload, x, y, **attrs):
        node = h.make_node(name, [x], [y], domain="test.fn", **attrs)
        node.overload = overload
        return node

    def define(op, overload):
        body = h.make_node(op, ["x", "x"], ["z"])
        return h.make_function("test.fn", "Pair", ["x"], ["z"], [body],
                               [h.make_opsetid("", 18)], overload=overload)

    act = h.make_node("LeakyRelu", ["u"], ["v"])
    ref = act.attribute.add()
    ref.name, ref.ref_attr_name, ref.type = "alpha", "slope", onnx.AttributeProto.FLOAT
    wrap = h.make_function("test.fn", "Wrap", ["x"], ["v"],
                           [call("Pair", "plus", "x", "u"), act],
                           [h.make_opsetid("", 18), h.make_opsetid("test.fn", 1)],
                           attribute_protos=[h.make_attribute("slope", 0.25)])
    g = model([call("Pair", "minus", "x", "a"),
               call("Wrap", "", "a", "b"), call("Wrap", "", "b", "c"),
               call("Wrap", "", "c", "d", slope=0.75)],
              [tensor("x", [2])], [tensor("a", [2]), tensor("d", [2])],
              functions=[define("Add", "plus"), define("Sub", "minus"), wrap])
    g.opset_import.append(h.make_opsetid("test.fn", 1))
    return g


def mlir_bytes(raw):
    return "".join(chr(x) if 0x20 <= x < 0x7f and x not in (34, 92)
                   else f"\\{x:02X}" for x in raw)


class Import(unittest.TestCase):
    def source(self, graph, bad=None):
        blob = graph.SerializeToString()
        if bad is None:
            onnx.checker.check_model(graph)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "source.onnx")
            src.write_bytes(blob)
            if args.driver == "historical":
                from tspc.onnx import import_onnx
                try:
                    text = import_onnx(graph).source
                except Exception as error:
                    self.fail(f"historical import: {error}")
            else:
                p = subprocess.run([args.driver, "--format=onnx", src], capture_output=True)
                if bad is not None:
                    self.assertEqual(1, p.returncode, p.stderr)
                    self.assertEqual(b"", p.stdout)
                    self.assertRegex(p.stderr.decode(), bad)
                    return
                self.assertEqual(0, p.returncode, p.stderr.decode())
                text = p.stdout.decode()
        self.assertIsNone(bad, f"accepted malformed model {bad}")
        self.assertIn("tsp.program", text)
        self.assertIn(hashlib.sha256(blob).hexdigest(), text)
        self.assertIn("tsp.signature", text)
        binary = self.verify(text, "--tsp-index", "--emit-bytecode")
        self.assertTrue(binary.startswith(b"ML\xefR"))
        restored = self.verify(binary).decode()
        self.assertIn("tsp.graph", restored)
        return restored

    def verify(self, text, *options, bad=None):
        proc = subprocess.run([args.opt, *options], capture_output=True,
                              input=text.encode() if isinstance(text, str) else text)
        self.assertEqual(1 if bad else 0, proc.returncode, proc.stderr.decode())
        if bad:
            self.assertRegex(proc.stderr.decode(), bad)
        return proc.stdout

    def test_repeated_and_bypassed_public_bindings(self):
        x, z = tensor("x", ["B", 3]), tensor("z", ["B", 3])
        g = model([h.make_node("Abs", ["x"], ["z"])], [x], [z, x, z, x])
        text = self.source(g)
        self.assertIn("array<i64: 1, 0, 1, 0>", text)
        self.assertIn('tsp_source.returns = ["z", "x", "z", "x"]', text)
        self.assertIn("return %0, %arg0, %0, %arg0", text)
        self.verify(text.replace('["z", "x", "z", "x"]', '["z", "x", "x", "x"]'),
                    bad="ONNX return binding")

    def test_substituted_public_result(self):
        g = model([h.make_node("Abs", ["x"], ["z"])], [tensor("x", [2])], [tensor("z", [2])])
        text = self.source(g)
        # Keep the use index internally consistent. It is the original return
        # identity that this edit violates, not MLIR typing or graph indexing.
        changed = text.replace("return %0 :", "return %arg0 :").replace(
            "uses = [array<i64: 0>, array<i64: 1>]", "uses = [array<i64: 0>, array<i64: 0>]")
        self.assertNotEqual(changed, text)
        self.verify(changed, bad="ONNX return binding")

    def test_wrong_overridable_default(self):
        x, w = tensor("x", ["B", 3]), tensor("w", ["B", 3])
        default = h.make_tensor("w", T.FLOAT, [2, 3], list(range(6)))
        g = model([h.make_node("Add", ["x", "w"], ["z"])], [x, w], [tensor("z", ["B", 3])], [default])
        text = self.source(g)
        for before, after in [
            ('tsp_source.initializers', 'tsp_source.lost'),
            ('ordinal = 1 : i64, sparse = false', 'ordinal = 0 : i64, sparse = false'),
            ('sparse = false', 'sparse = true'),
            (mlir_bytes(default.SerializeToString()),
             mlir_bytes(h.make_tensor("w", T.FLOAT, [3, 2], list(range(6))).SerializeToString())),
        ]:
            with self.subTest(mutation=before):
                changed = text.replace(before, after, 1)
                self.assertNotEqual(text, changed)
                self.verify(changed, bad="ONNX input default")

    def test_optional_default_and_public_bypass(self):
        text = self.source(clipped())
        clip, arg = fragments(text)
        self.assertIn('"tsp_source.literal"', text)
        self.assertIn('kind = "Clip"', clip)
        self.assertIn('since = 13 : i64', clip)
        self.assertIn("inputs = array<i64: 0, -1, 1>", clip)
        self.assertIn('kind = "ArgMin"', arg)
        self.assertIn("defaults = {keepdims =", arg)
        self.assertIn("select_last_index =", arg)
        self.assertIn("tensor<?x1xi64>", arg)
        self.assertIn('symbol = "batch"', text)
        self.assertIn('name = "min", ordinal = 0', text)
        self.assertIn('name = "clip", ordinal = 1', text)

    def test_typed_multiresult_dependency(self):
        g = model([h.make_node("TopK", ["x", "k"], ["v", "i"]),
                   h.make_node("Gather", ["v", "i"], ["y"])],
                  [tensor("x", [7]), tensor("k", [1], T.INT64)],
                  [tensor("i", ["count"], T.INT64), tensor("y", ["count"])], version=18)
        top, gather = fragments(self.source(g))
        self.assertIn("outputs = array<i64: 0, 1>", top)
        self.assertIn("tensor<?xf32>, tensor<?xi64>", top)
        self.assertIn('kind = "Gather"', gather)
        self.assertIn("opset = 18", gather)

    def test_revision_and_holes_survive_reverification(self):
        text = self.source(clipped())
        self.verify(text.replace("since = 13 :", "since = 11 :", 1), bad="schema revision")
        self.verify(text.replace("0, -1, 1>", "0, 1, -1>"), bad="source.*slot")
        self.verify(text.replace('keepdims = "', 'changed = "', 1), bad="default")

    def test_independent_names_in_sibling_graphs(self):
        def arm(kind, name):
            ops = [h.make_node(kind, ["x", "x"], [name]),
                   h.make_node("Identity", [name], ["out"])]
            return h.make_graph(ops, "body", [], [tensor("out", [2])])
        for name in ("z", "__tsp0", "quoted.name", "local/0"):
            graph = model([h.make_node("If", ["take"], ["result"],
                                       then_branch=arm("Add", name), else_branch=arm("Sub", name))],
                          [tensor("take", [], T.BOOL), tensor("x", [2])], [tensor("result", [2])])
            onnx.checker.check_model(graph, full_check=True)
            text = self.source(graph)
            self.assertEqual(text.count(f'output_names = ["{name}"]'), 2)
            self.assertEqual(text.count(f'input_names = ["{name}"]'), 2)
            self.assertEqual(text.count('input_names = ["x", "x"]'), 2)
            self.assertEqual(text.count('output_names = ["out"]'), 4)
            self.verify(text)

    def test_lexical_captures_and_repeated_inputs(self):
        text = self.source(branched())
        # The operation names also appear in the independent use index.
        self.assertEqual(text.count('"tsp_source.yield"('), 2)
        self.assertIn("captures = [array<i64: 1, 0, 2, 0, 2>, array<i64: 1, 0, 2, 1, 0>, "
                      "array<i64: 1, 1, 4, 0, 2>, array<i64: 1, 1, 4, 1, 0>]", text)
        self.assertIn('region_names = ["else_branch", "then_branch"]', text)
        self.assertIn("uses = [array<i64: 0, 0>", text)

        self.verify(text.replace('input_names = ["sum", "x"]', 'input_names = ["x", "sum"]'),
                    bad="source input binding")
        self.verify(text.replace('output_names = ["yes"]}> :', 'output_names = ["no"]}> :'),
                    bad="source yield binding")

    def test_sequences_and_optional(self):
        g = model([h.make_node("SequenceConstruct", ["x", "x"], ["s"]),
                   h.make_node("Optional", ["s"], ["maybe"]),
                   h.make_node("OptionalGetElement", ["maybe"], ["s2"]),
                   h.make_node("SequenceAt", ["s2", "i"], ["y"])],
                  [tensor("x", [3]), tensor("i", [], T.INT64)], [tensor("y", [3])])
        text = self.source(g)
        self.assertIn("!tsp_source.optional<!tsp_source.sequence<tensor<3xf32>>>", text)

    def test_older_versions_and_override(self):
        g = model([h.make_node("Add", ["x", "w"], ["result"])],
                  [tensor("x", [0]), tensor("w", [0])], [tensor("result", [0])],
                  [h.make_tensor("w", T.FLOAT, [0], [])], version=11)
        text = self.source(g)
        self.assertIn("since = 7 :", text)
        self.assertIn("opset = 11 :", text)
        self.assertIn('name = "w", ordinal = 1', text)
        self.assertIn("tsp_source.initializers", text)
        self.assertNotIn('"tsp_source.literal"', text)
        self.assertIn("tensor<0xf32>", text)

    def test_invalid_missing_required_or_unresolved_overload(self):
        g = clipped()
        g.graph.node[0].input[0] = ""
        self.source(g, bad="Clip.*(input|Input).*0")
        g = clipped()
        g.graph.node[0].overload = "nonexistent"
        self.source(g, bad="Clip.*nonexistent")

    def test_local_function_omissions(self):
        from onnx import inliner

        def wrap(inner, names, outputs, ins, outs):
            fn = h.make_function("custom", "Example", list(inner.input), list(inner.output),
                                 [inner], [h.make_opsetid("", 18)])
            caller = h.make_node("Example", names, outputs, domain="custom")
            g = model([caller], ins, outs, version=18, functions=[fn])
            g.opset_import.append(h.make_opsetid("custom", 1))
            return g

        for values in (["x", "", "limit"], ["x"], ["x", "", ""]):
            with self.subTest(actuals=values):
                g = wrap(h.make_node("Clip", ["a", "b", "c"], ["z"]), values, ["y"],
                         [tensor("x", [3]), tensor("limit", [])], [tensor("y", [3])])
                unwrapped = inliner.inline_local_functions(g)
                onnx.checker.check_model(unwrapped, full_check=True)
                self.assertEqual(list(unwrapped.graph.node[0].input), list(values)+[""]*(3-len(values)))
                text = self.source(g)
                positions = "0, -1, 1" if "limit" in values else "0, -1, -1"
                self.assertIn(f"inputs = array<i64: {positions}>", text)
                self.assertIn(f"tsp_source.arity = array<i64: {len(values)}, 1>", text)
                self.assertIn('kind = "Clip"', text)
                self.assertIn("call @local_", text)
                if "limit" in values:
                    changed = text.replace('tsp_source.inputs = ["x", "", "limit"]',
                                           'tsp_source.inputs = ["x", "limit", ""]', 1)
                    self.assertNotEqual(changed, text)
                    self.verify(changed, bad="function slots")

        for results in (["", "y"], ["v", ""], ["v"]):
            with self.subTest(outputs=results):
                dtype = T.INT64 if "y" in results else T.FLOAT
                g = wrap(h.make_node("TopK", ["a", "b"], ["values", "indices"]),
                         ["x", "k"], results, [tensor("x", [3]), tensor("k", [1], T.INT64)],
                         [tensor("y" if "y" in results else "v", ["K"], dtype)])
                onnx.checker.check_model(inliner.inline_local_functions(g), full_check=True)
                text = self.source(g)
                self.assertIn("outputs = array<i64: " + ("-1, 0" if "y" in results else "0, -1") + ">", text)
                self.assertIn(f"tsp_source.arity = array<i64: 2, {len(results)}>", text)
                self.assertIn('output_names = ["values", "indices"]', text)
        g = wrap(h.make_node("MaxPool", ["a"], ["out", "indices"], kernel_shape=[2]),
                 ["x"], ["y", ""], [tensor("x", [1, 1, 3])], [tensor("y", [1, 1, 2])])
        self.assertIn("outputs = array<i64: 0, -1>", self.source(g))
        g = wrap(h.make_node("Add", ["x", "y"], ["z"]), ["a", ""], ["c"],
                 [tensor("a", [2])], [tensor("c", [2])])
        self.source(g, bad="(Add.*input|missing required function operand)")

    def test_lexical_function_overloads_defaults_and_reuse(self):
        g = functions()
        text = self.source(g)
        # Two overloads and two versions of Wrap with different attribute bindings.
        self.assertEqual(text.count("func.func private"), 4)
        self.assertEqual(text.count('kind = "Add"'), 1)
        self.assertEqual(text.count('kind = "Sub"'), 1)
        self.assertEqual(text.count('kind = "LeakyRelu"'), 2)
        self.assertIn('overload = "minus"', text)
        self.assertIn('overload = "plus"', text)
        self.assertEqual(text.count("opset = 18 : i64"), 4)
        self.assertIn('tsp_source.imports', text)
        # Compare the resolved AttributeProto, including the callee field name.
        for value in [0.25, 0.75]:
            raw = h.make_attribute("alpha", value).SerializeToString()
            self.assertIn('alpha = "' + mlir_bytes(raw) + '"', text)

    def test_local_version_cannot_be_substituted(self):
        text = self.source(functions())
        self.verify(text.replace("opset = 18 : i64", "opset = 21 : i64", 1),
                    bad="lexical opset")
        self.verify(text.replace("tsp_source.imports", "tsp_source.lost", 1),
                    bad="missing.*imports")

    def test_reject_wrong_overload_missing_import_and_recursion(self):
        g = functions()
        g.graph.node[0].overload = "wrong"
        self.source(g, bad="Pair.*wrong")
        g = functions()
        del g.functions[0].opset_import[:]
        self.source(g, bad="(opset|Opset|import)")
        g = functions()
        f = g.functions[-1]
        f.node[0].op_type, f.node[0].overload = "Wrap", ""
        self.source(g, bad="(cycle|recurs)")

    def test_contradictory_result_type(self):
        g = clipped()
        g.graph.output[0].type.tensor_type.elem_type = T.INT32
        self.source(g, bad="[Tt]ype|[Ii]nferred")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Import)
    ids = [case.id() for case in suite]
    result = unittest.TextTestRunner().run(suite)
    args.report.write_text(json.dumps(dict(expected=ids, ran=result.testsRun,
        failed={case.id(): error for case, error in result.failures + result.errors}), indent=2))
    sys.exit(not result.wasSuccessful())
