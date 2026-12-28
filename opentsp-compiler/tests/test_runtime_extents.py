"""Operators over extents that are known at run time only, against the ONNX reference evaluator.

`v` holds the selected rows, or columns, of `x`. One program runs with several selections, also with none and with all.
"""

import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.faults import DeviceFault
from tspc.deployment import load
from tspc.pipeline import compile_onnx, compile_stablehlo

F = np.float32
RNG = np.random.default_rng(0)
X = RNG.normal(size=(5, 4)).astype(F)
CONSTANTS = dict(
    W=RNG.normal(size=(4, 3)).astype(F), R=RNG.normal(size=(5, 4)).astype(F), K=RNG.normal(size=(2, 1, 1, 2)).astype(F),
    ones=np.ones(4, F), zero=F(0), one=F(1), q=F(0.1), zp=np.uint8(9), a0=np.array([0]), a1=np.array([1]),
    a12=np.array([1, 2]), k2=np.array([2]), s0=np.array(0), s1=np.array(1), two=np.array([-1, 2]), pads=np.array([1, 0, 0, 2]),
    reps=np.array([2, 1]), tail=np.array([2, 2]), up=np.array([1, 1, 1, 2], F), lengths=np.array([1, 1, 1, 0]),
    low=np.array([1, 1]), high=np.array([2, -1]), depth=np.array(4), pair=np.array([0, 1], F), lw=RNG.normal(size=(1, 8, 4)).astype(F),
    lr=RNG.normal(size=(1, 8, 2)).astype(F))


def n(op, inputs, outputs, **attributes):
    return h.make_node(op, inputs.split(","), outputs.split(","), **attributes)


ROWS = [n("Shape", "v", "rows", start=0, end=1)]
COUNT = [*ROWS, n("Squeeze", "rows,a0", "n")]
TURN = n("Transpose", "v", "t", perm=[1, 0])
CASES = {
    # Independent rows: one evaluation.
    "MatMul": ([n("MatMul", "v,W", "y")], 2),
    "Softmax axis 1": ([n("Softmax", "v", "y", axis=1)], 2),
    "TopK axis 1": ([n("TopK", "v,k2", "y,i", axis=1)], 2),
    "LayerNormalization": ([n("LayerNormalization", "v,ones", "y", axis=-1)], 2),
    "MaxPool": ([n("Unsqueeze", "v,a1", "u"), n("MaxPool", "u", "y", kernel_shape=[2])], 3),
    "Conv": ([n("Unsqueeze", "v,a12", "u"), n("Conv", "u,K", "y")], 4),
    # The extent is folded, contracted, ranked or resized: one evaluation for each value.
    "Gram": ([TURN, n("MatMul", "t,v", "y")], 2),
    "Attention": ([TURN, n("MatMul", "v,t", "g"), n("Softmax", "g", "p", axis=-1), n("MatMul", "p,v", "y")], 2),
    "Einsum": ([n("Einsum", "v,v", "y", equation="ij,kj->ik")], 2),
    "Softmax axis 0": ([n("Softmax", "v", "y", axis=0)], 2),
    "ReduceSum": ([n("ReduceSum", "v,a0", "y", keepdims=0)], 1),
    "ReduceMax": ([n("ReduceMax", "v,a0", "y", keepdims=0)], 1),
    "ArgMax": ([n("ArgMax", "v", "y", axis=0, keepdims=0, select_last_index=1)], 1),
    "TopK axis 0": ([n("TopK", "v,k2", "y,i", axis=0)], 2),
    "CumSum": ([n("CumSum", "v,s0", "y")], 2),
    "Gather": ([n("Gather", "v,a1", "y", axis=0)], 2),
    "Flatten": ([n("Flatten", "v", "y", axis=0)], 2),
    "Resize": ([n("Unsqueeze", "v,a12", "u"), n("Resize", "u,,up", "y", mode="nearest")], 4),
    "ReverseSequence": ([n("ReverseSequence", "v,lengths", "y", batch_axis=1, time_axis=0)], 2),
    "Split": ([n("Split", "v", "y,y2", axis=1, num_outputs=2)], 2),
    "LSTM": ([n("Unsqueeze", "v,a1", "u"), n("LSTM", "u,lw,lr", "y", hidden_size=2)], 4),
    "NonZero": ([n("Greater", "v,zero", "g"), n("NonZero", "g", "y")], 2),
    "EyeLike": ([n("EyeLike", "v", "y")], 2),
    "OneHot": ([n("ArgMax", "v", "m", axis=1, keepdims=0), n("OneHot", "m,depth,pair", "y")], 2),
    "QuantizeLinear": ([n("QuantizeLinear", "v,q,zp", "code"), n("DequantizeLinear", "code,q,zp", "y")], 2),
    # A shape operand that depends on the extent.
    "Reshape -1": ([n("Reshape", "v,two", "y")], 2),
    "Reshape rows": ([*ROWS, n("Concat", "rows,tail", "s", axis=0), n("Reshape", "v,s", "y")], 3),
    "Expand": ([n("Shape", "v", "s"), n("Expand", "one,s", "y")], 2),
    "Pad": ([n("Pad", "v,pads", "y")], 2),
    "Tile": ([n("Tile", "v,reps", "y")], 2),
    "ConstantOfShape": ([n("Shape", "v", "s"), n("ConstantOfShape", "s", "y")], 2),
    "Slice to extent": ([*ROWS, n("Slice", "R,a0,rows,a0", "y")], 2),
    "Position rows": ([*COUNT, n("Range", "s0,n,s1", "i"), n("Gather", "R,i", "r"), n("Add", "v,r", "y")], 2),
    "Causal mask": ([*ROWS, n("Concat", "rows,rows", "s", axis=0), n("Expand", "one,s", "o"), n("Trilu", "o", "y")], 2),
}
INTEGER = {"ArgMax", "NonZero"}
# With no rows these have no defined result, or the reference evaluator has none.
NOT_EMPTY = {"ReduceMax", "ArgMax", "TopK axis 0", "Gather", "ReverseSequence", "LSTM"}
COLUMNS = ("Gram", "Einsum", "Softmax axis 0", "Softmax axis 1", "ReduceSum", "CumSum", "Flatten", "EyeLike", "Pad",
           "Expand", "MaxPool")


# The form that JAX exports for a program with a symbolic axis.
STABLE = """func.func public @main(%x: tensor<?x4xf32>, %w: tensor<4x4xf32>) -> tensor<?xf32> {
  %n = stablehlo.get_dimension_size %x, dim = 0 : (tensor<?x4xf32>) -> tensor<i32>
  %one = stablehlo.constant dense<1> : tensor<i32>
  %ok = stablehlo.compare GE, %n, %one, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  stablehlo.custom_call @shape_assertion(%ok, %n) {error_message = "expected n >= 1, got {0}", has_side_effect = true}
      : (tensor<i1>, tensor<i32>) -> ()
  %rows = stablehlo.reshape %n : (tensor<i32>) -> tensor<1xi32>
  %four = stablehlo.constant dense<4> : tensor<1xi32>
  %shape = stablehlo.concatenate %rows, %four, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  %c = stablehlo.constant dense<2.0> : tensor<f32>
  %b = stablehlo.dynamic_broadcast_in_dim %c, %shape, dims = [] : (tensor<f32>, tensor<2xi32>) -> tensor<?x4xf32>
  %m = stablehlo.multiply %x, %b : tensor<?x4xf32>
  %g = stablehlo.dot_general %m, %w, contracting_dims = [1] x [0]
      : (tensor<?x4xf32>, tensor<4x4xf32>) -> tensor<?x4xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %r = stablehlo.reduce(%g init: %zero) applies stablehlo.add across dimensions = [1]
      : (tensor<?x4xf32>, tensor<f32>) -> tensor<?xf32>
  return %r : tensor<?xf32>
}"""


def model(nodes, inputs, outputs, opset=21):
    made = {name for node in nodes for name in node.output} | {port.name for port in inputs}
    used = [name for node in nodes for name in node.input if name and name not in made]
    return h.make_model(h.make_graph(nodes, "g", inputs, outputs, [nh.from_array(np.asarray(CONSTANTS[k]), k)
                                                                  for k in dict.fromkeys(used)]),
                        opset_imports=[h.make_opsetid("", opset)], ir_version=10)


def value(name, shape, kind=T.FLOAT):
    return h.make_tensor_value_info(name, kind, shape)


class RuntimeExtents(unittest.TestCase):
    def compile(self, proto, folder, profile="mini", **options):
        return compile_onnx(proto, work_dir=folder, config=DeploymentConfig(profile=profile), **options)

    def check(self, got, want, tolerance=2e-6):
        self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
        np.testing.assert_allclose(got, want, rtol=tolerance, atol=tolerance)

    def select(self, name, axis, profile="mini"):
        nodes, rank = CASES[name]
        size = X.shape[axis]
        proto = model([n("Compress", "x,c", "v", axis=axis), *nodes], [value("x", X.shape), value("c", [size], T.BOOL)],
                      [value("y", [None] * rank, T.INT64 if name in INTEGER else T.FLOAT)])
        counts = [3, size, 2, *([] if name in NOT_EMPTY or (name, axis) == ("MaxPool", 1) else [0])]
        with tempfile.TemporaryDirectory() as folder:
            with load(self.compile(proto, folder, profile)) as program:
                for count in counts:
                    feeds = {"x": X, "c": np.arange(size)[::-1] < count}
                    with self.subTest(name, axis=axis, count=count):
                        with np.errstate(all="ignore"):
                            want = ReferenceEvaluator(proto).run(None, feeds)[0]
                        self.check(program.invoke(feeds).outputs["y"], np.asarray(want))

    def test_rows(self):
        for name in list(CASES)[::2]:
            self.select(name, 0)

    def test_more_rows(self):
        for name in list(CASES)[1::2]:
            self.select(name, 0)

    def test_columns(self):
        for name in COLUMNS:
            self.select(name, 1)

    def test_full_profile(self):
        self.select("Attention", 0, "ref")

    def test_extents_that_an_operator_refuses(self):
        """A window wider than the data is a fault of that call. The program serves the next call."""
        proto = model([n("Compress", "x,c", "v", axis=1), n("Unsqueeze", "v,a1", "u"),
                       n("MaxPool", "u", "y", kernel_shape=[4])],
                      [value("x", X.shape), value("c", [4], T.BOOL)], [value("y", [None] * 3)])
        with tempfile.TemporaryDirectory() as folder:
            with load(self.compile(proto, folder)) as program:
                with self.assertRaises(DeviceFault):
                    program.invoke({"x": X, "c": np.arange(4) < 2})
                feeds = {"x": X, "c": np.arange(4) < 4}
                self.check(program.invoke(feeds).outputs["y"], ReferenceEvaluator(proto).run(None, feeds)[0])

    def test_slice_with_axes(self):
        proto = model([n("Slice", "x,s,e,a0", "y")], [value("x", X.shape), value("s", [1], T.INT64), value("e", [1], T.INT64)],
                      [value("y", [None, 4])])
        with tempfile.TemporaryDirectory() as folder:
            with load(self.compile(proto, folder)) as program:
                for a, b in ((1, 3), (0, 9), (-2, 5), (3, 3)):
                    self.check(program.invoke({"x": X, "s": np.array([a]), "e": np.array([b])}).outputs["y"], X[a:b])

    def test_target_that_depends_on_data(self):
        """A mask selects each target extent. The value -1 is no extent, so selecting it is a fault."""
        nodes = [n("Where", "m,low,high", "s"), n("Expand", "x,s", "e"), n("Neg", "e", "y")]
        proto = model(nodes, [value("x", [1, 4]), value("m", [2], T.BOOL)], [value("y", [None, None])])
        x = X[:1]
        with tempfile.TemporaryDirectory() as folder:
            with load(self.compile(proto, folder)) as program:
                for mask, rows in (((1, 1), 1), ((0, 1), 2), ((1, 0), None), ((0, 1), 2)):
                    feeds = {"x": x, "m": np.array(mask, bool)}
                    if rows is None:
                        with self.assertRaisesRegex(DeviceFault, "invalid_shape"):
                            program.invoke(feeds)
                        continue
                    got = program.invoke(feeds).outputs["y"]
                    self.assertEqual((got.shape, got.tobytes()), ((rows, 4), np.repeat(-x, rows, 0).tobytes()))

    def test_attention_extents(self):
        """The hidden size, the number of keys and the length of the cache each depend on the data."""
        heads = dict(q_num_heads=2, kv_num_heads=2)
        q, past = RNG.normal(size=(1, 3, 4)).astype(F), RNG.normal(size=(1, 2, 4, 2)).astype(F)
        cases = {
            "hidden": ([n("Compress", "x,c", "v", axis=1), n("Unsqueeze", "v,a0", "u"), n("Attention", "u,u,u", "y", **heads)],
                       {"x": X}, 4, (4, 2, 0), (3,)),
            "keys": ([n("Compress", "x,c", "v", axis=0), n("Unsqueeze", "v,a0", "u"),
                      n("Attention", "q,u,u,,,", "y,,,s", **heads)], {"x": X, "q": q}, 5, (5, 2, 1), (3, 4)),
            "cache": ([n("Compress", "past,c", "p", axis=2), n("Attention", "q,q,q,,p,p", "y,k,w,s", **heads)],
                      {"past": past, "q": q}, 4, (4, 2, 0), (3, 4, 4, 4)),
        }
        for name, (nodes, data, size, counts, ranks) in cases.items():
            outputs = [out for out in nodes[-1].output if out]
            proto = model(nodes, [*(value(k, v.shape) for k, v in data.items()), value("c", [size], T.BOOL)],
                          [value(out, [None] * rank) for out, rank in zip(outputs, ranks)], 24)
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                with load(self.compile(proto, folder)) as program:
                    for count in counts:
                        feeds = {**data, "c": np.arange(size) < count}
                        got = program.invoke(feeds).outputs
                        for out, want in zip(outputs, ReferenceEvaluator(proto).run(None, feeds)):
                            self.check(got[out], want)
        # Without a key width all scores are equal, so each row is the mean of the values.
        proto = model([n("Attention", "e,k0,v0", "y", **heads)], [value("e", [1, 3, 0]), value("k0", [1, 5, 0]), value("v0", [1, 5, 4])],
                      [value("y", [1, 3, 4])], 24)
        feeds = {"e": np.zeros((1, 3, 0), F), "k0": np.zeros((1, 5, 0), F), "v0": X[None]}
        with tempfile.TemporaryDirectory() as folder, load(self.compile(proto, folder)) as program:
            self.check(program.invoke(feeds).outputs["y"], ReferenceEvaluator(proto).run(None, feeds)[0])

    def test_bounded_inputs(self):
        """One program for all batch sizes and lengths within the stated bounds."""
        nodes = [n("MatMul", "x,W", "h"), n("Add", "h,h2", "a"), n("Softmax", "a", "p", axis=1),
                 n("ReduceSum", "p,a1", "y", keepdims=0)]
        proto = model(nodes, [value("x", ["batch", "length", 4]), value("h2", ["batch", 1, 3])], [value("y", ["batch", 3])])
        with tempfile.TemporaryDirectory() as folder:
            with load(self.compile(proto, folder, input_shapes={"x": ((1, 3), (1, 4), 4)})) as program:
                for batch, length in ((1, 1), (3, 4), (2, 3)):
                    feeds = {"x": RNG.normal(size=(batch, length, 4)).astype(F),
                             "h2": RNG.normal(size=(batch, 1, 3)).astype(F)}
                    self.check(program.invoke(feeds).outputs["y"], ReferenceEvaluator(proto).run(None, feeds)[0], 1e-5)
                for batch, other, length in ((2, 1, 2), (3, 3, 0)):  # two values for one symbol; below the minimum
                    with self.assertRaises(DeviceFault):
                        program.invoke({"x": np.ones((batch, length, 4), F), "h2": np.ones((other, 1, 3), F)})
                with self.assertRaisesRegex(ValueError, "capacity"):
                    program.invoke({"x": np.ones((4, 4, 4), F), "h2": np.ones((4, 1, 3), F)})
            with self.assertRaisesRegex(CompilationError, "input_shapes"):
                self.compile(proto, folder)
            for shapes in ({"x": ((3, 1), 2, 4)}, {"x": ((1, 3), 2, 5)}, {"x": ((1, 3), 2)},
                           {"x": ((1, 3), 2, 4), "h2": ((1, 2), 1, 3)}):
                with self.subTest(shapes), self.assertRaisesRegex(CompilationError, "invalid shape"):
                    self.compile(proto, folder, input_shapes=shapes)

    def attention(self, form):
        """One attention layer. `form` says how it splits the heads."""
        square = {k: (RNG.normal(size=(4, 4)) / 2).astype(F) for k in ("wq", "wk", "wv")}
        fixed = dict(h4=np.array([0, 0, 2, 2]), h3=np.array([0, 0, 4]), open4=np.array([0, -1, 2, 2]),
                     open3=np.array([0, -1, 4]), tail=np.array([2, 2]), width=np.array([4]))
        nodes = [n("MatMul", f"x,w{c}", c) for c in "qkv"]
        if form == "one head":
            nodes += [n("Transpose", "k", "kt", perm=[0, 2, 1]), n("MatMul", "q,kt", "g"), n("Softmax", "g", "p", axis=-1),
                      n("MatMul", "p,v", "y")]
        else:
            nodes += [n("Shape", "x", "s", start=0, end=2), n("Concat", "s,tail", "s4", axis=0),
                      n("Concat", "s,width", "s3", axis=0)]
            split, joined = dict(zeros=("h4", "h3"), inferred=("open4", "open3"), shape=("s4", "s3"))[form]
            for c in "qkv":
                nodes += [n("Reshape", f"{c},{split}", c + "r"),
                          n("Transpose", c + "r", c + "t", perm=[0, 2, 3, 1] if c == "k" else [0, 2, 1, 3])]
            nodes += [n("MatMul", "qt,kt", "g"), n("Softmax", "g", "p", axis=-1), n("MatMul", "p,vt", "a"),
                      n("Transpose", "a", "b", perm=[0, 2, 1, 3]), n("Reshape", f"b,{joined}", "y")]
        graph = h.make_graph(nodes, "g", [value("x", ["B", "T", 4])], [value("y", ["B", "T", 4])],
                             [nh.from_array(v, k) for k, v in {**square, **fixed}.items()])
        return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)

    def test_one_extent_in_several_operands(self):
        """The batch and the length reach an operator through several operands. They count once."""
        for form, profile, least in (("one head", "mini", 1), ("zeros", "mini", 1), ("inferred", "ref", 1),
                                     ("shape", "ref", 0)):
            proto = self.attention(form)
            with self.subTest(form), tempfile.TemporaryDirectory() as folder:
                config = DeploymentConfig(profile=profile)
                shapes = {"x": ((1, 2), (least, 8), 4)}
                with load(compile_onnx(proto, work_dir=folder, config=config, input_shapes=shapes)) as program:
                    for batch, length in ((1, 1), (2, 8), (1, 7), (2, least)):
                        feeds = {"x": RNG.normal(size=(batch, length, 4)).astype(F)}
                        want, = ReferenceEvaluator(proto).run(None, feeds)
                        self.check(program.invoke(feeds).outputs["y"], want, 1e-5)

    def test_cost_of_a_broadcast(self):
        """A runtime extent must not multiply the capacity of a result, nor turn a broadcast into a search."""
        x = RNG.normal(size=(5, 17, 3)).astype(F)
        cases = {"same": ([n("Mul", "x,x", "y")], 10), "mean": ([n("ReduceMean", "x,a1", "m"), n("Sub", "x,m", "y")], 20),
                 "transpose": ([n("Transpose", "x", "y", perm=[2, 1, 0])], 20)}
        for name, (nodes, factor) in cases.items():
            graph = h.make_graph(nodes, "g", [value("x", ["A", 17, "C"])], [value("y", [None] * 3)],
                                 [nh.from_array(np.array([1]), "a1")])
            proto = h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)
            cycles = []
            for shape in ((5, 17, 3), ((1, 5), 17, (1, 3))):
                with tempfile.TemporaryDirectory() as folder:
                    with load(self.compile(proto, folder, input_shapes={"x": shape})) as program:
                        cycles.append(program.invoke({"x": x}).cycles)
                        if shape[0] != 5:
                            small = x[:2, :, :1].copy()
                            want, = ReferenceEvaluator(proto).run(None, {"x": small})
                            self.check(program.invoke({"x": small}).outputs["y"], want, 1e-5)
            with self.subTest(name):
                self.assertLess(cycles[1], factor * cycles[0])

    def test_extents_that_only_look_equal(self):
        """A target that differs from the extent beside it is a fault or its own extent, never the neighbour's."""
        nodes = [n("Shape", "z", "s", start=0, end=1), n("Concat", "s,rest", "t", axis=0), n("Reshape", "x,t", "r"),
                 n("Softmax", "r", "p", axis=0), n("MatMul", "p,W", "y")]
        graph = h.make_graph(nodes, "g", [value("x", ["N", 4]), value("z", ["M"])], [value("y", [None, 3])],
                             [nh.from_array(CONSTANTS["W"], "W"), nh.from_array(np.array([4]), "rest")])
        proto = h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        shapes = {"x": ((0, 3), 4), "z": ((0, 3),)}
        with tempfile.TemporaryDirectory() as folder:
            with load(self.compile(proto, folder, input_shapes=shapes)) as program:
                for rows, other in ((3, 3), (1, 1), (2, 0), (0, 0)):  # a zero in the target copies the extent of x
                    feeds = {"x": X[:rows], "z": np.ones(other, F)}
                    self.check(program.invoke(feeds).outputs["y"], ReferenceEvaluator(proto).run(None, feeds)[0], 1e-5)
                for rows, other in ((3, 2), (1, 3), (0, 1)):
                    with self.assertRaises(DeviceFault):
                        program.invoke({"x": X[:rows], "z": np.ones(other, F)})

    def test_stablehlo_input_shapes(self):
        w = RNG.normal(size=(4, 4)).astype(F)
        for rows in (1, 5):
            x = RNG.normal(size=(rows, 4)).astype(F)
            with self.subTest(rows), tempfile.TemporaryDirectory() as folder:
                bundle = compile_stablehlo(STABLE, work_dir=folder, input_shapes=[(rows, 4), None])
                with load(bundle) as program:
                    (got,) = program.invoke({"input_0": x, "input_1": w}).outputs.values()
                    self.check(got, ((2 * x) @ w).sum(1).astype(F), 1e-5)
        for shapes, why in (([(0, 4), None], "expected n >= 1, got 0"), ([(3, 5), None], "fixed extents"),
                            ([(3,), None], "rank"), ([(3, 4)], "one input shape for each"),
                            ([(3, -1), None], "one static shape or None"), (None, "not fixed: give a shape")):
            with self.subTest(shapes), tempfile.TemporaryDirectory() as folder:
                with self.assertRaisesRegex(CompilationError, why):
                    compile_stablehlo(STABLE, work_dir=folder, input_shapes=shapes)

    def test_stablehlo_bounds_with_a_given_shape(self):
        kind = "tensor<?x3xf32, #stablehlo.bounds<8, ?>>"
        text = f"""func.func @main(%a: {kind}) -> {kind} {{
          %0 = stablehlo.tanh %a : {kind}
          %1 = stablehlo.add %0, %a : {kind}
          return %1 : {kind} }}"""
        x = RNG.normal(size=(7, 3)).astype(F)
        with tempfile.TemporaryDirectory() as folder:
            with load(compile_stablehlo(text, work_dir=folder, input_shapes=[(7, 3)])) as program:
                (got,) = program.invoke({"input_0": x}).outputs.values()
                self.check(got, np.tanh(x) + x, 1e-5)
            with self.assertRaisesRegex(CompilationError, "exceeds the bounds"):
                compile_stablehlo(text, work_dir=folder, input_shapes=[(9, 3)])

    def test_windows_without_channels(self):
        nodes = [n("Compress", "x,c", "v", axis=1), n("MaxPool", "v", "a", kernel_shape=[2, 2]),
                 n("AveragePool", "v", "b", kernel_shape=[2, 2]), n("GlobalAveragePool", "v", "d")]
        proto = model(nodes, [value("x", [2, 3, 4, 4]), value("c", [3], T.BOOL)],
                      [value(k, [2, None, None, None]) for k in "abd"])
        x = RNG.normal(size=(2, 3, 4, 4)).astype(F)
        with tempfile.TemporaryDirectory() as folder, load(self.compile(proto, folder)) as program:
            full = ReferenceEvaluator(proto).run(None, {"x": x, "c": np.ones(3, bool)})
            for count in (3, 1, 0):  # each channel is on its own; the evaluator divides by a count of 0
                got = program.invoke({"x": x, "c": np.arange(3) < count}).outputs
                for k, want in zip("abd", full):
                    self.check(got[k], want[:, :count], 1e-6)

    def test_targets_that_depend_on_data(self):
        """The most elements come from sequence_capacity. A constant target or its interval gives them by itself."""
        x, fill = np.arange(1, 13, dtype=F).reshape(3, 4), np.array(7, F)
        ports = [value("x", [3, 4]), value("p", [2], T.INT64)]
        pads = [{"x": x, "p": np.array([1, 2]), "v": fill, "ax": np.array([k])} for k in (0, 1, -1, -2)]
        crops = [{"x": x, "p": np.array(p)} for p in ((5, 2), (3, 4), (4, 7), (0, 3), (2, 3), (1, 1), (6, 9))]
        for nodes, inputs, feeds in (
            ([n("Pad", "x,p,v,ax", "a")], [*ports, value("v", []), value("ax", [1], T.INT64)], pads),
            ([n("CenterCropPad", "x,p", "a")], ports, crops),
            ([n("CenterCropPad", "x,p", "a", axes=[-1, 0])], ports, crops),
        ):
            graph = model([*nodes, n("Neg", "a", "y")], inputs, [value("y", [None, None])])
            with self.subTest(nodes[0].op_type), tempfile.TemporaryDirectory() as folder:
                with self.assertRaisesRegex(CompilationError, "sequence_capacity"):
                    compile_onnx(graph, work_dir=folder, config=DeploymentConfig())
                with load(compile_onnx(graph, work_dir=folder, config=DeploymentConfig(), sequence_capacity=54)) as program:
                    for feed in feeds:
                        expected, = ReferenceEvaluator(graph).run(None, feed)
                        actual = program.invoke(feed).outputs["y"]
                        self.assertEqual(actual.shape, expected.shape)
                        np.testing.assert_array_equal(actual, expected)
                    if len(feeds) == len(crops):
                        with self.assertRaises(DeviceFault):  # more elements than the capacity
                            program.invoke({"x": x, "p": np.array([7, 9])})

    def test_trips_that_depend_on_data(self):
        body = h.make_graph([n("Identity", "go", "go2"), n("Add", "v,v", "v2")], "body",
                            [value("i", [], T.INT64), value("go", [], T.BOOL), value("v", [4])],
                            [value("go2", [], T.BOOL), value("v2", [4])])
        proto = model([h.make_node("Loop", ["trips", "", "x"], ["y"], body=body)],
                      [value("x", [4]), value("trips", [], T.INT64)], [value("y", [4])])
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(CompilationError, "sequence_capacity"):
                self.compile(proto, folder)
            with load(self.compile(proto, folder, sequence_capacity=5)) as program:
                for trips in (0, 3, 5):
                    feeds = {"x": X[0], "trips": np.array(trips)}
                    self.check(program.invoke(feeds).outputs["y"], X[0] * F(2**trips))
                with self.assertRaises(DeviceFault):
                    program.invoke({"x": X[0], "trips": np.array(6)})


if __name__ == "__main__":
    unittest.main()
