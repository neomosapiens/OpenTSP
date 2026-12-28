"""Source and native evidence for the static opset 18 extensions."""
import os
import tempfile
import unittest

import numpy as np
from onnx_breadth_cases import models
from tspc.onnx import import_onnx


class Breadth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get('TSPC_OPT'):
            raise AssertionError('missing required native compiler environment variable: TSPC_OPT')

    def test_topk_displaced_ties_preserve_routing(self):
        from itertools import product
        from onnx import helper as h, numpy_helper as nh, TensorProto as T
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        table = np.array([23, 109, 5, 97], np.float32)
        # All 81 orderings including ties, in nine batches on each program.
        cases = np.array(list(product((-1., 0., 1.), repeat=4)), np.float32).reshape(-1, 9, 4)
        for largest in (0, 1):
            model = h.make_model(h.make_graph([
                h.make_node('TopK', ['x', 'k'], ['scores', 'ids'], largest=largest),
                h.make_node('Gather', ['table', 'ids'], ['experts'])], 'router',
                [h.make_tensor_value_info('x', T.FLOAT, [9, 4]),
                 h.make_tensor_value_info('table', T.FLOAT, [4])],
                [h.make_tensor_value_info(name, ty, [9, 3])
                 for name, ty in [('experts', T.FLOAT), ('scores', T.FLOAT), ('ids', T.INT64)]],
                [nh.from_array(np.array([3], np.int64), 'k')]), opset_imports=[h.make_opsetid('', 18)])
            program = import_onnx(model)
            for mode in ('auto', 'functional'):
                with self.subTest(largest=largest, mode=mode), tempfile.TemporaryDirectory() as directory:
                    m = DeploymentManifest.read(program.compile(*tools, work_dir=directory, profile='mini',
                                                                chip_budget=3, compilation_mode=mode))
                    topo = m.topology()
                    cluster = BundleLoader(tools[-1]).load(admit_cluster(m, range(topo['chips']), topo),
                                                           program.weights.__getitem__)
                    try:
                        for x in cases:
                            ids = np.argsort(-x if largest else x, kind='stable')[:, :3].astype(np.int64)
                            got = cluster.invoke_replica(0, {'x': x, 'table': table}).outputs
                            np.testing.assert_array_equal(got['ids'], ids, strict=True)
                            np.testing.assert_array_equal(got['experts'], table[ids], strict=True)
                            np.testing.assert_array_equal(got['scores'], np.take_along_axis(x, ids, 1), strict=True)
                    finally:
                        cluster.close()

    def test_all_intake_cases(self):
        self.assertEqual(len(list(models())), 18)
        for name, model, _, expected in models():
            with self.subTest(case=name):
                self.assertEqual(import_onnx(model).output_names, tuple(expected))

    def test_signed_quantization_half_steps_and_neighbors(self):
        from onnx import helper as h, numpy_helper as nh, TensorProto as T
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        scale = np.array([.1, .3, 1.5, 3., 5., 1/3, .25], np.float32)
        zero = np.array([0, -9, 4, -127, 127, -1, 0], np.int8)
        model = h.make_model(h.make_graph([
            h.make_node('QuantizeLinear', ['x', 's', 'z'], ['y'], axis=1)], 'ties',
            [h.make_tensor_value_info('x', T.FLOAT, [2, 7])],
            [h.make_tensor_value_info('y', T.INT8, [2, 7])],
            [nh.from_array(scale, 's'), nh.from_array(zero, 'z')]), opset_imports=[h.make_opsetid('', 18)])
        with tempfile.TemporaryDirectory() as directory:
            program = import_onnx(model)
            m = DeploymentManifest.read(program.compile(*tools, work_dir=directory, profile='mini', chip_budget=3))
            topo = m.topology()
            c = BundleLoader(tools[-1]).load(admit_cluster(m, range(topo['chips']), topo),
                                             program.weights.__getitem__)
            try:
                for i in (0, 1, 2, 3, 15, 16, 23, 31, 32, 63, 64, 118, 122, 126, 127, 128, 250, 254):
                    tie = np.array([[-i-.5], [i+.5]], np.float32)*scale
                    for x in (tie, np.nextafter(tie, -np.inf), np.nextafter(tie, np.inf)):
                        expected = (np.rint(x/scale)+zero).clip(-128, 127).astype(np.int8)
                        actual = c.invoke_replica(0, {'x': x}).outputs['y']
                        np.testing.assert_array_equal(actual, expected, strict=True, err_msg=repr(x))
            finally:
                c.close()

    def test_initializers_in_int32_data(self):
        """`int32_data` holds sign-extended elements, as `onnx.helper.make_tensor` writes them."""
        from onnx import TensorProto as T, helper as h
        from tspc.contracts import DeploymentConfig
        from tspc.deployment import load
        from tspc.pipeline import compile_onnx
        cases = [(T.INT8, np.int8, [-3, 127]), (T.INT16, np.int16, [-300, 32767]), (T.UINT8, np.uint8, [200, 0]),
                 (T.UINT16, np.uint16, [40000, 1]), (T.INT32, np.int32, [-3, 2**31 - 1]), (T.BOOL, np.bool_, [2, 0])]
        for code, kind, stored in cases:
            constant = T(name="c", data_type=code, dims=[2], int32_data=stored)
            model = h.make_model(h.make_graph(
                [h.make_node("Where", ["pick", "c", "x"], ["y"])], "g",
                [h.make_tensor_value_info("pick", T.BOOL, [2]), h.make_tensor_value_info("x", code, [2])],
                [h.make_tensor_value_info("y", code, [2])], [constant]), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
            with self.subTest(T.DataType.Name(code)), tempfile.TemporaryDirectory() as work:
                with load(compile_onnx(model, work_dir=work, config=DeploymentConfig(profile="mini"))) as program:
                    feeds = {"pick": np.ones(2, np.bool_), "x": np.zeros(2, kind)}
                    self.assertEqual(program.invoke(feeds).outputs["y"].tobytes(), np.array(stored).astype(kind).tobytes())

    def test_native_results(self):
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for name, model, feeds, expected in models():
            for mode, profile in [('auto', 'mini'), ('functional', 'ref')]:
                with self.subTest(case=name, mode=mode), tempfile.TemporaryDirectory() as directory:
                    program = import_onnx(model)
                    m = DeploymentManifest.read(program.compile(*tools, work_dir=directory, profile=profile,
                                                                chip_budget=3, compilation_mode=mode))
                    topo = m.topology()
                    c = BundleLoader(tools[-1]).load(admit_cluster(m, range(topo['chips']), topo),
                                                     program.weights.__getitem__)
                    try:
                        actual = c.invoke_replica(0, feeds).outputs
                        self.assertEqual(set(actual), set(expected))
                        for key, y in expected.items():
                            if name in ('Softmax', 'Sin', 'Cos', 'Erf', 'BatchNormalization'):
                                np.testing.assert_allclose(actual[key], y, atol=2e-6, rtol=2e-6, strict=True)
                            else:
                                np.testing.assert_array_equal(actual[key], y, strict=True)
                    finally:
                        c.close()
