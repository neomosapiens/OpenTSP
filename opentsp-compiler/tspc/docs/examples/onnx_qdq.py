"""Run a stock ONNX graph with signed quantization on an ISS allocation."""
import os
import tempfile

import numpy as np
from onnx import helper as H, TensorProto as T, numpy_helper
from tspc.onnx import import_onnx
from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster


def main():
    data = np.array([-.375, -.125, .125, .375, 70], np.float32)
    scale = np.array(.25, np.float32)
    zero = np.array(0, np.int8)
    info = lambda name: H.make_tensor_value_info(name, T.FLOAT, data.shape)
    nodes = [H.make_node('QuantizeLinear', ['x', 'scale', 'zero'], ['q']),
             H.make_node('DequantizeLinear', ['q', 'scale', 'zero'], ['y']),
             H.make_node('Sub', ['x', 'y'], ['error'])]
    graph = H.make_graph(nodes, 'quantization_error', [info('x')], [info('y'), info('error')],
                         [numpy_helper.from_array(scale, 'scale'), numpy_helper.from_array(zero, 'zero')])
    program = import_onnx(H.make_model(graph, opset_imports=[H.make_opsetid('', 18)]))
    tools = [os.environ[key] for key in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
    with tempfile.TemporaryDirectory() as work:
        m = DeploymentManifest.read(program.compile(*tools, work_dir=work, profile='mini', chip_budget=3))
        topology = m.topology()
        admission = admit_cluster(m, range(topology['chips']), topology)
        cluster = BundleLoader(tools[-1]).load(admission, program.weights.__getitem__)
        try:
            result = cluster.invoke_replica(0, {'x': data})
            y = np.rint(data/scale).clip(-128, 127)*scale
            np.testing.assert_array_equal(result.outputs['y'], y)
            np.testing.assert_array_equal(result.outputs['error'], data-y)
            print('Quantized values', y.tolist(), 'ISS cycles', result.cycles)
        finally:
            cluster.close()


if __name__ == '__main__':
    main()
