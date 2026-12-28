"""Static movement/constants checked against independent source array semantics."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from tspc import runtime


class LayoutSemantics(unittest.TestCase):
    def test_transpose_and_dense_constants_plain_and_sharded(self):
        opt, sched, asm = (os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM'))
        source = '''module {
  func.func @main(%x: tensor<1x2x3xf32> {opentsp.role="runtime", opentsp.name="x"})
      -> (tensor<1x6xf32>, tensor<1x6xf32>) {
    %t = stablehlo.transpose %x, dims = [0, 2, 1] : (tensor<1x2x3xf32>) -> tensor<1x3x2xf32>
    %c = stablehlo.constant dense<[[[1.0, -2.0], [3.0, -4.0], [5.0, -6.0]]]> : tensor<1x3x2xf32>
    %s = stablehlo.add %t, %c : tensor<1x3x2xf32>
    %a = stablehlo.reshape %t : (tensor<1x3x2xf32>) -> tensor<1x6xf32>
    %b = stablehlo.reshape %s : (tensor<1x3x2xf32>) -> tensor<1x6xf32>
    return %a, %b : tensor<1x6xf32>, tensor<1x6xf32>
  }
}'''
        x = np.array([0., -0., 3., -4., 1.e-20, 65536.], np.float32).reshape(1, 2, 3)
        transposed = x.transpose(0, 2, 1).reshape(-1)
        added = transposed + np.array([1, -2, 3, -4, 5, -6], np.float32)
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    flags = []
                    if route == 'sharded':
                        plan = {'version': 1, 'profile': profile, 'meshes': [
                            {'name': 'm', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [0]}],
                            'stages': [{'id': 0, 'mesh': 'm', 'mode': 'explicit'}]}
                        path = root / 'plan.json'
                        path.write_text(json.dumps(plan))
                        flags = [f'--tspc-attach-plan=plan={path} annotate-ops=true']
                    lowered = subprocess.run([opt, f'--tspc-machine={profile}', *flags,
                        f'--tspc-lower-general=machine={profile}', '--mlir-print-op-generic'],
                        input=source, text=True, capture_output=True, check=True).stdout
                    l1 = root / 'layout.mlir'
                    l1.write_text(lowered)
                    manifest = root / 'layout.json'
                    subprocess.run([sched, str(l1), '--system', f'--machine={profile}', '--ots-asm', asm,
                        '--manifest', str(manifest), '-o', str(root / 'layout')],
                        text=True, capture_output=True, check=True)
                    rt = runtime.Runtime(json.loads(manifest.read_text()), {}, asm)
                    # Native row ABI has one argument per logical leading row.
                    from tspc import step_args
                    listing = step_args.arg_listing(lowered)
                    args = step_args.l1_args(listing, {'x': x}, rt.machine.vlanes, lambda _: [])
                    got, _ = rt.step(args, [None])
                    self.assertEqual(len(got), 2, "native execution lost a layout result")
                    for actual, want in zip(got, (transposed, added)):
                        np.testing.assert_array_equal(actual[:6].view(np.uint32), want.view(np.uint32))


if __name__ == '__main__':
    unittest.main()
