"""Named multi-output recurrent graph with explicit host-owned state feedback."""
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
from tspc.tensor import compile_tensor_program

SOURCE = '''module {
  func.func @main(
      %x: tensor<1x4xf32> {opentsp.name = "x", opentsp.role = "runtime"},
      %state: tensor<1x4xf32> {opentsp.name = "state", opentsp.role = "runtime"})
      -> (tensor<1x4xf32>, tensor<1x4xf32>) {
    %next = stablehlo.add %x, %state : tensor<1x4xf32>
    %out = stablehlo.multiply %next, %next : tensor<1x4xf32>
    return %out, %next : tensor<1x4xf32>, tensor<1x4xf32>
  }
}
'''


def main(work):
    path = compile_tensor_program(SOURCE, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"],
                                  os.environ["OTS_ASM"], work_dir=work,
                                  output_names=["output", "next_state"])
    manifest = DeploymentManifest.read(path)
    allocated = [chip for stage in manifest.data["stages"] for chip in stage["phys_chips"]]
    admission = admit_cluster(manifest, allocated, manifest.topology())
    cluster = BundleLoader(os.environ["OTS_ASM"]).load(admission, {}.__getitem__)
    try:
        state = np.zeros((1, 4), np.float32)
        for step in range(1, 4):
            result = cluster.invoke_replica(0, {"x": np.ones((1, 4), np.float32), "state": state})
            state = result.outputs["next_state"].copy()
            np.testing.assert_array_equal(state, np.full((1, 4), step, np.float32))
            np.testing.assert_array_equal(result.outputs["output"], state * state)
        print("state =", state.tolist(), "output =", result.outputs["output"].tolist())
    finally:
        cluster.close()


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory(prefix="tspc-recurrent-") as work:
            main(Path(work))
