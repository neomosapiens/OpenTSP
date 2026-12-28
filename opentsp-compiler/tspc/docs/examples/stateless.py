"""Compile and run a static named-tensor add using only installed component APIs."""
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
from tspc.tensor import compile_tensor_program

SOURCE = '''module {
  func.func @main(
      %x: tensor<2x3xf32> {opentsp.name = "x", opentsp.role = "runtime"},
      %bias: tensor<2x3xf32> {opentsp.name = "bias", opentsp.role = "runtime"})
      -> tensor<2x3xf32> {
    %y = stablehlo.add %x, %bias : tensor<2x3xf32>
    return %y : tensor<2x3xf32>
  }
}
'''


def main(work):
    path = compile_tensor_program(SOURCE, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"],
                                  os.environ["OTS_ASM"], work_dir=work, output_names=["sum"])
    manifest = DeploymentManifest.read(path)
    allocated = [chip for stage in manifest.data["stages"] for chip in stage["phys_chips"]]
    admission = admit_cluster(manifest, allocated, manifest.topology())
    cluster = BundleLoader(os.environ["OTS_ASM"]).load(admission, {}.__getitem__)
    try:
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        bias = np.full((2, 3), 0.5, np.float32)
        result = cluster.invoke_replica(0, {"x": x, "bias": bias})
        np.testing.assert_array_equal(result.outputs["sum"], x + bias)
        print("sum =", result.outputs["sum"].tolist(), "device cycles =", result.cycles)
    finally:
        cluster.close()


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory(prefix="tspc-stateless-") as work:
            main(Path(work))
