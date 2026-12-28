"""Compile a synthetic one-layer decoder, execute twice and inspect persistent KV.

Random resident weights qualify execution plumbing, not pretrained model quality.
Requires the release environment plus the models extra (torch).
"""
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from tspc.executor import StepBatch
from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
from opentsp_models import ModelLayers
from opentsp_models.spec import ModelSpec
from tspc.staged import compile_plan_compositional


def main(work):
    spec = ModelSpec(family="llama", layers=1, hidden=320, heads=4, kv_heads=4,
                     head_dim=80, ffn=640, vocab=320, max_positions=256, norm="rmsnorm",
                     norm_eps=1e-6, positions="rope", rope_theta=10000.0,
                     mlp="swiglu", tied_head=False)
    model = ModelLayers.from_spec("dense", spec, label="tutorial", weight_dtype="f16")
    plan = {"version": 1, "profile": "ref", "meshes": [
        {"name": "m0", "axes": [{"name": "tp", "size": 1}], "chips": [0]}],
        "stages": [{"id": 0, "mesh": "m0", "mode": "explicit",
                    "first_layer": 0, "end_layer": 1}]}
    compile_plan_compositional(model, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"],
                               os.environ["OTS_ASM"], slots=32, work_dir=work)
    manifest = DeploymentManifest.read(Path(work) / "deployment.json")
    admission = admit_cluster(manifest, [0], manifest.topology())
    rng = np.random.default_rng(42)
    weights = {}
    types = {"f16": np.float16, "f32": np.float32}
    for stage in manifest.data["stages"]:
        for name, shape, dtype, role in admission.templates[stage["tmpl_key"]].arg_specs:
            if role == "weight":
                original = stage["sym_remap"].get(name, name)
                weights[original] = (rng.standard_normal(shape) * 0.05).astype(types[dtype])
    cluster = BundleLoader(os.environ["OTS_ASM"], link_latency=209).load(admission, weights.__getitem__)
    try:
        replica = cluster.replicas[0]
        inputs = {"x": np.ones((1, 320), np.float32)}
        for name in ("rope_cos_q", "rope_cos_k", "rope_sin_q", "rope_sin_k"):
            inputs[name] = np.full((1, 4, 80), float("cos" in name), np.float32)

        def batch(slot, visible):
            return StepBatch(inputs, np.array([slot], np.int32), np.array([[0]], np.int32),
                             np.array([visible], np.int32), np.array([0, 1], np.int32),
                             np.array([0], np.int32), np.array([0], np.int32))

        first = replica.step(batch(0, 1))
        assert first.outputs.shape == (1, 320) and np.isfinite(first.outputs).all()
        before = replica.export_state(0, 0, "l0_kpool", (0, 1), verify_replicas=True)
        assert np.any(before)
        second = replica.step(batch(1, 2))
        np.testing.assert_array_equal(replica.export_state(0, 0, "l0_kpool", (0, 1)), before)
        assert second.outputs.shape == (1, 320) and np.isfinite(second.outputs).all()
        print("logits shape =", second.outputs.shape, "device cycles =", second.cycles,
              "persistent KV checked")
    finally:
        cluster.close()


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory(prefix="tspc-decoder-") as work:
            main(Path(work))
