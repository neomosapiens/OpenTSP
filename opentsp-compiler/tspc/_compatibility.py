"""Isolated reader for v1 tensor bundles inside a pinned deployment."""

from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._execution import Execution
from .loader import BundleLoader, DeploymentManifest, admit_cluster


def _file(root, name):
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root):
        raise ValueError("invalid bundle member")
    return path


def admission(manifest, config):
    topology = manifest.topology()
    if topology["chips"] != config.ranks:
        raise ValueError("compatibility allocation mismatch")
    return admit_cluster(manifest, range(config.ranks), topology, profile=config.profile)


class Embedded(BundleLoader):
    def __init__(self, images):
        super().__init__(None)
        self.images = images

    def _assemble(self, bundle, template):
        return [b64decode(self.images[key], validate=True) for _, key in template.assembly]


def linked_invoke(cluster, plan, feeds):
    from collections import Counter

    (launch,) = cluster.replicas[0].program.stages
    runtime = launch.runtime
    device = runtime.sys
    if runtime.started:
        device.restart()
        runtime.started = False
    device.observe_link_receives()
    out = cluster.invoke_replica(0, feeds)
    per_chip = tuple(device.cycles(c) for c in range(runtime.K))
    receives = tuple((c, t, p) for c in range(runtime.K) for t, p in device.drain_link_receives(c))
    if (
        min(per_chip) <= 0
        or out.cycles < plan["schedule"]
        or Counter(receives) != Counter(map(tuple, plan["receives"]))
    ):
        raise RuntimeError("incomplete linked launch")
    return Execution(out.outputs, out.cycles, per_chip, receives)


class Compatibility:
    def __init__(self, record, config):
        self.record = record
        self.tmp = TemporaryDirectory()
        try:
            root = Path(self.tmp.name).resolve()
            for name, data in record["files"].items():
                path = _file(root, name)
                path.parent.mkdir(exist_ok=True, parents=True)
                with path.open("xb") as f:
                    f.write(b64decode(data, validate=True))
            manifest = DeploymentManifest.read(_file(root, record["manifest"]))
            if record["route"] in ("kernel", "linked") and (
                manifest.data["execution_kind"] != "tensor" or len(manifest.data["stages"]) != 1
            ):
                raise ValueError("kernel requires a single tensor stage")
            weights = {
                name: np.frombuffer(b64decode(v["data"], validate=True), v["dtype"]).reshape(
                    v["shape"]
                )
                for name, v in record["weights"].items()
            }
            self.cluster = Embedded(record["objects"]).load(
                admission(manifest, config), weights.__getitem__
            )
        except BaseException:
            self.tmp.cleanup()
            raise

    def invoke(self, inputs):
        feeds = {s["name"]: inputs[s["name"]].reshape(s["shape"]) for s in self.record["inputs"]}
        if self.record["route"] == "linked":
            return linked_invoke(self.cluster, self.record["plan"], feeds)
        result = self.cluster.invoke_replica(0, feeds)
        return Execution(result.outputs, result.cycles, (), ())

    def close(self):
        try:
            self.cluster.close()
        finally:
            self.tmp.cleanup()
