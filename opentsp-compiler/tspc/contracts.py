"""Versioned, compiler-independent deployment types."""

import json
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
from pathlib import Path


def _reconstruct_compilation_error(verdict, phase, reason, evidence):
    return CompilationError(verdict, phase, reason, **evidence)


class CompilationError(ValueError):
    def __init__(self, verdict, phase, reason, **evidence):
        self.verdict, self.phase, self.reason, self.evidence = verdict, phase, reason, evidence
        super().__init__(f"{phase}: {verdict}: {reason}")

    def __reduce__(self):
        return (_reconstruct_compilation_error, (self.verdict, self.phase, self.reason, self.evidence))


def config_dict(value):
    """Serialize a dataclass config, omitting unset optional native resource ceilings for legacy digest parity."""
    data = asdict(value)
    for opt_key in ("image_limit", "sram_words"):
        if opt_key in data and data[opt_key] is None:
            del data[opt_key]
    return data


def canonical(value):
    """Finite control values only. Tensor data is represented by raw byte digests."""
    return json.dumps(
        value,
        default=lambda x: config_dict(x) if is_dataclass(x) else vars(x),
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


def build_seal(record):
    """Digest of what one build produced together: source, tools, assembly, objects, schedule and port homes.

    It shows that the parts belong to one build. It is not a signature: a caller that needs authenticity has to
    compare the deployment identity with one that it trusts.
    """
    prov = {k: v for k, v in record["provenance"].items() if k != "build"}
    kept = (
        "route", "source", "semantics", "config", "plan", "machine", "cycles", "inputs", "outputs", "layout", "binding",
        "assembly", "object_digests", "port_binding", "native_manifest", "vector_abi", "system", "weight_digests",
    )
    data = {k: record.get(k) for k in kept}
    for opt_key in ("defaults", "input_aliases", "state_aliases"):
        if opt_key in record:
            data[opt_key] = record[opt_key]
    return digest([prov, data])


NATIVE = "native-ir0-ir4"


def departure(config, pipeline):
    """Why automatic routing did not use the native pipeline, or None if it did or was not asked to choose."""
    if config.route != "auto" or pipeline == NATIVE:
        return None
    if config.policy == "host-transfer":
        return "policy host-transfer runs on the graph executor, which moves intermediate data through the host"
    if config.scratch_slots is not None:
        return "scratch_slots configures the reference allocator, which the native pipeline does not have"
    if config.state:  # earlier versions, whose bundles still load
        return "state pairs are bound by the typed vector builder"
    return "the module needs an adapter that the native importer does not have"


def decode(payload):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate record field")
        return dict(items)

    value = json.loads(payload, object_pairs_hook=unique)
    if canonical(value) != payload:
        raise ValueError("noncanonical record")
    return value


def positive(n):
    return type(n) is int and n > 0


@dataclass(frozen=True)
class DeploymentConfig:
    profile: str = "mini"
    ranks: int = 1
    # Owners are logical ranks indexed by source operation, never by result.
    owners: tuple[int, ...] = ()
    # Rank to physical chip in the requested contiguous ISS system.
    binding: tuple[int, ...] = ()
    stages: int = 1
    search_limit: int = 64
    objective: str = "first-feasible"
    scratch_slots: int | None = None
    policy: str = "device-resident"
    route: str = "auto"
    max_vectors: int = 100000
    max_states: int = 100000
    state: tuple[tuple[str, str], ...] = ()
    # Compile an optimized form too and publish the one with fewer cycles.
    optimize: bool = False
    # Explicitly opt into the approximate split-F16 lowering for constant F32 contractions.
    approximate_f32_matmul: bool = False
    # Row ordering policy for torch.unique(dim=...): "pytorch_cpu" matches PyTorch CPU (GCC 13 libstdc++),
    # while "legacy_rank" selects the deterministic rank-by-count-of-smaller-rows order.
    unique_dim_order: str = "pytorch_cpu"
    # Optional stricter native per-image op count and Bank-1 SRAM word ceilings (omitted when None).
    image_limit: int | None = None
    sram_words: int | None = None

    def __post_init__(self):
        if type(self.optimize) is not bool:
            raise ValueError("optimize must be a bool")
        if type(self.approximate_f32_matmul) is not bool:
            raise ValueError("approximate_f32_matmul must be a bool")
        if type(self.unique_dim_order) is not str or self.unique_dim_order not in ("pytorch_cpu", "legacy_rank"):
            raise ValueError("unknown unique_dim_order")
        for cap_name in ("image_limit", "sram_words"):
            cap_val = getattr(self, cap_name)
            if cap_val is not None and (type(cap_val) is not int or cap_val <= 0 or cap_val > 0x7FFFFFFF):
                raise ValueError(f"{cap_name} must be a positive 32-bit integer")
        if self.optimize and self.owners:
            raise ValueError("owners refer to source operations, which the optimizer replaces")
        for name in ("ranks", "stages", "search_limit", "max_vectors", "max_states"):
            if not positive(getattr(self, name)):
                raise ValueError(f"{name} must be a positive integer")
        if type(self.profile) is not str or not self.profile:
            raise ValueError("invalid profile")
        if self.objective not in ("first-feasible", "cycles"):
            raise ValueError("unknown objective")
        if self.route not in ("auto", "reference", "static", "kernel", "linked", "compatibility"):
            raise ValueError("unknown compilation route")
        if self.policy not in ("device-resident", "host-checkpoint", "host-transfer"):
            raise ValueError("unknown residency policy")
        if self.ranks > 512:
            raise ValueError("allocation exceeds the native limit")
        if self.stages > self.ranks:
            raise ValueError("stage count exceeds ranks")
        for group in (self.owners, self.binding):
            if type(group) is not tuple or any(
                type(i) is not int or not 0 <= i < self.ranks for i in group
            ):
                raise ValueError("invalid rank")
        if self.binding and sorted(self.binding) != list(range(self.ranks)):
            raise ValueError("binding must be a permutation")
        if self.scratch_slots is not None and not (
            positive(self.scratch_slots) and self.scratch_slots <= 4
        ):
            raise ValueError("explicit reference slots must be in [1,4]")
        if self.scratch_slots is not None and self.route not in ("reference", "auto"):
            raise ValueError("explicit slots require reference compilation")
        if type(self.state) is not tuple or any(
            type(pair) is not tuple
            or len(pair) != 2
            or any(type(k) is not str or not k for k in pair)
            for pair in self.state
        ):
            raise ValueError("invalid state mapping")
        if self.state and (
            self.policy not in ("host-checkpoint", "device-resident")
            or any(len(set(col)) != len(col) for col in zip(*self.state))
        ):
            raise ValueError("state requires one-to-one checkpoint ports")


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class Operation:
    kind: str
    operands: tuple[str, ...]
    results: tuple[str, ...]
    attrs: tuple
    origin: int


@dataclass(frozen=True)
class SemanticProgram:
    revision: str
    opset: int
    inputs: tuple[Tensor, ...]
    outputs: tuple[Tensor, ...]
    values: tuple[Tensor, ...]
    nodes: tuple[Operation, ...]
    weights: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class DistributedPlan:
    source: str
    config: str
    owners: tuple[int, ...]
    # One entry per crossing use. Preserve duplicate operands.
    transfers: tuple[tuple[int, int, int, int, str], ...]
    stage: tuple[int, ...]
    operand_ranks: tuple[tuple[int, ...], ...]
    result_ranks: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class CompiledDeployment:
    path: Path
    identity: str
    source: str
    plan: str
    cycles: int | None
    route: str
    verdict: str = "Emitted"
    # Which compiler produced it, and why automatic routing left the native one.
    pipeline: str | None = None
    departure: str | None = None


@dataclass(frozen=True)
class RuntimeCapabilities:
    deployment: str
    allocation: str
    epoch: str
    profile: str
    binding: tuple[int, ...]
    policy: str
    features: tuple[str, ...]
    max_inflight: int = 1
    version: int = 2
