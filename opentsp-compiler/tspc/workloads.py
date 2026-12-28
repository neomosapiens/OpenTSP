"""Workload injection boundary for static chain placement search.

Importing this module or tspc.search does not import torch, and neither of them knows a model. A model enters as a
WorkloadProvider. ChainWorkload is a provider for everything that can describe itself as a ModelSource: it reads the
sizes, the expert tensors and the paged state of a layer from the layer's own program arguments.
This is not an arbitrary-DAG partitioning interface.
"""
from dataclasses import dataclass
from functools import cached_property
import math
import re
import threading
from typing import Protocol

from tspc import machine

HEAD_CANDIDATES = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64)


class WorkloadProvider(Protocol):
    """Model-independent inputs consumed by solve_dp and cost probes.

    arch_sig must change whenever graph semantics, weight layout, or shape policy
    changes so disk cost caches cannot alias different workloads. Generated L0
    texts must agree with the declared handoff widths and layer ordering.
    """
    model_dir: str
    arch_sig: str
    layers: int
    layer_types: list[str]
    unique_types: list[str]
    handoff_width: int
    head_handoff_width: int
    is_moe_model: bool
    experts: int
    vocab: int

    def valid_layer_configs(self, layer_type, tp_max=8, ep_max=1, max_chips=4096,
                            parallel="auto", profile="ref", weight_banks=2, safety=1.05,
                            cp_max=1, dp_max=1, rows=1, slots=256, cp_min=1): ...
    def valid_head_chips(self, max_chips, vlanes, parallel="auto", tp_max=8): ...
    def get_layer_l0(self, layer_type, n_layers, rows, pages, slots, state_slots): ...
    def get_head_l0(self, rows, vocab_argmax=False): ...
    def make_full_l0(self, rows, pages, slots, state_slots, vocab_argmax=False): ...
    def make_stage_l0(self, first_layer, end_layer, rows, pages, slots, state_slots,
                      include_head=False, vocab_argmax=False): ...


@dataclass(frozen=True)
class Split:
    """A dimension of `units` that a tensor-parallel degree cuts. A degree above `units` is legal if it is a multiple
    of them and either copies share a unit (`shared`, as key and value heads do), or the units themselves can be cut,
    because the degree divides `width`, the size of all units together."""
    units: int
    width: int | None = None
    shared: bool = False

    def allows(self, degree):
        if self.units % degree == 0:
            return True
        return degree % self.units == 0 and (self.shared or self.width is not None and self.width % degree == 0)


class ModelSource(Protocol):
    """What a model declares to be planned as a chain of layers.

    A step is a torch module with `specs`, the list of (name, shape, dtype, role) of its arguments. The weights of layer
    i are called l<i>_<name>. `signature` identifies the semantics: it changes with everything that changes a program.
    """
    signature: str
    layer_types: list[str]
    handoff_width: int
    head_handoff_width: int
    vocab: int
    experts: int
    expert_weights: frozenset          # names of the weights whose first dimension is the expert
    replicated_weights: frozenset      # names of the matrices that every chip of a stage holds whole

    def splits(self, layer_type) -> tuple[Split, ...]: ...
    def layer_step(self, layer_type, n_layers, rows, pages, slots, state_slots): ...
    def head_step(self, rows, vocab_argmax): ...
    def stage_step(self, first_layer, end_layer, rows, pages, slots, state_slots, include_head, vocab_argmax): ...
    def repeats_layer(self, first_layer, end_layer) -> bool: ...   # the stage without a head equals a layer_step


_BYTES = {"f16": 2, "bf16": 2, "i8": 1, "f8E4M3FN": 1}


class ChainWorkload:
    """The WorkloadProvider of a ModelSource."""
    page_size = 16

    def __init__(self, source, label="custom", weight_dtype="f16"):
        self.source, self.model_dir, self.weight_dtype = source, label, weight_dtype
        self.layer_types = list(source.layer_types)
        self.layers = len(self.layer_types)
        self.unique_types = list(dict.fromkeys(self.layer_types))
        self.handoff_width, self.head_handoff_width = source.handoff_width, source.head_handoff_width
        self.vocab, self.experts = source.vocab, source.experts
        self.arch_sig = source.signature + (f"|wdt={weight_dtype}" if weight_dtype != "f16" else "")
        self._fx_lock = threading.Lock()
        self._l0_cache = {}
        self._facts = {}

    @cached_property
    def is_moe_model(self):
        return any(self.layer_has_moe(layer_type) for layer_type in self.unique_types)

    def _specs(self, specs):
        """Promote 2D/3D weight matrices from f16 to OpenTSP native f8E4M3FN if the workload is stored in it."""
        if self.weight_dtype != "fp8":
            return specs
        from tspc import fx
        return fx.fp8_specs(specs)

    def _layer(self, layer_type):
        """(sizes of the matrices of one layer, whether the layer has paged state), read from its arguments."""
        if layer_type not in self._facts:
            slots, state_slots = 4 * self.page_size, 1
            matrices, paged = [], False
            for name, shape, dtype, role in self._specs(
                    self.source.layer_step(layer_type, 1, 1, slots // self.page_size, slots, state_slots).specs):
                if role == "state":
                    paged |= shape[0] != state_slots
                elif role == "weight" and len(shape) >= 2 and dtype in _BYTES:
                    matrices.append((re.sub(r"^l\d+_", "", name), shape, _BYTES[dtype]))
            self._facts[layer_type] = matrices, paged
        return self._facts[layer_type]

    def layer_has_moe(self, layer_type):
        return self.experts > 0 and any(name in self.source.expert_weights for name, *_ in self._layer(layer_type)[0])

    def layer_weight_bytes(self, layer_type, ep, tp):
        """A lower bound of the bytes that one chip holds for the matrices of a layer."""
        total = 0
        for name, shape, size in self._layer(layer_type)[0]:
            if name in self.source.expert_weights:
                total += size * (shape[0] // ep) * (math.prod(shape[1:]) // tp)
            else:
                total += size * math.prod(shape) // (1 if name in self.source.replicated_weights else tp)
        return total

    def valid_layer_tps(self, layer_type, tp_max=8, parallel="auto"):
        if parallel in ("pp", "ep"):
            return [1]
        splits = self.source.splits(layer_type)
        return [1 << k for k in range(8) if k == 0 or (1 << k) <= tp_max and all(s.allows(1 << k) for s in splits)]

    def valid_layer_configs(self, layer_type, tp_max=8, ep_max=1, max_chips=4096, parallel="auto",
                            profile="ref", weight_banks=2, safety=1.05,
                            cp_max=1, dp_max=1, rows=1, slots=256, cp_min=1):
        """Enumerate valid (ep, tp, cp, dp, template) tuples within max_chips and SRAM weight lower bound."""
        del weight_banks, slots
        mcfg = machine.load(profile)
        chip_sram_bytes = 2 * mcfg.slices_per_hemisphere * mcfg.raw["words"] * mcfg.vlanes
        c_min = cp_min if self._layer(layer_type)[1] else 1       # only paged state is cut along the context
        c_max = max(c_min, cp_max)
        if parallel == "pp" and c_max == 1 and dp_max <= 1:
            return [(1, 1, 1, 1, "")]

        ptoks = set(parallel.split("+")) if parallel != "auto" else {"auto"}
        if parallel in ("pp", "ep", "cp", "dp", "dp-attn"):
            tp_cands = [1]
        else:
            tp_cands = self.valid_layer_tps(layer_type, tp_max=tp_max, parallel=parallel)

        if (
            not self.layer_has_moe(layer_type)
            or parallel in ("pp", "tp+pp", "tp+pp+dp", "moe-tp", "cp", "dp")
            or ep_max <= 1
        ):
            ep_cands = [1]
        else:
            E = self.experts
            cap = min(ep_max, max_chips, E)
            ep_cands = [e for e in range(1, cap + 1) if E % e == 0]

        cp_cands = [1 << k for k in range(8) if c_min <= (1 << k) <= min(c_max, max_chips)]
        if not cp_cands:
            raise ValueError(f"no valid cp in [{c_min}, {c_max}] within max_chips={max_chips}")

        dp_cands = [1]
        if dp_max > 1 and rows > 1 and (parallel == "auto" or "dp" in parallel or "dp-attn" in parallel):
            for d in range(2, min(dp_max, rows, max_chips) + 1):
                if rows % d == 0 and (d & (d - 1)) == 0:
                    dp_cands.append(d)

        allow_dp_attn = (parallel == "auto") or ("dp-attn" in parallel)
        allow_pure_dp = (parallel == "auto") or ("dp" in ptoks) or ("dp+cp" == parallel)

        eff_safety = min(safety, 0.72) if (self.is_moe_model and self.experts >= 128) else safety
        w_slices = min(2 * mcfg.slices_per_hemisphere, 2 * max(1, mcfg.slices_per_hemisphere // 16) * 16)
        w_words = (mcfg.raw["words"] * 7) // 8
        moe_cap_bytes = w_slices * w_words * mcfg.vlanes
        limit_bytes = (
            min(eff_safety * chip_sram_bytes, 0.98 * moe_cap_bytes)
            if (self.is_moe_model and self.experts >= 128)
            else eff_safety * chip_sram_bytes
        )
        skip_cutter_moe = (
            self.is_moe_model and self.experts >= 128 and parallel != "pp"
            and self.layer_weight_bytes(layer_type, 1, 1) > chip_sram_bytes
        )
        out = []
        for dp in dp_cands:
            if dp > 1 and not (allow_dp_attn or allow_pure_dp):
                continue
            for cp in cp_cands:
                for ep in ep_cands:
                    for tp in tp_cands:
                        if tp > 8 and tp % 8 != 0:
                            continue
                        if dp * ep * cp * tp > max_chips:
                            continue
                        if dp == 1:
                            if (ep, tp) == (1, 1) and skip_cutter_moe:
                                continue
                            if (ep, tp) != (1, 1) and self.is_moe_model and self.layer_weight_bytes(layer_type, ep, tp) > limit_bytes:
                                continue
                            out.append((ep, tp, cp, 1, ""))
                        else:
                            if self.layer_has_moe(layer_type) and allow_dp_attn and self.experts % (dp * ep) == 0:
                                if not self.is_moe_model or self.layer_weight_bytes(layer_type, dp * ep, tp) <= limit_bytes:
                                    out.append((ep, tp, cp, dp, "dp_attn"))
                            if allow_pure_dp or not self.layer_has_moe(layer_type):
                                if not self.is_moe_model or ((ep == 1 and tp == 1 and not skip_cutter_moe) or self.layer_weight_bytes(layer_type, ep, tp) <= limit_bytes):
                                    out.append((ep, tp, cp, dp, ""))
        out.sort(key=lambda t: (t[0] * t[1] * t[2] * t[3], t[3], t[2], t[1], t[0], 0 if t[4] == "" else 1))
        return out

    def valid_head_chips(self, max_chips, vlanes, parallel="auto", tp_max=8):
        if parallel == "pp":
            return [0]  # 0 = cutter mode across as many PP chips as needed
        out = []
        cands = sorted(set(HEAD_CANDIDATES) | {c for c in range(1, min(max_chips, tp_max) + 1) if (c & (c - 1)) == 0})
        for ph in cands:
            if ph > max_chips:
                continue
            if ph == 1:
                out.append(ph)
                continue
            chunks = (self.vocab + vlanes - 1) // vlanes
            if (self.vocab % ph == 0 and (self.vocab // ph) % vlanes == 0) or chunks >= ph or self.vocab % ph == 0:
                out.append(ph)
        if not out:
            out.append(1)
        if 0 not in out:
            out.append(0)
        return out

    def _emit_l0(self, step, name):
        from tspc import fx
        specs = self._specs(step.specs)
        return fx.module(step, specs, fx.dummy_args(specs), name=name, page_size=self.page_size)

    def _cached(self, key, make):
        with self._fx_lock:
            if key not in self._l0_cache:
                self._l0_cache[key] = make()
            return self._l0_cache[key]

    def make_layer_l0(self, layer_type, n_layers, rows, pages, slots, state_slots):
        return self._emit_l0(self.source.layer_step(layer_type, n_layers, rows, pages, slots, state_slots),
                             f"layer_{layer_type}_{n_layers}")

    def make_head_l0(self, rows, vocab_argmax=False):
        return self._emit_l0(self.source.head_step(rows, vocab_argmax), "head_only")

    def get_layer_l0(self, layer_type, n_layers, rows, pages, slots, state_slots):
        shape = (layer_type, n_layers, rows, pages, slots, state_slots)
        return self._cached(("layer", *shape), lambda: self.make_layer_l0(*shape))

    def get_head_l0(self, rows, vocab_argmax=False):
        return self._cached(("head", rows, vocab_argmax), lambda: self.make_head_l0(rows, vocab_argmax=vocab_argmax))

    def make_full_l0(self, rows, pages, slots, state_slots, vocab_argmax=False):
        return self._emit_l0(self.source.stage_step(0, self.layers, rows, pages, slots, state_slots, True, vocab_argmax),
                             "full_model")

    def make_stage_l0(self, first_layer, end_layer, rows, pages, slots, state_slots,
                      include_head=False, vocab_argmax=False):
        """The program of the layers [first_layer, end_layer), with the head if it is included."""
        if not 0 <= first_layer <= end_layer <= self.layers or (first_layer == end_layer and not include_head):
            raise ValueError(f"invalid stage layer interval [{first_layer}, {end_layer})")
        if first_layer == end_layer:
            return self.get_head_l0(rows, vocab_argmax=vocab_argmax)
        if include_head and (first_layer, end_layer) == (0, self.layers):
            return self.make_full_l0(rows, pages, slots, state_slots, vocab_argmax=vocab_argmax)
        if not include_head and self.source.repeats_layer(first_layer, end_layer):
            return self.get_layer_l0(self.layer_types[first_layer], end_layer - first_layer, rows, pages, slots, state_slots)
        return self._emit_l0(self.source.stage_step(first_layer, end_layer, rows, pages, slots, state_slots,
                                                    include_head, vocab_argmax), "stage")
