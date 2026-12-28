"""The built-in models as workloads of the placement planner."""
import inspect
import json
import os

import torch

from opentsp_models.matrix import QuantizedSource
from opentsp_models.sources import SOURCES
from tspc import fx, ops
from tspc.quantization import QuantizationSpec
from tspc.workloads import ChainWorkload


def make_moe_ffn_l0(rows, hidden, experts, moe_inter, topk=2, act="silu", pre_scale=True, weight_dtype="f16"):
    """Build a standalone single-MoE-FFN L0 MLIR module for micro-probing / testing."""
    class _MoeStep(torch.nn.Module):
        def forward(self, x, router, bias, w13, w2):
            logits = torch.nn.functional.linear(x.half().float(), router.float())
            scores = 1.0 / (1.0 + torch.exp(-logits))
            mask = ops.topk_mask(scores + bias[None, :], topk)
            wts = scores * mask
            return ops.moe_ffn(x, wts, w13, w2, act=act, act_p0=0.0, act_p1=0.0,
                               pre_scale=pre_scale, round_f16=True)

    specs = [
        ("x", [rows, hidden], "f32", "runtime"),
        ("router", [experts, hidden], "f16", "weight"),
        ("bias", [experts], "f32", "weight"),
        ("w13", [experts, 2 * moe_inter, hidden], "f16", "weight"),
        ("w2", [experts, hidden, moe_inter], "f16", "weight"),
    ]
    if weight_dtype == "fp8":
        specs = fx.fp8_specs(specs)
    return fx.module(_MoeStep(), specs, fx.dummy_args(specs), name="moe_ffn_only")


def _source_class(config):
    """The source for a configuration: by its `model_type`, or else by the fields that only one model has."""
    text = config.get("text_config", config)
    types = {config.get("model_type"), text.get("model_type")}
    for source in SOURCES:
        if types.intersection(source.model_types):
            return source
    for source in SOURCES:
        if source.describes(text):
            return source
    return SOURCES[0]                                 # opentsp_models.spec.from_hf refuses what it does not know


class ModelLayers(ChainWorkload):
    """A built-in model as a chain workload, from a model directory or from a configuration object."""

    def __init__(self, model_dir, layers=0, experts=None, weight_dtype="f16", **options):
        config = None
        for path in (("inference", "config.json"), ("config.json",)):
            if os.path.isfile(os.path.join(model_dir, *path)):
                with open(os.path.join(model_dir, *path)) as file:
                    config = json.load(file)
                if (source := _source_class(config)) is not SOURCES[0]:
                    break
        if config is None:
            raise FileNotFoundError(f"no config.json in {model_dir}")
        self._open(lambda **kept: source.load(model_dir, config, layers=layers or 0, experts=experts, **kept), source,
                   model_dir, weight_dtype, options)
        self.model_type = config.get("model_type", source.family)

    @classmethod
    def from_spec(cls, model_family, spec, label="custom", weight_dtype="f16", **options):
        """A workload from an in-memory configuration of the model `model_family`."""
        source = {s.family: s for s in SOURCES}[model_family]
        obj = cls.__new__(cls)
        obj._open(lambda **kept: source(spec, **kept), source, label, weight_dtype, options)
        obj.model_type = model_family
        return obj

    def _open(self, make, source, label, weight_dtype, options):
        quantization = options.get("quantization")
        if quantization is not None:
            if not isinstance(quantization, QuantizationSpec):
                raise ValueError("quantized model provider requires a validated descriptor")
            if weight_dtype not in ("f16", "w4a8"):
                raise ValueError("quantization conflicts with weight_dtype")
            weight_dtype = "w4a8"
        elif weight_dtype == "w4a8":
            raise ValueError("w4a8 requires an explicit quantization descriptor")
        defaults = dict(quantization=None, input_mode="hidden_states", context_bound=None, precision_exceptions=None)
        options = {name: value for name, value in options.items() if name not in defaults or value != defaults[name]}
        wrap = {}
        if "quantization" not in inspect.signature(source.__init__).parameters and "quantization" in options:
            wrap = {name: options.pop(name) for name in ("quantization", "precision_exceptions") if name in options}
        accepted = {name for method in (source.__init__, source.load) for name in inspect.signature(method).parameters}
        unknown = sorted(set(options) - accepted)
        if unknown:
            raise ValueError(f"the model source {source.family} does not support {', '.join(unknown)}")
        model = make(**options)
        super().__init__(QuantizedSource(model, **wrap) if wrap else model, label, weight_dtype)

    # The planner does not need these. They describe the model to its users.
    model_family = property(lambda self: self.source.family)
    cfg = property(lambda self: self.source.config)
    hidden = property(lambda self: self.source.hidden)
    moe_inter = property(lambda self: self.source.moe_inter)
    moe_hidden = property(lambda self: self.source.moe_hidden)
    input_mode = property(lambda self: self.source.input_mode)
    context_bound = property(lambda self: self.source.context_bound)
    quantization = property(lambda self: self.source.quantization)
    precision_exceptions = property(lambda self: self.source.precision_exceptions)
