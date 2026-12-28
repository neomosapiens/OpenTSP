"""Step functions of published model families in PyTorch, and their descriptions for the placement planner.

These are inputs of the compiler, not parts of it: they use the public interface of `tspc`, and `tspc` never imports
them. Any other package can describe a model in the same way (tspc.workloads.ModelSource).
"""


def __getattr__(name):
    if name in ("ModelLayers", "make_moe_ffn_l0"):
        from opentsp_models import layers
        return getattr(layers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
