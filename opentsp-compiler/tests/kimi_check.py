"""Compare the Kimi-Linear step function against an external reference implementation.

Checks opentsp_models.kimi_linear token by token against models/kimi_linear/reference.py
on the tiny random config (KDA, NoPE MLA, latent MoE with shared experts, attention
residuals, SiTU). Pass --reference-root or set OPENTSP_REFERENCE_ROOT to supply the
external reference root containing models/kimi_linear/{check_hf,reference,state}.py
and executor/contract.py. The --executor-root flag is kept as a compatibility alias
for --reference-root.

usage: kimi_check.py --hf-dir <Kimi-K3-dir> [--reference-root <ref-root>] [--tokens ...]
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def _verify_module_origin(mod, mod_name: str, ref_root: Path) -> None:
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        raise RuntimeError(
            f"reference module {mod_name} has no file origin under OPENTSP_REFERENCE_ROOT ({ref_root})"
        )
    resolved = Path(mod_file).resolve()
    if "opentsp_models" in resolved.parts or not resolved.is_relative_to(ref_root):
        raise RuntimeError(
            f"reference module {mod_name} resolved outside OPENTSP_REFERENCE_ROOT ({ref_root}): {resolved}"
        )


def _load_kimi_reference(reference_root=None, executor_root=None):
    ref_arg = str(reference_root).strip() if reference_root else ""
    alias_arg = str(executor_root).strip() if executor_root else ""
    if ref_arg and alias_arg and Path(ref_arg).resolve() != Path(alias_arg).resolve():
        raise ValueError(
            "conflicting --reference-root and --executor-root values"
        )
    raw = ref_arg or alias_arg or os.environ.get("OPENTSP_REFERENCE_ROOT", "").strip()
    if not raw:
        raise FileNotFoundError(
            "missing Kimi-Linear reference directory: pass --reference-root or set OPENTSP_REFERENCE_ROOT"
        )
    ref_root = Path(raw).resolve()
    if not ref_root.is_dir():
        raise FileNotFoundError(
            f"missing Kimi-Linear reference root directory: {ref_root}"
        )
    required = [
        ref_root / "executor" / "contract.py",
        *(ref_root / "models" / "kimi_linear" / name for name in ("check_hf.py", "reference.py", "state.py")),
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing Kimi-Linear reference files under OPENTSP_REFERENCE_ROOT: " + ", ".join(missing)
        )
    module_names = (
        "executor.contract",
        "models.kimi_linear.check_hf",
        "models.kimi_linear.reference",
        "models.kimi_linear.state",
    )
    for mod_name in module_names:
        existing = sys.modules.get(mod_name)
        if existing is not None:
            _verify_module_origin(existing, mod_name, ref_root)
    saved_path = list(sys.path)
    try:
        sys.path.insert(0, str(ref_root))
        loaded = {}
        for mod_name in module_names:
            mod = importlib.import_module(mod_name)
            _verify_module_origin(mod, mod_name, ref_root)
            loaded[mod_name] = mod
    finally:
        sys.path[:] = saved_path
    check_hf = loaded["models.kimi_linear.check_hf"]
    return (
        check_hf.TINY,
        check_hf.import_provider,
        loaded["models.kimi_linear.reference"].Reference,
        loaded["models.kimi_linear.state"].SeqState,
    )


def tiny_weights(hf_dir, tiny_cfg, import_provider, torch):
    cfgm, mdl = import_provider(hf_dir)
    torch.manual_seed(0)
    model = mdl.KimiLinearForCausalLM(cfgm.KimiLinearConfig(**tiny_cfg))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("A_log"):
                p.copy_(torch.log(torch.empty_like(p).uniform_(1, 16)))
            elif n.endswith("dt_bias") or n.endswith("e_score_correction_bias"):
                p.normal_(0, 0.3)
            elif "norm" in n:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.normal_(0, 0.08)
            if p.dim() == 2 and "conv" not in n:
                p.copy_(p.half().float())  # f16-representable (the step function stores f16)
    return {k[len("model."):] if k.startswith("model.") else k: v.float() for k, v in model.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--reference-root", default="")
    ap.add_argument("--executor-root", default="", help="compatibility alias for --reference-root")
    ap.add_argument("--tokens", default="5,17,42,99,3,200,7,11,13,19,23,29")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    TINY, import_provider, Reference, SeqState = _load_kimi_reference(a.reference_root, a.executor_root)
    import torch
    from opentsp_models import kimi_linear as K

    s = K.Spec.from_config(TINY)
    sd = tiny_weights(a.hf_dir, TINY, import_provider, torch)
    W = K.weights_from(lambda n: sd[n], s)
    toks = [int(t) for t in a.tokens.split(",")]

    class G:
        @staticmethod
        def get(n):
            return sd[n]

    ref = Reference(s, G(), "cpu", torch.float32)
    st = SeqState(s, "cpu", torch.float32)
    with torch.no_grad():
        ref_logits = torch.cat([ref.forward(torch.tensor([t]), st) for t in toks])
    R, P, S, SS = 1, 4, 64, 2
    specs = K.arg_specs(s, R, P, S, SS)
    rep = {}
    for f16 in (False, True):
        step = K.Step(s, R, P, S, SS, f16=f16)
        state = {
            n: torch.zeros(sh, dtype=torch.float32 if dt == "f32" else torch.float16)
            for n, sh, dt, role in specs
            if role == "state"
        }
        diffs, agree = [], 0
        for p_, t in enumerate(toks):
            rt = {
                "x": sd["embed_tokens.weight"][t].float()[None],
                "pos": torch.tensor([p_], dtype=torch.int32),
                "slots": torch.tensor([p_], dtype=torch.int32),
                "tables": torch.arange(P, dtype=torch.int32)[None],
                "lens": torch.tensor([p_ + 1], dtype=torch.int32),
                "sslots": torch.tensor([1], dtype=torch.int32),
            }
            args = [rt[n] if role == "runtime" else state[n] if role == "state" else W[n] for n, sh, dt, role in specs]
            with torch.no_grad():
                outs = step(*args)
            for n, v in zip([n for n, _, _, role in specs if role == "state"], outs[1:]):
                state[n] = v
            lg = outs[0][0]
            diffs.append(float((lg - ref_logits[p_]).abs().max()))
            agree += int(lg.argmax()) == int(ref_logits[p_].argmax())
        rep["f16" if f16 else "f32"] = {
            "max_logit_diff": max(diffs),
            "per_step": [round(d, 6) for d in diffs],
            "greedy_agree": agree,
            "of": len(toks),
        }
    print(json.dumps(rep, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
