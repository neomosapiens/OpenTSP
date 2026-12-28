"""Independent campaign receipt verifier, eager PyTorch oracles, and mutation controls.

Pure stdlib + numpy at module import time; heavy ML dependencies (`torch`,
`safetensors`) are loaded lazily inside reference oracle helpers so compiler and
runtime core isolation remain intact.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import glob
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import MappingProxyType, SimpleNamespace as NS
from typing import TYPE_CHECKING
import zipfile

if TYPE_CHECKING:
    import torch

import numpy as np

SRC = Path(__file__).resolve().parents[1]
TESTS = SRC / "tests"
VOCAB_SIZE_PP16 = 248320

FROZEN_STATE_POLICY_NAME = "2026-12-qwen35-state-fidelity-policy.json"
FROZEN_STATE_POLICY_BYTES = 1432
FROZEN_STATE_POLICY_SHA256 = "1c57c293e8d77ad906c62f85a747fc6b3241cc1e2da13a30580d92d5aa59f4a7"

# The frozen independent reference (reference-v3-reporting-2a3472d) and its immutable state fidelity policy.
# Raw observations count only against all three pinned artifacts.
FROZEN_REFERENCE_SHA256 = MappingProxyType({
    "quality.json": "88667a2c7328c5ac0bb7378bae14c130ce0288f864c096d6fd4e595b755ae762",
    "quantized.npz": "462f0b116212ecf5d401e0d443e9da496266b5067006e66d852f74f7f8b5a308",
    FROZEN_STATE_POLICY_NAME: FROZEN_STATE_POLICY_SHA256,
})

_EXPECTED_STATES = sorted(
    f"l{i}_{s}"
    for i in range(24)
    for s in (("kpool", "vpool") if i % 4 == 3 else ("conv", "rec"))
)

_EXPECTED_RESERVED_RANGES = sorted(
    [
        *(
            f"l{i}_{s}_padding"
            for i in range(24)
            if i % 4 != 3
            for s in ("conv", "rec")
        ),
        *(
            f"l{i}_{s}_{suffix}"
            for i in range(24)
            if i % 4 == 3
            for s in ("kpool", "vpool")
            for suffix in ("future_usable", "reserved_0", "reserved_48")
        ),
    ]
)


def _ensure_import_paths(src_root: Path | None = None, tests_root: Path | None = None):
    for p in (src_root or SRC, tests_root or TESTS):
        if p is not None and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _no_duplicate_json_pairs(pairs, context: str):
    obj = {}
    for key, value in pairs:
        _check(key not in obj, f"{context} contains duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _loads_json_strict(raw: bytes | str, context: str):
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text, object_pairs_hook=lambda pairs: _no_duplicate_json_pairs(pairs, context))


def _read_and_hash_json(path: Path, context: str) -> tuple[object, str]:
    raw = path.read_bytes()
    return _loads_json_strict(raw, context), sha256(raw).hexdigest()


def _read_json(path: Path):
    return _loads_json_strict(path.read_bytes(), path.name)


def _strict_finite_real(value, *, context: str) -> float:
    _check(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating)),
        f"{context} must be a finite real number, got {type(value).__name__}: {value!r}",
    )
    out = float(value)
    _check(math.isfinite(out), f"{context} must be finite, got {value!r}")
    return out


def _file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _load_npz_strict(path: Path, *, label: str) -> dict[str, np.ndarray]:
    """Load an NPZ archive after verifying a strict 1-to-1 physical-to-logical .npy member census."""
    arrays: dict[str, np.ndarray] = {}
    seen_physical: set[str] = set()
    with zipfile.ZipFile(path, "r") as archive:
        infos = archive.infolist()
        _check(len(infos) > 0, f"{label} archive is empty")
        for info in infos:
            member_name = info.filename
            _check(not info.is_dir(), f"{label} archive contains directory member: {member_name!r}")
            _check(
                member_name not in seen_physical,
                f"{label} archive contains duplicate physical member: {member_name!r}",
            )
            seen_physical.add(member_name)
            _check(
                member_name.endswith(".npy")
                and "/" not in member_name
                and "\\" not in member_name
                and len(member_name) > 4,
                f"{label} archive contains invalid member name: {member_name!r}",
            )
            logical_name = member_name[:-4]
            _check(
                logical_name not in arrays,
                f"{label} archive contains duplicate logical array name: {logical_name!r}",
            )
            raw_member = archive.read(info)
            buf = io.BytesIO(raw_member)
            arr = np.load(buf, allow_pickle=False)
            _check(
                isinstance(arr, np.ndarray),
                f"{label} archive member {member_name!r} did not deserialize to an ndarray",
            )
            _check(
                buf.tell() == len(raw_member),
                f"{label} archive member {member_name!r} has trailing bytes after serialized array",
            )
            arrays[logical_name] = arr
        _check(
            len(arrays) == len(infos) == len(seen_physical),
            f"{label} archive physical-to-logical member count mismatch",
        )
    return arrays


def _is_hex64(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _check_vocab_token(value, vocab: int = VOCAB_SIZE_PP16, *, context: str = "token"):
    _check(
        type(value) is int and 0 <= value < vocab,
        f"{context} out of vocab bounds [0, {vocab}): {value!r}",
    )


def _mutate_json_file(path: Path, mutate):
    obj = _read_json(path)
    mutate(obj)
    path.write_text(json.dumps(obj, allow_nan=False))


def _load_machine_doc(profile: str, src_root: Path | None) -> tuple[dict, str]:
    fname = profile.replace("/", "_") + ".json"
    candidates = []
    if src_root is not None:
        candidates.extend([
            src_root / "compiler" / "machines" / fname,
            src_root / "opentsp_machine_specs" / fname,
        ])
    candidates.append(SRC / "compiler" / "machines" / fname)
    for cand in candidates:
        if cand.is_file():
            return _read_json(cand), _file_hash(cand)
    _ensure_import_paths(src_root)
    from tspc import machine

    cfg = machine.load(profile)
    path = Path(cfg.path)
    return _read_json(path), _file_hash(path)


def normalized_schedule_digest(manifest: dict) -> str:
    """Compute canonical SHA-256 of schedule-invariant witness/deployment fields."""
    keys = (
        "machine",
        "quantized_projection_count",
        "quantized_integer_mxm_count",
        "stage_chips",
        "cuts",
        "assembly",
        "state_homes",
        "topology",
        "link_dispatch",
        "plane_hops",
        "timing_table",
    )
    canonical = {}
    for k in keys:
        if k in manifest:
            canonical[k] = manifest[k]
    if "chip" in manifest:
        canonical["chip"] = [
            {
                ck: cv
                for ck, cv in ch.items()
                if ck not in ("ots", "directory", "elapsed")
            }
            for ch in manifest["chip"]
        ]
    return sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _load_compressed_json(path: Path) -> dict:
    raw = path.read_bytes()
    if path.name.endswith(".gz"):
        raw = gzip.decompress(raw)
    return _loads_json_strict(raw, path.name)


def rebuild_compare(primary_path: Path, fresh_path: Path, *, witness_primary: Path | None = None) -> dict:
    """Compare a primary bundle against a fresh rebuild witness independently."""
    p_doc = _load_compressed_json(witness_primary) if witness_primary is not None else _load_compressed_json(primary_path)
    f_doc = _load_compressed_json(fresh_path)
    norm_p = normalized_schedule_digest(p_doc)
    norm_f = normalized_schedule_digest(f_doc)
    _check(
        norm_p == norm_f and p_doc.get("assembly") == f_doc.get("assembly"),
        "rebuild schedule or assembly mismatch",
    )
    asm = f_doc.get("assembly") or []
    return {
        "primary": _file_hash(primary_path),
        "fresh": _file_hash(fresh_path),
        "normalized_schedule": norm_f,
        "assembly_files": len(asm),
    }


def _tied_argmax_1d(logits: "torch.Tensor") -> int:
    import torch

    top_val = logits.amax(dim=-1, keepdim=True)
    v = logits.shape[-1]
    tie = torch.where(
        logits == top_val,
        torch.arange(v, 0, -1, device=logits.device, dtype=torch.int64),
        0,
    )
    return int(tie.argmax(dim=-1).item())


def eager_reference_generate_dense(model_dir: str | Path, prompt_list: list[list[int]], max_tokens: int = 3) -> list[list[int]]:
    """Independent eager PyTorch reference generator for dense checkpoints (zero CompiledChip/ISS use)."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    mdir = Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text())
    model_type = cfg.get("model_type")
    if model_type != "gpt2":
        raise ValueError(f"eager_reference_generate_dense requires gpt2 checkpoint, got {model_type!r}")

    files = sorted(glob.glob(str(mdir / "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no safetensors files in {mdir}")
    raw = {}
    for fp in files:
        raw.update(load_file(fp, device="cpu"))
    sd = {k.removeprefix("transformer."): v for k, v in raw.items()}

    layers = int(cfg["n_layer"])
    hidden = int(cfg["n_embd"])
    heads = int(cfg["n_head"])
    head_dim = hidden // heads
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    tied = bool(cfg.get("tie_word_embeddings", True))

    wte = sd["wte.weight"].half()
    wpe = sd["wpe.weight"].half()
    lnf_w = sd["ln_f.weight"].float()
    lnf_b = sd["ln_f.bias"].float()
    lm_head = wte if tied else sd["lm_head.weight"].half()

    def ln(x, g, b):
        d = x - x.sum(-1, keepdim=True) * (1.0 / hidden)
        var = (d * d).sum(-1, keepdim=True) * (1.0 / hidden)
        return d * torch.rsqrt(var + eps) * g + b

    def linear(x, w_f16, bias=None):
        y = F.linear(x.half().float(), w_f16.float())
        return y + bias if bias is not None else y

    def gelu_tanh(x):
        return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))

    layer_weights = []
    for l in range(layers):
        p = f"h.{l}."
        layer_weights.append({
            "ln1_g": sd[p + "ln_1.weight"].float(),
            "ln1_b": sd[p + "ln_1.bias"].float(),
            "wqkv": sd[p + "attn.c_attn.weight"].T.contiguous().half(),
            "bqkv": sd[p + "attn.c_attn.bias"].float(),
            "wo": sd[p + "attn.c_proj.weight"].T.contiguous().half(),
            "bo": sd[p + "attn.c_proj.bias"].float(),
            "ln2_g": sd[p + "ln_2.weight"].float(),
            "ln2_b": sd[p + "ln_2.bias"].float(),
            "wup": sd[p + "mlp.c_fc.weight"].T.contiguous().half(),
            "bup": sd[p + "mlp.c_fc.bias"].float(),
            "wdown": sd[p + "mlp.c_proj.weight"].T.contiguous().half(),
            "bdown": sd[p + "mlp.c_proj.bias"].float(),
        })

    out_seqs = []
    with torch.no_grad():
        for prompt in prompt_list:
            k_caches = [[] for _ in range(layers)]
            v_caches = [[] for _ in range(layers)]

            def step_token(tok: int, pos: int) -> "torch.Tensor":
                x = wte[int(tok)].float() + wpe[int(pos)].float()
                x = x.unsqueeze(0)
                for l in range(layers):
                    lw = layer_weights[l]
                    xn = ln(x, lw["ln1_g"], lw["ln1_b"])
                    qkv = linear(xn, lw["wqkv"], lw["bqkv"])
                    q = qkv[:, :hidden].reshape(1, heads, head_dim)
                    k = qkv[:, hidden:2 * hidden].reshape(1, heads, head_dim)
                    v = qkv[:, 2 * hidden:3 * hidden].reshape(1, heads, head_dim)
                    k_caches[l].append(k.half()[0])
                    v_caches[l].append(v.half()[0])
                    k_all = torch.stack(k_caches[l], dim=0).float()  # [T, H, D]
                    v_all = torch.stack(v_caches[l], dim=0).float()
                    sc = torch.einsum("rhd,chd->rhc", q, k_all) * (head_dim ** -0.5)
                    probs = torch.softmax(sc, dim=-1)
                    ctx = torch.einsum("rhc,chd->rhd", probs, v_all).reshape(1, hidden)
                    x = x + linear(ctx, lw["wo"], lw["bo"])
                    xn = ln(x, lw["ln2_g"], lw["ln2_b"])
                    hdn = gelu_tanh(linear(xn, lw["wup"], lw["bup"]))
                    x = x + linear(hdn, lw["wdown"], lw["bdown"])
                xf = ln(x, lnf_w, lnf_b)
                return linear(xf, lm_head)[0]

            last_logits = None
            for pos, tok in enumerate(prompt):
                last_logits = step_token(tok, pos)
            gen = []
            cur_pos = len(prompt)
            for s_i in range(max_tokens):
                next_tok = _tied_argmax_1d(last_logits)
                gen.append(next_tok)
                if s_i + 1 < max_tokens:
                    last_logits = step_token(next_tok, cur_pos)
                    cur_pos += 1
            out_seqs.append(gen)
    return out_seqs


def eager_reference_generate_qwen35(model_dir: str | Path, prompt_list: list[list[int]], max_tokens: int = 3) -> list[list[int]]:
    """Independent eager PyTorch reference generator for W4A8/f16 Qwen3.5 checkpoints (no CompiledChip/ISS)."""
    import math
    import torch
    import torch.nn.functional as F
    from tspc.quantized_checkpoint import QuantizedCheckpoint, package_metadata

    mdir = Path(model_dir)
    if not (mdir / "quantization.json").is_file():
        raise ValueError(f"eager_reference_generate_qwen35 requires quantized checkpoint at {mdir}")

    ckpt = QuantizedCheckpoint(mdir)
    cfg_raw = (
        json.loads(package_metadata(mdir)["config.json"])
        if (mdir / "serving-package.json").is_file()
        else json.loads((mdir / "config.json").read_text())
    )
    tc = cfg_raw.get("text_config", cfg_raw)
    layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    eps = float(tc["rms_norm_eps"])
    tied = bool(cfg_raw.get("tie_word_embeddings", tc.get("tie_word_embeddings", False)))
    H = int(tc["num_attention_heads"])
    Hkv = int(tc["num_key_value_heads"])
    D = int(tc["head_dim"])
    Hk = int(tc["linear_num_key_heads"])
    Hv = int(tc["linear_num_value_heads"])
    Dk = int(tc["linear_key_head_dim"])
    Dv = int(tc["linear_value_head_dim"])
    K = int(tc["linear_conv_kernel_dim"])
    key_dim = Hk * Dk
    value_dim = Hv * Dv
    conv_dim = 2 * key_dim + value_dim
    layer_types = list(tc["layer_types"])
    rp = tc.get("rope_parameters") or {}
    factor = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    rotary = int(D * factor)
    theta = float(rp.get("rope_theta", tc.get("rope_theta", 10000000.0)))

    residents = {}
    bindings = ckpt.manifest["bindings"]
    for name in bindings:
        arr = ckpt.resident(name)
        residents[name] = torch.from_numpy(np.array(arr, copy=True))

    qspec = ckpt.spec
    group_size = qspec.group_size

    def r16(t):
        return t.half().float()

    def rms1p(x, w):
        ms = (x * x).sum(-1, keepdim=True) * (1.0 / x.shape[-1])
        return x * torch.rsqrt(ms + eps) * (1.0 + w)

    def l2norm(x):
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

    def silu(x):
        return x / (1.0 + torch.exp(-x))

    def sigmoid(x):
        return 1.0 / (1.0 + torch.exp(-x))

    def project(x, name):
        w = residents[name]
        if f"{name}_scales" not in bindings:
            return F.linear(r16(x), w.float())
        scales = residents[f"{name}_scales"]
        if qspec.version == 2:
            maximum = x.abs().amax(dim=-1, keepdim=True)
            scale = torch.clamp(maximum * float(torch.tensor(1 / 127, dtype=torch.float32)), min=2.0**-120)
            root = torch.rsqrt(scale.double()).float()
            reciprocal = root * root
            q = torch.clamp(torch.round(x * reciprocal), -127, 127).to(torch.int32)
            result = x.new_zeros((*x.shape[:-1], w.shape[0]))
            for g, start in enumerate(range(0, w.shape[1], group_size)):
                dot = q[..., start:start + group_size] @ w[:, start:start + group_size].to(torch.int32).T
                result = result + (dot.float() * scales[g]) * scale
            return result
        if qspec.version == 3:
            result = x.new_zeros((*x.shape[:-1], w.shape[0]))
            for g, start in enumerate(range(0, w.shape[1], group_size)):
                part = x[..., start:start + group_size]
                maximum = part.abs().amax(dim=-1, keepdim=True)
                scale = torch.clamp(maximum * float(torch.tensor(1 / 127, dtype=torch.float32)), min=2.0**-120)
                root = torch.rsqrt(scale.double()).float()
                q = torch.clamp(torch.round(part * (root * root)), -127, 127).to(torch.int32)
                dot = q @ w[:, start:start + group_size].to(torch.int32).T
                result = result + (dot.float() * scales[g]) * scale
            return result
        act = residents[f"{name}_activation"]
        q = torch.clamp(torch.round(x * act[1]), -127, 127).to(torch.int32)
        result = x.new_zeros((*x.shape[:-1], w.shape[0]))
        for g, start in enumerate(range(0, w.shape[1], group_size)):
            dot = q[..., start:start + group_size] @ w[:, start:start + group_size].to(torch.int32).T
            result = result + (dot.float() * scales[g]) * act[0]
        return result

    def rope_vecs(pos: int):
        inv = 1.0 / (theta ** (np.arange(0, rotary, 2, dtype=np.float64) / rotary))
        ang = float(pos) * inv
        cos = np.ones(D, dtype=np.float64)
        sin = np.zeros(D, dtype=np.float64)
        cos[:rotary // 2], cos[rotary // 2:rotary] = np.cos(ang), np.cos(ang)
        sin[:rotary // 2], sin[rotary // 2:rotary] = -np.sin(ang), np.sin(ang)
        return (
            torch.from_numpy(cos.astype(np.float32)),
            torch.from_numpy(sin.astype(np.float32)),
        )

    def apply_rope_partial(x, cos, sin):
        sw = torch.cat([x[..., rotary // 2:rotary], x[..., :rotary // 2], x[..., rotary:]], dim=-1)
        return x * cos + sw * sin

    emb_name = "wte" if tied else "embedding"

    def embed_tok(tok: int) -> "torch.Tensor":
        row = residents[emb_name][int(tok)].float()
        if f"{emb_name}_scales" not in bindings:
            return row.unsqueeze(0)
        sc = residents[f"{emb_name}_scales"][:, int(tok)]
        parts = [row[start:start + group_size] * sc[g] for g, start in enumerate(range(0, hidden, group_size))]
        return torch.cat(parts, dim=-1).unsqueeze(0)

    out_seqs = []
    with torch.no_grad():
        for prompt in prompt_list:
            conv_states = {
                l: torch.zeros((K - 1, conv_dim), dtype=torch.float32)
                for l in range(layers)
                if layer_types[l] == "linear_attention"
            }
            rec_states = {
                l: torch.zeros((Hv, Dv, Dk), dtype=torch.float32)
                for l in range(layers)
                if layer_types[l] == "linear_attention"
            }
            k_caches = {l: [] for l in range(layers) if layer_types[l] == "full_attention"}
            v_caches = {l: [] for l in range(layers) if layer_types[l] == "full_attention"}

            def step_token(tok: int, pos: int) -> "torch.Tensor":
                x = embed_tok(tok)
                cos_v, sin_v = rope_vecs(pos)
                cos_q = cos_v[None, None, :].expand(1, H, D)
                sin_q = sin_v[None, None, :].expand(1, H, D)
                cos_k = cos_v[None, None, :].expand(1, Hkv, D)
                sin_k = sin_v[None, None, :].expand(1, Hkv, D)

                for l in range(layers):
                    xn = rms1p(x, residents[f"l{l}_ln1"])
                    if layer_types[l] == "linear_attention":
                        mixed = project(xn, f"l{l}_wqkv")
                        z = project(xn, f"l{l}_wz")
                        bb = project(xn, f"l{l}_wb")
                        aa = project(xn, f"l{l}_wa")
                        beta = sigmoid(bb)
                        sp = aa + residents[f"l{l}_dt_bias"]
                        g = -torch.exp(residents[f"l{l}_A_log"]) * torch.log(1.0 + torch.exp(sp))
                        win = torch.cat([conv_states[l], mixed], dim=0)
                        co = silu((win * residents[f"l{l}_conv_w"]).sum(0))
                        conv_states[l] = win[1:].clone()
                        q = co[:key_dim].reshape(Hk, Dk)
                        k = co[key_dim:2 * key_dim].reshape(Hk, Dk)
                        v = co[2 * key_dim:].reshape(Hv, Dv)
                        q = l2norm(q) * (Dk ** -0.5)
                        k = l2norm(k)
                        ratio = Hv // Hk
                        if ratio > 1:
                            q = q[:, None].expand(Hk, ratio, Dk).reshape(Hv, Dk)
                            k = k[:, None].expand(Hk, ratio, Dk).reshape(Hv, Dk)
                        st = rec_states[l] * torch.exp(g[0])[:, None, None]
                        kv_mem = torch.matmul(r16(st), r16(k)[:, :, None])[..., 0]
                        delta = (v - kv_mem) * beta[0][:, None]
                        st = st + r16(delta)[:, :, None] * r16(k)[:, None, :]
                        o = torch.matmul(r16(st), r16(q)[:, :, None])[..., 0]
                        rec_states[l] = st.clone()
                        zr = z[0].reshape(Hv, Dv)
                        ms = (o * o).sum(-1, keepdim=True) * (1.0 / Dv)
                        o = o * torch.rsqrt(ms + eps) * residents[f"l{l}_gnorm"] * silu(zr)
                        y = project(o.reshape(1, value_dim), f"l{l}_wout")
                    else:
                        qg = project(xn, f"l{l}_wq").reshape(1, H, 2 * D)
                        q, gate = qg[..., :D], qg[..., D:].reshape(1, H * D)
                        k = project(xn, f"l{l}_wk").reshape(1, Hkv, D)
                        v = project(xn, f"l{l}_wv").reshape(1, Hkv, D)
                        q = rms1p(q, residents[f"l{l}_q_norm"])
                        k = rms1p(k, residents[f"l{l}_k_norm"])
                        q = apply_rope_partial(q, cos_q, sin_q)
                        k = apply_rope_partial(k, cos_k, sin_k)
                        k_caches[l].append(k[0].half())
                        v_caches[l].append(v[0].half())
                        K_all = torch.stack(k_caches[l], dim=0).float()
                        V_all = torch.stack(v_caches[l], dim=0).float()
                        group_ratio = H // Hkv
                        q4 = q.reshape(1, Hkv, group_ratio, D)
                        sc = torch.einsum("rkgd,ckd->rkgc", q4, K_all) * (D ** -0.5)
                        p = torch.softmax(sc, dim=-1)
                        ctx = torch.einsum("rkgc,ckd->rkgd", p, V_all).reshape(1, H * D)
                        y = project(ctx * sigmoid(gate), f"l{l}_wo")
                    x = x + y
                    xn = rms1p(x, residents[f"l{l}_ln2"])
                    x = x + project(silu(project(xn, f"l{l}_wgate")) * project(xn, f"l{l}_wup"), f"l{l}_wdown")
                logits = project(rms1p(x, residents["lnf"]), "wte")[0]
                _ = math.isfinite(float(logits[0].item()))
                return logits

            last_logits = None
            for pos, tok in enumerate(prompt):
                last_logits = step_token(tok, pos)
            gen = []
            cur_pos = len(prompt)
            for s_i in range(max_tokens):
                next_tok = _tied_argmax_1d(last_logits)
                gen.append(next_tok)
                if s_i + 1 < max_tokens:
                    last_logits = step_token(next_tok, cur_pos)
                    cur_pos += 1
            out_seqs.append(gen)
    return out_seqs


def _check_source_and_rebuild(name: str, data: dict, primary_witness: dict, root: Path, rebuild_data: dict | None):
    _ensure_import_paths()
    from tspc.model_binding import execution_identity

    binding = _read_json(root / f"{name}.binding.json")
    model = binding["model_spec"]
    _check(
        binding["version"] == 1
        and binding["execution_sha256"] == execution_identity(data)
        and model == _read_json(root / "greedy.binding.json")["model_spec"]
        and model["num_hidden_layers"] == 24
        and model["vocab_size"] == VOCAB_SIZE_PP16
        and model["tie_word_embeddings"] is True,
        "model binding mismatch",
    )
    source_name = "greedy" if name == "control" else name
    text = gzip.decompress((root / f"{source_name}.mlir.gz").read_bytes()).decode()
    if name == "control":
        text = re.sub(
            r"%v(?=[0-9]+\b)",
            "%temporary",
            text.replace("module @opentsp_step", "module @independent"),
        )
    operators = Counter(re.findall(r'name = "opentsp\.([a-z_]+)"', text))
    expected_ops = Counter(
        read_rows=3,
        kv_write=12,
        state_read=36,
        state_write=36,
        paged_attention=6,
        quantized_linear_dynamic=186,
        rope_partial=12,
        vocab_argmax=int(name != "logits"),
    )
    _check(
        sha256(text.encode()).hexdigest() == data["decoder_pipeline"]["source"]
        and operators == expected_ops
        and text.count("func.func public @main(") == 1,
        f"wrong input graph for {name}",
    )
    if rebuild_data is not None:
        rec = rebuild_data[name]
        fresh_val = rec.get("fresh")
        norm_val = rec.get("normalized_schedule")
        _check(
            rec["primary"] == _file_hash(root / f"{name}.json")
            and rec["assembly_files"] == (15 if name == "control" else 16)
            and _is_hex64(fresh_val)
            and fresh_val != "0" * 64
            and _is_hex64(norm_val)
            and norm_val != "0" * 64,
            f"rebuild identity mismatch or zero digest for {name}",
        )
        fresh_path = root / f"{name}.fresh.json.gz"
        if not fresh_path.is_file():
            fresh_path = root / f"{name}.fresh.json"
        _check(fresh_path.is_file(), f"missing fresh rebuild artifact for {name}")
        _check(_file_hash(fresh_path) == fresh_val, f"rebuild fresh artifact hash mismatch for {name}")
        fresh_witness = _load_compressed_json(fresh_path)
        norm_primary = normalized_schedule_digest(primary_witness)
        norm_fresh = normalized_schedule_digest(fresh_witness)
        _check(
            norm_fresh == norm_primary == norm_val
            and fresh_witness.get("assembly") == primary_witness.get("assembly"),
            f"rebuild normalized schedule or assembly mismatch for {name}",
        )


def verify_legacy14_receipt(legacy_report: dict, policy: dict) -> dict:
    """Strictly validate the legacy 14-group PP16 physical realization campaign independently."""
    _check("decoder_pipeline" not in legacy_report, "legacy14 must not claim generated pipeline")
    _check(
        legacy_report.get("passed") is True
        and legacy_report.get("cost_only") is False
        and legacy_report.get("realized_layers") == 24
        and legacy_report.get("source_layers") == 24
        and legacy_report.get("source_stages") == 14
        and legacy_report.get("physical_pipeline_partitions") == 16
        and legacy_report.get("tensor_parallelism") == 1
        and legacy_report.get("profile") == policy["profile"]
        and legacy_report.get("checkpoint_identity") == policy["checkpoint_identity"]
        and legacy_report.get("quantization") == policy["quantization"]
        and legacy_report.get("precision_exceptions") == {"wte": "f16"},
        "legacy 14-group realization receipt invalid",
    )
    # Stages own consecutive chips in pipeline order, and every stage owns at least one.
    actual_chips = legacy_report.get("actual_stage_chips")
    _check(
        isinstance(actual_chips, list)
        and len(actual_chips) == 14
        and all(isinstance(group, list) and group for group in actual_chips)
        and all(type(chip) is int for group in actual_chips for chip in group)
        and [chip for group in actual_chips for chip in group] == list(range(16)),
        "legacy 14-group physical chip partition invalid",
    )
    return {
        "source_stages": legacy_report["source_stages"],
        "physical_pipeline_partitions": legacy_report["physical_pipeline_partitions"],
        "profile": legacy_report["profile"],
    }


def verify_legacy_separation(legacy_report: dict, policy: dict, generated_trace_fn) -> dict:
    """Verify legacy 14-group receipt validity AND strict rejection by generated_trace_fn without self-catch."""
    res = verify_legacy14_receipt(legacy_report, policy)
    rejected = False
    try:
        generated_trace_fn(legacy_report)
    except (AssertionError, KeyError, ValueError):
        rejected = True
    if not rejected:
        raise RuntimeError("generated_trace falsely accepted legacy 14-group report")
    return {
        "verified": True,
        "legacy_rejected_by_generated_trace": True,
        **res,
    }


def verify_system_bundle(
    name: str,
    root: Path,
    env: dict,
    policy: dict,
    src_root: Path | None,
    rebuild_data: dict | None = None,
):
    """Independently check one generated deployment bundle and replay physical links."""
    _ensure_import_paths(src_root)
    from qwen35_generated import generated_trace
    from tspc._links import verify_links
    from tspc.contracts import digest

    data = _read_json(root / f"{name}.json")
    manifest = json.loads(gzip.decompress((root / f"{name}.json.gz").read_bytes()))
    pipe = data["decoder_pipeline"]
    trace = pipe["trace"]
    num = 15 if name == "control" else 16
    profile = "test/w16" if name == "control" else policy["profile"]
    machine_doc, machine_sha = _load_machine_doc(profile, src_root)
    _check(
        data["profile"] == profile == manifest["machine"]["profile"]
        and manifest["machine"]["sha256"] == machine_sha,
        "target machine mismatch",
    )
    _check(
        data["checkpoint_identity"] == policy["checkpoint_identity"]
        and data["quantization"] == policy["quantization"]
        and manifest["quantized_projection_count"] == 186
        and manifest["quantized_integer_mxm_count"] == 577536,
        "precision contract mismatch",
    )
    _check(
        data["output_mode"] == ("full_logits" if name == "logits" else "greedy_id")
        and data["input_mode"] == "token_ids"
        and data["capacity"]["context"] == policy["context"]
        and data["vocab_size"] == VOCAB_SIZE_PP16
        and data["layers"] == 24,
        "decoder ABI mismatch",
    )
    _check(
        data["artifacts"]["stage.l0.mlir"] == pipe["source"]
        and "synchronous_decoder_pipeline_v2" in data["required_capabilities"]
        and not data["boundaries"]
        and len(data["stages"]) == len(data["templates"]) == 1,
        "host stage seam or missing source",
    )
    _check(
        not pipe["config"]["owners"]
        and pipe["config"]["ranks"] == pipe["config"]["stages"] == len(trace["ranks"]) == num
        and manifest["stage_chips"] == list(range(num))
        and manifest["cuts"] == [[r["end"], r["live_planes"]] for r in trace["ranks"]],
        "placement or authored cut violation",
    )
    _check(
        manifest["assembly"] == [data["artifacts"][f"stage.chip{i}.ots"] for i in range(num)]
        and len(set(manifest["assembly"])) == num,
        "per-rank assembled image mismatch",
    )
    _check(
        manifest["state_homes"] == {s: [r["chip"]] for r in trace["ranks"] for s in r["writes"]},
        "state home mismatch",
    )
    receives, peak = verify_links([""] * num, manifest["topology"], machine_doc["c2c"], manifest["link_dispatch"])
    links = {"receive_count": len(receives), "receive_sha256": digest(sorted(receives))}
    _check(
        trace["peak_fifo"] == peak
        and len(receives) == manifest["plane_hops"]
        and all(links[k] == trace[k] for k in links),
        "link transport replay mismatch",
    )
    if num == 16:
        _check(links == generated_trace(data), "missing generated PP16 rank or transport")
    else:
        try:
            generated_trace(data)
        except AssertionError:
            pass
        else:
            raise ValueError("PP15 control incorrectly accepted as PP16")
        _check(
            data["stages"][0]["phys_chips"] == list(range(num))
            and [r["chip"] for r in trace["ranks"]] == list(range(num))
            and all(type(r["compute"]) is int and r["compute"] > 0 for r in trace["ranks"]),
            "PP15 control placement or compute invalid",
        )
    _check(pipe["tools"] == env["tools"], "compiler tool identity mismatch")
    _check_source_and_rebuild(name, data, manifest, root, rebuild_data)
    return NS(
        data=data,
        links=links,
        model=_read_json(root / f"{name}.binding.json")["model_spec"],
        events=set(map(tuple, receives)),
        manifest=_file_hash(root / f"{name}.json"),
        timing=manifest["timing_table"],
    )


def _counters(rows: list[dict], system) -> list[tuple[int, int]]:
    _check(
        all(type(x.get("physical_chip")) is int for x in rows),
        "physical_chip must be an exact int",
    )
    chips = sorted(rows, key=lambda x: x["physical_chip"])
    _check([x["physical_chip"] for x in chips] == list(range(16)), "missing or duplicate worker")
    for chip, end in zip(chips, system.timing["chip_end"], strict=True):
        _check(
            type(chip["issued_instructions"]) is int
            and chip["issued_instructions"] > 0
            and type(chip["cycles"]) is int
            and chip["cycles"] >= end > 0,
            "idle or early worker",
        )
    return [(x["cycles"], x["issued_instructions"]) for x in chips]


def verify_fidelity_receipt(report: dict, expected: list, system, limits: dict, *, logits: bool = False):
    _check(
        report["scope"] == ("qwen.generated16.logits" if logits else "qwen.generated16.native")
        and report["full_logits_checked"] is logits
        and report["status"] == "complete"
        and report["output_mode"] == system.data["output_mode"]
        and report["actual_iss_chips"] == 16
        and report["layers"] == 24
        and report["vocab"] == VOCAB_SIZE_PP16
        and report["untouched_usable_cache_slots_checked"] is True,
        "wrong fidelity route",
    )
    peaks = {k: 0.0 for k in limits["max_abs_error_max"]}
    counts = Counter()
    max_logit = 0.0
    relative = 0.0
    previous = None
    _check(len(report["prefixes"]) == len(expected), "prefix count mismatch")
    for row, (i, pos, phase, j, token) in zip(report["prefixes"], expected, strict=True):
        _check(
            row["passed"] is True
            and (row["prompt"], row["position"], row["phase"], row["reference_step"]) == (i, pos, phase, j)
            and row["links"] == system.links,
            "prefix, phase, or link receipt mismatch",
        )
        rr = row.get("reserved_ranges")
        _check(
            isinstance(rr, dict) and sorted(rr.keys()) == _EXPECTED_RESERVED_RANGES,
            "missing or incomplete reserved cache slot ranges",
        )
        for rname, rinfo in rr.items():
            _check(
                isinstance(rinfo, dict) and type(rinfo.get("nonzero_bytes")) is int and rinfo["nonzero_bytes"] == 0,
                f"nonzero reserved range bytes recorded in {rname}",
            )
        counts["reserved_region_checks"] += len(rr)
        work = _counters(row["chips"], system)
        _check(previous is None or previous == work, "changed per-chip instruction counts")
        previous = work
        if logits:
            error = _strict_finite_real(row["logits"]["max_abs_error"], context="logits.max_abs_error")
            _check(
                0.0 <= error <= 0.05 and row["logits"]["greedy_agreement"] is True,
                "logit discrepancy exceeds bound",
            )
            max_logit = max(max_logit, error)
            counts["vocabulary_scores"] += report["vocab"]
        else:
            tok_out = row["device_greedy"].get("token_id")
            _check_vocab_token(tok_out, context="device_greedy token_id")
            _check(
                row["device_greedy"] == {"greedy_agreement": True, "token_id": token},
                "device greedy discrepancy",
            )
        _check(sorted(row["states"].keys()) == _EXPECTED_STATES, "missing or extra state tensor")
        for sname, value in row["states"].items():
            kind = sname.rsplit("_", 1)[1]
            err = _strict_finite_real(value["max_abs_error"], context=f"states[{sname}].max_abs_error")
            rel = _strict_finite_real(value["relative_l2_error"], context=f"states[{sname}].relative_l2_error")
            _check(
                0.0 <= err <= limits["max_abs_error_max"][kind]
                and 0.0 <= rel <= limits["relative_l2_error_max"],
                f"state error exceeds bound on {sname}",
            )
            peaks[kind] = max(peaks[kind], err)
            relative = max(relative, rel)
            counts["state_tensor_checks"] += 1
    return previous, {
        "state_maximum": peaks,
        "relative_l2_maximum": relative,
        "logit_maximum": max_logit if logits else None,
    }, counts


def verify_public_receipt(
    report: dict,
    system,
    work: list[tuple[int, int]],
    prompts: list[list[int]],
    quality: dict,
    env: dict,
    policy: dict,
    *,
    src_root: Path | None = None,
    tests_root: Path | None = None,
):
    _ensure_import_paths(src_root, tests_root)
    from qwen35_device_io import verify_io
    from qwen35_vllm_validation import validate_execution, validate_outputs

    _check(system.data["output_mode"] == "greedy_id", "public engine must serve greedy image, not diagnostic logits")
    _check(
        report["scope"] == "qwen.generated16.public"
        and report["actual_iss_chips"] == 16
        and report["layers"] == 24
        and report["vocab"] == VOCAB_SIZE_PP16
        and report["profile"] == policy["profile"]
        and report["engine"] == "vllm"
        and report["engine_version"] == "0.32.0"
        and report["host_model_numerics"] is False
        and report["sdk_contract_controls"] == {"passed": True, "skipped": [], "tests_run": 5}
        and report["loaded_allocations"] == [list(range(16))]
        and report["plugin_allowlist"] == ["opentsp"],
        "public engine identity, allocation, or host policy violation",
    )
    cpu = report["cpu_tokenizer"]
    _check(
        cpu["serialized_sha256"] == env["tokenizer"]
        and cpu["checked_ids"][:3] == prompts
        and cpu["checked_texts"][:3] == policy["prompts"]
        and len(cpu["checked_ids"]) == len(cpu["checked_texts"]) == 8,
        "tokenizer identity mismatch",
    )
    for row in report["generated_tokens"]:
        for tok in row:
            _check_vocab_token(tok, context="public generated token")
    observed = [
        NS(
            request_id=o["request_id"],
            finished=o["finished"],
            prompt_token_ids=o["prompt_token_ids"],
            outputs=[NS(**c) for c in o["candidates"]],
        )
        for o in report["observed_outputs"]
    ]
    generated = quality["quantized_generation"]
    validate_outputs(observed, [*prompts, prompts[0]], [*generated, generated[0]])
    _check(
        report["generated_tokens"] == [*generated, generated[0]]
        and report["finish_reasons"] == ["length"] * 4,
        "public generated tokens mismatch",
    )
    steps = report["steps"]
    validate_execution(steps, report["request_bindings"], observed, transport=system.links)
    verify_io(steps)
    _check(len(steps) == 71, "public step count mismatch (expected 71)")
    for i, step in enumerate(steps):
        io = step["host_io"]
        _check(
            io["word_bytes"] == 320
            and io["decision_words"] == 4
            and type(io["input_words"]) is int
            and io["input_words"] > 0
            and (io["page_zeroes"] == 0 if i > 0 else io["page_zeroes"] > 0)
            and ((io["zeroed_bytes"] > 0) == (step["position"] == 0)),
            "unexpected host_io control writes, reads, or page reset",
        )
        _check(_counters(step["chips"], system) == work, "public engine instructions disagree with direct native run")
    if src_root is not None:
        tdir = tests_root or (src_root / "tests")
        for mod_name in (
            "qwen35_device_io",
            "qwen35_generated",
            "tspc.decoder",
            "tspc.runtime",
            "opentsp_adapters.compiled_chip",
            "opentsp_adapters._serving_models",
        ):
            base_dir = tdir if "." not in mod_name else src_root
            mod_path = base_dir / (mod_name.replace(".", "/") + ".py")
            if mod_path.is_file():
                _check(
                    report["sources"][mod_name]["sha256"] == _file_hash(mod_path),
                    f"worker source hash mismatch: {mod_name}",
                )


def verify_faults_receipt(report: dict, env: dict, system, quality: dict, work: list[tuple[int, int]], *, harness_path: Path | None = None):
    _check(
        report["passed"] is True
        and report["scope"] == "qwen.generated16.faults"
        and report["deployment_sha256"] == system.manifest
        and report["compiler"] == env["compiler"]
        and report["reference"] == quality["references"]["quantized.npz"],
        "wrong fault campaign identity",
    )
    if harness_path is not None and harness_path.is_file():
        _check(report["harness_sha256"] == _file_hash(harness_path), "fault harness mismatch")
    expected_work = [issued for _, issued in work]
    for i, (row, token) in enumerate(zip(report["steps"], env["token_ids"][0][:17], strict=True)):
        _check_vocab_token(row["decision"], context="faults step decision")
        _check(
            row["pages"] == ([1] if i < 16 else [2, 1])
            and row["links"] == system.links
            and row["decision"] == token
            and row["work"] == expected_work,
            "incorrect relocated page table execution",
        )
    _check(
        set(report["denied"]) == {
            "null", "overflow", "stale", "cleared", "alias", "missing",
            "changed", "replay", "retry", "reset",
        }
        and all(report["denied"].values())
        and report["fault_work"] == expected_work
        and tuple(report["omitted"]) in system.events
        and "incomplete or unexpected inter-chip receive trace" in report["failure"],
        "missing fault fence or denial",
    )


def verify_alt_receipt(report: dict, expected: list, greedy, other, prompts: list[list[int]], quality: dict):
    _check(
        report["scope"] == "qwen.renamed15.control"
        and report["original_source"] == greedy.data["decoder_pipeline"]["source"]
        and report["source"] == other.data["decoder_pipeline"]["source"] != report["original_source"]
        and len(report["steps"]) == len(expected),
        "renamed PP15 control source or step count mismatch",
    )
    for step, (i, pos, _, _, token) in zip(report["steps"], expected, strict=True):
        _check_vocab_token(step["sampled"], context="alt step sampled")
        inputs = prompts[i] + quality["quantized_generation"][i]
        _check(
            (step["prompt"], step["position"], step["token"], step["sampled"]) == (i, pos, inputs[pos], token)
            and len(step["work"]) == 15
            and all(type(w) is int and w > 0 for w in step["work"])
            and step["links"] == other.links
            and type(step["cycles"]) is int
            and step["cycles"] >= other.timing["schedule_end"],
            "renamed PP15 step mismatch",
        )


def _verify_physical_checkpoint(checkpoint_dir: Path, expected_identity: str):
    _ensure_import_paths()
    from tspc.quantized_checkpoint import QuantizedCheckpoint

    ckpt_root = Path(checkpoint_dir).resolve()
    ckpt = QuantizedCheckpoint(ckpt_root)
    _check(ckpt.identity == expected_identity, "physical checkpoint identity mismatch")
    for name in sorted(ckpt.manifest["bindings"]):
        ckpt.resident(name)


def _reference_logits(path: Path, prompts: list[list[int]], steps: int) -> list[list[np.ndarray]]:
    """Return each prompt's reference rows, in the order in which the campaign executes them.

    ``logits_i`` has one row per prompt token. ``generation_logits_i`` has one row per generated token, and its
    first row is the last prompt row again, so the decode steps are its rows 1 and up.
    """
    arrays = _load_npz_strict(path, label="reference quantized.npz")
    _check(
        set(arrays) == {f"{kind}_{i}" for i in range(len(prompts)) for kind in ("logits", "generation_logits")},
        "reference quantized.npz array inventory mismatch",
    )
    result = []
    for i, prompt in enumerate(prompts):
        teacher, generated = arrays[f"logits_{i}"], arrays[f"generation_logits_{i}"]
        for name, array, rows in (("logits", teacher, len(prompt)), ("generation_logits", generated, steps)):
            _check(
                array.shape == (rows, VOCAB_SIZE_PP16) and array.dtype == np.float32 and np.isfinite(array).all(),
                f"reference {name}_{i} is not {rows} finite float32 rows over the vocabulary",
            )
        _check(
            teacher[-1].tobytes() == generated[0].tobytes(),
            f"reference generation_logits_{i} does not continue logits_{i}",
        )
        result.append([*teacher, *generated[1:]])
    return result


def _prefix_layout(data: dict, model: dict, position: int) -> tuple[dict, dict]:
    """Return the exact shape and dtype of every state and reserved range after ``position``.

    The deployment declares its state tensors. The model binding implies the same ones, so a changed
    declaration cannot shrink what has to be zero.
    """
    declared = {}
    for template in data["templates"].values():
        for name, shape, dtype, role in template.get("arg_specs", ()):
            if role == "state":
                _check(name not in declared, f"state {name} is declared twice")
                declared[name] = (tuple(shape), dtype)
    copies, slots, page = data["state_slots"] + 1, data["slots"], data["page_size"]
    keys = model["linear_num_key_heads"] * model["linear_key_head_dim"]
    values = model["linear_num_value_heads"] * model["linear_value_head_dim"]
    implied = {
        "conv": ((copies, model["linear_conv_kernel_dim"] - 1, 2 * keys + values), "f32"),
        "rec": ((copies, model["linear_num_value_heads"], model["linear_value_head_dim"],
                 model["linear_key_head_dim"]), "f32"),
        "kpool": ((slots, model["num_key_value_heads"], model["head_dim"]), "f16"),
        "vpool": ((slots, model["num_key_value_heads"], model["head_dim"]), "f16"),
    }
    _check(
        declared == {name: implied[name.rsplit("_", 1)[1]] for name in _EXPECTED_STATES},
        "deployment state declarations do not match the bound model",
    )
    # A campaign request owns state slot 0 and pages 1 and 2. The first and last pages stay unused.
    used = position + 1
    future = slots - 2 * page - used
    _check(future > 0, "campaign position leaves no unused cache slot")
    states, reserved = {}, {}
    for name, (shape, dtype) in declared.items():
        kind, row = np.dtype({"f32": np.float32, "f16": np.float16}[dtype]), shape[1:]
        _check(all(type(n) is int and n > 0 for n in shape), f"state {name} has an empty extent")
        if name.endswith(("_conv", "_rec")):
            states[name] = ((1, *row), kind)
            reserved[f"{name}_padding"] = ((1, *row), kind)
        else:
            states[name] = ((1, used, *row), kind)
            reserved[f"{name}_future_usable"] = ((future, *row), kind)
            for start in (0, slots - page):
                reserved[f"{name}_reserved_{start}"] = ((page, *row), kind)
    _check(sorted(reserved) == _EXPECTED_RESERVED_RANGES, "reserved ranges do not cover the expected cache slots")
    return states, reserved


def _state_error(actual: np.ndarray, expected: np.ndarray) -> dict:
    left, right = actual.astype(np.float64).reshape(-1), expected.astype(np.float64).reshape(-1)
    difference, norm = float(np.linalg.norm(left - right)), float(np.linalg.norm(right))
    return {
        "max_abs_error": float(np.abs(left - right).max()),
        "relative_l2_error": difference / norm if norm else (0.0 if difference == 0 else float("inf")),
    }


def _verify_raw_prefix(actual: dict, expected_states: dict, reference: np.ndarray, token: int, entry: dict,
                       layout: tuple[dict, dict], limits: dict, logit_limit: float, *, logits: bool, name: str) -> Counter:
    """Recompute one prefix's receipt from its arrays, and return what was compared."""
    states, reserved = layout
    payload = "logits" if logits else "sampled_token_ids"
    _check(set(actual) == {*states, *reserved, payload}, f"raw artifact {name} array inventory mismatch")
    _check(set(expected_states) == set(states), f"reference states of {name} do not cover every state tensor")
    counts = Counter(prefixes=1)
    for rname, (shape, dtype) in reserved.items():
        array = actual[rname]
        _check(
            array.shape == shape and array.dtype == dtype,
            f"raw artifact {name} reserved {rname} is {array.dtype}{array.shape}, not {dtype}{shape}",
        )
        nonzero = int(np.count_nonzero(np.ascontiguousarray(array).view(np.uint8)))
        _check(nonzero == 0, f"raw artifact {name} nonzero reserved bytes ({nonzero}) in {rname}")
        _check(
            entry["reserved_ranges"][rname] == {"bytes": array.nbytes, "nonzero_bytes": nonzero},
            f"recorded reserved range of {name} {rname} differs from its array",
        )
        counts["reserved_region_checks"] += 1
        counts["reserved_zero_bytes"] += array.nbytes
    for sname, (shape, dtype) in states.items():
        got, want = actual[sname], expected_states[sname]
        for label, array in (("raw", got), ("reference", want)):
            _check(
                array.shape == shape and array.dtype == dtype,
                f"{label} state {sname} of {name} is {array.dtype}{array.shape}, not {dtype}{shape}",
            )
            _check(bool(np.isfinite(array).all()), f"{label} state {sname} of {name} is not finite")
        error = _state_error(got, want)
        _check(
            error["max_abs_error"] <= limits["max_abs_error_max"][sname.rsplit("_", 1)[1]]
            and error["relative_l2_error"] <= limits["relative_l2_error_max"],
            f"raw state error exceeds bound on {sname}: {error}",
        )
        recorded = entry["states"][sname]
        _check(set(recorded) == set(error), f"recorded error keys mismatch for state {sname} in {name}")
        rec_err = _strict_finite_real(recorded["max_abs_error"], context=f"{name}.states[{sname}].max_abs_error")
        rec_rel = _strict_finite_real(recorded["relative_l2_error"], context=f"{name}.states[{sname}].relative_l2_error")
        _check(
            rec_err == error["max_abs_error"]
            and math.isclose(rec_rel, error["relative_l2_error"], rel_tol=1e-9),
            f"recorded error of state {sname} in {name} differs from its arrays: {recorded} vs {error}",
        )
        counts["state_tensor_checks"] += 1
        counts["state_values"] += got.size
    _check(int(np.argmax(reference)) == token, f"reference decision of {name} differs from the oracle token")
    got = actual[payload]
    if logits:
        _check(
            got.shape == reference.shape and got.dtype == np.float32 and bool(np.isfinite(got).all()),
            f"raw logits of {name} are not finite float32 scores over the vocabulary",
        )
        drift = float(np.abs(got.astype(np.float64) - reference.astype(np.float64)).max())
        _check(drift <= logit_limit, f"raw logit drift exceeds {logit_limit}: {drift}")
        _check(int(np.argmax(got)) == token, "raw diagnostic greedy argmax disagrees with token")
        _check(
            isinstance(entry.get("logits"), dict)
            and set(entry["logits"]) == {"max_abs_error", "greedy_agreement"}
            and entry["logits"]["greedy_agreement"] is True
            and _strict_finite_real(entry["logits"]["max_abs_error"], context=f"{name}.logits.max_abs_error") == drift,
            f"recorded logit error of {name} differs from its arrays",
        )
        counts["vocabulary_scores"] += got.size
    else:
        _check(
            got.shape == (1,) and got.dtype == np.int32,
            f"sampled_token_ids of {name} is {got.dtype}{got.shape}, not one int32 token",
        )
        sampled = int(got[0])
        _check_vocab_token(sampled, context=f"raw sampled token of {name}")
        _check(sampled == token, f"raw sampled token mismatch: {sampled} vs {token}")
        counts["sampled_tokens"] += 1
    return counts


def _verify_raw_prefix_artifacts(
    root: Path,
    ref: Path,
    reports: dict,
    systems: dict,
    expected: list,
    reference: list[list[np.ndarray]],
    quality: dict,
    limits: dict,
    policy: dict,
) -> Counter:
    """Recompute both fidelity receipts from the retained arrays, and count only what was compared."""
    state_refs = quality.get("state_references", {})
    names = {f"{phase}-{i}-{j}.npz" for i, _, phase, j, _ in expected}
    _check(set(state_refs) == names, "frozen state references do not cover exactly the campaign's prefixes")
    totals = Counter()
    for case_name, is_logits in (("native", False), ("diagnostic", True)):
        raw_dir = root / "raw" / case_name
        _check(raw_dir.is_dir(), f"missing raw prefix directory: {raw_dir}")
        _check(
            {path.name for path in raw_dir.glob("actual-*")} == {f"actual-{name}" for name in names},
            f"raw prefix files in {case_name} do not match the campaign's prefixes",
        )
        for entry, (i, pos, phase, j, token) in zip(reports[case_name]["prefixes"], expected, strict=True):
            ref_name = f"{phase}-{i}-{j}.npz"
            ref_state_path = ref / "states" / ref_name
            _check(ref_state_path.is_file(), f"missing reference state file: {ref_state_path}")
            _check(_file_hash(ref_state_path) == state_refs[ref_name], f"reference state hash mismatch: {ref_name}")
            actual_path = raw_dir / f"actual-{ref_name}"
            _check(
                _file_hash(actual_path) == entry.get("actual_sha256"),
                f"actual raw npz sha256 mismatch in {case_name}/{actual_path.name}",
            )
            expected_states = _load_npz_strict(ref_state_path, label=f"reference state {ref_name}")
            actual = _load_npz_strict(actual_path, label=f"raw observation {case_name}/{actual_path.name}")
            system = systems[case_name]
            totals += _verify_raw_prefix(
                actual, expected_states, reference[i][pos], token, entry,
                _prefix_layout(system.data, system.model, pos), limits,
                policy["compiler_fidelity"]["logit_max_abs_error_max"],
                logits=is_logits, name=f"{case_name}/{ref_name}",
            )
    return totals


def _check_frozen_oracle_binding(ref: Path, env: dict, quality: dict, prompts: list[list[int]], steps: int):
    """Check the oracle tokens against the reference, and return the reference rows if they are present."""
    for row_idx, (prompt, row) in enumerate(zip(prompts, env["token_ids"], strict=True)):
        _check(len(row) == len(prompt) + steps - 1, "oracle token sequence length mismatch")
        for col_idx, tok in enumerate(row):
            _check_vocab_token(tok, context=f"env.token_ids[{row_idx}][{col_idx}]")
    _check(
        [row[-steps:] for row in env["token_ids"]] == quality["quantized_generation"],
        "oracle token decision mismatch against quality quantized_generation",
    )
    q_npz = ref / "quantized.npz"
    if q_npz.is_file():
        _check(
            _file_hash(q_npz) == quality["references"]["quantized.npz"],
            "reference quantized.npz hash mismatch",
        )
        reference = _reference_logits(q_npz, prompts, steps)
        for row_idx, (row, scores) in enumerate(zip(env["token_ids"], reference, strict=True)):
            _check(
                [int(np.argmax(score)) for score in scores] == row,
                f"oracle token decision mismatch vs quantized.npz prompt {row_idx}",
            )
        return reference
    bound_rows = quality.get("oracle_token_ids")
    _check(
        bound_rows is not None,
        "quality.json records no oracle token rows, so quantized.npz is required to check them",
    )
    _check(
        isinstance(bound_rows, list) and bound_rows == env["token_ids"],
        "oracle token decision mismatch against frozen quality.json",
    )
    return None


def verify_campaign_directory(
    root: Path,
    base: Path,
    *,
    src_root: Path | None = None,
    tests_root: Path | None = None,
    faults_harness: Path | None = None,
    require_raw_observations: bool = False,
    checkpoint_dir: Path | None = None,
    reference_sha256: dict | None = None,
) -> dict:
    """Verify complete campaign receipt directory using independent per-campaign readers.

    Raw observations are recomputed only against the frozen reference. A test that builds its own reference
    has to name that reference's digests in ``reference_sha256``, and the result then says so.
    """
    root = Path(root)
    base = Path(base)
    ref = base / "reference-v3-reporting-2a3472d"
    policy_path = base / "final-policy-g8-mixed.json"
    state_path = base / FROZEN_STATE_POLICY_NAME
    policy, policy_sha = _read_and_hash_json(policy_path, policy_path.name)
    _check(state_path.is_file(), f"missing state fidelity policy: {state_path}")
    limits, state_sha = _read_and_hash_json(state_path, state_path.name)
    quality, quality_sha = _read_and_hash_json(ref / "quality.json", "quality.json")
    tokens_doc, tokens_sha = _read_and_hash_json(ref / "tokens.json", "tokens.json")
    prompts = tokens_doc["tokens"]
    has_raw = (root / "raw").exists()
    if reference_sha256 is not None or require_raw_observations or has_raw:
        pins = FROZEN_REFERENCE_SHA256 if reference_sha256 is None else reference_sha256
        _check(set(pins) == set(FROZEN_REFERENCE_SHA256), "incomplete reference digests")
        _check(
            quality_sha == pins["quality.json"]
            and quality["references"]["quantized.npz"] == pins["quantized.npz"],
            "reference is not the frozen reference-v3-reporting-2a3472d",
        )
        _check(
            state_sha == pins[FROZEN_STATE_POLICY_NAME],
            "state fidelity policy does not match independently pinned digest",
        )
    _check(
        quality["passed"]
        and quality["checkpoint_identity"] == limits["checkpoint_identity"] == policy["checkpoint_identity"]
        and quality["quality"]["teacher_forced_greedy_agreement"] >= 0.80
        and quality["quality"]["mean_next_token_nll_increase"] <= 0.50
        and policy_sha == quality["policy_sha256"] == limits["parent_policy_sha256"]
        and tokens_sha == quality["references"]["tokens.json"],
        "changed frozen quality reference or policy",
    )

    if checkpoint_dir is not None:
        _verify_physical_checkpoint(checkpoint_dir, policy["checkpoint_identity"])

    legacy_summary = verify_legacy14_receipt(_read_json(root / "legacy14.json"), policy)
    env = _read_json(root / "environment.json")
    rebuild_data = _read_json(root / "rebuild.json")
    reference = _check_frozen_oracle_binding(ref, env, quality, prompts, policy["generation"]["max_tokens"])

    expected = []
    for i, (prompt, row) in enumerate(zip(prompts, env["token_ids"], strict=True)):
        for pos, value in enumerate(row):
            phase, step = ("teacher", pos) if pos < len(prompt) else ("decode", pos - len(prompt) + 1)
            expected.append((i, pos, phase, step, value))
    _check(env["raw_prefixes_rechecked"] == len(expected) * 2 == 104, "incomplete raw prefix recheck")

    greedy = verify_system_bundle("greedy", root, env, policy, src_root, rebuild_data)
    logits = verify_system_bundle("logits", root, env, policy, src_root, rebuild_data)
    other = verify_system_bundle("control", root, env, policy, src_root, rebuild_data)

    reports = {}
    for case, program, script in (
        ("native", greedy, "fidelity_validation"),
        ("diagnostic", logits, "fidelity_validation"),
        ("public", greedy, "vllm_validation"),
        ("alt", other, "repartition"),
    ):
        r = reports[case] = _read_json(root / f"{case}.json")
        _check(
            r["passed"] is True
            and r["deployment_sha256"] == program.manifest
            and r["policy_sha256"] == quality["policy_sha256"]
            and r["reference_report_sha256"] == quality_sha
            and r["checkpoint_identity"] == policy["checkpoint_identity"]
            and r["python_compiler"] == env["compiler"],
            f"candidate identity mismatch in {case}",
        )
        if tests_root is not None:
            script_path = tests_root / f"qwen35_{script}.py"
            if script_path.is_file():
                _check(r["harness_sha256"] == _file_hash(script_path), f"harness hash mismatch in {case}")
        if case in ("native", "diagnostic"):
            _check(r["state_policy_sha256"] == state_sha, f"state policy hash mismatch in {case}")

    work, native_errors, native_counts = verify_fidelity_receipt(reports["native"], expected, greedy, limits, logits=False)
    _, diag_errors, diag_counts = verify_fidelity_receipt(reports["diagnostic"], expected, logits, limits, logits=True)
    verify_public_receipt(
        reports["public"], greedy, work, prompts, quality, env, policy, src_root=src_root, tests_root=tests_root,
    )
    verify_faults_receipt(_read_json(root / "faults.json"), env, greedy, quality, work, harness_path=faults_harness)
    verify_alt_receipt(reports["alt"], expected, greedy, other, prompts, quality)

    if require_raw_observations:
        _check(has_raw, "raw prefix observations required but missing")
    if has_raw:
        _check(checkpoint_dir is not None, "raw verification requires checkpoint_dir")
        _check(reference is not None, "raw recomputation requires reference quantized.npz")
        counts = _verify_raw_prefix_artifacts(
            root, ref, reports, {"native": greedy, "diagnostic": logits}, expected, reference, quality, limits, policy,
        )
    else:
        counts = native_counts + diag_counts
    frozen = (
        quality["references"]["quantized.npz"] == FROZEN_REFERENCE_SHA256["quantized.npz"]
        and quality_sha == FROZEN_REFERENCE_SHA256["quality.json"]
        and state_sha == FROZEN_REFERENCE_SHA256[FROZEN_STATE_POLICY_NAME]
        and state_path.stat().st_size == FROZEN_STATE_POLICY_BYTES
    )

    public_steps = reports["public"]["steps"]
    return {
        "passed": True,
        "verification_mode": "raw_recomputed" if has_raw else "receipt_verified_without_raw_npz",
        # Without raw arrays, the counts below are what the receipts claim, not what was recomputed here.
        "counts_from": "raw_arrays" if has_raw else "receipt_claims",
        "frozen_reference": frozen,
        "raw_prefixes_recomputed": counts["prefixes"],
        "legacy14": legacy_summary,
        "prefixes": len(expected),
        "native": native_errors,
        "diagnostic": diag_errors,
        "cycles": max(t[0] for t in work),
        "public_steps": len(public_steps),
        "public_generated_ids": sum(len(x) for x in reports["public"]["generated_tokens"]),
        "public_input_words": public_steps[0]["host_io"]["input_words"],
        "public_zeroed_bytes": public_steps[0]["host_io"]["zeroed_bytes"],
        "public_receives": sum(step["links"]["receive_count"] for step in public_steps),
        "public_instructions_per_step": sum(t[1] for t in work),
        "control_steps": len(reports["alt"]["steps"]),
        "state_tensor_checks": counts["state_tensor_checks"],
        "reserved_region_checks": counts["reserved_region_checks"],
        "reserved_zero_bytes": counts["reserved_zero_bytes"] if has_raw else None,
        "vocabulary_scores": counts["vocabulary_scores"],
        "rebuild_assembly_files": sum(rebuild_data[k]["assembly_files"] for k in ("greedy", "logits", "control")),
        "quality": quality["quality"],
    }


def capture_campaign(
    root: Path,
    *,
    fresh_suffix: str = ".fresh",
) -> dict:
    """Verify and record rebuild digest metadata for a captured campaign directory."""
    root = Path(root)
    summary = {}
    for name in ("greedy", "logits", "control"):
        primary = root / f"{name}.json"
        witness_p = root / f"{name}.json.gz"
        fresh = root / f"{name}{fresh_suffix}.json.gz"
        summary[name] = rebuild_compare(primary, fresh, witness_primary=witness_p)
    return summary


def run_mutations(
    root: Path,
    base: Path,
    *,
    src_root: Path | None = None,
    tests_root: Path | None = None,
    faults_harness: Path | None = None,
) -> dict:
    """Inject all campaign negative controls and verify every breach is caught."""
    _ensure_import_paths(src_root, tests_root)
    from tspc.model_binding import execution_identity

    root = Path(root)
    base = Path(base)
    verify_campaign_directory(root, base, src_root=src_root, tests_root=tests_root, faults_harness=faults_harness)

    killed = {}
    with TemporaryDirectory(prefix="qwen6cd-mut-") as td:
        tmp = Path(td)
        for f in root.iterdir():
            if f.suffix in (".json", ".gz"):
                (tmp / f.name).write_bytes(f.read_bytes())

        def expect_kill(name: str, edits: dict[str, object]):
            saved = {fname: (tmp / fname).read_bytes() for fname in edits}
            try:
                for fname, fn in edits.items():
                    target = tmp / fname
                    if fname.endswith(".gz"):
                        obj = json.loads(gzip.decompress(target.read_bytes()))
                        fn(obj)
                        target.write_bytes(gzip.compress(json.dumps(obj, allow_nan=False).encode(), mtime=0))
                    else:
                        _mutate_json_file(target, fn)
                try:
                    verify_campaign_directory(
                        tmp, base, src_root=src_root, tests_root=tests_root, faults_harness=faults_harness,
                    )
                except (ValueError, AssertionError, KeyError) as exc:
                    msg = str(exc)
                    killed[name] = msg
                    return msg
                raise RuntimeError(f"mutation {name!r} survived verification")
            finally:
                for fname, blob in saved.items():
                    (tmp / fname).write_bytes(blob)

        def edit_greedy(fn):
            greedy_obj = _read_json(tmp / "greedy.json")
            fn(greedy_obj)
            (tmp / "greedy.json").write_text(json.dumps(greedy_obj, allow_nan=False))
            ghash = _file_hash(tmp / "greedy.json")
            ehash = execution_identity(greedy_obj)
            for case in ("native.json", "public.json", "faults.json"):
                _mutate_json_file(tmp / case, lambda d, h=ghash: d.update(deployment_sha256=h))
            _mutate_json_file(tmp / "greedy.binding.json", lambda d, h=ehash: d.update(execution_sha256=h))
            _mutate_json_file(tmp / "rebuild.json", lambda d, h=ghash: d["greedy"].update(primary=h))

        def expect_greedy_kill(name: str, fn):
            files = ("greedy.json", "native.json", "public.json", "faults.json", "greedy.binding.json", "rebuild.json")
            saved = {f: (tmp / f).read_bytes() for f in files}
            try:
                edit_greedy(fn)
                try:
                    verify_campaign_directory(
                        tmp, base, src_root=src_root, tests_root=tests_root, faults_harness=faults_harness,
                    )
                except (ValueError, AssertionError, KeyError) as exc:
                    killed[name] = str(exc)
                    return killed[name]
                raise RuntimeError(f"greedy mutation {name!r} survived")
            finally:
                for f, blob in saved.items():
                    (tmp / f).write_bytes(blob)

        # Structural & boundary controls
        expect_greedy_kill("authored_cut_owners", lambda d: d["decoder_pipeline"]["config"].update(owners=["manual"]))
        expect_kill("legacy14_altered_groups", {"legacy14.json": lambda d: d.update(source_stages=13)})
        expect_kill("legacy14_idle_stages", {
            "legacy14.json": lambda d: d.update(actual_stage_chips=[list(range(16)), *[[] for _ in range(13)]])})
        expect_kill("legacy14_altered_precision", {"legacy14.json": lambda d: d["precision_exceptions"].update(wte="f32")})
        expect_greedy_kill("empty_stage_rank", lambda d: d["decoder_pipeline"]["trace"]["ranks"][9].update(compute=0))
        expect_greedy_kill("relay_only_or_missing_layer", lambda d: d["decoder_pipeline"]["trace"]["ranks"][0].update(weights=[]))
        expect_greedy_kill("host_forwarding_boundary", lambda d: d["boundaries"].append({"src": 1, "dst": 2}))
        expect_greedy_kill("diagnostic_image_in_served_slot", lambda d: d.update(output_mode="full_logits"))
        expect_kill("swapped_deployment_digest", {"public.json": lambda d: d.update(deployment_sha256="0" * 64)})
        expect_kill("swapped_serving_binding", {"greedy.binding.json": lambda d: d.update(execution_sha256="0" * 64)})
        expect_kill("missing_link_capture", {"public.json": lambda d: d["steps"][5].pop("links")})
        expect_kill("extra_link_receive", {"public.json": lambda d: d["steps"][1]["links"].update(receive_count=999999)})
        missing_obs_msg = expect_kill("missing_worker_observation", {"public.json": lambda d: d["steps"][2].pop("host_io")})
        host_read_msg = expect_kill("observed_host_read_violation", {"public.json": lambda d: d["steps"][4]["host_io"].update(decision_words=5)})
        _check(missing_obs_msg != host_read_msg, "missing worker observation must fail with a distinct reason from host-read violation")
        expect_kill("mid_request_page_init", {"public.json": lambda d: d["steps"][1]["host_io"].update(page_zeroes=320)})
        expect_kill("omitted_worker_chip", {"public.json": lambda d: d["steps"][1]["chips"].pop()})
        expect_kill("idle_worker_chip", {"public.json": lambda d: d["steps"][0]["chips"][6].update(issued_instructions=0)})

        # Numerical, state, token, step & reference controls
        expect_kill("modified_weight_checkpoint", {"public.json": lambda d: d.update(checkpoint_identity="0" * 64)})
        expect_kill("missing_state_tensor", {"native.json": lambda d: d["prefixes"][-1]["states"].pop("l0_rec")})
        expect_kill("state_conv_over_bound", {"native.json": lambda d: d["prefixes"][0]["states"]["l0_conv"].update(max_abs_error=0.02)})
        expect_kill("state_rec_over_bound", {"native.json": lambda d: d["prefixes"][0]["states"]["l0_rec"].update(max_abs_error=0.004)})
        expect_kill("state_rel_l2_over_bound", {"native.json": lambda d: d["prefixes"][0]["states"]["l0_rec"].update(relative_l2_error=0.006)})
        expect_kill("wrong_public_token", {"public.json": lambda d: d["generated_tokens"][0].__setitem__(0, (d["generated_tokens"][0][0] + 1) % VOCAB_SIZE_PP16)})
        expect_kill("wrong_device_greedy_token", {"native.json": lambda d: d["prefixes"][0]["device_greedy"].update(token_id=d["prefixes"][0]["device_greedy"]["token_id"] + 1)})
        expect_kill("logit_drift_over_0_05", {"diagnostic.json": lambda d: d["prefixes"][0]["logits"].update(max_abs_error=0.051)})
        expect_kill("dropped_public_step", {"public.json": lambda d: d["steps"].pop()})
        expect_kill("dropped_decode_prefix", {"native.json": lambda d: d["prefixes"].pop()})
        expect_kill("replayed_prefix_position", {"public.json": lambda d: d["steps"][6].update(position=5)})
        expect_kill("missing_request_binding", {"public.json": lambda d: d["request_bindings"].pop()})
        expect_kill("substituted_reference_policy", {"public.json": lambda d: d.update(policy_sha256="0" * 64)})
        expect_kill("substituted_reference_report", {"native.json": lambda d: d.update(reference_report_sha256="0" * 64)})
        expect_kill("untouched_reserved_range_unchecked", {"native.json": lambda d: d.update(untouched_usable_cache_slots_checked=False)})
        expect_kill("stale_page_accepted", {"faults.json": lambda d: d["denied"].pop("stale")})
        expect_kill("reused_replica_after_fault", {"faults.json": lambda d: d["denied"].pop("retry")})
        expect_kill("wrong_relocated_decision", {"faults.json": lambda d: d["steps"][-1].update(decision=d["steps"][-1]["decision"] + 1)})
        expect_kill("changed_pp15_topology", {"alt.json": lambda d: d["steps"][0]["work"].pop()})
        expect_kill("missing_rebuild_assembly", {"rebuild.json": lambda d: d["greedy"].update(assembly_files=15)})

        # Expanded numerical, binding, and integrity controls
        expect_kill(
            "rebuild_zero_digests",
            {"rebuild.json": lambda d: d["greedy"].update(fresh="0" * 64, normalized_schedule="0" * 64)},
        )
        expect_kill(
            "rebuild_altered_fresh_assembly",
            {"greedy.fresh.json.gz": lambda fw: fw["assembly"].__setitem__(0, "f" * 64)},
        )
        nat_ref = _read_json(tmp / "native.json")
        ix = next(i for i, t in enumerate(nat_ref["prefixes"]) if t["prompt"] == 1 and t["position"] == 0)
        old_tok = _read_json(tmp / "environment.json")["token_ids"][1][0]
        expect_kill(
            "out_of_vocab_shared_token",
            {
                "native.json": lambda d: d["prefixes"][ix]["device_greedy"].update(token_id=VOCAB_SIZE_PP16 + 1),
                "environment.json": lambda d: d["token_ids"][1].__setitem__(0, VOCAB_SIZE_PP16 + 1),
                "alt.json": lambda d: d["steps"][ix].update(sampled=VOCAB_SIZE_PP16 + 1),
            },
        )
        wrong_tok = (old_tok + 1) % VOCAB_SIZE_PP16
        expect_kill(
            "in_vocab_shared_wrong_token",
            {
                "native.json": lambda d: d["prefixes"][ix]["device_greedy"].update(token_id=wrong_tok),
                "environment.json": lambda d: d["token_ids"][1].__setitem__(0, wrong_tok),
                "alt.json": lambda d: d["steps"][ix].update(sampled=wrong_tok),
            },
        )
        expect_kill(
            "reserved_range_nonzero_with_true_flag",
            {"native.json": lambda d: d["prefixes"][0]["reserved_ranges"][_EXPECTED_RESERVED_RANGES[0]].update(nonzero_bytes=1)},
        )

    return {"passed": True, "mutants_killed": len(killed), "reasons": killed}


def _build_campaign_impl(
    dest_root: Path,
    *,
    src_root: Path | None = None,
    tests_root: Path | None = None,
    checkpoint_identity: str = "a" * 64,
    extra_ref_hashes: dict | None = None,
) -> tuple[Path, Path]:
    _ensure_import_paths(src_root, tests_root)
    from tspc._links import verify_links
    from tspc.compilation import python_identity
    from tspc.contracts import digest
    from tspc.model_binding import execution_identity

    dest_root = Path(dest_root)
    base = dest_root / "base"
    ref = base / "reference-v3-reporting-2a3472d"
    receipts = dest_root / "receipts"
    ref.mkdir(parents=True)
    receipts.mkdir(parents=True)

    quant_spec = {
        "accumulator_bits": 32,
        "activation": "dynamic_symmetric_per_row",
        "activation_bits": 8,
        "activation_scaling": "square_rsqrt_f32",
        "group_axis": 1,
        "group_size": 8,
        "packing": "signed_low_even_nibble_v1",
        "resident_weight_bits": 8,
        "rounding": "nearest_even",
        "scale_dtype": "f32",
        "scheme": "symmetric",
        "version": 2,
        "weight_bits": 4,
    }
    prompts = [[10 + i + j for j in range(l)] for i, l in enumerate((17, 11, 18))]
    generated = [[100 + i, 101 + i, 102 + i] for i in range(3)]
    token_rows = [p[:-1] + g for p, g in zip(prompts, generated)]
    tokens_path = ref / "tokens.json"
    tokens_path.write_text(json.dumps({"tokens": prompts}))
    policy = {
        "version": 1,
        "profile": "test/w15",
        "layers": 24,
        "context": 32,
        "checkpoint_identity": checkpoint_identity,
        "quantization": quant_spec,
        "prompts": ["p0", "p1", "p2"],
        "generation": {"ignore_eos": True, "max_tokens": 3, "temperature": 0},
        "compiler_fidelity": {"greedy_agreement_min": 1.0, "logit_max_abs_error_max": 0.05},
    }
    policy_path = base / "final-policy-g8-mixed.json"
    policy_path.write_text(json.dumps(policy))
    pol_sha = _file_hash(policy_path)
    state_policy_path = base / "2026-12-qwen35-state-fidelity-policy.json"
    state_policy_path.write_text(json.dumps({
        "version": 1,
        "parent_policy_sha256": pol_sha,
        "checkpoint_identity": checkpoint_identity,
        "layers": 24,
        "state_tensors_per_prefix": 48,
        "relative_l2_error_max": 0.005,
        "max_abs_error_max": {"conv": 0.01, "rec": 0.003, "kpool": 0.015, "vpool": 0.015},
    }))
    state_sha = _file_hash(state_policy_path)
    refs_map = {"tokens.json": _file_hash(tokens_path), "quantized.npz": "b" * 64}
    if extra_ref_hashes and "quantized.npz" in extra_ref_hashes:
        refs_map["quantized.npz"] = extra_ref_hashes["quantized.npz"]
    quality_doc = {
        "passed": True,
        "checkpoint_identity": checkpoint_identity,
        "policy_sha256": pol_sha,
        "quantized_generation": generated,
        "oracle_token_ids": token_rows,
        "quality": {"teacher_forced_greedy_agreement": 0.85, "mean_next_token_nll_increase": 0.01},
        "references": refs_map,
    }
    if extra_ref_hashes and "state_references" in extra_ref_hashes:
        quality_doc["state_references"] = extra_ref_hashes["state_references"]
    quality_path = ref / "quality.json"
    quality_path.write_text(json.dumps(quality_doc))
    q_sha = _file_hash(quality_path)

    mlir_lines = ['module @opentsp_step {', '  func.func public @main() {']
    idx = 0
    for op, cnt in (
        ("read_rows", 3), ("kv_write", 12), ("state_read", 36), ("state_write", 36),
        ("paged_attention", 6), ("quantized_linear_dynamic", 186), ("rope_partial", 12),
    ):
        for _ in range(cnt):
            mlir_lines.append(f'    %v{idx} = "foo"() {{name = "opentsp.{op}"}} : () -> i32')
            idx += 1
    greedy_mlir = "\n".join([*mlir_lines, f'    %v{idx} = "foo"() {{name = "opentsp.vocab_argmax"}} : () -> i32', '    return', '  }', '}'])
    logits_mlir = "\n".join([*mlir_lines, '    return', '  }', '}'])
    renamed_mlir = re.sub(r"%v(?=[0-9]+\b)", "%temporary", greedy_mlir.replace("module @opentsp_step", "module @independent"))

    # Real field names with small widths, so that a raw fixture can hold every array it declares.
    model_spec = {
        "model_type": "qwen3_5_text", "num_hidden_layers": 24, "vocab_size": VOCAB_SIZE_PP16,
        "tie_word_embeddings": True, "num_key_value_heads": 2, "head_dim": 4, "linear_num_key_heads": 2,
        "linear_num_value_heads": 2, "linear_key_head_dim": 4, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4,
    }
    state_specs = {"conv": ([3, 3, 24], "f32"), "rec": ([3, 2, 4, 4], "f32"),
                   "kpool": ([64, 2, 4], "f16"), "vpool": ([64, 2, 4], "f16")}
    arg_specs = [[name, *state_specs[name.rsplit("_", 1)[1]], "state"] for name in _EXPECTED_STATES]
    tools = ["1" * 64, "2" * 64, "3" * 64]
    compiler_id = python_identity(src_root / "tspc" if src_root and (src_root / "tspc").is_dir() else SRC / "tspc")

    def make_system(name: str, mlir_text: str):
        num = 15 if name == "control" else 16
        prof = "test/w16" if name == "control" else "test/w15"
        mach_doc, mach_sha = _load_machine_doc(prof, src_root)
        topo = [[[c, 0], [c + 1, 1]] for c in range(num - 1)]
        c2c = mach_doc["c2c"]
        dispatch = []
        for c in range(num - 1):
            dispatch.append([c, 10, f"send {hex(c + 1)}, 0x0,"])
            dispatch.append([c + 1, 10 + c2c["link_latency_max"] + 10, f"receive {hex(c)}, 0x1,"])
        recvs, peak = verify_links([""] * num, topo, c2c, dispatch)
        link_info = {"receive_count": len(recvs), "receive_sha256": digest(sorted(recvs))}

        ranks = []
        for c in range(num):
            states_c = [f"l{i}_{s}" for i in range(24) if i % num == c for s in (("kpool", "vpool") if i % 4 == 3 else ("conv", "rec"))]
            weights_c = [f"l{i}_ln1" for i in range(24) if 1 + (i % (num - 1)) == c] + (["wte"] if c in (0, num - 1) else [])
            ranks.append({"chip": c, "first": c * 10, "end": (c + 1) * 10, "live_planes": 4, "compute": 100,
                          "weights": sorted(weights_c), "reads": sorted(states_c), "writes": sorted(states_c)})
        src_sha = sha256(mlir_text.encode()).hexdigest()
        ots_hashes = {f"stage.chip{c}.ots": f"{c:02x}" * 32 for c in range(num)}
        data = {
            "profile": prof,
            "checkpoint_identity": checkpoint_identity,
            "quantization": quant_spec,
            "output_mode": "full_logits" if name == "logits" else "greedy_id",
            "input_mode": "token_ids",
            "capacity": {"context": 32},
            "vocab_size": VOCAB_SIZE_PP16,
            "layers": 24,
            "boundaries": [],
            "stages": [{"stage_id": 0, "axes": [{"name": "tp", "size": 1}], "phys_chips": list(range(num))}],
            "templates": {"t0": {"arg_specs": arg_specs}},
            "slots": 64,
            "state_slots": 2,
            "page_size": 16,
            "dp_replicas": 1,
            "required_capabilities": ["synchronous_decoder_pipeline_v2"],
            "artifacts": {"stage.l0.mlir": src_sha, **ots_hashes},
            "decoder_pipeline": {
                "version": 2,
                "source": src_sha,
                "tools": tools,
                "config": {"ranks": num, "stages": num, "policy": "device-resident", "owners": []},
                "trace": {**link_info, "peak_fifo": peak, "ranks": ranks},
            },
        }
        (receipts / f"{name}.json").write_text(json.dumps(data))
        (receipts / f"{name}.binding.json").write_text(json.dumps({
            "version": 1, "model_spec": model_spec, "execution_sha256": execution_identity(data),
        }))
        if name != "control":
            (receipts / f"{name}.mlir.gz").write_bytes(gzip.compress(mlir_text.encode(), mtime=0))
        witness = {
            "machine": {"profile": prof, "sha256": mach_sha},
            "quantized_projection_count": 186,
            "quantized_integer_mxm_count": 577536,
            "stage_chips": list(range(num)),
            "cuts": [[r["end"], r["live_planes"]] for r in ranks],
            "assembly": [ots_hashes[f"stage.chip{c}.ots"] for c in range(num)],
            "state_homes": {s: [r["chip"]] for r in ranks for s in r["writes"]},
            "topology": topo,
            "link_dispatch": dispatch,
            "plane_hops": len(recvs),
            "timing_table": {"schedule_end": 1000, "chip_end": [1000] * num},
        }
        witness_bytes = gzip.compress(json.dumps(witness).encode(), mtime=0)
        (receipts / f"{name}.json.gz").write_bytes(witness_bytes)
        (receipts / f"{name}.fresh.json.gz").write_bytes(witness_bytes)
        return data, link_info, recvs, witness

    g_data, g_links, g_recvs, _ = make_system("greedy", greedy_mlir)
    l_data, l_links, _, _ = make_system("logits", logits_mlir)
    c_data, c_links, _, _ = make_system("control", renamed_mlir)

    rebuild = {
        k: rebuild_compare(
            receipts / f"{k}.json",
            receipts / f"{k}.fresh.json.gz",
            witness_primary=receipts / f"{k}.json.gz",
        )
        for k in ("greedy", "logits", "control")
    }
    (receipts / "rebuild.json").write_text(json.dumps(rebuild))

    (receipts / "legacy14.json").write_text(json.dumps({
        "passed": True,
        "cost_only": False,
        "realized_layers": 24,
        "source_layers": 24,
        "source_stages": 14,
        "physical_pipeline_partitions": 16,
        "tensor_parallelism": 1,
        "profile": "test/w15",
        "checkpoint_identity": checkpoint_identity,
        "quantization": quant_spec,
        "precision_exceptions": {"wte": "f16"},
        "actual_stage_chips": [[0, 1], *[[i] for i in range(2, 14)], [14, 15]],
    }))

    env = {
        "compiler": compiler_id,
        "tools": tools,
        "tokenizer": "e" * 64,
        "token_ids": token_rows,
        "raw_prefixes_rechecked": 104,
    }
    (receipts / "environment.json").write_text(json.dumps(env))

    chips16 = [{"physical_chip": c, "stage": c, "cycles": 1000, "issued_instructions": 50} for c in range(16)]
    states_zero = {s: {"max_abs_error": 0.0, "relative_l2_error": 0.0} for s in _EXPECTED_STATES}
    reserved_zero = {r: {"nonzero_bytes": 0} for r in _EXPECTED_RESERVED_RANGES}
    native_prefixes, diag_prefixes, alt_steps = [], [], []
    for i, row in enumerate(token_rows):
        all_inputs = prompts[i] + generated[i]
        for pos, val in enumerate(row):
            phase, j = ("teacher", pos) if pos < len(prompts[i]) else ("decode", pos - len(prompts[i]) + 1)
            native_prefixes.append({
                "passed": True, "prompt": i, "position": pos, "phase": phase, "reference_step": j,
                "links": g_links, "chips": chips16,
                "device_greedy": {"greedy_agreement": True, "token_id": val},
                "states": deepcopy(states_zero),
                "reserved_ranges": deepcopy(reserved_zero),
            })
            diag_prefixes.append({
                "passed": True, "prompt": i, "position": pos, "phase": phase, "reference_step": j,
                "links": l_links, "chips": chips16,
                "logits": {"max_abs_error": 1e-6, "greedy_agreement": True},
                "states": deepcopy(states_zero),
                "reserved_ranges": deepcopy(reserved_zero),
            })
            alt_steps.append({
                "prompt": i, "position": pos, "token": all_inputs[pos], "sampled": val,
                "work": [10] * 15, "links": c_links, "cycles": 1100,
            })

    common_meta = {
        "passed": True,
        "policy_sha256": pol_sha,
        "reference_report_sha256": q_sha,
        "checkpoint_identity": checkpoint_identity,
        "python_compiler": compiler_id,
    }
    harness_map = {}
    if tests_root is not None:
        for report_name, script_name in (
            ("native", "fidelity_validation"),
            ("diagnostic", "fidelity_validation"),
            ("public", "vllm_validation"),
            ("alt", "repartition"),
        ):
            sp = tests_root / f"qwen35_{script_name}.py"
            if sp.is_file():
                harness_map[report_name] = _file_hash(sp)

    (receipts / "native.json").write_text(json.dumps({
        **common_meta,
        "harness_sha256": harness_map.get("native", "f" * 64),
        "state_policy_sha256": state_sha,
        "deployment_sha256": rebuild["greedy"]["primary"],
        "scope": "qwen.generated16.native",
        "full_logits_checked": False,
        "status": "complete",
        "output_mode": "greedy_id",
        "actual_iss_chips": 16,
        "layers": 24,
        "vocab": VOCAB_SIZE_PP16,
        "untouched_usable_cache_slots_checked": True,
        "prefixes": native_prefixes,
    }))
    (receipts / "diagnostic.json").write_text(json.dumps({
        **common_meta,
        "harness_sha256": harness_map.get("diagnostic", "f" * 64),
        "state_policy_sha256": state_sha,
        "deployment_sha256": rebuild["logits"]["primary"],
        "scope": "qwen.generated16.logits",
        "full_logits_checked": True,
        "status": "complete",
        "output_mode": "full_logits",
        "actual_iss_chips": 16,
        "layers": 24,
        "vocab": VOCAB_SIZE_PP16,
        "untouched_usable_cache_slots_checked": True,
        "prefixes": diag_prefixes,
    }))
    (receipts / "alt.json").write_text(json.dumps({
        **common_meta,
        "harness_sha256": harness_map.get("alt", "f" * 64),
        "deployment_sha256": rebuild["control"]["primary"],
        "scope": "qwen.renamed15.control",
        "original_source": g_data["decoder_pipeline"]["source"],
        "source": c_data["decoder_pipeline"]["source"],
        "steps": alt_steps,
    }))

    req_prompts = [*prompts, prompts[0]]
    req_gen = [*generated, generated[0]]
    observed_outputs = []
    bindings = []
    public_steps = []
    for ridx, (pr, gr) in enumerate(zip(req_prompts, req_gen)):
        ext_id = f"ext-{ridx}"
        int_id = f"int-{ridx}"
        observed_outputs.append({
            "request_id": ext_id, "finished": True, "prompt_token_ids": pr,
            "candidates": [{"token_ids": gr, "finish_reason": "length"}],
        })
        bindings.append({"external_id": ext_id, "internal_id": int_id, "prompt_token_ids": pr})
        stream = pr + gr
        length = len(stream) - 1
        for pos in range(length):
            emits = pos >= length - 3
            public_steps.append({
                "request": int_id,
                "position": pos,
                "block_table": [1] if pos < 16 else [1, 2],
                "consumed": stream[pos],
                "emits_token": emits,
                "sampled": [stream[pos + 1]] if emits else [],
                "chips": chips16,
                "cycles": 1000,
                "links": g_links,
                "host_io": {
                    "word_bytes": 320,
                    "decision_words": 4,
                    "input_words": 22220,
                    "zeroed_bytes": 1024 if pos == 0 else 0,
                    "page_zeroes": 1024 if len(public_steps) == 0 else 0,
                    "address_sha256": "1" * 64,
                },
            })
    sources = {}
    if src_root is not None:
        tdir = tests_root or (src_root / "tests")
        for mod_name in (
            "qwen35_device_io", "qwen35_generated", "tspc.decoder", "tspc.runtime",
            "opentsp_adapters.compiled_chip", "opentsp_adapters._serving_models",
        ):
            p = (tdir if "." not in mod_name else src_root) / (mod_name.replace(".", "/") + ".py")
            if p.is_file():
                sources[mod_name] = {"path": str(p), "sha256": _file_hash(p)}

    (receipts / "public.json").write_text(json.dumps({
        **common_meta,
        "harness_sha256": harness_map.get("public", "f" * 64),
        "deployment_sha256": rebuild["greedy"]["primary"],
        "scope": "qwen.generated16.public",
        "actual_iss_chips": 16,
        "layers": 24,
        "vocab": VOCAB_SIZE_PP16,
        "profile": "test/w15",
        "engine": "vllm",
        "engine_version": "0.32.0",
        "host_model_numerics": False,
        "sdk_contract_controls": {"passed": True, "skipped": [], "tests_run": 5},
        "loaded_allocations": [list(range(16))],
        "plugin_allowlist": ["opentsp"],
        "cpu_tokenizer": {
            "serialized_sha256": env["tokenizer"],
            "checked_texts": [*policy["prompts"], "t3", "t4", "t5", "t6", "t7"],
            "checked_ids": [*prompts, [1], [2], [3], [4], [5]],
        },
        "observed_outputs": observed_outputs,
        "generated_tokens": req_gen,
        "finish_reasons": ["length"] * 4,
        "request_bindings": bindings,
        "steps": public_steps,
        "sources": sources,
    }))

    fault_steps = [
        {
            "pages": [1] if i < 16 else [2, 1],
            "links": g_links,
            "decision": token_rows[0][i],
            "work": [50] * 16,
        }
        for i in range(17)
    ]
    (receipts / "faults.json").write_text(json.dumps({
        "scope": "qwen.generated16.faults",
        "passed": True,
        "deployment_sha256": rebuild["greedy"]["primary"],
        "compiler": env["compiler"],
        "reference": refs_map["quantized.npz"],
        "harness_sha256": "9" * 64,
        "steps": fault_steps,
        "denied": {k: f"denied-{k}" for k in (
            "null", "overflow", "stale", "cleared", "alias", "missing", "changed", "replay", "retry", "reset"
        )},
        "fault_work": [50] * 16,
        "omitted": list(g_recvs[0]),
        "failure": "incomplete or unexpected inter-chip receive trace",
    }))
    return receipts, base


def build_synthetic_campaign(dest_root: Path, *, src_root: Path | None = None, tests_root: Path | None = None) -> tuple[Path, Path]:
    """Build a self-contained schema-faithful campaign receipt fixture for offline contract testing."""
    return _build_campaign_impl(dest_root, src_root=src_root, tests_root=tests_root)


def build_raw_campaign_fixture(
    dest_root: Path,
    *,
    src_root: Path | None = None,
    tests_root: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Build a schema-faithful campaign fixture backed by a real QuantizedCheckpoint and raw .npz artifacts."""
    _ensure_import_paths(src_root, tests_root)
    from tspc.quantization import QuantizationSpec
    from tspc.quantized_checkpoint import QuantizedCheckpoint, prepare_checkpoint

    dest_root = Path(dest_root)
    ckpt_dir = dest_root / "checkpoint"
    rng = np.random.default_rng(17)
    qspec = QuantizationSpec(
        version=2, weight_bits=4, activation_bits=8, resident_weight_bits=8,
        accumulator_bits=32, group_size=8, group_axis=1, scheme="symmetric",
        activation="dynamic_symmetric_per_row", activation_scaling="square_rsqrt_f32",
        rounding="nearest_even", packing="signed_low_even_nibble_v1", scale_dtype="f32",
    )
    tensors = {
        "l0_wq": rng.normal(0.0, 0.05, (8, 8)).astype(np.float32),
        "wte": rng.normal(0.0, 0.05, (16, 8)).astype(np.float32),
    }
    prepare_checkpoint(
        ckpt_dir, tensors, {"l0_wq": None}, qspec,
        provenance={"source": "raw_campaign_fixture"}, exception_dtypes={"wte": "f16"},
    )
    ckpt = QuantizedCheckpoint(ckpt_dir)

    receipts, base = _build_campaign_impl(
        dest_root / "campaign",
        src_root=src_root,
        tests_root=tests_root,
        checkpoint_identity=ckpt.identity,
    )
    ref = base / "reference-v3-reporting-2a3472d"
    states_dir = ref / "states"
    states_dir.mkdir(parents=True, exist_ok=True)
    raw_native = receipts / "raw" / "native"
    raw_diag = receipts / "raw" / "diagnostic"
    raw_native.mkdir(parents=True, exist_ok=True)
    raw_diag.mkdir(parents=True, exist_ok=True)

    prompts = _read_json(ref / "tokens.json")["tokens"]
    env = _read_json(receipts / "environment.json")
    token_rows = env["token_ids"]

    # The served deployment and the diagnostic one hold the same states.
    data = _read_json(receipts / "greedy.json")
    model = _read_json(receipts / "greedy.binding.json")["model_spec"]

    logits_dict = {}
    for i, (prompt, row) in enumerate(zip(prompts, token_rows, strict=True)):
        rows = np.zeros((len(row), VOCAB_SIZE_PP16), dtype=np.float32)
        rows[np.arange(len(row)), row] = 5.0
        logits_dict[f"logits_{i}"] = rows[:len(prompt)]
        logits_dict[f"generation_logits_{i}"] = rows[len(prompt) - 1:]
    q_npz = ref / "quantized.npz"
    np.savez_compressed(q_npz, **logits_dict)
    q_npz_sha = _file_hash(q_npz)

    state_refs = {}
    native_doc = _read_json(receipts / "native.json")
    diag_doc = _read_json(receipts / "diagnostic.json")
    idx = 0
    for i, (prompt, row) in enumerate(zip(prompts, token_rows, strict=True)):
        for pos, tok in enumerate(row):
            phase, j = ("teacher", pos) if pos < len(prompt) else ("decode", pos - len(prompt) + 1)
            layout, unused = _prefix_layout(data, model, pos)
            wanted = {s: np.full(shape, 0.25, dtype) for s, (shape, dtype) in layout.items()}
            # Small nonzero errors, so that a receipt of zeros is not the right answer.
            got = {s: array.copy() for s, array in wanted.items()}
            got["l0_rec"].flat[-1] += 2.0**-12
            zeros = {r: np.zeros(shape, dtype) for r, (shape, dtype) in unused.items()}
            scores = (logits_dict[f"logits_{i}"][pos] if phase == "teacher" else
                      logits_dict[f"generation_logits_{i}"][j]).copy()
            scores[tok] += 2.0**-20
            ref_name = f"{phase}-{i}-{j}.npz"
            np.savez(states_dir / ref_name, **wanted)
            state_refs[ref_name] = _file_hash(states_dir / ref_name)
            for doc, folder, payload in ((native_doc, raw_native, {"sampled_token_ids": np.array([tok], np.int32)}),
                                         (diag_doc, raw_diag, {"logits": scores})):
                np.savez_compressed(folder / f"actual-{ref_name}", **payload, **got, **zeros)
                doc["prefixes"][idx].update(
                    actual_sha256=_file_hash(folder / f"actual-{ref_name}"),
                    states={s: _state_error(got[s], wanted[s]) for s in layout},
                    reserved_ranges={r: {"bytes": a.nbytes, "nonzero_bytes": 0} for r, a in zeros.items()},
                )
            diag_doc["prefixes"][idx]["logits"]["max_abs_error"] = float(scores[tok]) - 5.0
            idx += 1

    qpath = ref / "quality.json"
    qdoc = _read_json(qpath)
    qdoc["references"]["quantized.npz"] = q_npz_sha
    qdoc["state_references"] = state_refs
    qpath.write_text(json.dumps(qdoc))
    new_q_sha = _file_hash(qpath)

    for doc_path, doc in (
        (receipts / "native.json", native_doc),
        (receipts / "diagnostic.json", diag_doc),
    ):
        doc["reference_report_sha256"] = new_q_sha
        doc_path.write_text(json.dumps(doc))
    for cname in ("public.json", "alt.json"):
        _mutate_json_file(receipts / cname, lambda d, h=new_q_sha: d.update(reference_report_sha256=h))
    _mutate_json_file(receipts / "faults.json", lambda d, h=q_npz_sha: d.update(reference=h))

    return receipts, base, ckpt_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--src", type=Path, default=None)
    parser.add_argument("--tests", type=Path, default=None)
    parser.add_argument("--faults-harness", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--require-raw", action="store_true")
    parser.add_argument("--mutate", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    summary = verify_campaign_directory(
        args.dir,
        args.base,
        src_root=args.src,
        tests_root=args.tests,
        faults_harness=args.faults_harness,
        require_raw_observations=args.require_raw,
        checkpoint_dir=args.checkpoint,
        reference_sha256=FROZEN_REFERENCE_SHA256,
    )
    if args.mutate:
        summary["mutations"] = run_mutations(
            args.dir, args.base, src_root=args.src, tests_root=args.tests, faults_harness=args.faults_harness,
        )
    text = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.json_out is not None:
        args.json_out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
