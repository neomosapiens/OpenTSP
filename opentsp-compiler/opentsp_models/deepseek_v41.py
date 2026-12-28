"""Model definition (not compiler code): DeepSeek-V4.1-Flash (`deepseek_v41`) as a tspc step function.

Matches DeepSeek's official reference (`inference/model.py` + `dsv41_anchor.py` exact semantics) in TSP forms:
  - Hyper-Connections (mHC): RMS-normalized `hc_mixes` -> `hc_split_sinkhorn` (sigmoid pre/post, row-softmax +
    eps, 20-step alternating Sinkhorn normalization) -> `hc_pre` / `hc_post`;
  - Engram (optional, per `engram_layer_ids` & `include_engram`): host computes n-gram hashes & dequantizes the
    table lookup (`l{l}_eng_emb`), chip runs `eng_wkv`, normalized dot-product gate with signed sqrt, and adds into
    the HC residual stream before the block;
  - Sliding-Window Attention (`compress_ratio == 0`): `ops.kv_write` into per-layer `wpool` (`[window_size, 1, D]`)
    + `ops.attn_pool_sink` + inverse `ops.rope_interleaved`, followed by grouped `wo_a0..g-1` -> `wo_b`;
  - Sparse MLA (`compress_ratio > 0`):
    * `kv_source` layers run `Compressor` (`ratio == 1` plain norm(wkv), `ratio > 1` softmax-gated ring pooling via
      `ops.state_read` / `ops.state_write`), apply compressed RoPE, and `ops.kv_write` into shared `cpool`
      (`[S + 1, 1, D]`, slot `S` is a permanently masked sink slot for incomplete groups);
    * `index_source` layers write rotated `ik` (when `owns_k`) into `ikpool` (`[S + 1, 1, index_head_dim]`) via
      `ops.state_write`, score `iq` against `ikpool[:S, 0, :]`, apply causal `clive` mask, optional two-level
      `candidate_source` block pre-filtering via `ops.topk_mask`, and final `ops.topk_mask` -> `cmask`;
    * Consumers attend over both `wpool` and shared `cpool` simultaneously via `ops.dual_attn_pool_sink`;
  - MoE: `sqrtsoftplus` / `sigmoid` / `softmax` router, `ops.topk_mask(scores + gate_bias, k)`, optional
    renormalization, `route_scale`, `ops.moe_ffn(..., pre_scale=True, round_f16=self.f16)` with SwiGLU clamp,
    plus dense shared expert (`sh_w1`, `sh_w3`, `sh_w2`).

`f16=True` rounds matrix-product operands to f16 (matching the OpenTSP MXM); `f16=False` runs in pure fp32.
"""
from dataclasses import dataclass, replace
import glob
import json
import math
import os

import numpy as np
import torch

from tspc import ops
from opentsp_models.matrix import linear
from opentsp_models.spec import Fields
from opentsp_models.weights import first_experts, fitting, plain, refuse_unread, shaped

# The values of the fields that the model does not read but depends on.
_FIXED = dict(q_head_norm=False, hc_pre_from_prev_sublayer=True, attention_bias=False, hidden_act="silu",
              moe_layer_freq=1, first_k_dense_replace=0, n_group=1, topk_group=1, topk_method="noaux_tc",
              mlp_bias=False, router_jitter_noise=0.0, output_router_logits=False, tie_word_embeddings=False)
# Fields of parts that the text model does not compute, storage types, and capacities.
_APART = ("vision_", "image_", "dspark_", "n_mtp_layers", "num_nextn_predict_layers", "max_batch_size", "max_seq_len",
          "max_position_embeddings", "expert_dtype", "quantization_config", "num_key_value_heads", "auto_map",
          "aux_loss_alpha", "seq_aux", "ep_size", "router_aux_loss_coef")

_FP4_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def dequant_fp8(w: torch.Tensor, s: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Dequantize FP8 weight [N, K] + block e8m0 scale [ceil(N/b), ceil(K/b)] -> fp32 [N, K]."""
    n_out, k_in = w.shape
    ob = max(1, (n_out + s.shape[0] - 1) // s.shape[0]) if s.shape[0] > 0 else block
    ib = max(1, (k_in + s.shape[1] - 1) // s.shape[1]) if s.shape[1] > 0 else block
    sf = s.float().repeat_interleave(ob, 0)[:n_out].repeat_interleave(ib, 1)[:, :k_in]
    return w.float() * sf


def dequant_fp4(w: torch.Tensor, s: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Dequantize packed FP4 e2m1 [N, K//2] (low nibble = even elem) + e8m0 scale [N, K//block] -> fp32 [N, K]."""
    u = w.view(torch.uint8)
    table = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=u.device)
    vals = torch.stack([table[(u & 0x0F).long()], table[((u >> 4) & 0x0F).long()]], dim=-1).flatten(-2)
    return vals * s.float().repeat_interleave(block, 1)


@dataclass(frozen=True)
class Carried:
    """What the layers behind a stage border read of the layers before it, besides the residual streams.

    The compressed rows of a source layer travel, not its pools: a stage that reads them keeps a pool of its own and
    writes the same rows into it.
    """
    kv_ratio: int | None = None         # a compressed KV row, of a source with this ratio
    index_ratio: int | None = None      # the row of its index keys
    mask: bool = False                  # the selection of the last index source
    candidates: bool = False            # the blocks that the candidate source kept


@dataclass
class Spec:
    vocab: int = 129280
    dim: int = 1024
    moe_inter: int = 1024
    layers: int = 5
    layer_ids: tuple[int, ...] = (0, 1, 2, 3, 4)
    heads: int = 16
    experts: int = 8
    shared_experts: int = 1
    activated_experts: int = 2
    score_func: str = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    q_lora_rank: int = 256
    head_dim: int = 128
    rope_head_dim: int = 32
    eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 256
    window_size: int = 128
    compress_ratios: tuple[int, ...] = (0, 2, 2, 1, 1)
    kv_source_layers: tuple[int, ...] = (1, 3)
    index_source_layers: tuple[int, ...] = (1, 3)
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40.0
    beta_fast: int = 32
    beta_slow: int = 1
    index_heads: int = 16
    index_head_dim: int = 64
    index_topk: int = 64
    candidate_source_layer: int = -1
    uses_candidates_layers: tuple[int, ...] = ()
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    include_engram: bool = True
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()
    engram_max_ngram_size: int = 1
    engram_vocab_size: int = 0
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 0
    received: Carried | None = None     # of a stage behind a border; without it, x is the embedding
    sent: Carried | None = None         # of a stage before a border; without it, the streams are merged for the head
    stored_layers: int = 0        # what the checkpoint of the configuration holds, also when this is a slice of it;
    stored_experts: int = 0       # 0: not known

    @classmethod
    def from_config(
        cls,
        cfg: dict,
        layers: int | None = None,
        layer_ids: tuple[int, ...] | list[int] | None = None,
        experts: int | None = None,
        include_engram: bool = True,
    ) -> "Spec":
        """Build a `Spec` from either `inference/config.json` (`ModelArgs`) or HF `config.json`."""
        cfg = Fields(cfg)
        c = Fields(cfg["text_config"]) if "text_config" in cfg else cfg
        n_total = int(c["num_hidden_layers" if c.get("num_hidden_layers") is not None else "n_layers"])
        if layer_ids is not None:
            lids = tuple(int(i) for i in layer_ids)
        elif layers is not None:
            lids = tuple(range(int(layers)))
        else:
            lids = tuple(range(n_total))
        orig_to_local = {orig: loc for loc, orig in enumerate(lids)}

        full_ratios = tuple(int(x) for x in c.get("compress_ratios", (0,) * n_total))
        local_ratios = tuple(full_ratios[orig] for orig in lids)

        orig_kv_srcs = tuple(int(x) for x in c.get("kv_source_layers", c.get("kv_source_layer_ids", ())))
        local_kv_srcs = tuple(orig_to_local[orig] for orig in orig_kv_srcs if orig in orig_to_local)

        orig_idx_srcs = tuple(int(x) for x in c.get("index_source_layers", c.get("index_source_layer_ids", ())))
        local_idx_srcs = tuple(orig_to_local[orig] for orig in orig_idx_srcs if orig in orig_to_local)

        orig_cand_src = int(c.get("candidate_source_layer", c.get("candidate_source_layer_id", -1)))
        local_cand_src = orig_to_local.get(orig_cand_src, -1)
        uses_cand_local = tuple(
            loc for loc, orig in enumerate(lids)
            if loc in local_idx_srcs and 0 <= orig_cand_src < orig
        )

        orig_eng_layers = tuple(int(x) for x in c.get("engram_layer_ids", ()))
        orig_eng_num_emb = tuple(int(x) for x in c.get("engram_num_embeddings", ()))
        eng_emb_by_orig = dict(zip(orig_eng_layers, orig_eng_num_emb))
        if include_engram:
            local_eng_layers = tuple(orig_to_local[orig] for orig in orig_eng_layers if orig in orig_to_local)
            local_eng_num_emb = tuple(eng_emb_by_orig[lids[loc]] for loc in local_eng_layers if lids[loc] in eng_emb_by_orig)
        else:
            local_eng_layers = ()
            local_eng_num_emb = ()

        rope_scaling = Fields(c.get("rope_scaling") or {})
        orig_seq = int(c.get("original_seq_len", rope_scaling.get("original_max_position_embeddings", 0)))
        rope_factor = float(c.get("rope_factor", rope_scaling.get("factor", 40.0)))
        beta_fast = int(c.get("beta_fast", rope_scaling.get("beta_fast", 32)))
        beta_slow = int(c.get("beta_slow", rope_scaling.get("beta_slow", 1)))

        n_experts = int(c.get("n_routed_experts", 8))
        if experts is not None:
            n_experts = int(experts)

        spec = cls(
            vocab=int(c.get("vocab_size", 129280)),
            dim=int(c.get("dim", c.get("hidden_size", 1024))),
            moe_inter=int(c.get("moe_inter_dim", c.get("moe_intermediate_size", 1024))),
            layers=len(lids),
            layer_ids=lids,
            heads=int(c.get("n_heads", c.get("num_attention_heads", 16))),
            experts=n_experts,
            shared_experts=int(c.get("n_shared_experts", 1)),
            activated_experts=int(c.get("n_activated_experts", c.get("num_experts_per_tok", 2))),
            score_func=str(c.get("score_func", c.get("scoring_func", "sqrtsoftplus"))),
            gate_temp=float(c.get("gate_temp", 1.0)),
            norm_topk_prob=bool(c.get("norm_topk_prob", True)),
            route_scale=float(c.get("route_scale", c.get("routed_scaling_factor", 1.0))),
            swiglu_limit=float(c.get("swiglu_limit", 0.0)),
            q_lora_rank=int(c.get("q_lora_rank", 256)),
            head_dim=int(c.get("head_dim", 128)),
            rope_head_dim=int(c.get("rope_head_dim", c.get("qk_rope_head_dim", 32))),
            eps=float(c.get("norm_eps", c.get("rms_norm_eps", 1e-20))),
            o_groups=int(c.get("o_groups", 8)),
            o_lora_rank=int(c.get("o_lora_rank", 256)),
            window_size=int(c.get("window_size", c.get("sliding_window", 128))),
            compress_ratios=local_ratios,
            kv_source_layers=local_kv_srcs,
            index_source_layers=local_idx_srcs,
            compress_rope_theta=float(c.get("compress_rope_theta", 40000.0)),
            original_seq_len=orig_seq,
            rope_theta=float(c.get("rope_theta", 10000.0)),
            rope_factor=rope_factor,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            index_heads=int(c.get("index_n_heads", 16)),
            index_head_dim=int(c.get("index_head_dim", 64)),
            index_topk=int(c.get("index_topk", 64)),
            candidate_source_layer=local_cand_src,
            uses_candidates_layers=uses_cand_local,
            candidate_topk_blocks=int(c.get("candidate_topk_blocks", 0)),
            candidate_block_size=int(c.get("candidate_block_size", 0)),
            hc_mult=int(c.get("hc_mult", 4)),
            hc_sinkhorn_iters=int(c.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(c.get("hc_eps", 1e-6)),
            include_engram=include_engram,
            engram_layer_ids=local_eng_layers,
            engram_num_embeddings=local_eng_num_emb,
            engram_max_ngram_size=int(c.get("engram_max_ngram_size", 1)),
            engram_vocab_size=int(c.get("engram_vocab_size", 0)),
            engram_n_heads=int(c.get("engram_n_heads", 0)),
            engram_head_dim=int(c.get("engram_head_dim", 0)),
            engram_pad_id=int(c.get("engram_pad_id", c.get("engram_pad_token_id", 2))),
            engram_compressed_vocab_size=int(c.get("engram_compressed_vocab_size", 0)),
            stored_layers=n_total + int(c.get("n_mtp_layers", c.get("num_nextn_predict_layers")) or 0),
            stored_experts=int(c.get("n_routed_experts", 8)),
        )
        for fields in {id(cfg): cfg, id(c): c}.values():
            fields.finish(_FIXED, _APART)
        rope_scaling.finish(dict(type="yarn", rope_type="yarn", mscale=1.0, mscale_all_dim=1.0))
        if spec.score_func not in ("sqrtsoftplus", "softmax", "sigmoid"):
            raise ValueError(f"deepseek_v41: score function {spec.score_func}")
        if spec.shared_experts != 1:
            raise ValueError("deepseek_v41: exactly one shared expert is supported")
        return spec

    def carried(self, border):
        """What the layers from `border` on read of the earlier ones."""
        def last(layers):
            return max((l for l in layers if l < border), default=None)
        def read(consumers, sources):
            """Whether a consumer behind the border comes before the next source."""
            return any(l in consumers and not any(border <= k <= l for k in sources) for l in range(border, self.layers))
        indexed = [l for l in self.kv_source_layers if l in self.index_source_layers]
        compressed = [l for l in range(self.layers) if self.compress_ratios[l] > 0]
        kv, index = last(self.kv_source_layers), last(indexed)
        return Carried(
            kv_ratio=self.compress_ratios[kv] if kv is not None and read(compressed, self.kv_source_layers) else None,
            index_ratio=self.compress_ratios[index]
            if index is not None and read([l for l in self.index_source_layers if l not in indexed], indexed) else None,
            mask=last(self.index_source_layers) is not None and read(compressed, self.index_source_layers),
            candidates=0 <= self.candidate_source_layer < border
            and any(l >= border for l in self.uses_candidates_layers))

    def border_parts(self, carried, S):
        """(name, width) of the values that cross a border."""
        parts = [("streams", self.hc_mult * self.dim), ("mix", self.hc_mult)]
        parts += [("row", self.head_dim)] * (carried.kv_ratio is not None)
        parts += [("index_row", self.index_head_dim)] * (carried.index_ratio is not None)
        return parts + [("cmask", S + 1)] * carried.mask + [("cands", S)] * carried.candidates

    def stage(self, first, end):
        """The specification of the layers [first, end) as one stage of this model."""
        return replace(self.select(range(first, end)), received=self.carried(first) if first else None,
                       sent=self.carried(end) if end < self.layers else None)

    def select(self, layers):
        """The specification of the given layers of this one, in this order. A layer may be repeated."""
        def at(chosen):
            return tuple(i for i, l in enumerate(layers) if l in chosen)
        engram = dict(zip(self.engram_layer_ids, self.engram_num_embeddings))
        return replace(
            self, layers=len(layers), layer_ids=tuple(self.layer_ids[l] for l in layers),
            compress_ratios=tuple(self.compress_ratios[l] for l in layers),
            kv_source_layers=at(self.kv_source_layers), index_source_layers=at(self.index_source_layers),
            candidate_source_layer=next(iter(at((self.candidate_source_layer,))), -1),
            uses_candidates_layers=at(self.uses_candidates_layers), engram_layer_ids=at(self.engram_layer_ids),
            engram_num_embeddings=tuple(engram[l] for l in layers if l in engram))


def _external_slice_needs(s: Spec) -> tuple[bool, bool, bool, bool]:
    """Whether a sliced `Spec` reads external compressed KV, cmask, ikpool, or candidate mask."""
    has_kv = False
    has_idx = False
    has_cand = s.candidate_source_layer >= 0
    need_ext_cpool = False
    need_ext_cmask = False
    need_ext_ikpool = False
    need_ext_cands = False
    for l in range(s.layers):
        if l in s.kv_source_layers:
            has_kv = True
        if l in s.index_source_layers:
            has_idx = True
            if l not in s.kv_source_layers and not has_kv:
                need_ext_ikpool = True
            if l in s.uses_candidates_layers and not has_cand:
                need_ext_cands = True
        if s.compress_ratios[l] > 0:
            if not has_kv:
                need_ext_cpool = True
            if not has_idx:
                need_ext_cmask = True
    return need_ext_cpool, need_ext_cmask, need_ext_ikpool, need_ext_cands


def _carried_ratios(s: Spec) -> set[int]:
    """The ratios of the carried rows that this stage writes into pools of its own."""
    cpool, _, ikpool, _ = _external_slice_needs(s)
    carried = s.received or Carried()
    return {r for r, used in ((carried.kv_ratio, cpool), (carried.index_ratio, ikpool)) if used and r}


def layer_weights(s: Spec, l: int) -> list[tuple[str, list[int], str]]:
    """Return `(weight_name, shape, dtype)` tuples for local layer `l`."""
    d, hc = s.dim, s.hc_mult
    mix_hc = (2 + hc) * hc
    hc_dim = hc * d
    w = [
        ("attn_norm", [d], "f32"),
        ("ffn_norm", [d], "f32"),
        ("hc_attn_fn", [mix_hc, hc_dim], "f16"),
        ("hc_attn_base", [mix_hc], "f32"),
        ("hc_attn_scale", [3], "f32"),
        ("hc_ffn_fn", [mix_hc, hc_dim], "f16"),
        ("hc_ffn_base", [mix_hc], "f32"),
        ("hc_ffn_scale", [3], "f32"),
    ]
    if s.include_engram and l in s.engram_layer_ids:
        n_hash_cols = (s.engram_max_ngram_size - 1) * s.engram_n_heads
        w += [
            ("eng_wkv", [(hc + 1) * d, n_hash_cols * s.engram_head_dim], "f16"),
            ("eng_qk", [hc, d], "f32"),
        ]
    gd = (s.heads // s.o_groups) * s.head_dim
    w += [
        ("attn_sink", [s.heads], "f32"),
        ("wq_a", [s.q_lora_rank, d], "f16"),
        ("q_norm", [s.q_lora_rank], "f32"),
        ("wq_b", [s.heads * s.head_dim, s.q_lora_rank], "f16"),
        ("wkv", [s.head_dim, d], "f16"),
        ("kv_norm", [s.head_dim], "f32"),
    ]
    for g in range(s.o_groups):
        w.append((f"wo_a{g}", [s.o_lora_rank, gd], "f16"))
    w.append(("wo_b", [d, s.o_groups * s.o_lora_rank], "f16"))

    if l in s.kv_source_layers:
        w += [("comp_norm", [s.head_dim], "f32"), ("comp_wkv", [s.head_dim, d], "f16")]
        if s.compress_ratios[l] > 1:
            w.append(("comp_wgate", [s.head_dim, d], "f16"))
    if l in s.index_source_layers:
        w += [
            ("idx_wq_b", [s.index_heads * s.index_head_dim, s.q_lora_rank], "f16"),
            ("idx_weights_proj", [s.index_heads, d], "f16"),
        ]
        if l in s.kv_source_layers:
            w += [("idx_wk", [s.index_head_dim, s.head_dim], "f16"), ("idx_k_norm", [s.index_head_dim], "f32")]

    w += [
        ("gate_w", [s.experts, d], "f16"),
        ("gate_bias", [s.experts], "f32"),
        ("w13", [s.experts, 2 * s.moe_inter, d], "f16"),
        ("w2", [s.experts, d, s.moe_inter], "f16"),
        ("sh_w1", [s.moe_inter, d], "f16"),
        ("sh_w3", [s.moe_inter, d], "f16"),
        ("sh_w2", [d, s.moe_inter], "f16"),
    ]
    return w


def arg_specs(s: Spec, R: int, P: int, S: int, SS: int, include_head: bool = True) -> list[tuple[str, list[int], str, str]]:
    """Return `(name, shape, dtype, role)` specs following `tspc.fx` conventions."""
    del P  # unused: sliding window + indexed compressed KV use attn_pool_sink / dual_attn_pool_sink
    has_swa = any(r == 0 for r in s.compress_ratios)
    has_comp = any(r > 0 for r in s.compress_ratios)
    has_idx_src = any(l in s.index_source_layers for l in range(s.layers))
    ratios_gt0 = sorted({s.compress_ratios[l] for l in s.kv_source_layers})
    ratios_gt1 = [r for r in ratios_gt0 if r > 1]
    idx_ratios = sorted({s.compress_ratios[l] for l in s.index_source_layers})
    own_k_ratios = sorted({s.compress_ratios[l] for l in s.kv_source_layers if l in s.index_source_layers})
    need_ext_cpool, need_ext_cmask, need_ext_ikpool, need_ext_cands = _external_slice_needs(s)

    carried = s.received or Carried()
    x_width = sum(n for _, n in s.border_parts(s.received, S)) if s.received else s.dim
    args = [
        ("x", [R, x_width], "f32", "runtime"),
        ("wmask", [R, s.window_size], "f32", "runtime"),
        ("wslots", [R], "i32", "runtime"),
    ]
    if has_swa:
        args += [
            ("swa_cos_q", [R, s.heads, s.head_dim], "f32", "runtime"),
            ("swa_sin_q", [R, s.heads, s.head_dim], "f32", "runtime"),
            ("swa_cos_k", [R, 1, s.head_dim], "f32", "runtime"),
            ("swa_sin_k", [R, 1, s.head_dim], "f32", "runtime"),
        ]
    if has_comp:
        args += [
            ("mla_cos_q", [R, s.heads, s.head_dim], "f32", "runtime"),
            ("mla_sin_q", [R, s.heads, s.head_dim], "f32", "runtime"),
            ("mla_cos_k", [R, 1, s.head_dim], "f32", "runtime"),
            ("mla_sin_k", [R, 1, s.head_dim], "f32", "runtime"),
        ]
    for ratio in ratios_gt0:
        args += [
            (f"mla_cos_c_{ratio}", [R, 1, s.head_dim], "f32", "runtime"),
            (f"mla_sin_c_{ratio}", [R, 1, s.head_dim], "f32", "runtime"),
            (f"cslots_{ratio}", [R], "i32", "runtime"),
        ]
    for ratio in sorted(_carried_ratios(s) - set(ratios_gt0)):
        args.append((f"cslots_{ratio}", [R], "i32", "runtime"))
    for ratio in ratios_gt1:
        args.append((f"ring_oh_{ratio}", [R, ratio], "f32", "runtime"))
    if ratios_gt1:
        args.append(("sslots", [R], "i32", "runtime"))
    if has_idx_src:
        args += [
            ("idx_cos_q", [R, s.index_heads, s.index_head_dim], "f32", "runtime"),
            ("idx_sin_q", [R, s.index_heads, s.index_head_dim], "f32", "runtime"),
        ]
        for ratio in idx_ratios:
            args.append((f"clive_{ratio}", [R, S], "f32", "runtime"))
        for ratio in own_k_ratios:
            args += [
                (f"idx_cos_k_{ratio}", [R, 1, s.index_head_dim], "f32", "runtime"),
                (f"idx_sin_k_{ratio}", [R, 1, s.index_head_dim], "f32", "runtime"),
            ]
        if s.candidate_source_layer >= 0 and s.candidate_block_size > 0 and s.candidate_topk_blocks > 0:
            num_blocks = (S + s.candidate_block_size - 1) // s.candidate_block_size
            args.append(("cand_pin", [R, num_blocks], "f32", "runtime"))
    if need_ext_cmask and not carried.mask:
        args.append(("ext_cmask", [R, S + 1], "f32", "runtime"))
    if need_ext_cands and not carried.candidates:
        args.append(("ext_candidates", [R, S], "f32", "runtime"))
    if s.include_engram and s.engram_layer_ids:
        n_hash_cols = (s.engram_max_ngram_size - 1) * s.engram_n_heads
        for l in s.engram_layer_ids:
            args.append((f"l{l}_eng_emb", [R, n_hash_cols * s.engram_head_dim], "f32", "runtime"))

    for l in range(s.layers):
        args.append((f"l{l}_wpool", [s.window_size, 1, s.head_dim], "f16", "state"))
        if l in s.kv_source_layers:
            if s.compress_ratios[l] > 1:
                args += [
                    (f"l{l}_comp_kv", [SS, s.compress_ratios[l], s.head_dim], "f32", "state"),
                    (f"l{l}_comp_sc", [SS, s.compress_ratios[l], s.head_dim], "f32", "state"),
                ]
            args.append((f"l{l}_cpool", [S + 1, 1, s.head_dim], "f16", "state"))
            if l in s.index_source_layers:
                args.append((f"l{l}_ikpool", [S + 1, 1, s.index_head_dim], "f32", "state"))
    if need_ext_cpool:
        args.append(("l0_carried_cpool" if carried.kv_ratio else "ext_cpool", [S + 1, 1, s.head_dim], "f16", "state"))
    if need_ext_ikpool:
        args.append(("l0_carried_ikpool" if carried.index_ratio else "ext_ikpool", [S + 1, 1, s.index_head_dim], "f32", "state"))

    for l in range(s.layers):
        args += [(f"l{l}_{n}", sh, dt, "weight") for n, sh, dt in layer_weights(s, l)]
    if include_head:
        args += [("norm", [s.dim], "f32", "weight"), ("head", [s.vocab, s.dim], "f16", "weight")]
    return args


class Step(torch.nn.Module):
    """Exportable DeepSeek-V4.1-Flash decode/step module targeting `tspc.ops` & `tspc.fx`."""

    def __init__(self, s: Spec, R: int, P: int, S: int, SS: int, f16: bool = True, include_head: bool = True):
        super().__init__()
        self.s = s
        self.R = R
        self.S = S
        self.f16 = f16
        self.include_head = include_head
        self.names = [a[0] for a in arg_specs(s, R, P, S, SS, include_head=include_head)]

    def r16(self, x: torch.Tensor) -> torch.Tensor:
        return x.half().float() if self.f16 else x

    def lin(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return linear(x, w, f16=self.f16)

    @staticmethod
    def sig(x: torch.Tensor) -> torch.Tensor:
        return 1.0 / (1.0 + torch.exp(-x))

    def silu(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sig(x)

    def rms(self, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        ms = (x * x).sum(-1, keepdim=True) * (1.0 / x.shape[-1])
        return x * torch.rsqrt(ms + eps) * w

    def engram(self, a: dict[str, torch.Tensor], l: int, x: torch.Tensor) -> torch.Tensor:
        s, R = self.s, self.R
        hc, d = s.hc_mult, s.dim
        kv = self.lin(a[f"l{l}_eng_emb"], a[f"l{l}_eng_wkv"])
        key = kv[:, :hc * d].reshape(R, hc, d)
        val = kv[:, hc * d:]
        weight = a[f"l{l}_eng_qk"][None, :, :]
        rstd_h = torch.rsqrt((x * x).sum(-1, keepdim=True) * (1.0 / d) + s.eps)
        rstd_k = torch.rsqrt((key * key).sum(-1, keepdim=True) * (1.0 / d) + s.eps)
        dot = (x * weight * key).sum(-1, keepdim=True) * rstd_h * rstd_k * (d ** -0.5)
        mag = torch.sqrt(torch.clamp(torch.abs(dot), min=1e-6))
        signed = torch.where(dot < 0.0, -mag, mag)
        gate = self.sig(signed)
        return x + gate * val[:, None, :]

    def hc_mixes(
        self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s, R = self.s, self.R
        hc, d = s.hc_mult, s.dim
        xf = x.reshape(R, hc * d)
        rsqrt = torch.rsqrt((xf * xf).sum(-1, keepdim=True) * (1.0 / (hc * d)) + s.eps)
        mixes = self.lin(xf, hc_fn) * rsqrt
        pre = self.sig(mixes[:, :hc] * hc_scale[0:1][None, :] + hc_base[None, :hc]) + s.hc_eps
        post = 2.0 * self.sig(mixes[:, hc:2 * hc] * hc_scale[1:2][None, :] + hc_base[None, hc:2 * hc])
        comb_in = (mixes[:, 2 * hc:] * hc_scale[2:3][None, :] + hc_base[None, 2 * hc:]).reshape(R, hc, hc)
        cm = comb_in.amax(-1, keepdim=True)
        ce = torch.exp(comb_in - cm)
        comb = ce / ce.sum(-1, keepdim=True) + s.hc_eps
        comb = comb / (comb.sum(-2, keepdim=True) + s.hc_eps)
        for _ in range(s.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + s.hc_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + s.hc_eps)
        return pre, post, comb

    @staticmethod
    def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return (pre_mix[:, :, None] * x).sum(dim=1)

    @staticmethod
    def hc_post(
        y: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
    ) -> torch.Tensor:
        return post[:, :, None] * y[:, None, :] + (comb[:, :, :, None] * residual[:, :, None, :]).sum(dim=1)

    def write_rows(self, pool: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        for r in range(self.R):
            pool = ops.state_write(pool, slots[r:r + 1], rows[r:r + 1])
        return pool

    def _compress(
        self, a: dict[str, torch.Tensor], l: int, x_norm: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        s, R = self.s, self.R
        W = lambda n: a[f"l{l}_{n}"]  # noqa: E731
        ratio = s.compress_ratios[l]
        if ratio == 1:
            return self.rms(self.lin(x_norm, W("comp_wkv")), W("comp_norm"), s.eps), []
        ckv = self.lin(x_norm, W("comp_wkv"))
        csc = self.lin(x_norm, W("comp_wgate"))
        kv_pool, sc_pool = a[f"l{l}_comp_kv"], a[f"l{l}_comp_sc"]
        oh_all = a[f"ring_oh_{ratio}"]
        outs = []
        for r in range(R):
            slot = a["sslots"][r:r + 1]
            oh = oh_all[r][:, None]
            kv_st = ops.state_read(kv_pool, slot)[0] * (1.0 - oh) + ckv[r:r + 1] * oh
            sc_st = ops.state_read(sc_pool, slot)[0] * (1.0 - oh) + csc[r:r + 1] * oh
            kv_pool = ops.state_write(kv_pool, slot, kv_st[None])
            sc_pool = ops.state_write(sc_pool, slot, sc_st[None])
            sm = sc_st.amax(dim=0, keepdim=True)
            se = torch.exp(sc_st - sm)
            pooled = (kv_st * (se / se.sum(dim=0, keepdim=True))).sum(dim=0, keepdim=True)
            outs.append(self.rms(pooled, W("comp_norm"), s.eps))
        return torch.cat(outs, dim=0), [kv_pool, sc_pool]

    def _select_candidates(self, index_score: torch.Tensor, pin: torch.Tensor) -> torch.Tensor:
        s, R, S = self.s, self.R, self.S
        bs, kt = s.candidate_block_size, s.candidate_topk_blocks
        pad = (-S) % bs
        if pad > 0:
            sc_pad = torch.cat([index_score, torch.full((R, pad), float("-inf"), dtype=torch.float32)], dim=-1)
        else:
            sc_pad = index_score
        num_blocks = sc_pad.shape[-1] // bs
        blk = sc_pad.reshape(R, num_blocks, bs).amax(dim=-1)
        blk = torch.where(pin > 0.5, torch.full_like(blk, float("inf")), blk)
        keep = ops.topk_mask(blk, min(kt, num_blocks))
        keep = torch.where(blk > float("-inf"), keep, torch.zeros_like(keep))
        return keep[:, :, None].expand(R, num_blocks, bs).reshape(R, num_blocks * bs)[:, :S]

    def _indexer(
        self,
        a: dict[str, torch.Tensor],
        l: int,
        x_norm: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        shared: dict[str, torch.Tensor],
    ) -> None:
        s, R, S = self.s, self.R, self.S
        ratio = s.compress_ratios[l]
        W = lambda n: a[f"l{l}_{n}"]  # noqa: E731
        if l in s.kv_source_layers:
            ik = self.rms(self.lin(latent, W("idx_wk")), W("idx_k_norm"), s.eps).reshape(R, 1, s.index_head_dim)
            ik = ops.rope_interleaved(ik, a[f"idx_cos_k_{ratio}"], a[f"idx_sin_k_{ratio}"], s.rope_head_dim)
            shared["index_row"] = ik
            shared["ikpool"] = self.write_rows(a[f"l{l}_ikpool"], a[f"cslots_{ratio}"], ik)
        ikpool = shared["ikpool"] if "ikpool" in shared else a["ext_ikpool"]

        iq = self.lin(qr, W("idx_wq_b")).reshape(R, s.index_heads, s.index_head_dim)
        iq = ops.rope_interleaved(iq, a["idx_cos_q"], a["idx_sin_q"], s.rope_head_dim)
        iw = self.lin(x_norm, W("idx_weights_proj")) * ((s.index_head_dim ** -0.5) * (s.index_heads ** -0.5))

        keys = ikpool[:S, 0, :]
        isc = torch.matmul(
            self.r16(iq).reshape(R * s.index_heads, s.index_head_dim),
            self.r16(keys).t(),
        ).reshape(R, s.index_heads, S)
        isc = torch.maximum(isc, torch.zeros_like(isc))
        index_score = (isc * iw[:, :, None]).sum(dim=1) + a[f"clive_{ratio}"]

        if l == s.candidate_source_layer and s.candidate_block_size > 0 and s.candidate_topk_blocks > 0:
            shared["cands"] = self._select_candidates(index_score, a["cand_pin"])
        elif l in s.uses_candidates_layers:
            cands = shared["cands"] if "cands" in shared else a["ext_candidates"]
            index_score = torch.where(cands > 0.5, index_score, torch.full_like(index_score, float("-inf")))

        sel = ops.topk_mask(index_score, min(s.index_topk, S))
        sel = torch.where(index_score > float("-inf"), sel, torch.zeros_like(sel))
        cmask_live = torch.where(sel > 0.5, torch.zeros_like(sel), torch.full_like(sel, float("-inf")))
        shared["cmask"] = torch.cat([cmask_live, torch.full((R, 1), float("-inf"), dtype=torch.float32)], dim=-1)

    def attention(
        self,
        a: dict[str, torch.Tensor],
        l: int,
        x_norm: torch.Tensor,
        shared: dict[str, torch.Tensor],
    ):
        """One layer of attention. `shared` holds what later layers read: the pools, their last rows, and the masks."""
        s, R = self.s, self.R
        W = lambda n: a[f"l{l}_{n}"]  # noqa: E731
        ratio = s.compress_ratios[l]
        cos_q, sin_q = (a["mla_cos_q"], a["mla_sin_q"]) if ratio > 0 else (a["swa_cos_q"], a["swa_sin_q"])
        cos_k, sin_k = (a["mla_cos_k"], a["mla_sin_k"]) if ratio > 0 else (a["swa_cos_k"], a["swa_sin_k"])

        qr = self.rms(self.lin(x_norm, W("wq_a")), W("q_norm"), s.eps)
        q = self.lin(qr, W("wq_b")).reshape(R, s.heads, s.head_dim)
        q = ops.rope_interleaved(q, cos_q, sin_q, s.rope_head_dim)

        kv_w = self.rms(self.lin(x_norm, W("wkv")), W("kv_norm"), s.eps).reshape(R, 1, s.head_dim)
        kv_w = ops.rope_interleaved(kv_w, cos_k, sin_k, s.rope_head_dim)
        wpool = ops.kv_write(a[f"l{l}_wpool"], kv_w, a["wslots"])

        layer_states = [wpool]
        if ratio == 0:
            o = ops.attn_pool_sink(q, wpool, wpool, a["wmask"], W("attn_sink"))
        else:
            latent = None
            comp_states = []
            if l in s.kv_source_layers:
                latent, comp_states = self._compress(a, l, x_norm)
            if l in s.index_source_layers:
                self._indexer(a, l, x_norm, qr, latent, shared)
            if latent is not None:
                c_rot = ops.rope_interleaved(
                    latent.reshape(R, 1, s.head_dim), a[f"mla_cos_c_{ratio}"], a[f"mla_sin_c_{ratio}"], s.rope_head_dim
                )
                shared["row"] = c_rot
                shared["cpool"] = ops.kv_write(a[f"l{l}_cpool"], c_rot, a[f"cslots_{ratio}"])

            cpool = shared["cpool"] if "cpool" in shared else a["ext_cpool"]
            cmask = shared["cmask"] if "cmask" in shared else a["ext_cmask"]
            o = ops.dual_attn_pool_sink(q, wpool, a["wmask"], cpool, cmask, W("attn_sink"))
            layer_states.extend(comp_states)
            if l in s.kv_source_layers:
                layer_states.append(shared["cpool"])
                if l in s.index_source_layers:
                    layer_states.append(shared["ikpool"])

        o = ops.rope_interleaved(o, cos_q, -sin_q, s.rope_head_dim)
        hg = s.heads // s.o_groups
        gd = hg * s.head_dim
        o_cat = torch.cat(
            [self.lin(o[:, g * hg:(g + 1) * hg, :].reshape(R, gd), W(f"wo_a{g}")) for g in range(s.o_groups)],
            dim=-1,
        )
        attn_out = self.lin(o_cat, W("wo_b"))
        return attn_out, layer_states

    def moe(self, a: dict[str, torch.Tensor], l: int, x_norm: torch.Tensor) -> torch.Tensor:
        s = self.s
        W = lambda n: a[f"l{l}_{n}"]  # noqa: E731
        logits = self.lin(x_norm, W("gate_w")) * (1.0 / s.gate_temp)
        if s.score_func == "softmax":
            m = logits.amax(-1, keepdim=True)
            ex = torch.exp(logits - m)
            scores = ex / ex.sum(-1, keepdim=True)
        elif s.score_func == "sigmoid":
            scores = self.sig(logits)
        else:
            sp = torch.maximum(logits, torch.zeros_like(logits)) + torch.log(1.0 + torch.exp(-torch.abs(logits)))
            scores = torch.sqrt(sp)
        mask = ops.topk_mask(scores + W("gate_bias")[None, :], s.activated_experts)
        w = scores * mask
        if s.norm_topk_prob and s.activated_experts > 1:
            w = w / (w.sum(-1, keepdim=True) + 1e-20)
        w = w * s.route_scale
        routed = ops.moe_ffn(
            x_norm, w, W("w13"), W("w2"),
            act="silu", act_p0=float(s.swiglu_limit), act_p1=0.0,
            pre_scale=True, round_f16=self.f16,
        )
        sgate = self.lin(x_norm, W("sh_w1"))
        sup = self.lin(x_norm, W("sh_w3"))
        if s.swiglu_limit > 0:
            sup = torch.clamp(sup, min=-s.swiglu_limit, max=s.swiglu_limit)
            sgate = torch.clamp(sgate, max=s.swiglu_limit)
        shared = self.lin(self.silu(sgate) * sup, W("sh_w2"))
        return routed + shared

    def forward(self, *args: torch.Tensor):
        s = self.s
        a = dict(zip(self.names, args))
        need_cpool, _, need_ikpool, _ = _external_slice_needs(s)
        shared = {}
        if s.received is None:
            x = torch.cat([a["x"][:, None, :]] * s.hc_mult, dim=1)
            z = torch.zeros_like(a["x"][:, :1])
            one = torch.ones_like(a["x"][:, :1])
            pre_mix = torch.cat([one] + [z] * (s.hc_mult - 1), dim=-1)
        else:
            start = 0
            for name, width in s.border_parts(s.received, self.S):
                shared[name] = a["x"][:, start:start + width]
                start += width
            x, pre_mix = shared.pop("streams").reshape(self.R, s.hc_mult, s.dim), shared.pop("mix")
            if need_cpool:
                shared["cpool"] = ops.kv_write(a["l0_carried_cpool"], shared["row"].reshape(self.R, 1, s.head_dim),
                                               a[f"cslots_{s.received.kv_ratio}"])
            if need_ikpool:
                shared["ikpool"] = self.write_rows(a["l0_carried_ikpool"], a[f"cslots_{s.received.index_ratio}"],
                                                   shared["index_row"].reshape(self.R, 1, s.index_head_dim))
        own_pools = [shared[n] if n in shared else a["ext_" + n]
                     for n, needed in (("cpool", need_cpool), ("ikpool", need_ikpool)) if needed]

        states = []
        for l in range(s.layers):
            W = lambda n, l=l: a[f"l{l}_{n}"]  # noqa: E731
            if s.include_engram and l in s.engram_layer_ids:
                x = self.engram(a, l, x)
            attn_pre, attn_post, attn_comb = self.hc_mixes(x, W("hc_attn_fn"), W("hc_attn_scale"), W("hc_attn_base"))
            x_in = self.rms(self.hc_pre(x, pre_mix), W("attn_norm"), s.eps)
            attn_out, l_states = self.attention(a, l, x_in, shared)
            states.extend(l_states)
            x = self.hc_post(attn_out, x, attn_post, attn_comb)

            ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, W("hc_ffn_fn"), W("hc_ffn_scale"), W("hc_ffn_base"))
            x_ffn = self.rms(self.hc_pre(x, attn_pre), W("ffn_norm"), s.eps)
            x = self.hc_post(self.moe(a, l, x_ffn), x, ffn_post, ffn_comb)
            pre_mix = ffn_pre

        states += own_pools
        if s.sent is not None:
            shared.update(streams=x, mix=pre_mix)
            return (torch.cat([shared[name].reshape(self.R, width) for name, width in s.border_parts(s.sent, self.S)],
                              dim=1), *states)
        out = self.hc_pre(x, pre_mix)
        if self.include_head:
            out = self.lin(self.rms(out, a["norm"], s.eps), a["head"])
        return (out, *states)


# ----------------------------------------------------------------------------- Host helpers & weight loaders
def precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: int,
    beta_slow: int,
) -> torch.Tensor:
    """Complex rotary frequencies matching `inference/model.py` (`precompute_freqs_cis`)."""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(angles), angles)


def interleaved_rope_cos_sin(
    freqs_cis_row: torch.Tensor, heads: int, dim: int, rd: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `[1, heads, dim]` cos/sin tensors for `ops.rope_interleaved` matching `apply_rotary_emb`."""
    c = freqs_cis_row.real.float()
    sn = freqs_cis_row.imag.float()
    cos = torch.ones(dim, dtype=torch.float32)
    sin = torch.zeros(dim, dtype=torch.float32)
    cos[-rd:] = torch.stack([c, c], dim=-1).reshape(rd)
    sin[-rd:] = torch.stack([-sn, sn], dim=-1).reshape(rd)
    return cos[None, None, :].expand(1, heads, dim).contiguous(), sin[None, None, :].expand(1, heads, dim).contiguous()


def host_inputs(
    s: Spec,
    pos: int,
    S: int,
    token_id: int | None = None,
    x_embed: torch.Tensor | None = None,
    ref_model=None,
    swa_freqs: torch.Tensor | None = None,
    mla_freqs: torch.Tensor | None = None,
    sslot: int = 0,
    engram_embs: dict[int, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Construct host runtime tensors for one step (`R=1`) matching `inference/model.py`."""
    if swa_freqs is None:
        swa_freqs = precompute_freqs_cis(s.rope_head_dim, max(pos + 2, s.window_size + 2), 0, s.rope_theta, s.rope_factor, s.beta_fast, s.beta_slow)
    if mla_freqs is None:
        mla_freqs = precompute_freqs_cis(s.rope_head_dim, max(pos + 2, s.window_size + 2), s.original_seq_len, s.compress_rope_theta, s.rope_factor, s.beta_fast, s.beta_slow)

    if x_embed is not None:
        x_in = x_embed.float().reshape(1, s.dim)
    elif ref_model is not None and token_id is not None:
        with torch.no_grad():
            x_in = ref_model.embed(torch.tensor([[token_id]], device=ref_model.embed.weight.device)).float().cpu().reshape(1, s.dim)
    else:
        raise ValueError("host_inputs requires either x_embed or (ref_model, token_id)")

    wmask = torch.full((1, s.window_size), float("-inf"), dtype=torch.float32)
    wmask[0, : min(pos + 1, s.window_size)] = 0.0
    rt: dict[str, torch.Tensor] = {
        "x": x_in,
        "wmask": wmask,
        "wslots": torch.tensor([pos % s.window_size], dtype=torch.int32),
    }

    has_swa = any(r == 0 for r in s.compress_ratios)
    has_comp = any(r > 0 for r in s.compress_ratios)
    if has_swa:
        cq, sq = interleaved_rope_cos_sin(swa_freqs[pos], s.heads, s.head_dim, s.rope_head_dim)
        ck, sk = interleaved_rope_cos_sin(swa_freqs[pos], 1, s.head_dim, s.rope_head_dim)
        rt.update({"swa_cos_q": cq, "swa_sin_q": sq, "swa_cos_k": ck, "swa_sin_k": sk})
    if has_comp:
        cq, sq = interleaved_rope_cos_sin(mla_freqs[pos], s.heads, s.head_dim, s.rope_head_dim)
        ck, sk = interleaved_rope_cos_sin(mla_freqs[pos], 1, s.head_dim, s.rope_head_dim)
        rt.update({"mla_cos_q": cq, "mla_sin_q": sq, "mla_cos_k": ck, "mla_sin_k": sk})

    kv_ratios = sorted({s.compress_ratios[l] for l in s.kv_source_layers} | _carried_ratios(s))
    if kv_ratios:
        for ratio in kv_ratios:
            if ratio > 1:
                oh = torch.zeros((1, ratio), dtype=torch.float32)
                oh[0, pos % ratio] = 1.0
                rt[f"ring_oh_{ratio}"] = oh
            done = (pos + 1) % ratio == 0
            cpos = pos + 1 - ratio if done else 0
            cc, sc = interleaved_rope_cos_sin(mla_freqs[cpos], 1, s.head_dim, s.rope_head_dim)
            rt[f"mla_cos_c_{ratio}"] = cc
            rt[f"mla_sin_c_{ratio}"] = sc
            rt[f"cslots_{ratio}"] = torch.tensor([pos // ratio if done else S], dtype=torch.int32)
        if any(r > 1 for r in kv_ratios):
            rt["sslots"] = torch.tensor([sslot], dtype=torch.int32)

    if any(l in s.index_source_layers for l in range(s.layers)):
        icq, isq = interleaved_rope_cos_sin(mla_freqs[pos], s.index_heads, s.index_head_dim, s.rope_head_dim)
        rt["idx_cos_q"] = icq
        rt["idx_sin_q"] = isq
        idx_ratios = sorted({s.compress_ratios[l] for l in s.index_source_layers})
        for ratio in idx_ratios:
            comp_len = (pos + 1) // ratio
            clive = torch.full((1, S), float("-inf"), dtype=torch.float32)
            if comp_len > 0:
                clive[0, : min(comp_len, S)] = 0.0
            rt[f"clive_{ratio}"] = clive
        own_k_ratios = sorted({s.compress_ratios[l] for l in s.kv_source_layers if l in s.index_source_layers})
        for ratio in own_k_ratios:
            done = (pos + 1) % ratio == 0
            cpos = pos + 1 - ratio if done else 0
            ick, isk = interleaved_rope_cos_sin(mla_freqs[cpos], 1, s.index_head_dim, s.rope_head_dim)
            rt[f"idx_cos_k_{ratio}"] = ick
            rt[f"idx_sin_k_{ratio}"] = isk
        if s.candidate_source_layer >= 0 and s.candidate_block_size > 0 and s.candidate_topk_blocks > 0:
            cand_ratio = s.compress_ratios[s.candidate_source_layer]
            comp_len = (pos + 1) // cand_ratio
            bs = s.candidate_block_size
            num_blocks = (S + bs - 1) // bs
            pin = torch.zeros((1, num_blocks), dtype=torch.float32)
            if comp_len > 0:
                pin[0, min((comp_len - 1) // bs, num_blocks - 1)] = 1.0
            rt["cand_pin"] = pin

    if s.include_engram and s.engram_layer_ids:
        if engram_embs is not None:
            for l in s.engram_layer_ids:
                rt[f"l{l}_eng_emb"] = engram_embs[l].float().reshape(1, -1)
        elif ref_model is not None and token_id is not None:
            with torch.no_grad():
                dev = ref_model.embed.weight.device
                hashes = ref_model.engram_hash(torch.tensor([[token_id]], device=dev), start_pos=pos)
                for l in s.engram_layer_ids:
                    blk = ref_model.layers[s.layer_ids[l]]
                    emb = blk.engram.embed(hashes[:, :, blk.engram.layer_hash_index, :]).flatten(-2).float().cpu()
                    rt[f"l{l}_eng_emb"] = emb.reshape(1, -1)
        else:
            raise ValueError("host_inputs requires engram_embs or (ref_model, token_id) when Engram is enabled")
    return rt


def _dequant_linear(mod) -> torch.Tensor:
    w = mod.weight
    sc = getattr(mod, "scale", None)
    if sc is None:
        sc = getattr(w, "scale", None)
    if sc is None:
        return w.detach().cpu().float()
    if str(w.dtype) == "torch.float4_e2m1fn_x2" or w.dtype in (torch.int8, torch.uint8):
        return dequant_fp4(w.detach().cpu(), sc.detach().cpu())
    if str(w.dtype) == "torch.float8_e4m3fn":
        return dequant_fp8(w.detach().cpu(), sc.detach().cpu())
    return w.detach().cpu().float()


def _to_np(t: torch.Tensor, dt: str, dtype) -> np.ndarray:
    if dt == "f16":
        arr = t.detach().cpu().half().numpy() if dtype == np.float16 else t.detach().cpu().float().numpy().astype(dtype)
    else:
        arr = t.detach().cpu().float().numpy()
    return np.ascontiguousarray(arr)


def weights_from_ref_model(
    ref_model,
    s: Spec,
    layer_ids: tuple[int, ...] | list[int] | None = None,
    dtype=np.float16,
    include_head: bool = True,
) -> dict[str, np.ndarray]:
    """Extract `{arg_name: numpy_array}` from an `inference/model.py` `Transformer` instance."""
    src_ids = tuple(s.layer_ids if layer_ids is None else layer_ids)
    if len(src_ids) != s.layers:
        raise ValueError(f"len(layer_ids)={len(src_ids)} != s.layers={s.layers}")

    out: dict[str, np.ndarray] = {}
    for l, src_l in enumerate(src_ids):
        blk = ref_model.layers[src_l]
        attn, ffn = blk.attn, blk.ffn
        raw: dict[str, torch.Tensor] = {
            "attn_norm": blk.attn_norm.weight.detach().cpu().float(),
            "ffn_norm": blk.ffn_norm.weight.detach().cpu().float(),
            "hc_attn_fn": blk.hc_attn_fn.detach().cpu().float(),
            "hc_attn_base": blk.hc_attn_base.detach().cpu().float(),
            "hc_attn_scale": blk.hc_attn_scale.detach().cpu().float(),
            "hc_ffn_fn": blk.hc_ffn_fn.detach().cpu().float(),
            "hc_ffn_base": blk.hc_ffn_base.detach().cpu().float(),
            "hc_ffn_scale": blk.hc_ffn_scale.detach().cpu().float(),
            "attn_sink": attn.attn_sink.detach().cpu().float(),
            "wq_a": _dequant_linear(attn.wq_a),
            "q_norm": attn.q_norm.weight.detach().cpu().float(),
            "wq_b": _dequant_linear(attn.wq_b),
            "wkv": _dequant_linear(attn.wkv),
            "kv_norm": attn.kv_norm.weight.detach().cpu().float(),
            "wo_b": _dequant_linear(attn.wo_b),
            "gate_w": ffn.gate.weight.detach().cpu().float()[:s.experts],
            "gate_bias": ffn.gate.bias.detach().cpu().float()[:s.experts],
            "w13": torch.stack(
                [torch.cat([_dequant_linear(ffn.experts[e].w1), _dequant_linear(ffn.experts[e].w3)], dim=0)
                 for e in range(s.experts)],
                dim=0,
            ),
            "w2": torch.stack([_dequant_linear(ffn.experts[e].w2) for e in range(s.experts)], dim=0),
            "sh_w1": _dequant_linear(ffn.shared_experts.w1),
            "sh_w3": _dequant_linear(ffn.shared_experts.w3),
            "sh_w2": _dequant_linear(ffn.shared_experts.w2),
        }
        wo_a = _dequant_linear(attn.wo_a)
        for g in range(s.o_groups):
            raw[f"wo_a{g}"] = wo_a[g * s.o_lora_rank:(g + 1) * s.o_lora_rank]
        if s.include_engram and l in s.engram_layer_ids:
            raw["eng_wkv"] = _dequant_linear(blk.engram.wkv)
            raw["eng_qk"] = (blk.engram.q_weight.detach().cpu().float() * blk.engram.k_weight.detach().cpu().float())
        if l in s.kv_source_layers:
            raw["comp_norm"] = attn.compressor.norm.weight.detach().cpu().float()
            raw["comp_wkv"] = _dequant_linear(attn.compressor.wkv)
            if s.compress_ratios[l] > 1:
                raw["comp_wgate"] = _dequant_linear(attn.compressor.wgate)
        if l in s.index_source_layers:
            raw["idx_wq_b"] = _dequant_linear(attn.indexer.wq_b)
            raw["idx_weights_proj"] = _dequant_linear(attn.indexer.weights_proj)
            if l in s.kv_source_layers:
                raw["idx_wk"] = _dequant_linear(attn.indexer.wk)
                raw["idx_k_norm"] = attn.indexer.k_norm.weight.detach().cpu().float()

        for n, shape, dt in layer_weights(s, l):
            out[f"l{l}_{n}"] = _to_np(raw[n].reshape(shape), dt, dtype)

    if include_head:
        out["norm"] = _to_np(ref_model.norm.weight.detach().cpu().float(), "f32", dtype)
        out["head"] = _to_np(ref_model.head.weight.detach().cpu().float(), "f16", dtype)
    return out


def _open_safetensors(model_dir: str):
    from safetensors import safe_open
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        wmap = json.load(open(idx_path))["weight_map"]
        handles = {}

        def get_raw(k: str) -> torch.Tensor:
            fn = wmap[k]
            if fn not in handles:
                handles[fn] = safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu")
            return handles[fn].get_tensor(k)
        return get_raw, set(wmap.keys())
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no safetensors files in {model_dir}")
    where = {}
    for fn in files:
        h = safe_open(fn, framework="pt", device="cpu")
        for k in h.keys():
            where[k] = h
    return (lambda k: where[k].get_tensor(k)), set(where.keys())


def weights_from_checkpoint(
    model_dir: str,
    s: Spec,
    layer_ids: tuple[int, ...] | list[int] | None = None,
    dtype=np.float16,
    include_head: bool = True,
) -> dict[str, np.ndarray]:
    """Load DeepSeek-V4.1-Flash safetensors (FP8/FP4/INT8/BF16) as numpy arrays.

    Remaps selected `layer_ids` (default `s.layer_ids`) to `l0_...`, `l1_...`, and slices experts
    to `s.experts` when `s.experts < total_experts`.
    """
    src_ids = tuple(s.layer_ids if layer_ids is None else layer_ids)
    if len(src_ids) != s.layers:
        raise ValueError(f"len(layer_ids)={len(src_ids)} != s.layers={s.layers}")

    get_raw, keys = _open_safetensors(model_dir)
    prefix = "model." if any(k.startswith("model.") for k in keys) else ""

    read = set()

    def resolve(rel_name: str) -> str | None:
        for cand in ((prefix + rel_name, rel_name) if prefix else (rel_name,)):
            if cand in keys:
                return cand
        return None

    def get_weight(rel_base: str) -> torch.Tensor:
        wk = resolve(rel_base)
        if wk is None:
            raise KeyError(f"missing checkpoint tensor {rel_base!r}")
        read.add(wk)
        w = get_raw(wk)
        if rel_base.endswith(".weight"):
            sk = resolve(rel_base[:-len(".weight")] + ".scale")
            if sk is not None:
                read.add(sk)
                sc = get_raw(sk)
                if w.dtype in (torch.int8, torch.uint8) or str(w.dtype) == "torch.float4_e2m1fn_x2":
                    return dequant_fp4(w, sc)
                if str(w.dtype) == "torch.float8_e4m3fn":
                    return dequant_fp8(w, sc)
                raise ValueError(f"checkpoint tensor {wk} has type {w.dtype} and a scale")
        return plain(wk, w)

    out: dict[str, np.ndarray] = {}
    modules: list[str] = []
    for l, src_l in enumerate(src_ids):
        p = f"layers.{src_l}."
        a, f, e_pref = p + "attn.", p + "ffn.", p + "engram."
        raw: dict[str, torch.Tensor] = {
            "attn_norm": get_weight(p + "attn_norm.weight"),
            "ffn_norm": get_weight(p + "ffn_norm.weight"),
            "hc_attn_fn": get_weight(p + "hc_attn_fn"),
            "hc_attn_base": get_weight(p + "hc_attn_base"),
            "hc_attn_scale": get_weight(p + "hc_attn_scale"),
            "hc_ffn_fn": get_weight(p + "hc_ffn_fn"),
            "hc_ffn_base": get_weight(p + "hc_ffn_base"),
            "hc_ffn_scale": get_weight(p + "hc_ffn_scale"),
            "attn_sink": get_weight(a + "attn_sink"),
            "wq_a": get_weight(a + "wq_a.weight"),
            "q_norm": get_weight(a + "q_norm.weight"),
            "wq_b": get_weight(a + "wq_b.weight"),
            "wkv": get_weight(a + "wkv.weight"),
            "kv_norm": get_weight(a + "kv_norm.weight"),
            "wo_b": get_weight(a + "wo_b.weight"),
            "gate_w": first_experts(get_weight(f + "gate.weight"), s, f + "gate"),
            "gate_bias": first_experts(get_weight(f + "gate.bias"), s, f + "gate"),
            "w13": torch.stack(
                [torch.cat([get_weight(f"{f}experts.{e}.w1.weight"), get_weight(f"{f}experts.{e}.w3.weight")], dim=0)
                 for e in range(s.experts)],
                dim=0,
            ),
            "w2": torch.stack([get_weight(f"{f}experts.{e}.w2.weight") for e in range(s.experts)], dim=0),
            "sh_w1": get_weight(f + "shared_experts.w1.weight"),
            "sh_w3": get_weight(f + "shared_experts.w3.weight"),
            "sh_w2": get_weight(f + "shared_experts.w2.weight"),
        }
        wo_a = get_weight(a + "wo_a.weight")
        if wo_a.shape[0] != s.o_groups * s.o_lora_rank:
            raise ValueError(f"checkpoint tensor {a}wo_a.weight has shape {list(wo_a.shape)}")
        for g in range(s.o_groups):
            raw[f"wo_a{g}"] = wo_a[g * s.o_lora_rank:(g + 1) * s.o_lora_rank]
        if s.include_engram and l in s.engram_layer_ids:
            raw["eng_wkv"] = get_weight(e_pref + "wkv.weight")
            raw["eng_qk"] = get_weight(e_pref + "q_weight") * get_weight(e_pref + "k_weight")
        if l in s.kv_source_layers:
            raw["comp_norm"] = get_weight(a + "compressor.norm.weight")
            raw["comp_wkv"] = get_weight(a + "compressor.wkv.weight")
            if s.compress_ratios[l] > 1:
                raw["comp_wgate"] = get_weight(a + "compressor.wgate.weight")
        if l in s.index_source_layers:
            raw["idx_wq_b"] = get_weight(a + "indexer.wq_b.weight")
            raw["idx_weights_proj"] = get_weight(a + "indexer.weights_proj.weight")
            if l in s.kv_source_layers:
                raw["idx_wk"] = get_weight(a + "indexer.wk.weight")
                raw["idx_k_norm"] = get_weight(a + "indexer.k_norm.weight")

        for n, shape, dt in layer_weights(s, l):
            out[f"l{l}_{n}"] = _to_np(shaped(raw[n], shape, f"{p}{n}"), dt, dtype)

    if include_head:
        out["norm"] = _to_np(get_weight("norm.weight"), "f32", dtype)
        modules += ["norm", "head", "lm_head"]
        head_key = "head.weight" if resolve("head.weight") is not None else "lm_head.weight"
        out["head"] = _to_np(get_weight(head_key), "f16", dtype)
    # The host looks up the n-gram table, which is a part of the engram module.
    refuse_unread(keys, read, {prefix, ""}, src_ids, s, modules, (".engram.",))
    return fitting(out, {name: shape for name, shape, *_ in arg_specs(s, 1, 1, 8, 1)})
