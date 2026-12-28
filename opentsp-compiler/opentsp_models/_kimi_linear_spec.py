"""The architecture's parameters, read from the checkpoint's config.json (`kimi_linear`, e.g. Kimi-K3's
text model; the multimodal wrapper keeps them under `text_config`)."""
import dataclasses
import json
import os

from opentsp_models.spec import Fields

# The values of the fields that the model does not read but depends on. Its keys carry no rotary embedding, and it
# scores and selects experts in one way.
_FIXED = dict(mla_use_nope=True, attention_bias=False, use_grouped_topk=True, topk_method="noaux_tc",
              output_router_logits=False)
# Fields of parts that the text model does not compute, and capacities.
_APART = ("vision_", "media_", "image_", "num_nextn_predict_layers", "ignore_index", "max_position_embeddings",
          "model_max_length", "num_key_value_heads", "router_aux_loss_coef", "rope_", "head_dim", "auto_map",
          "quantization_config", "aux_loss_alpha", "seq_aux", "ep_size")


@dataclasses.dataclass(frozen=True)
class Spec:
    vocab: int
    hidden: int
    layers: int
    eps: float
    kda: tuple                    # per layer: True = KDA linear attention, False = MLA
    # KDA
    kda_heads: int
    kda_dim: int                  # head dim (K = V)
    conv_kernel: int
    gate_lower_bound: float | None
    full_rank_gate: bool
    # MLA (NoPE: no rotary embedding; the "rope" part of the key is shared across heads, unrotated)
    heads: int
    q_lora: int | None
    kv_lora: int
    qk_nope: int
    qk_rope: int
    v_dim: int
    mla_gate: bool
    # MLP / MoE
    act: str                      # "situ" or "silu"
    situ_beta: float
    situ_linear_beta: float | None
    inter: int                    # dense MLP
    first_dense: int
    moe_freq: int
    experts: int | None
    topk: int
    moe_inter: int
    shared: int                   # shared experts (their MLP is moe_inter * shared wide)
    latent: int | None            # routed experts work in this width (latent MoE), with an optional norm
    latent_norm: bool
    renormalize: bool
    scaling: float
    router_act: str
    groups: int
    topk_groups: int
    # attention residuals across blocks of layers (None: plain residual stream)
    res_block: int | None
    tie: bool
    offset: int = 0               # layers of the model before the first one of this specification (a pipeline stage)
    stored_layers: int = 0        # what the checkpoint of the configuration holds, also when this is a slice of it;
    stored_experts: int = 0       # 0: not known

    @classmethod
    def from_config(cls, c):
        c = Fields(c)
        t = Fields(c["text_config"]) if "text_config" in c else c
        la = Fields(t.get("linear_attn_config") or {})
        kda_layers = set(la.get("kda_layers") or [])
        L = t["num_hidden_layers"]
        spec = cls(
            vocab=t["vocab_size"], hidden=t["hidden_size"], layers=L, eps=t["rms_norm_eps"],
            kda=tuple((l + 1) in kda_layers for l in range(L)),             # the config's layer lists are 1-based
            kda_heads=la.get("num_heads", 0), kda_dim=la.get("head_dim", 0),
            conv_kernel=la.get("short_conv_kernel_size", 4), gate_lower_bound=la.get("gate_lower_bound"),
            full_rank_gate=bool(la.get("use_full_rank_gate", False)),
            heads=t["num_attention_heads"], q_lora=t.get("q_lora_rank"), kv_lora=t["kv_lora_rank"],
            qk_nope=t["qk_nope_head_dim"], qk_rope=t["qk_rope_head_dim"], v_dim=t["v_head_dim"],
            mla_gate=bool(t.get("mla_use_output_gate", False)),
            act=t["hidden_act"], situ_beta=t.get("activation_situ_beta") or 1.0,
            situ_linear_beta=t.get("activation_situ_linear_beta"),
            inter=t["intermediate_size"], first_dense=t.get("first_k_dense_replace", 0),
            moe_freq=t.get("moe_layer_freq", 1), experts=t.get("num_experts"), topk=t.get("num_experts_per_token", 0),
            moe_inter=t.get("moe_intermediate_size", 0), shared=t.get("num_shared_experts") or 0,
            latent=t.get("routed_expert_hidden_size"), latent_norm=bool(t.get("latent_moe_use_norm", False)),
            renormalize=bool(t.get("moe_renormalize", True)), scaling=t.get("routed_scaling_factor", 1.0),
            router_act=t.get("moe_router_activation_func", "sigmoid"), groups=t.get("num_expert_group", 1),
            topk_groups=t.get("topk_group", 1), res_block=t.get("attn_res_block_size"),
            tie=bool(c.get("tie_word_embeddings", t.get("tie_word_embeddings", False))),
            stored_layers=L + (t.get("num_nextn_predict_layers") or 0), stored_experts=t.get("num_experts") or 0)
        full = la.get("full_attn_layers")
        if full is not None and sorted(full) != [l + 1 for l in range(L) if l + 1 not in kda_layers]:
            raise ValueError("kimi_linear: full_attn_layers and kda_layers do not cover each layer once")
        for fields in {id(c): c, id(t): t, id(la): la}.values():
            fields.finish(_FIXED, _APART)
        spec.validate()
        return spec

    def validate(self):
        if self.act not in ("situ", "silu"):
            raise ValueError(f"kimi_linear: activation {self.act}")
        if self.experts is not None:
            if self.router_act != "sigmoid":
                raise ValueError(f"kimi_linear: router activation {self.router_act}")
            if self.groups != 1 or self.topk_groups != 1:
                raise ValueError("kimi_linear: expert groups are unsupported")
            if not 0 < self.topk <= self.experts:
                raise ValueError("kimi_linear: num_experts_per_token out of range")

    @classmethod
    def from_hf(cls, path):
        return cls.from_config(json.load(open(os.path.join(path, "config.json"))))

    def kda_layers(self):
        return [l for l in range(self.layers) if self.kda[l]]

    def mla_layers(self):
        return [l for l in range(self.layers) if not self.kda[l]]

    def is_moe(self, l):
        l += self.offset
        return self.experts is not None and l >= self.first_dense and l % self.moe_freq == 0

    def blocks_before(self, l):
        """The block residuals that the layers before layer l keep. A block starts at each multiple of res_block."""
        return 0 if self.res_block is None else -(-(self.offset + l) // self.res_block)

    def width_before(self, l):
        """Values of one row between the layers l - 1 and l: the running sum, and the kept block residuals."""
        return (1 + self.blocks_before(l)) * self.hidden

    def select(self, first, end):
        """The specification of the layers [first, end) of this one."""
        return dataclasses.replace(self, layers=end - first, kda=self.kda[first:end], offset=self.offset + first)

    @property
    def q_dim(self):
        return self.qk_nope + self.qk_rope
