"""The architecture's parameters, read from the checkpoint's config.json (text config).

Field defaults are the Hugging Face `Qwen4ExpTextConfig` defaults; `from_hf` validates the same
architecture invariants that config does.
"""
import json
import os
from dataclasses import dataclass, field

from opentsp_models.spec import Fields

# The values of the fields that the model does not read but depends on.
_FIXED = dict(attention_bias=False, output_router_logits=False)
# Fields of parts that the text model does not compute, the layout of the n-gram table, and capacities.
_APART = ("vision_", "image_", "video_", "mtp_", "language_model_only", "max_position_embeddings", "auto_map",
          "router_aux_loss_coef", "split_ngram_parts", "number_of_conv_states")

@dataclass(frozen=True)
class Spec:
    vocab: int
    hidden: int
    layers: int
    layer_types: tuple            # per layer: "linear" (Gated DeltaNet) | "indexed" (QSA attention)
    eps: float
    # indexed attention
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int               # head_dim * partial_rotary_factor (RoPE on the first rotary_dim dims)
    rope_theta: float
    # Gated DeltaNet
    lin_k_heads: int
    lin_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_kernel: int
    out_gate: str                 # activation of the output gate of linear attention
    # MoE
    experts: int
    topk: int
    moe_inter: int
    shared_inter: int
    norm_topk: bool
    # hyper-connections
    hc_count: int
    hc_lowrank: int
    # per-layer n-gram embedding (PLE)
    ple_layers: tuple             # zero-indexed layers with PLE
    ple_dim: int
    ple_conv_kernel: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_base: int
    ngram_vocab_div: int
    seed: int
    eos: int
    # QSA indexer
    idx_heads: int
    idx_dim: int
    idx_budget: int               # tokens selected from complete compressed blocks per query
    idx_ratio: int                # tokens per compressed key
    act: str = "silu"
    mrope_section: tuple = field(default=(11, 11, 10))
    tie: bool = False
    stored_layers: int = 0        # what the checkpoint of the configuration holds, also when this is a slice of it;
    stored_experts: int = 0       # 0: not known

    # derived
    @property
    def lin_key_dim(self):
        return self.lin_k_heads * self.lin_k_dim

    @property
    def lin_value_dim(self):
        return self.lin_v_heads * self.lin_v_dim

    @property
    def conv_dim(self):
        return 2 * self.lin_key_dim + self.lin_value_dim

    @property
    def ngram_heads(self):
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_conv_state(self):
        return (self.ple_conv_kernel - 1) * self.ngram_size   # dilation = ngram_size

    @property
    def idx_block_topk(self):
        return self.idx_budget // self.idx_ratio

    def linear_layers(self):
        return tuple(i for i, t in enumerate(self.layer_types) if t == "linear")

    def indexed_layers(self):
        return tuple(i for i, t in enumerate(self.layer_types) if t == "indexed")

    @staticmethod
    def from_config(c):
        c = Fields(c)
        t = Fields(c["text_config"]) if "text_config" in c else c
        rope = Fields(t.get("rope_parameters") or {})
        head_dim = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
        types = t.get("layer_types")
        if types is None:
            k = t.get("full_attention_interval", 4)
            types = ["linear_attention" if (i + 1) % k else "full_attention" for i in range(t["num_hidden_layers"])]
        lt = tuple("linear" if x == "linear_attention" else "indexed" for x in types)
        eos = t.get("eos_token_id", c.get("eos_token_id"))
        eos = eos[0] if isinstance(eos, list) else eos
        s = Spec(
            vocab=t["vocab_size"], hidden=t["hidden_size"], layers=t["num_hidden_layers"], layer_types=lt,
            eps=t.get("rms_norm_eps", 1e-6),
            heads=t["num_attention_heads"], kv_heads=t["num_key_value_heads"], head_dim=head_dim,
            rotary_dim=int(head_dim * rope.get("partial_rotary_factor", 1.0)),
            rope_theta=rope.get("rope_theta", t.get("rope_theta", 10000.0)),
            lin_k_heads=t.get("linear_num_key_heads", 16), lin_v_heads=t.get("linear_num_value_heads", 32),
            lin_k_dim=t.get("linear_key_head_dim", 128), lin_v_dim=t.get("linear_value_head_dim", 128),
            conv_kernel=t.get("linear_conv_kernel_dim", 4),
            out_gate=t.get("output_gate_type") or t.get("hidden_act", "silu"),
            experts=t.get("num_experts", 512), topk=t.get("num_experts_per_tok", 10),
            moe_inter=t["moe_intermediate_size"], shared_inter=t["shared_expert_intermediate_size"],
            norm_topk=t.get("norm_topk_prob", True),
            hc_count=t.get("hc_count", 4), hc_lowrank=t.get("hc_lowrank", 320),
            ple_layers=tuple(sorted(i - 1 for i in set(t.get("ple_layer_ids") or []))),
            ple_dim=t.get("ple_embed_dim") or t["hidden_size"], ple_conv_kernel=t.get("ple_conv_kernel_size", 4),
            ngram_size=t.get("ngram_size", 3), heads_per_ngram=t.get("heads_per_ngram", 8),
            ngram_vocab_base=t.get("ngram_vocab_size_base", 20_000_000),
            ngram_vocab_div=t.get("make_ngram_vocab_size_divisible_by", 128), seed=t.get("seed", 1234),
            eos=eos,
            idx_heads=t["indexer_n_heads"], idx_dim=t["indexer_head_dim"],
            idx_budget=t["indexer_budget"], idx_ratio=t["indexer_compress_ratio"],
            act=t.get("hidden_act", "silu"),
            mrope_section=tuple(rope.get("mrope_section", (11, 11, 10))),
            tie=bool(c.get("tie_word_embeddings", t.get("tie_word_embeddings", False))),
            stored_layers=t["num_hidden_layers"], stored_experts=t.get("num_experts", 512),
        )
        s.validate(t)
        for fields in {id(c): c, id(t): t}.values():
            fields.finish(_FIXED, _APART)
        rope.finish(dict(rope_type="default", type="default"), ("mrope_interleaved",))
        return s

    @staticmethod
    def from_hf(path):
        return Spec.from_config(json.load(open(os.path.join(path, "config.json"))))

    def validate(self, t=None):
        if self.out_gate not in ("sigmoid", "silu"):
            raise ValueError(f"qwen4_exp: output gate {self.out_gate}")
        if self.act != "silu":
            raise ValueError(f"qwen4_exp: activation {self.act}")
        if self.hc_count <= 1:
            raise ValueError("qwen4_exp: hc_count must be > 1")
        if not 0 < self.topk <= self.experts:
            raise ValueError("qwen4_exp: num_experts_per_tok out of range")
        if t is not None and t.get("indexer_kv_heads", 1) != 1:
            raise ValueError("qwen4_exp: QSA requires one indexer key head")
        if self.idx_budget % self.idx_ratio:
            raise ValueError("qwen4_exp: indexer budget must be divisible by the compression ratio")
        if self.rotary_dim > self.idx_dim:
            raise ValueError("qwen4_exp: attention RoPE must fit the QSA index head")
        if self.ple_layers:
            if self.ple_dim % self.ngram_heads:
                raise ValueError("qwen4_exp: ple_embed_dim must be divisible by the n-gram heads")
            if any(self.layer_types[i] != "linear" for i in self.ple_layers):
                raise ValueError("qwen4_exp: PLE only on linear-attention layers")
            if self.eos is None:
                raise ValueError("qwen4_exp: PLE needs eos_token_id")
