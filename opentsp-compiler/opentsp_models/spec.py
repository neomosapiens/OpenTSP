"""ModelSpec: a model's declared structure, the input of every backend.

A decoder-only transformer as data: per-layer attributes, dimensions and the KV state it keeps.
Built from a Hugging Face config for the families we support. The backend lowers op kinds
(`norm`, `positions`, `attention`, `mlp`), never model names, so a new model of a supported family
needs no backend change.
"""
import json
import math
import os
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelSpec:
    family: str                 # "gpt2" | "llama" (Llama, Qwen2/3, Mistral-style); informational
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    max_positions: int
    norm: str                   # "layernorm" | "rmsnorm"
    norm_eps: float
    positions: str              # "learned" | "rope"
    rope_theta: float = 0.0
    mlp: str = "gelu_tanh"      # "gelu_tanh" | "swiglu"
    qkv_bias: bool = False
    out_bias: bool = False
    mlp_bias: bool = False
    qk_norm: bool = False
    tied_head: bool = True
    state: str = "kv_full"

    @property
    def q_dim(self):
        return self.heads * self.head_dim

    @property
    def kv_dim(self):
        return self.kv_heads * self.head_dim

    def layer_params(self):
        """Parameters of one decoder layer (matrices and vectors)."""
        h, f = self.hidden, self.ffn
        n = h * (self.q_dim + 2 * self.kv_dim) + self.q_dim * h
        n += (2 if self.mlp == "swiglu" else 1) * h * f + f * h
        n += (2 if self.norm == "layernorm" else 1) * 2 * h
        n += (self.q_dim + 2 * self.kv_dim) * self.qkv_bias + h * self.out_bias + (f + h) * self.mlp_bias
        n += 2 * self.head_dim * self.qk_norm
        return n

    def kv_bytes_per_token_layer(self, elem=2):
        return 2 * self.kv_dim * elem

    def to_json(self):
        return asdict(self)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _flag(config, name, default):
    value = config.get(name, default)
    _require(type(value) is bool, f"{name} must be boolean")
    return value


def _validated(spec):
    for name in ('layers', 'hidden', 'heads', 'kv_heads', 'head_dim', 'ffn', 'vocab', 'max_positions'):
        value = getattr(spec, name)
        _require(type(value) is int and value > 0, f"{name} must be a positive integer")
    _require(spec.heads % spec.kv_heads == 0, "attention heads must be divisible by KV heads")
    _require(type(spec.norm_eps) in (int, float) and math.isfinite(spec.norm_eps) and spec.norm_eps > 0,
             "normalization epsilon must be finite and positive")
    if spec.positions == 'rope':
        _require(spec.head_dim % 2 == 0, "rotary head dimension must be even")
        _require(type(spec.rope_theta) in (int, float) and math.isfinite(spec.rope_theta) and spec.rope_theta > 0,
                 "rotary theta must be finite and positive")
    return spec


# Fields that do not change the logits: metadata, token ids, training, and defaults of the generation loop.
_INERT = frozenset("""
    _name_or_path _attn_implementation_autoset _commit_hash transformers_version model_type tokenizer_class
    torch_dtype dtype use_cache gradient_checkpointing initializer_range chunk_size_feed_forward tf_legacy_loss
    unsloth_fixed unsloth_version
    bos_token_id eos_token_id pad_token_id sep_token_id decoder_start_token_id forced_bos_token_id
    forced_eos_token_id suppress_tokens begin_suppress_tokens bad_words_ids prefix
    attention_dropout hidden_dropout attn_pdrop embd_pdrop resid_pdrop
    id2label label2id num_labels problem_type finetuning_task task_specific_params
    summary_activation summary_first_dropout summary_proj_to_labels summary_type summary_use_proj
    output_attentions output_hidden_states output_scores return_dict return_dict_in_generate torchscript
    use_bfloat16 is_decoder tie_encoder_decoder
    max_length max_new_tokens min_length do_sample early_stopping num_beams num_beam_groups diversity_penalty
    temperature top_k top_p typical_p epsilon_cutoff eta_cutoff repetition_penalty length_penalty
    no_repeat_ngram_size encoder_no_repeat_ngram_size num_return_sequences remove_invalid_values
    exponential_decay_length_penalty
""".split())
# Fields that change the model unless they hold this value.
_NEUTRAL = dict(use_sliding_window=False, is_encoder_decoder=False, pretraining_tp=1, is_causal=True, use_bidirectional_attention=False,
                pruned_heads={}, rope_interleaved=False)
_CONSUMED = {
    "gpt2": frozenset("""architectures add_cross_attention activation_function scale_attn_weights
        scale_attn_by_inverse_layer_idx reorder_and_upcast_attn tie_word_embeddings n_embd n_head n_layer n_inner
        n_positions n_ctx vocab_size layer_norm_epsilon""".split()),
    "llama": frozenset("""architectures add_cross_attention hidden_size num_attention_heads head_dim hidden_act
        attention_bias mlp_bias sliding_window use_sliding_window max_window_layers layer_types
        partial_rotary_factor rope_theta rope_scaling rope_parameters num_hidden_layers num_key_value_heads
        intermediate_size vocab_size max_position_embeddings rms_norm_eps tie_word_embeddings""".split()),
}
_CAUSAL = dict(gpt2="GPT2LMHeadModel", llama="LlamaForCausalLM", qwen2="Qwen2ForCausalLM", qwen3="Qwen3ForCausalLM",
               mistral="MistralForCausalLM")


def refuse_unknown(c, supported, consumed):
    """A field that nobody interprets can change the model, so it is refused. Null means that a field is not set."""
    _require(c.get('quantization_config') is None and c.get('compression_config') is None,
             "quantized checkpoints are unsupported")
    architectures = c.get('architectures')
    _require(architectures is None or list(architectures) in ([], *([name] for name in supported)),
             f"unsupported architectures {architectures!r}: {' or '.join(supported)} is supported")
    for name, value in sorted(c.items()):
        if value is None or name in _INERT or name in consumed:
            continue
        if name in _NEUTRAL:
            _require(type(value) is type(_NEUTRAL[name]) and value == _NEUTRAL[name], f"{name}={value!r} is unsupported")
            continue
        raise ValueError(f"config field {name}={value!r} is not understood and could change the model")


class Fields(dict):
    """A configuration that remembers which of its fields were read, so that the others can be refused."""

    def __init__(self, fields):
        super().__init__(fields)
        self.read = set()

    def __getitem__(self, name):
        """A field that the model needs."""
        self.read.add(name)
        value = super().get(name)
        _require(value is not None, f"config field {name} is missing")
        return value

    def get(self, name, default=None):
        self.read.add(name)
        return super().get(name, default)

    def finish(self, neutral=None, apart=()):
        """Refuse a field that nobody read and that could change the model. `neutral` holds the only values that the
        model computes for the fields that it does not read, and `apart` starts the names of parts that it leaves out."""
        expected = {**_NEUTRAL, **(neutral or {})}
        for name in self.get("architectures") or ():
            _require(str(name).endswith(("ForCausalLM", "ForConditionalGeneration")), f"unsupported architecture {name!r}")
        for name, value in sorted(self.items()):
            if value is None or name in self.read or name in _INERT or name.startswith(tuple(apart)):
                continue
            _require(name in expected, f"config field {name}={value!r} is not understood and could change the model")
            _require(value == expected[name] and isinstance(value, bool) == isinstance(expected[name], bool),
                     f"{name}={value!r} is unsupported")


def from_hf(path):
    """Normalize supported checkpoint semantics; refuse unrepresented variants."""
    with open(os.path.join(path, "config.json")) as source:
        c = json.load(source)
    t = c["model_type"]
    if t in _CAUSAL:
        _require(not _flag(c, 'add_cross_attention', False), "cross attention is unsupported")
        refuse_unknown(c, [_CAUSAL[t]], _CONSUMED["gpt2" if t == "gpt2" else "llama"])
    if t == "gpt2":
        _require(c.get("activation_function", "gelu_new") == "gelu_new", "unsupported GPT-2 activation")
        _require(_flag(c, 'scale_attn_weights', True), "unscaled GPT-2 attention is unsupported")
        _require(not _flag(c, 'scale_attn_by_inverse_layer_idx', False), "layer-scaled attention is unsupported")
        _require(not _flag(c, 'reorder_and_upcast_attn', False), "upcast attention is unsupported")
        _require(_flag(c, 'tie_word_embeddings', True), "untied GPT-2 head is unsupported")
        _require(c.get('n_ctx') in (None, c["n_positions"]), "GPT-2 n_ctx differs from n_positions")
        h, nh = c["n_embd"], c["n_head"]
        _require(type(h) is int and type(nh) is int and nh > 0 and h > 0 and h % nh == 0,
                 "GPT-2 hidden dimension must be divisible by positive heads")
        return _validated(ModelSpec("gpt2", c["n_layer"], h, nh, nh, h // nh,
                         c.get("n_inner") if c.get("n_inner") is not None else 4 * h, c["vocab_size"],
                         c["n_positions"], "layernorm", c["layer_norm_epsilon"], "learned", mlp="gelu_tanh",
                         qkv_bias=True, out_bias=True, mlp_bias=True, tied_head=True))
    if t in ("llama", "qwen2", "qwen3", "mistral"):
        h, nh = c["hidden_size"], c["num_attention_heads"]
        _require(type(h) is int and type(nh) is int and h > 0 and nh > 0,
                 "hidden dimension and heads must be positive integers")
        if c.get('head_dim') is None:
            _require(h % nh == 0, "hidden dimension must be divisible by heads")
        hd = c.get("head_dim") if c.get('head_dim') is not None else h // nh
        _require(c.get("hidden_act", "silu") == "silu", "unsupported decoder activation")
        attention_bias = _flag(c, 'attention_bias', t == 'qwen2')
        _require(attention_bias == (t == 'qwen2'), "unsupported family attention bias policy")
        _require(not _flag(c, 'mlp_bias', False), "biased gated MLP is unsupported")
        sliding = c.get('sliding_window')
        sliding_enabled = _flag(c, 'use_sliding_window', sliding is not None)
        _require(not sliding_enabled, "sliding-window checkpoint attention is unsupported")
        kinds = c.get('layer_types')
        _require(kinds is None or kinds == ['full_attention'] * c["num_hidden_layers"],
                 "layer types other than full attention are unsupported")
        _require(c.get('partial_rotary_factor', 1.0) == 1.0, "partial rotary embeddings are unsupported")
        theta = c.get('rope_theta', 10000.0)
        for field in ('rope_scaling', 'rope_parameters'):
            rope = c.get(field)
            if rope is None:
                continue
            _require(isinstance(rope, dict) and rope.get('rope_type', rope.get('type', 'default')) == 'default'
                     and set(rope) <= {'rope_type', 'type', 'rope_theta', 'partial_rotary_factor'}
                     and rope.get('partial_rotary_factor', 1.0) == 1.0, "scaled or extended rotary embeddings are unsupported")
            if 'rope_theta' in rope:
                _require(('rope_theta' not in c or theta == rope['rope_theta'])
                         and (field != 'rope_parameters' or not c.get('rope_scaling')
                              or 'rope_theta' not in c['rope_scaling'] or theta == rope['rope_theta']),
                         "conflicting rotary theta declarations")
                theta = rope['rope_theta']
        return _validated(ModelSpec("llama", c["num_hidden_layers"], h, nh, c.get("num_key_value_heads", nh), hd,
                         c["intermediate_size"], c["vocab_size"], c.get("max_position_embeddings", 4096),
                         "rmsnorm", c["rms_norm_eps"], "rope", rope_theta=theta, mlp="swiglu",
                         qkv_bias=attention_bias, qk_norm=t == "qwen3",
                         tied_head=_flag(c, 'tie_word_embeddings', False)))
    raise ValueError(f"no ModelSpec mapping for model_type {t!r}")
