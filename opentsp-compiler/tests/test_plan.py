"""tspc ModelSpec + placement checks (pure Python, no OpenTSP needed): python3 -m tests.test_plan from opentsp-compiler."""
import json
import os
import tempfile

from tspc.plan import Tiled, place
from opentsp_models.spec import from_hf

CFGS = {
    "gpt2": {"model_type": "gpt2", "n_embd": 768, "n_head": 12, "n_layer": 12, "n_positions": 1024, "vocab_size": 50257,
             "layer_norm_epsilon": 1e-5, "activation_function": "gelu_new"},
    "qwen3-0.6b": {"model_type": "qwen3", "hidden_size": 1024, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
                   "num_hidden_layers": 28, "intermediate_size": 3072, "vocab_size": 151936, "max_position_embeddings": 40960,
                   "rms_norm_eps": 1e-6, "rope_theta": 1000000, "tie_word_embeddings": True, "hidden_act": "silu"},
}


def spec(name):
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(CFGS[name], f)
        return from_hf(d)


def test_spec():
    g, q = spec("gpt2"), spec("qwen3-0.6b")
    assert (g.head_dim, g.ffn, g.norm, g.positions, g.mlp) == (64, 3072, "layernorm", "learned", "gelu_tanh")
    assert (q.kv_heads, q.head_dim, q.norm, q.positions, q.mlp, q.qk_norm, q.tied_head) == (8, 128, "rmsnorm", "rope", "swiglu", True, True)
    assert abs(g.layer_params() - 7_087_872) < 1, g.layer_params()        # GPT-2 small: 7.09M per layer


def test_place():
    g, q = spec("gpt2"), spec("qwen3-0.6b")
    p = place(g, lay=Tiled(256, 2), pool_slots=1024)
    layers = [l for c in p.chips if c.role == "layers" for l in c.layers]
    assert layers == list(range(12)) and p.n_chips == 3
    heads = [c.vocab_rows for c in p.chips if c.role == "head"]
    assert heads[0][0] == 0 and heads[-1][1] >= 50257 and all(a[1] == b[0] for a, b in zip(heads, heads[1:]))
    assert all(max(c.load.values()) <= p.usable_words_per_slice for c in p.chips)
    assert place(q, lay=Tiled(256, 2), pool_slots=1024).n_chips == 13
    try:
        place(q, lay=Tiled(128, 1), pool_slots=1024)
        raise AssertionError("a Qwen3-0.6B layer cannot fit the 128-lane, one-group layout")
    except ValueError:
        pass

    try:
        place(g, lay=Tiled(256, 2), max_layers_per_chip=0)
    except ValueError as exc:
        assert "max_layers_per_chip" in str(exc)
    else:
        raise AssertionError("zero layers per chip must be rejected")


if __name__ == "__main__":
    test_spec()
    test_place()
    print("ok")
