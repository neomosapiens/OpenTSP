"""Tiny random-weight models in Hugging Face format, one per supported architecture, for the profile matrix: small
enough for the smallest OpenTSP profiles (mini: 16 lanes, 256 words per slice), with every op of the family.

usage: tiny_model.py OUTDIR      -> OUTDIR/tiny-qwen3, OUTDIR/tiny-gpt2, OUTDIR/micro-qwen3 (one layer, for the 16-lane
                                    profiles, whose instruction fetch and text SRAM hold only small programs)
"""
import os
import sys

import torch


def main():
    out = sys.argv[1]
    torch.manual_seed(0)
    from transformers import GPT2Config, GPT2LMHeadModel, Qwen3Config, Qwen3ForCausalLM
    q = Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=512, rms_norm_eps=1e-6,
                    rope_theta=10000.0, tie_word_embeddings=False, attention_bias=False)
    g = GPT2Config(vocab_size=256, n_embd=64, n_layer=2, n_head=4, n_positions=512, n_inner=256,
                   activation_function="gelu_new")
    mq = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                     num_key_value_heads=1, head_dim=16, max_position_embeddings=512, rms_norm_eps=1e-6,
                     rope_theta=10000.0, tie_word_embeddings=False, attention_bias=False)
    for name, model in (("tiny-qwen3", Qwen3ForCausalLM(q)), ("tiny-gpt2", GPT2LMHeadModel(g)),
                        ("micro-qwen3", Qwen3ForCausalLM(mq))):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "norm" in n or n.endswith("ln_1.weight") or n.endswith("ln_2.weight") or n.endswith("ln_f.weight"):
                    p.copy_(1 + 0.1 * torch.randn_like(p))
                else:
                    p.normal_(0, 0.08)
        model.save_pretrained(os.path.join(out, name), safe_serialization=True)
        print(os.path.join(out, name))


if __name__ == "__main__":
    main()
