"""Checkpoint flags must be represented or refused before graph construction."""
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np


GPT = dict(model_type='gpt2', n_embd=16, n_head=2, n_layer=2,
           n_positions=32, vocab_size=20, layer_norm_epsilon=1e-5)
LLAMA = dict(model_type='llama', hidden_size=16, num_attention_heads=2,
             num_hidden_layers=2, intermediate_size=32, vocab_size=20, rms_norm_eps=1e-6)


class ModelSpecAdmission(unittest.TestCase):
    def parse(self, config):
        from opentsp_models.spec import from_hf
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'config.json').write_text(json.dumps(config))
            return from_hf(directory)

    def test_unrepresented_semantics_refuse(self):
        cases = [(GPT, k, v) for k,v in (
            ('activation_function','relu'), ('scale_attn_weights',False),
            ('scale_attn_by_inverse_layer_idx',True), ('reorder_and_upcast_attn',True),
            ('add_cross_attention',True), ('tie_word_embeddings',False),
            ('n_head',3), ('n_layer',0), ('layer_norm_epsilon',float('nan')))]
        cases += [(LLAMA, k, v) for k,v in (
            ('hidden_act','relu'), ('attention_bias',True), ('mlp_bias',True),
            ('sliding_window',16), ('rope_scaling',{'rope_type':'linear','factor':2}),
            ('rope_parameters',{'rope_type':'yarn','rope_theta':10000}),
            ('partial_rotary_factor',0.5), ('head_dim',3), ('num_key_value_heads',3))]
        for config,key,value in cases:
            with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                self.parse(dict(config, **{key:value}))

    def test_default_rotary_parameters_are_mapped(self):
        self.assertEqual(self.parse(dict(LLAMA, rope_parameters={
            'rope_type':'default', 'rope_theta':1000000})).rope_theta, 1000000)
        with self.assertRaises(ValueError):
            self.parse(dict(LLAMA, rope_theta=10000, rope_parameters={
                'rope_type':'default', 'rope_theta':1000000}))
        self.assertEqual(self.parse(dict(LLAMA, model_type='qwen2')).qkv_bias, True)
        self.parse(dict(LLAMA, model_type='qwen2', use_sliding_window=False, sliding_window=16))

    def test_optimized_python_cannot_disable_semantic_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'config.json').write_text(json.dumps(dict(GPT, activation_function='relu')))
            result = subprocess.run([sys.executable, '-O', '-c',
                'from opentsp_models.spec import from_hf; from_hf(__import__("sys").argv[1])', directory],
                env=dict(os.environ), capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('ValueError', result.stderr)


    def test_fields_that_change_the_model_refuse(self):
        """Every one of these was accepted and ignored."""
        for config, change in (
                (LLAMA, dict(quantization_config=dict(quant_method='gptq', bits=4))),
                (LLAMA, dict(compression_config=dict(format='int-quantized'))),
                (LLAMA, dict(architectures=['LlamaForSequenceClassification'])),
                (LLAMA, dict(architectures=['LlamaModel'])), (GPT, dict(architectures=['GPT2DoubleHeadsModel'])),
                (LLAMA, dict(auto_map={'AutoModelForCausalLM': 'modeling_x.X'})),
                (LLAMA, dict(layer_types=['sliding_attention', 'full_attention'])),
                (LLAMA, dict(layer_types=['full_attention'])),
                (LLAMA, dict(is_causal=False)), (LLAMA, dict(use_bidirectional_attention=True)),
                (LLAMA, dict(is_encoder_decoder=True)), (LLAMA, dict(pretraining_tp=2)),
                (LLAMA, dict(pretraining_tp=True)), (LLAMA, dict(pruned_heads={'0': [1]})),
                (LLAMA, dict(num_local_experts=8)), (LLAMA, dict(final_logit_softcapping=30.0)),
                (LLAMA, dict(logits_scaling=8.0)), (LLAMA, dict(num_nextn_predict_layers=1)),
                (LLAMA, dict(lm_head_bias=True)), (LLAMA, dict(rope_local_base_freq=1e4)),
                (LLAMA, dict(rope_parameters=dict(rope_type='default', partial_rotary_factor=0.5))),
                (GPT, dict(n_ctx=16)), (GPT, dict(hidden_size=16)), (LLAMA, dict(a_field_of_the_future=False))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.parse(dict(config, **change))

    def test_fields_that_do_not_change_the_model_pass(self):
        metadata = dict(_name_or_path='x', transformers_version='5.19.0', torch_dtype='bfloat16', dtype='bfloat16',
                        use_cache=True, bos_token_id=1, eos_token_id=[2, 3], pad_token_id=None, initializer_range=0.02,
                        id2label={'0': 'LABEL_0'}, label2id={'LABEL_0': 0}, is_encoder_decoder=False, pruned_heads={},
                        output_attentions=False, return_dict=True, problem_type=None, temperature=1.0, top_k=50)
        plain = self.parse(LLAMA)
        self.assertEqual(self.parse(dict(LLAMA, architectures=['LlamaForCausalLM'], pretraining_tp=1, is_causal=True,
                                         layer_types=['full_attention']*2, quantization_config=None,
                                         a_field_of_the_future=None, **metadata)), plain)
        self.assertEqual(self.parse(dict(GPT, architectures=['GPT2LMHeadModel'], n_ctx=32, resid_pdrop=0.1,
                                         summary_type='cls_index', **metadata)), self.parse(GPT))


def _tensors(kind):
    """The tensors of a complete checkpoint of GPT or LLAMA."""
    rng = np.random.default_rng(0)
    if kind == 'gpt2':
        layer = {'ln_1.weight': (16,), 'ln_1.bias': (16,), 'ln_2.weight': (16,), 'ln_2.bias': (16,),
                 'attn.c_attn.weight': (16, 48), 'attn.c_attn.bias': (48,), 'attn.c_proj.weight': (16, 16),
                 'attn.c_proj.bias': (16,), 'mlp.c_fc.weight': (16, 64), 'mlp.c_fc.bias': (64,),
                 'mlp.c_proj.weight': (64, 16), 'mlp.c_proj.bias': (16,)}
        shapes = {f'h.{i}.{k}': v for i in range(2) for k, v in layer.items()}
        shapes.update({'ln_f.weight': (16,), 'ln_f.bias': (16,), 'wte.weight': (20, 16), 'wpe.weight': (32, 16)})
    else:
        layer = {'input_layernorm': (16,), 'post_attention_layernorm': (16,), 'mlp.gate_proj': (32, 16),
                 'mlp.up_proj': (32, 16), 'mlp.down_proj': (16, 32),
                 **{f'self_attn.{n}_proj': (16, 16) for n in 'qkvo'}}
        shapes = {f'model.layers.{i}.{k}.weight': v for i in range(2) for k, v in layer.items()}
        shapes.update({'model.norm.weight': (16,), 'model.embed_tokens.weight': (20, 16), 'lm_head.weight': (20, 16)})
    return {k: rng.standard_normal(v).astype(np.float32) for k, v in shapes.items()}


class CheckpointAdmission(unittest.TestCase):
    def load(self, config, files, index=None):
        from safetensors.numpy import save_file
        from opentsp_models.spec import from_hf
        from opentsp_models.weights import residents
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config.json').write_text(json.dumps(config))
            for name, tensors in files.items():
                save_file(tensors, root/name)
            if index is not None:
                (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map': index}))
            return residents(directory, from_hf(directory), 8)[0]

    def test_complete_checkpoints_load(self):
        gpt, llama = _tensors('gpt2'), _tensors('llama')
        plain = self.load(GPT, {'model.safetensors': gpt})
        published = {'transformer.' + k: v for k, v in gpt.items()}
        published.update({'transformer.h.0.attn.bias': np.ones((1, 1, 4, 4), np.uint8),
                          'transformer.h.0.attn.masked_bias': np.float32([-1e4]), 'lm_head.weight': gpt['wte.weight']})
        again = self.load(GPT, {'model.safetensors': published})
        self.assertEqual({k: v.tobytes() for k, v in plain.items()}, {k: v.tobytes() for k, v in again.items()})
        plain = self.load(LLAMA, {'model.safetensors': llama})
        names = sorted(llama)
        shards = {'a.safetensors': {k: llama[k] for k in names[:9]}, 'b.safetensors': {k: llama[k] for k in names[9:]}}
        index = {k: file for file, tensors in shards.items() for k in tensors}
        # The index decides which files belong to the model. A second copy in another format does not.
        shards['consolidated.safetensors'] = {'layers.0.attention.wq.weight': np.zeros((2, 2), np.float32)}
        again = self.load(LLAMA, shards, index)
        self.assertEqual({k: v.tobytes() for k, v in plain.items()}, {k: v.tobytes() for k, v in again.items()})
        old = dict(llama, **{'model.layers.0.self_attn.rotary_emb.inv_freq': np.ones(4, np.float32)})
        self.load(LLAMA, {'model.safetensors': old})
        self.load(dict(LLAMA, tie_word_embeddings=True), {'model.safetensors': dict(
            llama, **{'lm_head.weight': llama['model.embed_tokens.weight']})})

    def test_other_checkpoints_refuse(self):
        llama, gpt = _tensors('llama'), _tensors('gpt2')
        q = 'model.layers.0.self_attn.q_proj.'
        quantized = {k: v for k, v in llama.items() if k != q + 'weight'}
        quantized.update({q + 'qweight': np.zeros((2, 16), np.int32), q + 'scales': np.ones((1, 16), np.float32)})
        large = dict(llama, **{q + 'weight': np.full((16, 16), 1e6, np.float32)})
        cases = {
            'integer weight': (LLAMA, dict(llama, **{q + 'weight': np.ones((16, 16), np.int8)}), 'I8'),
            'fp8 weight with a scale': (LLAMA, dict(llama, **{q + 'weight_scale': np.ones(1, np.float32)}), 'does not use'),
            'gptq pieces': (LLAMA, quantized, 'no tensor'),
            'adapter': (LLAMA, dict(llama, **{q + 'lora_A.weight': np.ones((1, 16), np.float32)}), 'does not use'),
            'third layer': (LLAMA, dict(llama, **{'model.layers.2.mlp.up_proj.weight': np.ones((32, 16), np.float32)}),
                            'does not use'),
            'attention bias': (LLAMA, dict(llama, **{q + 'bias': np.ones(16, np.float32)}), 'does not use'),
            'tied head that differs': (dict(LLAMA, tie_word_embeddings=True), llama, 'different values'),
            'gpt2 head that differs': (GPT, dict(gpt, **{'lm_head.weight': gpt['wte.weight'] + 1}), 'different values'),
            'gpt2 classifier': (GPT, dict(gpt, **{'score.weight': np.ones((2, 16), np.float32)}), 'does not use'),
            'overflow': (LLAMA, large, 'binary16'),
        }
        for name, (config, tensors, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self.load(config, {'model.safetensors': tensors})
        with self.assertRaisesRegex(ValueError, 'more than once'):
            self.load(LLAMA, {'a.safetensors': llama, 'b.safetensors': {'lm_head.weight': llama['lm_head.weight']}})


if __name__ == '__main__': unittest.main()
