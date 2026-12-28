"""Qwen source metadata must represent or refuse numerical configuration flags."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


class QwenConfigAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec('torch') is None:
            raise AssertionError('missing required dependency: torch')

    def test_unrepresented_semantics_and_invalid_geometry_refuse(self):
        from opentsp_models.qwen3_5 import Config
        from qwen35_check import TINY
        cases = [('hidden_act', 'relu'), ('attention_bias', True), ('mlp_bias', True),
                 ('attn_output_gate', False), ('mamba_ssm_dtype', 'bfloat16'),
                 ('num_key_value_heads', 3), ('linear_num_value_heads', 3),
                 ('hidden_size', True), ('rms_norm_eps', float('nan')),
                 ('layer_types', ['full_attention']), ('layer_types', ['unknown']*4),
                 ('rope_parameters', {'rope_type': 'linear', 'factor': 2., 'rope_theta': 10000}),
                 ('rope_parameters', {'rope_type': 'default', 'partial_rotary_factor': .3}),
                 ('rope_scaling', {'rope_type': 'linear', 'factor': 2.})]
        for key, value in cases:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                Config(dict(TINY, **{key: value}))

    def test_default_embedding_tie_matches_hf_and_conflicting_flags_refuse(self):
        from opentsp_models.qwen3_5 import Config
        from qwen35_check import TINY
        raw = dict(TINY)
        raw.pop('tie_word_embeddings')
        self.assertFalse(Config(raw).tied)
        self.assertFalse(Config(dict(TINY, tie_word_embeddings=False)).tied)
        with self.assertRaises(ValueError):
            Config({'tie_word_embeddings': True, 'text_config': dict(TINY, tie_word_embeddings=False)})

    def test_canonical_config_preserves_source_semantics_and_head_only_form(self):
        from opentsp_models.qwen3_5 import Config
        from qwen35_check import TINY
        config = Config(TINY)
        canonical = config.to_json()
        self.assertEqual(canonical['hidden_act'], 'silu')
        self.assertIs(canonical['attention_bias'], False)
        self.assertIs(canonical['attn_output_gate'], True)
        self.assertEqual(canonical['mamba_ssm_dtype'], 'float32')
        self.assertEqual(Config(canonical).to_json(), canonical)
        self.assertEqual(config.with_layers([]).types, [])
        self.assertEqual(config.with_layers([]).layers, 0)

    def test_fields_that_change_the_model_refuse(self):
        from opentsp_models.qwen3_5 import Config
        from qwen35_check import TINY
        cases = dict(quantization_config={'quant_method': 'fp8'}, compression_config={'format': 'float-quantized'},
                     logits_scaling=8., architectures=['Qwen3_5ForSequenceClassification'], num_experts=4,
                     is_encoder_decoder=True)
        for key, value in cases.items():
            for name, config in (('text', dict(TINY, **{key: value})), ('outer', {'text_config': dict(TINY), key: value}),
                                 ('inner', {'text_config': dict(TINY, **{key: value})})):
                with self.subTest(key, place=name), self.assertRaises(ValueError):
                    Config(config)

    def test_published_configurations_pass(self):
        from opentsp_models.qwen3_5 import Config
        from qwen35_check import TINY
        text = dict(TINY, model_type='qwen3_5_text', dtype='bfloat16', attn_output_gate=True, mamba_ssm_dtype='float32',
                    mlp_only_layers=[], mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False, eos_token_id=3,
                    full_attention_interval=4, use_cache=True, initializer_range=.02, id2label={'0': 'LABEL_0'},
                    output_attentions=False, return_dict=True, attention_dropout=0.)
        outer = dict(text_config=text, model_type='qwen3_5', architectures=['Qwen3_5ForConditionalGeneration'],
                     vision_config={'depth': 2}, image_token_id=1, video_token_id=2, vision_start_token_id=3,
                     vision_end_token_id=4, tie_word_embeddings=text['tie_word_embeddings'], transformers_version='5.19.0')
        self.assertEqual(Config(outer).to_json(), Config(TINY).to_json())


class QwenCheckpointAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec('torch') is None:
            raise AssertionError('missing required dependency: torch')

    def tensors(self, config, prefix='model.'):
        import torch
        from opentsp_models import qwen3_5 as Q
        c, rng, held = Q.Config(config), torch.Generator().manual_seed(0), {}
        for l in range(c.layers):
            for name, shape, _ in Q.layer_weights(c, l):
                shape = [c.conv_dim, 1, c.K] if name == 'conv_w' else shape
                held[f'{prefix}layers.{l}.{Q.HF[name]}'] = torch.randn(shape, generator=rng)
        held[prefix + 'norm.weight'] = torch.ones(c.hidden)
        held[prefix + 'embed_tokens.weight'] = torch.randn(c.vocab, c.hidden, generator=rng)
        return held

    def load(self, config, tensors, **change):
        from safetensors.torch import save_file
        from opentsp_models import qwen3_5 as Q
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/'config.json').write_text(json.dumps(config))
            save_file(tensors, Path(root)/'model.safetensors')
            weights, embedding = Q.load_weights(root, Q.load_config(root, **change))
        return {**weights, **embedding}

    def test_01_complete_checkpoints_load(self):
        import torch
        from qwen35_check import TINY
        config = dict(TINY, tie_word_embeddings=True)
        first = self.load(config, self.tensors(config))
        published = self.tensors(config, 'model.language_model.')
        published.update({'mtp.layers.0.mlp.up_proj.weight': torch.ones(2, 2), 'model.visual.blocks.0.x': torch.ones(2),
                          'lm_head.weight': published['model.language_model.embed_tokens.weight'].clone()})
        again = self.load(config, published)
        self.assertEqual({k: v.tobytes() for k, v in first.items()}, {k: v.tobytes() for k, v in again.items()})
        cut = self.load(config, self.tensors(config), layers=1)
        self.assertEqual({k for k in first if not k.startswith(('l1_', 'l2_', 'l3_'))}, set(cut))
        for name, value in cut.items():
            self.assertEqual(value.tobytes(), first[name].tobytes(), name)

    def test_02_other_checkpoints_refuse(self):
        import torch
        from qwen35_check import TINY
        config = dict(TINY, tie_word_embeddings=True)
        held = self.tensors(config)
        q = 'model.layers.0.mlp.up_proj.'
        whole = held[q + 'weight']
        cases = {
            'fp8': ({q + 'weight': whole.to(torch.float8_e4m3fn), q + 'weight_scale': torch.ones(1)}, 'F8_E4M3'),
            'int8': ({q + 'weight': whole.to(torch.int8), q + 'SCB': torch.ones(len(whole))}, 'I8'),
            'scale of a float matrix': ({q + 'weight_scale': torch.ones(1)}, 'does not use'),
            'adapter': ({q + 'lora_A.weight': torch.ones(2, 2)}, 'does not use'),
            'another layer': ({'model.layers.9.mlp.up_proj.weight': whole.clone()}, 'does not use'),
            'tied head that differs': ({'lm_head.weight': held['model.embed_tokens.weight'] + 1}, 'different values'),
            'overflow': ({q + 'weight': whole * 1e8}, 'does not fit'),
        }
        for name, (change, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self.load(config, {**held, **change})
        held.pop(q + 'weight')
        with self.assertRaisesRegex(ValueError, 'no tensor'):
            self.load(config, held)

    def test_03_integers_without_a_known_scale_refuse_in_every_loader(self):
        import torch
        from opentsp_models import qwen4_exp
        from opentsp_models.weights import plain
        from safetensors.torch import save_file
        for kind in (torch.int8, torch.float8_e4m3fn, torch.int64):
            with self.subTest(kind), self.assertRaisesRegex(ValueError, 'without a scale'):
                plain('w', torch.ones(2).to(kind))
            with tempfile.TemporaryDirectory() as root:
                save_file({'w': torch.ones(2).to(kind)}, Path(root)/'model.safetensors')
                read, _ = qwen4_exp._open_safetensors(root)
                with self.subTest(kind, loader='qwen4'), self.assertRaisesRegex(ValueError, 'quantized'):
                    read('w')
        self.assertEqual(plain('w', torch.ones(2, dtype=torch.bfloat16)).tolist(), [1, 1])


if __name__ == '__main__': unittest.main()
