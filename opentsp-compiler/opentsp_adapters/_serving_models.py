"""Optional model bindings for the SDK adapter, separate from compiler passes.

Bindings share the source model's canonical configuration and resident names.
Preparation happens once during load; inputs() defines online host model work.
"""
import json
from pathlib import Path

import numpy as np

from tspc.faults import AdmissionError
from opentsp_models.spec import from_hf


class DenseModel:
    input_modes = frozenset({'hidden_states', 'token_ids'})
    weight_dtypes = frozenset({'f16'})
    def __init__(self, root):
        self.spec = from_hf(str(root))

    def __getattr__(self, name):
        return getattr(self.spec, name)

    def matches(self, root):
        return type(self)(root).spec.to_json() == self.spec.to_json()

    def _device_context_bound(self, deployment):
        for tmpl in deployment.get('templates', {}).values():
            for name, shape, _dt, role in tmpl.get('arg_specs', ()):
                if role == 'weight' and name in ('wpe', 'rope_cos_table'):
                    return int(shape[0])
        cap = deployment.get('capacity', {}).get('context')
        return int(cap) if cap is not None else int(self.spec.max_positions)

    def residents(self, root, deployment):
        from opentsp_models import weights
        values, embed = weights.residents(str(root), self.spec, deployment['slots'])
        if deployment.get('input_mode') == 'token_ids':
            ctx = self._device_context_bound(deployment)
            if not 1 <= ctx <= self.spec.max_positions:
                raise AdmissionError('device input tables require a declared supported context bound')
            if self.spec.positions == 'learned':
                values['wpe'] = np.ascontiguousarray(embed['wpe'][:ctx], np.float16)
            elif self.spec.positions == 'rope':
                d = self.spec.head_dim
                j = np.arange(0, d, 2, dtype=np.int64).astype(np.float32)
                inv = (np.float32(1.0) / (np.float32(self.spec.rope_theta) ** (j / np.float32(d)))).astype(np.float32)
                pos = np.arange(ctx, dtype=np.float32)[:, None]
                ang = (pos * inv[None, :]).astype(np.float32)
                c, si = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
                values['rope_cos_table'] = np.ascontiguousarray(np.concatenate([c, c], axis=-1), np.float32)
                values['rope_sin_table'] = np.ascontiguousarray(np.concatenate([-si, si], axis=-1), np.float32)
            if not self.spec.tied_head:
                emb = embed.get('wte', embed.get('wte_f32'))
                values['embedding'] = np.ascontiguousarray(emb.astype(np.float16))
            return values.__getitem__, None
        return values.__getitem__, embed

    def inputs(self, token, position, embed, deployment):
        return self.batch_inputs([token], [position], embed, deployment)

    def batch_inputs(self, tokens, positions, embed, deployment):
        if deployment.get('input_mode') == 'token_ids':
            return {'token_ids': np.asarray(tokens, np.int32)}
        from opentsp_adapters.observer import check_host_model_work
        from opentsp_models import weights
        check_host_model_work('building hidden-state inputs')
        rows = [weights.row_inputs(self.spec, embed, int(tok), int(pos)) for tok, pos in zip(tokens, positions, strict=True)]
        result = {'x': np.ascontiguousarray(np.stack([r[0] for r in rows]), np.float32)}
        if self.positions == 'rope':
            for idx, (name, heads) in enumerate(zip(('rope_cos_q', 'rope_sin_q', 'rope_cos_k', 'rope_sin_k'),
                                                    (self.heads, self.heads, self.kv_heads, self.kv_heads)), start=1):
                arr = np.stack([np.asarray(r[idx], np.float32).reshape(heads, self.head_dim) for r in rows])
                result[name] = np.ascontiguousarray(arr, np.float32)
        return result


class Qwen35Model:
    input_modes = frozenset({'hidden_states', 'token_ids'})
    weight_dtypes = frozenset({'f16', 'w4a8'})
    def __init__(self, root):
        from opentsp_models.qwen3_5 import Config
        from tspc.quantized_checkpoint import package_metadata
        config = (json.loads(package_metadata(root)['config.json'])
                  if (Path(root)/'serving-package.json').exists() else str(root))
        self.spec = Config(config)
        c = self.spec
        self.layers, self.vocab, self.hidden = c.layers, c.vocab, c.hidden
        self.heads, self.kv_heads, self.head_dim = c.H, c.Hkv, c.D
        self.max_positions = c.max_positions
        self.kv_layer_ids = tuple(i for i, kind in enumerate(c.types) if kind == 'full_attention')

    def matches(self, root):
        return type(self)(root).spec.to_json() == self.spec.to_json()

    def residents(self, root, deployment):
        from opentsp_models import qwen3_5 as Q
        from tspc.quantized_checkpoint import QuantizedCheckpoint, package_metadata
        from tspc.quantization import QuantizationSpec
        if deployment['weight_dtype'] != 'w4a8':
            values, embed = Q.load_weights(str(root), self.spec)
            return values.__getitem__, embed
        checkpoint = QuantizedCheckpoint(root)
        if not (Path(root)/'serving-package.json').is_file():
            raise AdmissionError('quantized serving requires a complete offline model package')
        package_metadata(root)
        if (checkpoint.spec != QuantizationSpec.from_json(deployment['quantization']) or
                checkpoint.identity != deployment.get('checkpoint_identity')):
            raise AdmissionError('checkpoint precision or identity differs from the compiled serving deployment')
        context = int(deployment.get('capacity', {}).get('context', 0))
        if not 1 <= context <= self.max_positions:
            raise AdmissionError('device input tables require a declared supported context bound')
        cache = {}
        if deployment['input_mode'] == 'token_ids':
            embedding = 'wte' if self.spec.tied else 'embedding'
            exceptions = {name: 'f16' for name, binding in checkpoint.manifest['bindings'].items()
                          if binding['kind'] == 'f16' and len(binding['shape']) == 2}
            tables = ({} if embedding in exceptions else
                      {embedding+'_scales': checkpoint.resident(embedding+'_scales')})
            cache.update(Q.device_input_weights(self.spec,
                tables, checkpoint.spec, context, precision_exceptions=exceptions))
        def resident(name):
            if name not in cache:
                cache[name] = checkpoint.resident(name)
            return cache[name]
        # The bundle controls every online operation. No dense dequantized
        # embedding is created for device token input.
        if deployment['input_mode'] != 'token_ids':
            raise AdmissionError('quantized SDK serving requires device token input')
        return resident, None

    def inputs(self, token, position, embed, deployment):
        return self.batch_inputs([token], [position], embed, deployment)

    def batch_inputs(self, tokens, positions, embed, deployment):
        if deployment['input_mode'] == 'token_ids':
            return {'token_ids': np.asarray(tokens, np.int32)}
        from opentsp_adapters.observer import check_host_model_work
        from opentsp_models import qwen3_5 as Q
        check_host_model_work('building hidden-state inputs')
        c = self.spec
        toks = np.asarray(tokens, np.int64)
        result = {'x': np.ascontiguousarray(embed['wte_f32'][toks], np.float32)}
        for idx, (prefix, heads) in enumerate((('q', c.H), ('k', c.Hkv))):
            pairs = [Q.rope_rows_np(c, int(pos), heads) for pos in positions]
            result[f'rope_cos_{prefix}'] = np.ascontiguousarray(np.stack([p[0] for p in pairs]), np.float32)
            result[f'rope_sin_{prefix}'] = np.ascontiguousarray(np.stack([p[1] for p in pairs]), np.float32)
        return result


# This is a source-model registry for the optional SDK, not a compiler language
# or lowering whitelist. General ONNX/tensor execution does not consult it.
_MODEL_BINDINGS = {'qwen3_5': Qwen35Model, 'qwen3_5_text': Qwen35Model}


def open_model(root):
    raw = json.loads((Path(root)/'config.json').read_text())
    kind = raw.get('model_type', raw.get('text_config', {}).get('model_type'))
    return _MODEL_BINDINGS.get(kind, DenseModel)(root)
