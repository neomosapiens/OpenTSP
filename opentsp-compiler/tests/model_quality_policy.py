"""Predeclared complete-checkpoint campaign; do not tune thresholds to outputs."""
import json

_POLICY = r'''{
  "version": 1,
  "checkpoint_identity": "97824fb1b3dbb728649eb4cd035e1ec6c8cf0a58b3708fa3414853b8c1f26698",
  "checkpoint_files": {
    "config.json": "ebf181497029449e55b66521224c55e156da5b265403416d8a56641e0dd1c150",
    "generation_config.json": "30192aa289d8cadfcba092e6ad67b5582c74e5e30c7e16bd44b717c855e0c072",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": "fd135005cdf021e08bab3363ea297c984751b57818a4993a35ed61d4e0354088",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
  },
  "model": {"layers": 8, "hidden": 64, "heads": 16, "ffn": 256, "vocab": 50257},
  "profile": "ref", "slots": 64, "max_context": 32, "chip_budget": 16,
  "texts": [
    "The little fox found a red ball. It took the ball home.",
    "Once there was a small bird. The bird wanted to learn to fly.",
    "Mia and Tom went to the park. They played until it was time to go home.",
    "A kind dog helped a lost cat. Soon the cat was safe with its family."
  ],
  "minimum_positions": 48,
  "precision": "f16 matrices/linear inputs, f16 embeddings and stored KV, f16 attention query/probabilities; f32 norms/activation/accumulation",
  "fp32_thresholds": {"max_abs": 0.1, "mean_abs": 0.01, "min_cosine": 0.9999, "min_top1_agreement": 0.95, "max_perplexity_ratio": 1.03},
  "precision_thresholds": {"max_abs": 0.05, "mean_abs": 0.005, "min_cosine": 0.99995, "min_top1_agreement": 0.95, "max_perplexity_ratio": 1.02},
  "max_kv_abs": 0.02
}'''


def policy():
    return json.loads(_POLICY)
