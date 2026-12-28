"""Models that are cut into stages, also with quantized matrices, run on the simulated chips as the uncut step function."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from test_hybrid_checkpoints import DEEPSEEK, KIMI
from tspc.quantization import QuantizationSpec

TOOLS = [os.environ.get(name) for name in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM")]
SLOTS, TOKENS = 32, (5, 17, 42, 9)
# Inputs that lie next to a rounding border of the 8-bit activations flip with the f16 arithmetic of the device: moving the
# quantized inputs of the dense reference by one f16 rounding (2^-11) moves its logits by up to 0.058 in 100 trials.
FLIPS = .06
PER_ROW = QuantizationSpec(version=2, group_size=8, activation="dynamic_symmetric_per_row", activation_scaling="square_rsqrt_f32")
PER_GROUP = QuantizationSpec(version=3, group_size=8, activation="dynamic_symmetric_per_input_group",
                             activation_scaling="square_rsqrt_f32")


class Stages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [name for name in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM") if not os.environ.get(name)]
        if missing:
            raise AssertionError(f"missing required native tools and ISS environment variables: {missing}")

    def compare(self, family, spec, vocab, stages, host, chips=1, rows=1, quantization=None, tolerance=.02, **options):
        """Run a model with random weights by a plan, and compare the logits of each token with the uncut step function.

        Each stage has `chips` tensor-parallel chips for each of its `rows` rows, which are data-parallel."""
        from opentsp_models import ModelLayers
        from opentsp_models.matrix import quantized_residents
        from tspc.executor import StepBatch
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
        from tspc.staged import compile_plan_compositional
        rng = np.random.default_rng(3)
        shape = (rows, SLOTS // 16, SLOTS, rows + 1)
        types = {"f16": np.float16, "f32": np.float32, "i32": np.int32}
        plain = ModelLayers.from_spec(family, spec, **options)
        weights = {name: (rng.standard_normal(size) * (.25 if len(size) > 1 else .1) + (len(size) == 1)).astype(types[dtype])
                   for name, size, dtype, role in plain.source.stage_step(0, plain.layers, *shape, True, False).specs
                   if role == "weight"}
        model = plain if quantization is None else ModelLayers.from_spec(family, spec, quantization=quantization, **options)
        step = model.source.stage_step(0, model.layers, *shape, True, False)
        if quantization is not None:
            weights = quantized_residents(weights, step.specs, quantization)
        embedding = rng.standard_normal((vocab, 16)).astype(np.float32)
        states = {name: np.zeros(size, types[dtype]) for name, size, dtype, role in step.specs if role == "state"}
        inputs = []
        for position, token in enumerate(TOKENS):
            given = [host(spec, position, embedding[token + 3 * row]) if options.get("input_mode") != "token_ids" else
                     {"token_ids": np.array([token + 3 * row], np.int32)} for row in range(rows)]
            inputs.append({name: np.concatenate([row[name] for row in given]) for name in given[0]})
        first_slot, one = 16 * np.arange(rows, dtype=np.int32), np.ones(rows, np.int32)
        tables = np.stack([first_slot // 16] + [0 * one] * (SLOTS // 16 - 1), 1) if rows > 1 else None
        expected = []
        for position, given in enumerate(inputs):
            args = {**weights, **states, **given, "lens": (position + 1) * one, "sslots": np.arange(rows, dtype=np.int32),
                    "tables": np.arange(SLOTS // 16, dtype=np.int32)[None] if rows == 1 else tables,
                    "pos": position * one, "slots": first_slot + position}
            with torch.no_grad():
                logits, *after = step(*(torch.from_numpy(args[name]) for name, *_ in step.specs))
            states = dict(zip(states, (value.numpy() for value in after), strict=True))
            expected.append(logits.numpy())

        axes = [dict(name="dp", size=rows)] * (rows > 1) + [dict(name="tp", size=chips)]
        chips *= rows
        plan = dict(version=1, profile="ref",
                    meshes=[dict(name=f"m{i}", axes=axes,
                                 chips=list(range(i * chips, (i + 1) * chips))) for i in range(len(stages))],
                    stages=[dict(id=i, mesh=f"m{i}", mode="explicit", first_layer=first, end_layer=end)
                            for i, (first, end) in enumerate(stages)])
        if quantization is not None:
            plan.update(weight_dtype="w4a8", quantization=quantization.to_json())
        if options:
            plan.update(input_mode=options["input_mode"], capacity=dict(context=options["context_bound"]))
        with tempfile.TemporaryDirectory() as work:
            compile_plan_compositional(model, plan, *TOOLS, rows=rows, slots=SLOTS, state_slots=rows + 1, work_dir=work)
            manifest = DeploymentManifest.read(Path(work) / "deployment.json")
            admission = admit_cluster(manifest, list(range(chips * len(stages))), manifest.topology())
            cluster = BundleLoader(TOOLS[2], link_latency=209).load(admission, weights.__getitem__)
            try:
                for position, given in enumerate(inputs):
                    given = {name: value for name, value in given.items() if name not in ("sslots", "pos", "slots")}
                    result = cluster.replicas[0].step(StepBatch(
                        given, first_slot + position, np.zeros((1, 1), np.int32) if rows == 1 else tables,
                        (position + 1) * one, np.arange(rows + 1, dtype=np.int32),
                        np.arange(rows, dtype=np.int32) if manifest.data["state_slots"] else 0 * one,
                        np.arange(rows, dtype=np.int32)))
                    np.testing.assert_allclose(np.asarray(result.outputs), expected[position], atol=tolerance)
            finally:
                cluster.close()

    def test_kimi_with_block_residuals(self):
        self.kimi([(0, 1), (1, 3)])

    def kimi(self, stages, **options):
        from opentsp_models import kimi_linear
        self.compare("kimi_linear", kimi_linear.Spec.from_config(KIMI), 64, stages,
                     lambda spec, position, row: {"x": row[None]}, **options)

    def deepseek(self, config, stages, **options):
        from opentsp_models import deepseek_v41

        def host(spec, position, row):
            given = deepseek_v41.host_inputs(spec, position, SLOTS, x_embed=torch.from_numpy(row))
            return {name: value.numpy() for name, value in given.items()}
        self.compare("deepseek_v41", deepseek_v41.Spec.from_config(config), 64, stages, host, **options)

    def test_deepseek_window_layers(self):
        self.deepseek(DEEPSEEK, [(0, 1), (1, 2)])

    def test_deepseek_border_between_a_source_and_its_reader(self):
        self.deepseek(dict(DEEPSEEK, n_layers=2, compress_ratios=[1, 1], kv_source_layers=[0], index_source_layers=[0],
                           index_n_heads=2, index_head_dim=8, index_topk=2), [(0, 1), (1, 2)])

    def dense(self, chips, quantization=None, tolerance=.02, stages=((0, 1), (1, 2)), tied=False, **options):
        from opentsp_models.spec import ModelSpec
        from opentsp_models.weights import rope_rows
        spec = ModelSpec("llama", 2, 16, 2, 2, 8, 32, 64, 64, "rmsnorm", 1e-6, "rope", 1e4, "swiglu", qk_norm=True,
                         tied_head=tied)

        def host(spec, position, row):
            names = ("rope_cos_q", "rope_sin_q", "rope_cos_k", "rope_sin_k")
            return {"x": row[None], **{name: value.reshape(1, 2, 8) for name, value in zip(names, rope_rows(spec, position))}}
        self.compare("dense", spec, 64, stages, host, chips=chips, quantization=quantization,
                     tolerance=FLIPS if quantization else tolerance, **options)

    def test_token_ids_on_data_parallel_chips(self):
        self.dense(1, rows=2, input_mode="token_ids", context_bound=16)
        self.dense(2, rows=2, input_mode="token_ids", context_bound=16)

    def test_a_table_that_is_also_the_head_on_tensor_parallel_chips(self):
        for chips, rows in ((2, 1), (4, 1), (2, 2)):
            with self.subTest(chips=chips, rows=rows):
                self.dense(chips, rows=rows, stages=[(0, 2)], tied=True, input_mode="token_ids", context_bound=16)

    def test_a_quantized_table_that_is_also_the_head_on_tensor_parallel_chips(self):
        self.dense(2, PER_ROW, stages=[(0, 2)], tied=True, input_mode="token_ids", context_bound=16)

    def test_quantized_dense_on_data_parallel_chips(self):
        self.dense(2, PER_ROW, rows=2)

    def test_quantized_dense(self):
        self.dense(1, PER_ROW)

    def test_quantized_dense_by_input_group(self):
        self.dense(1, PER_GROUP)

    def test_quantized_dense_on_two_chips_for_each_stage(self):
        self.dense(2, PER_ROW)

    def test_quantized_dense_by_input_group_on_two_chips_for_each_stage(self):
        self.dense(2, PER_GROUP)

    def test_quantized_qwen35_on_two_chips_for_each_stage(self):
        from opentsp_models import qwen3_5
        from qwen35_check import TINY, rope_rows
        config = qwen3_5.Config(dict(TINY, hidden_size=16, intermediate_size=32, vocab_size=64, num_attention_heads=2,
                                     num_key_value_heads=1, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
                                     linear_key_head_dim=4, linear_value_head_dim=4))

        def host(spec, position, row):
            given = {"x": row[None]}
            for suffix, heads in (("q", 2), ("k", 1)):
                for name, value in zip(("cos", "sin"), rope_rows(config, position, heads)):
                    given[f"rope_{name}_{suffix}"] = value[None].numpy().copy()
            return given
        self.compare("qwen3_5", config, 64, [(0, 2), (2, 4)], host, chips=2, quantization=PER_ROW)

    def test_quantized_kimi(self):
        self.kimi([(0, 1), (1, 3)], quantization=PER_ROW)

    def test_quantized_deepseek(self):
        self.deepseek(DEEPSEEK, [(0, 1), (1, 2)], quantization=PER_ROW)


if __name__ == "__main__":
    unittest.main()
