"""Engine-free OpenTSP multichip contract checks."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

def _argument_parser(bootstrap=False):
    """Create the CLI grammar shared by bootstrap and normal execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='also run profile and multi-rack compiler gates')
    parser.add_argument('--work', type=Path, help='directory for full conformance artifacts')
    return parser


from qualification_report import early_begin
early_begin(enabled=__name__ == '__main__', output_flag='--work', tier='installed_integration', suffix='qualification.json', required_flag='--full', parser_factory=lambda: _argument_parser(bootstrap=True))

import numpy as np
import torch

from tspc import fx, ops, staged


def _sram_snapshot(replica):
    """Snapshot state and address patches as device bytes, including unused lanes."""
    snapshot = {}
    for loaded in replica.program.stages:
        rt = loaded.runtime
        stage_id = loaded.stage["stage_id"]

        def save(chip, slices, base, words):
            for sl in slices:
                snapshot[stage_id, chip, sl, base, words] = rt.sys.read_words(chip, sl, base, words)

        for tensor in rt.state_layout["tensors"]:
            for placement in tensor["placements"]:
                chip, slots = placement["chip"], placement["slot_count"]
                for chunk in placement.get("v_chunks", []):
                    save(chip, chunk["pair"], chunk["base"], slots)
                for chunk in placement.get("k_chunks", []):
                    for block in chunk["blocks"]:
                        rows = min(rt.machine.f16_rows, slots - block["row0"])
                        save(chip, chunk["group"], block["base"], (rows + 7) // 8)
        for chip, patches in enumerate(rt.patches):
            for site in patches:
                save(chip, [site["slice"]], site["addr"], 1)
    return snapshot


class CompileIR(unittest.TestCase):
    def test_canonical_and_legacy_paging(self):
        args = (
            torch.zeros((1, 1, 1)),
            torch.zeros((8, 1, 1)),
            torch.arange(8.0).reshape(8, 1, 1),
            torch.tensor([[1]], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
        )
        specs = [(f'a{i}', list(a.shape), 'i32' if a.dtype == torch.int32 else 'f32', 'runtime')
                 for i, a in enumerate(args)]

        class Step(torch.nn.Module):
            def forward(self, q, k, v, table, lens):
                return ops.paged_attention(q, k, v, table, lens, 4)

        step = Step()

        self.assertEqual(step(*args).item(), 5.5)
        self.assertEqual(torch.ops.porbeagle.paged_attention(*args, 4).item(), 5.5)
        mlir = fx.module(step, specs, args)
        self.assertIn('"opentsp.paged_attention"', mlir)
        self.assertIn('page = 4 : i64', mlir)
        for source in (mlir, mlir.replace('opentsp.', 'porbeagle.')):
            arg_specs, _, _ = staged._parse_func_specs(source)
            self.assertEqual(arg_specs[0][0], 'a0')


    def test_all_serving_composites_match_eager_decompositions(self):
        from l0_check import interpret

        q = torch.tensor([[[1.0, -1.0, 0.5, 2.0]]])
        fp = torch.arange(32, dtype=torch.float32).reshape(8, 1, 4) / 16
        pool = fp.half()
        row = torch.tensor([2], dtype=torch.int32)
        pages = torch.tensor([[1]], dtype=torch.int32)
        lens = torch.tensor([4], dtype=torch.int32)
        mask = torch.zeros((1, 8))
        sink = torch.tensor([0.5])
        scores = torch.tensor([[1.0, 0.5, 1.0, -1.0]])
        rotated = torch.ones_like(q) * 0.75
        quantized_x = torch.tensor([[1., -1., .5, 2.]])
        quantized_weight = torch.tensor([[1, -2, 3, 4], [-1, 2, 0, 1]], dtype=torch.int8)
        quantized_scales = torch.full((2, 2), .125)
        cases = {
            "read_rows": (fp.reshape(8, 4), row),
            "quantized_linear": (quantized_x, quantized_weight, quantized_scales, torch.tensor([.25, 4.]), 2),
            "quantized_linear_dynamic": (quantized_x, quantized_weight, quantized_scales, 2),
            "quantized_linear_groupwise": (quantized_x, quantized_weight, quantized_scales, 2),
            "kv_write": (pool, q, row),
            "paged_attention": (q, pool, pool, pages, lens, 4),
            "paged_attention_masked": (q, pool, pool, pages, lens, mask, 4),
            "attn_pool_sink": (q, pool, pool, mask, sink),
            "dual_attn_pool_sink": (q, pool, mask, pool, mask, sink),
            "state_read": (fp, row),
            "state_write": (fp, row, q),
            "rope": (q, rotated, rotated),
            "rope_partial": (q, rotated, rotated, 2),
            "rope_interleaved": (q, rotated, rotated, 2),
            "topk_mask": (scores, 2),
            "vocab_argmax": (scores,),
            "moe_ffn": (q.reshape(1, 4), torch.tensor([[0.25, 0.75]]),
                        torch.ones((2, 4, 4), dtype=torch.float16) * 0.125,
                        torch.ones((2, 4, 2), dtype=torch.float16)),
        }

        class Step(torch.nn.Module):
            def __init__(self, op, static):
                super().__init__()
                self.op, self.static = op, static

            def forward(self, *args):
                return self.op(*args, *self.static)

        self.assertSetEqual({f'{namespace}.{name}.default' for namespace in ('opentsp', 'porbeagle')
                             for name in cases}, ops.SERVING_OPS)
        for name, case in cases.items():
            with self.subTest(op=name):
                args = [value.clone() for value in case if isinstance(value, torch.Tensor)]
                static = tuple(value for value in case if not isinstance(value, torch.Tensor))
                expected = Step(getattr(ops, name), static)(*args).numpy()
                types = {torch.float32: "f32", torch.float16: "f16", torch.int32: "i32", torch.int8: "i8"}
                specs = [(f"a{i}", list(a.shape), types[a.dtype], "runtime") for i, a in enumerate(args)]
                for namespace in ("opentsp", "porbeagle"):
                    torch_op = getattr(getattr(torch.ops, namespace), name).default
                    text = fx.module(Step(torch_op, static), specs, args)
                    self.assertIn(f'"opentsp.{name}"', text)
                    source = text if namespace == "opentsp" else text.replace("opentsp.", "porbeagle.")
                    actual, = interpret(source, [a.numpy() for a in args])
                    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


class Admission(unittest.TestCase):
    def test_rejects_overlapping_replica_allocations(self):
        from tspc.loader import AdmissionError, DeploymentManifest, admit_cluster

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            topology = {"chips": 2, "links": [{"a": [0, 0], "b": [1, 0]}]}
            (root / "topology.json").write_text(json.dumps(topology))
            for path in ("stage.ots", "stage.l1.mlir"):
                (root / path).touch()
            plan = {"version": 1, "profile": "ref", "meshes": [{"name": "m0", "axes": [{"name": "tp", "size": 1}]}],
                    "stages": [{"id": 0, "mesh": "m0", "mode": "explicit"}]}
            (root / "stage_plan.json").write_text(json.dumps(plan))
            system = {"chips": 1, "chip": [{"ots": "stage.ots"}], "machine": {"profile": "ref"},
                      "state_layout": {"version": 1, "machine_profile": "ref", "tensors": []}, "topology": []}
            (root / "stage.json").write_text(json.dumps(system))
            template = {"tmpl_id": 0, "chips": 1, "system_manifest": "stage.json",
                        "l1_mlir": "stage.l1.mlir", "stage_plan": "stage_plan.json",
                        "arg_specs": [["x", [1, 4], "f32", "runtime"]], "out_specs": [[[1, 4], "f32"]]}
            stage = {"dp_rank": 0, "stage_id": 0, "tmpl_key": "t", "template_id": 0, "phys_chips": [0],
                     "stage_io": {"in_keys": ["arg:x"], "out_keys": ["out:0"], "out_returns": [0]}}
            second = dict(stage, dp_rank=1, phys_chips=[1])
            data = {"version": 1, "contract_version": "0.1", "dp_replicas": 2, "profile": "ref",
                    "model_id": "synthetic", "vocab_size": 4, "layers": 1,
                    "rows": 1, "groups": 1, "slots": 16, "state_slots": 0, "page_size": 16,
                    "weight_dtype": "f16", "executes": [], "input_mode": "hidden_states",
                    "output_mode": "full_logits", "topology": "topology.json",
                    "templates": {"t": template}, "stages": [stage, second], "boundaries": []}
            bundle = DeploymentManifest(root, data)
            admit_cluster(bundle, [0, 1], topology)
            for allocation, actual, profile, error in (
                ([0], topology, "ref", "outside the allocation"),
                ([0, 1], {"chips": 2, "links": []}, "ref", "topology link is missing"),
                ([0, 1], topology, "mini", "profile mismatch"),
            ):
                with self.assertRaisesRegex(AdmissionError, error) as exc:
                    admit_cluster(bundle, allocation, actual, profile=profile)
                self.assertTrue(exc.exception.pre_side_effect)
            oversized = deepcopy(data)
            oversized["templates"]["t"]["chips"] = 513
            with self.assertRaisesRegex(AdmissionError, "1..512"):
                admit_cluster(DeploymentManifest(root, oversized), [0, 1], topology)
            system["state_layout"]["tensors"] = [{"origin": "bad", "placements": [{"chip": 2}]}]
            (root / "stage.json").write_text(json.dumps(system))
            with self.assertRaisesRegex(AdmissionError, "state placement"):
                admit_cluster(bundle, [0, 1], topology)
            system["state_layout"]["tensors"] = []
            (root / "stage.json").write_text(json.dumps(system))
            second["phys_chips"] = [0]
            with self.assertRaisesRegex(AdmissionError, "duplicate physical chip") as exc:
                admit_cluster(bundle, [0, 1], topology)
            self.assertTrue(exc.exception.pre_side_effect)


class StateLayout(unittest.TestCase):
    def test_segmented_spool_roundtrip_and_replica_divergence(self):
        from tspc import handoff

        class SRAM:
            def __init__(self):
                self.words = {}

            def write_words(self, chip, lane, base, data):
                self.words[chip, lane, base] = data

            def read_words(self, chip, lane, base, count):
                return b"".join(self.words[chip, lane, base + i] for i in range(count))

        common = {"storage": "spool", "rows": 2, "cols": 3, "stride": 1, "nq": 1, "dtype": "f32",
                  "quads": [[0, 1, 2, 3]], "bases": [32], "axis": 1, "sym": "segmented"}
        left = dict(common, chip=0, starts=[0, 0], sizes=[1, 2], seg_offsets=[0, 3])
        right = dict(common, chip=1, starts=[1, 2], sizes=[2, 1], seg_offsets=[0, 3])
        replica = dict(left, chip=2)
        layout = {"version": 1, "machine_profile": "ref", "vl": 320, "tensors": [
            {"origin": "state", "kind": "state_segmented", "logical_shape": [2, 6],
             "placements": [left, right, replica]}
        ]}
        contents = np.arange(12, dtype=np.float32).reshape(2, 6) / 10
        device = SRAM()
        handoff.pack_to_lpu(layout, {"state": contents}, device)
        found = handoff.unpack_from_lpu(layout, device, verify_replicas=True)["state"]
        np.testing.assert_equal(found.view(np.uint32), contents.view(np.uint32))
        word = device.words[2, 0, 32]
        device.words[2, 0, 32] = bytes([word[0] ^ 1]) + word[1:]
        with self.assertRaisesRegex(AssertionError, "segmented mismatch"):
            handoff.unpack_from_lpu(layout, device, verify_replicas=True)


class ReferenceAdapters(unittest.TestCase):
    def test_both_adapters_forward_identical_physical_inputs(self):
        from opentsp_adapters.sglang import ModelRunner, PrefillDecodeLink, RadixState
        from opentsp_adapters.vllm import Worker

        class Replica:
            dp_rank = 2
            capabilities = SimpleNamespace(state_slots=4)

            def step(self, batch):
                return batch

            def copy_state_slot(self, source, destination):
                self.copied = source, destination

            def export_state(self, stage, rank, name, span, verify_replicas=False):
                self.export = stage, rank, name, span, verify_replicas
                return np.asarray([[1.0]], np.float16)

        replica = Replica()
        worker = Worker(replica)
        worker.state_slots["A"] = 3
        requests = [SimpleNamespace(req_id="A", slots=[17, 18], page_table=[1], visible_len=3)]
        backend_inputs = {"x": np.zeros((2, 4), np.float32)}
        vllm = worker.run(requests, backend_inputs, [1])
        self.assertEqual(vllm.state_slot_ids.tolist(), [3])
        self.assertEqual(vllm.cu_seqlens_q.tolist(), [0, 2])
        forward = SimpleNamespace(out_cache_loc=[17, 18], page_table=[[1]], seq_lens=[3],
                                  cu_seqlens_q=[0, 2], state_slots=[3])
        sglang = ModelRunner(replica).forward(forward, backend_inputs, [1])
        for name in ("slot_mapping", "page_table", "visible_lens", "cu_seqlens_q", "state_slot_ids", "logits_rows"):
            np.testing.assert_equal(getattr(vllm, name), getattr(sglang, name))
        RadixState(replica).fork(3, 0)
        self.assertEqual(replica.copied, (3, 0))
        np.testing.assert_equal(PrefillDecodeLink(replica).export(1, "pool", (2, 1)), [[1.0]])
        self.assertEqual(replica.export, (1, 2, "pool", (2, 1), True))


@unittest.skipUnless(all(os.environ.get(x) for x in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM")),
                     "requires the OpenTSP compiler, assembler and ISS")
class DeploymentExecution(unittest.TestCase):
    def test_relocated_stages_keep_state_between_steps(self):
        import opentsp_models
        from tspc import machine, runtime, step_args, tile_interp
        from tspc.executor import StepBatch
        from tspc.faults import DeviceFault
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
        from opentsp_models.spec import ModelSpec

        spec = ModelSpec(family="llama", layers=2, hidden=320, heads=4, kv_heads=4, head_dim=80,
                         ffn=640, vocab=320, max_positions=256, norm="rmsnorm", norm_eps=1e-6,
                         positions="rope", rope_theta=10000.0, mlp="swiglu", tied_head=False)
        for dtype in ("f16", "fp8"):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as work:
                model = opentsp_models.ModelLayers.from_spec("dense", spec, weight_dtype=dtype)
                plan = {"version": 1, "profile": "ref", "meshes": [
                    {"name": f"m{i}", "axes": [{"name": "tp", "size": 1}], "chips": [i]} for i in range(2)
                ], "stages": [
                    {"id": i, "mesh": f"m{i}", "mode": "explicit", "first_layer": i, "end_layer": i + 1}
                    for i in range(2)
                ]}
                root = Path(work)
                staged.compile_plan_compositional(
                    model, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"], os.environ["OTS_ASM"],
                    slots=32, work_dir=root / "build",
                )
                shutil.move(root / "build", root / "relocated")
                manifest = DeploymentManifest.read(root / "relocated" / "deployment.json")
                admission = admit_cluster(manifest, [0, 1], manifest.topology())
                residents = {}
                for stage in manifest.data["stages"]:
                    template = admission.templates[stage["tmpl_key"]]
                    values = staged._synthesize_stage_args(template.arg_specs, seed=42 + stage["stage_id"])
                    residents.update({stage["sym_remap"].get(name, name): values[name]
                                      for name, _, _, role in template.arg_specs if role == "weight"})
                for system_options in ({"link_latency": 209}, {"link_latency": 228}, {"link_jitter_seed": 7}):
                    cluster = BundleLoader(os.environ["OTS_ASM"], **system_options).load(admission, residents.__getitem__)
                    replica = cluster.replicas[0]
                    inputs = {"x": np.ones((1, 320), dtype=np.float32)}
                    for name in ("rope_cos_q", "rope_cos_k", "rope_sin_q", "rope_sin_k"):
                        inputs[name] = np.full((1, 4, 80), float("cos" in name), np.float32)

                    def batch(slot, lens):
                        return StepBatch(inputs, np.array([slot], np.int32), np.array([[0]], np.int32),
                                         np.array([lens], np.int32), np.array([0, 1], np.int32),
                                         np.array([0], np.int32), np.array([0], np.int32))

                    first = replica.step(batch(0, 1))
                    self.assertEqual(first.outputs.shape, (1, 320))
                    reference_args = dict(inputs, slots=np.array([0], np.int32), pos=np.array([0], np.int32))
                    for stage in manifest.data["stages"]:
                        template = admission.templates[stage["tmpl_key"]]
                        initial = {
                            name: residents[stage["sym_remap"].get(name, name)] if role == "weight"
                            else np.zeros(shape, np.float16)
                            for name, shape, _, role in template.arg_specs if role != "runtime"
                        }
                        vl = machine.get().vlanes
                        refs = step_args.residents(template.arg_specs, initial, vl, l1_text=template.l1_text)
                        args = step_args.l1_args(step_args.arg_listing(template.l1_text), reference_args, vl,
                                                lambda row: [0])
                        results = tile_interp.run(template.l1_text, refs, args)
                        reference_args["x"] = step_args.logits_of(results, 1, 320, vl)
                    np.testing.assert_array_equal(first.outputs.view(np.uint32),
                                                  reference_args["x"].view(np.uint32))
                    self.assertEqual((first.variant, first.cycles), replica.classify(batch(0, 1)))
                    old = replica.export_state(1, 0, "l1_kpool", (0, 1), verify_replicas=True)
                    self.assertTrue(np.any(old))
                    replica.step(batch(1, 2))
                    np.testing.assert_array_equal(replica.export_state(1, 0, "l1_kpool", (0, 1)), old)
                    snapshots = _sram_snapshot(replica)
                    self.assertTrue(snapshots)
                    for bad, code in (
                        (batch(32, 2), "PAGE_OUT_OF_RANGE"),
                        (batch(0, 17), "CONTEXT_OVERFLOW"),
                        (replace(batch(0, 1), state_slot_ids=np.array([100], np.int32)), "STATE_SLOT_OUT_OF_RANGE"),
                        (replace(batch(0, 1), logits_rows=np.array([1], np.int32)), "INVALID_STEP_BATCH"),
                    ):
                        with self.assertRaises(DeviceFault) as exc:
                            replica.step(bad)
                        with self.assertRaises(DeviceFault) as classified:
                            replica.classify(bad)
                        self.assertEqual(classified.exception.code, code)
                        self.assertTrue(classified.exception.pre_side_effect)
                        self.assertEqual(exc.exception.code, code)
                        self.assertEqual(exc.exception.scope, "request")
                        self.assertTrue(exc.exception.recoverable)
                        self.assertTrue(exc.exception.pre_side_effect)
                        self.assertEqual(exc.exception.failing_chips, ())
                        self.assertTrue(exc.exception.message)
                        self.assertEqual(_sram_snapshot(replica), snapshots)
                    np.testing.assert_array_equal(replica.export_state(1, 0, "l1_kpool", (0, 1)), old)
                    replica.copy_pages([0], [1])
                    np.testing.assert_array_equal(replica.export_state(1, 0, "l1_kpool", (16, 1)), old)
                    replica.zero_pages([1])
                    self.assertFalse(np.any(replica.export_state(1, 0, "l1_kpool", (16, 1))))
                    replica.import_state(1, 0, "l1_kpool", (16, 1), old)
                    np.testing.assert_array_equal(replica.export_state(1, 0, "l1_kpool", (16, 1)), old)

                    last = replica.program.stages[-1]
                    last.run_cycles += 1
                    with self.assertRaises(DeviceFault) as exc:
                        replica.step(batch(0, 1))
                    self.assertEqual(exc.exception.code, "TIMING_MISMATCH")
                    self.assertEqual(exc.exception.scope, "replica")
                    self.assertFalse(exc.exception.recoverable)
                    self.assertFalse(exc.exception.pre_side_effect)
                    self.assertEqual(exc.exception.failing_chips, (1,))
                    other = BundleLoader(os.environ["OTS_ASM"], **system_options).load(admission, residents.__getitem__)
                    last = other.replicas[0].program.stages[-1]
                    with patch.object(last.runtime, "step", side_effect=runtime.RunStopped({"reason": "link error"})):
                        with self.assertRaises(DeviceFault) as exc:
                            other.step_replica(0, batch(0, 1))
                    self.assertEqual(exc.exception.code, "C2C_LINK_ERROR")
                    self.assertEqual(exc.exception.scope, "replica")
                    self.assertFalse(exc.exception.recoverable)
                    self.assertFalse(exc.exception.pre_side_effect)
                    self.assertEqual(exc.exception.failing_chips, (1,))


    def test_raw_stablehlo_plan_roundtrip(self):
        from tspc.executor import StepBatch
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster

        class Step(torch.nn.Module):
            def forward(self, x):
                return x + 2

        l0 = fx.module(Step(), [("x", [1, 4], "f32", "runtime")], [torch.ones((1, 4))])
        plan = {"version": 1, "profile": "ref", "page_size": 4, "rows": 1, "slots": 16, "groups": 1,
                "input_mode": "hidden_states", "output_mode": "full_logits", "weight_dtype": "f16",
                "executes": ["add"], "meshes": [{"name": "m0", "axes": [{"name": "tp", "size": 1}]}],
                "stages": [{"id": 0, "mesh": "m0", "mode": "cutter"}]}
        with tempfile.TemporaryDirectory() as root:
            path = staged.compile_deployment(
                l0, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"], os.environ["OTS_ASM"],
                work_dir=root, model_id="synthetic", vocab_size=4, layers=1,
            )
            bundle = DeploymentManifest.read(path)
            template = next(iter(bundle.data["templates"].values()))
            emitted = json.loads(bundle.artifact(template["stage_plan"]).read_text())
            for key in ("version", "page_size", "input_mode", "output_mode", "weight_dtype", "executes"):
                self.assertEqual(emitted[key], plan[key])
            topology = bundle.topology()
            cluster = BundleLoader(os.environ["OTS_ASM"]).load(admit_cluster(bundle, [0], topology), {}.__getitem__)
            batch = StepBatch({"x": np.ones((1, 4), np.float32)}, np.array([0], np.int32),
                              np.array([[0]], np.int32), np.array([1], np.int32), np.array([0, 1], np.int32),
                              np.array([0], np.int32), np.array([0], np.int32))
            result = cluster.step_replica(0, batch)
            np.testing.assert_array_equal(result.outputs, np.full((1, 4), 3.0, np.float32))

    def test_hybrid_spool_padding_and_replica_isolation(self):
        import opentsp_models
        from tspc.executor import StepBatch
        from tspc.faults import DeviceFault
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
        from opentsp_models.qwen3_5 import Config

        cfg = Config(dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=1, head_dim=32, linear_num_key_heads=2,
                          linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                          linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
                          rms_norm_eps=1e-6, tie_word_embeddings=True))
        model = opentsp_models.ModelLayers.from_spec("qwen3_5", cfg)
        plan = {"version": 1, "profile": "ref", "dp_replicas": 2, "weight_banks": 2, "meshes": [
            {"name": f"m{i}", "axes": [{"name": "tp", "size": 1}], "chips": [i]} for i in range(2)
        ], "stages": [
            {"id": i, "mesh": f"m{i}", "mode": "explicit", "first_layer": i, "end_layer": i + 1} for i in range(2)
        ]}
        with tempfile.TemporaryDirectory() as root:
            compiled = staged.compile_plan_compositional(
                model, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"], os.environ["OTS_ASM"],
                rows=2, slots=32, state_slots=4, work_dir=root,
            )
            bundle = DeploymentManifest.read(compiled["deployment_manifest"])
            topo = bundle.topology()
            admission = admit_cluster(bundle, range(topo["chips"]), topo)
            weights = {}
            for stage in bundle.data["stages"]:
                template = admission.templates[stage["tmpl_key"]]
                data = staged._synthesize_stage_args(template.arg_specs, stage["stage_id"])
                weights.update({stage["sym_remap"].get(name, name): data[name]
                                for name, _, _, role in template.arg_specs if role == "weight"})
            loader = BundleLoader(os.environ["OTS_ASM"])
            cluster = loader.load(admission, weights.__getitem__)
            replica = cluster.replicas[0]
            self.assertEqual(replica.capabilities.state_slots, 3)
            inputs = {"x": np.ones((1, 64), np.float32)}
            for prefix, heads in (("q", cfg.H), ("k", cfg.Hkv)):
                inputs[f"rope_cos_{prefix}"] = np.ones((1, heads, cfg.D), np.float32)
                inputs[f"rope_sin_{prefix}"] = np.zeros((1, heads, cfg.D), np.float32)
            batch = StepBatch(inputs, np.array([0], np.int32), np.array([[0]], np.int32), np.array([1], np.int32),
                              np.array([0, 1], np.int32), np.array([0], np.int32), np.array([0], np.int32))
            before = replica.read_state_slot(0)
            self.assertTrue(before)
            self.assertFalse(any(np.any(value) for value in before.values()))
            bad = replace(batch, slot_mapping=np.array([32], np.int32))
            with self.assertRaises(DeviceFault) as exc:
                cluster.step([batch, bad])
            self.assertTrue(exc.exception.pre_side_effect)
            for key, value in before.items():
                np.testing.assert_equal(replica.read_state_slot(0)[key], value)
            first, inactive = cluster.step([batch, None])
            self.assertIsNone(inactive)
            self.assertEqual((first.variant, first.cycles), replica.classify(batch))
            after = replica.read_state_slot(0)
            self.assertTrue(any(np.any(value) for value in after.values()))
            self.assertFalse(any(np.any(value) for value in cluster.replicas[1].read_state_slot(0).values()))
            replica.copy_state_slot(0, 1)
            for key, value in after.items():
                np.testing.assert_equal(replica.read_state_slot(1)[key], value)
            replica.write_state_slot(1, before)
            for key, value in before.items():
                np.testing.assert_equal(replica.read_state_slot(1)[key], value)


    def test_ring_prefill_handoff_to_different_cp_degree(self):
        from tspc import step_args, tile_interp
        from tspc.executor import StepBatch
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
        from opentsp_models.transformer import Step, arg_specs
        from opentsp_models.spec import ModelSpec

        spec = ModelSpec(family="llama", layers=1, hidden=32, heads=4, kv_heads=2,
                         head_dim=16, ffn=64, vocab=32, max_positions=512, norm="rmsnorm",
                         norm_eps=1e-6, positions="rope", rope_theta=10000.0, mlp="swiglu", tied_head=False)
        loader = BundleLoader(os.environ["OTS_ASM"])
        with tempfile.TemporaryDirectory() as root:
            weights = {}
            bundles = []
            args_by_phase = []
            for name, rows, cp, template_name in (("prefill", 4, 2, "prefill_cp"), ("decode", 1, 4, None)):
                specs = arg_specs(spec, rows, 512, 512)
                l0 = fx.module(Step(spec, rows, 512, 512), specs, fx.dummy_args(specs), page_size=1)
                placement = {"id": 0, "mesh": "m0", "mode": "explicit"}
                if template_name:
                    placement["template"] = template_name
                plan = {
                    "version": 1, "profile": "ref", "rows": rows, "page_size": 1, "slots": 512, "groups": 1,
                    "meshes": [{"name": "m0", "axes": [{"name": "cp", "size": cp}, {"name": "tp", "size": 1}],
                                "chips": list(range(cp))}],
                    "stages": [placement],
                }
                index = staged.compile_deployment(
                    l0, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"], os.environ["OTS_ASM"],
                    work_dir=Path(root) / name, model_id=name, vocab_size=32, layers=1,
                )
                bundle = DeploymentManifest.read(index)
                admission = admit_cluster(bundle, list(range(cp)), bundle.topology())
                tmpl = next(iter(admission.templates.values()))
                synth = staged._synthesize_stage_args(specs, seed=17, page_size=1)
                weights.update({n: synth[n] for n, _, _, role in specs if role == "weight"})
                replica = loader.load(admission, weights.__getitem__).replicas[0]
                bundles.append((replica, tmpl))
                args_by_phase.append({n: a for n, a in synth.items() if n == "x" or n.startswith("rope_")})

            pre, _ = bundles[0]
            dec, template = bundles[1]
            prefix = [0, 1, 256, 257]
            pre_batch = StepBatch(args_by_phase[0], np.array(prefix, np.int32), np.array([prefix], np.int32),
                                  np.array([4], np.int32), np.array([0, 4], np.int32),
                                  np.array([0], np.int32), np.array([3], np.int32))
            pre_result = pre.step(pre_batch)
            self.assertEqual(pre_result.cycles, pre.classify(pre_batch)[1])
            resident = {}
            for name in ("l0_kpool", "l0_vpool"):
                value = pre.export_state(0, 0, name, (0, 512), verify_replicas=True)
                self.assertTrue(np.any(value[prefix]))
                dec.import_state(0, 0, name, (0, 512), value)
                np.testing.assert_array_equal(dec.export_state(0, 0, name, (0, 512), verify_replicas=True), value)
                resident[name] = value

            seen = prefix + [258]
            dec_batch = StepBatch(args_by_phase[1], np.array([258], np.int32), np.array([seen], np.int32),
                                  np.array([5], np.int32), np.array([0, 1], np.int32),
                                  np.array([0], np.int32), np.array([0], np.int32))
            logical = {**weights, **resident}
            inputs = dict(args_by_phase[1], slots=np.array([258], np.int32), pos=np.array([4], np.int32))
            inputs["stage_in_0"] = inputs["x"]
            vl = dec.program.stages[0].runtime.machine.vlanes
            residents = step_args.residents(template.arg_specs, logical, vl, template.l1_text)
            desc = step_args.arg_listing(template.l1_text)
            ref_args = step_args.l1_args(desc, inputs, vl, lambda _: seen)
            want = step_args.logits_of(tile_interp.run(template.l1_text, residents, ref_args), 1, 32, vl)
            got = dec.step(dec_batch)
            np.testing.assert_array_equal(got.outputs.view(np.uint32), want.view(np.uint32))


    def test_expert_skew_has_zero_cycle_variance(self):
        import opentsp_models
        from tspc.executor import StepBatch
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster

        l0 = opentsp_models.make_moe_ffn_l0(1, 320, 4, 320, topk=1, weight_dtype="fp8")
        plan = {"version": 1, "profile": "ref", "rows": 1, "slots": 16, "weight_dtype": "fp8",
                "meshes": [{"name": "m0", "axes": [{"name": "ep", "size": 2}], "chips": [0, 1]}],
                "stages": [{"id": 0, "mesh": "m0", "mode": "explicit"}]}
        with tempfile.TemporaryDirectory() as root:
            path = staged.compile_deployment(
                l0, plan, os.environ["TSPC_OPT"], os.environ["TSPC_SCHED"], os.environ["OTS_ASM"],
                work_dir=root, model_id="skewed-experts", vocab_size=320, layers=1,
            )
            bundle = DeploymentManifest.read(path)
            admitted = admit_cluster(bundle, [0, 1], bundle.topology())
            template = next(iter(admitted.templates.values()))
            weights = staged._synthesize_stage_args(template.arg_specs, seed=33)
            x = np.ones((1, 320), np.float32)
            batch = StepBatch({"x": x}, np.array([0], np.int32), np.array([[0]], np.int32),
                              np.array([1], np.int32), np.array([0, 1], np.int32),
                              np.array([0], np.int32), np.array([0], np.int32))
            outputs, cycles = [], []
            for expert in (0, 3):
                weights["bias"].fill(-2)
                weights["bias"][expert] = 2
                cluster = BundleLoader(os.environ["OTS_ASM"], link_jitter_seed=7).load(admitted, weights.__getitem__)
                result = cluster.step_replica(0, batch)
                outputs.append(result.outputs)
                cycles.append(result.cycles)
                self.assertEqual(result.cycles, cluster.replicas[0].classify(batch)[1])
            self.assertFalse(np.array_equal(outputs[0], outputs[1]))
            self.assertEqual(cycles[0], cycles[1])


def main():
    parser = _argument_parser()
    args, unittest_args = parser.parse_known_args()
    if args.full:
        if args.work:
            from qualification_report import begin
            begin(args.work/"qualification.json", "installed_integration")
        if not args.work:
            parser.error("--full requires --work")
        if not __debug__ or unittest_args:
            parser.error("--full requires assertions and the complete, unfiltered test suite")
        for name in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM", "TSP_ISS"):
            executable = os.environ.get(name)
            if not executable or not shutil.which(executable):
                parser.error(f"--full requires {name} to name an executable")
        args.work.mkdir(parents=True, exist_ok=True)
        # A failed rerun must not leave an earlier successful qualification behind.
        (args.work / "qualification.json").write_text(json.dumps({
            "tier": "installed_integration", "passed": False, "status": "incomplete",
            "tests_run": 0, "skipped": [], "model_quality": "not_measured",
        }, indent=2) + "\n")
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(sys.modules[__name__])
        suite.addTests(loader.discover(str(Path(__file__).resolve().parent), pattern="test_*.py"))
        suite.addTests(loader.loadTestsFromName("kv_scatter_check"))
        for module in ("collective_semantics_check", "numerical_gate_check", "layout_semantics_check"):
            checks = loader.loadTestsFromName(module)
            if checks.countTestCases() == 0:
                parser.error(f"empty required semantic gate: {module}")
            suite.addTests(checks)
        from qualification_observations import observe_methods
        with observe_methods(args.work/'methods.jsonl') as observed:
            result = unittest.TextTestRunner(verbosity=2, resultclass=observed).run(suite)
        if not result.wasSuccessful() or result.skipped:
            return 1
        subprocess.run([sys.executable, str(Path(__file__).with_name("arithmetic_semantics_check.py"))], check=True)
        subprocess.run([sys.executable, str(Path(__file__).with_name("test_plan.py"))], check=True)
        for script, mode, name in (("profile_matrix_check.py", "--full", "profile_matrix"),
                                   ("scaleout_check.py", "--smoke", "scaleout")):
            subprocess.run([sys.executable, str(Path(__file__).with_name(script)), mode,
                            "--work", str(args.work / name), "--out", str(args.work / f"{name}.json")], check=True)
        # The independent inventories exercise the installed static route without
        # allowing an optimized v1 fallback to hide a failed vector lowering.
        checks = Path(__file__).resolve().parent
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(checks), os.getenv("PYTHONPATH")))))
        subprocess.run([sys.executable, str(checks/"feasibility/pipeline_check.py"),
                        str(args.work/"pipeline-cases.json")], env=env, check=True)
        subprocess.run([sys.executable, str(checks/"feasibility/pipeline_profiles.py"),
                        str(args.work/"profile_matrix.json"), str(args.work/"pipeline-profiles.json")],
                       env=env, check=True)
        # Admit the actual portable bundle from the 289-chip compositional test.
        from tspc.loader import DeploymentManifest, admit_cluster

        manifest = DeploymentManifest.read(args.work / "scaleout" / "check4_compositional" /
                                           "multirack_289" / "deployment.json")
        topology = manifest.topology()
        admit_cluster(manifest, range(topology["chips"]), topology)
        subprocess.run([sys.executable, str(Path(__file__).with_name("full_deployment_check.py")),
                        "--bundle", str(manifest.root / "deployment.json"),
                        "--asm", os.environ["OTS_ASM"], "--work", str(args.work / "loaded_289"),
                        "--out", str(args.work / "loaded_289.json")], check=True)
        from full_deployment_check import read_expectation, validate_complete_evidence
        loaded = json.loads((args.work / "loaded_289.json").read_text())
        validate_complete_evidence(loaded, required_chips=289,
                                   expected=read_expectation(args.work / "loaded_289.expected.json"))
        evidence = {"tier": "installed_integration", "passed": True, "tests_run": result.testsRun,
                    "skipped": [], "evidence": {"admission": True,
                    "per_template_execution": True, "cross_rack_transfer": True,
                    "full_multirack_deployment_execution": True},
                    "model_quality": "not_measured",
                    "loaded_deployment_report": "loaded_289.json",
                    "limitations": ["289-chip boundaries are host-mediated, not hardware C2C transfers",
                                    "272-chip C2C case transfers two words, not a multistage decode"]}
        (args.work / "qualification.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print("Multi-rack deployment loaded and executed; evidence is labeled in qualification.json")
        return 0
    tests = unittest.main(argv=[sys.argv[0], *unittest_args], exit=False)
    return 0 if tests.result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
