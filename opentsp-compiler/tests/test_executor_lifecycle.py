"""Shutdown and named invocation cross the public executor boundary safely."""
from types import SimpleNamespace
import unittest
import weakref
import gc
from unittest.mock import Mock

import numpy as np

from tspc.executor import ClusterExecutor, StagedExecutor, TensorExecutor, TensorResult, ReplicaExecutor, StepBatch
from tspc.faults import DeviceFault


def cluster_with_devices(*replicas):
    cluster = ClusterExecutor.__new__(ClusterExecutor)
    cluster.replicas = {
        rank: SimpleNamespace(program=SimpleNamespace(stages=[
            SimpleNamespace(runtime=SimpleNamespace(sys=device)) for device in devices]))
        for rank, devices in enumerate(replicas)
    }
    return cluster


def sequence_preflight_replica():
    replica = ReplicaExecutor.__new__(ReplicaExecutor)
    replica.data = {'slots':64}
    replica.rows = replica.max_tokens = 2
    replica.max_seqs = 1;replica.max_context = replica.page_size = 16
    replica.total_pages = 4;replica.state_slots = 3;replica.variant = 'R2'
    replica.program = SimpleNamespace(failed=False,run_cycles=7,prepare_wave=Mock(return_value='prepared'),
        stages=[SimpleNamespace(arg_listing=[],padding_slots={},stage={'sym_remap':{}})])
    return replica


def sequence_preflight_batch(slot):
    return StepBatch({'x':np.zeros((1,4),np.float32)},np.array([16],np.int32),
        np.array([[1]],np.int32),np.array([1],np.int32),np.array([0,1],np.int32),
        np.array([slot],np.int32),np.array([0],np.int32))


class ExecutorLifecycle(unittest.TestCase):
    def test_first_close_failure_still_releases_all_devices_and_detaches_replicas(self):
        calls = []
        failure = RuntimeError("first device failed shutdown")

        def shutdown(name, error=None):
            def close():
                calls.append(name)
                if error:
                    raise error
            return SimpleNamespace(close=close)

        earlier = shutdown("earlier stage")
        first = shutdown("first attempted", failure)
        other_replica = shutdown("other replica", ValueError("another shutdown failure"))
        cluster = cluster_with_devices([earlier, first], [other_replica])
        with self.assertRaises(RuntimeError) as raised:
            cluster.close()
        self.assertIs(raised.exception, failure)
        self.assertEqual(calls, ["first attempted", "earlier stage", "other replica"])
        self.assertEqual(cluster.replicas, {})
        cluster.close()
        self.assertEqual(len(calls), 3)
        with self.assertRaises(DeviceFault) as raised:
            cluster.invoke_replica(0, {})
        self.assertTrue(raised.exception.pre_side_effect)

    def test_close_handles_optional_methods_shared_handles_and_reentrancy(self):
        cluster = cluster_with_devices([])
        device = SimpleNamespace(close=Mock(side_effect=lambda: cluster.close()))
        cluster.replicas = cluster_with_devices([device, SimpleNamespace()], [device]).replicas
        cluster.close()
        cluster.close()
        device.close.assert_called_once_with()
        self.assertEqual(cluster.replicas, {})

    def test_close_fences_retained_replica_references(self):
        tensor = TensorExecutor.__new__(TensorExecutor)
        tensor.program = SimpleNamespace(stages=[], failed=False)
        cluster = cluster_with_devices([])
        cluster.replicas = {0: tensor}
        cluster.close()
        with self.assertRaises(DeviceFault) as raised:
            tensor.invoke({})
        self.assertFalse(raised.exception.recoverable)
        self.assertTrue(raised.exception.pre_side_effect)

    def test_retained_replica_does_not_retain_closed_native_device(self):
        class Device:
            pass  # Native ISS has no explicit close method.
        device = Device()
        reference = weakref.ref(device)
        cluster = cluster_with_devices([device], [device])
        retained = list(cluster.replicas.values())
        del device
        cluster.close()
        gc.collect()
        self.assertIsNone(reference())
        self.assertTrue(all(replica.program.failed for replica in retained))
        self.assertTrue(all(stage.runtime.sys is None for replica in retained
                            for stage in replica.program.stages))

    def test_ring_causal_extent_matches_the_real_wave(self):
        replica = ReplicaExecutor.__new__(ReplicaExecutor)
        replica.data = {'slots': 64}
        replica.rows = replica.max_tokens = 2
        replica.max_seqs = 1
        replica.max_context = replica.page_size = 16
        replica.total_pages = 4
        replica.state_slots = 0
        replica.program = SimpleNamespace(failed=False, prepare_wave=Mock(return_value='prepared'),
            stages=[SimpleNamespace(arg_listing=[('mask_ring',)], padding_slots={}, stage={'sym_remap': {}})])
        def batch(extent):
            return StepBatch({'x': np.zeros((2,4), np.float32)}, np.array([16,17],np.int32),
                np.array([[1]],np.int32), np.array([2],np.int32), np.array([0,2],np.int32),
                np.array([0],np.int32), np.array([1],np.int32),
                {'causal_len': np.asarray(extent, dtype=np.int32)})
        self.assertEqual(replica._prepare(batch(2)), ['prepared'])
        for extent in (0,1,3):
            replica.program.prepare_wave.reset_mock()
            with self.subTest(extent=extent):
                with self.assertRaises(DeviceFault) as raised:
                    replica._prepare(batch(extent))
                self.assertTrue(raised.exception.pre_side_effect)
                replica.program.prepare_wave.assert_not_called()

    def test_ring_capabilities_advertise_only_the_fresh_wave_contract(self):
        replica = ReplicaExecutor.__new__(ReplicaExecutor)
        replica.data = dict(contract_version='0.1', profile='mini', model_id='fixture', layers=1,
                            executes=['decoder_layer'], input_mode='hidden_states', dp_replicas=1)
        replica.variant='R2';replica.rows=2;replica.vocab=4;replica.mode='full_logits';replica.top_k=0
        replica.page_size=16;replica.total_pages=4;replica.max_context=64
        replica.max_seqs=4;replica.max_tokens=64;replica.state_slots=0;replica._state_kinds={}
        stage=SimpleNamespace(arg_listing=[('mask_ring',)],runtime=SimpleNamespace(m={'timing_table':{'schedule_end':1}}))
        replica.program=SimpleNamespace(run_cycles=1,stages=[stage])
        capabilities=replica.capabilities
        self.assertNotIn('prefix_cache',capabilities.features)
        self.assertNotIn('chunked_prefill',capabilities.features)
        self.assertEqual(capabilities.max_context,2)
        self.assertEqual(capabilities.shape_grid['max_seqs'],1)
        self.assertEqual(capabilities.shape_grid['max_tokens'],2)
        stage.arg_listing=[]
        capabilities=replica.capabilities
        self.assertIn('prefix_cache',capabilities.features)
        self.assertIn('chunked_prefill',capabilities.features)
        self.assertEqual(capabilities.max_context,64)
        self.assertEqual(capabilities.shape_grid['max_seqs'],4)
        self.assertEqual(capabilities.shape_grid['max_tokens'],64)

    def test_reserved_sequence_sink_is_never_a_real_request_slot(self):
        replica=sequence_preflight_replica()
        self.assertEqual(replica._prepare(sequence_preflight_batch(2)),['prepared'])
        np.testing.assert_array_equal(replica.program.prepare_wave.call_args.args[0]['sslots'],[2,3])
        for slot in (-1,3,4):
            with self.subTest(slot=slot):
                replica.program.prepare_wave.reset_mock()
                with self.assertRaises(DeviceFault) as raised:replica._prepare(sequence_preflight_batch(slot))
                self.assertEqual(raised.exception.code,'STATE_SLOT_OUT_OF_RANGE')
                self.assertTrue(raised.exception.pre_side_effect)
                replica.program.prepare_wave.assert_not_called()
        replica.state_slots=0
        self.assertEqual(replica._prepare(sequence_preflight_batch(0)),['prepared'])
        with self.assertRaises(DeviceFault):replica._prepare(sequence_preflight_batch(1))

    def test_classify_validates_before_returning_a_static_cost(self):
        replica=sequence_preflight_replica()
        self.assertEqual(replica.classify(sequence_preflight_batch(2)),('R2',7))
        for batch in (object(),sequence_preflight_batch(3)):
            with self.subTest(batch=batch):
                replica.program.prepare_wave.reset_mock()
                with self.assertRaises(DeviceFault):replica.classify(batch)
                replica.program.prepare_wave.assert_not_called()

    def test_invoke_replica_preserves_names_arrays_and_result(self):
        cluster = cluster_with_devices([])
        inputs = {"image": np.arange(6, dtype=np.float32).reshape(2, 3)}
        expected = TensorResult({"scores": np.array([1.0, 2.0], np.float32)}, 7)
        invoke = Mock(return_value=expected)
        cluster.replicas = {3: SimpleNamespace(invoke=invoke)}
        self.assertIs(cluster.invoke_replica(3, inputs), expected)
        self.assertIs(invoke.call_args.args[0], inputs)
        with self.assertRaises(DeviceFault) as raised:
            cluster.invoke_replica(0, inputs)
        self.assertEqual(raised.exception.code, "INVALID_STEP_BATCH")
        self.assertTrue(raised.exception.pre_side_effect)
        invoke.assert_called_once()

    def test_decoder_rejects_named_invocation_before_work(self):
        step = Mock()
        cluster = cluster_with_devices([])
        cluster.replicas = {0: SimpleNamespace(step=step)}
        with self.assertRaises(DeviceFault) as raised:
            cluster.invoke_replica(0, {})
        self.assertEqual(raised.exception.code, "UNSUPPORTED_FEATURE")
        self.assertTrue(raised.exception.recoverable)
        self.assertTrue(raised.exception.pre_side_effect)
        step.assert_not_called()

    def test_tensor_step_rejects_decoder_batch_without_touching_program(self):
        tensor = TensorExecutor.__new__(TensorExecutor)
        tensor.program = Mock()
        cluster = cluster_with_devices([])
        cluster.replicas = {0: tensor}
        with self.assertRaises(DeviceFault) as raised:
            cluster.step_replica(0, object())
        self.assertEqual(raised.exception.code, "UNSUPPORTED_FEATURE")
        self.assertTrue(raised.exception.recoverable)
        self.assertTrue(raised.exception.pre_side_effect)
        self.assertEqual(tensor.program.mock_calls, [])

    def test_tensor_classify_and_cluster_step_reject_sequence_metadata(self):
        tensor = TensorExecutor.__new__(TensorExecutor)
        tensor.program = Mock()
        cluster = cluster_with_devices([])
        cluster.deployment = {"execution_kind": "tensor"}
        cluster.replicas = {0: tensor}
        for action in (lambda: tensor.classify(object()), lambda: tensor._prepare(object()),
                       lambda: cluster.step([object()]), lambda: cluster.step([None])):
            with self.subTest(action=action), self.assertRaises(DeviceFault) as raised:
                action()
            self.assertEqual(raised.exception.code, "UNSUPPORTED_FEATURE")
            self.assertTrue(raised.exception.recoverable)
            self.assertTrue(raised.exception.pre_side_effect)
        self.assertEqual(tensor.program.mock_calls, [])

    def test_unpacked_outputs_own_storage_across_runs_and_host_mutation(self):
        program = StagedExecutor.__new__(StagedExecutor)
        program.rows = 1
        program.boundaries = {}
        loaded = SimpleNamespace(
            stage={"stage_id": 0, "stage_io": {"out_keys": ["out:0"], "out_returns": [0]}},
            runtime=SimpleNamespace(machine=SimpleNamespace(vlanes=4)),
            template=SimpleNamespace(out_specs=[([1, 3], "f32")]),
        )
        device_buffer = np.array([1.0, 2.0, 3.0, 100.0], np.float32)
        previous = {}
        program._outputs(loaded, [device_buffer], {}, previous)
        self.assertFalse(np.shares_memory(previous[0], device_buffer))
        device_buffer[:3] = [4.0, 5.0, 6.0]
        current = {}
        program._outputs(loaded, [device_buffer], {}, current)
        np.testing.assert_array_equal(previous[0], [[1.0, 2.0, 3.0]])
        self.assertFalse(np.shares_memory(previous[0], current[0]))
        current[0][0, 0] = -1
        np.testing.assert_array_equal(device_buffer, [4.0, 5.0, 6.0, 100.0])
        np.testing.assert_array_equal(previous[0], [[1.0, 2.0, 3.0]])


if __name__ == "__main__":
    unittest.main()
