"""Page verbs transfer only the requested SRAM rows, including both KV layouts."""
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from unittest.mock import patch

import numpy as np

from tspc.executor import ClusterExecutor, ReplicaExecutor
from tspc.faults import DeviceFault
from tspc.handoff import pack_to_lpu, unpack_from_lpu


class Memory:
    def __init__(self):
        self.words = {}
        self.reads = 0
        self.writes = 0

    def read_words(self, chip, lane, base, count):
        self.reads += count
        return b"".join(self.words[chip, lane, base + offset] for offset in range(count))

    def write_words(self, chip, lane, base, data):
        for offset in range(0, len(data), 320):
            self.words[chip, lane, base + offset // 320] = data[offset:offset + 320]
            self.writes += 1


class PageIOTest(unittest.TestCase):
    def setUp(self):
        self.device = Memory()
        self.tensor = {
            "origin": "kv", "logical_shape": [128, 1, 4], "placements": [
                {"sym": "kv", "storage": "kv_pool", "chip": 0,
                 "rows": 64, "cols": 4, "slot_start": start, "slot_count": 64, "total_slots": 128,
                 "head_start": 0, "head_count": 1, "total_heads": 1, "head_dim": 4,
                 "v_chunks": [{"chunk": 0, "pair": [0, 1], "base": start}],
                 "k_chunks": [{"chunk": 0, "group": list(range(2, 18)),
                               "blocks": [{"row0": 0, "base": start}]}]}
                for start in (0, 64)
            ],
        }
        self.layout = {"version": 1, "machine_profile": "ref", "tensors": [self.tensor]}
        self.original = np.arange(512, dtype=np.float16).reshape(128, 1, 4)
        pack_to_lpu(self.layout, {"kv": self.original}, self.device)
        self.device.writes = 0
        replica = ReplicaExecutor.__new__(ReplicaExecutor)
        replica.data = {"slots": 128}
        replica.total_pages, replica.page_size = 8, 16
        from tspc import machine

        rt = SimpleNamespace(sys=self.device, machine=machine.load("ref"), state_layout=self.layout)
        loaded = SimpleNamespace(runtime=rt, stage={})
        replica.program = SimpleNamespace(stages=[loaded], failed=False)
        replica.dp_rank = 0
        replica._layout = {(0, "kv"): (rt, self.tensor)}
        self.replica = replica

    def assert_contents(self, expected):
        actual = unpack_from_lpu(self.layout, self.device)["kv"]
        np.testing.assert_array_equal(actual, expected)
        for placement in self.tensor["placements"]:
            placement["v_chunks"] = []
        installed = unpack_from_lpu(self.layout, self.device)["kv"]
        np.testing.assert_array_equal(installed, expected)

    def test_copy_reads_source_rows_and_writes_destination_rows_only(self):
        self.replica.copy_pages([0, 5], [5, 0])
        self.assertEqual(self.device.reads, 2 * 32)
        self.assertEqual(self.device.writes, 4 * 32)
        expected = self.original.copy()
        expected[0:16], expected[80:96] = self.original[80:96], self.original[0:16]
        self.assert_contents(expected)

    def test_invalid_selectors_are_rejected_before_io(self):
        r = self.replica
        r.state_slots = 2
        for bad in (True, False, np.bool_(False), 0.0, 1.0):
            for call in (lambda: r.zero_pages([bad]), lambda: r.copy_pages([0], [bad]),
                         lambda: r.read_state_slot(bad), lambda: r.write_state_slot(bad, {}),
                         lambda: r.export_state(0, 0, "kv", (bad, 1)),
                         lambda: r.export_state(0, 0, "kv", (0, bad)),
                         lambda: r.export_state(bad, 0, "kv", (0, 1)),
                         lambda: r.export_state(0, bad, "kv", (0, 1))):
                with self.subTest(bad=repr(bad), call=call.__code__.co_firstlineno):
                    with self.assertRaises(DeviceFault) as failure:
                        call()
                    self.assertTrue(failure.exception.pre_side_effect)
                    self.assertEqual((self.device.reads, self.device.writes), (0, 0))
        self.assert_contents(self.original)

    def test_zero_writes_destination_rows_only(self):
        self.replica.zero_pages([7])
        self.assertEqual(self.device.reads, 0)
        self.assertEqual(self.device.writes, 4 * 16)
        expected = self.original.copy()
        expected[112:] = 0
        self.assert_contents(expected)

    def test_state_verification_detects_divergent_install_layout(self):
        address = (0, 2, 0)
        word = self.device.words[address]
        self.device.words[address] = bytes([word[0] ^ 1]) + word[1:]
        with self.assertRaisesRegex(AssertionError, "KV value/install mismatch"):
            unpack_from_lpu(self.layout, self.device, verify_replicas=True)

    def test_handoff_rejects_ambiguous_internal_dp_selection(self):
        duplicate = dict(self.tensor["placements"][0], dp_rank=1, dp_size=2)
        self.tensor["placements"].append(duplicate)
        with self.assertRaises(DeviceFault) as raised:
            self.replica.export_state(0, 0, "kv", (0, 1))
        self.assertEqual(raised.exception.code, "UNSUPPORTED_FEATURE")
        self.assertTrue(raised.exception.pre_side_effect)

    def test_state_export_keeps_the_runtime_machine(self):
        from tspc import machine

        machine.use("mini")
        with patch.object(machine, "load", side_effect=AssertionError("reloaded an admitted profile")):
            result = self.replica.export_state(0, 0, "kv", (0, 1))
        np.testing.assert_array_equal(result, self.original[:1])


class PartialStepTest(unittest.TestCase):
    def test_later_replica_fault_does_not_promise_no_side_effects(self):
        executed = []

        def fail(*_):
            raise DeviceFault("CHIP_EXECUTION_ERROR", "second replica could not start", scope="replica",
                              recoverable=True, pre_side_effect=True, failing_chips=[8])

        cluster = ClusterExecutor.__new__(ClusterExecutor)
        cluster.replicas = {
            0: SimpleNamespace(dp_rank=0, _prepare=lambda batch: batch,
                               _execute=lambda *_: executed.append(0)),
            1: SimpleNamespace(dp_rank=1, _prepare=lambda batch: batch, _execute=fail),
        }
        with self.assertRaises(DeviceFault) as raised:
            cluster.step([object(), object()])
        self.assertEqual(executed, [0])
        self.assertFalse(raised.exception.pre_side_effect)
        self.assertFalse(raised.exception.recoverable)
        self.assertEqual(raised.exception.failing_chips, (8,))

    def test_partial_cluster_step_has_step_scope_only_after_an_earlier_wave(self):
        fault = DeviceFault("CHIP_EXECUTION_ERROR", "later replica failed after writing", scope="replica",
                            recoverable=False, pre_side_effect=False, failing_chips=(8,))

        def fail(*_):
            raise fault

        cluster = ClusterExecutor.__new__(ClusterExecutor)
        cluster.replicas = {
            0: SimpleNamespace(dp_rank=0, _prepare=lambda batch: batch, _execute=lambda *_: object()),
            1: SimpleNamespace(dp_rank=1, _prepare=lambda batch: batch, _execute=fail),
        }
        with self.assertRaises(DeviceFault) as empty:
            cluster.step([[], [object()]])
        self.assertIs(empty.exception, fault)
        with self.assertRaises(DeviceFault) as partial:
            cluster.step([[object()], [object()]])
        self.assertEqual(partial.exception.scope, "step")
        self.assertEqual(partial.exception.failing_chips, fault.failing_chips)

    def test_driver_fault_after_a_runtime_write_is_promoted(self):
        from tspc import machine, runtime

        writes = []

        def write_words(*address):
            if writes:
                raise DeviceFault("CHIP_EXECUTION_ERROR", "write rejected", scope="replica",
                                  recoverable=True, pre_side_effect=True)
            writes.append(address)

        rt = runtime.Runtime.__new__(runtime.Runtime)
        rt.m = {'timing_table': {'run_cycles': 100}}
        rt.machine = machine.load("ref")
        rt.started = False
        rt.patches = [[]]
        rt.views = [SimpleNamespace(args=[], map_words=lambda *_a, **_kw: [(0, 1, b"a"), (0, 2, b"b")])]
        rt.sys = SimpleNamespace(write_words=write_words)
        with self.assertRaises(DeviceFault) as raised:
            rt.step([], [])
        self.assertEqual(len(writes), 1)
        self.assertFalse(raised.exception.pre_side_effect)
        self.assertFalse(raised.exception.recoverable)

    def test_post_effect_state_fault_quarantines_replica(self):
        replica = ReplicaExecutor.__new__(ReplicaExecutor)
        replica.program = SimpleNamespace(failed=False)
        fault = DeviceFault("CHIP_EXECUTION_ERROR", "state transfer failed", scope="replica",
                            recoverable=False, pre_side_effect=False)
        with self.assertRaises(DeviceFault), replica._state_io(write=True):
            raise fault
        self.assertTrue(replica.program.failed)


class MachineContextTest(unittest.TestCase):
    def test_parallel_profiles_keep_their_own_packing_geometry(self):
        from tspc import machine, tile_ref

        ready = Barrier(2, timeout=5)

        def pack(profile):
            geometry = machine.use(profile)
            ready.wait()
            return geometry.vlanes, machine.get().vlanes, tile_ref.VL, len(tile_ref.zeros("f16"))

        with ThreadPoolExecutor(2) as pool:
            profiles = [pool.submit(pack, profile) for profile in ("ref", "mini")]
        for task in profiles:
            expected, *observed = task.result()
            self.assertEqual(observed, [expected] * 3)


if __name__ == "__main__":
    unittest.main()
