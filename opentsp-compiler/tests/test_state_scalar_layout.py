"""Sequence state keeps independent slots when its per-slot value is scalar."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tspc import handoff, machine, step_args
from tspc.executor import ReplicaExecutor


class SRAM:
    def __init__(self, word_bytes):
        self.word_bytes = word_bytes
        self.words = {}

    def write_words(self, chip, lane, address, data):
        for offset in range(0, len(data), self.word_bytes):
            self.words[chip, lane, address + offset // self.word_bytes] = bytes(data[offset:offset + self.word_bytes])

    def read_words(self, chip, lane, address, count):
        return b"".join(self.words[chip, lane, address + offset] for offset in range(count))


def shapes(slots, lanes):
    return ((slots, 1), (slots, 1, 1), (slots, 2, 4), (slots, 2, lanes + 1))


def values_for(shape, dtype):
    values = (np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 8 - 2).astype(dtype)
    values.flat[0] = -0.0
    return values


def reference_rows(values, lanes):
    # Lay each slot out independently: rows then lane-sized pieces, padding each
    # final piece. This is intentionally independent of whole-tensor core().
    width = next((dim for dim in reversed(values.shape[1:]) if dim != 1), 1)
    rows = []
    for slot in values:
        for logical_row in slot.reshape(-1, width):
            for start in range(0, width, lanes):
                row = np.zeros(min(width, lanes), values.dtype)
                piece = logical_row[start:start + lanes]
                row[:len(piece)] = piece
                rows.append(row)
    return np.stack(rows)


class ScalarStateLayout(unittest.TestCase):
    def test_chunk_order_padding_and_roundtrip_keep_every_slot(self):
        for lanes in (16, 320):
            for shape in shapes(5, lanes):
                for dtype in (np.float16, np.float32):
                    with self.subTest(lanes=lanes, shape=shape, dtype=dtype):
                        values = values_for(shape, dtype)
                        expected = reference_rows(values, lanes)
                        packed = step_args.chunked(values, lanes)
                        self.assertEqual(packed.shape, expected.shape)
                        np.testing.assert_array_equal(packed.view(np.uint8), expected.view(np.uint8))
                        restored = step_args.unchunked(packed, shape, lanes)
                        np.testing.assert_array_equal(restored.view(np.uint8), values.view(np.uint8))

    def test_explicit_sequence_resident_lineage_roundtrip(self):
        lanes = 320
        for shape in shapes(5, lanes):
            for dtype, spelling in ((np.float16, "f16"), (np.float32, "f32")):
                with self.subTest(shape=shape, dtype=dtype):
                    values = values_for(shape, dtype)
                    specs = [("state", list(shape), spelling, "state")]
                    lineage = {"device_state": {"origin": "state", "kind": "state_dim", "axis": 0,
                                                "start": 0, "size": shape[0], "total": shape[0]}}
                    with patch.object(step_args, "resident_lineages", return_value=lineage):
                        residents = step_args.residents(specs, {"state": values}, lanes, "L1")
                        np.testing.assert_array_equal(residents["device_state"].view(np.uint8),
                                                      reference_rows(values, lanes).view(np.uint8))
                        restored = step_args.state_back(specs, residents, lanes, "L1")["state"]
                    np.testing.assert_array_equal(restored.view(np.uint8), values.view(np.uint8))

    def test_handoff_and_per_slot_import_preserve_neighboring_sequences(self):
        config = machine.load("ref")
        lanes = config.vlanes
        for shape in shapes(5, lanes):
            for dtype, spelling in ((np.float16, "f16"), (np.float32, "f32")):
                with self.subTest(shape=shape, dtype=dtype):
                    values = values_for(shape, dtype)
                    expected_rows = reference_rows(values, lanes)
                    stride = expected_rows.shape[0] // shape[0]
                    placement = {"storage": "spool", "chip": 0, "sym": "state", "dtype": spelling,
                                 "rows": len(expected_rows), "cols": expected_rows.shape[1], "stride": stride,
                                 "nq": 1, "quads": [list(range(np.dtype(dtype).itemsize))], "bases": [64],
                                 "axis": 0, "start": 0, "size": shape[0]}
                    tensor = {"origin": "state", "kind": "state_dim", "logical_shape": list(shape),
                              "placements": [placement]}
                    layout = {"version": 1, "machine_profile": "ref", "vl": lanes, "tensors": [tensor]}
                    memory = SRAM(lanes)
                    handoff.pack_to_lpu(layout, {"state": values}, memory)
                    restored = handoff.unpack_from_lpu(layout, memory, verify_replicas=True)["state"]
                    np.testing.assert_array_equal(restored.view(np.uint8), values.view(np.uint8))
                    replica = ReplicaExecutor.__new__(ReplicaExecutor)
                    rt = SimpleNamespace(sys=memory, machine=config, state_layout=layout)
                    replica.dp_rank = 0
                    replica.program = SimpleNamespace(failed=False)
                    replica._layout = {(0, "state"): (rt, tensor)}
                    exported = replica.export_state(0, 0, "state", (2, 1), verify_replicas=True)
                    np.testing.assert_array_equal(exported.view(np.uint8), values[2:3].view(np.uint8))
                    replacement = np.full_like(exported, 13)
                    replica.import_state(0, 0, "state", (2, 1), replacement)
                    expected = values.copy()
                    expected[2:3] = replacement
                    replacement.fill(-7)
                    actual = replica.export_state(0, 0, "state", (0, shape[0]), verify_replicas=True)
                    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))


if __name__ == "__main__":
    unittest.main()
