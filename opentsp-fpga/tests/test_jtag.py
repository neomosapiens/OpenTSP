# SPDX-License-Identifier: Apache-2.0
"""Check the board transport without a debugger, libftdi or a serial port."""
import os
import random
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "host"))
import jtag
import tang


def reply(data, slots):
    # A falling edge at the GW_JTAG output accounts for the initial dummy bit.
    value = 0
    for i, byte in enumerate(data):
        if byte is not None:
            value |= (byte | 256) << (1 + i * 9)
    return value.to_bytes((slots * 9 + 1) // 8, "little")


class FakeTap:
    def __init__(self, serial):
        self.handle = serial
        self.writes = []
        self.scans = []
        self.fault = False
        self.ready = 0x5453e195

    def status(self):
        return self.ready

    def scan(self, ir, data, receive):
        if ir != 0x43 or len(data) > 4096 or len(data) * 8 % 9 != 1:
            raise ValueError("invalid scan")
        self.scans.append(receive)
        slots = len(data) * 8 // 9
        word = int.from_bytes(data, "little")
        for i in range(slots):
            symbol = word >> (i * 9)
            if symbol & 256:
                self.writes.append(symbol & 255)
        # A reply can start inside the scan that sends the last request byte.
        if self.writes == [ord("S")]:
            self.writes.clear()
            return reply([None, ord("S"), None, 0, 4], slots)
        if len(self.writes) >= 9 and self.writes[0] == ord("W"):
            count = int.from_bytes(self.writes[5:9], "little")
            if len(self.writes) == 9 + 32 * count:
                checksum = tang.checksum(bytes(self.writes[9:]))
                self.writes.clear()
                return reply(b"K" + struct.pack("<I", checksum ^ self.fault), slots)
        return bytes(len(data)) if receive else b""

    def close(self):
        self.handle = None


class Transport(unittest.TestCase):
    def test_bit_alignment_and_invalid_slots(self):
        rng = random.Random(0x5453)
        for count in [*range(80), 3582, 3583]:
            data = rng.randbytes(count)
            slots = (count // 8) * 8 + 7
            wire = reply(data, slots)
            self.assertEqual(int.from_bytes(wire, "little"), int.from_bytes(jtag.pack(data, slots), "little") << 1)
            self.assertEqual(jtag.unpack(wire, slots), data)
        with self.assertRaises(ValueError):
            jtag.pack(bytes(8), 7)
        with self.assertRaises(ValueError):
            jtag.pack(bytes(8), 8)

    @patch.object(jtag, "Tap", FakeTap)
    def test_byte_protocol_and_bad_checksum(self):
        board = tang.Board("jtag:test", 0)
        tap = board.line.tap
        self.assertEqual(board.status(), (0, 4))
        tap.scans.clear()
        data = random.Random(17).randbytes(65536)
        self.assertTrue(board.store(254, data))
        self.assertEqual(tap.scans, [False] * 18 + [True])
        tap.fault = True
        self.assertFalse(board.store(254, data))
        board.close()
        self.assertIsNone(tap.handle)

    @patch.object(jtag, "Tap", FakeTap)
    def test_incomplete_or_unrelated_commands_keep_reception(self):
        link = jtag.Link("test")
        for cmd in (b"G", b"W"):
            link.tap.scans.clear()
            link.tap.writes.clear()
            link.write(cmd + bytes(4096))
            self.assertEqual(link.tap.scans, [True, True])
        link.close()

    def test_unready_link(self):
        for status in [0, 0x5453e197, 0x5453f195, 0x5453c095]:
            tap = FakeTap("test")
            tap.ready = status
            with patch.object(jtag, "Tap", return_value=tap), self.assertRaises(ConnectionError):
                jtag.Link("test")
            self.assertIsNone(tap.handle)


if __name__ == "__main__":
    unittest.main()
