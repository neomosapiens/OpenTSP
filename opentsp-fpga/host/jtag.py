# SPDX-License-Identifier: Apache-2.0
"""JTAG link on the Tang Mega 138K Pro USB Debugger. Requires libftdi1."""
import ctypes as c
import ctypes.util
import os
import sys
import time


class Tap:
    """Use FTDI channel A for user data on a board already configured with this bitstream."""

    def __init__(self, serial):
        if not serial:
            raise ValueError("select one USB Debugger by serial number")
        self.library = c.CDLL(os.environ.get("TANG_FTDI") or ctypes.util.find_library("ftdi1") or
                              ("/opt/homebrew/lib/libftdi1.dylib" if sys.platform == "darwin" else "libftdi1.so.2"))
        self.library.ftdi_new.restype = c.c_void_p
        self.library.ftdi_get_error_string.restype = c.c_char_p
        self.handle = c.c_void_p(self.library.ftdi_new())
        if not self.handle:
            raise MemoryError("ftdi_new")
        self.opened = False
        try:
            self.open(serial)
        except BaseException:
            self.close()
            raise

    def open(self, serial):
        self.call("set_interface", 1)
        self.call("usb_open_desc", 0x0403, 0x6010, None, serial.encode("ascii"))
        self.opened = True
        self.call("set_latency_timer", 2)
        self.call("set_bitmode", 0, 0)
        self.call("set_bitmode", 0x0b, 2)
        time.sleep(.03)
        self.call("tcioflush")
        # Disable loopback. TCK = 60 MHz / (2 * (11 + 1)) = 2.5 MHz.
        # Select idle after at least five TMS-high reset clocks.
        self.emit(bytes.fromhex("85 86 0b 00 80 08 0b 4b 05 1f 87"))
        self.idcode = int.from_bytes(self.scan(0x11, bytes(4)), "little")
        if self.idcode != 0x1081b:
            raise ConnectionError(f"unexpected IDCODE {self.idcode:08x}")
        self.usercode = int.from_bytes(self.scan(0x13, bytes(4)), "little")

    def call(self, name, *args):
        rc = getattr(self.library, "ftdi_" + name)(self.handle, *args)
        if rc < 0:
            raise OSError(f"{name}: {self.library.ftdi_get_error_string(self.handle)!r} ({rc})")
        return rc

    def emit(self, buf):
        if self.call("write_data", buf, len(buf)) != len(buf):
            raise ConnectionError("short FTDI write")

    def scan(self, ir, data, receive=True):
        if not receive and ir != 0x43:
            raise ValueError("only user data can omit the reply")
        if ir not in (0x11, 0x13, 0x42, 0x43) or not 1 <= len(data) <= 4096:
            raise ValueError("invalid data scan")
        # Run-test idle -> shift-IR -> idle -> capture/shift-DR -> idle.
        n = len(data)
        opcode = 0x39 if receive else 0x19
        start = bytes((0x4b, 3, 3, 0x1b, 6, ir, 0x4b, 2, 3, 0x4b, 5, 0, 0x4b, 2, 1, opcode))
        self.emit(start + (n - 1).to_bytes(2, "little") + data + b"\x4b\x02\x03\x87")
        if not receive:
            return b""
        result = c.create_string_buffer(n)
        got = 0
        for _ in range(32):
            got += self.call("read_data", c.byref(result, got), n - got)
            if got == n:
                return result.raw
        raise ConnectionError(f"short FTDI read {got}/{n}")

    def status(self):
        # The GW_JTAG output register delays the falling-edge stream by one bit.
        return (int.from_bytes(self.scan(0x42, bytes(8)), "little") >> 1) & 0xffffffff

    def close(self):
        if self.handle:
            try:
                if self.opened:
                    self.emit(bytes.fromhex("4b 05 1f 87"))
            finally:
                if self.opened:
                    self.library.ftdi_usb_close(self.handle)
                self.library.ftdi_free(self.handle)
                self.handle = None


def pack(data, slots):
    if slots < len(data) or slots % 8 != 7:
        raise ValueError("expected 8k+7 slots and one trailing bit")
    buf = bytearray((slots * 9 + 1) // 8)
    for i, byte in enumerate(data):
        pos, bit = divmod(i * 9, 8)
        value = (byte | 256) << bit
        buf[pos] |= value & 255
        buf[pos + 1] = value >> 8
    return bytes(buf)


def unpack(wire, slots):
    result = bytearray()
    for i in range(slots):
        pos, bit = divmod(i * 9 + 1, 8)
        value = (wire[pos] | (wire[pos + 1] << 8)) >> bit
        if value & 256:
            result.append(value & 255)
    return result


class Link:
    """Serial-like byte stream, preserving the board's command and response formats."""

    def __init__(self, serial, timeout=30):
        self.timeout = timeout
        self.tap = Tap(serial)
        self.pending = bytearray()
        try:
            self.status = self.tap.status()
            # Signature, both FIFOs healthy, no overflow, DDR and PLL up.
            if (self.status & 0xfffff0ff) != 0x5453e095:
                raise ConnectionError(f"JTAG link not ready (status {self.status:08x})")
            self.reset_input_buffer()
        except BaseException:
            self.tap.close()
            raise

    def transfer(self, data, minimum, receive=True):
        # Send 8k+7 complete symbols, then one pad bit. An invalid symbol
        # carries no byte. Replies can begin while the request is shifting.
        count = max(len(data), minimum)
        slots = (count // 8) * 8 + 7
        wire = self.tap.scan(0x43, pack(data, slots), receive)
        if receive:
            self.pending.extend(unpack(wire, slots))

    def reset_input_buffer(self):
        for _ in range(512):
            self.pending.clear()
            self.transfer(b"", 128)
            if not self.pending:
                return
        raise ConnectionError("JTAG RX never went idle")

    def write(self, data):
        # W cannot return its checksum until its final payload byte.
        # Suppress USB reads only during the interior of a complete W.
        store = data[:1] == b"W" and len(data) == 9 + 32 * int.from_bytes(data[5:9], "little")
        for i in range(0, len(data), 3583):
            self.transfer(data[i:i + 3583], 7, receive=not store or i + 3583 >= len(data))
        return len(data)

    def read(self, count):
        until = time.monotonic() + self.timeout
        while len(self.pending) < count and time.monotonic() < until:
            self.transfer(b"", min(3583, count - len(self.pending)))
        result = bytes(self.pending[:count])
        del self.pending[:count]
        return result

    def close(self):
        if self.tap.handle:
            try:
                self.tap.status()  # ER1 releases the UART.
            finally:
                self.tap.close()
