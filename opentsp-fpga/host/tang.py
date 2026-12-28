# SPDX-License-Identifier: Apache-2.0
"""The host's side of the prototype: loads the memory image and turns a prompt into text. The host only converts between text and
tokens; the model runs on the board.

usage: tang.py PORT load IMAGE_DIR
       tang.py PORT generate IMAGE_DIR [--tokenizer FILE] [--limit N] [--clock MHZ] [--skip-check] PROMPT
       tang.py PORT status

IMAGE_DIR holds image.bin and image.json (program/image.py). PORT is a serial device, "jtag:SERIAL" for the USB Debugger,
or "sim:COMMAND" to talk to a program over
its standard input and output, such as the simulated board (sim/board.cpp). `load` is needed once after power-up; it repeats blocks
that arrive damaged and then checks what the board's memory holds. `generate` makes the same check first, which takes a second on the
board; --skip-check leaves it out for the simulated board, where it takes an hour. The protocol is described
in rtl/tang_board.sv."""
import argparse
import json
import os
import select
import shlex
import struct
import subprocess
import sys
import time

BLOCK = 2048                                             # vectors per store command: a transfer error costs one block
RETRIES = 3
PATIENCE = {True: 3600, False: 30}                      # seconds to wait for an answer: of a simulated board, of the real one
SILENCE = 1.5                                            # seconds after which the board has dropped an incomplete command


class Pipe:
    """A program that takes the place of the board."""

    def __init__(self, command, timeout):
        self.process = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.timeout = timeout

    def write(self, data):
        data = memoryview(data)
        while data:
            data = data[self.process.stdin.write(data):]

    def read(self, count, timeout=None):
        out, end = b"", time.monotonic() + (self.timeout if timeout is None else timeout)
        while len(out) < count and select.select([self.process.stdout], [], [], max(0, end - time.monotonic()))[0]:
            data = self.process.stdout.read(count - len(out))
            if not data:
                break
            out += data
        return out

    def reset_input_buffer(self):
        while self.read(4096, 0):
            pass

    def close(self):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait(timeout=20)


class Board:
    def __init__(self, port, baud, timeout=None):
        timeout = timeout or PATIENCE[port.startswith("sim:")]
        if port.startswith("jtag:"):
            from jtag import Link
            self.line = Link(port[5:], timeout)
        elif port.startswith("sim:"):
            self.line = Pipe(port[4:], timeout)
        else:
            import serial
            self.line = serial.Serial(port, baud, timeout=timeout)
            self.line.reset_input_buffer()

    def close(self):
        self.line.close()

    def receive(self, count):
        data = self.line.read(count)
        if len(data) != count:
            raise ConnectionError(f"the board sent {len(data)} of {count} bytes")
        return data

    def status(self):
        """(error bits, ready bits): bit g of the errors is queue group g; ready: 1 booted, 2 running, 4 memory."""
        self.line.write(b"S")
        answer = self.receive(3)
        if answer[:1] != b"S":
            raise ConnectionError(f"the board answered {answer!r} to a status request")
        return answer[1], answer[2]

    def recover(self):
        """Brings the board back to where it waits for a command, whatever it is doing. An incomplete command may take the first X as
        its missing byte, and may even start a run by that; the board drops one that stays incomplete."""
        for _ in range(RETRIES):
            self.line.write(b"X")
            time.sleep(SILENCE)
            self.line.write(b"X")
            time.sleep(0.1)
            self.line.reset_input_buffer()
            try:
                return self.status()
            except ConnectionError:
                pass
        raise ConnectionError("the board does not answer")

    def answer(self):
        """The checksum that the board answers."""
        kind = self.receive(1)
        if kind != b"K":
            raise ConnectionError(f"the board answered {kind!r} instead of a checksum")
        return struct.unpack("<I", self.receive(4))[0]

    def store(self, address, data):
        """One block, checked by the checksum of what the board received."""
        self.line.write(b"W" + struct.pack("<II", address, len(data) // 32) + data)
        return self.answer() == checksum(data)

    def holds(self, address, count):
        """The checksum of what the board's memory holds."""
        self.line.write(b"C" + struct.pack("<II", address, count))
        return self.answer()

    def fetch(self, address, count):
        self.line.write(b"R" + struct.pack("<II", address, count))
        return self.receive(32 * count)

    def load(self, data, first=0, report=lambda done: None):
        """Stores data from vector `first` on, until the board's memory holds it."""
        blocks = [(first + at // 32, data[at:at + 32 * BLOCK]) for at in range(0, len(data), 32 * BLOCK)]
        for i, (address, block) in enumerate(blocks):
            self.deliver(address, block)
            report((i + 1) / len(blocks))
        self.line.write(b"X")                            # what the board has set up from an earlier image is void
        # Only now: after a lost byte the board may take a wrong address and replace another block, as a bad address line would.
        for _ in range(RETRIES):
            if self.holds(first, len(data) // 32) == checksum(data):
                return
            bad = [(address, block) for address, block in blocks if self.holds(address, len(block) // 32) != checksum(block)]
            for address, block in bad:
                self.deliver(address, block)
        raise MemoryError(f"the board's memory does not keep what arrives: {len(bad)} of {len(blocks)} blocks of {BLOCK} vectors were "
                          f"wrong, the first at vector {bad[0][0] if bad else 'unknown: they agree when read again'}")

    def deliver(self, address, block):
        """Stores one block, again if it does not arrive intact."""
        for _ in range(RETRIES):
            try:
                if self.store(address, block):
                    return
            except ConnectionError:                      # bytes were lost, or the answer was
                self.recover()
        raise ConnectionError(f"the block at vector {address} does not arrive intact")

    def generate(self, header, prompt, limit):
        """Yields the tokens; returns (clocks, cycles)."""
        # The first token can include up to 255 prefill steps. The UART
        # is silent throughout. Keep the shorter timeout for later tokens.
        original = self.line.timeout
        self.line.write(b"G" + struct.pack(f"<IHH{len(prompt)}H", header, len(prompt), limit, *prompt))
        if len(prompt) > original:
            self.line.timeout = len(prompt)
        while True:
            try:
                kind = self.receive(1)
            finally:
                if self.line.timeout != original:
                    self.line.timeout = original
            if kind == b"T":
                yield struct.unpack("<H", self.receive(2))[0]
            elif kind == b"D":
                numbers = self.receive(9)
                return int.from_bytes(numbers[:5], "little"), int.from_bytes(numbers[5:], "little")
            else:
                raise ConnectionError(f"the board answered {kind!r} instead of a token")


def checksum(data):
    s = 0
    for w in struct.unpack(f"<{len(data) // 4}I", data):
        s = ((s << 1 | s >> 31) + w) & 0xffffffff
    return s


def check(board):
    try:
        errors, ready = board.status()
    except ConnectionError:                              # an earlier use of the tool may have stopped halfway
        errors, ready = board.recover()
    if errors:
        sys.exit(f"the board reports an error in queue groups {errors:07b}; load the image again")
    if not ready & 4:
        sys.exit("the board's memory is not ready")
    return ready


def generate(board, image, tokenizer, prompt, limit, clock, skip_check=False, out=sys.stdout):
    tokens = tokenizer.encode(prompt).ids
    if any(t < 0 or t >= image.get("vocabulary", 65536) for t in tokens):
        sys.exit("token outside the loaded image vocabulary; check the tokenizer")
    limit = min(limit, image["positions"] - len(tokens) + 1)
    if not tokens or limit < 1:
        sys.exit(f"the prompt has {len(tokens)} tokens; it takes 1 to {image['positions']}")
    if not skip_check:
        # Loading still checks every byte. A subsequent run changes the KV area in place.
        regions = image.get("fixed", [[0, image["vectors"], image["checksum"]]])
        if not regions or any(n <= 0 or a < 0 or a + n > image["vectors"] or board.holds(a, n) != expected
                              for a, n, expected in regions):
            sys.exit("the board's memory does not hold this image; load it")
    print(prompt, end="", file=out, flush=True)
    shown, found, times = tokenizer.decode(tokens), [], []
    run = board.generate(image["header"], tokens, limit)
    while True:
        try:
            token = next(run)
        except StopIteration as end:
            clocks, cycles = end.value
            break
        except (ConnectionError, KeyboardInterrupt) as e:
            errors, _ = board.recover()                  # stops the run
            sys.exit(f"\nstopped after {len(found)} tokens: {e or 'interrupted'}; error bits {errors:07b}")
        if token >= image.get("vocabulary", 65536):
            board.recover()
            sys.exit("board returned an invalid token")
        times.append(time.monotonic())
        found.append(token)
        text = tokenizer.decode(tokens + found)
        if not text.endswith("\ufffd"):                  # part of a character: wait for the rest
            print(text[len(shown):], end="", file=out, flush=True)
            shown = text
    seconds = clocks / clock / 1e6
    steps = len(tokens) + len(found) - 1
    print(f"\n\n{len(tokens)} prompt and {len(found)} generated tokens in {clocks} clocks, {cycles} cycles: {seconds:.2f} s at {clock:g} MHz",
          file=sys.stderr)
    if len(times) > 1:
        print(f"{(len(times) - 1) / (times[-1] - times[0]):.1f} tokens per second after the first one, as seen here; {steps} positions",
              file=sys.stderr)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("port")
    parser.add_argument("--baud", type=int, default=2000000)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    load = commands.add_parser("load")
    load.add_argument("image")
    run = commands.add_parser("generate")
    run.add_argument("image")
    run.add_argument("--tokenizer", help="tokenizer.json of the model; default: in IMAGE_DIR")
    run.add_argument("--limit", type=int, default=100)
    run.add_argument("--clock", type=float, default=50.0, help="the core's clock in MHz, for the times shown")
    run.add_argument("--skip-check", action="store_true", help="do not check first that the board's memory holds the image")
    run.add_argument("prompt")
    args = parser.parse_args()
    board = Board(args.port, args.baud)
    try:
        execute(board, args)
    finally:
        board.close()


def execute(board, args):
    if args.command == "status":
        try:
            errors, ready = board.status()
        except ConnectionError:
            errors, ready = board.recover()
        print(f"errors {errors:07b}; memory {'ready' if ready & 4 else 'not ready'}, {'running' if ready & 2 else 'idle'}")
        return
    with open(os.path.join(args.image, "image.json")) as f:
        image = json.load(f)
    if args.command == "load":
        check(board)
        with open(os.path.join(args.image, "image.bin"), "rb") as f:
            data = f.read()
        if len(data) != 32 * image["vectors"] or checksum(data) != image["checksum"]:
            sys.exit("image.bin differs from image.json")
        start = time.monotonic()
        try:
            board.load(data, report=lambda done: print(f"\r{done:4.0%} after {time.monotonic() - start:.0f} s", end="", file=sys.stderr))
        except (ConnectionError, MemoryError) as e:
            sys.exit(f"\n{e}")
        print("\nthe board's memory holds the image", file=sys.stderr)
        return
    from tokenizers import Tokenizer
    check(board)
    generate(board, image, Tokenizer.from_file(args.tokenizer or os.path.join(args.image, "tokenizer.json")), args.prompt, args.limit,
             args.clock, args.skip_check)
    check(board)


if __name__ == "__main__":
    main()
