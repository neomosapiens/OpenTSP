"""A frozen schedule with long, chained images is rejected after a change of any one field."""
import os
import re
import subprocess
import unittest

from test_cycle_limits import add, matmul

TOOLS = {k: os.environ[f"TSPC_{k}"] for k in ("IMPORT", "OPT")}


def tool(name, *flags, data):
    return subprocess.run([TOOLS[name], *flags], input=data, capture_output=True)


def scheduled(model):
    root = tool("IMPORT", "--format=onnx", data=model.SerializeToString(deterministic=True)).stdout
    done = tool("OPT", "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-distribute", "--tsp-tile",
                "--tsp-schedule", data=root)
    assert done.returncode == 0, done.stderr[:400]
    return done.stdout


class ScheduleRecord(unittest.TestCase):
    def reject(self, text, old, new, reason):
        changed, count = re.subn(old, new, text, count=1)
        self.assertEqual(count, 1, old)
        self.assertNotEqual(changed, text)
        out = tool("OPT", "--tspc-machine=mini", data=changed)
        self.assertEqual(out.returncode, 1, (old, new))
        self.assertIn(reason, out.stderr)

    def test_01_one_image(self):
        text = scheduled(add(8, 32))
        self.assertEqual(tool("OPT", "--tspc-machine=mini", data=text).returncode, 0)
        self.assertIn(b"chain = true", text)
        self.reject(text, rb"chain = true, ", b"", b"inconsistent schedule")
        self.reject(text, rb"chain = true", b"chain = false", b"invalid schedule chain")
        self.reject(text, rb"chain = true", b"chain = 1 : i64", b"invalid schedule chain")

    def test_02_long_images(self):
        text = scheduled(matmul(8, 32))
        self.assertEqual(tool("OPT", "--tspc-machine=mini", data=text).returncode, 0)
        ends = [int(v) for v in re.findall(rb"end_op = (\d+)", text)]
        self.assertGreater(len(ends), 1)
        self.assertGreater(ends[0], 320)
        self.reject(text, rb"chain = true, ", b"", b"inconsistent schedule images")
        self.reject(text, rb"chain = true", b"chain = false", b"invalid schedule")
        self.reject(text, rb"end_op = %d " % ends[0], b"end_op = %d " % (ends[0] - 1), b"inconsistent schedule images")
        levels = re.search(rb"fetch_density = array<i64: (\d+(?:, \d+)+)>", text)
        self.assertIsNotNone(levels)
        first = levels[1].split(b",")[0]
        for level in (b"%d" % (int(first) + 1), b"99", b"-1"):
            self.reject(text, rb"fetch_density = array<i64: %s," % first, b"fetch_density = array<i64: %s," % level,
                        b"inconsistent schedule")

    def test_03_instructions(self):
        text = scheduled(matmul(8, 32))
        self.assertRegex(text, rb"instructions = #tsp_tile\.code<instructions = \[\{cycle = \d+ : i64, queue = ")
        entry = rb"\{cycle = (\d+) : i64, queue = (\d+) : i64, text = \"([^\"]+)\"\}"
        first = re.search(entry, text)
        moved, gone = b"%d" % (int(first[1]) + 1), re.escape(first[0]) + rb", "
        for old, new in ((rb"cycle = %s " % first[1], b"cycle = %s " % moved), (rb"queue = %s " % first[2], b"queue = 9999 "),
                         (gone, b""), (gone, first[0] + b", " + first[0] + b", "), (rb"\], last = (\d+)", rb"], last = 1\1")):
            self.reject(text, old, new, b"inconsistent schedule images")
        for old, new in ((rb"\}\], last = \d+ : i64>", b"}]>"), (rb"cycle = %s : i64" % first[1], b"cycle = %s : i32" % first[1]),
                         (rb"cycle = %s : i64, " % first[1], b""), (rb"#tsp_tile\.code<", b"#tsp_tile.program<")):
            self.reject(text, old, new, b"error:")

    def test_04_bytecode(self):
        text = scheduled(add(8, 32))
        code = tool("OPT", "--tspc-machine=mini", "--emit-bytecode", data=text).stdout
        self.assertEqual(tool("OPT", "--tspc-machine=mini", data=code).stdout, text)
        operation = re.search(rb"text = \"([^\"]+)\"", text)[1]
        # The buffer holds each distinct text once, behind its length.
        self.assertEqual(code.count(bytes([len(operation)]) + operation), 1)
        at = code.index(bytes([len(operation)]) + operation)
        for value, reason in ((0x7F, b"malformed schedule instructions"), (len(operation) - 1, b"schedule")):
            out = tool("OPT", "--tspc-machine=mini", data=code[:at] + bytes([value]) + code[at + 1:])
            self.assertEqual(out.returncode, 1)
            self.assertIn(reason, out.stderr)


if __name__ == "__main__":
    unittest.main()
