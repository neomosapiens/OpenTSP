"""Independent MEM and queue accounting controls for compiler_execution_check."""

import unittest
from compiler_execution_check import instructions


class Issue(unittest.TestCase):
    profile = {"bank_bit": 7, "queues": [(64, "MEM[64]"), (88, "VXM[0]")]}

    def check(self, *ops, queue=64, actual=None):
        name = dict(self.profile["queues"])[queue]
        ir = str.join(", ", (f'{{cycle = 28 : i64, queue = {queue} : i64, text = "{op}"}}' for op in ops))
        asm = "bundle @cycle=28 {\n"
        for op in ops if actual is None else actual:
            asm += f"  {name}: {op}\n"
        return instructions(ir, asm + "}\n", self.profile)

    def test_banks_allow_one_read_and_one_write(self):
        for left, right in (("write 0x82", "read 0x0"), ("read 0x82", "write 0x0")):
            with self.subTest(left=left):
                report = self.check(left + ", E:8, 0x0", right + ", W:8, 0x0")
                self.assertEqual(report["observed"], 2)

    def test_conflicts(self):
        for left, right in (("read 0x82", "write 0x80"), ("write 0x82", "write 0x0"), ("read 0x82", "read 0x0")):
            with self.subTest(left=left, right=right), self.assertRaisesRegex(AssertionError, "MEM conflict"):
                self.check(left + ", E:8, 0x0", right + ", W:8, 0x0")
        with self.assertRaisesRegex(AssertionError, "duplicate queue issue"):
            self.check("add.f32 E:0, E:1, E:2", "sub.f32 E:0, E:1, E:2", queue=88)

    def test_missing_extra_or_substituted(self):
        for actual in ([], ["read 0x1, E:8, 0x0"], ["read 0x0, E:8, 0x0"] * 2):
            with self.subTest(actual=actual), self.assertRaisesRegex(AssertionError, "dispatch mismatch"):
                self.check("read 0x0, E:8, 0x0", actual=actual)


if __name__ == "__main__":
    unittest.main()
