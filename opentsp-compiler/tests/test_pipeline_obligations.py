"""Independent adverse controls for the qualification inventory."""

import unittest


class BindingMasks(unittest.TestCase):
    def setUp(self):
        from feasibility.obligations import required_edges, reconcile_edges
        self.reconcile = reconcile_edges
        self.required = required_edges(("fixed-or-runtime",) * 3)

    def test_cartesian(self):
        self.assertEqual(self.required, tuple(f"{i:03b}" for i in range(8)))
        self.assertEqual(self.reconcile(self.required, self.required[::-1], self.required), {})

    def test_separate_defects(self):
        self.assertEqual(
            self.reconcile(self.required, self.required[:-1] + ("000", "bad"), self.required[:-2]),
            {"missing": ["111"], "duplicate_generated": ["000"], "unexpected_generated": ["bad"],
             "unexecuted": ["110"]},
        )

    def test_spurious_execution(self):
        self.assertEqual(
            self.reconcile(self.required, self.required[:-1], self.required + ("111",)),
            {"missing": ["111"], "duplicate_observed": ["111"], "unexpected_observed": ["111"]},
        )
