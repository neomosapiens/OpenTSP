"""The declared synchronous boundary is checked before device side effects."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from tspc.driver import DEVICE_PROTOCOL, supported_capabilities, validate_device


class DriverContract(unittest.TestCase):
    def test_required_methods_and_optional_close(self):
        device = SimpleNamespace(**{name: Mock() for name in DEVICE_PROTOCOL["methods"]})
        self.assertIs(validate_device(device), device)
        for name in DEVICE_PROTOCOL["methods"]:
            with self.subTest(name=name):
                incomplete = SimpleNamespace(**vars(device))
                setattr(incomplete, name, None)
                with self.assertRaisesRegex(TypeError, name):
                    validate_device(incomplete)
        self.assertTrue(all(not method.called for method in vars(device).values()))
        device.close = 3
        with self.assertRaisesRegex(TypeError, "close"):
            validate_device(device)

    def test_execution_kinds_have_distinct_capabilities(self):
        self.assertIn('named_tensor_io', supported_capabilities('tensor'))
        self.assertIn('decoder_batch', supported_capabilities('decoder'))
        self.assertNotIn('named_tensor_io', supported_capabilities('decoder'))

    def test_every_chip_cycle_report_is_checked_before_aggregation(self):
        from tspc.driver import run_cycles
        for invalid in (True,False,-1,1.5,'10',None,2**64-1):
            for reports in ((invalid,10),(10,invalid)):
                with self.subTest(reports=reports),self.assertRaisesRegex(ValueError,'cycle'):
                    run_cycles(SimpleNamespace(cycles=lambda chip:reports[chip]),2)
        self.assertEqual(run_cycles(SimpleNamespace(cycles=lambda chip:(0,10)[chip]),2),10)

    def test_cycle_limits_are_exact_bounded_integers(self):
        from tspc.driver import validate_cycle_limit
        for invalid in (True,-1,1.5,'10',None,2**64-1):
            with self.subTest(invalid=invalid),self.assertRaisesRegex(ValueError,'cycle'):
                validate_cycle_limit(invalid)
        for valid in (0,1,2**64-2):self.assertEqual(validate_cycle_limit(valid),valid)


if __name__ == '__main__':
    unittest.main()
