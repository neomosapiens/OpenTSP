"""Long static programs retain a finite schedule-derived default run budget."""
import unittest


class StaticCycleBudget(unittest.TestCase):
    def runtime(self, finish):
        from tspc.runtime import Runtime
        from tspc import machine
        class Device:
            def __init__(self): self.limits = []
            def run(self, *, max_cycles):
                self.limits.append(max_cycles)
                return {'reason': 'done' if max_cycles >= finish else 'limit'}
            def cycles(self, chip): return finish
        rt = object.__new__(Runtime)
        rt.m = {'timing_table': {'schedule_end': finish-10}}
        rt.machine = machine.load('mini')
        rt.sys = Device()
        rt.K = 1
        rt.started = False
        rt.views = []
        rt.results = []
        return rt

    def test_default_budget_covers_a_long_valid_static_schedule(self):
        rt = self.runtime(80_000_000)
        self.assertEqual(rt.step([], []), ([], 80_000_000))
        self.assertGreater(rt.sys.limits[0], 80_000_000)
        self.assertLess(rt.sys.limits[0], 2**64-2)

    def test_explicit_budget_is_preserved_and_a_limit_is_still_a_failure(self):
        from tspc.runtime import RunStopped
        rt = self.runtime(80_000_000)
        with self.assertRaises(RunStopped): rt.step([], [], max_cycles=7)
        self.assertEqual(rt.sys.limits, [7])

    def test_invalid_explicit_limits_fail_before_driver_execution(self):
        for invalid in (True, -1, 1.5, 2**64):
            with self.subTest(limit=invalid):
                rt = self.runtime(100)
                with self.assertRaises(ValueError): rt.step([], [], max_cycles=invalid)
                self.assertEqual(rt.sys.limits, [])

    def test_calibrated_and_legacy_schedule_bounds_cover_retirement(self):
        for manifest in ({'timing_table': {'schedule_end': 100, 'run_cycles': 80_000_000}},
                         {'chip': [{'last': 79_999_990}]}):
            with self.subTest(manifest=manifest):
                rt = self.runtime(80_000_000)
                rt.m = manifest
                self.assertEqual(rt.step([], []), ([], 80_000_000))

    def test_invalid_schedule_bound_fails_before_driver_execution(self):
        for invalid in (True, -1, 1.5, 2**64):
            with self.subTest(bound=invalid):
                rt = self.runtime(100)
                rt.m['timing_table']['schedule_end'] = invalid
                with self.assertRaises(ValueError): rt.step([], [])
                self.assertEqual(rt.sys.limits, [])


if __name__ == '__main__': unittest.main()
