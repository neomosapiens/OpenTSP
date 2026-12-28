"""Reject absent, unmeasured or failed qualification evidence under both interpreters."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from qualification_observations import observations, unit_inventory


class Observations(unittest.TestCase):
    def test_corrupt_logs_still_refuse_under_optimization(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d)/'raw.log'
            valid = 'test_a (suite.test_a) ... ok\n\nRan 1 tests in 0.1s\n\nOK\n'
            log.write_text(valid)
            self.assertEqual(unit_inventory(log, ['suite.test_a']), {'suite.test_a'})
            for raw in ('', valid.replace('OK', 'FAILED'), valid.replace('ok', 'FAIL'), valid+valid):
                log.write_text(raw)
                for flags in ([], ['-O']):
                    run = subprocess.run([sys.executable, *flags, '-c',
                        'from qualification_observations import unit_inventory; import sys; '
                        'unit_inventory(sys.argv[1], ["suite.test_a"])', str(log)],
                        cwd=Path(__file__).parent, capture_output=True, text=True)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn('ValueError', run.stderr)

    def test_levels_come_from_completed_runs(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'methods.jsonl'
            row = '{"id":"x","outcome":"passed","iss_cycles":40,"iss_steps":1}\n'
            path.write_text(row)
            self.assertEqual(observations(path, {'x'})['x']['execution'], 'iss')
            for raw in ('', row+row, row.replace('passed', 'failed'), row.replace('40', '0'),
                        row.replace('40', 'true')):
                path.write_text(raw)
                with self.assertRaises(ValueError):
                    observations(path, {'x'})
