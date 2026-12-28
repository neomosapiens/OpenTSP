"""Mutation controls for the actual engine worker observer."""

from types import SimpleNamespace as NS
import unittest

from qwen35_device_io import DeviceIO, verify_io


class WorkerObservation(unittest.TestCase):
    def test_read_write_visibility(self):
        h = NS(slices=[0, 1, 2, 3], addr=8)
        backend = NS(
            restart=lambda: None,
            read_words=lambda *a: bytes(320),
            write_words=lambda *a: None,
            run=lambda **kw: {"reason": "done"},
        )
        rt = NS(
            sys=backend,
            results=[(1, h)],
            machine=NS(vlanes=320),
            patches=[[]],
            views=[NS(args=[(0, h)], runtime=[], gmaps=[])],
        )
        proxy = DeviceIO(rt)
        with self.assertRaises(ValueError):
            proxy.read_words(1, 0, 8, 1)
        with self.assertRaises(ValueError):
            proxy.write_words(1, 1, 1, b"x")
        steps = []
        for position in (0, 1):
            proxy.begin(position)
            if position == 0:
                proxy.write_words(0, 1, 4, bytes(320))
            proxy.restart()
            with self.assertRaises(ValueError):
                proxy.write_words(1, 0, 8, bytes(320))
            with self.assertRaises(ValueError):
                proxy.run()
            for sl in h.slices:
                proxy.write_words(0, sl, h.addr, bytes(320))
            proxy.run()
            with self.assertRaises(ValueError):
                proxy.read_words(1, 0, 9, 1)
            with self.assertRaises(ValueError):
                proxy.finish()
            for sl in h.slices:
                proxy.read_words(1, sl, h.addr, 1)
            steps.append(dict(position=position, host_io=proxy.finish()))
        verify_io(steps)
        steps[1]["host_io"]["decision_words"] += 1
        with self.assertRaisesRegex(ValueError, "visibility"):
            verify_io(steps)
        del steps[1]["host_io"]
        with self.assertRaisesRegex(ValueError, "missing"):
            verify_io(steps)
