"""Focused pure-CPU tests for explicit device_driver=None selection in tspc._graph_runtime.

Matches loader.py:688 and collective_runtime.py:353 semantics: a valid callable
provider whose __len__ reports 0 active systems must NOT fall through to iss.create_system.
No torch, no patched loaders, no fake devices, no ISS/hardware claims.
"""
import ast
import gc
from pathlib import Path
import sys
import unittest

from tspc import _graph_runtime, driver, iss


class _TrackedProvider:
    """Minimal real callable provider tracking active allocations via __len__."""

    def __init__(self, initial_active=0, *, fail_with=None):
        self._active = [object() for _ in range(initial_active)]
        self.calls = []
        self._fail_with = fail_with

    def __len__(self):
        return len(self._active)

    def __call__(self, asm_name, allocation, topology, **system_options):
        self.calls.append((asm_name, allocation, topology, system_options))
        if self._fail_with is not None:
            raise self._fail_with
        token = {"asm_name": asm_name, "allocation": allocation, "topology": topology, "options": system_options}
        self._active.append(token)
        return token

    def release(self, token):
        self._active.remove(token)


class GraphDriverSelectionTest(unittest.TestCase):
    def test_empty_len_callable_provider_is_selected_not_iss(self):
        provider = _TrackedProvider(initial_active=0)
        self.assertEqual(len(provider), 0)
        self.assertFalse(bool(provider))
        self.assertTrue(callable(provider))
        topo = {"chips": 2, "links": [{"a": [0, 0], "b": [1, 0]}]}
        got = _graph_runtime._create_graph_device(provider, "mini", (0, 1), topo, {"link_latency": 5})
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(len(provider), 1)
        self.assertEqual(got["asm_name"], "mini")
        self.assertEqual(got["allocation"], (0, 1))
        self.assertEqual(got["topology"], topo)
        self.assertIsNot(got["topology"], topo)
        self.assertEqual(got["options"], {"link_latency": 5})
        provider.release(got)
        self.assertEqual(len(provider), 0)

    def test_nonempty_len_callable_provider_is_selected(self):
        provider = _TrackedProvider(initial_active=1)
        self.assertEqual(len(provider), 1)
        self.assertTrue(bool(provider))
        topo = {"chips": 1, "links": []}
        got = _graph_runtime._create_graph_device(provider, "mini", (0,), topo, {})
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(len(provider), 2)
        provider.release(got)
        self.assertEqual(len(provider), 1)

    def test_provider_exception_propagates_without_iss_fallback(self):
        err = RuntimeError("custom provider refused allocation")
        provider = _TrackedProvider(initial_active=0, fail_with=err)
        with self.assertRaises(RuntimeError) as ctx:
            _graph_runtime._create_graph_device(provider, "mini", (0,), {"chips": 1, "links": []}, {})
        self.assertIs(ctx.exception, err)
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(len(provider), 0)

    def test_none_driver_takes_iss_create_system_path(self):
        # Require a real equipped ISS backend (no runtime branch to an absent-lane pass).
        # Offline CPU-only runs without opentsp_iss/opentsp_vllm fail loudly with
        # ModuleNotFoundError(name="opentsp_vllm") via iss.create_system -> load_binding.
        unraisables = []
        prev_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: unraisables.append(
            (type(args.exc_value).__name__, str(args.exc_value))
        )
        dev = None
        try:
            dev = _graph_runtime._create_graph_device(
                None, "mini", (0,), {"chips": 1, "links": []}, {}
            )
            self.assertIsInstance(dev, iss._ThreadBoundSystem)
            self.assertIs(driver.validate_device(dev), dev)
            self.assertEqual(dev.cycles(0), 0)
        finally:
            try:
                if dev is not None:
                    dev.close()
                gc.collect()
            finally:
                sys.unraisablehook = prev_hook
        self.assertEqual(unraisables, [])

    def test_no_truthiness_branch_on_device_driver_in_module(self):
        src = Path(_graph_runtime.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "device_driver":
                self.fail(f"found truthiness branch `if device_driver:` at line {node.lineno}")


if __name__ == "__main__":
    unittest.main()
