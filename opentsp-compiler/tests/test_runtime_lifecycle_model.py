"""Random deployment histories on the ISS, checked against an independent lifecycle model.

The model below states the rules in a few lines and shares no code or transition table with
tspc.runtime_authority. For every operation it says whether the runtime must accept it, who then owns
each chip, and what each replica's KV pool holds.
"""
from collections import Counter
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import random
import tempfile
from threading import Barrier, Thread
import unittest

import numpy as np

from test_runtime_authority_regressions import _kv_batch, _make_kv_bundle
from tspc.runtime_authority import AllocationRegistry
from tspc.faults import AdmissionError, DeviceFault
from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster

CHIPS, PAGES, PAGE = 3, 2, 16
KEY = (0, "kv_pool")


@dataclass
class Handle:
    """One admission and, once loaded, its cluster, beside what the model believes about them."""

    chip: int
    admission: object
    cluster: object = None
    replica: object = None  # kept after the cluster closes, as a careless caller would
    owns: bool = True
    closed: bool = False
    stepping: bool = False
    kv: np.ndarray | None = None

    @property
    def live(self):
        return self.owns and self.cluster is not None and not self.closed


class History:
    def __init__(self, manifests, seed):
        self.manifests, self.random = manifests, random.Random(seed)
        self.registry, self.handles, self.seen = AllocationRegistry(), [], Counter()
        self.loader, self.log = BundleLoader(os.environ["OTS_ASM"]), []

    # The model: which operations are legal, and what they leave behind.

    def owner(self, chip):
        return next((h for h in self.handles if h.owns and h.chip == chip), None)

    def legal(self, op, h, chip):
        if op == "admit":
            return self.owner(chip) is None
        if op == "load":
            return h.owns and h.cluster is None
        if op in ("release", "close"):
            return not h.stepping
        return h.live and not h.stepping  # every step and every state write

    def attempt(self, op, h=None, chip=None, nested=None):
        legal = self.legal(op, h, chip)
        self.log.append((op, self.handles.index(h) if h else chip, legal))
        try:
            getattr(self, "do_" + op)(h, chip, nested)
        except (DeviceFault, AdmissionError):
            accepted = False
        else:
            accepted = True
        if accepted != legal:
            raise AssertionError(f"{op} was {'accepted' if accepted else 'refused'}: {self.log}")
        self.seen[op, legal, any(x.stepping for x in self.handles)] += 1

    def check(self):
        for chip in range(CHIPS):
            h = self.owner(chip)
            want = None if h is None else ("admitted" if h.cluster is None else "in-flight" if h.stepping else "ready")
            got = self.registry.status("mini", chip)
            if got != want:
                raise AssertionError(f"chip {chip} is {got}, expected {want}: {self.log}")
        for h in self.handles:
            if h.live:
                got = h.replica.export_state(KEY[0], 0, KEY[1], (0, len(h.kv)))
                if got.tobytes() != h.kv.tobytes():
                    raise AssertionError(f"KV contents differ from the model: {self.log}")

    # The operations on the real runtime, and their effect on the model when they succeed.

    def do_admit(self, _, chip, nested):
        admission = admit_cluster(self.manifests[chip], [chip], {"chips": CHIPS, "links": []}, registry=self.registry)
        self.handles.append(Handle(chip, admission))

    def do_load(self, h, *_):
        h.cluster = self.loader.load(h.admission, lambda _: np.zeros(1))
        h.replica = h.cluster.replicas[0]
        h.replica.reset_state()
        h.kv = np.zeros(h.replica.state_tensors[KEY], np.float16)

    def do_release(self, h, *_):
        h.admission.reservation.release()
        h.owns = False

    def do_close(self, h, *_):
        if h.cluster is None:
            return
        h.cluster.close()
        h.closed, h.owns = True, False

    def do_step(self, h, _, nested):
        runtime = h.replica.program.stages[0].runtime
        step = runtime.step

        def during(*args, **kwargs):
            h.stepping = True
            for op, other, chip in nested or ():
                self.attempt(op, other, chip)
                self.check()
            return step(*args, **kwargs)

        runtime.step = during
        try:
            h.replica.step(_kv_batch(runtime.machine.vlanes))
        finally:
            h.stepping = False
            runtime.step = step

    def do_reset(self, h, *_):
        h.replica.reset_state()
        h.kv[:] = 0

    def do_import(self, h, *_):
        start = self.random.randrange(len(h.kv))
        count = self.random.randint(1, len(h.kv) - start)
        value = np.full((count, *h.kv.shape[1:]), self.random.randint(1, 99), np.float16)
        h.replica.import_state(KEY[0], 0, KEY[1], (start, count), value)
        h.kv[start : start + count] = value

    def do_zero(self, h, *_):
        page = self.random.randrange(PAGES)
        h.replica.zero_pages([page])
        h.kv[page * PAGE : (page + 1) * PAGE] = 0

    def do_copy(self, h, *_):
        src = self.random.randrange(PAGES)
        h.replica.copy_pages([src], [1 - src])
        h.kv[(1 - src) * PAGE : (2 - src) * PAGE] = h.kv[src * PAGE : (src + 1) * PAGE]

    def choose(self, *, inside=False):
        """A random operation. Most act on the recent handles, so that legal ones stay common."""
        chip = self.random.randrange(CHIPS)
        loaded = [h for h in self.handles[-6:] if h.cluster is not None]
        fresh = [h for h in self.handles[-6:] if h.cluster is None]
        ops = [("admit", None, chip)] * 3
        ops += [("load", h, None) for h in fresh for _ in range(4)] + [("load", h, None) for h in loaded]
        ops += [(op, h, None) for h in loaded for op in ("reset", "import", "import", "zero", "copy", "close", "release")]
        ops += [("release", h, None) for h in fresh]
        ops += [("step", h, None) for h in loaded for _ in range(0 if inside else 6)]
        return self.random.choice(ops)

    def migrate(self):
        """Move live KV to another chip as a serving engine does, then free the old one."""
        source = next((h for h in self.handles if h.live), None)
        chip = next((c for c in range(CHIPS) if self.owner(c) is None), None)
        if source is None or chip is None:
            return
        self.attempt("admit", chip=chip)
        target = self.handles[-1]
        self.attempt("load", target)
        value = source.replica.export_state(KEY[0], 0, KEY[1], (0, len(source.kv)))
        target.replica.import_state(KEY[0], 0, KEY[1], (0, len(value)), value)
        target.kv[:] = source.kv
        self.attempt("close", source)
        self.seen["migrate"] += 1

    def run(self, operations):
        try:
            for _ in range(operations):
                if self.random.random() < 0.05:
                    self.migrate()
                else:
                    op, h, chip = self.choose()
                    nested = [self.choose(inside=True) for _ in range(self.random.randrange(3))] if op == "step" else None
                    self.attempt(op, h, chip, nested)
                self.check()
        finally:
            for h in self.handles:
                if h.cluster is not None and not h.closed:
                    with suppress(DeviceFault):
                        h.cluster.close()
        return self.seen


class LifecycleModelTest(unittest.TestCase):
    def test_random_histories_match_the_model(self):
        seen = Counter()
        with tempfile.TemporaryDirectory() as td:
            manifest = _make_kv_bundle(Path(td), num_stages=1, include_run_cycles=True)
            # The bundle names its physical chip, so each chip gets its own copy of the same program.
            manifests = []
            for chip in range(CHIPS):
                data = deepcopy(manifest.data)
                data["stages"][0]["phys_chips"] = [chip]
                manifests.append(DeploymentManifest(manifest.root, data))
            for seed in range(40):
                with self.subTest(seed=seed):
                    seen += History(manifests, seed).run(30)
        # Every rule was exercised in both directions, and also from inside a running step.
        writes = ("step", "reset", "import", "zero", "copy")
        for op in ("admit", "load", "release", "close", *writes):
            outcomes = {(legal, inside) for (name, legal, inside) in (k for k in seen if k != "migrate") if name == op}
            if op in ("release", "close"):
                self.assertIn((False, True), outcomes, op)
                self.assertIn((True, False), outcomes, op)
            else:
                self.assertLessEqual({(True, False), (False, False)}, outcomes, op)
        for op in ("load", "reset", "import", "zero", "copy"):
            self.assertIn((False, True), {k[1:] for k in seen if k[0] == op}, op)
        self.assertGreater(seen["migrate"], 5)

    def test_racing_threads_get_one_owner_and_never_release_a_running_step(self):
        def race(*actions):
            """Start all actions together. Returns, per action, whether it was accepted."""
            barrier, accepted = Barrier(len(actions)), [None] * len(actions)

            def run(index, action):
                barrier.wait()
                try:
                    action()
                except (DeviceFault, ValueError):
                    accepted[index] = False
                else:
                    accepted[index] = True

            threads = [Thread(target=run, args=item) for item in enumerate(actions)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            return accepted

        outcomes = Counter()
        for _ in range(200):
            registry = AllocationRegistry()
            self.assertEqual(race(*[lambda: registry.reserve("mini", [0, 1])] * 6).count(True), 1)
            reservation = registry._active["mini", 0]
            self.assertEqual(race(*[reservation.claim] * 6).count(True), 1)
            reservation.transition("ready")
            started, released = race(lambda: reservation.begin_invocation("step"), reservation.release)
            self.assertNotEqual(started, released)
            self.assertEqual(registry.status("mini", 0), "in-flight" if started else None)
            outcomes[started] += 1
        self.assertEqual(sum(outcomes.values()), 200)


if __name__ == "__main__":
    unittest.main()
