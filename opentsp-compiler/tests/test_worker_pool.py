import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from worker_pool import available_jobs, available_memory, worker_pool

SCRIPT = """
import json, os, subprocess, sys
from worker_pool import worker_pool

def work(_):
    child = subprocess.Popen(["sleep", "120"])
    rec = {
        "worker": os.getpid(),
        "child": child.pid,
        "graph_jobs": os.environ["TSPC_GRAPH_JOBS"],
        "threads": os.environ["TSPC_THREADS"],
    }
    os.write(1, (json.dumps(rec) + "\\n").encode("ascii"))
    child.wait()

if __name__ == "__main__":
    with worker_pool(2, sys.argv[1]) as pool:
        list(pool.map(work, range(2)))
"""


def _running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


_RT_WARNING_RE = re.compile(
    r"^.+resource_tracker\.py:\d+: UserWarning: resource_tracker: "
    r"There appear to be (\d+) leaked semaphore objects to clean up at shutdown"
    r"(?:: \{([^}]*)\})?$"
)
_RT_SOURCE_ECHO_RE = re.compile(r"^\s*warnings\.warn\(.*$")


def _owned_mp_semaphores(pids):
    found = set()
    for pid in pids:
        try:
            text = Path(f"/proc/{pid}/maps").read_text(errors="replace")
        except OSError:
            continue
        found.update(re.findall(r"/dev/shm/(sem\.mp-[A-Za-z0-9_]+)", text))
    return found


def _assert_only_resource_tracker_warning(test, stderr_text, owned_sems):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    test.assertTrue(lines, "expected resource_tracker cleanup notice, got empty stderr")
    match = _RT_WARNING_RE.match(lines[0])
    test.assertIsNotNone(match, f"unexpected parent stderr line: {stderr_text!r}")
    for extra in lines[1:]:
        test.assertIsNotNone(_RT_SOURCE_ECHO_RE.match(extra), f"unexpected parent stderr line: {stderr_text!r}")
    reported_count = int(match.group(1))
    test.assertGreater(reported_count, 0)
    if owned_sems:
        test.assertEqual(reported_count, len(owned_sems), f"reported={reported_count} owned={sorted(owned_sems)}")
    if match.group(2) is not None:
        reported_names = set()
        for item in match.group(2).split(","):
            token = item.strip().strip("'\"").lstrip("/")
            if token:
                reported_names.add("sem." + token)
        if owned_sems:
            test.assertEqual(reported_names, owned_sems)
        for name in reported_names:
            test.assertFalse((Path("/dev/shm") / name).exists(), f"semaphore not unlinked: {name}")


class WorkerPoolTest(unittest.TestCase):
    def test_killed_parent_leaves_no_workers_or_compilers(self):
        for context in ("spawn", "fork"):
            with self.subTest(context):
                script = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pool_parent.py"
                script.write_text(SCRIPT)
                env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")])}
                parent = subprocess.Popen(
                    [sys.executable, str(script), context],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="strict",
                    env=env,
                )
                pids = []
                owned_sems = set()
                try:
                    for _ in range(available_jobs(2)):
                        line = parent.stdout.readline()
                        self.assertTrue(line.endswith("\n"), repr(line))
                        rec = json.loads(line)
                        worker, child = rec["worker"], rec["child"]
                        self.assertIsInstance(worker, int)
                        self.assertIsInstance(child, int)
                        self.assertGreater(worker, 0)
                        self.assertGreater(child, 0)
                        self.assertEqual((rec["graph_jobs"], rec["threads"]), ("1", "1"))
                        pids += [worker, child]
                    self.assertTrue(all(map(_running, pids)))
                    owned_sems = _owned_mp_semaphores([parent.pid, *pids])
                    parent.send_signal(signal.SIGKILL)
                    parent.wait(timeout=10)
                    deadline = time.monotonic() + 10
                    while any(map(_running, pids)) and time.monotonic() < deadline:
                        time.sleep(0.05)
                    self.assertEqual([p for p in pids if _running(p)], [])
                    _, parent_stderr = parent.communicate(timeout=10)
                    self.assertNotIn("\x00", parent_stderr)
                    if os.name == "posix":
                        if context == "fork":
                            self.assertEqual(parent_stderr, "")
                        else:
                            # Under spawn, SIGKILL bypasses pool shutdown, so multiprocessing's
                            # resource_tracker unlinks the pool semaphores and logs only its notice
                            # to the killed parent's stderr rather than leaking /dev/shm entries.
                            _assert_only_resource_tracker_warning(self, parent_stderr, owned_sems)
                        still_present = sorted(s for s in owned_sems if (Path("/dev/shm") / s).exists())
                        self.assertEqual(still_present, [])
                finally:
                    parent.kill()
                    parent.wait(timeout=10)
                    for pid in filter(_running, pids):
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    if parent.stdout is not None and not parent.stdout.closed:
                        parent.stdout.close()
                    if parent.stderr is not None and not parent.stderr.closed:
                        parent.stderr.close()

    def test_pool_is_capped_at_the_available_cpus(self):
        cpus = len(os.sched_getaffinity(0))
        self.assertEqual([available_jobs(n) for n in (0, 1, cpus, cpus + 99)], [1, 1, cpus, cpus])
        with worker_pool(cpus + 99) as pool:
            self.assertEqual(pool._max_workers, cpus)
            self.assertEqual(list(pool.map(abs, [-1, 2])), [1, 2])

    def test_pool_is_capped_at_the_available_memory(self):
        cpus = len(os.sched_getaffinity(0))
        with mock.patch("worker_pool.available_memory", return_value=10 << 30):
            self.assertEqual([available_jobs(cpus, n << 30) for n in (1, 5, 6, 99)],
                             [min(cpus, 10), min(cpus, 2), 1, 1])
        total = int(Path("/proc/meminfo").read_text().split()[1]) * 1024
        self.assertTrue(0 < available_memory() <= total)


if __name__ == "__main__":
    unittest.main()
