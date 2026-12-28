"""Process pools whose workers never outlive the process that started them.

A ProcessPoolExecutor worker waits on a queue whose write end every worker also holds, so it
never sees the end of the queue when its parent is killed, for example by a test timeout. It
would stay behind as an orphan, along with any compiler it is running.
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import threading


def available_jobs(requested, memory=0):
    """At most one worker per CPU this process may use, and per `memory` bytes that are available."""
    jobs = min(int(requested), len(os.sched_getaffinity(0)))
    if memory:
        jobs = min(jobs, available_memory() // memory)
    return max(1, jobs)


def available_memory():
    """The bytes that new processes can use without swapping."""
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(fields["MemAvailable"].split()[0]) * 1024


def _descendants(pid):
    found = []
    for path in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            children = [int(child) for child in path.read_text().split()]
        except OSError:
            continue
        for child in children:
            found += [*_descendants(child), child]
    return found


def _exit_with_parent(sentinel):
    wait([sentinel])
    for pid in _descendants(os.getpid()):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    os._exit(1)


def _start_worker(initializer, initargs):
    parent = multiprocessing.parent_process()
    threading.Thread(target=_exit_with_parent, args=(parent.sentinel,), daemon=True).start()
    # The pool already uses the CPUs, so each worker's compilers run one at a time, single threaded.
    os.environ["TSPC_GRAPH_JOBS"] = os.environ["TSPC_THREADS"] = "1"
    if initializer is not None:
        initializer(*initargs)


def worker_pool(jobs, context="spawn", *, memory=0, initializer=None, initargs=()):
    return ProcessPoolExecutor(
        max_workers=available_jobs(jobs, memory),
        mp_context=multiprocessing.get_context(context),
        initializer=_start_worker,
        initargs=(initializer, initargs),
    )
