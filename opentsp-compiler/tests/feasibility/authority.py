"""Single-host, fail-stop experiment. Only the locked owner may construct a device."""

import fcntl
import json
import os
import sqlite3
from pathlib import Path

import numpy as np

from planner import check, instruction

WIDTH = 16
SHARDS = 2


def cut(where, requested):
    if where == requested:
        # No finally blocks, no SQLite cleanup, no Python object finalizers.
        os._exit(86)


class Allocation:
    """Two private ISS ranks, one or two resident rows per rank."""

    def __init__(self, state, crash=None):
        from tspc import iss

        self.rows = len(state) // SHARDS
        self.q = 0 if self.rows == 1 else 2
        self.device = iss.load_binding().System("mini", SHARDS)
        body = ".arch opentsp-tsa\n.profile mini\n.section text\n"
        for i in range(self.rows):
            body += instruction(24 + 36 * i, "add", (self.q, i), (1, i), (self.q, i))
        elf = iss.assemble(body, os.environ["OTS_ASM"])
        for rank in range(SHARDS):
            self.device.load_object(rank, elf)
            for i in range(self.rows):
                self.write(rank, self.q, i, state[i * SHARDS + rank])
            cut(f"copy{rank}", crash)
        check(self.read() == state, "snapshot mismatch")
        self.busy = False
        self.armed = False

    def write(self, rank, q, i, value):
        from tspc import iss

        for k, plane in enumerate(iss.planes(np.full(WIDTH, value, np.float32))):
            self.device.write_words(rank, 4 * q + k, i, plane)

    def read(self):
        from tspc import iss

        values = []
        for i in range(self.rows):
            for rank in range(SHARDS):
                row = iss.from_planes(
                    [self.device.read_words(rank, 4 * self.q + k, i, 1) for k in range(4)],
                    np.float32,
                )
                check(np.isfinite(row).all() and np.all(row == row[0]), "partial or invalid state")
                values.append(float(row[0]))
        return values

    def step(self, term, delta, crash):
        check(
            type(term) is int and term > 0 and self.armed == term and not self.busy,
            "final dispatch fence",
        )
        self.busy = True
        self.device.restart()
        for rank in range(SHARDS):
            for i in range(self.rows):
                self.write(rank, 1, i, delta + rank + i)
            cut(f"input{rank}", crash)
        # Stop after the first state write but before the second row.
        if crash == "partial":
            check(self.rows == 2, "two rows required")
            before = self.read()
            result = self.device.run(max_cycles=42)
            check(result["reason"] == "limit", "missing partial stop")
            observed = self.read()
            check(
                observed == [before[0] + delta, before[1] + delta + 1, *before[2:]],
                "cut did not separate real writes",
            )
            cut("partial", crash)
        result = self.device.run(max_cycles=1000)
        check(result["reason"] == "done", "driver did not drain")
        check(all(self.device.cycles(c) > 0 for c in range(SHARDS)), "missing worker")
        self.busy = False
        cut("written", crash)
        return self.read()

    def revoke(self):
        self.armed = False
        check(not self.busy, "undrained device")


class Owner:
    def __init__(self, db):
        self.db = db
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS seq (id INTEGER PRIMARY KEY, record TEXT NOT NULL)")
        row = db.execute("SELECT record FROM seq WHERE id=1").fetchone()
        self.data = (
            json.loads(row[0])
            if row
            else dict(
                term=0, inc=1, ordinal=0, phase="idle", state=[0.0, 0.0], delta=None, result=None
            )
        )
        d = self.data
        # The previous private ISS address space died before the lock was
        # released. Never perform this recovery for an external device.
        d["term"] += 1
        if d["phase"] == "prepared":
            d["phase"] = "failed"
        elif d["phase"] == "moving":
            d["phase"] = "idle"  # no serving writes during a handoff
        self.save()
        self.active = Allocation(d["state"])
        self.active.armed = d["term"] if d["phase"] == "idle" else False
        self.issued = 0

    def save(self, crash=None):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO seq VALUES(1,?)", (json.dumps(self.data, allow_nan=False),)
            )
            cut("transaction", crash)

    def handle(self, op, *, term=None, inc=None, n=None, delta=None, crash=None, capacity=6):
        d = self.data
        if op == "inspect":
            return dict(d, issued=self.issued, actual=self.active.read())
        if type(term) is not int or term != d["term"] or type(inc) is not int or inc != d["inc"]:
            return "fenced"
        if op == "reset":
            self.active.revoke()
            d.update(
                term=term + 1,
                inc=inc + 1,
                ordinal=0,
                phase="idle",
                state=[0.0, 0.0],
                delta=None,
                result=None,
            )
            self.save()
            self.active = Allocation(d["state"])
            self.active.armed = d["term"]
            return "reset"
        if d["phase"] != "idle":
            return "terminal"
        if op == "grow":
            if len(d["state"]) != 2 or type(capacity) is not int or capacity < 2 + 4:
                return "capacity"
            d["phase"] = "moving"
            self.save()
            cut("moving", crash)
            old = self.active
            old.revoke()
            cut("revoked", crash)
            check(old.read() == d["state"], "dirty state")
            expanded = d["state"] + [0.0, 0.0]
            dest = Allocation(expanded, crash)
            cut("ready", crash)
            d.update(state=expanded, term=term + 1, phase="idle")
            self.save(crash)
            cut("published", crash)
            self.active = dest
            self.active.armed = d["term"]
            # A buffered call carrying the old term reaches the final
            # boundary after the new route is published.
            for device in (old, dest):
                try:
                    device.step(term, 99, None)
                except ValueError as exc:
                    check(str(exc) == "final dispatch fence", "wrong rejection")
                else:
                    raise ValueError("stale writer issued")
            check(dest.read() == expanded, "late write")
            return "moved"
        if (
            op != "step"
            or type(n) is not int
            or n < 1
            or type(delta) is not int
            or abs(delta) > 1000
        ):
            return "invalid"
        if n == d["ordinal"]:
            return ("replay", d["result"]) if delta == d["delta"] else "conflict"
        if n < d["ordinal"]:
            return "stale"
        if n != d["ordinal"] + 1:
            return "gap"
        cut("before", crash)
        d["phase"] = "prepared"
        d["pending"] = [n, delta]
        self.save()
        cut("prepared", crash)
        self.issued += 1
        state = self.active.step(term, delta, crash)
        del d["pending"]
        d.update(phase="idle", state=state, result=state, ordinal=n, delta=delta)
        self.save(crash)
        cut("committed", crash)
        return ("commit", state)


def serve(directory, pipe):
    with open(Path(directory) / "owner.lock", "a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pipe.send("occupied")
            return
        owner = Owner(sqlite3.connect(Path(directory) / "state.db"))
        pipe.send("ready")
        while True:
            request = pipe.recv()
            if request is None:
                break
            # Reply endpoints allow independent clients to queue operations.
            args, reply = request
            reply.send(owner.handle(**args))
            reply.close()
            cut("delivered", args.get("crash"))
        owner.active.revoke()
        owner.db.close()
