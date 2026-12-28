"""Crash the actual owner at every tested cut. Only parent/clients survive."""

import json
import multiprocessing as mp
from tempfile import TemporaryDirectory

from authority import Allocation, serve
from planner import check

CTX = mp.get_context("spawn")
STEP = (
    "before",
    "prepared",
    "input0",
    "input1",
    "partial",
    "written",
    "transaction",
    "committed",
    "delivered",
)
MOVE = ("moving", "revoked", "copy0", "copy1", "ready", "transaction", "published")


def receive(conn):
    check(conn.poll(20), "reply timeout")
    return conn.recv()


def call(channel, lock, **request):
    reader, writer = CTX.Pipe(duplex=False)
    with lock:
        channel.send((request, writer))
    writer.close()
    try:
        return receive(reader)
    finally:
        reader.close()


def contender(channel, lock, gate, reply, request):
    gate.wait(timeout=20)
    reply.send(call(channel, lock, **request))
    reply.close()


class Harness:
    def __init__(self, root):
        self.root = root
        self.lock = CTX.Lock()
        self.start()

    def start(self, deny=False):
        channel, server = CTX.Pipe()
        p = CTX.Process(target=serve, args=(self.root, server), daemon=True)
        p.start()
        server.close()
        status = receive(channel)
        if deny:
            check(status == "occupied", "second writer")
            p.join(20)
            check(p.exitcode == 0, "contender")
            channel.close()
            return
        check(status == "ready", "recovery")
        self.channel = channel
        self.p = p
        state = self.inspect()
        self.route = dict(term=state["term"], inc=state["inc"])

    def inspect(self):
        d = call(self.channel, self.lock, op="inspect")
        check(d["actual"] == d["state"], "mixed ranks")
        return d

    def send(self, op="step", **args):
        return call(self.channel, self.lock, op=op, **{**self.route, **args})

    def refresh(self):
        d = self.inspect()
        self.route = dict(term=d["term"], inc=d["inc"])
        return d

    def crash(self, op, cut):
        try:
            reply = self.send(op, crash=cut, n=2, delta=5)
        except EOFError:
            check(cut != "delivered", "lost acknowledged result")
        else:
            check(cut == "delivered" and reply[0] == "commit", "unexpected response")
        self.p.join(20)
        check(self.p.exitcode == 86, (cut, self.p.exitcode))
        old = self.route
        self.channel.close()
        self.start()
        check(self.send(**old, n=2, delta=5) == "fenced", "old term admitted")
        return self.inspect()

    def close(self):
        self.channel.send(None)
        self.p.join(20)
        check(self.p.exitcode == 0, "dirty shutdown")
        self.channel.close()


def fault(op, cut):
    with TemporaryDirectory() as root:
        h = Harness(root)
        check(h.send(n=1, delta=2) == ("commit", [2, 3]), "initial")
        if op == "step":
            check(h.send("grow") == "moved", "grow")
            h.refresh()
        d = h.crash(op, cut)
        if op == "grow":
            after = cut == "published"
            check(d["state"] == ([2, 3, 0, 0] if after else [2, 3]) and d["ordinal"] == 1, cut)
            check(h.send(n=1, delta=2) == ("replay", [2, 3]), "lost result on migration")
            if not after:
                check(h.send("grow") == "moved", "retry move")
                h.refresh()
            check(h.send(n=2, delta=5) == ("commit", [7, 9, 6, 7]), "migration recovery")
        elif cut in ("committed", "delivered"):
            check(d["ordinal"] == 2 and d["state"] == [7, 9, 6, 7], cut)
            check(h.send(n=2, delta=5) == ("replay", [7, 9, 6, 7]), cut)
            check(h.inspect()["issued"] == 0, "reissued")
        elif cut == "before":
            check(h.send(n=2, delta=5) == ("commit", [7, 9, 6, 7]), cut)
        else:
            check(d["phase"] == "failed" and d["ordinal"] == 1 and d["state"] == [2, 3, 0, 0], cut)
            check(h.send(n=2, delta=5) == "terminal" and h.inspect()["issued"] == 0, cut)
            check(h.send("reset") == "reset", "reset after fault")
            h.refresh()
            check(h.send(n=1, delta=3) == ("commit", [3, 4]), "fresh session")
        h.close()
        return dict(operation=op, cut=cut, recovered=d)


def race():
    with TemporaryDirectory() as root:
        h = Harness(root)
        h.start(deny=True)
        gate = CTX.Barrier(4)
        jobs = []
        for delta in (3, 3, 5, 5):
            reader, writer = CTX.Pipe(False)
            job = CTX.Process(
                target=contender,
                args=(
                    h.channel,
                    h.lock,
                    gate,
                    writer,
                    dict(op="step", n=1, delta=delta, **h.route),
                ),
            )
            job.start()
            writer.close()
            jobs.append((reader, job, delta))
        outcomes = []
        for reader, job, delta in jobs:
            result = receive(reader)
            job.join(20)
            check(job.exitcode == 0, "client")
            reader.close()
            if isinstance(result, tuple):
                check(result[1] == [delta, delta + 1], "wrong reply")
                result = result[0]
            outcomes.append(result)
        check(sorted(outcomes) == ["commit", "conflict", "conflict", "replay"], outcomes)
        d = h.inspect()
        check(d["issued"] == 1 and d["ordinal"] == 1, "double issue")
        check(h.send("grow", capacity=5) == "capacity", "overcommit")
        check(h.inspect() == d, "mutation on refusal")
        old = h.route
        check(h.send("grow") == "moved", "move")
        h.refresh()
        check(h.send(**old, n=2, delta=2) == "fenced", "old owner")
        check(h.send(n=3, delta=2) == "gap", "gap")
        check(h.send(n=True, delta=2) == "invalid", "bool")
        x = d["delta"]
        check(h.send(n=2, delta=2) == ("commit", [x + 2, x + 4, 3, 4]), "step 2")
        check(h.send(n=1, delta=x) == "stale", "stale")
        check(h.send("reset") == "reset", "reset")
        h.refresh()
        check(h.send(inc=old["inc"], n=1, delta=x) == "fenced", "recycled sequence")
        check(h.send(n=1, delta=0) == ("commit", [0, 1]), "reset state")
        h.close()
        return sorted(outcomes)


def delayed_write():
    # Private ISS instance outside the serving database. A watchdog limit
    # can leave real writes pending, even after software revocation.
    a = Allocation([2, 3, 0, 0])
    a.armed = 1
    a.device.restart()
    for rank in range(2):
        for i in range(2):
            a.write(rank, 1, i, 5 + rank + i)
    a.busy = True
    stop = a.device.run(max_cycles=42)
    check(stop["reason"] == "limit", "no pending writes")
    partial = a.read()
    check(partial == [7, 9, 0, 0], "wrong partial state")
    try:
        a.revoke()
    except ValueError as err:
        check(str(err) == "undrained device", "wrong fence failure")
    else:
        raise ValueError("released in-flight memory")
    # Resume only the previously submitted work while still quarantined.
    check(a.device.run(max_cycles=1000)["reason"] == "done", "drain")
    a.busy = False
    a.revoke()
    for token in (0, 1, True, False):
        try:
            a.step(token, 99, None)
        except ValueError as err:
            check(str(err) == "final dispatch fence", err)
        else:
            raise ValueError("revoked dispatch")
    final = a.read()
    check(final == [7, 9, 6, 7], "late write absent")
    return dict(cycle=stop["cycle"], before_drain=partial, after_drain=final)


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                delayed=delayed_write(),
                race=race(),
                faults=[
                    fault(op, cut) for op, cuts in (("step", STEP), ("grow", MOVE)) for cut in cuts
                ],
            ),
            indent=2,
            sort_keys=True,
        )
    )
