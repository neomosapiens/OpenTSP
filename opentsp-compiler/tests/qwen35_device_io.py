"""Witness host-visible words on the synchronous public ISS worker."""

from collections import Counter
from hashlib import sha256
from struct import pack


def require(condition, message):
    if not condition:
        raise ValueError(message)


class DeviceIO:
    """Observe all host reads and writes between model load and worker shutdown."""

    def __init__(self, runtime):
        self.device = runtime.sys
        self.width = runtime.machine.vlanes
        self.returns = Counter((c, s, h.addr) for c, h in runtime.results for s in h.slices)
        require(
            sum(self.returns.values()) == 4 and len(runtime.results) == 1,
            "expected one f32 decision vector",
        )
        writes = Counter()
        for c, view in enumerate(runtime.views):
            writes.update((c, s, h.addr) for _, h in view.args if h is not None for s in h.slices)
            writes.update((c, h.slices[0], h.addr) for _, h in view.runtime)
            writes.update((c, h.slices[0], h.addr) for *_, h in view.gmaps)
            writes.update({(c, p["slice"], p["addr"]) for p in runtime.patches[c]})
        self.pending_zeroes = 0
        self.writes = writes
        self.phase = "idle"

    def __getattr__(self, name):
        if name not in (
            "cycles",
            "chips",
            "observe_link_receives",
            "drain_link_receives",
            "activity_issued",
            "close",
        ):
            raise AttributeError(name)
        return getattr(self.device, name)

    def begin(self, position):
        require(self.phase == "idle", "overlapping step")
        self.phase = "reset" if position == 0 else "before"
        self.page_zeroes, self.pending_zeroes = self.pending_zeroes, 0
        self.cleared = 0
        self.reads = Counter()
        self.sent = Counter()
        self.addresses = sha256()

    def restart(self):
        require(self.phase in ("reset", "before"), "unexpected restart")
        self.phase = "inputs"
        self.device.restart()

    def run(self, **kw):
        require(
            self.phase == "inputs" and self.sent == self.writes, "undeclared or missing host input"
        )
        self.phase = "outputs"
        return self.device.run(**kw)

    def write_words(self, chip, sl, addr, data):
        if self.phase == "idle":
            require(data == bytes(len(data)), "nonzero host page initialization")
            self.pending_zeroes += len(data)
        elif self.phase == "reset":
            require(data == bytes(len(data)), "nonzero host state initialization")
            self.cleared += len(data)
        else:
            key = (chip, sl, addr)
            require(
                self.phase == "inputs"
                and len(data) == self.width
                and self.sent[key] < self.writes[key],
                "undeclared host write",
            )
            self.sent[key] += 1
            self.addresses.update(pack("<BIII", 0, *key))
        self.device.write_words(chip, sl, addr, data)

    def read_words(self, chip, sl, addr, count):
        key = (chip, sl, addr)
        require(
            self.phase == "outputs" and count == 1 and self.reads[key] < self.returns[key],
            "host read outside the greedy result",
        )
        self.reads[key] += 1
        self.addresses.update(pack("<BIII", 1, *key))
        return self.device.read_words(chip, sl, addr, count)

    def finish(self):
        require(
            self.phase == "outputs" and self.reads == self.returns, "missing result observation"
        )
        self.phase = "idle"
        return dict(
            word_bytes=self.width,
            decision_words=sum(self.reads.values()),
            input_words=sum(self.sent.values()),
            zeroed_bytes=self.cleared,
            page_zeroes=self.page_zeroes,
            address_sha256=self.addresses.hexdigest(),
        )


def verify_io(steps):
    addresses = set()
    cleared = set()
    for step in steps:
        io = step.get("host_io")
        require(isinstance(io, dict), "missing worker visibility observation")
        require(
            io["word_bytes"] == 320
            and io["decision_words"] == 4
            and type(io["input_words"]) is int
            and io["input_words"] > 0,
            "wrong result or input visibility",
        )
        require(
            type(io["zeroed_bytes"]) is int
            and io["zeroed_bytes"] >= 0
            and (io["zeroed_bytes"] > 0) == (step["position"] == 0),
            "unexpected state reset",
        )
        if step["position"] == 0:
            cleared.add(io["zeroed_bytes"])
        addresses.add((io["input_words"], io["address_sha256"]))
    require(len(addresses) == len(cleared) == 1, "inconsistent worker visibility")
