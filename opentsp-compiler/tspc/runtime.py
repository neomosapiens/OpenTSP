"""The generic tspc runtime: one compiled step function (any model, any number of chips) on OpenTSP's ISS.

`Runtime(manifest, residents, ots_asm)` assembles every chip's program of a `tspc-sched --system` manifest, builds
a lock-step `System` of that many chips, and writes each chip's residents: its weight blocks (install layout), the
vectors and constants it preloads, its maps, its share of the KV pools (zeros or given contents) and its paged
text. `step(args, slot)` then runs one step of the function: it writes the vector arguments into the chips that use
them and each chip's runtime slot maps, runs the system to completion and returns the function's results, in order,
from the chips that hold them. The pools stay in SRAM from step to step (`restart` keeps SRAM).

Nothing here knows the model: what goes where is the manifest's.
"""
import json
import os
import struct

import numpy as np

from tspc import iss, machine
from tspc import tile_ref as T
from tspc.faults import DeviceFault
from tspc.driver import validate_device, validate_cycle_limit, run_cycles
from tspc.sched_cpp import Scheduler as ChipView
from tspc.sched_cpp import _home

DT = {"f32": np.float32, "f16": np.float16, "e4m3": np.uint8, "i8": np.int8, "i32": np.int32}


def install_image(W, rows, cols):
    """A block of rows x cols (<= 160 x 320) in install layout: {slice index in its group: [plane words of
    word offsets 0, 1, ...]} (row 8j + i is word j of slices 2i (low bytes) and 2i + 1 (high bytes))."""
    out = {}
    lws = (rows + 7) // 8
    for kk in range(16):
        out[kk] = [bytes(T.VL)] * lws
    for r in range(rows):
        j, i = divmod(r, 8)
        row = np.zeros(T.VL, np.float16)
        row[:cols] = W[r]
        lo, hi = iss.planes(row)
        out[2 * i][j], out[2 * i + 1][j] = lo, hi
    return out





def install_image_bytes(W, rows, cols):
    """A block of rows x cols (<= mxm.rows x vlanes) e4m3 bytes in install layout:
    row 16*j + i is word j of slice i in the 16-slice group."""
    out = {}
    lws = (rows + 15) // 16
    for kk in range(16):
        out[kk] = [bytes(T.VL)] * lws
    W8 = np.asarray(W, np.uint8)
    for r in range(rows):
        j, i = divmod(r, 16)
        row = np.zeros(T.VL, np.uint8)
        row[:cols] = W8[r]
        out[i][j] = row.tobytes()
    return out


# Backward-compatible public helper for existing FP8 packing users.
install_image_fp8 = install_image_bytes


def assemble_objects(manifest, ots_asm):
    objects = []
    for chip in manifest["chip"]:
        with open(chip["ots"]) as source:
            objects.append(iss.assemble(source.read(), ots_asm))
    return objects


class RunStopped(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(f"tspc runtime: the run stopped: {result}")


class Runtime:
    def __init__(self, manifest, residents, ots_asm, profile=None, *, objects=None, device=None, machine_config=None,
                 load_hook=None, **system_options):
        if isinstance(manifest, (str, os.PathLike)):
            from pathlib import Path

            path = Path(manifest)
            with path.open() as f:
                manifest = json.load(f)
            for chip in manifest["chip"]:
                ots = Path(chip["ots"])
                if not ots.is_absolute() and not ots.is_file():
                    chip["ots"] = str(path.parent / ots)
        m = manifest
        self.m, self.K = m, m["chips"]
        self.machine = (machine.activate(machine_config) if machine_config is not None
                        else machine.use(m.get("machine", {}).get("profile", profile or "ref")))
        profile = self.machine.asm_name
        self.views = [ChipView.view(c) for c in m["chip"]]
        self.state_layout = m.get("state_layout")
        if self.state_layout:
            for t in self.state_layout.get("tensors", []):
                for p in t.get("placements", []):
                    if p.get("storage") == "kv_pool" and 0 <= int(p["chip"]) < len(self.views):
                        self.views[int(p["chip"])].slot_spans[p["sym"]] = (int(p["slot_start"]), int(p["slot_count"]))
        self.results = [(r["chip"], _home(r["home"])) for r in m["results"]]
        self.sys = device if device is not None else iss.create_system(profile, self.K, **system_options)
        try:
            validate_device(self.sys)
            if objects is None:
                objects = assemble_objects(m, ots_asm)
            for c, elf in enumerate(objects):
                self.sys.load_object(c, elf)
                if load_hook is not None:
                    load_hook(f"load_chip{c}")
            self.started = False
            for c, v in enumerate(self.views):
                self._preload(c, v, residents)
            # paged attention: the reads at a runtime row are patch sites in the text words; per step the host writes
            # base + row into their address field (the low 16 bits of the read's first unit)
            self.patches, self.text = [], []
            for c, cm in enumerate(m["chip"]):
                ps = cm.get("patches", [])
                self.patches.append(ps)
                need = {(p["slice"], p["addr"]) for p in ps}
                words = {}
                for sl, addr, data in self.views[c].paged()[1]:     # an ifetchm block is two consecutive words
                    for i in range(len(data) // T.VL):
                        if (sl, addr + i) in need:
                            words[(sl, addr + i)] = bytearray(data[i * T.VL:(i + 1) * T.VL])
                self.text.append(words)
            self.patched = sum(len(p) for p in self.patches)
        except BaseException:
            if device is None and self.sys is not None:
                close = getattr(self.sys, "close", None)
                if close is not None:
                    try:
                        close()
                    except Exception:
                        pass
            self.sys = None
            raise

    def close(self):
        sys_obj, self.sys = getattr(self, "sys", None), None
        if sys_obj is not None:
            close = getattr(sys_obj, "close", None)
            if close is not None:
                close()

    # ---- SRAM
    def write_vec(self, c, h, v, *, writer=None):
        if writer is None:
            writer = self.sys.write_words
        for s, w in zip(h.slices, iss.planes(np.asarray(v, DT[h.dtype]))):
            writer(c, s, h.addr, w)

    def read_vec(self, c, h, dtype=None):
        dt = DT[dtype or h.dtype]
        return iss.from_planes([self.sys.read_words(c, s, h.addr, 1) for s in h.slices], dt)

    def _preload(self, c, v, res):
        w = self.sys.write_words
        for kind, key, h, payload in v.prog.preload:
            if kind == "const":
                self.write_vec(c, h, payload)
            elif kind == "bytes":
                for k, data in enumerate(payload):
                    w(c, h.slices[k], h.addr, data)
            elif kind == "vec":
                sym, row, col, lanes, dt = key
                tab = res[sym] if res[sym].ndim == 2 else res[sym][None]
                self.write_vec(c, h, T.vec(tab[row, col:col + lanes], dt))
            elif kind == "block":
                sym, row, rows, col, cols, *rest = key
                bdt = rest[0] if rest else "f16"
                g, base = h
                fn = install_image_bytes if bdt in ("e4m3", "i8") else install_image
                for kk, words in fn(res[sym][row:row + rows, col:col + cols], rows, cols).items():
                    w(c, g[kk], base, b"".join(words))
        for sym, P in v.pools.items():
            self.write_pool(c, P, res[sym])
        for sym, P in v.spools.items():
            self.write_spool(c, P, res[sym])
        for sl, addr, data in v.paged()[1]:
            w(c, sl, addr, data)

    def write_pool(self, c, P, tab):
        """A pool's contents in both of its layouts (value layout: one row per word of a slice pair; install layout
        for matvecs)."""
        machine.activate(self.machine)
        for k, (pair, base, _) in P["v"].items():
            cols = min(T.VL, P["cols"] - T.VL * k)
            for r in range(P["rows"]):
                self.write_vec(c, iss_home(pair, base + r), T.vec(tab[r, T.VL * k:T.VL * k + cols], "f16"))
        for k, (g, bases, sink, _) in P["k"].items():
            cols = min(T.VL, P["cols"] - T.VL * k)
            for b0, base in bases.items():
                rows = min(self.machine.f16_rows, P["rows"] - b0)
                for kk, words in install_image(tab[b0:b0 + rows, T.VL * k:T.VL * k + cols], rows, cols).items():
                    self.sys.write_words(c, g[kk], base, b"".join(words))

    def read_pool(self, c, P):
        """A pool as a [rows, cols] f16 array, from its value layout (or its install layout when it has none)."""
        machine.activate(self.machine)
        out = np.zeros((P["rows"], P["cols"]), np.float16)
        for k, (pair, base, _) in P["v"].items():
            cols = min(T.VL, P["cols"] - T.VL * k)
            for r in range(P["rows"]):
                out[r, T.VL * k:T.VL * k + cols] = self.read_vec(c, iss_home(pair, base + r))[:cols]
        if not P["v"]:
            for k, (g, bases, sink, _) in P["k"].items():
                cols = min(T.VL, P["cols"] - T.VL * k)
                for b0, base in bases.items():
                    for r in range(min(self.machine.f16_rows, P["rows"] - b0)):
                        j, i = divmod(r, 8)
                        lo = self.sys.read_words(c, g[2 * i], base + j, 1)
                        hi = self.sys.read_words(c, g[2 * i + 1], base + j, 1)
                        out[b0 + r, T.VL * k:T.VL * k + cols] = iss.from_planes([lo, hi], np.float16)[:cols]
        return out

    # state pools: row slot * stride + j in quad j % nq at base[j % nq] + slot * (stride / nq) + j / nq
    def _spool_home(self, P, row):
        slot, j = divmod(row, P["stride"])
        q = j % P["nq"]
        return Home_(P["quads"][q], P["bases"][q] + slot * (P["stride"] // P["nq"]) + j // P["nq"], P["dtype"])

    def write_spool(self, c, P, tab):
        """A state pool's contents ([S * stride, lanes] rows, the lowering's order)."""
        machine.activate(self.machine)
        for r in range(P["rows"]):
            self.write_vec(c, self._spool_home(P, r), T.vec(tab[r], P["dtype"]))

    def read_spool(self, c, P):
        out = np.zeros((P["rows"], P["cols"]), DT[P["dtype"]])
        for r in range(P["rows"]):
            out[r] = self.read_vec(c, self._spool_home(P, r))[:P["cols"]]
        return out

    def write_spool_slot(self, c, P, slot, tab):
        """Write one slot's rows ([stride, cols]) into a state pool on chip c."""
        machine.activate(self.machine)
        base_row = int(slot) * P["stride"]
        for j in range(P["stride"]):
            self.write_vec(c, self._spool_home(P, base_row + j), T.vec(tab[j], P["dtype"]))

    def read_spool_slot(self, c, P, slot):
        """Read one slot's rows ([stride, cols]) from a state pool on chip c."""
        base_row = int(slot) * P["stride"]
        out = np.zeros((P["stride"], P["cols"]), DT[P["dtype"]])
        for j in range(P["stride"]):
            out[j] = self.read_vec(c, self._spool_home(P, base_row + j))[:P["cols"]]
        return out

    def pools(self):
        """{sym: [rows, cols] f16} of every chip's pools, as they stand."""
        out = {sym: self.read_pool(c, P) for c, v in enumerate(self.views) for sym, P in v.pools.items()}
        out.update({sym: self.read_spool(c, P) for c, v in enumerate(self.views) for sym, P in v.spools.items()})
        return out

    # ---- a step
    def step(self, args, slot, max_cycles=None, *, step_hook=None):
        """Run once and return (results, cycles).

        `args` contains the compiled vector and scalar arguments. `slot` gives one entry per wave row, with None
        suppressing that row's KV writes. Legacy manifests also use the entries as the destination addresses.
        """
        if max_cycles is None:
            # Instruction paging can make a valid static program longer than
            # the legacy 50M-cycle default. Keep a finite watchdog with room
            # for retirement, derived from the admitted schedule/calibration.
            table = self.m.get('timing_table', {})
            ends = [table.get('schedule_end'), table.get('run_cycles')]
            ends.extend(chip.get('last') for chip in self.m.get('chip', []))
            max_cycles = max([50_000_000]+[2*validate_cycle_limit(end)+1024
                for end in ends if end is not None])
        validate_cycle_limit(max_cycles)
        machine.activate(self.machine)
        wrote = False

        def write(c, sl, addr, data):
            nonlocal wrote
            self.sys.write_words(c, sl, addr, data)
            wrote = True

        try:
            if self.started:
                self.sys.restart()
            self.started = True
            for c, v in enumerate(self.views):
                touched = set()
                for p in self.patches[c]:
                    unit = (p["unit"] & ~0xFFFF) | ((p["base"] + p.get("scale", 1) * int(args[p["arg"]])) & 0xFFFF)
                    key = (p["slice"], p["addr"])
                    struct.pack_into("<I", self.text[c][key], p["byte"], unit)
                    touched.add(key)
                for sl, addr in touched:
                    write(c, sl, addr, bytes(self.text[c][(sl, addr)]))
                for i, h in v.args:
                    if h is not None:
                        self.write_vec(c, h, args[i], writer=write)
                for sl, addr, data in v.map_words(slot, args=args):
                    write(c, sl, addr, data)
                if hasattr(v, "gmap_words"):
                    for sl, addr, data in v.gmap_words(args):
                        write(c, sl, addr, data)
                if step_hook is not None:
                    step_hook(f"input{c}")
            expected = self.m.get("expected_receives")
            if expected is not None:
                self.link_receipt = None
                self.sys.observe_link_receives()
            r = self.sys.run(max_cycles=max_cycles)
            if r.get("reason") != "done":
                if step_hook is not None:
                    step_hook("partial")
                raise RunStopped(r)
            wrote = True
            if expected is not None:
                from tspc.contracts import digest
                observed = sorted((c, t, p) for c in range(self.K)
                                  for t, p in self.sys.drain_link_receives(c))
                if observed != sorted(map(tuple, expected)):
                    raise RuntimeError("incomplete or unexpected inter-chip receive trace")
                self.link_receipt = {"receive_sha256": digest(observed), "receive_count": len(observed)}
            cycles = run_cycles(self.sys, self.K)
            results = [self.read_vec(c, h) for c, h in self.results]
            if step_hook is not None:
                step_hook("written")
            return results, cycles
        except DeviceFault as fault:
            if wrote and fault.pre_side_effect:
                raise fault.after_side_effects(scope="replica") from fault
            raise


class DpRuntime:
    """Data-parallel runtime orchestrating `dp_replicas` independent `Runtime` instances."""

    def __init__(self, manifest, residents_per_replica, ots_asm, dp_replicas=1, profile=None, **system_options):
        if isinstance(residents_per_replica, (list, tuple)):
            res_list = list(residents_per_replica)
        elif isinstance(residents_per_replica, dict) and dp_replicas > 1 and residents_per_replica and all(
            isinstance(k, int) for k in residents_per_replica
        ):
            res_list = [residents_per_replica[d] for d in range(dp_replicas)]
        else:
            res_list = [residents_per_replica for _ in range(dp_replicas)]
        if len(res_list) != dp_replicas:
            raise ValueError(f"DpRuntime: expected {dp_replicas} resident sets, got {len(res_list)}")
        self.dp_replicas = int(dp_replicas)
        self.runtimes = []
        try:
            for d in range(self.dp_replicas):
                self.runtimes.append(
                    Runtime(manifest, res_list[d], ots_asm, profile=profile, **system_options)
                )
        except BaseException:
            for rt in reversed(self.runtimes):
                try:
                    rt.close()
                except Exception:
                    pass
            self.runtimes.clear()
            raise
        self.m = self.runtimes[0].m
        self.K_per_replica = self.runtimes[0].K
        self.K = self.dp_replicas * self.K_per_replica
        self.machine = self.runtimes[0].machine
        self.state_layout = self.runtimes[0].state_layout

    def close(self):
        runtimes, self.runtimes = getattr(self, "runtimes", []), []
        first_error = None
        for rt in reversed(runtimes):
            try:
                rt.close()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def pools(self, replica=None):
        if replica is not None:
            return self.runtimes[int(replica)].pools()
        return [rt.pools() for rt in self.runtimes]

    def step_replica(self, replica, args, slot, max_cycles=None):
        return self.runtimes[int(replica)].step(args, slot, max_cycles=max_cycles)

    def step(self, args_per_replica, slots_per_replica, max_cycles=None):
        if len(args_per_replica) != self.dp_replicas or len(slots_per_replica) != self.dp_replicas:
            raise ValueError("DpRuntime.step expects one entry per replica")
        outs, cycles = [], []
        for d, (a, sl) in enumerate(zip(args_per_replica, slots_per_replica)):
            if a is None:
                outs.append(None)
                cycles.append(0)
            else:
                res, cyc = self.runtimes[d].step(a, sl, max_cycles=max_cycles)
                outs.append(res)
                cycles.append(cyc)
        return outs, cycles


def Home_(slices, addr, dtype):
    from tspc.sched import Home
    return Home(list(slices), addr, dtype)


def iss_home(pair, addr):
    from tspc.sched import Home
    return Home(list(pair), addr, "f16")
