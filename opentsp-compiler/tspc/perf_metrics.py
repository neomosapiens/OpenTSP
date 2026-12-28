"""Independent performance, live-SRAM, statistical bootstrap, and service simulation metrics.

Reads emitted `.ots` assembly bundles and deployment manifests using identical logic
for incumbent and candidate toolchains, computes hierarchical geometric means and paired
block bootstrap bounds with Holm-Bonferroni family-wise control, and replays discrete-event
service arrival windows from verified E2/E3 cycle envelopes.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Iterable, Sequence

import numpy as np

from ._links import verify_links
from ._pages import decode_program
from .contracts import CompilationError
from .evaluation import build_execution_envelope
from .machine import load as load_machine


_CYCLE_RE = re.compile(r"^bundle @cycle=(-?\d+)\s*\{")
_MEM_RE = re.compile(r"\bMEM\[(\d+)\]:\s+(write|read|scatter|gather)\s+0x([0-9a-fA-F]+)")
_HEX_CONST_RE = re.compile(r"0x([0-9a-fA-F]+)")


@dataclass(frozen=True)
class DeviceServiceModel:
    """Verified device execution envelope converted to wall time under a declared clock domain."""

    name: str
    single_pass_cycles: int
    initiation_interval: int
    initiation_interval_proved: bool
    chips: int
    rows: int
    clock_hz: float
    clock_domain: str = "device_cycles@1.0GHz_modeled"
    evidence_domain: str = "modeled_service_from_E3_ISS_cycles"
    max_inflight: int = 1
    peak_live_sram_bytes: int = 0
    failure_rate: float = 0.0

    def __post_init__(self):
        if self.clock_hz <= 0:
            raise ValueError("clock_hz must be positive")
        if self.chips <= 0 or self.rows <= 0:
            raise ValueError("chips and rows must be positive")
        if self.single_pass_cycles <= 0 or self.initiation_interval <= 0:
            raise ValueError("cycles and initiation_interval must be positive")
        if self.initiation_interval < self.single_pass_cycles and not self.initiation_interval_proved:
            raise ValueError("initiation_interval < single_pass_cycles requires proved independent overlap")
        if not 0.0 <= self.failure_rate <= 1.0:
            raise ValueError("failure_rate must be in [0, 1]")


def _parse_ots_details(ots_text: str, static_words: set[tuple[int, int]], value_base: int,
                       result_homes: set[tuple[int, int]], chip_last: int,
                       entry_homes: Iterable[tuple[int, int]] = ()) -> dict:
    """Parse assembly text for active/useful cycles, dynamic B1 SRAM peak, spans, and C2C ops."""
    ops_by_word: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)
    for home in entry_homes:  # held by an earlier image of the same program
        if home[1] >= value_base and home not in static_words:
            ops_by_word[home].append(("W", 0))
    active_cycles: set[int] = set()
    useful_cycles: set[int] = set()
    c2c_sends = 0
    c2c_receives = 0
    cyc = -1
    in_bundle = False
    bundle_has_insn = False
    bundle_has_compute = False

    for raw in ots_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m_cyc = _CYCLE_RE.match(line)
        if m_cyc:
            cyc = int(m_cyc.group(1))
            in_bundle = True
            bundle_has_insn = False
            bundle_has_compute = False
            continue
        if in_bundle and line == "}":
            if bundle_has_insn and cyc >= 0:
                active_cycles.add(cyc)
            if bundle_has_compute and cyc >= 0:
                useful_cycles.add(cyc)
            in_bundle = False
            continue
        if in_bundle:
            bundle_has_insn = True
            colon = line.find(":")
            if colon > 0:
                q_token = line[:colon].strip()
                q_head = q_token.split("[", 1)[0].split(".", 1)[0].strip()
                rhs = line[colon + 1:].strip()
                rhs_op = rhs.split(None, 1)[0].lower() if rhs else ""
                if q_head in ("VXM", "MXM", "SXM") and rhs_op not in ("nop", "ifetch"):
                    bundle_has_compute = True
                elif q_head.startswith("C2C"):
                    if rhs_op == "send":
                        c2c_sends += 1
                    elif rhs_op == "receive":
                        c2c_receives += 1
            if line.startswith("MEM["):
                sl_end = line.find("]")
                if sl_end > 4:
                    sl = int(line[4:sl_end])
                    rest = line[sl_end + 2:].lstrip()
                    if rest.startswith("write 0x"):
                        addr_str = rest[8:].split(",", 1)[0].strip()
                        addr = int(addr_str, 16)
                        key = (sl, addr)
                        if addr >= value_base and key not in static_words:
                            ops_by_word[key].append(("W", cyc))
                    elif rest.startswith("read 0x"):
                        addr_str = rest[7:].split(",", 1)[0].strip()
                        addr = int(addr_str, 16)
                        key = (sl, addr)
                        if addr >= value_base and key not in static_words:
                            ops_by_word[key].append(("R", cyc))

    events: list[tuple[int, int]] = []
    intervals = 0
    for key, seq in ops_by_word.items():
        cur_start: int | None = None
        last_use: int = -1
        for kind, c in seq:
            if kind == "W":
                if cur_start is not None:
                    die = max(cur_start, last_use) + 1
                    events.append((cur_start, 1))
                    events.append((die, -1))
                    intervals += 1
                cur_start = c
                last_use = c
            elif cur_start is not None and c > last_use:
                last_use = c
        if cur_start is not None:
            end_c = max(last_use, chip_last) if key in result_homes else max(cur_start, last_use)
            events.append((cur_start, 1))
            events.append((end_c + 1, -1))
            intervals += 1

    events.sort(key=lambda item: (item[0], item[1]))
    live = 0
    peak_dyn = 0
    for _, delta in events:
        live += delta
        if live > peak_dyn:
            peak_dyn = live

    first_cyc = min(active_cycles) if active_cycles else 0
    last_cyc = max(active_cycles) if active_cycles else chip_last
    active_span = (last_cyc - first_cyc + 1) if active_cycles else 0
    return {
        "active_cycles": len(active_cycles),
        "peak_dynamic_b1_slice_words": peak_dyn,
        "live_spans_count": intervals,
        "useful_compute_cycles": len(useful_cycles),
        "c2c_sends": c2c_sends,
        "c2c_receives": c2c_receives,
        "first_active_cycle": first_cyc,
        "last_active_cycle": last_cyc,
        "active_span": active_span,
    }


def _parse_ots_text(ots_text: str, static_words: set[tuple[int, int]], value_base: int,
                    result_homes: set[tuple[int, int]], chip_last: int):
    """Return (active_cycles, peak_dynamic_b1_slice_words, live_spans_count) from assembly text."""
    d = _parse_ots_details(ots_text, static_words, value_base, result_homes, chip_last)
    return d["active_cycles"], d["peak_dynamic_b1_slice_words"], d["live_spans_count"]


def _chip_static_words(chip_obj: dict, value_base: int) -> tuple[set[tuple[int, int]], set[tuple[int, int]], set[tuple[int, int]]]:
    static_b0: set[tuple[int, int]] = set()
    static_b1: set[tuple[int, int]] = set()
    result_homes: set[tuple[int, int]] = set()

    for pre in chip_obj.get("preload", []):
        if pre.get("kind") == "block":
            rows = int(pre["rows"])
            rpl = 16 if pre.get("dtype") in ("i8", "e4m3") else 8
            lws = (rows + rpl - 1) // rpl
            base = int(pre["base"])
            for sl in pre.get("group", []):
                target = static_b1 if base >= value_base else static_b0
                for a in range(base, base + lws):
                    target.add((int(sl), a))
        else:
            home = pre.get("home", {})
            addr = int(home.get("addr", 0))
            target = static_b1 if addr >= value_base else static_b0
            for sl in home.get("slices", []):
                target.add((int(sl), addr))

    for pool in chip_obj.get("pools", []):
        rows = int(pool.get("rows", 0))
        for pv in pool.get("v", {}).values():
            base = int(pv["base"])
            sink = int(pv["sink"])
            for sl in pv.get("pair", []):
                for a in range(base, base + rows):
                    static_b1.add((int(sl), a))
                static_b1.add((int(sl), sink))
            mh = pv.get("map", {})
            for sl in mh.get("slices", []):
                static_b1.add((int(sl), int(mh["addr"])))
        for pk in pool.get("k", {}).values():
            for sl in pk.get("group", []):
                for a0 in pk.get("bases", {}).values():
                    static_b0.add((int(sl), int(a0)))
                static_b0.add((int(sl), int(pk["sink"])))
            for mh in pk.get("maps", []):
                for sl in mh.get("slices", []):
                    static_b1.add((int(sl), int(mh["addr"])))

    for sp in chip_obj.get("spools", []):
        per = max(1, int(sp.get("rows", 0)) // max(1, int(sp.get("nq", 1))))
        for q, b0 in zip(sp.get("quads", []), sp.get("bases", [])):
            addr0 = int(b0)
            target = static_b1 if addr0 >= value_base else static_b0
            for sl in q:
                for a in range(addr0, addr0 + per):
                    target.add((int(sl), a))

    for rt in chip_obj.get("runtime", []):
        home = rt.get("home", {})
        addr = int(home.get("addr", 0))
        target = static_b1 if addr >= value_base else static_b0
        for sl in home.get("slices", []):
            target.add((int(sl), addr))

    for res in chip_obj.get("results", []):
        home = res.get("home", res)
        addr = int(home.get("addr", 0))
        for sl in home.get("slices", []):
            result_homes.add((int(sl), addr))

    return static_b0, static_b1, result_homes


def analyze_image_sequence(manifest: dict, *, profile: str, ots_asm: str | None = None) -> dict:
    """Measure one chip's program that runs as consecutive images over the same SRAM.

    A value that an image leaves for a later one holds its words to the end of the image, and from its start in every
    image that still lists it. Peaks are the largest over the images; everything else adds up.
    """
    mach = load_machine(profile)
    vl, value_base = int(mach.vlanes), 1 << int(mach.bank_bit)
    images = manifest["images"] if "images" in manifest else [manifest]
    if not images:
        raise ValueError("no images")
    cycles = active = useful = program_bytes = peak = peak_values = 0
    for number, image in enumerate(images):
        text = image["assembly"]
        program_bytes += len(text.encode()) + sum(len(w["hex"]) // 2 for w in image.get("text_words", ()))
        if image.get("text_words"):
            with tempfile.TemporaryDirectory(prefix="tspc-image-") as work:
                (Path(work) / "image.ots").write_text(text)
                text = decode_program(Path(work) / "image.ots", image["text_words"], mach,
                                      ots_asm or os.environ.get("OTS_ASM", "ots-asm"))
        sb0, sb1, kept = _chip_static_words(image, value_base)
        crossing = {}
        for side in ("live_in", "live_out"):
            crossing[side] = {(int(sl), int(addr)) for _, addr, *slices in image.get(side, ()) for sl in slices}
        parsed = _parse_ots_details(text, sb0 | sb1, value_base, kept | crossing["live_out"], int(image["last"]),
                                    crossing["live_in"])
        if parsed["active_cycles"] and parsed["last_active_cycle"] != int(image["last"]):
            raise ValueError(f"image {number} ends at {image['last']}, its program at {parsed['last_active_cycle']}")
        if parsed["c2c_sends"] or parsed["c2c_receives"]:
            raise ValueError("an image sequence runs on one chip")
        low = {home for homes in crossing.values() for home in homes if home[1] < value_base}
        values = parsed["peak_dynamic_b1_slice_words"]
        peak_values = max(peak_values, values * vl)
        peak = max(peak, (len(sb0 | low) + len(sb1) + values) * vl)
        cycles += int(image["last"]) + 1
        active += parsed["active_cycles"]
        useful += parsed["useful_compute_cycles"]
    return {
        "reconciled": True, "chips": 1, "images": len(images), "profile": profile, "vector_lanes": vl,
        "schedule_end": cycles, "transferred_planes": 0, "decoded_c2c_sends": 0, "decoded_c2c_receives": 0,
        "plane_hops": 0, "physical_byte_hops": 0, "total_active_cycles": active, "useful_compute_cycles": useful,
        "pipeline_utilization": active / cycles, "useful_compute_utilization": useful / cycles,
        "max_chip_peak_live_sram_bytes": peak, "total_peak_live_sram_bytes": peak,
        "max_chip_peak_live_activation_sram_bytes": peak_values,
        "total_peak_live_activation_sram_bytes": peak_values, "program_bytes": program_bytes,
    }


def _strict_nonneg_int(val, label: str) -> int:
    if type(val) is not int or val < 0:
        raise ValueError(f"manifest {label} must be a non-negative int, got {val!r}")
    return val


def _validate_transfer_routes(routes, chips: int) -> tuple[int, int]:
    """Validate `transfer_routes` entries and return `(route_planes, route_plane_hops)`."""
    if not isinstance(routes, list):
        raise ValueError("manifest transfer_routes must be a list")
    total_planes = 0
    total_plane_hops = 0
    for idx, entry in enumerate(routes):
        if not isinstance(entry, dict):
            raise ValueError(f"manifest transfer_routes[{idx}] must be a dict")
        planes = _strict_nonneg_int(entry.get("planes"), f"transfer_routes[{idx}].planes")
        hops = _strict_nonneg_int(entry.get("hops"), f"transfer_routes[{idx}].hops")
        if "path" in entry:
            path = entry["path"]
            if not isinstance(path, list) or not path:
                raise ValueError(f"manifest transfer_routes[{idx}].path must be a non-empty list")
            for hop_c in path:
                if type(hop_c) is not int or not (0 <= hop_c < chips):
                    raise ValueError(f"manifest transfer_routes[{idx}].path has invalid chip {hop_c!r}")
            if len(path) - 1 != hops:
                raise ValueError(
                    f"manifest transfer_routes[{idx}].hops={hops} disagrees with len(path)-1={len(path) - 1}"
                )
            for i in range(len(path) - 1):
                if path[i] == path[i + 1]:
                    raise ValueError(f"manifest transfer_routes[{idx}].path contains self-loop at chip {path[i]}")
        total_planes += planes
        total_plane_hops += planes * hops
    return total_planes, total_plane_hops


def analyze_emitted_deployment(manifest_path: str | Path, *, profile: str | None = None,
                               ots_paths: Sequence[str | Path] | None = None,
                               ots_asm: str | None = None) -> dict:
    """Measure device cycles, utilization, byte-hops, and live SRAM from the programs themselves.

    The instructions are the source: text that is paged through SRAM is decoded first (with `ots_asm`, by default
    `$OTS_ASM`). The manifest's end, chips, planes and hops must agree with them, and every send with its receive.
    A system manifest without a topology cannot be checked like that; the result then says `reconciled: False`.
    """
    mpath = Path(manifest_path)
    man = json.loads(mpath.read_text())
    if not isinstance(man, dict):
        raise ValueError("manifest root must be a dict")
    mach_meta = man.get("machine")
    if mach_meta is not None and not isinstance(mach_meta, dict):
        raise ValueError("manifest machine must be a dict")
    tt_raw = man.get("timing_table")
    if tt_raw is not None and not isinstance(tt_raw, dict):
        raise ValueError("manifest timing_table must be a dict")
    tt = tt_raw or {}
    prof_name = profile or (mach_meta or {}).get("profile") or tt.get("profile") or "ref"
    mach = load_machine(prof_name)
    if isinstance(mach_meta, dict):
        if "profile" in mach_meta and mach_meta["profile"] is not None and mach_meta["profile"] != prof_name:
            raise ValueError(f"manifest machine.profile={mach_meta['profile']!r} disagrees with {prof_name!r}")
        if "sha256" in mach_meta and mach_meta["sha256"] is not None and mach_meta["sha256"] != mach.sha256:
            raise ValueError(f"manifest machine.sha256={mach_meta['sha256']!r} disagrees with profile {prof_name!r}")
    vl = int(mach.vlanes)
    value_base = 1 << int(mach.bank_bit)

    is_system = isinstance(man.get("chip"), list)
    chip_objs = list(man["chip"]) if is_system else [man]
    chips = len(chip_objs)
    if chips == 0:
        raise ValueError("manifest lists zero chip programs")
    if "chips" in man:
        declared_chips = _strict_nonneg_int(man["chips"], "chips")
        if declared_chips != chips:
            raise ValueError(f"manifest chips={declared_chips}, and it lists {chips} programs")
    topology = man.get("topology")
    reconciled = not is_system or isinstance(topology, list)

    has_explicit_transferred_planes = "transferred_planes" in man and man["transferred_planes"] is not None
    has_explicit_plane_hops = "plane_hops" in man and man["plane_hops"] is not None
    routes = man.get("transfer_routes")
    has_routes = routes is not None
    route_planes = route_plane_hops = None
    if has_routes:
        route_planes, route_plane_hops = _validate_transfer_routes(routes, chips)

    if is_system:
        if "schedule_end" in tt and tt["schedule_end"] is not None:
            schedule_end = _strict_nonneg_int(tt["schedule_end"], "timing_table.schedule_end")
        else:
            schedule_end = max((int(c.get("last", -1)) + 1 for c in chip_objs), default=0)
        if has_explicit_plane_hops:
            plane_hops = _strict_nonneg_int(man["plane_hops"], "plane_hops")
        elif has_routes:
            plane_hops = route_plane_hops
        else:
            plane_hops = 0
        if has_explicit_transferred_planes:
            transferred_planes = _strict_nonneg_int(man["transferred_planes"], "transferred_planes")
        elif has_routes:
            transferred_planes = route_planes
        else:
            transferred_planes = 0
        if has_routes:
            if has_explicit_plane_hops and plane_hops != route_plane_hops:
                raise ValueError(
                    f"manifest plane_hops={plane_hops} disagrees with transfer_routes plane_hops={route_plane_hops}"
                )
            if has_explicit_transferred_planes and transferred_planes != route_planes:
                raise ValueError(
                    f"manifest transferred_planes={transferred_planes} disagrees with transfer_routes planes={route_planes}"
                )
    else:
        schedule_end = int(man.get("last", -1)) + 1
        plane_hops = _strict_nonneg_int(man["plane_hops"], "plane_hops") if has_explicit_plane_hops else 0
        transferred_planes = (
            _strict_nonneg_int(man["transferred_planes"], "transferred_planes")
            if has_explicit_transferred_planes
            else 0
        )

    per_chip = []
    texts = []
    total_active_cycles = 0
    total_useful_cycles = 0
    total_c2c_sends = 0
    total_c2c_receives = 0
    total_program_bytes = 0
    max_peak_sram = 0
    total_peak_sram = 0
    max_peak_act = 0
    total_peak_act = 0

    for idx, ch in enumerate(chip_objs):
        ots_file = None
        if ots_paths is not None:
            if idx >= len(ots_paths):
                raise FileNotFoundError(f"missing ots_paths entry for chip {idx}")
            ots_file = Path(ots_paths[idx])
        elif ch.get("ots"):
            ots_file = Path(ch["ots"])
            if not ots_file.is_absolute():
                ots_file = mpath.parent / ots_file
        if ots_file is None or not ots_file.is_file():
            raise FileNotFoundError(f"missing .ots assembly artifact for chip {idx}: {ots_file}")
        ots_text = ots_file.read_text()
        if not ots_text.strip():
            raise ValueError(f"empty .ots assembly artifact for chip {idx}: {ots_file}")
        prog_bytes = ots_file.stat().st_size
        if ch.get("text_words"):
            ots_text = decode_program(ots_file, ch["text_words"], mach, ots_asm or os.environ.get("OTS_ASM", "ots-asm"))
        texts.append(ots_text)
        total_program_bytes += prog_bytes

        sb0, sb1, r_homes = _chip_static_words(ch, value_base)
        last_cyc = int(ch.get("last", max(0, schedule_end - 1)))
        parsed = _parse_ots_details(ots_text, sb0 | sb1, value_base, r_homes, last_cyc)
        act_cyc = parsed["active_cycles"]
        if act_cyc <= 0:
            is_empty_passthrough = (
                ch.get("instructions") == 0
                and int(ch.get("last", 0)) <= 0
                and ".section text" in ots_text
            )
            if not is_empty_passthrough:
                raise ValueError(f".ots artifact contains zero active bundles for chip {idx}: {ots_file}")
        elif reconciled and parsed["last_active_cycle"] != last_cyc:
            raise ValueError(f"manifest ends chip {idx} at {last_cyc}, its program at {parsed['last_active_cycle']}")
        useful_cyc = parsed["useful_compute_cycles"]
        peak_dyn_words = parsed["peak_dynamic_b1_slice_words"]
        intervals = parsed["live_spans_count"]
        sends = parsed["c2c_sends"]
        recvs = parsed["c2c_receives"]

        b0_bytes = len(sb0) * vl
        sb1_bytes = len(sb1) * vl
        act_bytes = peak_dyn_words * vl
        tot_bytes = b0_bytes + sb1_bytes + act_bytes

        total_active_cycles += act_cyc
        total_useful_cycles += useful_cyc
        total_c2c_sends += sends
        total_c2c_receives += recvs
        max_peak_sram = max(max_peak_sram, tot_bytes)
        total_peak_sram += tot_bytes
        max_peak_act = max(max_peak_act, act_bytes)
        total_peak_act += act_bytes
        per_chip.append({
            "chip": idx,
            "last": last_cyc,
            "active_cycles": act_cyc,
            "useful_compute_cycles": useful_cyc,
            "useful_compute_utilization": float(useful_cyc) / float(max(1, schedule_end)),
            "c2c_sends": sends,
            "c2c_receives": recvs,
            "first_active_cycle": parsed["first_active_cycle"],
            "last_active_cycle": parsed["last_active_cycle"],
            "active_span": parsed["active_span"],
            "static_b0_bytes": b0_bytes,
            "static_b1_bytes": sb1_bytes,
            "peak_live_activation_sram_bytes": act_bytes,
            "peak_live_sram_bytes": tot_bytes,
            "dynamic_intervals": intervals,
            "program_bytes": prog_bytes,
        })

    if reconciled:
        # An empty program, which only passes its inputs on, was checked above to end at cycle 0.
        ran = max((c["last_active_cycle"] if c["active_cycles"] else c["last"]) + 1 for c in per_chip)
        if schedule_end != ran:
            raise ValueError(f"manifest schedule_end={schedule_end}, and the programs end at {ran}")
    if is_system and reconciled:
        # One send crosses one link: a vector that takes two hops is sent twice.
        if plane_hops != total_c2c_sends:
            raise ValueError(f"manifest plane_hops={plane_hops}, and the programs send {total_c2c_sends} vectors")
        if total_c2c_receives != total_c2c_sends:
            raise ValueError(
                f"decoded C2C receives={total_c2c_receives} do not match decoded C2C sends={total_c2c_sends}"
            )
        if has_routes:
            if route_plane_hops != total_c2c_sends:
                raise ValueError(
                    f"manifest transfer_routes plane_hops={route_plane_hops} do not match decoded C2C sends={total_c2c_sends}"
                )
        elif has_explicit_transferred_planes:
            if has_explicit_plane_hops:
                if transferred_planes > plane_hops or (plane_hops > 0 and transferred_planes == 0):
                    raise ValueError(
                        f"manifest transferred_planes={transferred_planes} inconsistent with plane_hops={plane_hops}"
                    )
            elif transferred_planes != total_c2c_sends:
                raise ValueError(
                    f"manifest transferred_planes={transferred_planes} does not match decoded .ots C2C sends={total_c2c_sends}"
                )
        try:
            verify_links(texts, topology, mach.c2c)
        except CompilationError as error:
            raise ValueError(f"the programs' links do not match: {error}") from error
    elif is_system and not reconciled:
        if has_routes:
            if route_plane_hops != total_c2c_sends:
                raise ValueError(
                    f"manifest transfer_routes plane_hops={route_plane_hops} do not match decoded C2C sends={total_c2c_sends}"
                )
        elif has_explicit_transferred_planes and not has_explicit_plane_hops:
            if transferred_planes != total_c2c_sends:
                raise ValueError(
                    f"manifest transferred_planes={transferred_planes} does not match decoded .ots C2C sends={total_c2c_sends}"
                )
        elif has_explicit_plane_hops:
            if plane_hops != total_c2c_sends:
                raise ValueError(f"manifest plane_hops={plane_hops}, and the programs send {total_c2c_sends} vectors")
            if has_explicit_transferred_planes and (
                transferred_planes > plane_hops or (plane_hops > 0 and transferred_planes == 0)
            ):
                raise ValueError(
                    f"manifest transferred_planes={transferred_planes} inconsistent with plane_hops={plane_hops}"
                )
    else:
        if has_explicit_transferred_planes and transferred_planes != total_c2c_sends:
            raise ValueError(
                f"manifest transferred_planes={transferred_planes} does not match decoded .ots C2C sends={total_c2c_sends}"
            )
        if has_explicit_plane_hops and plane_hops != total_c2c_sends:
            raise ValueError(f"manifest plane_hops={plane_hops}, and the programs send {total_c2c_sends} vectors")
    physical_byte_hops = (total_c2c_sends if reconciled else plane_hops) * vl

    denom = max(1, chips * max(1, schedule_end))
    utilization = float(total_active_cycles) / float(denom)
    useful_utilization = float(total_useful_cycles) / float(denom)

    return {
        "reconciled": reconciled,
        "chips": chips,
        "profile": prof_name,
        "vector_lanes": vl,
        "schedule_end": schedule_end,
        "transferred_planes": transferred_planes,
        "decoded_c2c_sends": total_c2c_sends,
        "decoded_c2c_receives": total_c2c_receives,
        "plane_hops": plane_hops,
        "physical_byte_hops": physical_byte_hops,
        "total_active_cycles": total_active_cycles,
        "useful_compute_cycles": total_useful_cycles,
        "pipeline_utilization": utilization,
        "useful_compute_utilization": useful_utilization,
        "max_chip_active_span": max((c["active_span"] for c in per_chip), default=0),
        "max_chip_useful_compute_cycles": max((c["useful_compute_cycles"] for c in per_chip), default=0),
        "max_chip_peak_live_sram_bytes": max_peak_sram,
        "total_peak_live_sram_bytes": total_peak_sram,
        "max_chip_peak_live_activation_sram_bytes": max_peak_act,
        "total_peak_live_activation_sram_bytes": total_peak_act,
        "program_bytes": total_program_bytes,
        "per_chip": per_chip,
    }


def compute_traffic_ratio(incumbent_byte_hops: float, candidate_byte_hops: float) -> float:
    """Compute candidate/incumbent traffic ratio, failing closed on 0 -> >0 regressions."""
    inc = float(incumbent_byte_hops)
    cand = float(candidate_byte_hops)
    if inc < 0.0 or cand < 0.0:
        raise ValueError(f"traffic byte-hops must be non-negative: inc={inc}, cand={cand}")
    if inc == 0.0:
        if cand > 0.0:
            raise ValueError(f"traffic regression from zero incumbent byte-hops to {cand}")
        return 1.0
    return cand / inc


def hierarchical_weights(entries: Sequence[dict]) -> list[float]:
    """Equal weight per family, then per model, then per shape within a model."""
    by_family: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, item in enumerate(entries):
        by_family[item["family"]][item["model"]].append(i)
    n_fam = len(by_family)
    if n_fam == 0:
        raise ValueError("empty cohort")
    weights = [0.0] * len(entries)
    for fam_models in by_family.values():
        w_fam = 1.0 / n_fam
        n_mod = len(fam_models)
        w_mod = w_fam / n_mod
        for idxs in fam_models.values():
            w_shape = w_mod / len(idxs)
            for idx in idxs:
                weights[idx] = w_shape
    return weights


def weighted_geomean(ratios: Sequence[float], weights: Sequence[float]) -> float:
    if len(ratios) != len(weights) or not ratios:
        raise ValueError("non-empty matched ratios and weights required")
    if any(r <= 0 for r in ratios):
        raise ValueError("geometric mean requires strictly positive ratios")
    total_w = float(sum(weights))
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value")
    acc = sum(float(w) * math.log(float(r)) for r, w in zip(ratios, weights))
    return math.exp(acc / total_w)


def weighted_diff(diffs: Sequence[float], weights: Sequence[float]) -> float:
    if len(diffs) != len(weights) or not diffs:
        raise ValueError("non-empty diffs and weights required")
    total_w = float(sum(weights))
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value")
    return sum(float(w) * float(d) for d, w in zip(diffs, weights)) / total_w


def nearest_rank_quantile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("quantile requires at least one observation")
    if not 0.0 < q <= 1.0:
        raise ValueError("quantile q must lie in (0, 1]")
    ordered = sorted(float(v) for v in values)
    idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def paired_block_bootstrap(
    blocks: Sequence[tuple[float, float]] | np.ndarray,
    *,
    ratio: bool = True,
    aggregator: str = "mean",
    seed: int = 7001,
    replicates: int = 10000,
    alpha: float = 0.05,
    lower_is_better: bool = True,
    stream_seeds: Sequence[tuple[int, int]] | None = None,
) -> dict:
    """Resample paired trace blocks with a fixed RNG seed and compute one-sided CI bounds."""
    if replicates < 10000:
        raise ValueError("Bootstrap requires at least 10000 replicates")
    arr = np.asarray(blocks, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
        raise ValueError("paired blocks must have shape (N >= 2, 2)")
    if np.any(~np.isfinite(arr)):
        raise ValueError("paired blocks contain non-finite values")
    n = arr.shape[0]
    if stream_seeds is not None:
        if len(stream_seeds) != n:
            raise ValueError("stream_seeds length must match paired blocks")
        if any(int(a) != int(b) for a, b in stream_seeds):
            raise ValueError("CRN stream_seeds mismatch between incumbent and candidate blocks")

    if aggregator not in ("mean", "median"):
        raise ValueError(f"unknown aggregator {aggregator!r}")

    def _agg(vec):
        if aggregator == "median":
            return float(np.median(vec))
        return float(np.mean(vec))

    base_pt = _agg(arr[:, 0])
    cand_pt = _agg(arr[:, 1])
    if ratio and base_pt <= 0:
        raise ValueError("baseline aggregate must be positive for ratio")
    point = (cand_pt / base_pt) if ratio else (cand_pt - base_pt)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(replicates), n))
    b_samp = arr[idx, 0]
    c_samp = arr[idx, 1]
    if aggregator == "median":
        b_stat = np.median(b_samp, axis=1)
        c_stat = np.median(c_samp, axis=1)
    else:
        b_stat = np.mean(b_samp, axis=1)
        c_stat = np.mean(c_samp, axis=1)
    dist = (c_stat / np.maximum(b_stat, 1e-12)) if ratio else (c_stat - b_stat)
    q = (1.0 - alpha) if lower_is_better else alpha
    bound = float(np.quantile(dist, q))
    return {
        "n_blocks": int(n),
        "replicates": int(replicates),
        "seed": int(seed),
        "alpha": float(alpha),
        "baseline_point": base_pt,
        "candidate_point": cand_pt,
        "point": float(point),
        "one_sided_bound": bound,
        "lower_is_better": bool(lower_is_better),
        "dist": dist,
    }


def paired_ratio_median_bootstrap(
    trials: Sequence[Sequence[tuple[float, float]]],
    *,
    seed: int = 7001,
    replicates: int = 10000,
    alpha: float = 0.05,
    lower_is_better: bool = True,
) -> dict:
    """The median of candidate/baseline over all pairs. Whole trials are resampled, each with its pairs together."""
    if replicates < 10000:
        raise ValueError("Bootstrap requires at least 10000 replicates")
    arr = np.asarray(trials, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 2 or arr.shape[0] < 2 or not arr.shape[1]:
        raise ValueError("trials must have shape (N >= 2, pairs, 2)")
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError("paired measurements must be positive")
    ratios = arr[:, :, 1] / arr[:, :, 0]
    n = len(ratios)
    picks = np.random.default_rng(int(seed)).integers(0, n, size=(int(replicates), n))
    dist = np.median(ratios[picks].reshape(int(replicates), -1), axis=1)
    return {
        "n_blocks": n,
        "replicates": int(replicates),
        "seed": int(seed),
        "alpha": float(alpha),
        "point": float(np.median(ratios)),
        "one_sided_bound": float(np.quantile(dist, 1.0 - alpha if lower_is_better else alpha)),
        "lower_is_better": bool(lower_is_better),
        "dist": dist,
    }


def paired_quantile_block_bootstrap(
    window_samples: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    quantile: float = 0.95,
    ratio: bool = True,
    seed: int = 7001,
    replicates: int = 10000,
    alpha: float = 0.05,
    lower_is_better: bool = True,
    stream_seeds: Sequence[tuple[int, int]] | None = None,
) -> dict:
    """Resample paired windows by block and compute exact pooled nearest-rank quantile CI."""
    if replicates < 10000:
        raise ValueError("Bootstrap requires at least 10000 replicates")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must lie in (0, 1]")
    n = len(window_samples)
    if n < 2:
        raise ValueError("paired quantile bootstrap requires at least 2 paired windows")
    if stream_seeds is not None:
        if len(stream_seeds) != n:
            raise ValueError("stream_seeds length must match paired windows")
        if any(int(a) != int(b) for a, b in stream_seeds):
            raise ValueError("CRN stream_seeds mismatch between incumbent and candidate windows")

    b_lists = [[float(v) for v in b] for b, _ in window_samples]
    c_lists = [[float(v) for v in c] for _, c in window_samples]
    b_flat = [v for sub in b_lists for v in sub]
    c_flat = [v for sub in c_lists for v in sub]
    if not b_flat or not c_flat:
        raise ValueError("paired quantile bootstrap requires non-empty sample lists")
    if any(not math.isfinite(v) for v in b_flat) or any(not math.isfinite(v) for v in c_flat):
        raise ValueError("paired quantile bootstrap samples contain non-finite values")

    base_pt = nearest_rank_quantile(b_flat, quantile)
    cand_pt = nearest_rank_quantile(c_flat, quantile)
    if ratio and base_pt <= 0:
        raise ValueError("baseline quantile must be positive for ratio")
    point = (cand_pt / base_pt) if ratio else (cand_pt - base_pt)

    b_counts = np.asarray([len(s) for s in b_lists], dtype=np.int64)
    c_counts = np.asarray([len(s) for s in c_lists], dtype=np.int64)
    b_max = max(int(b_counts.max()), 1)
    c_max = max(int(c_counts.max()), 1)
    b_pad = np.full((n, b_max), float("inf"), dtype=np.float64)
    c_pad = np.full((n, c_max), float("inf"), dtype=np.float64)
    for i, s in enumerate(b_lists):
        if s:
            b_pad[i, : len(s)] = s
    for i, s in enumerate(c_lists):
        if s:
            c_pad[i, : len(s)] = s

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(replicates), n))
    b_stat = np.empty(int(replicates), dtype=np.float64)
    c_stat = np.empty(int(replicates), dtype=np.float64)

    max_cols = max(n * b_max, n * c_max, 1)
    chunk = max(1, min(1000, 4_000_000 // max_cols))
    for start in range(0, int(replicates), chunk):
        end = min(int(replicates), start + chunk)
        sub = idx[start:end]
        r_len = end - start
        cnt_b = b_counts[sub].sum(axis=1)
        cnt_c = c_counts[sub].sum(axis=1)
        if np.any(cnt_b <= 0) or np.any(cnt_c <= 0):
            raise ValueError("bootstrap replicate has zero samples")
        kb = np.clip(np.ceil(quantile * cnt_b).astype(np.int64) - 1, 0, n * b_max - 1)
        kc = np.clip(np.ceil(quantile * cnt_c).astype(np.int64) - 1, 0, n * c_max - 1)
        ar = np.arange(r_len)

        kb_lo, kb_hi = int(kb.min()), int(kb.max())
        flat_b = b_pad[sub].reshape(r_len, n * b_max)
        if kb_lo == kb_hi:
            b_stat[start:end] = np.partition(flat_b, kb_lo, axis=1)[:, kb_lo]
        else:
            part_b = np.partition(flat_b, (kb_lo, kb_hi), axis=1)[:, kb_lo : kb_hi + 1]
            part_b.sort(axis=1)
            b_stat[start:end] = part_b[ar, kb - kb_lo]

        kc_lo, kc_hi = int(kc.min()), int(kc.max())
        flat_c = c_pad[sub].reshape(r_len, n * c_max)
        if kc_lo == kc_hi:
            c_stat[start:end] = np.partition(flat_c, kc_lo, axis=1)[:, kc_lo]
        else:
            part_c = np.partition(flat_c, (kc_lo, kc_hi), axis=1)[:, kc_lo : kc_hi + 1]
            part_c.sort(axis=1)
            c_stat[start:end] = part_c[ar, kc - kc_lo]

    dist = (c_stat / np.maximum(b_stat, 1e-12)) if ratio else (c_stat - b_stat)
    q = (1.0 - alpha) if lower_is_better else alpha
    bound = float(np.quantile(dist, q))
    return {
        "n_blocks": int(n),
        "replicates": int(replicates),
        "seed": int(seed),
        "alpha": float(alpha),
        "quantile": float(quantile),
        "baseline_point": base_pt,
        "candidate_point": cand_pt,
        "point": float(point),
        "one_sided_bound": bound,
        "lower_is_better": bool(lower_is_better),
        "dist": dist,
    }


def holm_bonferroni_check(hypotheses: Sequence[dict], alpha: float = 0.05) -> list[dict]:
    """Evaluate simultaneous threshold hypotheses under Holm-Bonferroni FWER control."""
    m = len(hypotheses)
    scored = []
    for h in hypotheses:
        dist = np.asarray(h["bootstrap"]["dist"], dtype=np.float64)
        thresh = float(h["threshold"])
        # One-sided empirical null tail probability: fraction of replicates on the adverse side of threshold
        if h["lower_is_better"]:
            p_raw = (1.0 + float(np.sum(dist > thresh))) / (len(dist) + 1.0)
        else:
            p_raw = (1.0 + float(np.sum(dist < thresh))) / (len(dist) + 1.0)
        scored.append({**h, "p_value": p_raw})

    order = sorted(range(m), key=lambda i: scored[i]["p_value"])
    results = [None] * m
    prev_rejected = True
    for rank, orig_idx in enumerate(order):
        h = scored[orig_idx]
        adj_alpha = alpha / float(m - rank)
        rejected = prev_rejected and (h["p_value"] <= adj_alpha)
        prev_rejected = rejected
        dist = np.asarray(h["bootstrap"]["dist"], dtype=np.float64)
        q_adj = (1.0 - adj_alpha) if h["lower_is_better"] else adj_alpha
        adj_bound = float(np.quantile(dist, q_adj))
        results[orig_idx] = {
            "name": h["name"],
            "threshold": float(h["threshold"]),
            "lower_is_better": bool(h["lower_is_better"]),
            "point": float(h["bootstrap"]["point"]),
            "unadjusted_95_bound": float(h["bootstrap"]["one_sided_bound"]),
            "holm_adjusted_bound": adj_bound,
            "holm_adjusted_alpha": adj_alpha,
            "p_value": float(h["p_value"]),
            "passed": bool(rejected and (adj_bound <= h["threshold"] if h["lower_is_better"] else adj_bound >= h["threshold"])),
        }
    return results


# Per regime: relative rates of the two traffic states (None for plain Poisson), prefill steps and generated tokens.
_REGIMES = {
    "steady_poisson": (None, (3, 6), (4, 9)),
    "bursty_mmpp": ((2.6, 0.45), (3, 7), (4, 10)),
    "long_context_short_gen": (None, (8, 15), (1, 5)),
}


def generate_arrival_windows(
    regime: str,
    *,
    num_windows: int = 30,
    arrivals_per_window: int = 36,
    arrival_rate_rps: float = 200.0,
    window_ms: float | None = None,
    seed_base: int = 7100,
) -> list[dict]:
    """Open-loop request streams, cut at the end of each measured window.

    A window is `window_ms` long, by default long enough for `arrivals_per_window` arrivals on average, and holds the
    requests that arrive inside it, so their number varies. Request `i` of a stream has the same work and the same
    arrival time in units of the mean gap at every rate: one stream at two rates differs in speed and in where it is cut.
    """
    if regime not in _REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    rate = float(arrival_rate_rps)
    if rate <= 0.0:
        raise ValueError("arrival_rate_rps must be positive")
    win_ms = float(window_ms) if window_ms is not None else float(arrivals_per_window) / rate * 1000.0
    scale_ms = 1000.0 / rate
    states, prefill, generated = _REGIMES[regime]
    windows = []
    for w_idx in range(num_windows):
        stream_seed = int(seed_base) + w_idx
        # Four numbers per request, in request order, so a longer stream only appends.
        rng = np.random.default_rng(stream_seed)
        state = w_idx % 2
        now = 0.0
        requests = []
        while True:
            switch, gap, p, g = rng.random(4)
            speed = 1.0
            if states:
                state ^= int(switch < 0.25)
                # Requests spend half of their gaps in each state, so this keeps the mean rate as declared.
                speed = states[state] * sum(1.0 / v for v in states) / 2.0
            now -= math.log1p(-gap) / speed
            if now * scale_ms >= win_ms:
                break
            requests.append({
                "req_id": len(requests),
                "arrival_ms": now * scale_ms,
                "prefill_steps": prefill[0] + int(p * (prefill[1] - prefill[0])),
                "gen_tokens": generated[0] + int(g * (generated[1] - generated[0])),
                "wrong_result": False,
            })
        windows.append({
            "window_id": w_idx,
            "stream_seed": stream_seed,
            "regime": regime,
            "window_ms": win_ms,
            "requests": requests,
        })
    return windows


def simulate_serving_window(
    model: DeviceServiceModel,
    window: dict,
    *,
    ttft_slo_ms: float,
    itl_slo_ms: float,
    e2e_slo_ms: float,
    drain_timeout_ms: float | None = None,
    max_queue_depth: int = 256,
) -> dict:
    """Simulate continuous iteration-batched open-loop serving and return serving performance metrics.

    A step reads the state that the sequence's previous step wrote, and a decode step also the token it produced, so
    a sequence joins a step only when its previous one has finished. Overlapping steps therefore serve other sequences.
    """
    if model.evidence_domain == "ISS" and getattr(model, "hardware_claim", False):
        raise ValueError("ISS cannot directly assert hardware service claims")

    reqs = sorted(window["requests"], key=lambda r: float(r["arrival_ms"]))
    window_ms = float(window["window_ms"])
    if any(not 0.0 <= float(r["arrival_ms"]) < window_ms for r in reqs):
        raise ValueError("a request arrives outside its measured window")
    drain_limit = float(drain_timeout_ms) if drain_timeout_ms is not None else (window_ms + max(e2e_slo_ms * 4.0, 10.0))

    step_lat_ms = float(model.single_pass_cycles) / float(model.clock_hz) * 1000.0
    step_ii_ms = float(model.initiation_interval) / float(model.clock_hz) * 1000.0

    next_arrival_idx = 0
    waiting: list[dict] = []
    # A resident sequence keeps its remaining steps and the time from which its next one may start.
    residents = model.rows * (model.max_inflight if model.initiation_interval_proved else 1)
    active: list[dict] = []
    inflight_finishes: list[float] = []
    next_issue_ms = 0.0
    busy_ms = 0.0

    ttfts: list[float] = []
    itls: list[float] = []
    completed = 0
    compliant = 0
    timed_out = 0
    dropped = 0
    wrong = 0
    censored = 0
    peak_backlog = 0

    def _admit_up_to(t_ms: float):
        nonlocal next_arrival_idx, dropped, peak_backlog
        while next_arrival_idx < len(reqs) and reqs[next_arrival_idx]["arrival_ms"] <= t_ms:
            r = dict(reqs[next_arrival_idx])
            r["rem_prefill"] = int(r["prefill_steps"])
            r["rem_decode"] = max(0, int(r["gen_tokens"]) - 1)
            r["emitted_times"] = []
            r["ready_ms"] = 0.0
            if len(waiting) >= max_queue_depth:
                dropped += 1
            else:
                waiting.append(r)
            next_arrival_idx += 1
        peak_backlog = max(peak_backlog, len(waiting))

    while next_arrival_idx < len(reqs) or waiting or active:
        _admit_up_to(next_issue_ms)
        if not waiting and not active and next_arrival_idx < len(reqs):
            next_issue_ms = max(next_issue_ms, float(reqs[next_arrival_idx]["arrival_ms"]))
            _admit_up_to(next_issue_ms)

        if next_issue_ms > drain_limit:
            censored += len(waiting) + len(active) + (len(reqs) - next_arrival_idx)
            waiting.clear()
            active.clear()
            break

        # Fill free sequence slots FCFS from the waiting queue
        while len(active) < residents and waiting:
            active.append(waiting.pop(0))

        # Prune finished in-flight pipeline reservations
        inflight_finishes = [tf for tf in inflight_finishes if tf > next_issue_ms]
        if len(inflight_finishes) >= model.max_inflight:
            next_issue_ms = min(inflight_finishes)
            continue

        batch = [req for req in active if req["ready_ms"] <= next_issue_ms][:model.rows]
        if not batch:
            wake = [req["ready_ms"] for req in active]
            if len(active) < residents and next_arrival_idx < len(reqs):
                wake.append(float(reqs[next_arrival_idx]["arrival_ms"]))
            next_issue_ms = min(wake)
            continue

        finish_ms = next_issue_ms + step_lat_ms
        inflight_finishes.append(finish_ms)
        busy_ms += step_ii_ms * float(model.chips)

        for req in batch:
            req["ready_ms"] = finish_ms
            if req["rem_prefill"] > 0:
                req["rem_prefill"] -= 1
                if req["rem_prefill"] == 0:
                    req["emitted_times"].append(finish_ms)
            elif req["rem_decode"] > 0:
                req["rem_decode"] -= 1
                req["emitted_times"].append(finish_ms)

            if req["rem_prefill"] == 0 and req["rem_decode"] == 0:
                active.remove(req)
                completed += 1
                times = req["emitted_times"]
                ttft = times[0] - float(req["arrival_ms"])
                ttfts.append(ttft)
                gaps = [times[i] - times[i - 1] for i in range(1, len(times))]
                itls.extend(gaps)
                max_gap = max(gaps) if gaps else 0.0
                e2e = times[-1] - float(req["arrival_ms"])
                is_wrong = bool(req.get("wrong_result", False)) or (model.failure_rate > 0 and req["req_id"] / max(1, len(reqs)) < model.failure_rate)
                if is_wrong:
                    wrong += 1
                elif finish_ms - float(req["arrival_ms"]) > e2e_slo_ms or finish_ms > drain_limit:
                    timed_out += 1
                elif ttft <= ttft_slo_ms and max_gap <= itl_slo_ms and e2e <= e2e_slo_ms:
                    compliant += 1
        next_issue_ms = next_issue_ms + step_ii_ms

    max_finish_ms = max([next_issue_ms] + inflight_finishes) if (ttfts or inflight_finishes) else next_issue_ms
    drain_ms = max(0.0, max_finish_ms - window_ms)
    # Offered denominator ALWAYS retains every offered request (including timeouts/drops/wrong/censored)
    offered = len(reqs)
    window_s = window_ms / 1000.0
    total_wall_s = max(window_ms, max_finish_ms) / 1000.0
    chip_s_window = float(model.chips) * window_s

    return {
        "evidence_domain": model.evidence_domain,
        "clock_domain": model.clock_domain,
        "regime": window["regime"],
        "window_id": int(window["window_id"]),
        "stream_seed": int(window.get("stream_seed", window["window_id"])),
        "offered_arrivals": offered,
        "offered_rps": float(offered) / window_s,
        "completed": completed,
        "compliant": compliant,
        "timed_out": timed_out,
        "dropped": dropped,
        "censored": censored,
        "wrong": wrong,
        "joint_success_rate": float(compliant) / float(max(1, offered)),
        "goodput_per_chip_s": float(compliant) / chip_s_window,
        "completions_per_wall_s_incl_drain": float(completed) / max(1e-9, total_wall_s),
        "ttft_samples_ms": list(ttfts),
        "itl_samples_ms": list(itls),
        "p95_ttft_ms": nearest_rank_quantile(ttfts, 0.95) if ttfts else float("inf"),
        "p95_itl_ms": nearest_rank_quantile(itls, 0.95) if itls else 0.0,
        "drain_ms": drain_ms,
        "peak_backlog": peak_backlog,
        "backlog_drained": (censored == 0 and dropped == 0 and drain_ms <= e2e_slo_ms),
        "chip_utilization": min(1.0, busy_ms / max(1e-9, float(model.chips) * max(window_ms, max_finish_ms))),
        "peak_live_sram_bytes": int(model.peak_live_sram_bytes),
    }


def evaluate_load_grid(
    incumbent: DeviceServiceModel,
    candidate: DeviceServiceModel,
    *,
    regime: str,
    rates_rps: Sequence[float],
    ttft_slo_ms: float,
    itl_slo_ms: float,
    e2e_slo_ms: float,
    min_joint_success: float = 0.95,
    num_windows: int = 30,
    arrivals_per_window: int = 36,
    seed_base: int = 7200,
    extend_to_saturation: bool = True,
    max_extension_steps: int = 25,
    saturation_factor: float = 1.25,
) -> dict:
    """Evaluate an increasing load grid through saturation on the same request streams.

    Every rate is offered for the same time, long enough for `arrivals_per_window` arrivals at the lowest rate, so a
    stream at a lower rate is the first part of the same stream at a higher one. A side is saturated when the two
    highest rates tried both fail it: one failure below a rate that works is not the limit.
    """
    if not rates_rps:
        raise ValueError("rates_rps must be non-empty")
    grid_rows = []
    evaluated_rates: list[float] = []
    inc_best_goodput = 0.0
    cand_best_goodput = 0.0
    best_inc_row = None
    best_cand_row = None
    if any(b <= a for a, b in zip(rates_rps, rates_rps[1:])):
        raise ValueError("rates_rps must increase")
    window_ms = max(float(arrivals_per_window) / float(rates_rps[0]) * 1000.0, 2.0 * float(e2e_slo_ms))

    def _eval_rate(rate: float):
        nonlocal inc_best_goodput, cand_best_goodput, best_inc_row, best_cand_row
        windows = generate_arrival_windows(
            regime, num_windows=num_windows, arrivals_per_window=arrivals_per_window,
            arrival_rate_rps=rate, window_ms=window_ms, seed_base=seed_base,
        )
        inc_res = [simulate_serving_window(incumbent, w, ttft_slo_ms=ttft_slo_ms, itl_slo_ms=itl_slo_ms, e2e_slo_ms=e2e_slo_ms) for w in windows]
        cand_res = [simulate_serving_window(candidate, w, ttft_slo_ms=ttft_slo_ms, itl_slo_ms=itl_slo_ms, e2e_slo_ms=e2e_slo_ms) for w in windows]

        inc_succ = float(np.mean([r["joint_success_rate"] for r in inc_res]))
        cand_succ = float(np.mean([r["joint_success_rate"] for r in cand_res]))
        inc_gp = float(np.mean([r["goodput_per_chip_s"] for r in inc_res]))
        cand_gp = float(np.mean([r["goodput_per_chip_s"] for r in cand_res]))
        inc_drained = all(r["backlog_drained"] for r in inc_res)
        cand_drained = all(r["backlog_drained"] for r in cand_res)

        inc_ok = (inc_succ >= min_joint_success and inc_drained)
        cand_ok = (cand_succ >= min_joint_success and cand_drained)

        inc_ttfts = [v for r in inc_res for v in r["ttft_samples_ms"]]
        cand_ttfts = [v for r in cand_res for v in r["ttft_samples_ms"]]
        inc_itls = [v for r in inc_res for v in r["itl_samples_ms"]]
        cand_itls = [v for r in cand_res for v in r["itl_samples_ms"]]

        row = {
            "rate_rps": float(rate),
            "offered_arrivals": sum(len(w["requests"]) for w in windows),
            "incumbent_compliant": inc_ok,
            "candidate_compliant": cand_ok,
            "incumbent_joint_success": inc_succ,
            "candidate_joint_success": cand_succ,
            "incumbent_goodput_per_chip_s": inc_gp,
            "candidate_goodput_per_chip_s": cand_gp,
            "incumbent_drained": inc_drained,
            "candidate_drained": cand_drained,
            "incumbent_p95_ttft_ms": nearest_rank_quantile(inc_ttfts, 0.95) if inc_ttfts else float("inf"),
            "candidate_p95_ttft_ms": nearest_rank_quantile(cand_ttfts, 0.95) if cand_ttfts else float("inf"),
            "incumbent_p95_itl_ms": nearest_rank_quantile(inc_itls, 0.95) if inc_itls else 0.0,
            "candidate_p95_itl_ms": nearest_rank_quantile(cand_itls, 0.95) if cand_itls else 0.0,
            "inc_res": inc_res,
            "cand_res": cand_res,
        }
        if inc_ok and (best_inc_row is None or inc_gp >= inc_best_goodput):
            inc_best_goodput = inc_gp
            best_inc_row = row
        if cand_ok and (best_cand_row is None or cand_gp >= cand_best_goodput):
            cand_best_goodput = cand_gp
            best_cand_row = row
        evaluated_rates.append(float(rate))
        grid_rows.append(row)

    def _saturated(side: str) -> bool:
        return len(grid_rows) >= 2 and not any(row[f"{side}_compliant"] for row in grid_rows[-2:])

    for r in rates_rps:
        _eval_rate(float(r))

    if extend_to_saturation:
        cur = float(rates_rps[-1])
        steps = 0
        while not (_saturated("incumbent") and _saturated("candidate")) and steps < max_extension_steps:
            cur = cur * float(saturation_factor)
            steps += 1
            _eval_rate(cur)

    inc_saturated, cand_saturated = _saturated("incumbent"), _saturated("candidate")
    if not inc_saturated or not cand_saturated:
        raise ValueError(
            f"load grid did not reach SLO/backlog saturation (inc={inc_saturated}, cand={cand_saturated})"
        )
    if best_inc_row is None or best_cand_row is None:
        raise ValueError("neither incumbent nor candidate achieved a compliant non-saturated point")

    return {
        "regime": regime,
        "rates_rps": evaluated_rates,
        "window_ms": window_ms,
        "incumbent_max_compliant_goodput_per_chip_s": inc_best_goodput,
        "candidate_max_compliant_goodput_per_chip_s": cand_best_goodput,
        "incumbent_saturated": inc_saturated,
        "candidate_saturated": cand_saturated,
        "matched_latency_rate_rps": float(best_inc_row["rate_rps"]),
        "grid": [{k: v for k, v in row.items() if k not in ("inc_res", "cand_res")} for row in grid_rows],
        "_best_inc_row": best_inc_row,
        "_best_cand_row": best_cand_row,
        "_raw_grid": grid_rows,
    }


def check_regression_guard(
    ratios: Sequence[tuple[str, float, bool]],
    *,
    diffs: Sequence[tuple[str, float]] = (),
    max_regression: float = 0.05,
) -> dict:
    """Enforce the 5% per-workload primary regression limit across all compared entries."""
    breaches = []
    for name, ratio, lower_is_better in ratios:
        r = float(ratio)
        if not math.isfinite(r) or r < 0.0 or ((not lower_is_better) and r == 0.0):
            breaches.append({"name": name, "ratio": r, "reason": "non_finite_or_non_positive"})
        elif lower_is_better and r > 1.0 + max_regression:
            breaches.append({"name": name, "ratio": r, "limit": 1.0 + max_regression})
        elif (not lower_is_better) and r < 1.0 - max_regression:
            breaches.append({"name": name, "ratio": r, "limit": 1.0 - max_regression})
    for name, diff in diffs:
        d = float(diff)
        if not math.isfinite(d):
            breaches.append({"name": name, "diff": d, "reason": "non_finite"})
        elif d < -max_regression:
            breaches.append({"name": name, "diff": d, "limit": -max_regression})
    if breaches:
        raise ValueError(f"Performance regression guard failed (>5% regression): {breaches}")
    return {"checked": len(ratios) + len(diffs), "breaches": [], "passed": True}


def verify_q7_controls() -> list[str]:
    """Run all performance negative controls blocking overlap, missing/forged artifacts, CRN mismatches, and regressions."""
    import tempfile

    killed = []
    # 1. Impossible overlap: II < single_pass without proved independent resources
    try:
        DeviceServiceModel("bad_overlap", single_pass_cycles=1000, initiation_interval=500,
                           initiation_interval_proved=False, chips=2, rows=2, clock_hz=1e9)
        raise AssertionError("unproved overlap accepted")
    except ValueError:
        killed.append("unproved_overlap")

    # 2. Failed requests remain in the goodput denominator (cannot inflate success rate by dropping)
    mdl = DeviceServiceModel("fail_model", single_pass_cycles=5000, initiation_interval=5000,
                             initiation_interval_proved=False, chips=1, rows=1, clock_hz=1e9, failure_rate=0.5)
    win = generate_arrival_windows("steady_poisson", num_windows=1, arrivals_per_window=20, arrival_rate_rps=100.0)[0]
    res = simulate_serving_window(mdl, win, ttft_slo_ms=50.0, itl_slo_ms=50.0, e2e_slo_ms=200.0)
    assert res["offered_arrivals"] == len(win["requests"]) > 0 and res["wrong"] > 0 and res["joint_success_rate"] < 0.75, res
    killed.append("failures_kept_in_denominator")

    # 3. Single-workload >5% regression rejected by regression guard
    try:
        check_regression_guard([("case_regress", 1.08, True)])
        raise AssertionError("8% regression accepted")
    except ValueError:
        killed.append("regression_guard_5pct")

    # 4. ISS wall-time/hardware mix-up rejected
    try:
        from .evaluation import verify_evaluation_accounting
        verify_evaluation_accounting({
            "attained_level": "E3", "evidence_domain": "ISS", "hardware_claim": True,
            "overlap_double_counted": False, "elapsed_span_cycles": 10,
            "scenario_costs": {"s": 1.0}, "group_costs": [], "transfer_costs": [],
            "envelope": build_execution_envelope(
                program_identity="a" * 64, target_sha256="b" * 64, scheduler_policy="serial",
                credits={"s": 1}, transfer_modes=("local",), variant_combination=("base",),
                population="p", stage_durations=[10],
            ).to_dict(),
        })
        raise AssertionError("ISS hardware latency claim accepted")
    except ValueError:
        killed.append("iss_walltime_as_hardware")

    # 5. Missing .ots artifact must fail closed
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "man.json"
        p.write_text(json.dumps({"chips": 1, "chip": [{"last": 10, "ots": "missing.ots"}]}))
        try:
            analyze_emitted_deployment(p)
            raise AssertionError("missing .ots accepted")
        except (FileNotFoundError, ValueError):
            killed.append("missing_ots_fail_closed")

    # 6. Forged manifest transferred_planes vs decoded C2C sends must fail closed
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ots_p = td_p / "chip0.ots"
        ots_p.write_text(".arch opentsp-tsa\n.section text\nbundle @cycle=0 {\n  C2C.E.TX[0]: send 0x0 -> 1\n}\n")
        man_p = td_p / "sys.json"
        man_p.write_text(json.dumps({"chips": 1, "transferred_planes": 7, "chip": [{"last": 1, "ots": "chip0.ots"}]}))
        try:
            analyze_emitted_deployment(man_p)
            raise AssertionError("forged C2C count accepted")
        except ValueError:
            killed.append("forged_c2c_planes_rejected")

    # 7. Zero-to-positive traffic regression must be rejected
    try:
        check_regression_guard([("z2p", compute_traffic_ratio(0, 64), True)])
        raise AssertionError("0->64 traffic regression accepted")
    except ValueError:
        killed.append("zero_to_positive_traffic_regression")

    # 8. Non-compute bundles excluded from useful compute utilization
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ots_p = td_p / "memonly.ots"
        ots_p.write_text(".arch opentsp-tsa\n.section text\nbundle @cycle=0 {\n  MEM[0]: read 0x0, VXM[0]\n}\n")
        man_p = td_p / "m.json"
        man_p.write_text(json.dumps({"chips": 1, "transferred_planes": 0, "chip": [{"last": 1, "ots": "memonly.ots"}]}))
        ka = analyze_emitted_deployment(man_p)
        assert ka["useful_compute_cycles"] == 0 and ka["useful_compute_utilization"] == 0.0 and ka["pipeline_utilization"] > 0.0
        killed.append("non_compute_cycles_excluded_from_useful_util")

    # 9. Unmatched stream seeds rejected by bootstrap
    try:
        paired_block_bootstrap([(1.0, 1.0), (2.0, 2.0)], stream_seeds=[(10, 10), (11, 99)])
        raise AssertionError("unmatched CRN seeds accepted")
    except ValueError:
        killed.append("unmatched_stream_seeds_rejected")

    # 10. Unresolved saturation without extension rejected
    fast_m = DeviceServiceModel("fast_m", single_pass_cycles=100, initiation_interval=100,
                                initiation_interval_proved=False, chips=1, rows=4, clock_hz=1e9)
    try:
        evaluate_load_grid(fast_m, fast_m, regime="steady_poisson", rates_rps=[10.0, 20.0],
                           ttft_slo_ms=50.0, itl_slo_ms=20.0, e2e_slo_ms=100.0, extend_to_saturation=False)
        raise AssertionError("non-saturated grid accepted")
    except ValueError:
        killed.append("unresolved_saturation_rejected")

    return killed
