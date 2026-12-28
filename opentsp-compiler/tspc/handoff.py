"""Model-independent GPU<->OpenTSP state and KV layout packer/unpacker using `state_layout` v1."""
import json

import numpy as np

from tspc import iss, machine, runtime, step_args
from tspc import tile_ref as T

DT = {"f32": np.float32, "f16": np.float16}



def tensor_addressing(deployment, stage, tensor):
    """Identify which logical indices participate in page and sequence operations."""
    declared = stage.get("state_addressing", {}).get(tensor["origin"])
    if declared:
        return declared["granularity"], declared.get("tokens_per_entry", 1)
    placement = tensor["placements"][0]
    count = tensor["logical_shape"][0]
    if placement["storage"] == "kv_pool" and count >= deployment["slots"]:
        return "token", 1
    if placement["storage"] == "spool" and count == deployment["state_slots"] + 1:
        return "sequence", 1
    return "explicit", 1


def load_layout(layout_or_path):
    """Load `state_layout` v1 from a dict, manifest dict, or JSON file path."""
    obj = json.load(open(layout_or_path)) if isinstance(layout_or_path, str) else layout_or_path
    if isinstance(obj, dict) and "state_layout" in obj:
        obj = obj["state_layout"]
    if not isinstance(obj, dict) or obj.get("version") != 1:
        raise ValueError(f"unsupported state_layout: {obj.get('version') if isinstance(obj, dict) else type(obj)}")
    return obj


def _select_arr(val, dp_rank):
    if isinstance(val, dict):
        return val[dp_rank]
    if isinstance(val, (list, tuple)):
        return val[dp_rank]
    return val


def _spool_home(p, row):
    slot, j = divmod(row, int(p["stride"]))
    nq = int(p["nq"])
    q = j % nq
    return p["quads"][q], int(p["bases"][q]) + slot * (int(p["stride"]) // nq) + j // nq


def _slice_spool_source(p, arr):
    axis = int(p.get("axis", 0))
    if "starts" in p:
        segs = []
        for seg_off, s0, sz in zip(p["seg_offsets"], p["starts"], p["sizes"]):
            slc = [slice(None)] * arr.ndim
            slc[axis] = slice(int(seg_off) + int(s0), int(seg_off) + int(s0) + int(sz))
            segs.append(arr[tuple(slc)])
        return np.concatenate(segs, axis=axis)
    start = int(p.get("start", 0))
    size = int(p.get("size", arr.shape[axis]))
    slc = [slice(None)] * arr.ndim
    slc[axis] = slice(start, start + size)
    return arr[tuple(slc)]


def _spool_local_shape(p, logical_shape):
    sh = list(logical_shape)
    if "axis" in p:
        axis = int(p["axis"])
        if "sizes" in p:
            sh[axis] = sum(int(x) for x in p["sizes"])
        elif "size" in p:
            sh[axis] = int(p["size"])
    return sh


def _kv_slot_homes(placement, local_slot, block_rows):
    for chunk in placement.get("v_chunks", ()):
        yield chunk["chunk"], chunk["pair"], chunk["base"] + local_slot
    block_start = local_slot // block_rows * block_rows
    offset, lane = divmod(local_slot - block_start, 8)
    for chunk in placement.get("k_chunks", ()):
        block = next(b for b in chunk["blocks"] if b["row0"] == block_start)
        yield chunk["chunk"], chunk["group"][2 * lane:2 * lane + 2], block["base"] + offset


def _placed_slots(placement, slots):
    start, count = placement["slot_start"], placement["slot_count"]
    return ((int(i), int(slots[i]) - start) for i in np.flatnonzero((slots >= start) & (slots < start + count)))


def read_kv_slots(tensor, slots, sys, profile, *, dp_rank=0):
    """Read only the selected paged KV rows, reconstructing heads across shards."""
    placements = [p for p in tensor["placements"] if p.get("dp_rank", 0) == dp_rank]
    shape = (len(slots), placements[0]["total_heads"], placements[0]["head_dim"])
    values = np.zeros(shape, np.float16)
    for p in placements:
        chip = p["chip"]
        head, count = p["head_start"], p["head_count"]
        for i, local_slot in _placed_slots(p, slots):
            row = values[i, head:head + count].reshape(-1)
            seen = set()
            for chunk, pair, addr in _kv_slot_homes(p, local_slot, profile.f16_rows):
                if chunk in seen:
                    continue
                seen.add(chunk)
                start = chunk * profile.vlanes
                dst = row[start:start + profile.vlanes]
                planes = [sys.read_words(chip, lane, addr, 1) for lane in pair]
                dst[:] = iss.from_planes(planes, np.float16)[:len(dst)]
    return values


def write_kv_slots(tensor, slots, values, sys, profile, *, dp_rank=0):
    """Write only the selected slot rows, updating value and install layouts together."""
    for p in tensor["placements"]:
        if p.get("dp_rank", 0) != dp_rank:
            continue
        chip = p["chip"]
        head, count = p["head_start"], p["head_count"]
        for i, local_slot in _placed_slots(p, slots):
            row = None if values is None else values[i, head:head + count].reshape(-1)
            planes_by_chunk = {}
            for chunk, pair, addr in _kv_slot_homes(p, local_slot, profile.f16_rows):
                if chunk not in planes_by_chunk:
                    packed = np.zeros(profile.vlanes, dtype=np.float16)
                    if row is not None:
                        start = chunk * profile.vlanes
                        chunk_values = row[start:start + profile.vlanes]
                        packed[:len(chunk_values)] = chunk_values
                    planes_by_chunk[chunk] = iss.planes(packed)
                for lane, word in zip(pair, planes_by_chunk[chunk]):
                    sys.write_words(chip, lane, addr, word)


def pack_to_lpu(layout, gpu_states, sys, *, dp_rank=0, chip_offset=0):
    """Pack host/GPU state tensors in logical L0 shapes into OpenTSP SRAM according to `state_layout` v1."""
    ly = load_layout(layout)
    m = machine.use(ly.get("machine_profile", "ref"))
    vl, f16_rows = int(ly.get("vl", T.VL)), int(m.f16_rows)

    for tens in ly.get("tensors", []):
        origin = tens["origin"]
        if origin not in gpu_states:
            continue
        raw = gpu_states[origin]
        for p in tens.get("placements", []):
            pr = int(p.get("dp_rank", 0))
            if dp_rank is not None and pr != int(dp_rank):
                continue
            arr = _select_arr(raw, pr)
            chip = int(chip_offset) + int(p["chip"])
            if p["storage"] == "kv_pool":
                s0, cnt = int(p["slot_start"]), int(p["slot_count"])
                h0, hc, hd = int(p["head_start"]), int(p["head_count"]), int(p["head_dim"])
                arr3 = arr.reshape(int(p["total_slots"]), int(p["total_heads"]), hd)
                tab = np.ascontiguousarray(arr3[s0:s0 + cnt, h0:h0 + hc, :].reshape(cnt, hc * hd).astype(np.float16))
                for vc in p.get("v_chunks", []):
                    k = int(vc["chunk"])
                    pair, base = vc["pair"], int(vc["base"])
                    cols = min(vl, int(p["cols"]) - vl * k)
                    for r in range(cnt):
                        planes = iss.planes(T.vec(tab[r, vl * k:vl * k + cols], "f16"))
                        for s, w in zip(pair, planes):
                            sys.write_words(chip, int(s), base + r, w)
                for kc in p.get("k_chunks", []):
                    k = int(kc["chunk"])
                    grp = [int(s) for s in kc["group"]]
                    cols = min(vl, int(p["cols"]) - vl * k)
                    for blk in kc.get("blocks", []):
                        b0, base = int(blk["row0"]), int(blk["base"])
                        rows = min(f16_rows, cnt - b0)
                        for kk, words in runtime.install_image(tab[b0:b0 + rows, vl * k:vl * k + cols], rows, cols).items():
                            sys.write_words(chip, grp[kk], base, b"".join(words))
            elif p["storage"] == "spool":
                sub = _slice_spool_source(p, arr)
                tab = step_args.chunked(sub, vl)
                dt = p["dtype"]
                for r in range(int(p["rows"])):
                    slices, addr = _spool_home(p, r)
                    for s, w in zip(slices, iss.planes(T.vec(tab[r], dt))):
                        sys.write_words(chip, int(s), addr, w)
            else:
                raise ValueError(f"unknown storage '{p['storage']}'")


def unpack_from_lpu(layout, sys, *, dp_rank=0, chip_offset=0, verify_replicas=False):
    """Unpack OpenTSP SRAM pools back into host/GPU tensors in exact `logical_shape`."""
    ly = load_layout(layout)
    m = machine.use(ly.get("machine_profile", "ref"))
    vl, f16_rows = int(ly.get("vl", T.VL)), int(m.f16_rows)

    def _read_placement(p, logical_shape):
        chip = int(chip_offset) + int(p["chip"])
        if p["storage"] == "kv_pool":
            rows, cols = int(p["rows"]), int(p["cols"])
            tab = np.zeros((rows, cols), np.float16)
            value_chunks = set()
            for vc in p.get("v_chunks", []):
                k, pair, base = int(vc["chunk"]), vc["pair"], int(vc["base"])
                value_chunks.add(k)
                chunk = tab[:, vl * k:vl * (k + 1)]
                for r in range(rows):
                    pls = [sys.read_words(chip, int(s), base + r, 1) for s in pair]
                    chunk[r] = iss.from_planes(pls, np.float16)[:chunk.shape[1]]
            for kc in p.get("k_chunks", []):
                k, grp = int(kc["chunk"]), [int(s) for s in kc["group"]]
                if k in value_chunks and not verify_replicas:
                    continue
                chunk = tab[:, vl * k:vl * (k + 1)]
                for blk in kc.get("blocks", []):
                    b0, base = int(blk["row0"]), int(blk["base"])
                    for r in range(min(f16_rows, rows - b0)):
                        j, i = divmod(r, 8)
                        lo = sys.read_words(chip, grp[2 * i], base + j, 1)
                        hi = sys.read_words(chip, grp[2 * i + 1], base + j, 1)
                        installed = iss.from_planes([lo, hi], np.float16)[:chunk.shape[1]]
                        if k not in value_chunks:
                            chunk[b0 + r] = installed
                        elif not np.array_equal(chunk[b0 + r].view(np.uint16), installed.view(np.uint16)):
                            raise AssertionError(f"KV value/install mismatch for {p['sym']} row {b0 + r} chunk {k}")
            return tab.reshape(int(p["slot_count"]), int(p["head_count"]), int(p["head_dim"]))
        if p["storage"] == "spool":
            rows, cols, dt = int(p["rows"]), int(p["cols"]), p["dtype"]
            tab = np.zeros((rows, cols), DT[dt])
            for r in range(rows):
                slices, addr = _spool_home(p, r)
                pls = [sys.read_words(chip, int(s), addr, 1) for s in slices]
                tab[r] = iss.from_planes(pls, DT[dt])[:cols]
            return step_args.unchunked(tab, _spool_local_shape(p, logical_shape), vl)
        raise ValueError(f"unknown storage '{p['storage']}'")

    def _assemble_dp(tens, placements, dt):
        lshape = [int(x) for x in tens["logical_shape"]]
        arr = np.zeros(lshape, DT[dt])
        written = {}
        for p in placements:
            piece = _read_placement(p, lshape)
            if p["storage"] == "kv_pool":
                s0, sc = int(p["slot_start"]), int(p["slot_count"])
                h0, hc = int(p["head_start"]), int(p["head_count"])
                for k in range(hc):
                    kh = h0 + k
                    key = (s0, sc, kh)
                    if key in written:
                        if verify_replicas:
                            assert np.array_equal(arr[s0:s0 + sc, kh:kh + 1, :].view(np.uint8),
                                                  piece[:, k:k + 1, :].view(np.uint8)), \
                                f"handoff kv replica mismatch on {tens['origin']} head {kh} slots [{s0}:{s0 + sc}]"
                    else:
                        arr[s0:s0 + sc, kh:kh + 1, :] = piece[:, k:k + 1, :]
                        written[key] = p["sym"]
            else:
                axis = int(p.get("axis", 0))
                if "starts" in p:
                    loc_off = 0
                    for seg_off, s0, sz in zip(p["seg_offsets"], p["starts"], p["sizes"]):
                        g0 = int(seg_off) + int(s0)
                        dst_slc = [slice(None)] * arr.ndim
                        dst_slc[axis] = slice(g0, g0 + int(sz))
                        src_slc = [slice(None)] * piece.ndim
                        src_slc[axis] = slice(loc_off, loc_off + int(sz))
                        sub = piece[tuple(src_slc)]
                        key = (int(seg_off), int(s0), int(sz))
                        if key in written:
                            if verify_replicas:
                                assert np.array_equal(arr[tuple(dst_slc)].view(np.uint8), sub.view(np.uint8)), \
                                    f"handoff segmented mismatch on {tens['origin']} [{g0}:{g0 + int(sz)}]"
                        else:
                            arr[tuple(dst_slc)] = sub
                            written[key] = p["sym"]
                        loc_off += int(sz)
                else:
                    start, size = int(p.get("start", 0)), int(p.get("size", arr.shape[axis]))
                    for idx in range(size):
                        gi = start + idx
                        dst_slc = [slice(None)] * arr.ndim
                        dst_slc[axis] = slice(gi, gi + 1)
                        src_slc = [slice(None)] * piece.ndim
                        src_slc[axis] = slice(idx, idx + 1)
                        if gi in written:
                            if verify_replicas:
                                assert np.array_equal(arr[tuple(dst_slc)].view(np.uint8),
                                                      piece[tuple(src_slc)].view(np.uint8)), \
                                    f"handoff state mismatch on {tens['origin']} idx {gi}"
                        else:
                            arr[tuple(dst_slc)] = piece[tuple(src_slc)]
                            written[gi] = p["sym"]
        return arr

    out = {}
    for tens in ly.get("tensors", []):
        pls = tens.get("placements", [])
        if not pls:
            continue
        dt = "f16" if pls[0]["storage"] == "kv_pool" else pls[0]["dtype"]
        by_dp = {}
        dp_size = 1
        for p in pls:
            dp_size = max(dp_size, int(p.get("dp_size", 1)))
            by_dp.setdefault(int(p.get("dp_rank", 0)), []).append(p)
        if dp_rank is not None:
            out[tens["origin"]] = _assemble_dp(tens, by_dp[int(dp_rank)], dt)
        elif dp_size <= 1:
            out[tens["origin"]] = _assemble_dp(tens, by_dp[0], dt)
        else:
            out[tens["origin"]] = {d: _assemble_dp(tens, by_dp[d], dt) for d in sorted(by_dp)}
    return out
