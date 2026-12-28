"""Host-side glue between a step function's L0 arguments and the general lowering's L1 function (tspc-lower-general):
residents in the lowering's layouts, and @tile's arguments from its `tsp_tile.args` listing. Model-independent.
"""
import numpy as np


def core(shape):
    s = list(shape)
    while len(s) > 1 and s[-1] == 1:
        s.pop()
    return s or [1]


def _state_core(shape):
    """Keep the slot axis even when every per-slot dimension is one."""
    shape = list(shape)
    return [shape[0], *core(shape[1:])] if len(shape) > 1 else core(shape)


def chunked(a, VL):
    """State -> zero-padded rows in slot/leading-row/chunk order, preserving scalar slots."""
    s = _state_core(a.shape)
    a = a.reshape(-1, s[-1])
    n = s[-1]
    ch = (n + VL - 1) // VL
    out = np.zeros((a.shape[0] * ch, min(VL, n) if ch == 1 else VL), a.dtype)
    for j in range(ch):
        w = min(VL, n - VL * j)
        out[j::ch, :w] = a[:, VL * j:VL * j + w]
    return out


def unchunked(rows, shape, VL):
    s = _state_core(shape)
    n = s[-1]
    ch = (n + VL - 1) // VL
    lead = rows.shape[0] // ch
    out = np.zeros((lead, n), rows.dtype)
    for j in range(ch):
        w = min(VL, n - VL * j)
        out[:, VL * j:VL * j + w] = rows[j::ch, :w]
    return out.reshape(shape)


def resident_lineages(l1_text):
    """{sym: lineage_dict} parsed from tsp_part.lineage on tsp_tile.resident ops in L1 generic MLIR."""
    if not l1_text or "tsp_part.lineage" not in l1_text:
        return {}
    from mlir import ir
    out = {}
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        mod = ir.Module.parse(l1_text)
        for op in mod.body.operations:
            if op.operation.name == "tsp_tile.resident" and "tsp_part.lineage" in op.attributes:
                sym = str(ir.StringAttr(op.attributes["sym_name"]).value)
                d = ir.DictAttr(op.attributes["tsp_part.lineage"])
                info = {}
                for k in ("origin", "kind"):
                    if k in d:
                        info[k] = str(ir.StringAttr(d[k]).value)
                for k in ("axis", "start", "size", "total", "head_start", "head_count", "total_heads",
                          "head_dim", "slot_start", "slot_count", "total_slots",
                          "dp_rank", "dp_size", "cp_rank", "cp_size", "chip", "replica", "byte_plane"):
                    if k in d:
                        info[k] = int(ir.IntegerAttr(d[k]).value)
                for k in ("starts", "sizes", "seg_offsets", "logical_shape"):
                    if k in d:
                        info[k] = [int(x) for x in ir.DenseI64ArrayAttr(d[k])]
                out[sym] = info
    return out


def _as_resident_weight(arr):
    if hasattr(arr, "dtype") and str(arr.dtype) == "torch.float8_e4m3fn":
        import torch
        arr = arr.detach().cpu().view(torch.uint8).numpy()
    else:
        arr = np.asarray(arr)
    return np.ascontiguousarray(arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr)


def residents(specs, args, VL, l1_text=None):
    """{symbol: array}: weights as given, KV pools [S, Hkv * D], state pools as slot rows (chunked).
    When `l1_text` carries sharded state residents with tsp_part.lineage, slices each chip's shard."""
    lineages = resident_lineages(l1_text)
    if not lineages:
        res = {}
        for name, shape, dt, role in specs:
            if role == "weight":
                res[name] = _as_resident_weight(args[name])
            elif role == "state":
                if "pool" in name and dt == "f16":
                    res[name] = args[name].reshape(shape[0], -1).copy()
                else:
                    res[name] = chunked(args[name], VL).copy()
        return res

    spec_map = {name: (shape, dt, role) for name, shape, dt, role in specs}
    sharded_origins = {ln["origin"] for ln in lineages.values() if "origin" in ln}
    res = {}
    for name, shape, dt, role in specs:
        if role == "weight":
            res[name] = _as_resident_weight(args[name])
        elif role == "state" and name not in sharded_origins:
            if "pool" in name and dt == "f16":
                res[name] = args[name].reshape(shape[0], -1).copy()
            else:
                res[name] = chunked(args[name], VL).copy()

    for sym, ln in lineages.items():
        origin = ln["origin"]
        shape, _dt, _role = spec_map[origin]
        raw = args[origin]
        if isinstance(raw, dict):
            arr = raw[ln.get("dp_rank", 0)]
        elif isinstance(raw, (list, tuple)):
            arr = raw[ln.get("dp_rank", 0)]
        else:
            arr = raw
        kind = ln["kind"]
        if kind == "weight_bits_transpose":
            if _role != 'weight' or arr.ndim != 2 or arr.dtype not in (np.dtype('float16'), np.dtype('float32'), np.dtype('int8')):
                raise ValueError('indexed weight transform requires f16/f32/i8 matrix weights')
            row, col = ln['starts']
            rows, cols = ln['sizes']
            plane = ln['byte_plane']
            if not 0 <= plane < arr.dtype.itemsize or row < 0 or col < 0 or row+rows > arr.shape[0] or col+cols > arr.shape[1]:
                raise ValueError('indexed weight transform is out of bounds')
            window = np.ascontiguousarray(arr[row:row+rows, col:col+cols])
            bits = window.view(np.uint8).reshape(rows, cols, arr.dtype.itemsize)
            res[sym] = np.ascontiguousarray(bits[:, :, plane].T).view(np.int8)
        elif kind == "kv_pool":
            h0, hc = ln["head_start"], ln["head_count"]
            s0, sc = ln.get("slot_start", 0), ln.get("slot_count", shape[0])
            res[sym] = np.ascontiguousarray(arr[s0:s0 + sc, h0:h0 + hc, :].reshape(sc, -1).copy())
        elif kind == "state_dim":
            axis, start, sz = ln["axis"], ln["start"], ln["size"]
            slc = [slice(None)] * arr.ndim
            slc[axis] = slice(start, start + sz)
            res[sym] = chunked(arr[tuple(slc)], VL).copy()
        elif kind == "state_segmented":
            axis = ln["axis"]
            segs = []
            for seg_off, s0, sz in zip(ln["seg_offsets"], ln["starts"], ln["sizes"]):
                slc = [slice(None)] * arr.ndim
                slc[axis] = slice(seg_off + s0, seg_off + s0 + sz)
                segs.append(arr[tuple(slc)])
            res[sym] = chunked(np.concatenate(segs, axis=axis), VL).copy()
        else:
            raise ValueError(f"unsupported resident lineage kind '{kind}'")
    return res


def state_back(specs, res, VL, l1_text=None, verify_replicas=True, dp_rank=None):
    """The state residents back in their L0 shapes."""
    lineages = resident_lineages(l1_text)
    if not lineages:
        out = {}
        for name, shape, dt, role in specs:
            if role == "state":
                out[name] = (res[name].reshape(shape).copy() if ("pool" in name and dt == "f16")
                             else unchunked(res[name], shape, VL))
        return out

    NP = {"f32": np.float32, "f16": np.float16}
    by_origin = {}
    for sym, ln in lineages.items():
        by_origin.setdefault(ln["origin"], []).append((sym, ln))

    def _assemble(name, shape, dt, entries):
        arr = np.zeros(shape, NP[dt])
        written = {}
        for sym, ln in entries:
            kind = ln["kind"]
            if kind == "kv_pool":
                h0, hc, hd = ln["head_start"], ln["head_count"], ln["head_dim"]
                s0, sc = ln.get("slot_start", 0), ln.get("slot_count", shape[0])
                piece = res[sym].reshape(sc, hc, hd)
                for k in range(hc):
                    kh = h0 + k
                    key = (s0, sc, kh)
                    if key in written:
                        if verify_replicas:
                            assert np.array_equal(arr[s0:s0 + sc, kh:kh + 1, :].view(np.uint8),
                                                  piece[:, k:k + 1, :].view(np.uint8)), \
                                f"kv replica mismatch on {name} head {kh} slots [{s0}:{s0 + sc}] ({sym})"
                    else:
                        arr[s0:s0 + sc, kh:kh + 1, :] = piece[:, k:k + 1, :]
                        written[key] = sym
            elif kind == "state_dim":
                axis, start, sz = ln["axis"], ln["start"], ln["size"]
                sh = list(shape)
                sh[axis] = sz
                piece = unchunked(res[sym], sh, VL)
                for idx in range(sz):
                    gi = start + idx
                    dst_slc = [slice(None)] * arr.ndim
                    dst_slc[axis] = slice(gi, gi + 1)
                    src_slc = [slice(None)] * piece.ndim
                    src_slc[axis] = slice(idx, idx + 1)
                    if gi in written:
                        if verify_replicas:
                            assert np.array_equal(arr[tuple(dst_slc)].view(np.uint8),
                                                  piece[tuple(src_slc)].view(np.uint8)), \
                                f"state replica mismatch on {name} idx {gi} ({sym})"
                    else:
                        arr[tuple(dst_slc)] = piece[tuple(src_slc)]
                        written[gi] = sym
            elif kind == "state_segmented":
                axis = ln["axis"]
                sh = list(shape)
                sh[axis] = sum(ln["sizes"])
                full_shard = unchunked(res[sym], sh, VL)
                loc_off = 0
                for seg_off, s0, sz in zip(ln["seg_offsets"], ln["starts"], ln["sizes"]):
                    g0 = seg_off + s0
                    dst_slc = [slice(None)] * arr.ndim
                    dst_slc[axis] = slice(g0, g0 + sz)
                    src_slc = [slice(None)] * full_shard.ndim
                    src_slc[axis] = slice(loc_off, loc_off + sz)
                    piece = full_shard[tuple(src_slc)]
                    key = (seg_off, s0, sz)
                    if key in written:
                        if verify_replicas:
                            assert np.array_equal(arr[tuple(dst_slc)].view(np.uint8), piece.view(np.uint8)), \
                                f"segmented state replica mismatch on {name} [{g0}:{g0 + sz}] ({sym})"
                    else:
                        arr[tuple(dst_slc)] = piece
                        written[key] = sym
                    loc_off += sz
            else:
                raise ValueError(f"unsupported resident lineage kind '{kind}'")
        return arr

    out = {}
    for name, shape, dt, role in specs:
        if role != "state":
            continue
        if name not in by_origin:
            out[name] = (res[name].reshape(shape).copy() if ("pool" in name and dt == "f16")
                         else unchunked(res[name], shape, VL))
            continue
        dp_groups = {}
        dp_size = 1
        for sym, ln in by_origin[name]:
            dp_size = max(dp_size, int(ln.get("dp_size", 1)))
            dp_groups.setdefault(int(ln.get("dp_rank", 0)), []).append((sym, ln))
        if dp_size <= 1:
            out[name] = _assemble(name, shape, dt, dp_groups[0])
        elif dp_rank is not None:
            out[name] = _assemble(name, shape, dt, dp_groups[dp_rank])
        else:
            out[name] = {d: _assemble(name, shape, dt, dp_groups[d]) for d in sorted(dp_groups)}
    return out


def arg_listing(l1_text):
    from mlir import ir
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        mod = ir.Module.parse(l1_text)
        for op in mod.body.operations:
            if op.operation.name == "func.func" and "tsp_tile.args" in op.attributes:
                return [[ir.StringAttr(s).value for s in d] for d in op.attributes["tsp_tile.args"]]
    raise ValueError("no tsp_tile.args")


def l1_args(desc, args, VL, visible):
    """@tile's arguments: per listing entry, a row's vector of a runtime tensor, optional paged-window one-hots/slots,
    the attention mask (0 on the pool slots `visible(r)` gives, -inf elsewhere), the KV slot (args['slots'][r]) or
    the state slot (args['sslots'][r])."""
    out = []
    vis_by_row = {}

    def vis_of(r):
        if r not in vis_by_row:
            vis_by_row[r] = list(visible(r))
        return vis_by_row[r]

    causal_len = args.get("causal_len")
    for d in desc:
        kind, r = d[0], int(d[1])
        if kind == "mask" and len(d) == 2:
            m = np.full(VL, -np.inf, np.float32)
            m[[i for i in vis_of(r) if 0 <= i < VL]] = 0
            out.append(m)
        elif kind == "mask_cp":
            s0, cnt = int(d[3]), int(d[4])
            m = np.full(VL, -np.inf, np.float32)
            idx = [i - s0 for i in vis_of(r) if s0 <= i < s0 + cnt]
            if idx:
                m[idx] = 0
            out.append(m)
        elif kind == "mask_ring":
            c, step, rl, r_loc, cp = int(d[1]), int(d[2]), int(d[3]), int(d[4]), int(d[5])
            src_c = (c - step) % cp
            q_pos = c * r_loc + rl
            m = np.full(VL, -np.inf, np.float32)
            if causal_len is None or q_pos < int(causal_len):
                if src_c < c:
                    lim = r_loc if causal_len is None else max(0, min(r_loc, int(causal_len) - src_c * r_loc))
                    m[:lim] = 0
                elif src_c == c:
                    lim = rl + 1 if causal_len is None else max(0, min(rl + 1, int(causal_len) - src_c * r_loc))
                    m[:lim] = 0
            out.append(m)
        elif kind == "oh":
            w = int(d[2])
            vis = vis_of(r)
            oh = np.zeros(VL, np.float16)
            if w < len(vis) and vis[w] < VL:
                oh[vis[w]] = 1
            out.append(oh)
        elif kind == "wslot":
            w = int(d[2])
            vis = vis_of(r)
            out.append(int(vis[w]) if w < len(vis) else 0)
        elif len(d) == 2:                         # a per-row integer argument (slots, sslots, gslots, ...)
            out.append(int(args[kind][r]))
        else:
            i, j = int(d[2]), int(d[3])
            x = args[kind][r]
            s = core(x.shape) if x.ndim else [1]
            x = x.reshape(-1, s[-1])[i]
            v = np.zeros(VL, x.dtype)
            w = min(VL, x.shape[0] - VL * j)
            v[:w] = x[VL * j:VL * j + w]
            out.append(v)
    return out


def logits_of(outs, R, V, VL):
    ch = (V + VL - 1) // VL
    return np.stack([np.concatenate(outs[r * ch:(r + 1) * ch])[:V] for r in range(R)])
