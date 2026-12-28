"""Execute 11 custom on-chip ImageDecoder suites covering BMP, PNM, TIFF, PNG, JPEG, formats, and faults."""
import argparse
import heapq
import io
import json
from pathlib import Path
import struct
import zlib

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from PIL import Image

import compiler_device_execution as d
from worker_pool import worker_pool
from compiler_onnx_import_check import model, tensor


def rgb_to_gray(rgb):
    r = rgb[:, :, 0].astype(np.int64)
    g = rgb[:, :, 1].astype(np.int64)
    b = rgb[:, :, 2].astype(np.int64)
    y = ((19595 * r + 38470 * g + 7471 * b + 32768) >> 16).astype(np.uint8)
    return y[:, :, None]


def pad_buf(raw, total_len):
    assert len(raw) <= total_len, (len(raw), total_len)
    return np.frombuffer(raw + b"\x00" * (total_len - len(raw)), dtype=np.uint8).copy()


def encode_bmp(rgb, *, bpp=24, top_down=False, compression=0, magic=b"BM", width_ovr=None):
    H, W, _ = rgb.shape
    w_hdr = W if width_ovr is None else width_ovr
    h_hdr = -H if top_down else H
    src = rgb if top_down else rgb[::-1]
    row_bytes = (W * (bpp // 8) + 3) & ~3
    px = bytearray()
    for r in range(H):
        row = bytearray()
        for c in range(W):
            R, G, B = int(src[r, c, 0]), int(src[r, c, 1]), int(src[r, c, 2])
            if bpp == 24:
                row.extend((B, G, R))
            elif bpp == 32:
                row.extend((B, G, R, 255))
            else:
                row.extend((B, G))
        row.extend(b"\x00" * (row_bytes - len(row)))
        px.extend(row)
    off = 54
    hdr = bytearray(struct.pack("<2sIHHI", magic, off + len(px), 0, 0, off))
    hdr += struct.pack("<IiiHHIIIIII", 40, w_hdr, h_hdr, 1, bpp, compression, len(px), 2835, 2835, 0, 0)
    return bytes(hdr) + bytes(px)


def encode_pnm(img, *, magic=b"P6", maxval=255, comment=b"", width_ovr=None, height_ovr=None, pad_comment=0):
    if img.ndim == 2:
        H, W = img.shape
        payload = img.tobytes()
    else:
        H, W, _ = img.shape
        payload = img.tobytes()
    w_v = W if width_ovr is None else width_ovr
    h_v = H if height_ovr is None else height_ovr
    extra = (b"# " + b"x" * max(0, pad_comment) + b"\n") if pad_comment else b""
    hdr = magic + b"\n" + comment + extra + f"{w_v}\t{h_v}\n{maxval}\n".encode()
    return hdr + payload


def encode_tiff(img, *, endian="<", ifd_at_end=False, compression=1, photometric=2, width_ovr=None, height_ovr=None):
    if img.ndim == 2:
        H, W = img.shape
        spp = 1
        pix = (255 - img) if photometric == 0 else img
        bps_vals = (8,)
    else:
        H, W, C = img.shape
        spp = C
        pix = img
        bps_vals = (8,) * C
    px = pix.tobytes()
    w_v = W if width_ovr is None else width_ovr
    h_v = H if height_ovr is None else height_ovr
    SHORT, LONG = 3, 4

    def pack_entry(tag, ty, cnt, val):
        if ty == SHORT and cnt == 1:
            return struct.pack(endian + "HHIHH", tag, ty, cnt, val, 0)
        return struct.pack(endian + "HHII", tag, ty, cnt, val)

    n_ent = 8
    if ifd_at_end:
        strip_off = 8
        bps_off = 8 + len(px)
        if spp == 3:
            ifd_off = bps_off + 6
            extra = struct.pack(endian + "3H", *bps_vals)
        else:
            ifd_off = bps_off
            extra = b""
        buf = bytearray(struct.pack(endian + "2sHI", b"II" if endian == "<" else b"MM", 42, ifd_off))
        buf += px + extra
    else:
        ifd_off = 8
        bps_off = ifd_off + 2 + n_ent * 12 + 4
        strip_off = bps_off + (6 if spp == 3 else 0)
        buf = bytearray(struct.pack(endian + "2sHI", b"II" if endian == "<" else b"MM", 42, ifd_off))

    entries = [
        pack_entry(256, LONG, 1, w_v),
        pack_entry(257, SHORT, 1, h_v),
        pack_entry(258, SHORT, spp, bps_off if spp == 3 else 8),
        pack_entry(259, SHORT, 1, compression),
        pack_entry(262, SHORT, 1, photometric),
        pack_entry(273, LONG, 1, strip_off),
        pack_entry(277, SHORT, 1, spp),
        pack_entry(284, SHORT, 1, 1),
    ]
    ifd_bytes = struct.pack(endian + "H", n_ent) + b"".join(entries) + struct.pack(endian + "I", 0)
    if ifd_at_end:
        buf += ifd_bytes
    else:
        buf += ifd_bytes + (struct.pack(endian + "3H", *bps_vals) if spp == 3 else b"") + px
    return bytes(buf)


def _rev_bits(v, n):
    out = 0
    for _ in range(n):
        out = (out << 1) | (v & 1)
        v >>= 1
    return out


class _LsbBitWriter:
    def __init__(self):
        self.buf = bytearray()
        self.cur = 0
        self.bits = 0

    def write(self, val, n):
        for i in range(n):
            self.cur |= ((val >> i) & 1) << self.bits
            self.bits += 1
            if self.bits == 8:
                self.buf.append(self.cur)
                self.cur = 0
                self.bits = 0

    def align(self):
        if self.bits:
            self.buf.append(self.cur)
            self.cur = 0
            self.bits = 0

    def finish(self):
        self.align()
        return bytes(self.buf)


_LEN_BASE = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
]
_LEN_EXTRA = [0]*8 + [1]*4 + [2]*4 + [3]*4 + [4]*4 + [5]*4 + [0]
_DIST_BASE = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
]
_DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]
_CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]


def _lz77_tokens(data):
    out = []
    i = 0
    n = len(data)
    while i < n:
        best_len = 0
        best_dist = 0
        max_len = min(258, n - i)
        start = max(0, i - 32768)
        for j in range(i - 1, start - 1, -1):
            k = 0
            while k < max_len and data[j + k] == data[i + k]:
                k += 1
            if k >= 3 and k > best_len:
                best_len = k
                best_dist = i - j
                if k == max_len:
                    break
        if best_len >= 3:
            lsym = max(s for s, b in enumerate(_LEN_BASE) if b <= best_len)
            dsym = max(s for s, b in enumerate(_DIST_BASE) if b <= best_dist)
            out.append((257 + lsym, best_len - _LEN_BASE[lsym], dsym, best_dist - _DIST_BASE[dsym]))
            i += best_len
        else:
            out.append((data[i],))
            i += 1
    out.append((256,))
    return out


def _bounded_huff_lengths(freqs, n_syms, max_bits):
    active = [(f, s) for s, f in enumerate(freqs[:n_syms]) if f > 0]
    lens = [0] * n_syms
    if not active:
        lens[0] = 1
        return lens
    if len(active) == 1:
        lens[active[0][1]] = 1
        return lens
    heap = [(f, [s]) for f, s in active]
    heapq.heapify(heap)
    while len(heap) > 1:
        f1, a1 = heapq.heappop(heap)
        f2, a2 = heapq.heappop(heap)
        for s in a1 + a2:
            lens[s] += 1
        heapq.heappush(heap, (f1 + f2, a1 + a2))
    # Clamp depths exceeding max_bits and rebalance Kraft inequality.
    if max(lens) > max_bits:
        for s, _ in active:
            if lens[s] > max_bits:
                lens[s] = max_bits
        target = 1 << max_bits
        while sum(1 << (max_bits - lens[s]) for s in range(n_syms) if lens[s]) > target:
            cand = max((s for s in range(n_syms) if 0 < lens[s] < max_bits), key=lambda x: lens[x])
            lens[cand] += 1
        while sum(1 << (max_bits - lens[s]) for s in range(n_syms) if lens[s]) <= target - (1 << (max_bits - max_bits)):
            cands = [s for s in range(n_syms) if lens[s] > 1]
            if not cands:
                break
            moved = False
            for s in sorted(cands, key=lambda x: -lens[x]):
                cur_sum = sum(1 << (max_bits - lens[k]) for k in range(n_syms) if lens[k])
                if cur_sum + (1 << (max_bits - lens[s])) <= target:
                    lens[s] -= 1
                    moved = True
                    break
            if not moved:
                break
    return lens


def _canonical_codes(lens):
    max_b = max(lens) if lens else 0
    bl_count = [0] * (max_b + 1)
    for b in lens:
        if b:
            bl_count[b] += 1
    code = 0
    next_code = [0] * (max_b + 1)
    for bits in range(1, max_b + 1):
        code = (code + bl_count[bits - 1]) << 1
        next_code[bits] = code
    out = [None] * len(lens)
    for sym, b in enumerate(lens):
        if b:
            out[sym] = (_rev_bits(next_code[b], b), b)
            next_code[b] += 1
    return out


def _write_fixed_block(bw, data, bfinal=True, lz77=True):
    lit_lens = [8]*144 + [9]*112 + [7]*24 + [8]*8
    lit_codes = _canonical_codes(lit_lens)
    dist_codes = _canonical_codes([5]*30)
    bw.write(1 if bfinal else 0, 1)
    bw.write(1, 2)
    tokens = _lz77_tokens(data) if lz77 else [(b,) for b in data] + [(256,)]
    for tok in tokens:
        if len(tok) == 1:
            c, n = lit_codes[tok[0]]
            bw.write(c, n)
        else:
            lsym, lex, dsym, dex = tok
            c, n = lit_codes[lsym]
            bw.write(c, n)
            bw.write(lex, _LEN_EXTRA[lsym - 257])
            c, n = dist_codes[dsym]
            bw.write(c, n)
            bw.write(dex, _DIST_EXTRA[dsym])


def _write_stored_block(bw, data, bfinal=True):
    bw.write(1 if bfinal else 0, 1)
    bw.write(0, 2)
    bw.align()
    n = len(data)
    bw.write(n, 16)
    bw.write(n ^ 0xFFFF, 16)
    for b in data:
        bw.write(b, 8)


def _rle_code_lengths(all_lens):
    out = []
    i = 0
    n = len(all_lens)
    while i < n:
        v = all_lens[i]
        j = i + 1
        while j < n and all_lens[j] == v:
            j += 1
        run = j - i
        if v == 0:
            while run >= 11:
                take = min(138, run)
                out.append((18, 7, take - 11))
                run -= take
            while run >= 3:
                take = min(10, run)
                out.append((17, 3, take - 3))
                run -= take
            for _ in range(run):
                out.append((0, 0, 0))
        else:
            out.append((v, 0, 0))
            run -= 1
            while run >= 3:
                take = min(6, run)
                out.append((16, 2, take - 3))
                run -= take
            for _ in range(run):
                out.append((v, 0, 0))
        i = j
    return out


def _write_dynamic_block(bw, data, bfinal=True):
    tokens = _lz77_tokens(data)
    lit_freq = [0] * 286
    dist_freq = [0] * 30
    for tok in tokens:
        lit_freq[tok[0]] += 1
        if len(tok) == 4:
            dist_freq[tok[2]] += 1
    hlit = max(257, max(i for i, f in enumerate(lit_freq) if f > 0) + 1)
    hdist = max(1, max((i for i, f in enumerate(dist_freq) if f > 0), default=0) + 1)
    lit_lens = _bounded_huff_lengths(lit_freq, hlit, 15)
    dist_lens = _bounded_huff_lengths(dist_freq, hdist, 15)
    lit_codes = _canonical_codes(lit_lens)
    dist_codes = _canonical_codes(dist_lens)

    rle = _rle_code_lengths(lit_lens + dist_lens)
    cl_freq = [0] * 19
    for sym, _, _ in rle:
        cl_freq[sym] += 1
    cl_lens = _bounded_huff_lengths(cl_freq, 19, 7)
    hclen = 19
    while hclen > 4 and cl_lens[_CL_ORDER[hclen - 1]] == 0:
        hclen -= 1
    cl_codes = _canonical_codes(cl_lens)

    bw.write(1 if bfinal else 0, 1)
    bw.write(2, 2)
    bw.write(hlit - 257, 5)
    bw.write(hdist - 1, 5)
    bw.write(hclen - 4, 4)
    for k in range(hclen):
        bw.write(cl_lens[_CL_ORDER[k]], 3)
    for sym, ex_bits, ex_val in rle:
        c, n = cl_codes[sym]
        bw.write(c, n)
        if ex_bits:
            bw.write(ex_val, ex_bits)
    for tok in tokens:
        if len(tok) == 1:
            c, n = lit_codes[tok[0]]
            bw.write(c, n)
        else:
            lsym, lex, dsym, dex = tok
            c, n = lit_codes[lsym]
            bw.write(c, n)
            bw.write(lex, _LEN_EXTRA[lsym - 257])
            c, n = dist_codes[dsym]
            bw.write(c, n)
            bw.write(dex, _DIST_EXTRA[dsym])


def encode_png(img, *, mode="fixed", filters=None, split_idat=1, ancillary_text=False,
               bad_fcheck=False, bad_adler=False, bad_filter=None, width_ovr=None):
    if img.ndim == 2:
        H, W = img.shape
        ct, bpp = 0, 1
        raw_img = img
    else:
        H, W, _ = img.shape
        ct, bpp = 2, 3
        raw_img = img
    if filters is None:
        filters = [0] * H
    assert len(filters) == H
    stride = W * bpp
    filtered = bytearray()
    prev = bytes(stride)
    for r in range(H):
        row = raw_img[r].tobytes()
        f = filters[r] if bad_filter is None or r != 0 else bad_filter
        filtered.append(f & 0xFF)
        f_op = filters[r]
        for x in range(stride):
            val = row[x]
            a = row[x - bpp] if x >= bpp else 0
            b = prev[x]
            c = prev[x - bpp] if x >= bpp else 0
            if f_op == 0:
                pred = 0
            elif f_op == 1:
                pred = a
            elif f_op == 2:
                pred = b
            elif f_op == 3:
                pred = (a + b) >> 1
            else:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            filtered.append((val - pred) & 0xFF)
        prev = row

    raw_bytes = bytes(filtered)
    bw = _LsbBitWriter()
    if mode == "stored":
        _write_stored_block(bw, raw_bytes, bfinal=True)
    elif mode == "fixed":
        _write_fixed_block(bw, raw_bytes, bfinal=True, lz77=True)
    elif mode == "dynamic":
        _write_dynamic_block(bw, raw_bytes, bfinal=True)
    elif mode == "stored_then_fixed":
        cut = min(len(raw_bytes), 2 * (1 + stride))
        _write_stored_block(bw, raw_bytes[:cut], bfinal=False)
        _write_fixed_block(bw, raw_bytes[cut:], bfinal=True, lz77=True)
    else:
        raise ValueError(mode)

    adler = zlib.adler32(raw_bytes) & 0xFFFFFFFF
    if bad_adler:
        adler ^= 1
    flg = 0x02 if bad_fcheck else 0x01
    zstream = bytes([0x78, flg]) + bw.finish() + struct.pack(">I", adler)
    if not bad_fcheck and not bad_adler and bad_filter is None:
        if mode == "dynamic":
            assert ((zstream[2] >> 1) & 3) == 2
        assert zlib.decompress(zstream) == raw_bytes

    def chunk(ctype, data):
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    w_v = W if width_ovr is None else width_ovr
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    out += chunk(b"IHDR", struct.pack(">IIBBBBB", w_v, H, 8, ct, 0, 0, 0))
    if ancillary_text:
        out += chunk(b"tEXt", b"Software\x00tspc-test")
    part = max(1, (len(zstream) + split_idat - 1) // split_idat)
    for k in range(split_idat):
        seg = zstream[k * part : (k + 1) * part]
        if seg:
            out += chunk(b"IDAT", seg)
    out += chunk(b"IEND", b"")
    return bytes(out)


def encode_jpeg_pil(img, *, subsampling=2, quality=85, progressive=False, combine_tables=False, width_ovr=None):
    buf = io.BytesIO()
    if img.ndim == 2:
        Image.fromarray(img, "L").save(buf, format="JPEG", quality=quality, progressive=progressive)
    else:
        Image.fromarray(img, "RGB").save(buf, format="JPEG", subsampling=subsampling, quality=quality,
                                         progressive=progressive)
    raw = buf.getvalue()
    if not combine_tables and width_ovr is None:
        return raw
    pos = 2
    dqts = []
    dhts = []
    out = bytearray(raw[:2])
    while pos < len(raw):
        assert raw[pos] == 0xFF
        m = raw[pos + 1]
        if m == 0xD9:
            out += raw[pos : pos + 2]
            break
        slen = struct.unpack(">H", raw[pos + 2 : pos + 4])[0]
        seg = bytearray(raw[pos + 4 : pos + 2 + slen])
        if m == 0xDB and combine_tables:
            dqts.append(bytes(seg))
        elif m == 0xC4 and combine_tables:
            dhts.append(bytes(seg))
        elif m in (0xC0, 0xC2):
            if width_ovr is not None:
                seg[3:5] = struct.pack(">H", width_ovr)
            out += struct.pack(">BBH", 0xFF, m, len(seg) + 2) + seg
        elif m == 0xDA:
            if dqts:
                all_dqt = b"".join(dqts)
                out += struct.pack(">BBH", 0xFF, 0xDB, len(all_dqt) + 2) + all_dqt
            if dhts:
                all_dht = b"".join(dhts)
                out += struct.pack(">BBH", 0xFF, 0xC4, len(all_dht) + 2) + all_dht
            out += raw[pos:]
            break
        else:
            out += struct.pack(">BBH", 0xFF, m, len(seg) + 2) + seg
        pos += 2 + slen
    return bytes(out)


def decode_jpeg_ref(raw):
    with Image.open(io.BytesIO(raw)) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def make_pattern(H, W, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)


def population():
    st = {"success": 0, "invalid_shape": 2}

    # 1. BMP 24-bit: non-4-aligned width (5x4 -> stride 16, pad byte), bottom-up vs top-down, RGB/BGR/Gray, faults
    img1 = make_pattern(4, 5, 11)
    g1 = model(
        [
            h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB"),
            h.make_node("ImageDecoder", ["raw"], ["bgr"], pixel_format="BGR"),
            h.make_node("ImageDecoder", ["raw"], ["gray"], pixel_format="Grayscale"),
        ],
        [tensor("raw", [128], T.UINT8)],
        [tensor("rgb", [4, 5, 3], T.UINT8), tensor("bgr", [4, 5, 3], T.UINT8), tensor("gray", [4, 5, 1], T.UINT8)],
        version=20,
    )
    ref1 = {"rgb": img1, "bgr": img1[:, :, ::-1].copy(), "gray": rgb_to_gray(img1)}
    samples1 = [
        ({"raw": pad_buf(encode_bmp(img1, top_down=False), 128)}, ref1, 0),
        ({"raw": pad_buf(encode_bmp(img1, top_down=True), 128)}, ref1, 0),
        ({"raw": pad_buf(encode_bmp(img1, magic=b"XX"), 128)}, ref1, 2),
        ({"raw": pad_buf(encode_bmp(img1, width_ovr=6), 128)}, ref1, 2),
        ({"raw": pad_buf(encode_bmp(img1, compression=1), 128)}, ref1, 2),
    ]
    yield "bmp-24bit-stride-orientation-formats-faults", g1, st, samples1

    # 2. BMP 32-bit BGRA bottom-up & top-down + bad 16bpp fault
    img2 = make_pattern(3, 4, 22)
    g2 = model(
        [
            h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB"),
            h.make_node("ImageDecoder", ["raw"], ["bgr"], pixel_format="BGR"),
        ],
        [tensor("raw", [110], T.UINT8)],
        [tensor("rgb", [3, 4, 3], T.UINT8), tensor("bgr", [3, 4, 3], T.UINT8)],
        version=20,
    )
    ref2 = {"rgb": img2, "bgr": img2[:, :, ::-1].copy()}
    samples2 = [
        ({"raw": pad_buf(encode_bmp(img2, bpp=32, top_down=False), 110)}, ref2, 0),
        ({"raw": pad_buf(encode_bmp(img2, bpp=32, top_down=True), 110)}, ref2, 0),
        ({"raw": pad_buf(encode_bmp(img2, bpp=16), 110)}, ref2, 2),
    ]
    yield "bmp-32bit-bgra-and-bad-bpp", g2, st, samples2

    # 3. PNM P6 RGB with comments & tab whitespace + exact-fit & fault checks
    img3 = make_pattern(4, 6, 33)
    g3 = model(
        [
            h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB"),
            h.make_node("ImageDecoder", ["raw"], ["bgr"], pixel_format="BGR"),
            h.make_node("ImageDecoder", ["raw"], ["gray"], pixel_format="Grayscale"),
        ],
        [tensor("raw", [102], T.UINT8)],
        [tensor("rgb", [4, 6, 3], T.UINT8), tensor("bgr", [4, 6, 3], T.UINT8), tensor("gray", [4, 6, 1], T.UINT8)],
        version=20,
    )
    ref3 = {"rgb": img3, "bgr": img3[:, :, ::-1].copy(), "gray": rgb_to_gray(img3)}
    p6_short = encode_pnm(img3, comment=b"# c1\n")
    pad_len = 102 - len(p6_short) - 3
    p6_exact = encode_pnm(img3, comment=b"# c1\n", pad_comment=pad_len)
    assert len(p6_exact) == 102
    samples3 = [
        ({"raw": pad_buf(p6_exact, 102)}, ref3, 0),
        ({"raw": pad_buf(p6_short, 102)}, ref3, 0),
        ({"raw": pad_buf(encode_pnm(img3, maxval=254), 102)}, ref3, 2),
        ({"raw": pad_buf(encode_pnm(img3, height_ovr=5), 102)}, ref3, 2),
    ]
    yield "pnm-p6-comments-whitespace-and-faults", g3, st, samples3

    # 4. PNM P5 Grayscale -> Grayscale and Grayscale -> RGB replication + truncated payload fault
    gray4 = np.arange(16, dtype=np.uint8).reshape(4, 4) * 15
    g4 = model(
        [
            h.make_node("ImageDecoder", ["raw"], ["g"], pixel_format="Grayscale"),
            h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB"),
        ],
        [tensor("raw", [32], T.UINT8)],
        [tensor("g", [4, 4, 1], T.UINT8), tensor("rgb", [4, 4, 3], T.UINT8)],
        version=20,
    )
    ref4 = {"g": gray4[:, :, None].copy(), "rgb": np.repeat(gray4[:, :, None], 3, axis=2)}
    samples4 = [
        ({"raw": pad_buf(encode_pnm(gray4, magic=b"P5"), 32)}, ref4, 0),
        ({"raw": pad_buf(encode_pnm(gray4, magic=b"P5", comment=b"# too long header pushes payload past 32\n")[:32], 32)}, ref4, 2),
    ]
    yield "pnm-p5-grayscale-and-rgb", g4, st, samples4

    # 5. TIFF II (start IFD) & MM (end IFD) & Grayscale WhiteIsZero->RGB on single ELF + compression/shape faults
    img5 = make_pattern(3, 4, 55)
    gray5 = make_pattern(3, 4, 56)[:, :, 0]
    g5 = model(
        [h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB")],
        [tensor("raw", [200], T.UINT8)],
        [tensor("rgb", [3, 4, 3], T.UINT8)],
        version=20,
    )
    samples5 = [
        ({"raw": pad_buf(encode_tiff(img5, endian="<", ifd_at_end=False), 200)}, {"rgb": img5}, 0),
        ({"raw": pad_buf(encode_tiff(img5, endian=">", ifd_at_end=True), 200)}, {"rgb": img5}, 0),
        ({"raw": pad_buf(encode_tiff(gray5, endian=">", ifd_at_end=True, photometric=0), 200)},
         {"rgb": np.repeat(gray5[:, :, None], 3, axis=2)}, 0),
        ({"raw": pad_buf(encode_tiff(img5, compression=5), 200)}, {"rgb": img5}, 2),
        ({"raw": pad_buf(encode_tiff(img5, height_ovr=4), 200)}, {"rgb": img5}, 2),
    ]
    yield "tiff-le-be-ifd-positions-gray-and-faults", g5, st, samples5

    # 6. Multi-format runtime dispatch on a single ELF (BMP + PNM + TIFF + invalid magic)
    img6a = make_pattern(4, 4, 61)
    img6b = make_pattern(4, 4, 62)
    img6c = make_pattern(4, 4, 63)
    g6 = model(
        [h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB")],
        [tensor("raw", [200], T.UINT8)],
        [tensor("rgb", [4, 4, 3], T.UINT8)],
        version=20,
    )
    samples6 = [
        ({"raw": pad_buf(encode_bmp(img6a), 200)}, {"rgb": img6a}, 0),
        ({"raw": pad_buf(encode_pnm(img6b, comment=b"# runtime pnm\n"), 200)}, {"rgb": img6b}, 0),
        ({"raw": pad_buf(encode_tiff(img6c, endian=">"), 200)}, {"rgb": img6c}, 0),
        ({"raw": np.arange(200, dtype=np.uint8)}, {"rgb": img6a}, 2),
    ]
    yield "image-multiformat-runtime-dispatch", g6, st, samples6

    # 7. PNG Stored, Fixed, Dynamic (CL RLE), all 5 filters, multiple IDAT + tEXt, RGB/BGR/Grayscale, faults
    img7 = make_pattern(6, 8, 71)
    g7 = model(
        [
            h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB"),
            h.make_node("ImageDecoder", ["raw"], ["bgr"], pixel_format="BGR"),
            h.make_node("ImageDecoder", ["raw"], ["gray"], pixel_format="Grayscale"),
        ],
        [tensor("raw", [320], T.UINT8)],
        [tensor("rgb", [6, 8, 3], T.UINT8), tensor("bgr", [6, 8, 3], T.UINT8), tensor("gray", [6, 8, 1], T.UINT8)],
        version=20,
    )
    ref7 = {"rgb": img7, "bgr": img7[:, :, ::-1].copy(), "gray": rgb_to_gray(img7)}
    all_filters = [0, 1, 2, 3, 4, 4]
    samples7 = [
        ({"raw": pad_buf(encode_png(img7, mode="stored", filters=[0]*6), 320)}, ref7, 0),
        ({"raw": pad_buf(encode_png(img7, mode="fixed", filters=all_filters), 320)}, ref7, 0),
        ({"raw": pad_buf(encode_png(img7, mode="dynamic", filters=all_filters, split_idat=2, ancillary_text=True), 320)}, ref7, 0),
        ({"raw": pad_buf(encode_png(img7, mode="stored", bad_fcheck=True), 320)}, ref7, 2),
        ({"raw": pad_buf(encode_png(img7, mode="fixed", bad_adler=True), 320)}, ref7, 2),
        ({"raw": pad_buf(encode_png(img7, mode="fixed", bad_filter=5), 320)}, ref7, 2),
        ({"raw": pad_buf(encode_png(img7, mode="fixed", width_ovr=7), 320)}, ref7, 2),
    ]
    yield "png-stored-fixed-dynamic-filters-and-faults", g7, st, samples7

    # 8. PNG Grayscale (ct=0) with overlapping dist=1 RLE LZ77, row dist=9 LZ77, multi-block Stored->Fixed
    gray8 = np.zeros((8, 8), dtype=np.uint8)
    for r in range(8):
        gray8[r, :] = (r * 29 + 17) & 0xFF
    gray8[3, :] = gray8[2, :]
    gray8[5, 4] = 99
    g8 = model(
        [
            h.make_node("ImageDecoder", ["raw"], ["g"], pixel_format="Grayscale"),
            h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB"),
        ],
        [tensor("raw", [160], T.UINT8)],
        [tensor("g", [8, 8, 1], T.UINT8), tensor("rgb", [8, 8, 3], T.UINT8)],
        version=20,
    )
    ref8 = {"g": gray8[:, :, None].copy(), "rgb": np.repeat(gray8[:, :, None], 3, axis=2)}
    samples8 = [
        ({"raw": pad_buf(encode_png(gray8, mode="fixed", filters=[0]*8), 160)}, ref8, 0),
        ({"raw": pad_buf(encode_png(gray8, mode="stored_then_fixed", filters=[0, 1, 2, 3, 4, 0, 1, 2]), 160)}, ref8, 0),
        ({"raw": pad_buf(encode_png(gray8, mode="fixed")[:30], 160)}, ref8, 2),
    ]
    yield "png-grayscale-multiblock-and-lz77-overlap", g8, st, samples8

    # 9. JPEG 4:2:0 (with FF 00 stuffing), 4:4:4 (combined DQT/DHT markers), 4:2:2, RGB/BGR/Gray, faults
    img9 = make_pattern(16, 16, 118)
    jpg_420 = encode_jpeg_pil(img9, subsampling=2, quality=90)
    assert b"\xff\x00" in jpg_420
    jpg_444 = encode_jpeg_pil(img9, subsampling=0, quality=85, combine_tables=True)
    jpg_422 = encode_jpeg_pil(img9, subsampling=1, quality=85)
    jpg_prog = encode_jpeg_pil(img9, subsampling=2, quality=85, progressive=True)
    jpg_badw = encode_jpeg_pil(img9, subsampling=2, quality=85, width_ovr=15)
    g9 = model(
        [
            h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB"),
            h.make_node("ImageDecoder", ["raw"], ["bgr"], pixel_format="BGR"),
            h.make_node("ImageDecoder", ["raw"], ["gray"], pixel_format="Grayscale"),
        ],
        [tensor("raw", [1100], T.UINT8)],
        [tensor("rgb", [16, 16, 3], T.UINT8), tensor("bgr", [16, 16, 3], T.UINT8), tensor("gray", [16, 16, 1], T.UINT8)],
        version=20,
    )
    def ref_from_jpg(raw):
        rgb = decode_jpeg_ref(raw)
        return {"rgb": rgb, "bgr": rgb[:, :, ::-1].copy(), "gray": rgb_to_gray(rgb)}
    samples9 = [
        ({"raw": pad_buf(jpg_420, 1100)}, ref_from_jpg(jpg_420), 0),
        ({"raw": pad_buf(jpg_444, 1100)}, ref_from_jpg(jpg_444), 0),
        ({"raw": pad_buf(jpg_422, 1100)}, ref_from_jpg(jpg_422), 0),
        ({"raw": pad_buf(jpg_prog, 1100)}, ref_from_jpg(jpg_420), 2),
        ({"raw": pad_buf(jpg_badw, 1100)}, ref_from_jpg(jpg_420), 2),
        ({"raw": np.arange(1100, dtype=np.uint8)}, ref_from_jpg(jpg_420), 2),
    ]
    yield "jpeg-420-444-422-stuffed-combined-and-faults", g9, st, samples9

    # 10. JPEG non-multiple-of-8 (10x12) Grayscale 1-component and Color 4:2:0 on single ELF
    gray10 = make_pattern(10, 12, 101)[:, :, 0]
    color10 = make_pattern(10, 12, 102)
    jpg_10g = encode_jpeg_pil(gray10, quality=85)
    jpg_10c = encode_jpeg_pil(color10, subsampling=2, quality=85)
    g10 = model(
        [
            h.make_node("ImageDecoder", ["raw"], ["g"], pixel_format="Grayscale"),
            h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB"),
        ],
        [tensor("raw", [832], T.UINT8)],
        [tensor("g", [10, 12, 1], T.UINT8), tensor("rgb", [10, 12, 3], T.UINT8)],
        version=20,
    )
    dec10g = decode_jpeg_ref(jpg_10g)
    dec10c = decode_jpeg_ref(jpg_10c)
    samples10 = [
        ({"raw": pad_buf(jpg_10g, 832)}, {"g": dec10g[:, :, :1].copy(), "rgb": dec10g}, 0),
        ({"raw": pad_buf(jpg_10c, 832)}, {"g": rgb_to_gray(dec10c), "rgb": dec10c}, 0),
        ({"raw": pad_buf(b"BADJPEG" + jpg_10g[7:], 832)}, {"g": dec10g[:, :, :1].copy(), "rgb": dec10g}, 2),
    ]
    yield "jpeg-grayscale-1comp-and-nonmul8", g10, st, samples10

    # 11. 5-codec runtime dispatch on a single ELF (BMP + PNM + TIFF + PNG + JPEG + invalid magic)
    img11a = make_pattern(8, 8, 111)
    img11b = make_pattern(8, 8, 112)
    img11c = make_pattern(8, 8, 113)
    img11d = make_pattern(8, 8, 114)
    img11e = make_pattern(8, 8, 115)
    jpg11e = encode_jpeg_pil(img11e, subsampling=2, quality=85)
    g11 = model(
        [h.make_node("ImageDecoder", ["raw"], ["rgb"], pixel_format="RGB")],
        [tensor("raw", [768], T.UINT8)],
        [tensor("rgb", [8, 8, 3], T.UINT8)],
        version=20,
    )
    samples11 = [
        ({"raw": pad_buf(encode_bmp(img11a), 768)}, {"rgb": img11a}, 0),
        ({"raw": pad_buf(encode_pnm(img11b, comment=b"# 5codec\n"), 768)}, {"rgb": img11b}, 0),
        ({"raw": pad_buf(encode_tiff(img11c, endian=">"), 768)}, {"rgb": img11c}, 0),
        ({"raw": pad_buf(encode_png(img11d, mode="fixed", filters=[4]*8), 768)}, {"rgb": img11d}, 0),
        ({"raw": pad_buf(jpg11e, 768)}, {"rgb": decode_jpeg_ref(jpg11e)}, 0),
        ({"raw": np.arange(768, dtype=np.uint8)}, {"rgb": img11a}, 2),
    ]
    yield "image-multiformat-5codecs-dispatch", g11, st, samples11


def check_one(task):
    item_idx, tool_paths, name, blob, codes, samples, profile, mode = task
    tools = argparse.Namespace(driver=Path(tool_paths[0]), opt=Path(tool_paths[1]), sched=Path(tool_paths[2]))
    row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(blob), runs=[])
    try:
        elf, manifest, info = d.compile_program(tools, profile, mode, blob)
        row.update(info)
        for s_idx, (feeds, ref, req_status) in enumerate(samples):
            res = d.execute(profile, elf, manifest, feeds, ref, req_status, codes)
            row["runs"].append(dict(sample=s_idx, status=res["status"], cycles=res["cycles"],
                                    observed=res.get("observed")))
    except (AssertionError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        row["failure"] = str(exc)[:700]
    return item_idx, row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=20)
    args = parser.parse_args()
    items = list(population())
    tool_paths = (str(args.driver), str(args.opt), str(args.sched))
    tasks = []
    for idx, (name, graph, codes, samples) in enumerate(items):
        onnx.checker.check_model(graph, full_check=True)
        blob = graph.SerializeToString(deterministic=True)
        for profile in d.PROFILES:
            for mode in ("mandatory", "selected"):
                tasks.append((idx, tool_paths, name, blob, codes, samples, profile, mode))
    grouped = [[] for _ in range(len(items))]
    # The JPEG graph needs 5.2 GB: 4 GB for its schedule in this process and the rest in the scheduler.
    with worker_pool(args.jobs, "fork", memory=11 << 29) as pool:
        for idx, row in pool.map(check_one, tasks):
            grouped[idx].append(row)
    rows = []
    for idx, group in enumerate(grouped):
        if all("failure" not in r for r in group):
            ref_runs = [u.get("observed") for u in group[0]["runs"]]
            for r in group[1:]:
                assert [u.get("observed") for u in r["runs"]] == ref_runs, (items[idx][0], r["id"])
        rows.extend(group)
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len(items) == 11 and len(rows) == len(items) * d.VARIANTS_PER_CASE
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
