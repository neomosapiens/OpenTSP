"""tsp_tile (L1) semantics, executable: the reference every lowering below L1 must match bit for bit.

Values are vectors of the profile's 320 lanes (`VL`), numpy arrays of float32 / float16. A logical
vector of n < 320 elements occupies lanes 0..n-1 and its other lanes are +0 (the canonical form the
lowering keeps). The arithmetic is the TSP's (opentsp-arch-spec microarchitecture.md §5-§7):

- lanewise f32/f16: IEEE round to nearest even, subnormals kept, one canonical NaN; maxNum/minNum;
  exp, rsqrt, tanh, log correctly rounded (OpenTSP's numpy twin `opentsp_tools.programs.numerics`,
  with its exact fallback). L1 uses MLIR `arith`/`math` ops on `vector<320xT>` with these semantics.
- matvec: the MXM f16 dot product, exact sum of exact products rounded once to f32, over all 320
  input lanes of an installed 160 x 320 block (rows beyond the block's are zero lanes).
- reduce: the VXM superlane fold (lane 16g = fold of lanes 16g..16g+15 ascending; others zero).
- shift / permute / distribute: the SXM lane moves (zero fill; masked entries zero).
- reduce_bcast: a whole-vector fold with bit-identical results in every lane, defined as the fixed
  sequence below (so its float order is part of the semantics and the L3 lowering reproduces it).

Requires OpenTSP's python packages on the path (`opentsp_tools`, `opentsp_reference`).
"""
import numpy as np

from tspc import machine

SL = 16                      # lanes per superlane
_PROFILE_FIELDS = {"VL": "vlanes", "MXM_COLS": "vlanes", "MXM_ROWS": "f16_rows", "MXM_FP8_ROWS": "mxm_rows"}


def _numerics():
    """Import OpenTSP's numeric reference lazily so pure layout/control-plane paths stay SDK-free."""
    from opentsp_tools.programs import numerics
    return numerics


def __getattr__(name):
    if name in _PROFILE_FIELDS:
        return getattr(machine.get(), _PROFILE_FIELDS[name])
    if name == "N":
        return _numerics()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
F32, F16, E4M3, I8, I32 = "f32", "f16", "e4m3", "i8", "i32"


def from_bits(a, dtype):
    """Per-lane low bits, with no floating arithmetic or NaN conversion."""
    a = np.asarray(a)
    if a.dtype != np.int32 or dtype not in (F16, F32):
        raise ValueError('from_bits requires I32 source and f16/f32 destination')
    if dtype == F32:
        return a.copy().view(np.float32)
    return a.astype(np.uint16).view(np.float16)


def _build_e4m3_table():
    vals = np.empty(256, dtype=np.float64)
    for u in range(256):
        neg = (u >> 7) & 1
        ex = (u >> 3) & 0xF
        fr = u & 0x7
        if ex == 15 and fr == 7:
            vals[u] = np.nan
        elif ex == 0 and fr == 0:
            vals[u] = -0.0 if neg else 0.0
        elif ex == 0:
            vals[u] = (-1.0 if neg else 1.0) * (fr * (2.0 ** -9))
        else:
            vals[u] = (-1.0 if neg else 1.0) * ((8 + fr) * (2.0 ** (ex - 10)))
    return vals


_E4M3_TO_F64 = _build_e4m3_table()
_E4M3_POS_VALS = _E4M3_TO_F64[:127]
_E4M3_POS_MIDS = 0.5 * (_E4M3_POS_VALS[:-1] + _E4M3_POS_VALS[1:])


def zeros(dt=F32):
    vl = machine.get().vlanes
    if dt == E4M3:
        return np.zeros(vl, np.uint8)
    return np.zeros(vl, {F32: np.float32, F16: np.float16, I8: np.int8, I32: np.int32}[dt])


def vec(values, dt=F32):
    """A vector holding `values` in lanes 0..n-1, zero elsewhere."""
    v = zeros(dt)
    v[:len(values)] = values
    return v


# ---- VXM lanewise --------------------------------------------------------------------------------
def add(a, b, dt=F32):
    return _numerics().binary("add", dt, a, b)


def sub(a, b, dt=F32):
    return _numerics().binary("sub", dt, a, b)


def mul(a, b, dt=F32):
    return _numerics().binary("mul", dt, a, b)


def maxnum(a, b, dt=F32):
    return _numerics().binary("max", dt, a, b)


def minnum(a, b, dt=F32):
    return _numerics().binary("min", dt, a, b)


def exp(a, dt=F32):
    return _numerics().transcendental("exp", dt, a)


def rsqrt(a, dt=F32):
    return _numerics().transcendental("rsqrt", dt, a)


def tanh(a, dt=F32):
    return _numerics().transcendental("tanh", dt, a)


def log(a, dt=F32):
    return _numerics().transcendental("log", dt, a)


def to_f16(a):
    return _numerics().convert(F32, F16, a)


def to_f32(a):
    return _numerics().convert(F16, F32, a)


def to_e4m3(a, src_dt=F32):
    """Exact OpenTSP FMT_E4M3 conversion: RNE rounding, saturation of overflow/+-inf to +-448, NaN -> 0x7f."""
    dt = np.uint8 if src_dt == E4M3 else (np.float16 if src_dt == F16 else np.float32)
    arr = np.asarray(a)
    if src_dt == E4M3 or arr.dtype == np.uint8:
        return np.asarray(arr, np.uint8).copy()
    x = np.asarray(arr, dt).astype(np.float64)
    sign = np.where(np.signbit(x), np.uint8(0x80), np.uint8(0x00))
    ax = np.abs(x)
    idx = np.searchsorted(_E4M3_POS_MIDS, ax, side="left")
    in_range = idx < 126
    tie = np.zeros_like(in_range)
    tie[in_range] = ax[in_range] == _E4M3_POS_MIDS[idx[in_range]]
    idx = np.where(tie & ((idx & 1) == 1), idx + 1, idx)
    out = (sign | idx.astype(np.uint8)).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(0x7F), out)


def from_e4m3(a, dst_dt=F32):
    """Decode E4M3 uint8 bytes to canonical f32 or f16."""
    vals = _E4M3_TO_F64[np.asarray(a, np.uint8)]
    if dst_dt == E4M3:
        return np.asarray(a, np.uint8).copy()
    raw = vals.astype(np.float16 if dst_dt == F16 else np.float32)
    return _numerics().canon(raw)


def convert(src_dt, dst_dt, a):
    if src_dt in (I8, I32) or dst_dt in (I8, I32):
        if src_dt == E4M3:
            return _numerics().convert(F32, dst_dt, _E4M3_TO_F64[np.asarray(a, np.uint8)].astype(np.float32))
        if dst_dt == E4M3:
            return to_e4m3(a, src_dt)
        return _numerics().convert(src_dt, dst_dt, a)
    if src_dt == dst_dt:
        if src_dt == E4M3:
            return np.asarray(a, np.uint8).copy()
        return _numerics().canon(np.asarray(a, np.float16 if dst_dt == F16 else np.float32))
    if dst_dt == E4M3:
        return to_e4m3(a, src_dt)
    if src_dt == E4M3:
        return from_e4m3(a, dst_dt)
    return _numerics().convert(src_dt, dst_dt, a)


def select(mask, a, b, dt=F32):
    """mask lane true (nonzero) -> a, else b (VXM select)."""
    return _numerics().select(dt, a, b, mask)


# ---- MXM ---------------------------------------------------------------------------------------------
def matvec_e4m3(block, x8):
    """block: (rows <= mxm.rows, cols <= vlanes) e4m3 uint8, x8: vlanes e4m3 uint8 -> vlanes f32."""
    b_arr = np.asarray(block, np.uint8)
    rows, cols = b_arr.shape
    profile = machine.get()
    assert rows <= profile.mxm_rows and cols <= profile.vlanes
    w = np.zeros((rows, profile.vlanes), np.uint8)
    w[:, :cols] = b_arr
    xv = np.asarray(x8, np.uint8)
    assert xv.shape == (profile.vlanes,)
    wf = _E4M3_TO_F64[w]
    xf = _E4M3_TO_F64[xv]
    w_nan = ((w & 0x7F) == 0x7F).any(axis=-1)
    x_nan = ((xv & 0x7F) == 0x7F).any()
    any_nan = w_nan | x_nan
    with np.errstate(all="ignore"):
        s = (wf * xf[None, :]).sum(axis=-1)
    is_zero = (~any_nan) & (s == 0.0)
    prod_zero = ((w & 0x7F) == 0) | ((xv[None, :] & 0x7F) == 0)
    all_neg_zero = (((w >> 7) ^ (xv[None, :] >> 7)) == 1).all(axis=-1)
    neg_zero = is_zero & prod_zero.all(axis=-1) & all_neg_zero
    r32 = s.astype(np.float32)
    r32 = np.where(is_zero, np.where(neg_zero, np.float32(-0.0), np.float32(0.0)), r32)
    numerics = _numerics()
    r32 = np.where(any_nan, numerics.from_bits(np.uint32(numerics.CNAN[F32]), F32), r32)
    out = zeros(F32)
    out[:rows] = numerics.canon(r32)
    return out


def matvec(block, x16):
    """block: (rows <= 160, cols <= 320) f16 or (rows <= 320, cols <= 320) e4m3, x: 320 lanes -> 320 f32 lanes."""
    b_arr = np.asarray(block)
    x_arr = np.asarray(x16)
    if b_arr.dtype == np.int8 and x_arr.dtype == np.int8:
        rows, cols = b_arr.shape
        profile = machine.get()
        if rows > profile.mxm_rows or cols > profile.vlanes or x_arr.shape != (profile.vlanes,):
            raise ValueError('integer MXM block exceeds the profile geometry')
        out = zeros(I32)
        out[:rows] = (b_arr.astype(np.int64) @ x_arr[:cols].astype(np.int64)).astype(np.int32)
        return out
    if b_arr.dtype == np.uint8 or x_arr.dtype == np.uint8:
        return matvec_e4m3(b_arr, x_arr)
    rows, cols = b_arr.shape
    profile = machine.get()
    assert rows <= profile.f16_rows and cols <= profile.vlanes
    w = np.zeros((rows, profile.vlanes), np.float16)
    w[:, :cols] = b_arr
    out = zeros(F32)
    out[:rows] = _numerics().dot_f16(w, np.asarray(x_arr, np.float16), lanes=profile.vlanes)
    return out


# ---- SXM / VXM lane structure ---------------------------------------------------------------------
def reduce(kind, a, dt=F32):
    return _numerics().reduce({"add": "add", "max": "max"}[kind], dt, a)


def shift(a, n):
    """Lanes move up by n (n > 0) or down by -n, zero fill."""
    out = np.zeros_like(a)
    vl = machine.get().vlanes
    if n >= vl or n <= -vl:
        return out
    if n >= 0:
        out[n:] = a[:vl - n]
    else:
        out[:vl + n] = a[-n:]
    return out


def permute(a, lane_map):
    """out[l] = a[map[l]], or 0 where map[l] >= VL; the entries below VL are distinct (bijective)."""
    m = np.asarray(lane_map)
    live = m < machine.get().vlanes
    assert len(set(m[live].tolist())) == live.sum(), "a Permute map must be bijective on its live entries"
    out = np.zeros_like(a)
    out[live] = a[m[live]]
    return out


def distribute_first(a):
    """Every lane of a superlane takes the superlane's lane 0."""
    return np.repeat(np.asarray(a)[::SL], SL)


def reduce_bcast(kind, a, dt=F32):
    """The fold of all 320 lanes, bit-identical in every lane, by this exact sequence:
      p = reduce(a)                         partials at lanes 16g, g = 0..19
      q = permute(p, lane g <- lane 16g)    partials in lanes 0..19
      r = reduce(q)                         r0 = fold(partials 0..15) at lane 0, r1 = fold(16..19) at lane 16
      t = op(r, shift(r, -16)) at lane 0, op(r, shift(r, +16)) at lane 16   (op commutative: same bits)
      u = distribute_first(t)               the total in lanes 0..31
      w = permute(u, lane 16g <- lane g)    the total at the head of every superlane
      result = distribute_first(w)          the total in every lane
    """
    exact = kind == "maxx"           # max over the live lanes only (the plain "max" also folds zero lanes)
    kind = "max" if exact else kind
    op = {"add": add, "max": maxnum}[kind]
    vl = machine.get().vlanes
    if vl % SL != 0 or vl // SL < 1:
        raise ValueError(f"reduce_bcast requires vlanes ({vl}) to be a positive multiple of SL ({SL})")
    p = reduce(kind, a, dt)
    S = vl // SL
    if S == 1:                                                         # one superlane: its fold is the total
        return distribute_first(p)
    assert S <= 2 * SL, f"reduce_bcast: {S} superlanes (at most {2 * SL})"
    lanes = np.arange(vl)
    gather_map = np.where(lanes < S, lanes * SL, vl)                   # lane g <- 16g
    q = permute(p, gather_map)
    if exact:
        q = np.where(lanes < S, q, np.float32(-np.inf)).astype(q.dtype)
    r = reduce(kind, q, dt)
    lo = op(r, shift(r, -SL), dt)                                      # lane 0: r0 op r1
    hi = op(r, shift(r, SL), dt)                                       # lane 16: r1 op r0
    t = zeros(dt)
    t[0], t[SL] = lo[0], hi[SL]
    u = distribute_first(t)
    spread = np.full(vl, vl)
    spread[lanes[::SL]] = np.arange(S)                                # lane 16g <- lane g (g < S <= 32)
    w = permute(u, spread)
    return distribute_first(w)
