"""tspc.plan: automatic multi-chip placement.

Inputs: a ModelSpec, a layout cost model (how the lowering lays tensors into SRAM: `Tiled`), the
profile's SRAM geometry, the serving pool (KV slots per layer) and a chip budget. Output: a
`Placement` (data): the chips, the layer range of each, the head chips (the vocabulary split by
tiles when one chip cannot hold it), the per-slice-group load, and the KV page capacity that
becomes the contract's device tier.

The packing respects the lowering's real constraint: a matrix is installed from the 16 slices of
one hemisphere group (OpenTSP's `install.weight_planes`), so capacity is checked per slice group in
words per slice, not on the aggregate SRAM.
"""
import math
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from fractions import Fraction

PAGE = 16


def _pos_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonneg_int(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _reserve_fraction(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction, Decimal)):
        raise ValueError("reserve must be a finite ratio in [0, 1]")
    if isinstance(value, (float, Decimal)) and not math.isfinite(value):
        raise ValueError("reserve must be a finite ratio in [0, 1]")
    ratio = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    if not 0 <= ratio <= 1:
        raise ValueError("reserve must be a finite ratio in [0, 1]")
    return ratio


@dataclass(frozen=True)
class Geometry:
    """A chip of an OpenTSP profile (`config/<profile>.json`: sram, geometry)."""
    slices: int = 88
    words_per_slice: int = 8192
    vlanes: int = 320
    groups_per_hemisphere: int = 1       # 16-slice groups the lowering installs matrices from (OpenTSP's generators: 1)
    reserve: float = 0.15                # text, activations, scratch, maps

    def __post_init__(self):
        _pos_int(self.slices, "slices")
        _pos_int(self.words_per_slice, "words_per_slice")
        _pos_int(self.vlanes, "vlanes")
        _pos_int(self.groups_per_hemisphere, "groups_per_hemisphere")
        _reserve_fraction(self.reserve)

    @property
    def usable(self):
        return math.floor(Fraction(self.words_per_slice) * (1 - _reserve_fraction(self.reserve)))

    @classmethod
    def from_profile(cls, cfg, **kw):
        sl = _pos_int(cfg["geometry"]["superlanes"], "superlanes")
        return cls(cfg["sram"]["slices"], cfg["sram"]["words_per_slice"], sl * 16, **kw)


@dataclass(frozen=True)
class Tiled:
    """The SRAM cost model of a lowering that tiles vectors in `lanes` lanes of a 320-lane word: an
    f16 matrix d_in x d_out is d_out rows of ceil(d_in/lanes) f16 vectors of 2 byte planes; an f32
    vector of n elements is 4 ceil(n/lanes) words; K and V pools hold f16 rows of `kv_dim` per slot. Matrices alternate between the west and east groups by input tile,
    the K pool lives on the east group and V on its own slices (OpenTSP's GPT-2 layout)."""
    lanes: int = 128          # lanes of a tile: 128 (OpenTSP's in-repo generators) or 256 (its sealed GPT-2 layout)
    groups: int = 1           # 16-slice groups per hemisphere the installs read matrices from (in-repo generators: 1; 88 slices allow 2)

    def __post_init__(self):
        _pos_int(self.lanes, "lanes")
        _pos_int(self.groups, "groups")

    def tiles(self, n):
        if type(n) is int:
            return (n + self.lanes - 1) // self.lanes
        return math.ceil(n / self.lanes)

    def mat(self, d_in, d_out):
        return 2 * d_out * self.tiles(d_in)

    def vec(self, n):
        return 4 * self.tiles(n)

    def layer_matrices(self, s):
        m = self.mat(s.hidden, s.q_dim + 2 * s.kv_dim) + self.mat(s.q_dim, s.hidden)
        m += (2 if s.mlp == "swiglu" else 1) * self.mat(s.hidden, s.ffn) + self.mat(s.ffn, s.hidden)
        return m

    def layer_vectors(self, s):
        n = (4 if s.norm == "layernorm" else 2) * self.vec(s.hidden)
        if s.qkv_bias:
            n += self.vec(s.q_dim + 2 * s.kv_dim)
        if s.out_bias:
            n += self.vec(s.hidden)
        if s.mlp_bias:
            n += self.vec(s.ffn) + self.vec(s.hidden)
        if s.qk_norm:
            n += 2 * self.vec(s.head_dim)
        return n

    def k_pool(self, s, slots):
        return 2 * self.tiles(s.kv_dim) * slots

    def v_pool(self, s, slots):
        return 2 * self.tiles(s.kv_dim) * slots

    def _layer_load_exact(self, s, slots):
        half = self.layer_matrices(s) // 2
        g = 16 * self.groups
        return {
            "west": Fraction(half, g),
            "east": Fraction(half + self.k_pool(s, slots), g),
            "v": Fraction(self.v_pool(s, slots), 12),
            "vec": Fraction(self.layer_vectors(s), 16),
        }

    def layer_load(self, s, slots):
        """Words per slice of one layer, per slice group: west and east matrix groups (16 slices
        each), the V pool slices (12, OpenTSP's `V_FIRST` ..), f32 vectors spread on the vector quads."""
        return {k: float(v) for k, v in self._layer_load_exact(s, slots).items()}

    def _head_rows_load_exact(self, s, rows):
        g = 32 * self.groups
        mat = Fraction(self.mat(s.hidden, rows), g)
        return {
            "west": mat,
            "east": mat,
            "v": Fraction(0),
            "vec": Fraction((4 if s.norm == "layernorm" else 2) * self.vec(s.hidden), 16),
        }

    def head_rows_load(self, s, rows):
        """Words per slice of `rows` vocabulary rows of the head matrix (both groups), plus the final norm."""
        return {k: float(v) for k, v in self._head_rows_load_exact(s, rows).items()}


@dataclass
class ChipPlan:
    chip: int
    role: str                       # "layers" | "head"
    layers: tuple = ()              # layer indices
    vocab_rows: tuple = ()          # (first, end) rows of the head
    load: dict = field(default_factory=dict)   # words per slice per group


@dataclass
class Placement:
    chips: list
    pool_slots: int
    kv_pages: int
    usable_words_per_slice: int

    @property
    def n_chips(self):
        return len(self.chips)

    def to_json(self):
        return {"chips": [asdict(c) for c in self.chips], "pool_slots": self.pool_slots, "kv_pages": self.kv_pages,
                "usable_words_per_slice": self.usable_words_per_slice}

    def report(self):
        out = [f"{self.n_chips} chips, pool {self.pool_slots} slots ({self.kv_pages} pages of {PAGE}), "
               f"usable {self.usable_words_per_slice} words/slice"]
        for c in self.chips:
            what = (f"layers {c.layers[0]}..{c.layers[-1]} ({len(c.layers)})" if c.role == "layers"
                    else f"head rows {c.vocab_rows[0]}..{c.vocab_rows[1] - 1}")
            out.append(f"  chip {c.chip}: {what}; words/slice " +
                       " ".join(f"{k} {v:.0f}" for k, v in c.load.items()))
        return "\n".join(out)


def _add_exact(a, b, n=1):
    return {k: a.get(k, Fraction(0)) + n * b.get(k, Fraction(0)) for k in set(a) | set(b)}


def _to_float_load(d):
    return {k: float(v) for k, v in d.items()}


def place(spec, geo=Geometry(), lay=Tiled(), pool_slots=1024, max_layers_per_chip=None, max_chips=264):
    """Pack contiguous layers per chip (greedy, smallest chip count), then the head. A chip holds
    whole layers; `max_layers_per_chip` caps it (a lowering whose SRAM addresses are fixed per
    program supports 1)."""
    _nonneg_int(pool_slots, "pool_slots")
    if max_layers_per_chip is not None:
        _pos_int(max_layers_per_chip, "max_layers_per_chip")
    _pos_int(max_chips, "max_chips")
    if 32 * lay.groups > geo.slices:
        raise ValueError(f"{lay.groups} matrix groups per hemisphere need {32 * lay.groups} slices > {geo.slices}")
    cap = geo.usable
    per = lay._layer_load_exact(spec, pool_slots)
    peak = max(per.values())
    if peak > cap:
        raise ValueError(f"one layer needs {float(peak):.0f} words/slice > {cap} usable; shrink the pool")
    pos_loads = [v for v in per.values() if v > 0]
    if not pos_loads:
        if max_layers_per_chip is None:
            raise ValueError("layer load must be positive when max_layers_per_chip is unset")
        n_fit = max_layers_per_chip
    else:
        n_fit = min(math.floor(cap / v) for v in pos_loads)
    if max_layers_per_chip is not None:
        n_fit = min(n_fit, max_layers_per_chip)
    chips, c, l = [], 0, 0
    while l < spec.layers:
        k = min(n_fit, spec.layers - l)
        chips.append(ChipPlan(c, "layers", tuple(range(l, l + k)), load=_to_float_load(_add_exact({}, per, k))))
        c, l = c + 1, l + k
    # the head: vocabulary rows (multiples of lay.lanes) per chip
    unit = lay._head_rows_load_exact(spec, lay.lanes)
    unit_mat = {k: v for k, v in unit.items() if k in ("west", "east")}
    base = {"vec": unit["vec"]}
    pos_mat = [v for v in unit_mat.values() if v > 0]
    if base["vec"] > cap or not pos_mat:
        raise ValueError("no head rows fit a chip")
    rows_fit = min(math.floor(cap / v) for v in pos_mat)
    if rows_fit == 0:
        raise ValueError("no head rows fit a chip")
    vocab_pad = lay.tiles(spec.vocab) * lay.lanes
    r = 0
    while r < vocab_pad:
        n = min(rows_fit * lay.lanes, vocab_pad - r)
        chips.append(
            ChipPlan(c, "head", vocab_rows=(r, r + n), load=_to_float_load(_add_exact(base, unit_mat, n // lay.lanes)))
        )
        c, r = c + 1, r + n
    if len(chips) > max_chips:
        raise ValueError(f"{len(chips)} chips needed > {max_chips}")
    return Placement(chips, pool_slots, pool_slots // PAGE, cap)
