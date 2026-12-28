"""Verify that the packed softmax (`opentsp_tools.programs.kernels.softmax_packed.py`) gives, word for word, bit-exact reference's per-head softmax
(`paged_reference.softmax_full`, the `ts_softmax` order over one segment of C/16 superlanes), and it cuts the layer's cycles."""
import numpy as np
import pytest


from opentsp_vllm.models.tinystories import emit_step_batch as E
from opentsp_vllm.models.tinystories import paged_reference as G
from opentsp_tools.programs import ref
from opentsp_tools.programs import numerics as nx
from opentsp_tools.programs.kernels import expand as k_expand, softmax_packed as spk

HEADS = 16


def shift(v, direction, n):
    out = np.zeros_like(v)
    if direction == "up":
        out[n:] = v[:len(v) - n]
    else:
        out[:len(v) - n] = v[n:]
    return out


def chip_scores(rng, C, pos):
    """16 score vectors as the chip holds them: lanes 0..C-1 the masked scores, lanes C.. finite junk (rows beyond the
    install), with exact zeros of both signs among the scores."""
    s = np.zeros((HEADS, spk.VLANES), np.float32)
    s[:, :C] = (rng.standard_normal((HEADS, C)) * 4).astype(np.float32)
    s[:, :C][rng.random((HEADS, C)) < 0.1] = np.float32(-0.0)
    s[:, :C] = ref._add(s[:, :C], G.position_mask(pos, C))
    s[:, C:] = (rng.standard_normal((HEADS, spk.VLANES - C)) * 100).astype(np.float32)
    return s


def packed_twin(s, C):
    """The packed kernel's arithmetic: place (two shifts), sum per pack, softmax with segments of C/16 superlanes,
    retrieve (two shifts)."""
    n = spk.per_vector(C)
    placed = []
    for h in range(HEADS):
        v = s[h]
        for d, a in spk.placement(C, h % n):
            v = shift(v, d, a)
        placed.append(v)
    probs = []
    for j in range(0, HEADS, n):
        acc = placed[j]
        for v in placed[j + 1:j + n]:
            acc = ref._add(acc, v)
        probs.append(ref.softmax(acc, C // 16))
    out = []
    for h in range(HEADS):
        v = probs[h // n]
        if h % n:
            for d, a in spk.retrieval(C, h % n):
                v = shift(v, d, a)
        out.append(v)
    return np.array(out)


@pytest.mark.parametrize("C", [64, 128])
def test_the_packed_softmax_equals_reference_word_for_word(C):
    rng = np.random.default_rng(C)
    for pos in (0, 1, 15, 16, C // 2, C - 1):
        s = chip_scores(rng, C, pos)
        want = G.softmax_full(s[:, :C])
        got = packed_twin(s, C)
        assert got[:, :C].view(np.uint32).tolist() == want.view(np.uint32).tolist()
        assert np.isfinite(got).all()


def one_trip(op, x, order=(2, 1, 3)):
    """The arithmetic of `segment_total`: distribute the reduction, rotate it three ways, combine in two steps."""
    d = nx.distribute_first(nx.reduce(op, "f32", x))
    by = [d[nx.rotation_map(len(d), r, 4)] for r in order]
    return nx.binary(op, "f32", nx.binary(op, "f32", d, by[0]), nx.binary(op, "f32", by[1], by[2]))


def test_the_one_trip_total_equals_the_tree_word_for_word():
    rng = np.random.default_rng(3)
    other = 0
    for n in range(200):
        x = (rng.standard_normal(spk.VLANES) * 10.0 ** rng.integers(-6, 6, spk.VLANES)).astype(np.float32)
        x[rng.random(spk.VLANES) < 0.2] = np.float32(-0.0)
        for op in ("add", "max"):
            y = x.copy()
            if op == "max":
                y[rng.random(spk.VLANES) < 0.3] = -np.inf
            want = nx.distribute_first(nx.reduce_bcast(op, "f32", y, 4))
            assert one_trip(op, y).view(np.uint32).tolist() == want.view(np.uint32).tolist()
        # the order of the sums is part of the result: another one differs in some vectors
        other += one_trip("add", x, (1, 2, 3)).tobytes() != nx.distribute_first(nx.reduce_bcast("add", "f32", x, 4)).tobytes()
    assert other > 0


def test_heads_need_no_shift_back():
    """Expansion from a pack: the segment's mask, then a one-hot vector with a one in every segment, picks p[head][slot]."""
    rng = np.random.default_rng(4)
    pack = rng.random(spk.VLANES).astype(np.float32)
    ones = k_expand.packed_one_hot(64, spk.VLANES)
    for k in range(5):
        row = ref.to_f16(np.where(np.arange(spk.VLANES) // 64 == k, pack, np.float32(0)))
        got = [nx.dot_f16(row[None], e, ref.LANES)[0] for e in ones]
        assert np.array(got, np.float32).tolist() == row[64 * k:64 * k + 64].astype(np.float32).tolist()


def test_one_shift_places_a_head_whose_other_lanes_are_zero():
    s = np.zeros(spk.VLANES, np.float32)
    s[:64] = np.arange(1, 65)
    for k in range(1, 5):
        two = s
        for d, a in spk.placement(64, k):
            two = shift(two, d, a)
        assert shift(s, "up", 64 * k).tolist() == two.tolist()


def softmax_span(layers, C):
    b = E.emit_step_batch(1, 1, C, layers=layers, measure=True)
    m = {(l, st): c for l, st, c in b.marks}
    return m[(0, "softmax")] - m[(0, "scores")]


def test_the_packed_softmax_stage_is_under_a_third_of_the_serial_one():
    """The serial stage (16 calls) takes about 8 400 cycles at C = 64."""
    assert softmax_span(2, 64) < 2800
