"""Closed-schema per-op, per-hop collective participation verifier shared by coordinator and admission."""

from collections import Counter
from math import prod
import re

from .contracts import CompilationError

_ALLOWED_OPS = ("all_reduce", "reduce_scatter", "all_gather", "all_to_all")
_REDUCE_OPS = ("all_reduce", "reduce_scatter")
_COUNT_OPS = ("all_to_all", "reduce_scatter", "all_gather")
_ALLOWED_ALGOS = {
    "all_reduce": ("local", "one_shot", "two_phase", "tree", "nonminimal"),
    "reduce_scatter": ("local", "direct", "tree"),
    "all_gather": ("local", "direct", "tree"),
    "all_to_all": ("local", "direct"),
}
_ALLOWED_REDUCTIONS = ("add", "max")
_ALLOWED_TREES = ("balanced", "linear")

_ENTRY_BASE_KEYS = frozenset(
    {"id", "op", "algorithm", "ranks", "operands", "results", "participants", "transfers"}
)
_PARTICIPANT_KEYS = frozenset({"rank", "send_vectors", "recv_vectors", "peers"})
_TRANSFER_KEYS = frozenset({"from", "to", "planes", "path", "hops"})
_HOP_KEYS = frozenset({"from_chip", "from_link", "to_chip", "to_link", "send_cycles", "recv_cycles"})

_LINK_RE = re.compile(r"(send|receive) (0x[0-9a-fA-F]+), (0x[0-9a-fA-F]+),")

# Exact physical vector wire width in byte planes matching compiler/include/tspc/IR/ElementStorage.h
# (encodedElement) and compiler/lib/IR/Physical.cpp (encoded elements lower to i32 = 4 planes),
# mirrored by tspc/_native_abi.py SMALL/uint32 encoding. Never allowlist alternate widths.
_PHYSICAL_PLANES_BY_DTYPE = {
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "float16": 2,
    "int8": 4,
    "uint8": 4,
}


def _nonneg_int(value):
    return type(value) is int and value >= 0


def _pos_int(value):
    return type(value) is int and value > 0


def _fail(msg):
    raise CompilationError("InvariantViolation", "collective", msg)


def _check_keys(obj, allowed, label, required=None):
    if not isinstance(obj, dict):
        _fail(f"{label} must be an object")
    extra = set(obj) - allowed
    if extra:
        _fail(f"{label} has unexpected fields: {sorted(extra)}")
    req = allowed if required is None else required
    missing = set(req) - set(obj)
    if missing:
        _fail(f"{label} missing required fields: {sorted(missing)}")


def _topo_peers(manifest):
    peers = {}
    topo = manifest.get("topology")
    if not isinstance(topo, list):
        _fail("manifest missing topology list for collective proof")
    for entry in topo:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            _fail("malformed topology entry")
        a, b = entry[0], entry[1]
        if not (isinstance(a, (list, tuple)) and len(a) == 2 and isinstance(b, (list, tuple)) and len(b) == 2):
            _fail("malformed topology endpoint")
        ca, la = a
        cb, lb = b
        if not (_nonneg_int(ca) and _nonneg_int(la) and _nonneg_int(cb) and _nonneg_int(lb)):
            _fail("invalid topology endpoint ids")
        if (ca, la) == (cb, lb):
            continue
        if (ca, la) in peers or (cb, lb) in peers:
            _fail("duplicate topology endpoint")
        peers[(ca, la)] = (cb, lb)
        peers[(cb, lb)] = (ca, la)
    return peers


def _collect_paired_link_events(manifest, ranks, texts, receives, peers, send_skew=0):
    """Build exact FIFO-paired (from_chip, from_link, to_chip, to_link, send_exec, recv_issue) multisets.

    Matches Scheduler.cpp / LinkSchedule.cpp: link_dispatch records send_issue (t) and recv_issue (r),
    while linkPairs stores (send_exec = t + send_skew, recv_issue = r).
    """
    if not _nonneg_int(send_skew):
        _fail("invalid send_skew")
    dispatch = manifest.get("link_dispatch")
    if dispatch is not None:
        if not isinstance(dispatch, list):
            _fail("link_dispatch must be a list")
        source = dispatch
    elif texts is not None:
        source = []
        for chip, text in enumerate(texts):
            cycle = None
            for ln in text.splitlines():
                if ln.startswith("bundle"):
                    m = re.search(r"@cycle=(\d+)", ln)
                    cycle = int(m[1]) if m else None
                if "C2C." in ln and ": ifetch" not in ln:
                    if cycle is None:
                        _fail("missing dispatch cycle in assembly")
                    source.append((chip, cycle, ln.split(": ", 1)[1].strip()))
    else:
        if receives:
            _fail("missing link_dispatch for non-empty receives")
        return Counter()

    tx_by_link = {}
    rx_by_link = {}
    for item in source:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            _fail("malformed link_dispatch entry")
        chip, cyc, line = item
        if not (_nonneg_int(chip) and chip < ranks and _nonneg_int(cyc) and isinstance(line, str)):
            _fail("invalid link_dispatch entry")
        m = _LINK_RE.match(line)
        if not m:
            _fail("unrecognized link_dispatch instruction")
        op, target_hex, port_hex = m.groups()
        port = int(port_hex, 16)
        target_chip = int(target_hex, 16)
        peer = peers.get((chip, port))
        if peer is None or peer[0] != target_chip:
            _fail("link_dispatch peer disagrees with topology")
        if op == "send":
            key = (chip, port, target_chip, peer[1])
            tx_by_link.setdefault(key, []).append(cyc)
        else:
            key = (target_chip, peer[1], chip, port)
            rx_by_link.setdefault(key, []).append(cyc)

    if set(tx_by_link) != set(rx_by_link):
        _fail("unmatched send/receive links in link_dispatch")

    avail_pairs = Counter()
    for key, sends in tx_by_link.items():
        recvs = rx_by_link[key]
        if len(sends) != len(recvs):
            _fail("send/receive count mismatch in link_dispatch")
        sends_s = sorted(sends)
        recvs_s = sorted(recvs)
        for s_cyc, r_cyc in zip(sends_s, recvs_s, strict=True):
            s_exec = s_cyc + send_skew
            if r_cyc < s_cyc:
                _fail("paired receive precedes send in link_dispatch")
            avail_pairs[(key[0], key[1], key[2], key[3], s_exec, r_cyc)] += 1
    return avail_pairs


def _collect_receives(receives, ranks):
    if not isinstance(receives, list):
        _fail("receives must be a list")
    out = Counter()
    for item in receives:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            _fail("malformed receives entry")
        chip, cyc, port = item
        if not (_nonneg_int(chip) and chip < ranks and _nonneg_int(cyc) and _nonneg_int(port)):
            _fail("invalid receives entry")
        out[(chip, cyc, port)] += 1
    return out


def _extract_program_collectives(doc, vlanes):
    """Extract exact expected collective specs in program order from doc['program']."""
    if doc is None:
        return None
    program = doc.get("program")
    if not isinstance(program, dict):
        return None
    nodes = program.get("nodes")
    if not isinstance(nodes, list):
        return None

    tensor_info = {}
    for coll in (doc.get("inputs", ()), doc.get("outputs", ()), program.get("values", ())):
        if isinstance(coll, list):
            for t in coll:
                if isinstance(t, dict) and isinstance(t.get("name"), str):
                    tensor_info[t["name"]] = t

    binding = doc.get("binding")

    def vec_count(name):
        spec = tensor_info.get(name)
        if spec is None or vlanes is None or vlanes <= 0:
            return None
        shape = spec.get("shape")
        if not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape):
            return None
        cap = prod(shape)
        return (cap + vlanes - 1) // vlanes

    def planes_of(name):
        spec = tensor_info.get(name)
        if spec is None:
            return None
        return _PHYSICAL_PLANES_BY_DTYPE.get(spec.get("dtype"))

    specs = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        op = node.get("kind")
        if op not in _ALLOWED_OPS:
            continue
        raw_attrs = node.get("attrs") or []
        attrs = {}
        for pair in raw_attrs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not isinstance(pair[0], str):
                _fail(f"malformed program collective attrs for {op}")
            k, v = pair
            if k in attrs:
                _fail(f"duplicate program collective attr {k!r} for {op}")
            attrs[k] = v
        logical_ranks = attrs.get("ranks")
        if (
            not isinstance(logical_ranks, list)
            or not logical_ranks
            or any(not _nonneg_int(r) for r in logical_ranks)
            or len(set(logical_ranks)) != len(logical_ranks)
        ):
            _fail(f"program collective {op} missing or invalid ranks")
        if isinstance(binding, list) and len(binding) > max(logical_ranks):
            phys_ranks = [binding[r] for r in logical_ranks]
        else:
            phys_ranks = list(logical_ranks)

        in_names = node.get("operands") or []
        out_names = node.get("results") or []
        if not in_names or not out_names:
            _fail(f"program collective {op} requires positive logical operands and results")
        in_vecs = [vec_count(nm) for nm in in_names]
        out_vecs = [vec_count(nm) for nm in out_names]
        in_planes = [planes_of(nm) for nm in in_names]
        out_planes = [planes_of(nm) for nm in out_names]
        have_shapes = all(v is not None for v in in_vecs) and all(v is not None for v in out_vecs)
        have_planes = all(p is not None for p in in_planes) and all(p is not None for p in out_planes)

        n = len(phys_ranks)
        has_algo_attr = "algorithm" in attrs
        exp_algo = attrs.get("algorithm")
        if has_algo_attr and (not isinstance(exp_algo, str) or not exp_algo):
            _fail(f"program collective {op} has invalid algorithm attr {exp_algo!r}")
        if exp_algo == "auto":
            exp_algo = None
        exp_red = (attrs["kind"] if "kind" in attrs else "add") if op in _REDUCE_OPS else None
        exp_tree = (attrs["tree"] if "tree" in attrs else "balanced") if op in _REDUCE_OPS else None
        forbidden_reduce_attrs = (op not in _REDUCE_OPS) and ("kind" in attrs or "tree" in attrs)

        exp_counts = None
        exp_operands = sum(in_vecs) if have_shapes else None
        exp_results = sum(out_vecs) if have_shapes else None
        exp_in_vecs = in_vecs if have_shapes else None
        exp_out_vecs = out_vecs if have_shapes else None
        exp_in_planes = in_planes if have_planes else None
        exp_out_planes = out_planes if have_planes else None

        if have_shapes:
            if op == "all_reduce":
                if len(in_vecs) != len(out_vecs) or len(in_vecs) % n != 0:
                    _fail("program all_reduce logical operand/result count mismatch")
            elif op == "all_to_all":
                raw_counts = attrs.get("counts")
                if raw_counts is not None:
                    if not isinstance(raw_counts, list) or len(raw_counts) != n * n:
                        _fail("program all_to_all counts length mismatch")
                    if any(not _nonneg_int(c) for c in raw_counts) or sum(raw_counts) <= 0:
                        _fail("program all_to_all counts must be non-negative with positive sum")
                    if sum(raw_counts) != len(in_vecs) or sum(raw_counts) != len(out_vecs):
                        _fail("program all_to_all counts sum disagrees with logical operands/results")
                    log_counts = list(raw_counts)
                else:
                    if len(in_vecs) != len(out_vecs) or len(in_vecs) % (n * n) != 0:
                        _fail("program all_to_all operand count not divisible by G*G")
                    k = len(in_vecs) // (n * n)
                    if k <= 0:
                        _fail("program all_to_all requires positive logical vector count")
                    log_counts = [k] * (n * n)
                exp_counts = []
                cursor = 0
                for c in log_counts:
                    exp_counts.append(sum(in_vecs[cursor : cursor + c]))
                    cursor += c
            elif op in ("reduce_scatter", "all_gather"):
                expected_total = len(in_vecs) if op == "all_gather" else len(out_vecs)
                if op == "all_gather" and len(out_vecs) != n * len(in_vecs):
                    _fail("program all_gather logical result count mismatch")
                if op == "reduce_scatter" and len(in_vecs) != n * len(out_vecs):
                    _fail("program reduce_scatter logical operand count mismatch")
                raw_counts = attrs.get("counts")
                if raw_counts is not None:
                    if not isinstance(raw_counts, list) or len(raw_counts) != n:
                        _fail(f"program {op} counts length mismatch")
                    if any(not _nonneg_int(c) for c in raw_counts) or sum(raw_counts) != expected_total:
                        _fail(f"program {op} counts sum disagrees with logical vector count")
                    log_counts = list(raw_counts)
                else:
                    log_counts = [expected_total // n + (1 if g < expected_total % n else 0) for g in range(n)]
                src_vecs = in_vecs if op == "all_gather" else out_vecs
                exp_counts = []
                cursor = 0
                for c in log_counts:
                    exp_counts.append(sum(src_vecs[cursor : cursor + c]))
                    cursor += c

        specs.append(
            {
                "op": op,
                "ranks": phys_ranks,
                "algorithm": exp_algo,
                "reduction": exp_red,
                "tree": exp_tree,
                "forbidden_reduce_attrs": forbidden_reduce_attrs,
                "counts": exp_counts,
                "operands": exp_operands,
                "results": exp_results,
                "in_vecs": exp_in_vecs,
                "out_vecs": exp_out_vecs,
                "in_planes": exp_in_planes,
                "out_planes": exp_out_planes,
            }
        )
    return specs


def _expected_transfer_planes(spec, algo, rks, counts):
    """Return (flat_Counter, directed_dict_or_None) of physical plane widths for one collective."""
    if spec is None or spec["in_vecs"] is None or spec["in_planes"] is None:
        return None, None
    n = len(rks)
    if n <= 1:
        return Counter(), {}
    op = spec["op"]
    in_vecs = spec["in_vecs"]
    in_planes = spec["in_planes"]
    # Expand each logical operand into its physical vector plane widths.
    phys_planes = []
    for nv, pw in zip(in_vecs, in_planes, strict=True):
        phys_planes.extend([pw] * nv)

    out = Counter()
    directed = {}

    def add_pair(src_idx, dst_idx, pw):
        key = (rks[src_idx], rks[dst_idx])
        c = directed.get(key)
        if c is None:
            c = Counter()
            directed[key] = c
        c[pw] += 1
        out[pw] += 1

    if op == "all_to_all":
        cursor = 0
        for src in range(n):
            for dst in range(n):
                cnt = counts[src * n + dst]
                if src != dst:
                    for pw in phys_planes[cursor : cursor + cnt]:
                        add_pair(src, dst, pw)
                cursor += cnt
        return out, directed
    if op == "all_reduce":
        v = len(phys_planes) // n
        chunk_planes = phys_planes[:v]
        if algo == "one_shot":
            for i in range(n):
                for j in range(n):
                    if i != j:
                        for pw in chunk_planes:
                            add_pair(i, j, pw)
            return out, directed
        if algo == "two_phase":
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    for idx, pw in enumerate(chunk_planes):
                        if (idx % n) == j:
                            add_pair(i, j, pw)
                        if (idx % n) == i:
                            add_pair(i, j, pw)
            return out, directed
        if algo == "tree":
            mult = 2 * (n - 1)
            for pw in chunk_planes:
                out[pw] += mult
            return out, None
        return None, None
    if op == "all_gather" and algo == "direct":
        cursor = 0
        for src in range(n):
            cnt = counts[src]
            for pw in phys_planes[cursor : cursor + cnt]:
                for dst in range(n):
                    if dst != src:
                        add_pair(src, dst, pw)
            cursor += cnt
        return out, directed
    if op == "reduce_scatter" and algo == "direct":
        cursor = 0
        for dst in range(n):
            cnt = counts[dst]
            for pw in phys_planes[cursor : cursor + cnt]:
                for src in range(n):
                    if src != dst:
                        add_pair(src, dst, pw)
            cursor += cnt
        return out, directed
    return None, None


def verify_collective_participation(
    manifest, ranks, receives, texts=None, *, doc=None, vlanes=None, send_skew=0
):
    """Validate closed-schema, program-bound, FIFO-paired collective participation proof."""
    prog_specs = _extract_program_collectives(doc, vlanes)

    expected_ops = manifest.get("collective_ops")
    if expected_ops is not None and not _nonneg_int(expected_ops):
        _fail("invalid collective_ops count in manifest")

    live_specs = None
    if prog_specs is not None:
        live_specs = []
        for zs in prog_specs:
            if zs["operands"] == 0 and zs["results"] == 0:
                if (
                    zs["in_vecs"] is None
                    or zs["out_vecs"] is None
                    or not zs["in_vecs"]
                    or not zs["out_vecs"]
                    or any(v != 0 for v in zs["in_vecs"])
                    or any(v != 0 for v in zs["out_vecs"])
                ):
                    _fail("zero-capacity program collective requires typed zero-vector operands and results")
                if (
                    zs["in_planes"] is None
                    or zs["out_planes"] is None
                    or len(zs["in_planes"]) != len(zs["in_vecs"])
                    or len(zs["out_planes"]) != len(zs["out_vecs"])
                ):
                    _fail("zero-capacity program collective requires known operand and result dtypes")
                if any(not _nonneg_int(r) or r >= ranks for r in zs["ranks"]) or len(set(zs["ranks"])) != len(zs["ranks"]):
                    _fail("zero-capacity program collective has invalid physical ranks")
                if zs["algorithm"] is not None and (
                    zs["algorithm"] == "local" or zs["algorithm"] not in _ALLOWED_ALGOS[zs["op"]]
                ):
                    _fail(f"invalid zero-capacity program algorithm {zs['algorithm']!r} for {zs['op']}")
                if zs["forbidden_reduce_attrs"]:
                    _fail(f"forbidden reduction/tree attrs on zero-capacity transport {zs['op']}")
                if zs["op"] in _REDUCE_OPS and (
                    zs["reduction"] not in _ALLOWED_REDUCTIONS or zs["tree"] not in _ALLOWED_TREES
                ):
                    _fail(f"invalid zero-capacity reduction/tree for {zs['op']}")
                if zs["counts"] is not None and any(c != 0 for c in zs["counts"]):
                    _fail("zero-capacity program collective has non-zero physical counts")
            else:
                live_specs.append(zs)

    if "collective_participation" not in manifest or manifest["collective_participation"] is None:
        if live_specs:
            _fail("missing collective_participation for program collectives")
        if expected_ops:
            _fail("missing collective_participation for native collective_ops")
        return set()
    entries = manifest["collective_participation"]
    if not isinstance(entries, list) or (not entries and (live_specs or expected_ops)):
        _fail("invalid collective_participation manifest field")
    if not entries:
        return set()

    if expected_ops is not None and len(entries) != expected_ops:
        _fail(f"collective_participation count ({len(entries)}) != native collective_ops ({expected_ops})")
    if live_specs is not None:
        if len(entries) != len(live_specs):
            _fail(f"collective_participation count ({len(entries)}) != program collectives ({len(live_specs)})")

    peers = _topo_peers(manifest)
    avail_obs_rx = _collect_receives(receives, ranks)
    avail_pairs = _collect_paired_link_events(manifest, ranks, texts, receives, peers, send_skew=send_skew)

    route_multiset = None
    if isinstance(manifest.get("transfer_routes"), list):
        route_multiset = Counter()
        for tr in manifest["transfer_routes"]:
            if isinstance(tr, dict) and isinstance(tr.get("path"), list):
                route_multiset[(tr.get("from"), tr.get("to"), tr.get("planes"), tuple(tr["path"]))] += 1

    productive = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            _fail("collective entry must be an object")
        op = entry.get("op")
        if op not in _ALLOWED_OPS:
            _fail(f"invalid collective op: {op!r}")
        allowed = set(_ENTRY_BASE_KEYS)
        required = set(_ENTRY_BASE_KEYS)
        if op in _COUNT_OPS:
            allowed.add("counts")
            required.add("counts")
        if op in _REDUCE_OPS:
            allowed.update(("reduction", "tree"))
            required.update(("reduction", "tree"))
        _check_keys(entry, allowed, "collective entry", required=required)

        cid = entry["id"]
        if cid != idx:
            _fail(f"collective id {cid!r} does not match canonical sequence index {idx}")

        algo = entry["algorithm"]
        if algo not in _ALLOWED_ALGOS[op]:
            _fail(f"invalid algorithm {algo!r} for {op}")

        if op in _REDUCE_OPS:
            if entry["reduction"] not in _ALLOWED_REDUCTIONS or entry["tree"] not in _ALLOWED_TREES:
                _fail("invalid collective reduction or tree")

        rks = entry["ranks"]
        if (
            not isinstance(rks, list)
            or not rks
            or any(not _nonneg_int(r) or r >= ranks for r in rks)
            or len(set(rks)) != len(rks)
        ):
            _fail("malformed collective ranks")
        n = len(rks)
        rk_set = set(rks)
        if n == 1 and algo != "local":
            _fail(f"single-rank collective must record algorithm 'local', got {algo!r}")
        if n > 1 and algo == "local":
            _fail(f"multi-rank collective {idx} cannot use algorithm 'local'")

        operands = entry["operands"]
        results = entry["results"]
        if not (_pos_int(operands) and _pos_int(results)):
            _fail("collective operands and results must be positive integers")

        counts = None
        if op in _COUNT_OPS:
            counts = entry["counts"]
            if not isinstance(counts, list) or any(not _nonneg_int(c) for c in counts):
                _fail("invalid collective counts")
            if op == "all_to_all":
                if len(counts) != n * n:
                    _fail("all_to_all counts length mismatch")
                total_c = sum(counts)
                if total_c <= 0 or total_c != operands or total_c != results:
                    _fail("all_to_all counts sum disagrees with operands/results")
            elif op == "reduce_scatter":
                if len(counts) != n or sum(counts) != results or operands != n * results:
                    _fail("reduce_scatter counts disagree with operands/results")
            else:
                if len(counts) != n or sum(counts) != operands or results != n * operands:
                    _fail("all_gather counts disagree with operands/results")
        else:
            if operands != results or operands % n != 0:
                _fail("all_reduce operands/results mismatch")

        # Bind 1-to-1 against typed program collective spec when present.
        pspec = live_specs[idx] if live_specs else None
        if pspec is not None:
            if op != pspec["op"]:
                _fail(f"collective {idx} op {op!r} != program op {pspec['op']!r}")
            if rks != pspec["ranks"]:
                _fail(f"collective {idx} ordered ranks {rks} != program ranks {pspec['ranks']}")
            if pspec["algorithm"] is not None:
                if pspec["algorithm"] == "local" or pspec["algorithm"] not in _ALLOWED_ALGOS[op]:
                    _fail(f"collective {idx} invalid program algorithm {pspec['algorithm']!r} for {op}")
                if n > 1 and algo != pspec["algorithm"]:
                    _fail(f"collective {idx} algorithm {algo!r} != program algorithm {pspec['algorithm']!r}")
            if op in _REDUCE_OPS:
                if entry["reduction"] != pspec["reduction"]:
                    _fail(f"collective {idx} reduction {entry['reduction']!r} != program {pspec['reduction']!r}")
                if entry["tree"] != pspec["tree"]:
                    _fail(f"collective {idx} tree {entry['tree']!r} != program {pspec['tree']!r}")
            if pspec["operands"] is not None and operands != pspec["operands"]:
                _fail(f"collective {idx} operands {operands} != program {pspec['operands']}")
            if pspec["results"] is not None and results != pspec["results"]:
                _fail(f"collective {idx} results {results} != program {pspec['results']}")
            if pspec["counts"] is not None and counts != pspec["counts"]:
                _fail(f"collective {idx} counts {counts} != program {pspec['counts']}")

        # Validate routed transfers & consume every FIFO-paired physical hop 1-to-1.
        transfers = entry["transfers"]
        if not isinstance(transfers, list):
            _fail("collective transfers must be a list")

        exp_send = {r: 0 for r in rks}
        exp_recv = {r: 0 for r in rks}
        exp_peers = {r: set() for r in rks}
        directed = Counter()
        actual_planes = Counter()
        actual_dir_planes = {}

        for tr in transfers:
            _check_keys(tr, _TRANSFER_KEYS, "collective transfer")
            src = tr["from"]
            dst = tr["to"]
            planes = tr["planes"]
            path = tr["path"]
            hops = tr["hops"]
            if not (
                _nonneg_int(src)
                and _nonneg_int(dst)
                and src in rk_set
                and dst in rk_set
                and src != dst
                and _pos_int(planes)
                and isinstance(path, list)
                and len(path) >= 2
                and all(_nonneg_int(c) and c < ranks for c in path)
                and path[0] == src
                and path[-1] == dst
                and isinstance(hops, list)
                and len(hops) == len(path) - 1
            ):
                _fail("malformed collective transfer")

            if route_multiset is not None:
                rkey = (src, dst, planes, tuple(path))
                if route_multiset[rkey] <= 0:
                    _fail(f"collective transfer not backed by transfer_routes: {rkey}")
                route_multiset[rkey] -= 1

            for h_idx, hop in enumerate(hops):
                _check_keys(hop, _HOP_KEYS, "collective hop")
                fc = hop["from_chip"]
                fl = hop["from_link"]
                tc = hop["to_chip"]
                tl = hop["to_link"]
                sc = hop["send_cycles"]
                rc = hop["recv_cycles"]
                if not (
                    _nonneg_int(fc)
                    and _nonneg_int(fl)
                    and _nonneg_int(tc)
                    and _nonneg_int(tl)
                    and fc == path[h_idx]
                    and tc == path[h_idx + 1]
                    and peers.get((fc, fl)) == (tc, tl)
                    and isinstance(sc, list)
                    and isinstance(rc, list)
                    and len(sc) == planes
                    and len(rc) == planes
                    and all(_nonneg_int(x) for x in sc)
                    and all(_nonneg_int(x) for x in rc)
                ):
                    _fail("collective hop disagrees with path or topology")
                # Enforce strict FIFO monotonicity across planes within each hop.
                if any(b <= a for a, b in zip(sc, sc[1:])) or any(b <= a for a, b in zip(rc, rc[1:])):
                    _fail("collective hop send_cycles/recv_cycles violate FIFO order")
                # Consume exact paired (send, recv) tuple and verified receive event 1-to-1.
                for s_cyc, r_cyc in zip(sc, rc, strict=True):
                    pair_key = (fc, fl, tc, tl, s_cyc, r_cyc)
                    obs_key = (tc, r_cyc, tl)
                    if avail_pairs[pair_key] <= 0:
                        _fail(f"unmatched or duplicate paired collective hop {pair_key}")
                    if avail_obs_rx[obs_key] <= 0:
                        _fail(f"unmatched or duplicate verified receive {obs_key}")
                    avail_pairs[pair_key] -= 1
                    avail_obs_rx[obs_key] -= 1

            exp_send[src] += 1
            exp_recv[dst] += 1
            exp_peers[src].add(dst)
            exp_peers[dst].add(src)
            directed[(src, dst)] += 1
            actual_planes[planes] += 1
            dpc = actual_dir_planes.get((src, dst))
            if dpc is None:
                dpc = Counter()
                actual_dir_planes[(src, dst)] = dpc
            dpc[planes] += 1

        # Cross-check exact physical plane-width multiset (aggregate and per directed pair).
        exp_planes, exp_dir_planes = _expected_transfer_planes(pspec, algo, rks, counts)
        if exp_planes is not None and actual_planes != exp_planes:
            _fail(f"collective {idx} transfer planes {dict(actual_planes)} != expected {dict(exp_planes)}")
        if exp_dir_planes is not None and actual_dir_planes != exp_dir_planes:
            got_fmt = {f"{a}->{b}": dict(c) for (a, b), c in sorted(actual_dir_planes.items())}
            exp_fmt = {f"{a}->{b}": dict(c) for (a, b), c in sorted(exp_dir_planes.items())}
            _fail(f"collective {idx} directed transfer planes {got_fmt} != expected {exp_fmt}")

        # Cross-check exact directed counts / transfer totals against collective algorithm.
        if n == 1:
            if transfers:
                _fail("single-rank collective must not emit transfers")
        elif op == "all_to_all":
            for i, ri in enumerate(rks):
                for j, rj in enumerate(rks):
                    if i == j:
                        continue
                    exp_cnt = counts[i * n + j]
                    got_cnt = directed.get((ri, rj), 0)
                    if got_cnt != exp_cnt:
                        _fail(f"all_to_all routed count mismatch for ({ri}->{rj}): {got_cnt} != {exp_cnt}")
        elif op == "all_reduce":
            v = operands // n
            if algo == "one_shot":
                for i, ri in enumerate(rks):
                    for j, rj in enumerate(rks):
                        if i != j and directed.get((ri, rj), 0) != v:
                            _fail(f"all_reduce one_shot routed count mismatch for ({ri}->{rj})")
            elif algo == "two_phase":
                for i, ri in enumerate(rks):
                    for j, rj in enumerate(rks):
                        if i == j:
                            continue
                        rs_cnt = sum(1 for c in range(v) if (c % n) == j)
                        ag_cnt = sum(1 for c in range(v) if (c % n) == i)
                        if directed.get((ri, rj), 0) != rs_cnt + ag_cnt:
                            _fail(f"all_reduce two_phase routed count mismatch for ({ri}->{rj})")
            elif algo == "tree":
                if len(transfers) != 2 * (n - 1) * v:
                    _fail(f"all_reduce tree transfer count {len(transfers)} != {2 * (n - 1) * v}")
                for r in rks:
                    if exp_send[r] <= 0 or exp_recv[r] <= 0:
                        _fail(f"all_reduce tree rank {r} missing send/receive transfer")
            else:
                if not transfers:
                    _fail("multi-rank all_reduce missing routed transfers")
                for r in rks:
                    if exp_send[r] <= 0 or exp_recv[r] <= 0:
                        _fail(f"all_reduce rank {r} missing send/receive transfer")
        elif op == "reduce_scatter" and algo == "direct":
            for i, ri in enumerate(rks):
                for j, rj in enumerate(rks):
                    if i != j and directed.get((ri, rj), 0) != counts[j]:
                        _fail(f"reduce_scatter direct routed count mismatch for ({ri}->{rj})")
        elif op == "reduce_scatter" and algo == "tree":
            v = results
            if not ((n - 1) * v <= len(transfers) <= n * v):
                _fail(f"reduce_scatter tree transfer count {len(transfers)} out of range for G={n}, V={v}")
        elif op == "all_gather" and algo == "direct":
            for i, ri in enumerate(rks):
                for j, rj in enumerate(rks):
                    if i != j and directed.get((ri, rj), 0) != counts[i]:
                        _fail(f"all_gather direct routed count mismatch for ({ri}->{rj})")
        elif op == "all_gather" and algo == "tree":
            v = operands
            if len(transfers) != (n - 1) * v:
                _fail(f"all_gather tree transfer count {len(transfers)} != {(n - 1) * v}")

        # Validate participants 1-to-1 against actual endpoint transfers (transit relays excluded).
        parts = entry["participants"]
        if not isinstance(parts, list) or len(parts) != n:
            _fail("participants length must equal ranks length")
        by_rank = {}
        for p in parts:
            _check_keys(p, _PARTICIPANT_KEYS, "collective participant")
            r = p["rank"]
            sv = p["send_vectors"]
            rv = p["recv_vectors"]
            pr = p["peers"]
            if (
                not _nonneg_int(r)
                or r not in rk_set
                or r in by_rank
                or not _nonneg_int(sv)
                or not _nonneg_int(rv)
                or not isinstance(pr, list)
                or any(not _nonneg_int(x) or x not in rk_set or x == r for x in pr)
                or len(set(pr)) != len(pr)
            ):
                _fail("invalid collective participant")
            if (sv, rv, set(pr)) != (exp_send[r], exp_recv[r], exp_peers[r]):
                _fail(f"participant {r} disagrees with routed transfers")
            by_rank[r] = (sv, rv, set(pr))

        for r, (sv, rv, pr) in by_rank.items():
            if (sv > 0 or rv > 0) and pr:
                productive.add(r)

    return productive
