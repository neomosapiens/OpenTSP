"""Replay pre-paging C2C dispatches independently of the native scheduler."""

from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
import re
from .contracts import CompilationError


def check(ok, why):
    if not ok:
        raise CompilationError("InvariantViolation", "link", why)


def _bootstrap(texts):
    for chip, text in enumerate(texts):
        cycle = None
        for line in text.splitlines():
            if line.startswith("bundle"):
                cycle = int(re.search(r"@cycle=(\d+)", line)[1])
            if "C2C." in line and ": ifetch" not in line:
                check(cycle is not None, "missing dispatch cycle")
                yield chip, cycle, line.split(": ", 1)[1].strip()


def verify_links(texts, topology, limits, dispatch=None):
    peers = {}
    edge_latency = {}
    for entry in topology:
        if len(entry) == 3:
            a, b, lat = entry
        else:
            a, b = entry
            lat = None
        if a == b:
            continue
        for x, y in ((a, b), (b, a)):
            check(tuple(x) not in peers, "duplicate endpoint")
            peers[tuple(x)] = tuple(y)
            if lat is not None and int(lat) > 0:
                edge_latency[tuple(x)] = int(lat)
    send_skew = int(limits.get("send_skew", 0))
    recv_skew = int(limits.get("receive_skew", 0))
    tx = defaultdict(list)
    rx = defaultdict(list)
    receives = []
    visible = list(_bootstrap(texts))
    if dispatch is not None:
        # Page fetches can remove instructions from bootstrap assembly.
        # Every remaining link operation must agree with its schedule.
        check(not (Counter(visible) - Counter(map(tuple, dispatch))), "changed bootstrap link")
    for chip, cycle, line in visible if dispatch is None else dispatch:
        match = re.match(r"(send|receive) (0x[0-9a-fA-F]+), (0x[0-9a-fA-F]+),", line)
        check(
            match
            and type(chip) is int
            and 0 <= chip < len(texts)
            and type(cycle) is int
            and cycle >= 0,
            "unknown link instruction",
        )
        op, target, port = match.groups()
        endpoint = (chip, int(port, 16))
        peer = peers.get(endpoint)
        check(peer is not None and peer[0] == int(target, 16), "link peer")
        if op == "send":
            tx[endpoint].append(cycle + send_skew)
        else:
            rx[peer].append(cycle + recv_skew)
            receives.append((chip, cycle, endpoint[1]))
    check(set(tx) == set(rx), "unmatched links")
    peak = 0
    for endpoint, sends in tx.items():
        reads = sorted(rx[endpoint])
        sends = sorted(sends)
        check(len(sends) == len(reads), "send/receive count")
        check(all(y > x for x, y in zip(reads, reads[1:])), "receive FIFO")
        check(
            all(y - x >= limits["cycles_per_vector"] for x, y in zip(sends, sends[1:])),
            "send spacing",
        )
        lmax = edge_latency.get(endpoint, limits["link_latency_max"])
        lmin = edge_latency.get(endpoint, limits["link_latency_min"])
        retired = 0
        for i, (sent, read) in enumerate(zip(sends, reads)):
            check(read - sent >= lmax, "premature receive")
            while retired < i and reads[retired] < sent + lmin:
                retired += 1
            peak = max(peak, i + 1 - retired)
    check(peak <= limits["rx_depth"], "link capacity")
    return receives, peak


def _strict_nonneg_int(val, why):
    check(type(val) is int and val >= 0, why)


def reconcile_iss_receives(expected_receives, observed_per_chip_receives):
    """Verify exact (chip, cycle, port) multiset equality between compiled C2C receives and ISS captures."""
    check(isinstance(observed_per_chip_receives, dict), "observed receives must be a per-chip mapping")
    exp_list = []
    for entry in expected_receives:
        check(len(entry) == 3, "expected receive must be (chip, cycle, port)")
        chip, cyc, port = entry
        _strict_nonneg_int(chip, "invalid chip id in expected receives")
        _strict_nonneg_int(cyc, "invalid cycle in expected receives")
        _strict_nonneg_int(port, "invalid port in expected receives")
        exp_list.append((chip, cyc, port))
    obs_list = []
    for chip, events in observed_per_chip_receives.items():
        _strict_nonneg_int(chip, "invalid chip id in observed receives")
        for ev in events:
            check(len(ev) == 2, "observed event must be (cycle, port)")
            cyc, port = ev
            _strict_nonneg_int(cyc, "invalid cycle in observed receives")
            _strict_nonneg_int(port, "invalid port in observed receives")
            obs_list.append((chip, cyc, port))
    exp = Counter(exp_list)
    obs = Counter(obs_list)
    check(exp == obs, f"ISS receive multiset mismatch: missing={dict(exp - obs)}, extra={dict(obs - exp)}")
    return len(obs_list)


def reconcile_link_payloads(dispatch, topology, streams, target):
    """Compare the bytes of every vector as it leaves one chip and as it enters the next.

    `streams[chip]` holds the ISS's stream writes `(cycle, row, stream, gap, bytes)`. A value moves one gap per cycle,
    so a send reads the latest write upstream of it on the same diagonal, and a receive makes a write of its own.
    Returns one record per vector, in link order, with the SHA-256 of its bytes.
    """
    layout, commit = target.raw["layout"], target.timing["receive"][0]
    written = []
    for events in streams:
        diagonals = defaultdict(dict)
        for cycle, row, stream, gap, data in events:
            diagonals[row, stream, cycle - gap][gap] = bytes(data)
        written.append(diagonals)
    peers = {}
    for entry in topology:
        a, b = map(tuple, entry[:2])
        if a != b:
            peers[a], peers[b] = b, a
    sent, received = defaultdict(list), defaultdict(list)
    for chip, cycle, line in dispatch:
        match = re.match(r"(send|receive) (0x[0-9a-fA-F]+), (0x[0-9a-fA-F]+), ([EW]):(\d+)", line)
        check(match is not None and type(chip) is int and 0 <= chip < len(written), "unknown link instruction")
        op, target_chip, port, row, stream = match.groups()
        endpoint = (chip, int(port, 16))
        check(peers.get(endpoint, (None,))[0] == int(target_chip, 16), "link peer")
        if op == "send":
            gap = layout["c2c_tx_gap"]
            upstream = {g: v for g, v in written[chip][row, int(stream), cycle - gap].items() if g < gap}
            check(upstream, f"chip {chip} cycle {cycle}: no value reaches the send")
            sent[endpoint].append((cycle, upstream[max(upstream)]))
        else:
            gap = layout["c2c_rx_gap"]
            data = written[chip][row, int(stream), cycle + commit - gap].get(gap)
            check(data is not None, f"chip {chip} cycle {cycle}: the receive wrote nothing")
            received[peers[endpoint]].append((cycle, data))
    check(set(sent) == set(received), "unmatched links")
    records = []
    for endpoint in sorted(sent):
        out, into = sorted(sent[endpoint]), sorted(received[endpoint])
        check(len(out) == len(into), "send/receive count")
        for (left, data), (entered, copy) in zip(out, into, strict=True):
            check(data == copy, f"link payload changed: chip {endpoint[0]} port {endpoint[1]}, sent at {left}, "
                                f"received at {entered}")
            records.append((endpoint, left, peers[endpoint], entered, sha256(data).hexdigest()))
    return records


def audit_diamond_binding(manifest, *, owners, limits):
    """Verify exact owner mapping, host operands, per-chip arithmetic, edge set, and relay causality on the 4-chip diamond."""
    check(len(owners) == 5, "diamond owners must have length 5")
    a, b, c, d, again = owners
    check(again == a and len({a, b, c, d}) == 4 and set(owners) == {0, 1, 2, 3}, "invalid diamond permutation")
    check(manifest.get("chips") == 4 and len(manifest.get("results", [])) == 1, "diamond manifest geometry mismatch")
    check(manifest["results"][0]["chip"] == again, "wrong result owner chip")

    chips = manifest.get("chip", [])
    check(len(chips) == 4, "missing per-chip entries")
    ots_texts = [ch["assembly"] if "assembly" in ch else Path(ch["ots"]).read_text() for ch in chips]

    external = {a: [0, 1], b: [0], c: [1], d: []}
    expected_ops = {a: ["add", "add"], b: ["mul"], c: ["sub"], d: ["sub"]}
    for idx, (ch, txt) in enumerate(zip(chips, ots_texts, strict=True)):
        got_args = sorted(arg["index"] for arg in ch.get("args", []))
        check(got_args == external[idx], f"host operands mismatch on chip {idx}: {got_args} != {external[idx]}")
        actual_ops = [op for op in re.findall(r"VXM\[\d+\]: (\w+)\.f32", txt) if op in ("add", "mul", "sub")]
        check(actual_ops == expected_ops[idx], f"rank computation mismatch on chip {idx}: {actual_ops} != {expected_ops[idx]}")

    verify_links(ots_texts, manifest["topology"], limits, manifest.get("link_dispatch"))

    peers = {}
    for entry in manifest["topology"]:
        x, y = entry[0], entry[1]
        if x == y:
            continue
        peers[tuple(x)] = tuple(y)
        peers[tuple(y)] = tuple(x)

    send_skew = int(limits.get("send_skew", 0))
    recv_skew = int(limits.get("receive_skew", 0))
    events = (
        [(ch_id, cyc, line) for ch_id, cyc, line in manifest["link_dispatch"]]
        if manifest.get("link_dispatch") is not None
        else list(_bootstrap(ots_texts))
    )
    tx, rx = defaultdict(list), defaultdict(list)
    for chip, cyc, line in events:
        m = re.match(r"(send|receive) (0x[0-9a-fA-F]+), (0x[0-9a-fA-F]+),", line)
        check(m is not None, "unknown link instruction")
        op, target, port = m.groups()
        dst = int(target, 16)
        ep = (chip, int(port, 16))
        check(ep in peers and peers[ep][0] == dst, "link peer mismatch")
        if op == "send":
            tx[(chip, dst)].append(cyc + send_skew)
        else:
            rx[(dst, chip)].append(cyc + recv_skew)

    fan = set(tx) - {(b, d), (c, d), (d, again)}
    trees = ({(a, b), (a, c)}, {(a, b), (b, c)}, {(a, c), (c, b)})
    check(set(tx) == set(rx) and len(tx) == 5 and fan in trees, f"unexpected diamond edge set: {sorted(tx)}")
    check(manifest.get("transfers") == 5 and manifest.get("transferred_planes") == 20, "unexpected diamond payload totals")
    for edge, sends in tx.items():
        check(len(sends) == len(rx[edge]) == 4, f"plane count mismatch on edge {edge}")
    for first, second in ((b, c), (c, b)):
        if (first, second) in fan:
            rxs = sorted(rx[(a, first)])
            txs = sorted(tx[(first, second)])
            check(all(y > x for x, y in zip(rxs, txs, strict=True)), "relay causality violated")
    return {"edges": sorted(tx), "fan": sorted(fan)}


def verify_cross_rack_manifest(manifest, topology):
    """Verify multi-rack manifest routes, inter-rack links (11..15), and emitted C2C events against topology."""
    topo_chips = int(topology.get("chips", -2))
    check(int(manifest.get("chips", -1)) == topo_chips, "topology chip count mismatch")

    topo_peers = {}
    for entry in topology.get("links", []):
        if isinstance(entry, dict):
            ca, la = int(entry["a"][0]), int(entry["a"][1])
            cb, lb = int(entry["b"][0]), int(entry["b"][1])
        else:
            ca, la = int(entry[0][0]), int(entry[0][1])
            cb, lb = int(entry[1][0]), int(entry[1][1])
        check((ca, la) not in topo_peers and (cb, lb) not in topo_peers, "duplicate endpoint in topology")
        topo_peers[(ca, la)] = (cb, lb)
        topo_peers[(cb, lb)] = (ca, la)

    events = (
        [(ch_id, cyc, line) for ch_id, cyc, line in manifest["link_dispatch"]]
        if manifest.get("link_dispatch") is not None
        else list(_bootstrap([ch["assembly"] if "assembly" in ch else Path(ch["ots"]).read_text() for ch in manifest["chip"]]))
    )
    emitted_sends = set()
    emitted_recvs = set()
    for chip, _cyc, line in events:
        m = re.match(r"(send|receive) (0x[0-9a-fA-F]+), (0x[0-9a-fA-F]+),", line)
        check(m is not None, "unknown link instruction")
        op, target, port = m.groups()
        tup = (int(chip), int(port, 16), int(target, 16))
        if op == "send":
            emitted_sends.add(tup)
        else:
            emitted_recvs.add(tup)

    observed_inter_rack = []
    for tr in manifest.get("transfer_routes", []):
        path = tr.get("path", [])
        edge_links = tr.get("edge_links")
        check(isinstance(path, list) and len(path) >= 2, "invalid transfer route path")
        check(isinstance(edge_links, list) and len(edge_links) == len(path) - 1, "missing or mismatched edge_links")
        for idx, el in enumerate(edge_links):
            check(len(el) == 4, "invalid edge_links entry")
            u, lu, v, lv = int(el[0]), int(el[1]), int(el[2]), int(el[3])
            check(u == int(path[idx]) and v == int(path[idx + 1]), "edge_links does not match path")
            check(topo_peers.get((u, lu)) == (v, lv), "edge_links disagrees with topology")
            check((u, lu, v) in emitted_sends and (v, lv, u) in emitted_recvs, "route hop lacks emitted send/receive")
            if (u // 256) != (v // 256):
                check(11 <= lu < 16 and 11 <= lv < 16, "inter-rack hop must use links 11..15")
                observed_inter_rack.append((u, lu, v, lv, u // 256, v // 256))

    decl_crossings = manifest.get("rack_crossings", 0)
    check(type(decl_crossings) is int and decl_crossings == len(observed_inter_rack),
          f"rack_crossings mismatch: declared={decl_crossings} != observed={len(observed_inter_rack)}")

    ir_links = manifest.get("inter_rack_links", [])
    check(isinstance(ir_links, list) and len(ir_links) == len(observed_inter_rack),
          f"inter_rack_links count mismatch: {len(ir_links)} != {len(observed_inter_rack)}")
    obs_ir_set = Counter(observed_inter_rack)
    decl_ir_list = []
    for item in ir_links:
        u = int(item["from_chip"])
        lu = int(item["from_link"])
        v = int(item["to_chip"])
        lv = int(item["to_link"])
        rk_from = int(item["from_rack"])
        rk_to = int(item["to_rack"])
        check(rk_from == u // 256 and rk_to == v // 256 and rk_from != rk_to, "invalid inter_rack_links rack ids")
        check(11 <= lu < 16 and 11 <= lv < 16, "inter_rack_links must use links 11..15")
        check(topo_peers.get((u, lu)) == (v, lv), "inter_rack_links disagrees with topology")
        decl_ir_list.append((u, lu, v, lv, rk_from, rk_to))
    check(Counter(decl_ir_list) == obs_ir_set, "inter_rack_links entries do not match observed hops")

    expected_racks = sorted({
        int(c) // 256
        for c in (list(manifest.get("active_compute_chips", [])) + list(manifest.get("relay_chips", [])))
    })
    check(manifest.get("racks_used", expected_racks) == expected_racks,
          f"racks_used mismatch: {manifest.get('racks_used')} != {expected_racks}")
    if decl_crossings > 0:
        check(topo_chips > 256 and len(expected_racks) >= 2, "cross-rack claim requires >256 chips and >=2 active racks")
    return {"racks_used": expected_racks, "rack_crossings": len(observed_inter_rack)}
