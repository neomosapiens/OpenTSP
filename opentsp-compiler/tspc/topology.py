"""OpenTSP topology representation and routing."""

import json
import math


def dragonfly_topology(K, links=16):
    """Build standard OpenTSP topology.md section 7 JSON matching C++ Topology::dragonfly(K, links).

    For 1 <= K <= 264: exact single-group Dragonfly (links 0..6 intra-node, 7..10 intra-group).
    For K > 264: multi-rack Dragonfly partitioning 32-node (256-chip) racks with inter-rack links 11..links-1.
    """
    K = int(K)
    links = int(links)
    if K <= 0:
        raise ValueError(f"dragonfly_topology: K must be >= 1 (got {K})")
    edges = []
    if K == 1:
        for l in range(max(1, links)):
            edges.append({"a": [0, l], "b": [0, l]})
        return {"chips": 1, "links": edges}

    N = (K + 7) // 8
    seen = set()

    def add_edge(c1, l1, c2, l2):
        e1, e2 = (c1, l1), (c2, l2)
        if e1 > e2:
            e1, e2 = e2, e1
        if (e1, e2) in seen:
            return
        seen.add((e1, e2))
        edges.append({"a": [e1[0], e1[1]], "b": [e2[0], e2[1]]})

    for m in range(N):
        base = 8 * m
        n = min(8, K - base)
        for i in range(n):
            for l in range(min(7, n - 1)):
                add_edge(base + i, l, base + (i + l + 1) % n, n - 2 - l)

    if K <= 264:
        for m in range(N):
            for p in range(min(32, N - 1)):
                m2, p2 = (m + p + 1) % N, N - 2 - p
                a, b = 8 * m + p // 4, 8 * m2 + p2 // 4
                if a < K and b < K:
                    add_edge(a, 7 + p % 4, b, 7 + p2 % 4)
        edges.sort(key=lambda e: (e["a"][0], e["a"][1], e["b"][0], e["b"][1]))
        return {"chips": K, "links": edges}

    NODES_PER_GROUP = 32
    R = (N + NODES_PER_GROUP - 1) // NODES_PER_GROUP
    for g in range(R):
        gbase = g * NODES_PER_GROUP
        ng = min(NODES_PER_GROUP, N - gbase)
        for ln in range(ng):
            m = gbase + ln
            for p in range(min(32, ng - 1)):
                m2, p2 = gbase + (ln + p + 1) % ng, ng - 2 - p
                a, b = 8 * m + p // 4, 8 * m2 + p2 // 4
                if a < K and b < K:
                    add_edge(a, 7 + p % 4, b, 7 + p2 % 4)

    ext_links = max(0, links - 11)
    if ext_links > 0 and R > 1:
        if R - 1 <= 8 * ext_links:
            for g in range(R):
                ng1 = min(NODES_PER_GROUP, N - g * NODES_PER_GROUP)
                for g2 in range(g + 1, R):
                    ng2 = min(NODES_PER_GROUP, N - g2 * NODES_PER_GROUP)
                    shared = min(ng1, ng2)
                    d12 = (g2 - g - 1 + R) % R
                    d21 = (g - g2 - 1 + R) % R
                    if R - 1 <= ext_links:
                        for ln in range(shared):
                            m1, m2 = g * NODES_PER_GROUP + ln, g2 * NODES_PER_GROUP + ln
                            for k in range(8):
                                a, b = 8 * m1 + k, 8 * m2 + k
                                if a < K and b < K:
                                    add_edge(a, 11 + d12, b, 11 + d21)
                    elif R - 1 <= 8 * ext_links:
                        for ln in range(shared):
                            m1, m2 = g * NODES_PER_GROUP + ln, g2 * NODES_PER_GROUP + ln
                            a, la = 8 * m1 + d12 // ext_links, 11 + (d12 % ext_links)
                            b, lb = 8 * m2 + d21 // ext_links, 11 + (d21 % ext_links)
                            if a < K and b < K:
                                add_edge(a, la, b, lb)
        else:
            W = int(math.ceil(math.sqrt(R)))
            H = (R + W - 1) // W
            row_slots = W - 1
            if (W - 1) + (H - 1) <= 8 * ext_links:
                for g in range(R):
                    ng1 = min(NODES_PER_GROUP, N - g * NODES_PER_GROUP)
                    r1, c1 = g // W, g % W
                    for g2 in range(g + 1, R):
                        ng2 = min(NODES_PER_GROUP, N - g2 * NODES_PER_GROUP)
                        r2, c2 = g2 // W, g2 % W
                        if r1 != r2 and c1 != c2:
                            continue
                        shared = min(ng1, ng2)
                        if r1 == r2:
                            p12 = (c2 - c1 - 1 + W) % W
                            p21 = (c1 - c2 - 1 + W) % W
                        else:
                            p12 = row_slots + (r2 - r1 - 1 + H) % H
                            p21 = row_slots + (r1 - r2 - 1 + H) % H
                        for ln in range(shared):
                            m1, m2 = g * NODES_PER_GROUP + ln, g2 * NODES_PER_GROUP + ln
                            a, la = 8 * m1 + p12 // ext_links, 11 + (p12 % ext_links)
                            b, lb = 8 * m2 + p21 // ext_links, 11 + (p21 % ext_links)
                            if a < K and b < K:
                                add_edge(a, la, b, lb)
            else:
                k, stride = 0, 1
                while stride < R and 2 * (k + 1) <= 8 * ext_links:
                    p12, p21 = 2 * k, 2 * k + 1
                    for g in range(R):
                        g2 = (g + stride) % R
                        if 2 * stride == R and g >= g2:
                            continue
                        ng1 = min(NODES_PER_GROUP, N - g * NODES_PER_GROUP)
                        ng2 = min(NODES_PER_GROUP, N - g2 * NODES_PER_GROUP)
                        shared = min(ng1, ng2)
                        for ln in range(shared):
                            m1, m2 = g * NODES_PER_GROUP + ln, g2 * NODES_PER_GROUP + ln
                            a, la = 8 * m1 + p12 // ext_links, 11 + (p12 % ext_links)
                            b, lb = 8 * m2 + p21 // ext_links, 11 + (p21 % ext_links)
                            if a < K and b < K:
                                add_edge(a, la, b, lb)
                    k += 1
                    stride <<= 1

    edges.sort(key=lambda e: (e["a"][0], e["a"][1], e["b"][0], e["b"][1]))
    return {"chips": K, "links": edges}


def load_topology(path):
    """Load and validate an OpenTSP topology.md section 7 JSON file."""
    with open(path) as f:
        topo = json.load(f)
    if not isinstance(topo, dict) or "chips" not in topo or "links" not in topo:
        raise ValueError(f"invalid OpenTSP topology JSON: {path}")
    raw_chips = topo["chips"]
    if type(raw_chips) is not int or raw_chips <= 0:
        raise ValueError(f"{path}: chips must be a positive integer")
    K = raw_chips
    used = set()
    for i, e in enumerate(topo["links"]):
        a, b = tuple(e["a"]), tuple(e["b"])
        if len(a) != 2 or len(b) != 2:
            raise ValueError(f"{path}: links[{i}] invalid endpoint")
        for c, l in (a, b):
            if type(c) is not int or type(l) is not int:
                raise ValueError(f"{path}: links[{i}] endpoint entries must be integers")
            if not (0 <= c < K):
                raise ValueError(f"{path}: links[{i}] chip {c} out of range 0..{K - 1}")
            if l < 0:
                raise ValueError(f"{path}: links[{i}] link {l} must be nonnegative")
        if a in used or b in used:
            raise ValueError(f"{path}: duplicate endpoint in links[{i}]")
        used.add(a)
        used.add(b)
    return topo


def _topology_adj(topo):
    adj = {}
    for e in topo["links"]:
        ca, la = int(e["a"][0]), int(e["a"][1])
        cb, lb = int(e["b"][0]), int(e["b"][1])
        adj.setdefault(ca, []).append((cb, la))
        if (cb, lb) != (ca, la):
            adj.setdefault(cb, []).append((ca, lb))
    return adj


def topology_route_hops(topo, src, dst, adj=None, *, cost_domain="uniform"):
    """Return a shortest route, or [] for invalid/disconnected chip endpoints.

    The default minimizes hop count on arbitrary wiring. Physical link latency
    does not implicitly become a routing metric. ``dragonfly_hierarchy`` is an
    explicit assertion that the graph uses the generated eight-chip-node layout:
    it preserves that layout's historical dimensionless costs 1/100/120. These
    heuristic costs are not device-cycle or wall-clock predictions. Equal-cost
    paths use chip-ID tie breaking; unique shortest routes survive renumbering.

    The optional adjacency is the cache returned by ``_topology_adj``. Routing
    policy is an API argument, leaving the physical OpenTSP JSON schema intact.
    """
    if cost_domain not in ("uniform", "dragonfly_hierarchy"):
        raise ValueError("cost_domain must be uniform or dragonfly_hierarchy")
    import heapq
    K = int(topo["chips"])
    if src < 0 or src >= K or dst < 0 or dst >= K:
        return []
    if src == dst:
        return [src]
    if adj is None:
        adj = _topology_adj(topo)
    dist = {src: 0}
    prev = {src: src}
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist.get(u):
            continue
        if u == dst:
            break
        for v, l in adj.get(u, ()):
            w = 1
            if cost_domain == "dragonfly_hierarchy":
                w = 1 if (u // 8 == v // 8 and l <= 6) else (100 if l <= 10 else 120)
            nd = d + w
            if nd < dist.get(v, 10**18):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if dst not in prev:
        return []
    path = []
    x = dst
    while x != src:
        path.append(x)
        x = prev[x]
    path.append(src)
    path.reverse()
    return path
