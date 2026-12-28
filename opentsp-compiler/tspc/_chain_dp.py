"""Pareto prefixes for static chain placement, independent of model/tool imports."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChainPrefix:
    chips: int
    latency: int
    bottleneck: int
    stage: object = None
    previous: ChainPrefix | None = None


def insert_prefix(frontiers, key, candidate, *, latency_only=False):
    """Keep all latency/bottleneck tradeoffs with identical future constraints.

    A later stage can flatten a bottleneck difference, making prefix latency
    decisive. Lexicographic pruning loses such valid throughput candidates.
    Different chip occupancies remain separate because placement/handoffs depend
    on occupancy, and terminal layer intervals/meshes remain separate for fusion.
    """
    current = frontiers.setdefault(key, [])
    if latency_only:
        if not current or (candidate.latency, candidate.bottleneck) < (current[0].latency, current[0].bottleneck):
            current[:] = [candidate]
        return
    if any(p.latency <= candidate.latency and p.bottleneck <= candidate.bottleneck for p in current):
        return
    current[:] = [p for p in current if not (
        candidate.latency <= p.latency and candidate.bottleneck <= p.bottleneck)]
    current.append(candidate)


def throughput_frontier(candidates):
    """Nondominated (chips, exact throughput, latency) in O(n log n).

    Sort by increasing chips and decreasing throughput, then query the minimum
    previous latency at equal/higher throughput. A prefix-minimum Fenwick tree
    avoids quadratic frontier comparisons for large model searches.
    """
    ordered = sorted(candidates, key=lambda c: (c['chips'], -c['_throughput'], c['latency']))
    rates = sorted({c['_throughput'] for c in candidates}, reverse=True)
    rank = {rate: i+1 for i, rate in enumerate(rates)}
    minimum = [float('inf')] * (len(rates)+1)
    frontier = []
    for candidate in ordered:
        index = rank[candidate['_throughput']]
        best, query = float('inf'), index
        while query:
            best = min(best, minimum[query])
            query -= query & -query
        if best <= candidate['latency']:
            continue
        frontier.append(candidate)
        while index < len(minimum):
            minimum[index] = min(minimum[index], candidate['latency'])
            index += index & -index
    return frontier
