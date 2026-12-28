"""Independent backwards feasibility oracle. No imports from the planner."""

from functools import lru_cache
from itertools import combinations, permutations, product


def graphs():
    # All forward DAGs of 1..5 vertices, indegree <=2, with every vertex
    # required for the single result. External inputs do not use scratch.
    for n in range(1, 6):
        choices = [[p for k in range(3) for p in combinations(range(i), k)] for i in range(n)]
        for deps in product(*choices):
            if set().union(*deps) == set(range(n - 1)):
                yield deps


def cases():
    for deps in graphs():
        for slots in range(1, 5):
            # Unrestricted, single pin per node, alternating restricted and
            # unrestricted, last node forced to the first bank.
            for mode in range(4):
                masks = []
                for i in range(len(deps)):
                    masks.append(
                        (
                            (1 << slots) - 1,
                            1 << (i % slots),
                            1 if i % 2 else (1 << slots) - 1,
                            1 if i == len(deps) - 1 else (1 << slots) - 1,
                        )[mode]
                    )
                yield deps, slots, tuple(masks)


def feasible(deps, slots, masks):
    # Consider the last production of any member of the goal. Other
    # members survive that operation in their assigned slots. Pin every
    # missing predecessor to a free slot excluding the destination.
    @lru_cache(None)
    def visit(goal):
        if not goal:
            return True
        used = dict(goal)
        available = set(range(slots)) - set(used.values())
        for node in used:
            prior = tuple(pair for pair in goal if pair[0] != node)
            add = set(deps[node]) - used.keys()
            for homes in permutations(available, len(add)):
                extra = tuple(zip(sorted(add), homes))
                if all(masks[x] & (1 << k) for x, k in extra) and visit(
                    tuple(sorted(prior + extra))
                ):
                    return True
        return False

    end = len(deps) - 1
    return any(visit(((end, s),)) for s in range(slots) if masks[end] & (1 << s))


def verify(deps, slots, masks, steps):
    live = {}
    for op, n, s in steps:
        if op == "drop":
            if live.pop(s) != n:
                raise ValueError("wrong release")
        elif op == "emit":
            if not (0 <= s < slots and 0 <= n < len(deps) and masks[n] & (1 << s)):
                raise ValueError("illegal placement")
            if s in live or n in live.values() or not set(deps[n]) <= set(live.values()):
                raise ValueError("not ready or overwritten")
            live[s] = n
        else:
            raise ValueError("unknown action")
    if len(deps) - 1 not in live.values():
        raise ValueError("lost return")


def once_peak(deps):
    # No replay. Every result must coexist with the inputs at issue.
    def peak(order):
        pos = {v: i for i, v in enumerate(order)}
        last = {v: max([pos[w] for w, d in enumerate(deps) if v in d] + [pos[v]]) for v in order}
        return max(sum(pos[v] <= t <= last[v] for v in order) for t in range(len(order)))

    return min(
        peak(order)
        for order in permutations(range(len(deps)))
        if all(order.index(v) < order.index(i) for i, d in enumerate(deps) for v in d)
    )


def inventory():
    return [(d, s, m, feasible(d, s, m)) for d, s, m in cases()]
