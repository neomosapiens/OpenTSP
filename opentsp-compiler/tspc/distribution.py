"""Logical placement and verification, independent of target timing."""

import heapq
from itertools import combinations, islice, permutations

from .contracts import CompilationError, DistributedPlan, digest

COLLECTIVES = frozenset(("all_reduce", "reduce_scatter", "all_gather", "all_to_all"))


def _a2a_peer_ranks(group, counts):
    size = len(group)
    return {
        group[idx]
        for idx in range(size)
        if any(
            counts[idx * size + other] > 0 or counts[other * size + idx] > 0
            for other in range(size)
            if other != idx
        )
    }


def _ports(op, rank, config):
    if op.kind not in COLLECTIVES:
        return (rank,) * len(op.operands), (rank,) * len(op.results)
    from .collectives import _ALGORITHMS, describe

    attrs = dict(op.attrs)
    group = attrs.pop("ranks", ())
    has_vectors = "vectors" in attrs
    vectors = attrs.pop("vectors", None)
    allowed = {"algorithm"}
    if op.kind in ("reduce_scatter", "all_gather", "all_to_all"):
        allowed.add("counts")
    if op.kind in ("reduce_scatter", "all_reduce"):
        allowed.update(("kind", "tree"))
    if (
        not group
        or set(attrs) - allowed
        or any(type(i) is not int or not 0 <= i < config.ranks for i in group)
        or len(set(group)) != len(group)
        or len({r * config.stages // config.ranks for r in (*group, rank)}) != 1
    ):
        raise CompilationError(
            "ConflictingConstraints", "collective", "invalid participants, stages or attributes"
        )
    if has_vectors and (type(vectors) is not int or vectors < 1):
        raise CompilationError(
            "ConflictingConstraints", "collective", "invalid participants, stages or attributes"
        )
    size = len(group)
    if op.kind == "all_to_all" and "counts" in attrs:
        algorithm = attrs.get("algorithm", "auto")
        if type(algorithm) is not str or algorithm not in _ALGORITHMS["all_to_all"]:
            raise CompilationError(
                "ConflictingConstraints", "collective", "invalid collective algorithm"
            )
        if attrs["counts"] is None:
            raise CompilationError(
                "ConflictingConstraints", "collective", "invalid all_to_all counts"
            )
        counts = tuple(attrs["counts"])
        if (
            len(counts) != size * size
            or any(type(c) is not int or c < 0 for c in counts)
            or sum(counts) <= 0
        ):
            raise CompilationError(
                "ConflictingConstraints", "collective", "invalid all_to_all counts"
            )
        total = sum(counts)
        if len(op.operands) != total or len(op.results) != total:
            raise CompilationError("ConflictingConstraints", "collective", "incorrect collective arity")
        in_ranks = tuple(
            group[src]
            for src in range(size)
            for dst in range(size)
            for _ in range(counts[src * size + dst])
        )
        out_ranks = tuple(
            group[dst]
            for dst in range(size)
            for src in range(size)
            for _ in range(counts[src * size + dst])
        )
        return in_ranks, out_ranks
    if not has_vectors:
        # Mirror Source/Collective.cpp:154 vector inference from operand/result arity.
        if op.kind == "all_gather":
            vectors = len(op.operands)
        elif op.kind == "reduce_scatter":
            vectors = len(op.results)
        elif op.kind == "all_to_all":
            vectors = len(op.operands) // (size * size)
        else:
            vectors = len(op.operands) // size
        if vectors <= 0:
            raise CompilationError(
                "ConflictingConstraints", "collective", "incorrect collective arity"
            )
    if op.kind in ("reduce_scatter", "all_gather"):
        if "counts" in attrs:
            if attrs["counts"] is None:
                raise CompilationError(
                    "ConflictingConstraints", "collective", "invalid collective counts"
                )
        else:
            # Mirror Source/Collective.cpp:161 default contiguous partition.
            attrs["counts"] = tuple(
                vectors // size + (1 if r < vectors % size else 0) for r in range(size)
            )
    if "algorithm" in attrs and (
        type(attrs["algorithm"]) is not str or attrs["algorithm"] not in _ALGORITHMS[op.kind]
    ):
        raise CompilationError(
            "ConflictingConstraints", "collective", "invalid collective algorithm"
        )
    _, inputs, outputs = describe(op.kind, group, vectors, 1, "f32", **attrs)
    if len(op.operands) != inputs or len(op.results) != outputs:
        raise CompilationError("ConflictingConstraints", "collective", "incorrect collective arity")
    full = tuple(i for i in group for _ in range(vectors))
    parts = tuple(i for i, n in zip(group, attrs.get("counts", ())) for _ in range(n))
    if op.kind == "all_to_all":
        full = tuple(i for i in full for _ in group)
    return (
        parts if op.kind == "all_gather" else full,
        parts if op.kind == "reduce_scatter" else full,
    )


def _crossings(nodes, inputs, outputs):
    producer = {}
    for i, op in enumerate(nodes):
        for slot, v in enumerate(op.operands):
            if v in producer:
                origin, src = producer[v]
                rank = inputs[i][slot]
                if src != rank:
                    yield origin, i, slot, rank, v
        for v, r in zip(op.results, outputs[i], strict=True):
            if v:
                producer[v] = i, r


def _plan(program, config, proposal):
    n = len(program.nodes)
    ranks = config.ranks
    collective = any(op.kind in COLLECTIVES for op in program.nodes)
    if n < ranks and ranks > 1 and not collective:
        raise CompilationError(
            "ConflictingConstraints", "partition", "too few operations for nonempty ranks"
        )
    owners = proposal
    ports = [_ports(op, r, config) for op, r in zip(program.nodes, owners)]
    inputs = tuple(p[0] for p in ports)
    outputs = tuple(p[1] for p in ports)
    used = set()
    for op, pair in zip(program.nodes, ports):
        if op.kind == "all_to_all":
            attrs = dict(op.attrs)
            if "counts" in attrs:
                if ranks == 1 and len(attrs["ranks"]) == 1 and sum(attrs["counts"]) > 0:
                    used.add(attrs["ranks"][0])
                else:
                    used.update(_a2a_peer_ranks(attrs["ranks"], attrs["counts"]))
                continue
        for group in pair:
            used.update(group)
    if (
        len(owners) != n
        or (config.owners and owners != config.owners)
        or (n and used != set(range(ranks)))
    ):
        raise CompilationError(
            "ConflictingConstraints", "partition", "one owner per operation, all ranks active"
        )
    stages = tuple(r * config.stages // ranks for r in owners)
    edges = tuple(_crossings(program.nodes, inputs, outputs))
    if any(stages[a] > stages[b] for a, b, *_ in edges):
        raise CompilationError("ConflictingConstraints", "partition", "backward pipeline crossing")
    if config.stages > 1:
        reached = set()
        source = {}
        for i, node in enumerate(program.nodes):
            if stages[i] == 0 or any(
                v in source and source[v] in reached and stages[i] - stages[source[v]] <= 1
                for v in node.operands
            ):
                reached.add(i)
            for v in node.results:
                if v:
                    source[v] = i
        returns = {v.name for v in program.outputs}
        if not any(
            stages[i] == config.stages - 1 and returns.intersection(program.nodes[i].results)
            for i in reached
        ):
            raise CompilationError("PlanningUnresolved", "partition", "no ordered path to a return")
    return DistributedPlan(program.revision, digest(config), owners, edges, stages, inputs, outputs)


def _dependency_cuts(program, ranks, stages):
    """Yield ordered cuts aligned to deep dependency chains reaching outputs (before blind scan)."""
    if stages <= 1 or ranks < 2:
        return
    n = len(program.nodes)
    producer = {}
    deps = []
    for i, op in enumerate(program.nodes):
        parents = []
        for v in op.operands:
            p = producer.get(v)
            if p is not None and p < i and p not in parents:
                parents.append(p)
        deps.append(parents)
        for v in op.results:
            if v:
                producer[v] = i
    # Compute longest dependency chain ending at each node.
    depth = [1] * n
    pred = [-1] * n
    for i in range(n):
        for p in deps[i]:
            if depth[p] + 1 > depth[i]:
                depth[i] = depth[p] + 1
                pred[i] = p
    returns = {v.name for v in program.outputs}
    # Start from returned nodes ordered by descending chain depth.
    end_nodes = sorted(
        (i for i, op in enumerate(program.nodes) if returns.intersection(op.results) and depth[i] >= stages),
        key=lambda i: (-depth[i], -i),
    )
    for end in end_nodes:
        chain = []
        cur = end
        while cur >= 0:
            chain.append(cur)
            cur = pred[cur]
        chain.reverse()
        # Place stage boundaries directly at the last `ranks - 1` transitions of the chain (and shifted windows).
        for start_off in range(len(chain) - (ranks - 1), -1, -1):
            cuts = tuple(chain[start_off : start_off + (ranks - 1)])
            if len(cuts) == ranks - 1 and cuts[0] >= 1 and cuts[-1] < n and all(a < b for a, b in zip(cuts, cuts[1:])):
                yield cuts


def _collective_group_info(program, ranks, stages):
    """Extract fixed stage/owner and peer-contributing ranks for collective ops, or None if invalid."""
    fixed_stage = {}
    fixed_owner = {}
    fixed_used = set()
    for i, op in enumerate(program.nodes):
        if op.kind not in COLLECTIVES:
            continue
        attrs = dict(op.attrs)
        group = attrs.get("ranks", ())
        if (
            not group
            or any(type(r) is not int or not 0 <= r < ranks for r in group)
            or len(set(group)) != len(group)
        ):
            return None
        g_stages = {r * stages // ranks for r in group}
        if len(g_stages) != 1:
            return None
        fixed_stage[i] = next(iter(g_stages))
        fixed_owner[i] = group[0]
        if op.kind == "all_to_all" and "counts" in attrs:
            counts = attrs["counts"]
            size = len(group)
            if (
                isinstance(counts, (tuple, list))
                and len(counts) == size * size
                and all(type(c) is int and c >= 0 for c in counts)
                and sum(counts) > 0
            ):
                # Count only ranks with actual off-diagonal peer traffic (zero rows/cols and
                # self-only diagonal entries do not satisfy productive-rank qualification alone).
                # Mirror coordinator.py's ranks==1 global singleton exemption without inventing
                # peer ranks in multi-rank deployments.
                if ranks == 1 and len(group) == 1:
                    fixed_used.add(group[0])
                else:
                    fixed_used.update(_a2a_peer_ranks(group, counts))
                continue
        fixed_used.update(group)
    return fixed_stage, fixed_owner, fixed_used


def _stage_aligned_proposals(program, config, initial):
    """Yield stage-consistent, all-rank-covering owner tuples (iterative DP, no recursion)."""
    n = len(program.nodes)
    ranks = config.ranks
    stages = config.stages
    info = _collective_group_info(program, ranks, stages)
    if info is None or n == 0:
        return
    fixed_stage, fixed_owner, fixed_used = info
    ranks_in_stage = [
        [r for r in range(ranks) if r * stages // ranks == s] for s in range(stages)
    ]

    producer = {}
    parents = [[] for _ in range(n)]
    children = [[] for _ in range(n)]
    for i, op in enumerate(program.nodes):
        seen_p = set()
        for v in op.operands:
            p = producer.get(v)
            if p is not None and p < i and p not in seen_p:
                seen_p.add(p)
                parents[i].append(p)
                children[p].append(i)
        for v in op.results:
            if v:
                producer[v] = i

    def _propagate_bounds(lo, hi):
        for i in range(n):
            for p in parents[i]:
                if lo[p] > lo[i]:
                    lo[i] = lo[p]
        for i in range(n - 1, -1, -1):
            for c in children[i]:
                if hi[c] < hi[i]:
                    hi[i] = hi[c]
        return all(lo[i] <= hi[i] for i in range(n))

    base_lo = [fixed_stage[i] if i in fixed_stage else 0 for i in range(n)]
    base_hi = [fixed_stage[i] if i in fixed_stage else stages - 1 for i in range(n)]
    if not _propagate_bounds(base_lo, base_hi):
        return

    def _complete(pinned):
        lo = list(base_lo)
        hi = list(base_hi)
        for i, s in pinned.items():
            if s > lo[i]:
                lo[i] = s
            if s < hi[i]:
                hi[i] = s
        if not _propagate_bounds(lo, hi):
            return None
        unused_pool = [
            [r for r in reversed(ranks_in_stage[s]) if r not in fixed_used]
            for s in range(stages)
        ]
        used_count = len(fixed_used)
        # Count pinned non-collective ops per stage so free ops do not starve a pinned stage's unused ranks.
        forced = [0] * stages
        for j, s in pinned.items():
            if j not in fixed_owner:
                forced[s] += 1
        stage_of = [0] * n
        owners = [0] * n
        for i in range(n):
            for p in parents[i]:
                if stage_of[p] > lo[i]:
                    lo[i] = stage_of[p]
            if lo[i] > hi[i]:
                return None
            if i in fixed_owner:
                s = fixed_stage[i]
                stage_of[i] = s
                owners[i] = fixed_owner[i]
                continue
            if i in pinned:
                s = pinned[i]
                if not (lo[i] <= s <= hi[i]):
                    return None
                forced[s] -= 1
            else:
                # Prefer a feasible stage with surplus unused ranks beyond pinned demand.
                pref = min(max(initial[i] * stages // ranks, lo[i]), hi[i])
                s = None
                for cand in range(lo[i], hi[i] + 1):
                    if len(unused_pool[cand]) > forced[cand]:
                        s = cand
                        break
                if s is None:
                    for cand in range(lo[i], hi[i] + 1):
                        if unused_pool[cand]:
                            s = cand
                            break
                if s is None:
                    s = pref
            stage_of[i] = s
            if unused_pool[s]:
                pick = unused_pool[s].pop()
                used_count += 1
            else:
                pool = ranks_in_stage[s]
                pick = initial[i] if initial[i] in pool else pool[0]
            owners[i] = pick
        if used_count != ranks:
            return None
        return tuple(owners)

    if stages == 1:
        cand = _complete({})
        if cand is not None:
            yield cand
        return

    # Iterative bottom-up DP keeping bounded alternative predecessors per (node, stage).
    # Avoids Python recursion limits on 1000+ node chains and searches alternative stage cuts
    # (e.g. when a shorter prefix terminates before reaching a required stage-0 collective).
    max_preds = 4
    depth = [1] * n
    reach_len = [[0] * stages for _ in range(n)]
    reach_fixed = [[False] * stages for _ in range(n)]
    preds = [[() for _ in range(stages)] for _ in range(n)]
    for i in range(n):
        is_fixed = i in fixed_stage
        for p in parents[i]:
            if depth[p] + 1 > depth[i]:
                depth[i] = depth[p] + 1
        if base_lo[i] <= 0 <= base_hi[i]:
            s0_cands = [
                (
                    reach_fixed[p][0],
                    reach_len[p][0],
                    p,
                    0,
                )
                for p in parents[i]
                if reach_len[p][0] > 0
            ]
            if s0_cands:
                s0_cands.sort(key=lambda item: (-int(item[0]), -item[1], -item[2]))
                kept0 = s0_cands[:max_preds]
                reach_len[i][0] = kept0[0][1] + 1
                reach_fixed[i][0] = is_fixed or kept0[0][0]
                preds[i][0] = tuple((item[2], item[3]) for item in kept0)
            else:
                reach_len[i][0] = 1
                reach_fixed[i][0] = is_fixed
                preds[i][0] = ((-1, -1),)
        lo_s = max(1, base_lo[i])
        hi_s = base_hi[i]
        for s in range(lo_s, hi_s + 1):
            cands = []
            for p in parents[i]:
                if reach_len[p][s - 1] > 0:
                    cands.append((reach_fixed[p][s - 1], reach_len[p][s - 1], 1, p, s - 1))
                if reach_len[p][s] > 0:
                    cands.append((reach_fixed[p][s], reach_len[p][s], 0, p, s))
            if not cands:
                continue
            cands.sort(key=lambda item: (-int(item[0]), -item[1], -item[2], -item[3]))
            # Preserve at least one transition (s-1) and one same-stage (s) predecessor if both exist.
            chosen = []
            seen_pair = set()
            for want_trans in (1, 0):
                for item in cands:
                    if item[2] == want_trans:
                        pair = (item[3], item[4])
                        if pair not in seen_pair:
                            seen_pair.add(pair)
                            chosen.append(item)
                        break
            for item in cands:
                if len(chosen) >= max_preds:
                    break
                pair = (item[3], item[4])
                if pair not in seen_pair:
                    seen_pair.add(pair)
                    chosen.append(item)
            reach_len[i][s] = max(item[1] for item in chosen) + 1
            reach_fixed[i][s] = is_fixed or any(item[0] for item in chosen)
            preds[i][s] = tuple((item[3], item[4]) for item in chosen)

    returns = {v.name for v in program.outputs}
    end_nodes = sorted(
        (
            i
            for i, op in enumerate(program.nodes)
            if returns.intersection(op.results) and reach_len[i][stages - 1] > 0
        ),
        key=lambda i: (-int(reach_fixed[i][stages - 1]), -reach_len[i][stages - 1], -depth[i], -i),
    )
    max_attempts = max(config.search_limit * 4, 64)
    max_steps = max(max_attempts * 64, n * 4, 4096)
    max_yields = max(config.search_limit, 1)
    attempts = 0
    steps = 0
    seen_cands = set()
    for end in end_nodes:
        if attempts >= max_attempts or steps >= max_steps or len(seen_cands) >= max_yields:
            break
        # Explicit iterative DFS stack of [node, stage, next_pred_idx]; cur_chain maps node -> stage.
        stack = [[end, stages - 1, 0]]
        cur_chain = {end: stages - 1}
        while stack and attempts < max_attempts and steps < max_steps and len(seen_cands) < max_yields:
            steps += 1
            frame = stack[-1]
            node, s, idx = frame
            options = preds[node][s]
            if idx >= len(options):
                stack.pop()
                del cur_chain[node]
                continue
            frame[2] = idx + 1
            pn, ps = options[idx]
            if pn < 0:
                attempts += 1
                cand = _complete(cur_chain)
                if cand is not None and cand not in seen_cands:
                    seen_cands.add(cand)
                    yield cand
                continue
            if pn in cur_chain:
                continue
            cur_chain[pn] = ps
            stack.append([pn, ps, 0])


def _component_proposals(program, config):
    """Yield compact O(n) non-monotone ownerships for single-stage separated components and interleaving."""
    n = len(program.nodes)
    ranks = config.ranks
    if config.stages != 1 or ranks < 2 or n < ranks:
        return
    # Iterative union-find with path halving over producer -> consumer SSA edges (excludes weights).
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    producer = {}
    for i, op in enumerate(program.nodes):
        ri = find(i)
        for v in op.operands:
            p = producer.get(v)
            if p is not None and p < i:
                rp = find(p)
                if rp != ri:
                    if rp < ri:
                        parent[ri] = rp
                        ri = rp
                    else:
                        parent[rp] = ri
        for v in op.results:
            if v:
                producer[v] = i

    by_root = {}
    for i in range(n):
        by_root.setdefault(find(i), []).append(i)
    comps = list(by_root.values())
    if len(comps) >= 2:
        # Precompute per-component tensor element weights and productive (non-Identity) op counts
        # in O(n + |values|). Avoids quadratic/exponential blowups on large disconnected graphs.
        tensor_elems = {}
        for spec in (*program.inputs, *program.outputs, *program.values):
            if spec.name and spec.shape and all(type(d) is int and d >= 0 for d in spec.shape):
                vol = 1
                for d in spec.shape:
                    vol *= d
                tensor_elems[spec.name] = max(tensor_elems.get(spec.name, 0), vol)

        comp_weights = []
        comp_prod = []
        has_pure_identity = False
        has_productive = False
        for members in comps:
            total = 0
            seen_names = set()
            prod = 0
            for idx in members:
                op = program.nodes[idx]
                if op.kind.lower() != "identity":
                    prod += 1
                for nm in op.results:
                    if nm and nm not in seen_names:
                        seen_names.add(nm)
                        total += tensor_elems.get(nm, 1)
            comp_weights.append(total)
            comp_prod.append(prod)
            if prod > 0:
                has_productive = True
            else:
                has_pure_identity = True

        def _lpt_pack(order, weights):
            heap = [(0, 0, r) for r in range(ranks)]
            heapq.heapify(heap)
            owners = [0] * n
            used = 0
            for ci in order:
                w, c, r = heapq.heappop(heap)
                if c == 0:
                    used += 1
                members = comps[ci]
                for idx in members:
                    owners[idx] = r
                heapq.heappush(heap, (w + weights[ci], c + len(members), r))
            return tuple(owners) if used == ranks else None

        # When both productive components and pure-Identity (zero-compute pass-through) components
        # exist, prioritize one balanced assignment that distributes genuine productive ops across
        # ranks before round-robin (keeps Identity connectivity inside its component).
        if has_pure_identity and has_productive:
            prod_order = sorted(
                range(len(comps)),
                key=lambda ci: (-comp_prod[ci], -comp_weights[ci], -len(comps[ci]), comps[ci][0]),
            )
            prod_owners = _lpt_pack(prod_order, comp_prod)
            if prod_owners is not None:
                yield prod_owners

        # Round-robin by component (with deterministic cyclic shifts) keeps each component local.
        limit_shifts = min(ranks, max(config.search_limit, 1))
        for shift in range(limit_shifts):
            owners = [0] * n
            used = set()
            for ci, members in enumerate(comps):
                r = (ci + shift) % ranks
                used.add(r)
                for idx in members:
                    owners[idx] = r
            if len(used) == ranks:
                yield tuple(owners)
        # Size-balanced LPT packing across ranks.
        size_order = sorted(range(len(comps)), key=lambda ci: (-len(comps[ci]), comps[ci][0]))
        size_owners = _lpt_pack(size_order, [len(c) for c in comps])
        if size_owners is not None:
            yield size_owners
        # Tensor-weight-balanced LPT packing across ranks (covers unequal disconnected word demands).
        weight_order = sorted(
            range(len(comps)),
            key=lambda ci: (-comp_weights[ci], -len(comps[ci]), comps[ci][0]),
        )
        weight_owners = _lpt_pack(weight_order, comp_weights)
        if weight_owners is not None:
            yield weight_owners
    # Stride interleaving fallback (covers non-monotone splits when fewer components than ranks).
    yield tuple(i % ranks for i in range(n))


def proposals(program, config):
    n = len(program.nodes)
    ranks = config.ranks
    initial = config.owners or tuple(i * ranks // n for i in range(n))
    if config.owners:
        yield initial
        return
    has_collective = any(op.kind in COLLECTIVES for op in program.nodes)
    if has_collective:
        seen = set()
        info = _collective_group_info(program, ranks, config.stages)
        if info is not None:
            fixed_stage, _, fixed_used = info
            initial_ok = all(initial[i] * config.stages // ranks == s for i, s in fixed_stage.items())
            initial_used = set(fixed_used)
            for i, r in enumerate(initial):
                if i not in fixed_stage:
                    initial_used.add(r)
            if initial_ok and (initial_used == set(range(ranks)) or n == 0):
                seen.add(initial)
                yield initial
            if ranks >= 2:
                for owners in _stage_aligned_proposals(program, config, initial):
                    if owners not in seen:
                        seen.add(owners)
                        yield owners
        if not seen:
            yield initial
        return
    yield initial
    if ranks < 2 or n < ranks:
        return
    seen = {initial}
    if n > ranks:
        for cuts in _dependency_cuts(program, ranks, config.stages):
            owners = tuple(
                r for r, (a, b) in enumerate(zip((0, *cuts), (*cuts, n))) for _ in range(b - a)
            )
            if owners not in seen:
                seen.add(owners)
                yield owners
    if config.stages > 1:
        for owners in _stage_aligned_proposals(program, config, initial):
            if owners not in seen:
                seen.add(owners)
                yield owners
    else:
        for owners in _component_proposals(program, config):
            if owners not in seen:
                seen.add(owners)
                yield owners
    if n > ranks:
        for cuts in combinations(range(1, n), ranks - 1):
            owners = tuple(
                r for r, (a, b) in enumerate(zip((0, *cuts), (*cuts, n))) for _ in range(b - a)
            )
            if owners not in seen:
                seen.add(owners)
                yield owners


def plans(program, config):
    found = False
    last = None
    for owners in islice(proposals(program, config), config.search_limit):
        try:
            plan = _plan(program, config, owners)
        except CompilationError as exc:
            if exc.verdict != "PlanningUnresolved":
                raise
            last = exc
            continue
        found = True
        yield plan
    if not found:
        raise last


def partition(program, config):
    return next(plans(program, config))


def verify_plan(program, config, plan):
    if plan != _plan(program, config, plan.owners):
        raise CompilationError(
            "InvariantViolation", "partition", "plan differs from source uses and pins"
        )
    # Reconstruct each operand occurrence from locally resident values or
    # exactly one matching crossing. Inputs can be replicated.
    delivered = {(dst, slot): (src, rank, v) for src, dst, slot, rank, v in plan.transfers}
    available = {x.name: None for x in program.inputs}
    available.update(dict.fromkeys(name for name, _ in program.weights))
    for i, op in enumerate(program.nodes):
        for j, v in enumerate(op.operands):
            if not v:
                continue
            src = available[v]
            rank = plan.operand_ranks[i][j]
            if src is not None and src[1] != rank:
                if delivered.pop((i, j), None) != (src[0], rank, v):
                    raise ValueError("missing ordered transfer")
        available.update(
            {v: (i, r) for v, r in zip(op.results, plan.result_ranks[i], strict=True) if v}
        )
    if delivered or any(v.name not in available for v in program.outputs):
        raise ValueError("unconsumed transfer or absent return")


def bindings(config):
    if config.binding:
        yield config.binding
        return
    yield from islice(permutations(range(config.ranks)), config.search_limit)


def candidates(program, config):
    """Diagonal enumeration gives both repartitioning and rebinding a bounded chance."""
    cuts = iter(plans(program, config))
    maps = iter(bindings(config))
    logical = []
    physical = []
    remaining = config.search_limit
    for diagonal in range(config.search_limit):
        p = next(cuts, None)
        b = next(maps, None)
        if p is not None:
            logical.append(p)
        if b is not None:
            physical.append(b)
        if diagonal > len(logical) + len(physical) - 2:
            return
        for i in range(min(diagonal, len(logical) - 1), -1, -1):
            j = diagonal - i
            if j < len(physical):
                yield logical[i], physical[j]
                remaining -= 1
                if not remaining:
                    return
