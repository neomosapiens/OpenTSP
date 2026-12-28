"""Time-ordered discrete-event service replay with resource reservation and joint SLO evaluation."""

from __future__ import annotations

from math import ceil

from .contracts import (
    ArrivalEvent,
    CandidateEvaluation,
    ReplayReport,
    ServiceRequirements,
    _is_finite_num,
    _is_int,
)


def quantile(values: list[int | float], p: float, estimator: str = "nearest_rank") -> int | float:
    if not values:
        raise ValueError("cannot compute quantile of empty observation set")
    if not _is_finite_num(p) or not (0.0 < float(p) <= 1.0):
        raise ValueError(f"quantile p must be finite in (0, 1], got {p!r}")
    if estimator not in ("nearest_rank", "linear"):
        raise ValueError(f"unsupported quantile estimator: {estimator!r}")
    s = sorted(values)
    n = len(s)
    if estimator == "nearest_rank":
        idx = max(0, min(n - 1, ceil(p * n) - 1))
        return s[idx]
    # linear interpolation
    pos = p * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    if frac == 0:
        return s[lo]
    return float(s[lo]) * (1.0 - frac) + float(s[hi]) * frac


def _max_overlap(intervals: list[tuple[int | float, int | float]]) -> int:
    if not intervals:
        return 0
    events = []
    for start, end in intervals:
        if end > start:
            events.append((start, 1))
            events.append((end, -1))
    # Process releases (-1) before acquisitions (+1) at identical timestamps.
    events.sort(key=lambda item: (item[0], item[1]))
    cur = 0
    best = 0
    for _, delta in events:
        cur += delta
        if cur > best:
            best = cur
    return best


def _earliest_replica_slot(
    buf_release: list[list[int | float]],
    next_issue: list[int | float],
    res_free: list[dict[str, int | float]],
    last_variant: list[str | None],
    switch_costs: dict[tuple[str, str], int | float],
    target_variant: str,
    effective_arrival: int | float,
    startup_delay: int | float,
) -> tuple[int, int, int | float, int | float]:
    best = None
    for r in range(len(buf_release)):
        slot_idx = min(range(len(buf_release[r])), key=lambda i: (buf_release[r][i], i))
        sw = 0
        if last_variant[r] is not None and last_variant[r] != target_variant:
            sw = switch_costs.get((last_variant[r], target_variant), 0)
        t0 = max(effective_arrival, buf_release[r][slot_idx], startup_delay) + sw
        t0 = max(t0, next_issue[r])
        key = (t0, r, slot_idx)
        if best is None or key < best[:3]:
            best = (*key, sw)
    assert best is not None
    return best[1], best[2], best[0], best[3]


def _simulate_single_request_stages(
    stages,
    t0: int | float,
    rep_res: dict[str, int | float],
    global_pools: dict[str, list[int | float]],
) -> tuple[int | float, int | float, int | float, list[tuple[int | float, int | float]]]:
    t = t0
    first_stage_start: int | float | None = None
    active_chip_work = 0
    link_intervals = []
    for st in stages:
        if st.resource.startswith("global:"):
            pool = global_pools.setdefault(st.resource, [0])
            idx = min(range(len(pool)), key=lambda k: (pool[k], k))
            ts = max(t, pool[idx])
            te = ts + st.duration
            pool[idx] = te
            link_intervals.append((ts, te))
        else:
            ts = max(t, rep_res.get(st.resource, 0))
            te = ts + st.duration
            rep_res[st.resource] = te
        if first_stage_start is None:
            first_stage_start = ts
        active_chip_work += st.duration * st.chips
        t = te
    if first_stage_start is None:
        first_stage_start = t0
    return t, first_stage_start, active_chip_work, link_intervals


def simulate_service(
    candidate: CandidateEvaluation,
    replicas: int,
    requirements: ServiceRequirements,
) -> ReplayReport:
    """Replay `requirements.arrivals` event-by-event under exact reservations and SLO rules."""
    if not _is_int(replicas) or replicas < 1:
        raise ValueError(f"replicas must be a positive integer, got {replicas!r}")
    caps = requirements.capabilities
    objs = requirements.objectives
    arrivals: tuple[ArrivalEvent, ...] = requirements.arrivals
    chips_per_rep = candidate.total_chips_per_replica
    total_chips = replicas * chips_per_rep

    eff_inflight = (
        min(
            candidate.buffer_versions,
            caps.buffer_versions,
            candidate.max_inflight,
            caps.max_inflight,
        )
        if (candidate.overlap and caps.overlap and caps.active_class != "serial")
        else 1
    )
    startup = caps.startup_delay
    buf_release: list[list[int | float]] = [[startup] * eff_inflight for _ in range(replicas)]
    next_issue: list[int | float] = [startup] * replicas
    res_free: list[dict[str, int | float]] = [{} for _ in range(replicas)]
    last_variant: list[str | None] = [None] * replicas
    kv_active: list[list[tuple[int | float, int]]] = [[] for _ in range(replicas)]

    runtime_kv_cap = caps.kv_slots_per_chip * chips_per_rep if caps.kv_slots_per_chip is not None else None
    kv_bounds = [b for b in (candidate.kv_slots_capacity, runtime_kv_cap) if b is not None]
    effective_kv_cap = min(kv_bounds) if kv_bounds else None

    global_pools: dict[str, list[int | float]] = {"kv_link": [0] * caps.link_slots}
    worker_free: list[int | float] | None = (
        [0] * requirements.closed_loop_concurrency
        if requirements.closed_loop_concurrency is not None
        else None
    )

    completion_latencies: list[int | float] = []
    ttft_observations: list[int | float] = []
    request_max_gaps: list[int | float] = []
    per_request_max_gap: list[int | float | None] = []
    request_mean_decode_intervals: list[float] = []
    itl_gap_n_obs = 0
    qualifying_count = 0
    n_failed = 0
    n_cancelled = 0
    n_censored = 0

    all_active_chip_work: int | float = 0
    replica_busy_intervals: list[tuple[int | float, int | float]] = []
    link_intervals: list[tuple[int | float, int | float]] = []
    kv_events: list[tuple[int | float, int]] = []
    max_finish: int | float = 0

    explicit_window = objs.window_duration
    default_window = arrivals[-1].arrival_time if arrivals[-1].arrival_time > 0 else None

    for ev in arrivals:
        sc = candidate.scenario_costs[ev.scenario]
        eff_arrival = ev.arrival_time
        w_idx = 0
        if worker_free is not None:
            w_idx = min(range(len(worker_free)), key=lambda i: (worker_free[i], i))
            eff_arrival = max(ev.arrival_time, worker_free[w_idx])

        r, slot, t0, sw_cost = _earliest_replica_slot(
            buf_release,
            next_issue,
            res_free,
            last_variant,
            candidate.variant_switch_costs,
            sc.variant_id,
            eff_arrival,
            startup,
        )

        # Enforce KV slot pool wait when finite replica KV capacity is active.
        req_kv = ev.prompt_tokens + ev.output_tokens
        if effective_kv_cap is not None and kv_active[r]:
            in_use = sum(s for rel, s in kv_active[r] if rel > t0)
            while in_use + req_kv > effective_kv_cap:
                next_rel = min(rel for rel, _ in kv_active[r] if rel > t0)
                t0 = next_rel
                in_use = sum(s for rel, s in kv_active[r] if rel > t0)
            kv_active[r] = [(rel, s) for rel, s in kv_active[r] if rel > t0]

        stages_to_run = sc.stages or candidate.stages
        use_explicit_stages = bool(stages_to_run) and (sc.decode_step_duration is None or ev.output_tokens == 1)

        if use_explicit_stages:
            finish, first_stage_start, work_done, st_links = _simulate_single_request_stages(
                stages_to_run, t0, res_free[r], global_pools
            )
            launch_start = first_stage_start
            first_token_time = finish
            gaps: list[int | float] = []
            link_intervals.extend(st_links)
            all_active_chip_work += work_done
        else:
            # Prefill (+ optional prefix hit) -> optional disaggregated KV transfer -> decode steps
            p_base = sc.prefill_duration if sc.prefill_duration is not None else sc.single_pass_duration
            assert p_base is not None
            if ev.prefix_hit_tokens > 0 and ev.prompt_tokens > 0 and sc.prefix_cached_speedup < 1.0:
                hit_frac = ev.prefix_hit_tokens / ev.prompt_tokens
                p_dur: int | float = float(p_base) * ((1.0 - hit_frac) + hit_frac * float(sc.prefix_cached_speedup))
            else:
                p_dur = p_base

            pre_res = "prefill" if candidate.role == "disaggregated" else "replica"
            tp_start = max(t0, res_free[r].get(pre_res, 0))
            launch_start = tp_start
            tp_end = tp_start + p_dur
            res_free[r][pre_res] = tp_end

            pre_chips = candidate.prefill_ranks if candidate.role == "disaggregated" else candidate.ranks
            all_active_chip_work += p_dur * pre_chips

            t_ready_decode = tp_end
            if candidate.role == "disaggregated":
                kv_bytes = sc.kv_transfer_bytes if sc.kv_transfer_bytes > 0 else (ev.prompt_tokens * ev.kv_bytes_per_token)
                if candidate.kv_transfer_duration is not None:
                    tx_dur: int | float = candidate.kv_transfer_duration
                elif caps.kv_transfer_bw_bytes_per_unit is not None:
                    tx_dur = float(kv_bytes) / float(caps.kv_transfer_bw_bytes_per_unit) + float(caps.kv_transfer_overhead)
                elif kv_bytes > 0:
                    raise ValueError(
                        f"disaggregated KV transfer for scenario {ev.scenario!r} requires "
                        f"kv_transfer_duration or kv_transfer_bw_bytes_per_unit for {kv_bytes} bytes"
                    )
                else:
                    tx_dur = caps.kv_transfer_overhead
                conv_dur = candidate.state_conversion_cost if (candidate.state_conversion_cost is not None) else (caps.state_conversion_cost or 0)
                total_tx = tx_dur + conv_dur
                if total_tx > 0:
                    pool = global_pools["kv_link"]
                    l_idx = min(range(len(pool)), key=lambda i: (pool[i], i))
                    tx_start = max(tp_end, pool[l_idx])
                    tx_end = tx_start + total_tx
                    pool[l_idx] = tx_end
                    link_intervals.append((tx_start, tx_end))
                    t_ready_decode = tx_end

            dec_res = "decode" if candidate.role == "disaggregated" else "replica"
            dec_chips = candidate.decode_ranks if candidate.role == "disaggregated" else candidate.ranks
            if ev.output_tokens >= 2 and sc.decode_step_duration is None:
                raise ValueError(
                    f"scenario {ev.scenario!r} missing decode_step_duration for output_tokens={ev.output_tokens}"
                )
            d_step = sc.decode_step_duration if sc.decode_step_duration is not None else 0

            # Token 1 emerges upon prefill/transfer completion (and optional 1st decode step when prefill_duration == 0).
            td_cur = max(t_ready_decode, res_free[r].get(dec_res, 0))
            first_token_time = td_cur
            gaps = []
            if ev.output_tokens >= 2:
                prev_tok = first_token_time
                for _ in range(ev.output_tokens - 1):
                    td_step_start = max(prev_tok, res_free[r].get(dec_res, 0))
                    td_step_end = td_step_start + d_step
                    res_free[r][dec_res] = td_step_end
                    all_active_chip_work += d_step * dec_chips
                    gaps.append(td_step_end - prev_tok)
                    prev_tok = td_step_end
                finish = prev_tok
            else:
                finish = first_token_time
                res_free[r][dec_res] = max(res_free[r].get(dec_res, 0), finish)

        buf_release[r][slot] = finish
        if candidate.initiation_interval is not None and candidate.initiation_interval > 0:
            next_issue[r] = max(next_issue[r], launch_start + candidate.initiation_interval)
        last_variant[r] = sc.variant_id
        if effective_kv_cap is not None:
            kv_active[r].append((finish, req_kv))
        kv_events.append((t0, req_kv))
        kv_events.append((finish, -req_kv))
        replica_busy_intervals.append((ev.arrival_time, finish))
        if worker_free is not None:
            worker_free[w_idx] = finish
        if finish > max_finish:
            max_finish = finish

        ttft = first_token_time - ev.arrival_time
        comp = finish - ev.arrival_time
        ttft_observations.append(ttft)
        completion_latencies.append(comp)
        if gaps:
            itl_gap_n_obs += len(gaps)
            req_max = max(gaps)
            request_max_gaps.append(req_max)
            request_mean_decode_intervals.append(sum(gaps) / len(gaps))
        else:
            req_max = None
        per_request_max_gap.append(req_max)

        cancelled = ev.cancel_at is not None and finish > ev.cancel_at
        failed = bool(ev.inject_failure) or cancelled
        if cancelled:
            n_cancelled += 1
        if failed:
            n_failed += 1

        timed_out = False
        if objs.window_end_policy == "timeout" and explicit_window is not None and finish > explicit_window:
            timed_out = True
            n_censored += 1

        # Joint SLO evaluation per individual request (never product of marginals).
        passes = (not failed) and (not timed_out)
        if passes and objs.ttft_limit is not None and ttft > objs.ttft_limit:
            passes = False
        if passes and objs.itl_limit is not None and req_max is not None and req_max > objs.itl_limit:
            passes = False
        if passes and objs.completion_limit is not None and comp > objs.completion_limit:
            passes = False
        if passes:
            qualifying_count += 1

    total = len(arrivals)
    joint_rate = qualifying_count / total
    window_dur = float(explicit_window if explicit_window is not None else (default_window if default_window is not None else max(1, max_finish)))
    wall_dur = (
        float(window_dur)
        if objs.window_end_policy == "timeout" and explicit_window is not None
        else float(max(max_finish, window_dur) + caps.drain_time)
    )
    goodput_window = qualifying_count / window_dur
    goodput_chip_window = goodput_window / total_chips
    completions_wall = qualifying_count / max(1e-12, wall_dur)
    slo_met = joint_rate >= float(objs.min_success_fraction)

    # Queue depth over active [arrival_time, finish) intervals across the system.
    peak_queue_depth = _max_overlap(replica_busy_intervals)
    link_high_water = _max_overlap(link_intervals)

    kv_events.sort(key=lambda item: (item[0], item[1]))
    cur_kv = 0
    kv_high_water = 0
    for _, delta in kv_events:
        cur_kv += delta
        if cur_kv > kv_high_water:
            kv_high_water = cur_kv

    est_ttft = objs.ttft_obs.estimator if objs.ttft_obs else "nearest_rank"
    est_itl = objs.itl_obs.estimator if objs.itl_obs else "nearest_rank"
    est_comp = objs.completion_obs.estimator if objs.completion_obs else "nearest_rank"

    p95_ttft = quantile(ttft_observations, objs.ttft_percentile, est_ttft) if objs.ttft_obs else None
    p95_itl = quantile(request_max_gaps, objs.itl_percentile, est_itl) if (objs.itl_obs and request_max_gaps) else None
    p95_comp = quantile(completion_latencies, 0.95, est_comp)
    p99_comp = quantile(completion_latencies, objs.completion_percentile, est_comp)
    worst_comp = max(completion_latencies)

    util_denom = total_chips * max(1e-12, float(max(max_finish, 1)))
    chip_util = min(1.0, float(all_active_chip_work) / util_denom)

    return ReplayReport(
        key=f"{candidate.deployment_id}:r{replicas}:{candidate.role}",
        deployment_id=candidate.deployment_id,
        replicas=replicas,
        chips=total_chips,
        role=candidate.role,
        unit=objs.unit,
        clock_domain=objs.clock_domain,
        total_arrivals=total,
        qualifying_count=qualifying_count,
        misses=total - qualifying_count,
        n_failed=n_failed,
        n_cancelled=n_cancelled,
        n_censored=n_censored,
        joint_success_rate=joint_rate,
        slo_met=slo_met,
        qualifying_arrivals_per_window_unit=goodput_window,
        qualifying_arrivals_per_chip_window_unit=goodput_chip_window,
        achieved_completions_per_wall_unit=completions_wall,
        window_duration=window_dur,
        wall_duration=wall_dur,
        completion_latencies=completion_latencies,
        ttft_observations=ttft_observations,
        request_max_gaps=request_max_gaps,
        request_mean_decode_intervals=request_mean_decode_intervals,
        itl_gap_n_obs=itl_gap_n_obs,
        p95_ttft=p95_ttft,
        p95_itl=p95_itl,
        p95_completion=p95_comp,
        p99_completion=p99_comp,
        worst_completion=worst_comp,
        peak_queue_depth=peak_queue_depth,
        kv_pool_high_water=kv_high_water,
        link_high_water=link_high_water,
        chip_utilization=chip_util,
        finish_time=max_finish,
        attained_level=candidate.attained_level,
        evidence_domain=candidate.evidence_domain,
        per_request_max_gap=per_request_max_gap,
    )
