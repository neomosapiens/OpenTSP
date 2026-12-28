# Verified Optimization, Cost Accounting, and Region Caching

`tspc` provides verified optional IR-1 passes, cursor-indexed multi-chip
scheduling, analytical-to-ISS cost accounting, and content-addressed region
caching while preserving mandatory device compilation as a fallback.

## Verified IR-1 Passes (`--tsp-optimize`)

`tspc-opt --tsp-optimize` runs transactional passes over `Level::Structured`
(IR-1) modules (`stablehlo.*`, `tensor.*`, and `tsp_struct.*` operations).
Every mutating step executes on an isolated clone and commits only if both
`mlir::verify` and `verifyStructured` (`tsp.graph`, `tsp.rules`, `tsp.facts`,
`tsp.lowering` / `tsp.opt_parent`) pass:

| Pass family | Behavior | Safety guards |
| --- | --- | --- |
| `canonicalize` | Algebraic identities (`x + 0`, `x - 0`, `x * 1`, identity reshapes/permutes) | Exact type match only |
| `const-prop` | Folds small static constant arithmetic into `stablehlo.constant` | Never crosses rounding boundaries or dtype changes |
| `cse-dce` | Deduplicates identical pure ops in a block and erases unused pure producers | Effect-free, token-free, `policy = "strict"` only |
| `layout-simplify` | Cancels/composes adjacent transposes (`stablehlo.transpose` and `tsp_struct.reindex`) and reshapes | Compatible shape and identity check |
| `fuse` | Identifies safe producer/consumer chains and folds single-use `add(x, neg(y))` | Preserves multi-output observers (`use_count > 1`) and conversion boundaries (`f16 -> f32`) |
| `remat` | Sinks single-use literals before consumers | Forbids moving state reads across state writes (`StateVersions`) |
| `pattern-impl` | Matches generic `rmsnorm`, `silu_swiglu`, and `linear_bias` DAG subgraphs | Observer and rounding guards; target-neutral structural matching |

Control options:
- `passes=<all|none|comma-list>`: select enabled pass families.
- `poison-optional=true`: decline all optional pass families while stamping valid IR-1 (`tsp.opt_stats` with `poisoned_optional = true`). The mark stays on the program: an optional provider that is reached later, `--tsp-merge` included, fails with `optional provider '...' ran on a program compiled with optional providers poisoned`.
- `objective=<latency|sram|balanced>` (default `balanced`): how `fuse` and `pattern-impl` choose between a producer and consumer kept apart and the combined map. With a target (`--tspc-machine`), both forms are lowered and scheduled on their own and priced in scheduled cycles (leading dimensions are cut so that a trial has at most 4,096 output elements). Without a target the price is a count of element operations. `latency` compares cycles and `sram` the bytes held. `balanced` compares their product, and declines a combined form that takes more than 5% more cycles. A form that cannot be scheduled has no price; the combined form is used only if it has one.
- `decline-provider=<comma-list>`: decline specific pass providers cleanly (for example `decline-provider=pattern-impl`).
- `max-iterations=<N>`: bounded fixed-point worklist with structural fingerprint oscillation detection (`convergence_stop = true`).
- `report=<file.json>`: write JSON summary (`revision_before`, `revision_after`, `passes_applied`, `declined`, `rejected`, `patterns_matched`, `fused_groups`, and `priced_choices` with both prices of every choice).
- `export-repro=<dir>`: write `pass_repro.mlir` (with large non-splat dense constant payloads scrubbed to zero) and `pass_repro.json`.

`--tsp-compile` keeps `optimize=false` by default; pass `optimize=true` to enable IR-1 optimization inside `--tsp-compile`.

## Scheduler Cursors, Placement, and Memory Reuse (`tspc-sched`, `Place`, `System`)

`tspc-sched --system` exposes:
- `--search-window=<N|adaptive>` (default `adaptive`): `adaptive` lets an operation start at most 512 cycles before the end of the program on a chip that has at least 256 operations and few weights, which keeps values from waiting in SRAM; other chips, and chips without weights, use `0`. `0`: unrestricted exact frontier-indexed resource cursors (`Resources::earliestQ`, `Resources::earliestMem`), using bit-packed `Chunked<uint64_t, 9>` queue tables with full-word skip, compact `Chunked<uint8_t, 10>` MEM tables, O(1) `queueInfo` dispatch via `Machine::queueById`, lazy per-side `mapReady` caching, and exact earliest-free jumps across `turn`, `distributeFirst`, `bcastTail`, `abcAcc`, `scatterWord`, and `move`. When `searchWindow == 0 && reuse && prog.last() > 1024`, an adaptive static-to-live lookback fence bounds unbounded activation backfill (`512` cycles when `liveB1SliceWords * 12 > b0Words && b0Words < 64 * PresentPerHemi`, else `768` when `liveB1SliceWords > 384`).
- `--place-mode=<balanced|legacy>` (default `balanced`): exact `O(count * N)` monotonic-deque DP (`solveBalanced`) partitioning every `pipelineStages > 1` graph to minimize crossing planes within minimum bottleneck stage work (allowing an 8% bottleneck slack only if crossing traffic drops `>= 20%`), verified against per-stage Bank-0/Bank-1 SRAM limits with fallback to `legacy` splitting. For greedy capacity cuts (`cutRangeOnce`), clean low-traffic boundaries down to `0.50 * fmax` are selected when crossing drops `>= 3x` without increasing remaining chip count.
- `--precut-reorder=<true|false>`: fewest-live-values reorder before the cuts. Unless it is given, both orders are scheduled whenever the reorder changes the program, and the one that ends first is kept (then the one with fewer plane-hops).
- Paging repairs: a chip whose text cannot be fetched gets denser fetch holes, then a gap between operations, then a smaller share of the work. Smaller shares that need more chips than there are get undone. The options are never changed behind the caller's back, and each repair has a limit, so the rounds end without a count.
- Bank-0 / Bank-1 SRAM reuse (`--reuse`, enabled by default):
  - `writeFrom` and `storePlanes` prioritize already-freed Bank-1 words (`tier = 0` via `hasFreeWord`) on the active quad rotation before allocating fresh Bank-1 addresses, in programs so small that no queue needs text fetches, and in larger ones once half of the Bank-1 value words are taken; `reduceBcast` releases all intermediate Bank-1 temporaries immediately after last use.
  - `allocGroupWords` and `Place` balance Bank-0 weight blocks across all `2 * PresentPerHemi / 16` full 16-slice weight groups (least-loaded slice selection), `Walk.cpp` deduplicates `arith.constant` preloads via `consts`, and non-argument immutable preloads (`PreKind::Const`, `PreKind::Vec`) use tail slices (`immutableHome`) on profiles with spare slices beyond 16-slice groups.
  - In non-grouped sequential systems (`opt.groups <= 1 && !hasExplicitChips && opt.reuse`), `System.cpp` performs barrier-preserving min-peak topological list scheduling inside contiguous pure-op segments.
- `Optimize.cpp` (`--tsp-optimize`) serializes pre-optimization bytecode lazily (`ensurePreOptBytes`) and reuses unchanged `ModuleOp` clones/indexes across no-op passes.
- `--cost-only` and full `--system` manifests report `pipeline_utilization`, `physical_byte_hops`, `max_chip_peak_live_sram_bytes`, `total_peak_live_sram_bytes`, `search_window`, `place_mode`, and `timing.peak_rss_kb`.

Wait-free instruction paging stores per-queue parcels as cycle-sorted compact vectors (`Pager.cpp`). Standalone transpose lowering in `LowerGeneral` fuses `reshape -> transpose -> reshape` layout chains and uses normalized `ShiftOp` + `PermuteOp` groups so compact transposes such as `mini [3, 129]` compile to a single native kernel (`execution_kind = "tensor"`).

## Performance Advancement Evidence (`tspc.perf_metrics`)

- `tspc.perf_metrics` implements hierarchical cohort weighting, block bootstrap with `>= 10,000` replicates and Holm-Bonferroni FWER control, discrete-event continuous-batching serving simulation (`steady_poisson`, `bursty_mmpp`, `long_context_short_gen`, retaining all drops/timeouts/failures in the offered-load denominator), nearest-rank quantiles, 5% per-workload regression guards, and performance-comparison negative controls without any core dependency on workload models.
- `tests/compiler_perf_comparison_check.py` compiles every cohort case with both compilers, runs the same tokens on the ISS, and requires outputs and state equal to the reference interpreter before it compares anything. A manifest whose end, hops, chips or receives differ from its emitted programs is refused.
- A ratio is the median of paired ratios, with whole trials resampled. Serving figures are simulated from ISS cycles at an assumed clock. They are not measurements of hardware or of a serving engine.
- **Status: not qualified.** Full comparison qualification requires a run against an independently pinned baseline compiler using this corrected method. Two known results count against it: transposes hold more device SRAM than the baseline, which parks the array in host memory, and `pipe_128` compiles about a quarter more slowly because every emitted program is now assembled.

## Cost Model and Region Cache (`tspc.evaluation`, `tspc.artifact_cache`)

- `tspc.evaluation` defines `Scenario`, `EvaluationRequest`, `RankCost`, `GroupCost`, `TransferCost`, `VariantCost`, `ExecutionEnvelope`, `Evaluation`, `build_execution_envelope`, `replay_envelope_arrivals`, `evaluate_request`, `verify_evaluation_accounting`, `pareto_frontier`, `estimate`, `evaluate` (with `profile`, `requires`, `input_signatures`, `plane_hops`, `evidence_domain`), `observe`, and `runtime_capabilities_record`. `evaluate_request` reaches level E2 only with `deployment=`, a compiled program whose calibrated cycles, chips, source and machine then supply the costs; costs stated by the caller stop at E1, and `verify_evaluation_accounting` accepts an E2 record only together with that deployment. ISS observations carry `evidence_domain="ISS"` and reject `hardware_claim=True`. Proved pipeline overlap requires independent resources, `max_inflight >= 2`, and `buffer_versions >= 2`. Direct `DeploymentConfig` compilation and admitted runtime execution remain self-contained without `opentsp_configurator`.
- `tspc.artifact_cache` defines `region_cache_key` (keyed on canonical structure, port types/roles, constants, numerical policy, guard, distribution, layout, provider, toolchain, target SHA-256, and timing digest), relocation-safe `RegionCache`, and `BoundedRegionCompiler`.

## Commands and limitations

Source `WORK_DIR/env.sh` first. The history and performance comparison
commands require external inputs outside release build outputs.

- `ctest --test-dir "$TSPC_CTEST_DIR" --output-on-failure --no-tests=error -R "^(tspc-optimize-native|tspc-source-optimization|tspc-source-evalcontract)$"` (adding `tspc-source-perfcomparison` requires `TSPC_Q7_INCUMBENT_BIN` and `TSPC_Q7_INCUMBENT_SITE` in the environment)
- `python -B -s tests/optimization_history_check.py --driver "$TSPC_IMPORT" --opt "$TSPC_OPT" --sched "$TSPC_SCHED" --repo-root /path/to/full-history-repo --require-git --build "$TSPC_BUILD_DIR" --report /path/to/optimization-history.json` (requires a full historical Git checkout and compiles historical revisions with the LLVM of `$TSPC_BUILD_DIR`)
- `python -B -s tests/compiler_perf_comparison_check.py --driver "$TSPC_IMPORT" --opt "$TSPC_OPT" --sched "$TSPC_SCHED" --incumbent-dir /path/to/incumbent-bin --incumbent-site /path/to/incumbent-site --report /path/to/perf-comparison.json` (requires rebuilt incumbent binaries and site-packages)
- `"$TSPC_SCHED" --selftest-links`
- `python -B -s tests/sched_diff.py "$TSPC_OPT" "$TSPC_SCHED" vxm sxm`

Limitation: `sched_diff.py` for `matvec`/`dyn`/`pool` reflects earlier native MXM tail-mask lowering differences (`mxm_tail_mask`) absent from the Python `tspc.sched` prototype; `vxm` and `sxm` remain bit-for-bit identical, and `tspc-frontier-*` / `tspc-pager-convergence-*` verify physical scheduler behavior directly.
