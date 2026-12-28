# Native joint feasibility search (IR-3 to IR-4)

Native single-chip lowering from `IR-3` (`tsp_tile`) to `IR-4` (`tsp.schedule`)
jointly searches over scheduling, layout, instruction paging, continuation
image boundaries, pure recomputation, and output-sliced streaming in C++.
The implementation lives in
`compiler/include/tspc/IR/Feasibility.h`,
`compiler/lib/IR/Feasibility.cpp`,
`compiler/lib/IR/Schedule.cpp`,
`compiler/lib/Sched/Images.cpp`,
`compiler/lib/Sched/Scheduler.cpp`, and
`compiler/tools/tspc-sched/tspc-sched.cpp`.

## Legal machine action space

For any verified `IR-3` `@tile` function targeting a physical machine profile
(such as `mini` or `ref`), IR-4 recovery searches exclusively over legal
machine-preserving actions:

1. **Schedule order**: any topological permutation of `@tile` operations that
   preserves all SSA data edges and strictly preserves relative order across
   effectful operations (`isEffectfulTileOp` / `isEffectfulOp`, e.g.
   `tsp_tile.commit` and stateful operations).
2. **Scratch reuse, drop, and pure recomputation (`execution_plan`)**:
   explicit step plans encoded as signed indices (`op >= 0` computes op `op`;
   `-(val + 1)` drops dead transient storage via `Allocator::words` / `freeWords`;
   re-executing an earlier pure op index rematerializes a previously dropped
   pure value). `ImageWalk::placePlan` rejects any attempt to replay or reorder
   an effectful operation (`cannot replay effectful operation`,
   `cannot reorder effectful operations`).
3. **SRAM layout policy (`layout_policy`)**: default narrow bank assignment vs
   `wide_banks` (`Scheduler::imageBanks = true`) with Bank-1 `freeWords` reuse
   prioritized before clean quads and bounded Bank-1 cap enforcement
   (`sram-words`).
4. **Instruction-fetch scheduling (`fetch_density`, `fetch_gap`)**: adaptive
   per-queue fetch-hole density escalation (`bumpDenseQueues`) and conservative
   inter-op `fetch_gap` back-off (`Scheduling` when a dense queue stalls paging).
   The schedule option `min-fetch-density=N` starts every density search at level `N` on each queue (at most the
   queue's own maximum), so a short program can take the dense path too. The schedule records it as
   `min_fetch_density`, and verification recomputes with it and refuses any density below it. Results do not change;
   cycles can rise or fall. A program that needs several images is refused with the option, because its short images
   are placed without a density.
5. **Continuation image replacement (`images`)**: partitioning operations into
   sequential static images with pinned `live_in` / `live_out` SRAM homes so
   large text or transient pressure resets across image boundaries without
   exceeding single-image capacity or clobbering live words.
   A requested `sram-words` cap or a causal layout restriction binds the whole
   sequence (`sched::ImagePolicy`): words inherited through `live_in` count
   against the cap, the sequence records `sram_words` and `layout_policy`
   (`wide_banks` or `narrow_banks`), and both `--verify-roundtrip` and
   `tspc-sched` replay under them. If no image fits, scheduling reports
   `PlanningUnresolved`.
6. **Output-sliced pure streaming (`launches` / `opentsp.stream-sequence.v1`)**:
   for effect-free programs whose inputs exceed chip physical SRAM (or cannot fit
   via image replacement), `scheduleStream` groups public results with the
   operations and inputs needed to compute them. These closed backward
   cones can overlap. Each launch computes its own shared intermediates.
   When a single sequence cannot keep all the results in SRAM, the
   scheduler can split the result range and place a separate continuation
   sequence in each launch. The runtime loads each launch's public inputs,
   runs the sequence on the device, and reads its final results.

   A sequence with `demand_args=true` has an empty entry `args` list.
   Each image names the input vectors it first uses. In a stream launch
   those indices are local and `arg_indices` maps them to the original
   signature. Admission checks exact coverage, the image limit, and the
   live SRAM words across images. Port bindings for such streams use
   absolute image ordinals so images can reuse released input addresses.
   The existing launch ordinals still apply to streams with all arguments
   available at entry. This partitioning applies only to pure operations.

## Recovery ladder and mandatory progress

`SchedulePass` (`--tsp-schedule`) exposes `--sram-words`, `--search-budget`,
`--mandatory-only`, and `--image-limit`:

- When `--mandatory-only=false` (default / `selected`), single-image default
  scheduling (`Stage 1`) runs first, keeping default `tsp.schedule` fields and
  instruction streams unchanged whenever no recovery is needed. On SRAM overflow
  or pager stall, recovery tries `wide_banks` and `fetch_gap` backoff
  (`Stage 2`), alternate minimum-peak topological ordering (`computeMinPeakOrder`,
  `Stage 3`), finite-state pure recomputation (`computeTileRematPlan`,
  `Stage 4`), continuation `partitionImages` (`Stage 5`), and pure closed-cone
  `scheduleStream` (`Stage 6`).
- When `--mandatory-only=true`, optional Stage 1/2 heuristics are bypassed so
  the mandatory fallback stages (`Stage 3` min-peak ordering, `Stage 4` complete
  finite-state search under `sram-words`, `Stage 5` continuation images, and
  `Stage 6` closed-cone streaming) independently guarantee progress without relying
  on optional passes (`--tsp-merge`) or Stage 1/2 fast paths.

## Class-wide completeness, termination, and safe pruning

For any pure computation DAG with finite slot/word budget `S` and allowed
layout/placement masks `M`, `solveSlotModel` (`Feasibility.cpp`) establishes
soundness, completeness, and guaranteed termination on finite scratch-slot states:

- **Finite state space**: states track active slot occupancy (`live` vector of
  slot occupants) and permanently completed pure/effectful nodes needed only to
  prune redundant recomputation (`done` bitset). Safe dominance pruning never
  discards a state with strictly smaller or more flexible slot commitments, and
  never prunes the sole valid recomputation sequence of a pure node.
- **Independent exhaustive verification**: `tspc-feasibility-check` cross-checks
  1,616 exhaustive small-machine DAG + slot + placement-mask cases against an
  independent external oracle (`oracle.py`, frozen inventory digest
  `8cad7e3e61ce0961b6ff6c93c3d8220ec8db2e06ca4c259012ef1c7f09795fac`), matching
  all 632 feasible schedules (including all 20 cases requiring pure recomputation)
  and all 984 physically impossible configurations.
- **Causal offline layout stability (`solveCausalStrategy`)**: offline layouts are
  restricted to common feasible masks across observationally indistinguishable
  branches prior to runtime input revelation (`verifyCausalStrategy`), forbidding
  decisions conditioned on future runtime values. Branches that are known before
  launch (`reveal_step <= 0`) and share no layout get one schedule per layout
  under `format = "causal_dispatch"`, with a table from branch name to schedule.
  `tspc-sched --branch=<name>` emits the one that was revealed.
- **Dynamic capacity invariance**: recovery preserves `tsp.layout` dynamic
  contracts (`sequence_capacity`) across partitioning and IR-4 round-trips; any
  narrowing or tampering is rejected by `--verify-roundtrip`.

## Necessary lower-bound certificates vs unresolved planning

The native solver strictly separates mathematical impossibility from bounded
search limits (`validateCertificate`):

- `PhysicalImpossibility` is emitted **only** with the query that proves it, and
  `validateCertificate` solves that query again and compares the kind and every
  figure. A claim without its query is refused. Pinned state larger than chip SRAM
  (`necessary_byte_bound`) needs the sizes of the pinned objects. An empty
  placement domain, too many outputs and an exhausted slot state space need the
  slot problem. The causal claims need the branches.
- The slot problem gives every operation result one Bank-1 word. A claim about
  `sram-words` is a claim within that model, and the message says so.
- Budget exhaustion (`--search-budget` reached before exhausting the state
  space) or disabled optional heuristics (`--allow-replay=false`) always report
  `PlanningUnresolved` and never emit `PhysicalImpossibility`.

A program on several chips has one more search: which chip runs each group of
operations. It starts from the requested placement, follows the chip that
overflowed, and then counts through every placement of the groups that are not
pinned. `--search-budget=0` lets it finish; without the option it stops after 128
placements. The groups keep comparisons and the selections that use them on one
chip, and one placement is tried with one schedule, so trying them all still ends
in `PlanningUnresolved`.

The search as a whole is not exhaustive over the physical machine. It tries a
fixed list of layouts, orders, fetch gaps and, without `--sram-words`, six word
budgets with at most 4,096 search states each. Recomputation only covers
operations with a single vector result and no effects. When every stage fails the
result is `PlanningUnresolved` with the last failure, never an impossibility.
