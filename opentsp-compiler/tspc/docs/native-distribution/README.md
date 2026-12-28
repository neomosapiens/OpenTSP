# Native distributed compilation and communication (IR-2 to IR-4)

Native multi-rank compilation extends OpenTSP's typed IR pipeline (`IR-1` -> `IR-2` -> `IR-3` -> `IR-4` -> assembly / runtime manifest) across ranks, meshes, shared SRAM budgets, and C2C links without leaving the native C++ compiler toolchain. The implementation lives in:

- `compiler/include/tspc/IR/DistributedFeasibility.h` & `lib/IR/DistributedFeasibility.cpp`
- `compiler/include/tspc/IR/Distribution.h` & `lib/IR/Distribution.cpp`
- `compiler/lib/IR/DeviceCollective.cpp`, `DeviceState.cpp`, `DeviceShape.cpp`, `DeviceBlock.*`, & `Physical.cpp`
- `compiler/include/tspc/IR/Schedule.h` & `lib/IR/Schedule.cpp`
- `compiler/include/tspc/Sched/Place.h` & `lib/Sched/{Place.cpp,System.cpp,Walk.cpp,Collective.cpp,LinkSchedule.cpp}`
- `compiler/tools/tspc-sched/tspc-sched.cpp`

## Logical distribution algebra (`IR-2`: `--tsp-distribute`)

`DistributePass` lowers an `IR-1` structured program to `IR-2` (`tsp.distribution`) and supports three placement modes alongside explicit mesh/timing/pin contracts:

1. **Modes (`mode=explicit|constrained|automatic`)**:
   - `explicit`: honors user-supplied `ranks`, `inputs`, `outputs`, and preorder `placement`, plus optional physical `binding`.
   - `constrained`: accepts a device `mesh` (e.g. `pp:2,tp:2` over valid `tp`/`ep`/`cp`/`dp` axes), hard `pins` (`op:rank`), and partial placement, filling remaining unpinned top-level compute operations across mesh ranks while keeping pure constants (`LiteralOp`/`SpecializeOp`) co-located with their first consumer and region children co-located with their parent.
   - `automatic`: infers a rank group from `--auto-ranks` or `--stages`, balances unpinned compute operations across ranks, and derives per-output home ranks from producer ranks unless overridden.
   Every mode places whole operators. A single operator is not split over ranks, so a program needs at least one operator for each rank that is not empty, and one large `MatMul` stays on one chip. To split a tensor, use a stage plan with `tp`, `ep` or `cp` axes, or write the collective in the program.
2. **Sharding algebra and partial safety**:
   `DistributedFeasibility` models `Complete`, `Replica`, and `Partial` (`add` / `max`, `balanced` / `linear`) sharding contracts, verifies global tensor reconstruction, enforces nonlinear/softmax global reduction requirements, rejects duplicated unreduced partials (`duplicated partial`), rejects omitted cross-rank transfers (`omitted transfer`), and enforces single-writer monotonic state version updates.
3. **Standalone & embedded collectives + communicator deadlock detection**:
   `parseKernelCollective` decodes `kernel::CollectiveOp` (`all_reduce`, `reduce_scatter`, `all_gather`, `all_to_all`, uneven/zero `counts`, permuted `ranks`, `reduction`, `tree`, `algorithm`, `communicator`, `sequence`) from `protocol`/`request`. `verifyCommunicatorProgress` constructs the global wait-for barrier graph across all participating rank programs and rejects mismatched collective orders, arities, or AB/BA communicator cycles (`communicator deadlock`).
4. **Independent round-trip verification (`tsp.distribution`)**:
   `verifyDistribution` deterministically rebuilds `RankPlan`, verifies `owners`, `locals`, `transfers`, `returns`, and `pins`, and invokes `verifyDistributedReconstruction` so omitted transfers, duplicated partials, reordered ranks, relaxed pins, or deadlocking communicators fail IR verification.

## Physical distributed lowering (`IR-3`: `--tsp-tile`)

`TilePass` (`Physical.cpp`) lowers multi-rank, collective, physical-bound, or `timing=independent` IR-2 modules while keeping singleton (`!isDistributed`) IR-3 `@tile` ops and `tsp.layout` byte-for-byte unchanged:

1. **Supported machine floor** requires at least two planes on each side and either 12 or at least 16 slices on each side. In the compact layout, a 16-way weight read straddles the seam, leaving a quad on each side for operands.
2. **Per-op chip ownership and hard pins**: an `OpBuilder::Listener` (`ChipStampListener`) stamps `tsp_part.chip` onto every non-constant, non-collective, non-return operation emitted while lowering each IR-1 node, mapping logical ranks through `binding` when present, and projects IR-2 hard `pins` to concrete `@tile` op indices in `tsp.layout.pins`.
3. **Native collective lowering (`DeviceCollective.cpp`)**: `DeviceBlock::collective` lowers `kernel::CollectiveOp` directly into `tsp_part.{all_reduce,reduce_scatter,all_gather,all_to_all}` over `vector<Lxf16|f32>` (without `tsp_part.chip`), translating logical rank lists to physical chip lists via `binding`.
4. **Multi-rank persistent state commits (`DeviceState.cpp`)**: external state writes are grouped by their writer rank (`latestWriteChip` / `stateResourceChip`), emitting one `tsp_tile.commit` per stateful chip cleanly handled before `func.return` (`Walk.cpp` uses `op.getBlock()->getTerminator()`).
5. **Distributed `tsp.layout` contract**: multi-rank modules encode `ranks`, `binding`, `num_chips`, `timing` (`coupled` or `independent`), `output_chips`, and optional `pins` in `tsp.layout`, independently recomputed and equivalence-checked by `verifyPhysical` against the IR-2 bytecode witness (`tsp.parent`).

## System scheduling, conflict feedback & group timing (`IR-4`: `--tsp-schedule` & `tspc-sched`)

`SchedulePass` dispatches multi-rank modules by `tsp.layout.timing`:

1. **Coupled multi-chip scheduling (`format = "system"`)**:
   - Invokes `sched::System::run` with `chipOverride`, `outputChips`, `minChips`, and optional Bank-1 `valueWordCap` (`--sram-words`), followed by parallel per-chip `sched::Pager` planning and adaptive dense queue / `fetch_gap` retry.
   - Enforces a single canonical host `argHome` (`stateArgChip`) on the committing chip for any mutable state buffer updated by `tsp_tile.commit`, routing cross-chip state reads over C2C so `dev.restart()` preserves committed state across invocations.
   - Verifies global C2C link causality and determinism across all links via `LinkLedger::verify`, guaranteeing link-latency invariance (`209`, `228`, jitter seeds).
   - **Closed-loop conflict feedback (`repartition_rounds`)**: when `System::run` overflows Bank-1 SRAM on chip `k` (`overflowChip = k`), `scheduleSystem` memoizes tried assignments (`std::set<std::vector<int>>`) against A->B->A cycling and explores balanced cuts, subset moves, and single-op offloads off `k` while strictly honoring `tsp.layout.pins` (`hardPins`). If all ops on an overflowing chip are hard-pinned, it reports `PhysicalImpossibility`; otherwise if budget is exhausted it reports `PlanningUnresolved`.
   - `verifySystemSchedule` independently re-checks `pins` against `chip_assignment` before replaying `System::run` + `LinkLedger::verify` + per-chip `Pager` bit-for-bit.
   - `tspc-sched` (`emitScheduledSystem`) emits the multi-chip manifest and per-chip `.ots` assembly/text words directly from verified IR-4.
2. **Independent timing groups (`format = "independent_groups"` / `opentsp.independent-groups.v1`)**:
   - `partitionIndependentGroups` partitions `@tile` into maximal contiguous single-chip runs, assigning global value IDs, inter-group `transfers`, flow `credits`, monotonic `epochs`, and per-chip revisit `state_gen` counters (`buildGroupSliceModule` clones rematerializable constants locally and strips `tsp_part.chip`).
   - Each group is scheduled and verified independently via single-chip `schedule` and `replayAndMatchSlice`, and assembled by `tspc-sched` (`emitScheduledIndependentGroups`) with `global_index` argument tags and `produces` output homes.

## Route Provenance, External Topology & Multi-Node Execution

Multi-chip distributed execution adds C2C link provenance, external topology support, and multi-rack ISS verification:

1. **Hop-by-hop transfer route provenance (`System::Transfer::path`)**:
   - `sched::System::Transfer` (`compiler/include/tspc/Sched/Place.h`) records the full routed hop sequence `path` (source chip through intermediate relay chips to destination chip) populated in `compiler/lib/Sched/Collective.cpp` and `System.cpp`.
   - `emitScheduledSystem` in `tspc-sched` inspects actual scheduled chip instructions (`VXM`/`MXM`/`SXM` for compute; `C2C` / `send` / `receive` and intermediate `transfer.path` hops for relays) and emits:
     - `chip_roles`: per-chip `"compute"`, `"relay_only"`, or `"idle"` classification,
     - `active_compute_chips`: sorted compute chip indices (also emitted per group in `emitScheduledIndependentGroups`),
     - `relay_chips`: sorted relay-only chip indices,
     - `transfer_routes`: array of `{from, to, planes, hops, path}` objects matching reported `plane_hops` and `verify_links` link receives.

2. **External topology binding & verification (`--tsp-schedule=topology=<json>`, `tspc-sched --topology`)**:
   - `Schedule.cpp` (`encodeTopologyEdges` / `decodeTopologyEdges`) parses custom JSON topologies via `--tsp-schedule=topology=<json>`, threads `Topology` through `scheduleSystem`, and freezes optional `topology_k` and `topology` attributes onto IR-4 `tsp.schedule` whenever an external topology is supplied.
   - `verifySystemSchedule` and `tspc-sched --topology` validate frozen topology constraints and reject mismatched `--topology` files at emit/round-trip time without perturbing default Dragonfly IR-4 attributes.

3. **Distributed execution verification coverage (`tspc-source-devicedistexec`)**:
   - **All 24 `bind(4,4)` diamond bindings x 2 feeds** (48 ISS runs) + repeated 5-group x 3-step `independent_groups` (`mini`, `ref`) reconciled across timing/jitter specs with `verify_links`.
   - **Full 30-profile matrix** covers 24 profiles, including `tang138k`, with ISS execution and 6 below-floor profiles (`test/fetch_alt`, `test/link_tight`, `test/mid_min`, `test/mini_small`, `test/one_plane`, `test/ref_small`) rejected with `"below supported floor"`.
   - **Multi-node & multi-hop relays**: 16-chip 2-node Dragonfly concurrent `V=4` `all_reduce`, 16-chip 2-hop cross-node transit relay (`0 -> 8 -> 9`, chip `8` `relay_only`), and 3-chip custom line relay (`0 -> 1 -> 2`, chip `1` `relay_only`).
   - **289-chip relocated multi-rack execution**: 37 independently relocated stages (36 x 8-chip coupled stages + 1 x 1-chip head) across 2 racks (289 distinct active physical chips, distinct weights per stage, persistent state preserved via `dev.restart()` over 2 sequential steps, 74 stage executions, 2,304 plane hops).
   - **6 negative controls**: substituted machine profile rejection in `tspc-opt`/`tspc-sched`, idle-counted-as-compute failure, hidden-relay failure, omitted-stage / template-shortcut evidence failures, and mismatched `--topology` + tampered `verify_links` failure.

<details>
<summary>Which Tang hardware does this profile describe?</summary>

<a href="https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html"><img src="../tang/tang-mega-138k-pro.jpg" alt="Sipeed Tang Mega 138K Pro Dock with its FPGA module and two DDR3 packages" width="350"></a>

**Sipeed Tang Mega 138K Pro Dock** · GW5AST-LV138FPG676AC1/I0 · 138,240 LUT4s · 340 block RAMs · 298 DSP units · 1 GB DDR3. The measured two-superlane processor runs at 50 MHz with 192 KiB of on-chip SRAM.

[Sipeed board specifications](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) · [Pro schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) · [Gowin GW5AST data sheet](https://cdn.gowinsemi.com.cn/DS1239E.pdf) · [Photo by Sipeed, MIT](../tang/LICENSE.sipeed.txt)

The distribution matrix above exercises logical placements in the ISS. The [actual FPGA sequencer](../tang/README.md#target-and-board-contract) runs one device-resident rank. The multiple launches in that image are local queue programs.

</details>
