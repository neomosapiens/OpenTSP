# Runtime Authority, Admission, Fencing & Crash Recovery

The runtime authority layer (`tspc/runtime_authority.py`) wires fail-closed verification, exclusive chip ownership, writer-term fencing, physical drain, page-lease enforcement, and 16-crash-cut durable session recovery across `deployment.py`, `session.py`, `loader.py`, `executor.py`, `_execution.py`, `runtime.py`, `coordinator.py`, and `_deployment_contract.py`. Runtime modules keep zero compiler/frontend imports (verified by `test_pipeline_admission.py::Cold::test_runtime_import`).

## 1. Final Issuing Boundary & Allocation Registry (`runtime_authority.py`)

- **`FencedDevice`**: wraps any synchronous `DeviceSystem` (`ISSDriver` or physical adapter) and enforces writer-term checks at the final hardware issuing boundary (`arm(term)`, `check_writer(term)`, `load_object`, `write_words`, `restart`, `run`, `replace_objects`, `revoke`, `drain`, `close`).
  - Rejects stale, revoked, `0`, negative, non-integer, or Boolean writer terms (`STALE_WRITER`) before touching backing device SRAM.
  - Marks in-flight runs as `busy`; bounded stops (`reason != "done"`) set `quarantined = True` and block `revoke()` (`UNDRAINED_DEVICE`) and subsequent writes until `drain()` completes previously submitted work cleanly (`reason == "done"`).
  - Records every issued command in `issued_commands` and tracks `runs_issued`.
  - A bound device view may drain, close or observe only its own term, even after revocation. Once a later term is armed, the older view gets `STALE_WRITER`. The allocation owner calls without a term.
- **`AllocationRegistry` & `Reservation`**: tracks exclusive per-`(profile, chip_id)` reservations across the explicit lifecycle graph:
  `admitted -> provisioning -> ready <-> in-flight`, `ready -> draining -> closed`, `provisioning|in-flight -> fenced -> closed`, `admitted -> closed`.
  - Overlapping reservations fail with zero device construction or writes.
  - `Reservation.claim` gives each chip to at most one loaded program, and only while the reservation still owns it. Loading twice, or loading a released or closed admission, is refused before any device exists. The last `unclaim` ends the reservation.
  - Every step and every state write runs inside `begin_invocation`/`end_invocation`, so a reservation is `in-flight` exactly while work is running and cannot be released.
  - `deployment.load(..., registry=...)` and `Session(..., registry=...)` reserve chips. Without `registry`, the driver's own `registry` attribute is used if it has one.
  - Failed partial loads (`Loaded` failing mid-rank) close already-created devices on the owning worker thread, transition the reservation to `fenced`, and prevent `capabilities` from publishing.
- **`PageLeaseTable`**: tracks shared readers (`acquire_read`/`release_read`), exclusive writers (`acquire_write`/`release_write`), in-flight invocation pins (`pin_invocation`/`unpin_invocation`), page quarantine, and monotonic page versions (`total_pages`).
  - `ReplicaExecutor.zero_pages`, `copy_pages`, and `_prepare` (`slot_mapping` writes) check `page_leases.check_mutable_pages(...)` before any KV SRAM write, raising `DeviceFault("EARLY_PAGE_REUSE", ..., pre_side_effect=True)` when a target page is shared, pinned, or quarantined.
  - The same table leases each replica's state. Steps, page writes and slot writes share the replica; `reset_state` and `import_state` need it alone, because they rewrite whole tensors.

## 2. Artifact Verification & Admission Boundaries

- **`coordinator.qualify` & `_deployment_contract.validate_payload`**: emit `object_digests` (`sha256` per ELF buffer), check decoded ELF bytes against `object_digests`, verify `assembly` hashes, and enforce `chip_roles` / `active_compute_chips` consistency when present.
- **`deployment.admit` & `_open`**: accept optional `expected_source`, `expected_plan`, `expected_machine`, `expected_objects`, and `registry`, rejecting resealed stale images before `driver.create()`.
- **`loader.admit_cluster`**: accepts optional `expected_execution_sha256`, `expected_source_sha256`, `expected_machine_sha256`, and `registry` without creating or mutating any device.

## 3. Durable 16-Crash-Cut Commit, Migration & Drain Protocol (`session.py`)

`Session` maintains a single-owner exclusive `flock` and synchronous SQLite journal (`phase`, `revoked_deployments`, `min_retained`, `term`, `incarnation`, `ordinal`, `state`, `key`, `outputs`, `intent`).

The outputs of each committed step are one row of a second table, written in the same transaction as the checkpoint. `Session(..., retain=1024)` keeps the newest 1,024 of them for retries and removes older ones; a retry of a removed step is refused. `retain=None` keeps all until `reclaim_results`. Opening a journal of an earlier version moves its results into the table.

- **16 crash cuts**:
  - **9 step cuts**: `before` (recovers `idle`, retryable), `prepared` / `input0` / `input1` / `partial` / `written` (recovers `failed`, refuses step with `issued == 0`, requires explicit `reset`), `transaction` (SQLite rollback recovers previous `idle` state), and `committed` / `delivered` (recovers `idle`, replays saved outputs with `issued == 0` and rejects conflicting payloads).
  - **7 migration cuts**: pre-publish (`moving`, `revoked`, `copy0`, `copy1`, `ready`, `transaction`) recover on the old deployment with retained ordinal replay and safe migration retry; `published` recovers on the migrated deployment with grown shape/state, rejects the retired old deployment digest, retains prior ordinal replay across shape growth, and serves the next step.
- **Lifecycle controls**: supports pre-issue `prepare_step` / `cancel` (zero device commands), post-issue `cancel_inflight` (`revoke` + `drain` + `failed`), `reclaim_results(keep=...)` (evicting older committed ordinals so retries reject cleanly without double-commit), and capacity-checked `migrate(..., state_transform=..., state_capacity=...)`.

## 4. Verification (`tspc-source-runtimeauthority`)

`tests/compiler_runtime_authority_check.py` (CTest `tspc-source-runtimeauthority`) verifies on compiled multi-chip ISS deployments:
1. All **16 crash cuts** (`os._exit(86)` spawned children) across real 2-chip `(2, 16) -> (4, 16)` stateful models (`mini` -> `ref`).
2. **4-client lock contention race**, exclusive `AllocationRegistry` & `flock` ownership, pre-issue & in-flight cancellation, eviction anti-double-commit, over-capacity migration refusal, 2-chip delayed-write physical drain (`[7, 9, 0, 0]` -> `UNDRAINED_DEVICE` -> `STALE_WRITER` -> `drain()` -> `[7, 9, 6, 7]`), and physical drain on compiled multi-chip `Loaded`.
3. **Independent finite-state lifecycle oracle** (`IndependentLifecycleOracle`) + all 5 indistinguishable-history recovery equivalence classes + 2-variant stateless `Family` switching.
4. **All 5 negative controls**: resealed stale image (v2 & v1/0.2), partial load refusal, double-commit prevention, stale writer rejection, and early page reuse prevention on live KV SRAM.

`tests/test_runtime_lifecycle_model.py` runs random histories (admit, load, step, reset, import, zero, copy, migrate, release, close) on the ISS against a separate model that shares no code or transition table with `runtime_authority.py`. It compares acceptance, chip ownership and KV contents after every operation, including operations attempted from inside a running step.
