# Testing and evidence levels

Run test commands from an extracted source tree or `$WORK_DIR/run` after
sourcing `WORK_DIR/env.sh` as described in
[installation](../installation/README.md). Tests ship in the source
distribution while the wheel carries runnable
[tutorial examples](../tutorials/README.md). Record exact commands, tool and
profile identities, and input, weight, and seed identities with every report.
Missing native tools, missing checkpoints, skipped tests, and empty selections
yield zero passing evidence.

## Entry points

### Fast metadata tier

```bash
python -B -s tests/fast_check.py --out fast.json
```

This tier runs with Python and the package dependencies (including ONNX) and
requires no native tools or downloaded models. It exercises admission, planning,
driver, collective, reference, and failure-reporting controls with zero
permitted skips without executing native programs.

### Native CTest suite

Full release mode installs the test encoder. For a build-only tree, source
`$WORK_DIR/test-env.sh` and install `Pillow==12.2.0` from the test extra
before running the suite. The frozen ONNX 1.23.2 JPEG2000 input includes
the OpenJPEG 2.5.4 encoder comment. An offline wheelhouse for full tests
must also supply the Pillow wheel. The Tang compiler and board loader do
not require this test dependency.

```bash
ctest --test-dir "$TSPC_CTEST_DIR" --output-on-failure --no-tests=error
ctest --test-dir "$TSPC_CTEST_DIR" --show-only=json-v1
```

Obtain actual CTest counts from `ctest --show-only=json-v1` on the configured
build directory rather than relying on static documentation counts. The CTest
entry `tspc-tile-ir` runs Tile verifier fixtures. Some registered CTest targets
require specialist external assets such as hash-pinned baseline executables for
performance comparison.

### Full conformance suite

```bash
python -B -s tests/opentsp_contract_check.py --full --work WORK_DIR
```

`tools/release.sh` invokes this entry point when run without `--build-only`. Keep
`WORK_DIR/env.sh` for installed CLI tools and examples, and source
`WORK_DIR/test-env.sh` before standalone full discovery so all three compiler
selectors and the IR checker resolve from `build/bin` and the bundled
`opentsp-configurator` package is importable. Full discovery also needs external
reference packages (`executor/contract.py`, `models/kimi_linear`, and
`models/qwen4_exp`) supplied under `OPENTSP_REFERENCE_ROOT` (separate from
`OPENTSP_EXECUTOR_DIR`, which holds `engine.py`, `contract.py`, and
`tspc_backend.py` for serving checks, and `test_contract.py` and `p3_check.py`
for the separate script checks). It requires `TSPC_OPT`, `TSPC_SCHED`, `OTS_ASM`,
and `TSP_ISS`, Python assertions
enabled (never `python -O`), and an unfiltered suite. Any failed or skipped test
fails the command. It covers Python unit discovery, contract execution, physical
KV scatter controls, the plan suite, independent arithmetic and collective and
numerical-policy controls, the full profile matrix, selected scale-out cases,
and a relocated 289-chip deployment. The loaded deployment executes three
decoder steps with distinct stage weights, comparing every stage output and
persistent KV state against independent persistent L1 runs.

### Optional specialist campaigns

Extended suites depend on specialist regression inputs outside the core source
tree.

- **Profile matrix.** `python -B -s tests/profile_matrix_check.py --full --work WORK --out REPORT`
  checks 23 accepted profiles and six below-floor profiles that must reject.
  Pass `--smoke` for the smaller subset.
- **Model quality.** `python -B -s tests/model_quality_check.py --model CHECKPOINT --work NEW_WORK`
  requires an identified local checkpoint and the `transformers` test extra.
  Add `--reuse-bundle BUNDLE` to evaluate an existing bundle while still validating
  admission and every model output.
- **Serving engine integration.** `python -B -s tests/vllm_bundle_check.py --bundle BUNDLE --model CHECKPOINT --out REPORT`
  requires the matching SDK and vLLM `0.32.0` plus a checkpoint.
- **Driver conformance.** `python -B -s -m tspc.driver_conformance --work WORK_DIR --out REPORT` validates
  typed driver I/O, ownership, restart, timeout, failure fencing, cleanup, and
  reprovision against the ISS and hostile adapters.
- **Aggregate readiness.** `tspc-readiness --audit AUDIT --candidate CANDIDATE --requirements REQ --out OUT`
  checks structural consistency of a requirements-to-evidence audit.

Inspect `--help` on each script for exact prerequisites and output flags. When
a specialist dependency is absent, the script fails before qualifying rather
than skipping silently.

### External test inputs and environment variables

Specialist scripts and regression tests read external assets through explicit
environment variables or CLI flags and fail loudly when unset or missing.

| Environment variable | CLI flag | Required contents | Used by |
| --- | --- | --- | --- |
| `OPENTSP_MODELS_DIR` | None (provides defaults for `--dsv41-dir` and `--kimi-dir` below) | Directory containing optional local model checkpoints | `tests/deepseek_v41_check.py`, `tests/plan_ir_check.py`, `tests/context_dp_check.py`, `tests/moe_lowering_check.py`, `tests/moe_placement_check.py`, `tests/search_engine_check.py` |
| `DSV41_MODEL_DIR` | None | DeepSeek-V4.1 reference model directory with `inference/model.py` | `tests/deepseek_v41_check.py` |
| None (`OPENTSP_MODELS_DIR` default) | `--dsv41-dir` | DeepSeek-V4.1 reference model directory | `tests/context_dp_check.py`, `tests/moe_lowering_check.py`, `tests/moe_placement_check.py` |
| `KIMI_MODEL_DIR` | None | Kimi-K3 reference model directory | `tests/plan_ir_check.py` |
| None (`OPENTSP_MODELS_DIR` default) | `--kimi-dir` | Kimi-K3 reference model directory | `tests/context_dp_check.py`, `tests/moe_lowering_check.py`, `tests/moe_placement_check.py` |
| `OPENTSP_REFERENCE_ROOT` | None | External reference directory containing `executor/contract.py`, `models/kimi_linear`, and `models/qwen4_exp` | `tests/test_hybrid_checkpoints.py`, `tests/general_l1_check.py`, `tests/qwen4_check.py`, `tests/moe_lowering_check.py`, `tests/moe_placement_check.py` |
| `OPENTSP_REFERENCE_ROOT` | `--reference-root` (alias `--executor-root`) | External reference directory containing `executor/contract.py` and `models/kimi_linear` | `tests/kimi_check.py` |
| `OPENTSP_EXECUTOR_DIR` | None | External runtime executor directory containing `test_contract.py` (and `p3_check.py` for search) | `tests/context_dp_check.py`, `tests/moe_lowering_check.py`, `tests/moe_placement_check.py`, `tests/search_engine_check.py` |
| `OPENTSP_EXECUTOR_DIR` | None | External serving executor directory checked for `engine.py`, `contract.py`, and `tspc_backend.py` at preflight, plus Python dependencies imported by those modules (including `opentsp_backend.py`, imported by `tspc_backend.py`) | `tests/serving_isolation.py`, `tests/test_dp_collective_regressions.py` |
| `OPENTSP_EXECUTOR_DIR` | `--executor-dir` | External serving executor directory checked for `engine.py`, `contract.py`, and `tspc_backend.py` at preflight, plus Python dependencies imported by those modules (including `opentsp_backend.py`, imported by `tspc_backend.py`) | `tests/compiler_serving_engines_check.py` |
| `OPENTSP_PROFILE_MATRIX_BASELINE` | `--profile-matrix-baseline` | Saved `profile_matrix_full.json` baseline file | `tests/compiler_device_distributed_exec.py` |
| `OPENTSP_PROFILE_MATRIX_BASELINE` | None | Saved `profile_matrix_full.json` baseline file | `tests/test_distributed_exec_regressions.py` |
| `OPENTSP_LEGACY14_EVIDENCE_DIR` | `--legacy-evidence-dir` | Directory containing `final-8616a15-campaign/full-realization/report.json` and `final-policy-g8-mixed.json` | `tests/compiler_qwen_pp16_check.py` |
| `OPENTSP_LEGACY14_EVIDENCE_DIR` | None | Directory containing `final-8616a15-campaign/full-realization/report.json` and `final-policy-g8-mixed.json` | `tests/test_dp_collective_regressions.py` |
| `OPENTSP_POLICY_INDEX_PATHS` | None | Two distinct archived `index.json` paths separated by `os.pathsep` (`:` on Linux) | `tests/test_artifact_readers_regressions.py` |
| `OPENTSP_PP16_EVIDENCE_DIR` | None | Directory containing `rebuild.json`, `{greedy,logits,control}.json`, `{greedy,logits,control}.json.gz`, `{greedy,logits}.mlir.gz`, and `greedy.binding.json` | `tests/test_dp_collective_regressions.py` |
| `TSPC_FEASIBILITY_PROBE` | None | Readable Python feasibility probe script path | `tests/feasibility/run.sh` |
| `TSPC_REPO_ROOT` | `--repo-root` | Full historical Git repository checkout containing referenced commits | `tests/optimization_history_check.py` |
| `TSPC_REPO_ROOT` | None | Full historical Git repository checkout containing referenced commits | History tests in `tests/test_ir_optimization_regressions.py` |
| `TSPC_Q7_INCUMBENT_BIN` / `TSPC_Q7_INCUMBENT_BINS`, `TSPC_Q7_INCUMBENT_SITE` / `TSPC_Q7_INCUMBENT_SITES` | `--incumbent-dir` / `--incumbent-site` (standalone comparison CLI only) | Rebuilt `4aea5c1` incumbent binaries and site-packages matching pinned SHA-256 checksums for performance comparison | `tests/compiler_perf_comparison_check.py`, `tests/test_perf_measurement_regressions.py` (env vars only) |
| `TSPC_TEST_WORK_ROOT` | `--work` | Writable scratch directory outside the checkout for test outputs | Placement and lowering scripts |
| `TSPC_MEMORY_GATE_RELEASE_DRIVER` | `--release-driver` | Executable Release `tspc-import` under `$PAIR_ROOT/release/bin/` with sibling `tspc-opt` and `tspc-ir-check` | `tests/test_memory_gate_contract.py` |
| `TSPC_MEMORY_GATE_SAN_DRIVER` | `--san-driver` | Executable ASan/UBSan `tspc-import` under sibling `$PAIR_ROOT/san/bin/` with sibling `tspc-opt` and `tspc-ir-check` | `tests/test_memory_gate_contract.py` |

When testing an installed wheel from `"$work/run"`, source `"$work/test-env.sh"`
first. The layout helper binds `tspc` to the active interpreter purelib and
fails closed on missing or shadowed packages. Checks that read native
`compiler/` files require a complete `backend/` root, either `backend/tests` or
`"$work/run/tests"` paired with sibling `"$work/backend"`. Run
`python -B -s tests/opentsp_contract_check.py --full --work "$work/conformance"`
from `"$work/run"` for installed contract checks, or
`ctest --test-dir "$TSPC_CTEST_DIR" --output-on-failure --no-tests=error` for
registered CTest cases.

Memory gate discovery (`tests/test_memory_gate_contract.py`) requires both
`TSPC_MEMORY_GATE_RELEASE_DRIVER` and `TSPC_MEMORY_GATE_SAN_DRIVER` pointing to
distinct executables under sibling `$PAIR_ROOT/{release,san}/bin/` directories
(checked via `os.path.realpath()`). `TSPC_RELEASE_BIN_DIR` is read separately
by `tests/compiler_memory_gate.py` and does not replace those variables.
`tools/release.sh` builds one configuration at a time, so full discovery needs
both builds under `$PAIR_ROOT/{release,san}/bin/`. The direct CLI accepts
`--release-driver` and `--san-driver`. Pure contract checks need neither.

```bash
# Direct memory gate CLI (after sourcing env.sh)
python3 -B -s tests/test_memory_gate_contract.py \
  --release-driver "$PAIR_ROOT/release/bin/tspc-import" \
  --san-driver "$PAIR_ROOT/san/bin/tspc-import"

# Memory gate unittest discovery (both variables required together)
TSPC_MEMORY_GATE_RELEASE_DRIVER="$PAIR_ROOT/release/bin/tspc-import" \
TSPC_MEMORY_GATE_SAN_DRIVER="$PAIR_ROOT/san/bin/tspc-import" \
  python3 -B -s -m unittest discover -s tests -p "test_memory_gate_contract.py"
```

When invoking `tests/export_check.py`, pass `--tool tools/stage_opentsp.py`
from the extracted component root, or `--tool ../backend/tools/stage_opentsp.py`
from `WORK_DIR/run`, rather than running bare `unittest` discovery. Native tools in
`env.sh` are exported as variables without adding `installed/bin` or `build/bin`
to `PATH`, so call them via `"$TSPC_IMPORT"`, `"$TSPC_OPT"`, `"$TSPC_SCHED"`,
`"$OTS_ASM"`, and `"$TSP_ISS"`. `tspc-ir-check` accepts positional arguments
only and exits with code 2 on `--help`.

## Evidence matrix

The table below classifies named entry points by evidence level. `native
execution` means ISS execution rather than physical hardware. Every entry
requires its own fresh successful run before supporting a claim for a given
candidate.

| Entry point (source distribution) | Evidence level and scope | Does not establish |
| --- | --- | --- |
| `tests/arithmetic_semantics_check.py` | Independent source oracle, four-ULP selected f32 division/sqrt probes, exact special values and adverse controls, plain/sharded native paths | Exhaustive IEEE or all-input error proof |
| `tests/test_public_reference.py` | Packaged reference links, inventory entry points, and schema/protocol constants | Full semantic JSON-schema or native validation |
| `tests/test_bundle_admission.py`, `test_state_page_io.py`, `test_toolchain_boundaries.py` | Python unit and adverse controls for artifact, state, and driver boundaries (some use controlled doubles) | Whole-model numerical equivalence or physical-driver behavior |
| `tests/opentsp_contract_check.py` | Source/composite decomposition checks, admitted relocated decoder execution, resident state, and fault cases on the ISS when native tools are present | Real engine integration or arbitrary source-op semantics |
| `tests/test_selected_realization.py` | Selected-stage result accounting and native-failure propagation using controlled probes | CLI integration, full ISS execution, or a global optimality proof |
| `tests/test_search_realization_feedback.py`, `tests/test_plan_cli.py` | Rejection/retry, failure-report publication, terminal head fusion, exact throughput ordering, and 100 small graphs across two objectives against exhaustive enumeration | Arbitrary-DAG or global physical placement optimality, serving performance |
| `tests/layout_semantics_check.py`, `tests/test_lowering_admission.py` | Plain/sharded mini/ref static permutation and dense constants against independent arrays, invalid ABI/state-kind/stride controls | All distributed layouts or general indexing |
| `tests/test_public_examples.py`, packaged `stateless.py`, `recurrent.py` | End-to-end compile/admit/invoke of named f32 add/multiply, restored shapes, multiple outputs, and host state feedback | General op coverage or resident recurrent-state allocation |
| Packaged `onnx_qdq.py` | Stock ONNX `QuantizeLinear`/`DequantizeLinear`/`Sub` import, compile, admit, and ISS execution | General quantized operator coverage or physical throughput |
| Packaged `decoder.py` | Synthetic one-layer decoder compile/admit, two ISS steps, and retained KV | Pretrained quality or independent source numerical oracle |
| `tests/profile_matrix_check.py --full` | 23 accepted profiles with dimension-adapted one-layer dense decoder, FP16/FP8, one/two rows, L1/ISS comparison, plus six below-floor profiles that must reject | Every op/state/collective/layout on all profiles |
| `tests/test_static_tensor_ops.py` | Independent native movement/contraction oracles, resident rank/unit-column/slice cases, nonfinite tail controls, and selected two-chip f32 row-parallel execution | Arbitrary contraction/indexing layouts or all profiles |
| `tests/test_mxm_primitive_semantics.py` | Handwritten L1 checks of canonical inactive lanes for resident/dynamic/pool/indexed MXM on mini/ref. Mini indexed install exercises eager prefetch | All indexed matrix layouts or resource sizes |
| `tests/test_memory_primitive_semantics.py` | Partial state loads/stores, cross-chunk KV bit preservation, live pre-write snapshots, grouped effects, malformed access refusal, and first-patched-instruction fetch on mini/ref plus selected `sl32`/`convert_src` cases | Arbitrary alias analysis, source state-version forks, or physical device coherence |
| `tests/test_source_state_semantics.py`, `tests/test_source_stage_spans.py` | PyTorch state oracles, f16/f32 scalar/multi-chunk values, old-read snapshots and persistence, admitted two-stage forwarding/state roundtrip, source ownership through legalization, malformed spans/version refusal | Arbitrary writable version forks, arbitrary-DAG automatic placement, or all source/profile combinations |
| `tests/test_readonly_state.py` | Read-only f16/f32 sequence-state import, repeated steps, and export with logical widths below/above mini VL and misleading pool names, declared sequence-stride/access refusals | Every sequence sharding or KV handoff layout |
| `tests/test_general_dot.py`, `tests/test_literal_semantics.py` | Independent exact-binary contraction geometries on mini/ref through plain/explicit routes, f16 result rounding, precision/algorithm refusals and structural normalization without a tensor-volume cutoff, distinct NaN literals and negative-zero padding | Arbitrary large/distributed contractions, f32 multiplication precision, or all IEEE payload behavior |
| `tests/test_source_abi.py` | Shared wave-row/rank refusals, runtime-based row inference, residual stage ownership independent of resident argument order, constant-only source, direct/transitive nonreplicated/partial operand refusals | Arbitrary tensor layouts through the raw decoder ABI or automatic distributed tensor legalization |
| `tests/test_model_kernels.py` | Audio depthwise/dilated/pool/projection, grouped-normalization/conditioning/SiLU residual, and resident embedding-gather/projection against independent source oracles, repeated admitted invocation, mini audio budget three, other selected cases one chip | Whole-model quality, efficient schedules, or all kernel shapes/precisions |
| `tests/test_tensor_chip_budget.py` | Invalid budget rejection before tools, controlled native-result/allocation mismatch and publication refusal, realized cutter prefixes, explicit-mesh size consistency, and caller-plan preservation | Numerical execution by the controlled compiler doubles |
| `tests/test_tile_select.py` | Native f16 selection with constant and device-comparison masks, signed zero, and NaN payloads on mini/ref | General f16 source arithmetic or FP8 selection |
| `tests/test_static_gather.py` | Constant i32/i64 index geometry/clamping, reused indices, signed zero/NaN payloads, mini/ref plain/explicit routes, runtime-index refusal | Runtime gather/scatter or operand batching dimensions |
| `tests/test_window_ops.py`, `tests/test_fx_windows.py` | Independent static window loops, PyTorch export and admitted execution, selected composed vision block, padding/divisor/precision/refusal controls | Pretrained vision/audio/diffusion model quality or spatial parallelism |
| `tests/collective_semantics_check.py` | Public static IR emitters, mini/ref f16/f32 execution against independent rank/ownership oracles | All profiles, rank counts, topologies, or asynchronous transports |
| `tests/test_collective_topology_extent.py` | Complete imported four-node allocation with two ranked nodes, explicit chip-limit refusal, and repeated mini ISS execution | Arbitrary imported wiring or physical routing |
| `tests/test_collective_runtime_spec.py`, `tests/test_artifact_cache.py` | SDK-free typed rank/count/arithmetic/profile specification policy and bounded cache validation/publication/failure/concurrency controls | A loaded collective runtime or native collective artifact admission |
| `tests/test_shape_family_spec.py`, `tests/test_shape_family.py`, `tests/test_compilation_identity.py` | Bounded declarations, exact scalar/multiple-input mini/ref selection, ordinary-bundle/cache identity and capacity, no-overlap switching, compilation/provision/execution/cleanup failures | Arbitrary dynamic-shape kernels, control flow, resident-state migration, or physical allocation ownership |
| `tests/test_collective_runtime.py` | Admitted typed compile/cache/load/invoke, mini/ref f16/f32, every exposed algorithm at selected counts, zero owners/permuted ranks, repeated execution, transport bits, malformed artifacts, and fault fencing | All profiles/rank counts/topologies or physical transport |
| `tests/collective_plan_check.py` | Static collective verifier, composition, numerical/ISS and link scheduling fixtures, declared latency bounds/jitter | Runtime communicators or all topology/rank/count combinations |
| `tests/tensor_parallel_check.py`, `moe_lowering_check.py`, `moe_placement_check.py`, `context_dp_check.py` | Selected TP/MoE/CP/DP model/mesh fixtures. Each report names compilation versus execution cases | All those families, all meshes, or arbitrary-DAG placement |
| `tests/scaleout_check.py --smoke` | Selected scale-out compilation/admission, 272-chip fixture transfers two words between chips 0 and 256, 289-chip case executes unique local templates and composes/admits bundle | Full loaded 272/289-chip multistage decoder execution |
| `tests/full_deployment_check.py` (required by `--full`) | All 37 stage instances of the relocated 289-chip decoder remain loaded across three steps, 111 stage outputs and all KV pools compare against persistent L1 references, cleanup must succeed before qualification | Physical hardware, independent source semantics, or C2C transport between stages (boundaries use host forwarding) |
| `tests/model_quality_check.py --model CHECKPOINT --work NEW_WORK` | Complete identified eight-layer TinyStories GPT-2 3M, full 50,257 vocabulary, four fixed texts/61 next-token positions, actual Transformers FP32 and independent Torch precision oracles, all prefix KV comparisons, declared thresholds, and measured ISS/host timing | Other checkpoints/corpora, long-generation quality, concurrent serving, or physical throughput |
| `tests/generalization_check.py` | Selected unseen architectural patterns and optional local Pythia checkpoint, explicit numerical thresholds, and selected token comparisons | Universal model generalization, perplexity, or FP8 quality |
| `tests/search_engine_check.py` and cost-only search cases | Model estimates/candidate costs, realized candidates only where explicitly compiled/executed | Global optimality or measured end-to-end serving performance |
| `tests/test_attention_masking.py` | Independent source and native mini/ref paged, explicit-mask, sink/dual-pool, and ring probes with excluded NaN/infinite KV, malformed CP resident refusal | Arbitrary attention shapes or universal mini-profile feasibility |
| `tests/test_driver_conformance.py`, `python -m tspc.driver_conformance --work WORK_DIR --out REPORT` | Typed driver I/O, ownership, restart, cycles, timeout, failure fencing, cleanup, and reprovision, ISS and six hostile adapters | Physical hardware/reset/power-loss/identity qualification |
| `tests/vllm_bundle_check.py --bundle BUNDLE --model CHECKPOINT --out REPORT` | Actual SDK/vLLM 0.32.0 chunked prefill, greedy decode, finish, sequential page reuse, full-logit equivalence, and adverse native/state/factory controls | Other engine sources/versions, concurrent or asynchronous serving, SGLang, and physical throughput |
| Reference adapter cases | Stand-in vLLM/SGLang input translation/state/fault wiring | Import/API compatibility or serving with an actual engine release |

Distinguish inspection, parser/verifier acceptance, compile-only, cost-only,
admission, local-template execution, complete native execution, independent
source comparison, and physical-hardware measurement in every report. Keep those
categories separate instead of collapsing them into a single headline count.

## Adding a regression

Derive expected outputs from an independent scalar or source oracle. Demonstrate
that the buggy behavior or an intentional bad candidate fails the assertion and
exits nonzero before applying the fix. Verify the changed boundary across source
to L1 for arithmetic, L1 to native for scheduling, serialized and reloaded
artifacts for ABI, and an external lifecycle path for provisioning and cleanup.
Compare both timing and output/state where timing is part of the contract.

Never run correctness checks with `python -O`. Report skips and missing tool
requirements explicitly. Keep temporary bundles and reports outside tracked
source. Separate operator accuracy, cross-profile reproducibility, and
model-quality thresholds according to [numerics](../numerics/README.md).

### Key supplemental controls

- **Qualification publication.** `tests/test_qualification_publication.py` checks
  that entry points invalidate earlier outputs before running prerequisites, and
  that missing tools, optimized Python, and filtered suites fail cleanly.
- **Readiness consistency.** `python -m tspc.readiness` validates structural
  consistency of a requirements-to-evidence audit without attesting execution or
  semantic correctness.
- **Generated ONNX DAG corpus.** `tests/test_onnx_generated_dags.py` runs 18
  deterministic generated DAGs plus the preserved `tests/fixtures/generated-half-tail`
  counterexample on both `mini` and `ref` (38 native cases total). Failures
  retain the ONNX graph, feeds, expected values, and native source artifacts.
- **Permutation and concat tiles.** `tests/test_functional_permutation_tiles.py`
  checks bounded permutation/concat index maps, transport bits, NaN payloads,
  padding, and axis changes on `mini` and `ref`.
- **vLLM compiled-output preflight.** `tests/vllm_compiled_output_check.py`
  exercises device-greedy output and sampling preflight with real engine request
  normalization, separate from compiler-only tests.
- **Native build recipe closure.** `tests/test_integration_build_recipe.py`
  checks that a small CMake project builds a required regression executable and
  propagates native failures through CTest.
- **Graph symbol closure.** `tests/test_graph_symbol_closure.py` confirms
  functional outlining retains live decomposition helpers and rejects removal
  of a live helper.

## Full Qwen campaign and aggregate readiness

The full Qwen3.5-2B text-decoder campaign uses the
[declared serving variant](../serving/README.md#full-qwen35-2b-text-decoder-qualification).
It requires fresh full realization, actual `qwen35_vllm_validation.py`
public-engine execution, full-vocabulary `qwen35_fidelity_validation.py`
execution, and a separate `--device-greedy-state` run on the original serving
deployment. Freeze the checkpoint, quantization, target, reference inputs, and
acceptance policies before execution, and retain actual request-ID bindings and
raw outputs before final assertions.

The complete installed suite, auxiliary CLIs, extended tier, CTest build,
profile and collective campaigns, and serving-engine runs remain separate
obligations. Keep serving-only reports distinct from compiler-fidelity reports.

### Installed observations

The installed full runner writes a `methods.jsonl` record for each unittest.
The observer counts completed positive-cycle steps on the native ISS binding,
including graph image replay. Compare the records and unittest log against
discovery using `tests/qualification_observations.py`.

### Reconciling a retained campaign

Run `tests/qualification_campaign.py --root ROOT --candidate COMMIT` with the
tested installation and its tests on `PYTHONPATH`. Freeze method lists, matrix
IDs, profiles, target, harness names, and allowed observations before launch.
The reconciler cross-checks raw method events against logs and recomputes
fidelity metrics from saved arrays while keeping measured results separate from
the frozen plan.
