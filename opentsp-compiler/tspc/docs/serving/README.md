# Compiled bundles in the OpenTSP serving SDK

`opentsp_adapters.compiled_chip` presents an admitted decoder bundle through the
SDK's custom `Chip` factory. The existing SDK `TspWorker` and `TspModelRunner`
handle actual vLLM scheduling, request bookkeeping, KV allocation and sampling.
The compiled greedy-output extension routes device token IDs without host
sampling. The compiler adapter handles input binding, native execution, state and
failure fencing. It uses the same admission, loader and executor as other
bundle consumers.

## Qualified scope

The explicit integration campaign uses vLLM 0.32.0, OpenTSP SDK 0.1.0 with the
[KV dtype extension](../opentsp-vllm-kv-dtype.patch), PyTorch 2.13.0 and Transformers
5.19.0. SDK source currently declares vLLM 0.33.0 in its optional serving extra;
that declaration is not qualification of 0.33.0. The report hashes the actual SDK
and engine source files. This is a specific tested combination, not a promise for
all installations sharing a version string.

The campaign runs the complete TinyStories GPT-2 3M checkpoint on the reference
ISS: one synchronous lane, chunked single-token prefill, greedy decode, finish,
sequential requests and reused physical pages. It compares actual engine tokens
with direct compiled execution. The separate full-model quality campaign checks
all 61 positions in its declared corpus against Transformers and a precision
oracle. Additional controls test malformed plans, sequential page copying,
fault/cleanup fencing and stale nonfinite KV exclusion.

The adapter requires `serving-model.json`, produced by decoder model compilation.
This version-1 sidecar binds every normalized `ModelSpec` field to the deployment
execution identity, including artifact digests and precision. It excludes only
the recalibratable template `run_cycles` and top-level `timing_summary`. Missing
or mismatched metadata rejects before provisioning; recompile older bundles to
use this adapter. Generic contract-0.1/0.2 loaders remain compatible without it.
Weights remain external and pass ordinary resident validation.

The full-logit path requires a matching local model configuration, all layers,
16-token pages and token-addressed f16 KV. The device-greedy path below returns
device token IDs instead of host logits. It derives context and block
limits from the admitted layout, including null-block and padding-sink reserves
and any compiled attention window. Engine dtype must be float32; device arithmetic
still follows the bundle's [numerical policy](../numerics/README.md).

A program of `rows > 1` serves at most `rows` sequences at once and takes any
token budget (`max_num_batched_tokens`) up to `rows` times its context: the
adapter runs one engine step as device steps of at most `rows` tokens, in order,
and ends a step at a page boundary where sequence state is saved. The compiled-output
extension lets the chip factory state these bounds (`scheduler_limits`) in place
of the SDK demo device's 4 sequences and 8 tokens. A program of one row serves one
token per step. SGLang's worker splits its steps in the same way.

## Use an existing bundle

Hybrid and device-greedy integration has a separate full Qwen qualification
described below; the historical TinyStories campaign above retains its scope.
Apply the
[compiled-output extension](../opentsp-vllm-compiled-output.patch) after the KV dtype
extension when using these capabilities. It adds explicit KV layer IDs and an
output mode to `ChipInfo`, plus optional integer token IDs to `ChipResult`.
Custom factories own profile admission; the fixed demo ISS geometry check still
applies to its built-in factory. Compiler factories validate the admitted
machine description and digest.

Device greedy output requires temperature zero and default distribution
transforms. Penalties, minimum-token filtering, constrained token sets, logit
biases, structured output, log probabilities and other nondefault model-output
transforms reject before model execution. The refusal belongs to the request: vLLM
validates the parameters when a request is added (`compiled_admission.py` of the
extension), and the SGLang scheduler aborts the request with `BAD_REQUEST`. The
engine continues to serve the other requests. An engine-resolved disabled watermark (`False`) and the pre-processing default
(`None`) are admitted; active or malformed watermarking refuses before state
updates. Host stopping and text decoding remain supported. The SDK routes validated I32 IDs and updates request bookkeeping;
it does not construct host logits or call its sampler for this output mode.
The extension's installed SDK controls do not establish full-Qwen execution.

Apply the extension to a separately prepared SDK source tree, then build/install
that SDK with its matching native binding. The extension adds `ChipInfo.kv_dtype`
with a backward-compatible f32 default and advertises the actual f16/f32 KV type
from the worker. An unextended SDK is rejected before loading a device.

After preparing the explicitly qualified environment and compiling a decoder
bundle for the local checkpoint:

```python
import os
os.environ['OPENTSP_VLLM'] = '1'
os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '0'
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
from opentsp_adapters.compiled_chip import engine_kwargs
from vllm import LLM, SamplingParams

model = '/path/to/local/checkpoint'
llm = LLM(model=model, **engine_kwargs('/path/to/deployment.json', model))
try:
    results = llm.generate('Once upon a time', SamplingParams(temperature=0, max_tokens=3))
    print(results[0].outputs[0].text)
finally:
    llm.llm_engine.engine_core.shutdown()
```

For Qwen3.5 the reference reads the serialized CPU tokenizer directly.
The pinned family-specific tokenizer can instead rebuild its splitting rules,
changing IDs for combining marks. For this reference use the following form.
Keep the directory alive through engine shutdown. The helper copies the
checkpoint tokenizer and configuration into a temporary directory and selects
the generic fast tokenizer there. It leaves the checkpoint untouched. Only opt
in for references defined by the serialized pipeline.

```python
from opentsp_adapters.compiled_chip import serialized_tokenizer

with serialized_tokenizer(model) as directory:
    llm = LLM(model=model, tokenizer=str(directory),
              **engine_kwargs('/path/to/deployment.json', model))
    try:
        outputs = llm.generate('Hello world example', SamplingParams(temperature=0, max_tokens=3))
    finally:
        llm.llm_engine.engine_core.shutdown()
```

The engine helper bounds context by the compiled layout and the SDK context buckets,
and reserves enough pool blocks for its single active request. It supplies bounded engine limits and selects the SDK custom factory.
Unsupported scheduler, dtype, prefix-cache or capacity settings reject before
loading. New requests and replay from position zero reset the single active
context; continuation must match its request ID and next position. Public page
copies apply pairs in SDK order. A failed device fences the chip and requires a
fresh load; there is no transparent engine-level recovery.

Run the actual integration campaign separately from compiler-only conformance:

```bash
python tests/vllm_bundle_check.py --bundle /path/to/deployment.json \
  --model /path/to/local/checkpoint --out /path/to/tspc-serving.json
```

The report requires the complete unfiltered suite and includes engine steps,
source hashes, tokens and finish reasons. The serving integration suite covers multi-row vLLM
0.32.0, SGLang 0.5.22 (`opentsp_adapters.sglang_backend`), the external
executor engine (`OPENTSP_EXECUTOR_DIR/engine.py` + `TspcBackend`), direct
non-language execution and
standalone collectives under the cross-process observer below. Other engine
versions, speculative decoding, multimodal inputs and physical serving
throughput remain unqualified.

## Full Qwen3.5-2B text-decoder qualification

The reference integration run executes the pinned official Qwen3.5-2B text decoder,
all 24 layers and its 248,320-entry vocabulary, through actual vLLM 0.32.0 and
16 OpenTSP ISS chips. Fourteen logical source groups realize 16 contiguous
physical pipeline partitions on `test/w15`, with tensor parallelism one and one
synchronous serving worker. The tested context bound is 32; boundaries between
source groups use host forwarding. CPU tokenization, text decoding and integer
lifecycle/routing accompany device embedding, positional lookup, layers, final
normalization, head and greedy selection.

The admitted variant uses group-size-eight W4 projection artifacts and dynamic
per-row A8. W4 weights expand exactly to I8 resident storage. The tied embedding
and head are explicitly F16. This is not packed-W4 device residency. Checkpoint,
recipe, arithmetic policy, source/binary/profile identity and realized allocation
are bound separately from the serving model configuration.

Actual public requests complete 71 single-row device steps, including page
crossing and sequential reuse. All 16 chips issue instructions and advance cycles
on every step; all twelve generated token IDs match the frozen reference. The
separate full-vocabulary diagnostic and original device-greedy deployment each
pass all 52 teacher/decode prefixes and all 48 state tensors per prefix, with
zero state error. The diagnostic's maximum absolute vocabulary-logit error is
3.814697265625e-6. These are ISS measurements, not physical throughput results.

The quality corpus and independent arithmetic reference are frozen and reused;
current identity revalidation is not a new quality experiment. The actual-serving
report does not by itself qualify compiler fidelity or the whole compiler stack.
The [testing reference](../testing/README.md) separates those mandatory campaigns and their
publication requirements. Other engine sources/versions, multimodal inputs,
longer contexts, asynchronous serving and nondefault sampling require their own
qualification.

## Synchronous plan lifetime

The [state selector and generation contract](../runtime/README.md#state-selectors-and-graph-measurements)
applies across page copies, resets, request reuse and decode. The full PP16
campaign reconciles each consumed and sampled ID with the public token stream,
requires consecutive positions and stable live pages, checks all sixteen chip
IDs and stage assignments and sums stage maxima. It reports initialization,
first-token and individual step times separately. Host guards cover selected
NumPy and Torch symbols, matrix product syntax and ndarray dot and argmax
methods on the synchronous step thread. These controls cannot attest arbitrary
native extension code or other threads.

## Automatically partitioned decoder

For an uncut decoder, compile with the [stateful pipeline API](../pipeline/README.md#stateful-decoder-pipelines).
Create the serving binding with `tspc.model_binding.write_binding` and the
model specification matching the offline package. Use the resulting
`deployment.json` and `serving-model.json` together. The installed SDK must
support hybrid KV layer IDs, device greedy IDs and link observation.

The source distribution includes `tests/qwen35_generated.py`. Pass
`--model PACKAGE --policy POLICY --work DIR` to compile the greedy bundle.
Repeat with a separate directory and `--logits` for diagnostics. The
`--control` build renames the module and intermediate values and changes
the allocation to 15 chips on a wider profile. All three use ordinary
Torch export with explicit state ports.

Use `--generated` with the fidelity and vLLM validators for the 16-chip
bundles. They reject the older provider deployment in this mode. The public
worker checks host memory traffic after loading. It accepts the device
decision vector, scheduled control writes and zero initialization. Full
scores and state readback are restricted to the separate diagnostic runs.
These tests use one synchronous request at a time with chunked prefill.
They do not measure concurrent service throughput.

## Multi-row vLLM 0.32.0, SGLang 0.5.22 and external executor serving

Serving integration covers three engines executing on OpenTSP ISS
chips:

- **vLLM 0.32.0 (`opentsp_adapters.compiled_chip`)**: Supports multi-row causal
  batching (`rows > 1`), prefix-cache page matching, multi-sequence hybrid state
  slot allocation with 16-token boundary snapshots, boundary wave splitting
  for hybrid layers and `export_request_state` / `import_request_state` for
  prefill-decode disaggregation. Pass optional `observer=` or configure
  `OPENTSP_OBSERVATION_LOG` and `OPENTSP_ENGINE_LABEL` for ledger attachment.
  Every live request owns a state slot until the engine releases it. If more
  requests are live than there are slots, the adapter keeps the state of the
  least recently used one on the host and restores it before that request runs
  again. One step cannot serve more requests than there are state slots.
- **SGLang 0.5.22 (`opentsp_adapters.sglang_backend`)**: Registered via the
  `sglang.srt.plugins` entry point (`opentsp =
  "opentsp_adapters.sglang_backend:register_plugin"`). Provides
  `OpenTspTpModelWorker`, `OpenTspModelRunner`, `_OpenTspDummyKVCache`,
  `_OpenTspPagedAllocator`, `OpenTspAuxiliaryStateReqToTokenPool`, and
  `launch_sglang_engine` for spawning a real `Scheduler` subprocess with
  `UnifiedRadixCache` and 16-token `extra_buffer` checkpoints without `mlx`.
  SGLang rounds a prompt up to a page of 16 tokens and keeps another page free,
  so it serves the whole context only if the program has 32 usable slots more
  than that. With fewer slots the adapter reports the shorter context that is
  left (`usable_context`), and SGLang refuses longer requests.
- **External executor (`$OPENTSP_EXECUTOR_DIR/engine.py` + `$OPENTSP_EXECUTOR_DIR/tspc_backend.py`)**: Uses
  `TspcBackend` (`TspcBackend.from_deployment`) with `observer=` /
  `OPENTSP_OBSERVATION_LOG`, `export_request_state` / `import_request_state`
  of one request (its blocks, length and state slot), which leaves the other
  requests of the replica unchanged. An import without blocks replaces the whole
  replica and is refused after it has served a request,
  data-parallel (`dp_replicas`) session forking/resumption, and `reset()` fault
  recovery without modifying `$OPENTSP_EXECUTOR_DIR/engine.py`.

## External reference and executor environment variables

Two separate environment variables locate external Python sources outside this
repository.

- `OPENTSP_REFERENCE_ROOT` points to the directory that contains
  `models/kimi_linear/`, `models/qwen4_exp/`, and `executor/contract.py`.
  `tests/test_hybrid_checkpoints.py` and `tests/kimi_check.py` read this
  variable, and `tests/kimi_check.py` also accepts `--reference-root` (with
  `--executor-root` kept as a compatibility alias pointing at the same
  reference root). Imported reference modules are checked to resolve inside
  `OPENTSP_REFERENCE_ROOT` rather than the packaged `opentsp_models` modules.
- `OPENTSP_EXECUTOR_DIR` points directly to the external `executor/` directory
  that contains `engine.py`, `contract.py`, and `tspc_backend.py`.
  `tests/compiler_serving_engines_check.py` (which also accepts
  `--executor-dir`) and `tests/serving_isolation.py` resolve executor modules
  from this path and verify their loaded file origins. Running `--help` on
  `tests/compiler_serving_engines_check.py` or `tests/kimi_check.py` works
  without an external engine or reference directory.

## Direct non-language ONNX and standalone collectives

Workloads outside language engines execute directly on `ref` and `mini` ISS
deployments without engine scaffolding:

- **Direct multi-output ONNX**: Compile with `tspc.pipeline.compile_onnx`, admit
  with `tspc.deployment.admit`, `load`, and `invoke` tensor maps.
- **Standalone collectives**: Compile and invoke `CollectiveSpec` through
  `tspc.collective_runtime.CollectiveLibrary` and `Communicator` across
  `all_reduce`, `reduce_scatter`, `all_gather`, and `all_to_all` (including
  permuted chip orders and uneven or zero-length slices).

## Host/device observation and breach controls

`opentsp_adapters.observer` instruments host steps, ISS device execution, and
worker subprocesses through a lock-synchronized JSONL ledger (`HostDeviceLedger`):

- `observe_iss_binding`, `ObservedDriverFactory`, `ObservedDevice`, and
  `authenticate_engine` verify native `_tsp_iss.System` execution and positive
  chip cycle advancement.
- `HostExecutionGuard`, `ModelValueTaint`, `DispatchAudit`, and
  `reconcile_ledger` enforce host-offload discipline across threads and spawned
  subprocesses, raising `HostPolicyViolation` with five mandatory breach codes:
  `ENGINE_STUB_DETECTED`, `ABSENT_WORKER_TRACE`, `UNDECLARED_HOST_READ`,
  `HOST_MODEL_ARITHMETIC`, and `UNAUTHORIZED_DATA_DEPENDENT_DISPATCH`.

## Three separate Qwen3.5-2B W4A8 PP16 campaigns

`tests/qwen35_campaign_verify.py` and `tests/compiler_qwen_pp16_check.py` verify
three strictly separated Qwen3.5-2B W4A8 campaigns across 24 layers and
248,320 vocabulary entries with zero cross-campaign credit:

- **`qwen.legacy14.physical16` (`tests/qwen35_pp16_realization.py`)**:
  Evaluates the historical 14-source-stage provider realization across 16 chips
  under `verify_legacy14_receipt`, independent of automatic generated receipts.
- **`qwen.generated16.native` and `qwen.generated16.logits`**: Compiles the
  uncut FX/StableHLO decoder (`tests/qwen35_generated.py`) automatically into
  16 nonempty contiguous PP16 stages on 16 active ISS chips (`TP=1`,
  `test/w15`), verifying 52 teacher/decode prefixes, 12,912,640 diagnostic
  logits (`max_abs_error <= 0.05`), 48 states per prefix (`4,992` tensor checks),
  and 72 reserved zero-state ranges (`7,488` checks) against the frozen
  reference and repeat-build parity across all 47 `.ots` images (`16 + 16 + 15`).
- **`qwen.generated16.public`, `qwen.generated16.faults`, and
  `qwen.renamed15.control`**: Drives the served greedy deployment through public
  vLLM 0.32.0 (71 steps, 12 generated tokens across 4 requests, 5 SDK controls,
  `DeviceIO` SRAM read/write isolation allowing only the 4 decision words),
  relocated page faults (`OmitReceive`), and the renamed PP15 `test/w16` control.
- **Negative controls (`run_mutations`)**: Injects and rejects authored cuts,
  altered legacy stage/precision metadata, empty or relay-only stages, host
  forwarding or sampling, diagnostic images in served slots, swapped deployments
  or bindings, distinct failure reasons for missing worker observations vs
  observed host-read violations, modified weights, altered or out-of-bound
  states, wrong tokens, logit drift, dropped steps/prefixes, and substituted
  references even with passing aggregate quality.
