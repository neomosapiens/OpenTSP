# OpenTSP External Configurator

`opentsp-configurator` is a standalone, pure Python standard-library service
configurator and discrete-event replay evaluator. It has zero dependency on
`tspc`, `numpy`, `onnx`, `torch`, or MLIR, and runs offline from serialized
evaluation catalogs (`tspc.evaluation`) and runtime capability descriptors.

Install into any Python 3.11 or newer environment.

```bash
python -m pip install ./tools/opentsp-configurator
```

## Public APIs

- **Contract and trace validation.** `ObservationDefinition`,
  `ServiceObjectives`, `ArrivalEvent`, `RuntimeCapabilitiesSpec`,
  `HardConstraints`, `SearchDomain`, `ServiceRequirements`, `StageSpec`,
  `ScenarioCost`, `CandidateEvaluation`, `validate_trace`,
  `candidate_from_evaluation`, and `capabilities_from_dict` enforce matching
  latency units and clock domains, explicit quantile observation definitions,
  valid prefix and output lengths, and monotonic arrivals.
- **Legality and overlap admission.** `verify_candidate_legality` rejects
  tampered measurements or envelopes, `evidence_domain="ISS"` paired with
  `hardware_claim=True`, missing runtime capabilities or input signatures,
  unproved or shared-resource overlap, double-counted overlap, unpriced or
  unsupported disaggregated state transfers, hidden SRAM/KV/chip/cost demands,
  and hard-constraint mismatches.
- **Event-driven replay and recommendation.** `simulate_service` and
  `configure` replay open-loop and closed-loop traffic over serialized replicas,
  proved pipelined buffer versions, global transfer link pools (`link_slots`),
  finite KV slot capacities, delayed replica startup, variant switches,
  cancellations, timeouts, and failures (keeping every failure in the
  denominator). Goodput reports qualifying arrivals per unit window and per
  reserved chip using joint per-request SLO attainment, separating single-token
  requests from multi-token decode gap distributions.
- **Calibration and held-out replay.** `evaluate_held_out` compares predicted
  and observed tails, goodput, utilization, rank reversals, and catalog regret
  against the best measured compliant candidate. Cost estimates (`E0`, `E1`,
  `E2`), `ISS` evidence, out-of-calibration domains, and bootstrap CIs crossing
  SLO thresholds remain labeled `provisional=True`.
- **Compatibility wrappers.** `recommend` and `validate` preserve the v2
  serial FIFO advisor API.

## Offline CLI

```bash
opentsp-configurator \
  --catalog catalog.json \
  --requirements requirements.json \
  --out recommendation.json
```

Pass `--held-out observations.json` to include held-out replay calibration.

## Verification

Run the standalone offline unit tests with optional dependencies absent.

```bash
python -m unittest -v tools/opentsp-configurator/test_configurator.py
python -m unittest -v tools/opentsp-configurator/test_admission_contracts.py
python -m unittest -v tools/opentsp-configurator/test_configurator_regressions.py
python -m unittest -v tools/opentsp-configurator/test_configurator_replay_contracts.py
```

Installed compiler and ISS replay validators accept an output report path.

```bash
python tools/opentsp-configurator/validate_iss.py replay.json
python tools/opentsp-configurator/validate_contracts.py replay-contracts.json
```
