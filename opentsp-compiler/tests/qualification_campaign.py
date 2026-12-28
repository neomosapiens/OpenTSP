"""Reconcile installed qualification against its frozen external case plan."""

from pathlib import Path
import json
import re
from tspc.readiness import _json as read, _digest as digest, evaluate_audit
from qualification_observations import observations, require, unit_inventory
from qualification_payloads import validate_matrix, validate_prefix


def write(p, d):
    Path(p).write_text(json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n")


def reconcile(w, tag):
    require(re.fullmatch("[0-9a-f]{7,40}", tag), "invalid candidate")
    root = w.parent
    q = w / ("installed-" + tag)
    main = w / ("final-" + tag + "-campaign")
    candidate = root / ("readiness-" + tag + "-candidate.json")
    workload = {"full_workload", "compiler_fidelity", "serving_lifecycle", "host_device_boundary"}
    out = w / ("review-" + tag + "-audit")
    out.mkdir(exist_ok=True)
    # Invalidate an earlier pass before inspecting a new or incomplete campaign.
    write(out / "audit.json", {"passed": False, "status": "incomplete"})
    write(out / "adapter-status.json", {"passed": False, "status": "incomplete"})
    pipeline = read(main / "pipeline.json")
    plan = read(w / ("tspc-" + tag + "-review-case-plan.json"))
    require(
        type(pipeline["passed"]) is bool
        and all(type(x["returncode"]) is int for x in pipeline["phases"].values()),
        "invalid phase counters",
    )
    require(
        pipeline["passed"] is True and pipeline["phase"] == "complete",
        "failed check pipeline['passed'] is True and pipeline['phase'] == 'complete'",
    )
    require(
        set(pipeline["phases"]) == set(plan["required_pipeline_phases"]),
        "failed check set(pipeline['phases']) == set(plan['required_pipeline_phases'])",
    )
    require(
        all((x["passed"] is True and x["returncode"] == 0 for x in pipeline["phases"].values())),
        "failed check all((x['passed'] is True and x['returncode'] == 0 for x in pipeline['phases'].values()))",
    )
    snapshot = read(main / "candidate.json")
    require(
        {
            str(p.relative_to(q))
            for sub in ("python", "bin", "share", "run/tests")
            for p in (q / sub).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        == set(snapshot["files"]),
        "installed file inventory changed",
    )
    for name, h in snapshot["files"].items():
        require(digest(q / name) == h, name)
    for name, h in snapshot["external_harnesses"].items():
        require(digest(w / name) == h, name)
    for name, h in snapshot["external_sdk_and_tool_files"].items():
        require(digest(Path(name)) == h, name)
    require(
        digest(q / "provenance.json") == snapshot["installed_provenance_sha256"],
        "failed check digest(q / 'provenance.json') == snapshot['installed_provenance_sha256']",
    )
    preflight = read(main / "preflight.json")
    require(
        preflight["passed"] and (not preflight["declared_skips"]),
        "failed check preflight['passed'] and (not preflight['declared_skips'])",
    )
    executed = unit_inventory(main / "installed_full.log", preflight["expected_case_ids"])
    qualification = read(main / "installed-full/qualification.json")
    require(
        qualification["passed"]
        and qualification["tests_run"] == len(executed)
        and (qualification["skipped"] == []),
        "failed check qualification['passed'] and qualification['tests_run'] == len(executed) and (qualification['skipped'] == [])",
    )
    for filename, count in (("typed-onnx.json", 360), ("generated-dags.json", 38)):
        validate_matrix(read(main / filename), plan[filename])
        require(len(plan[filename]) == count, "wrong frozen case count")
    require(pipeline["candidate"] == plan["candidate"] == tag, "wrong candidate")
    require(preflight["expected_case_ids"] == plan["expected_case_ids"], "discovery changed")
    units = observations(main / "installed-full/methods.jsonl", executed)
    require(
        snapshot["external_harnesses"][f"tspc-{tag}-review-case-plan.json"]
        == digest(w / f"tspc-{tag}-review-case-plan.json"),
        "unbound case plan",
    )
    matrix = read(main / "installed-full/profile_matrix.json")
    require(
        {v["profile"] for v in matrix["supported"]} == set(plan["profiles"])
        and len(matrix["supported"]) == len(plan["profiles"]),
        "unexpected profile inventory",
    )
    require(
        matrix["passed"] and matrix["supported_tested"] == matrix["total_supported_discovered"] == 24,
        "failed check matrix['passed'] and matrix['supported_tested'] == matrix['total_supported_discovered'] == 24",
    )
    require(
        matrix["rejected_tested"] == matrix["total_rejected_discovered"] == 6,
        "failed check matrix['rejected_tested'] == matrix['total_rejected_discovered'] == 6",
    )
    pairs = [x["fp8_pair_witness"] for x in matrix["supported"] if x["fp8_rate"] >= 2]
    require(
        len(pairs) == 3 and all((x["fp8_pair"] > 0 and x["cycles"] > 0 for x in pairs)),
        "failed check len(pairs) == 3 and all((x['fp8_pair'] > 0 and x['cycles'] > 0 for x in pairs))",
    )
    from full_deployment_check import read_expectation, validate_complete_evidence

    validate_complete_evidence(
        read(main / "installed-full/loaded_289.json"),
        required_chips=289,
        expected=read_expectation(main / "installed-full/loaded_289.expected.json"),
    )
    extended = read(main / "extended.json")
    require(
        extended["passed"] and (not extended["skipped"]),
        "failed check extended['passed'] and (not extended['skipped'])",
    )
    require(
        len(extended["cases"]) == 10 and all((x["passed"] for x in extended["cases"].values())),
        "failed check len(extended['cases']) == 10 and all((x['passed'] for x in extended['cases'].values()))",
    )
    project = w / ("project-" + tag)
    native = read(project / "native-qualification.json")
    require(
        read(project / "source-checks.json")["passed"] is True
        and native["source_checks_sha256"] == digest(project / "source-checks.json"),
        "source checks incomplete",
    )
    require(
        native["passed"] and native["complete"] and native["cold_compiled_source_unavailable"],
        "failed check native['passed'] and native['complete'] and native['cold_compiled_source_unavailable']",
    )
    require(
        native["missing_installed_profile_controls_passed"]
        and all((x["passed"] for x in native["phases"].values())),
        "failed check native['missing_installed_profile_controls_passed'] and all((x['passed'] for x in native['phases'].values()))",
    )
    require(
        len(read(project / "ctest-inventory.json")["tests"]) == 38,
        "failed check len(read(project / 'ctest-inventory.json')['tests']) == 38",
    )
    sdk_report_path = w / ("review-" + tag + "-sdk-source-wheel.json")
    sdk_report = read(sdk_report_path)
    require(sdk_report["passed"], "failed check sdk_report['passed']")
    sdk_source = project / "source/opentsp-vllm/src/opentsp_vllm"
    sdk_installed = q / "python/opentsp_vllm"

    def sdk_inventory(directory):
        return {
            str(p.relative_to(directory)): digest(p)
            for p in directory.rglob("*.py")
            if "__pycache__" not in p.parts
        }

    require(
        sdk_inventory(sdk_source)
        == sdk_report["source_files"]
        == sdk_report["installed_files"]
        == sdk_inventory(sdk_installed),
        "failed check sdk_inventory(sdk_source) == sdk_report['source_files'] == sdk_report['installed_files'] == sdk_inventory(sdk_installed)",
    )
    realization = read(main / "full-realization/report.json")
    require(
        realization["passed"] and (not realization["cost_only"]) and (realization["realized_layers"] == 24),
        "failed check realization['passed'] and (not realization['cost_only']) and (realization['realized_layers'] == 24)",
    )
    require(
        realization["physical_pipeline_partitions"] == 16 and realization["source_stages"] == 14,
        "failed check realization['physical_pipeline_partitions'] == 16 and realization['source_stages'] == 14",
    )
    engine = read(main / "actual-vllm.json")
    require(
        engine["plugin_allowlist"] == ["opentsp"], "failed check engine['plugin_allowlist'] == ['opentsp']"
    )
    require(
        engine["passed"] and engine["engine"] == "vllm" and (engine["engine_version"] == "0.32.0"),
        "failed check engine['passed'] and engine['engine'] == 'vllm' and (engine['engine_version'] == '0.32.0')",
    )
    require(
        engine["actual_iss_chips"] == 16 and engine["host_model_numerics"] is False,
        "failed check engine['actual_iss_chips'] == 16 and engine['host_model_numerics'] is False",
    )
    require(
        engine["layers"] == 24 and engine["vocab"] == 248320 and (engine["profile"] == "test/w15"),
        "failed check engine['layers'] == 24 and engine['vocab'] == 248320 and (engine['profile'] == 'test/w15')",
    )
    require(
        engine["sdk_contract_controls"] == {"passed": True, "tests_run": 5, "skipped": []},
        "failed check engine['sdk_contract_controls'] == {'passed': True, 'tests_run': 5, 'skipped': []}",
    )
    from qwen35_vllm_validation import validate_outputs, validate_execution
    from types import SimpleNamespace

    outputs = [
        SimpleNamespace(
            request_id=x["request_id"],
            finished=x["finished"],
            prompt_token_ids=x["prompt_token_ids"],
            outputs=[SimpleNamespace(**item) for item in x["candidates"]],
        )
        for x in engine["observed_outputs"]
    ]
    starts = [x["request"] for x in engine["steps"] if x["position"] == 0]
    require(
        len(starts) == 4 and len(engine["steps"]) == 71,
        "failed check len(starts) == 4 and len(engine['steps']) == 71",
    )
    validate_execution(engine["steps"], engine["request_bindings"], outputs)
    require(
        engine["loaded_allocations"]
        and all((sorted(x) == list(range(16)) for x in engine["loaded_allocations"])),
        "failed check engine['loaded_allocations'] and all((sorted(x) == list(range(16)) for x in engine['loaded_allocations']))",
    )
    normalized = read(main / "engine-normalization.json")
    require(normalized["passed"], "failed check normalized['passed']")
    require(
        normalized["caller_params_unchanged"] and normalized["resolved_watermarking"] is False,
        "failed check normalized['caller_params_unchanged'] and normalized['resolved_watermarking'] is False",
    )
    reference = read(main / "reference-revalidation.json")
    require(reference["passed"], "failed check reference['passed']")
    quality = read(Path(reference["reference"]) / "quality.json")
    require(
        engine["checkpoint_identity"]
        == realization["checkpoint_identity"]
        == quality["checkpoint_identity"]
        == reference["checkpoint_identity"],
        "failed check engine['checkpoint_identity'] == realization['checkpoint_identity'] == quality['checkpoint_identity'] == reference['checkpoint_identity']",
    )
    tokens = read(Path(reference["reference"]) / "tokens.json")["tokens"]
    from tokenizers import Tokenizer

    cpu = engine["cpu_tokenizer"]
    tokenizer_file = w / plan["checkpoint"] / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    require(cpu["serialized_sha256"] == digest(tokenizer_file), "changed tokenizer")
    require(cpu["checked_texts"][:3] == read(w / plan["policy"])["prompts"]
            and "中文 العربية में" in cpu["checked_texts"]
            and cpu["checked_ids"][:3] == tokens
            and cpu["checked_ids"] == [tokenizer.encode(s, add_special_tokens=False).ids
                                      for s in cpu["checked_texts"]], "CPU tokenizer mismatch")
    validate_outputs(
        outputs, [*tokens, tokens[0]], [*quality["quantized_generation"], quality["quantized_generation"][0]]
    )
    require(
        [list(x.outputs[0].token_ids) for x in outputs] == engine["generated_tokens"],
        "failed check [list(x.outputs[0].token_ids) for x in outputs] == engine['generated_tokens']",
    )
    require(
        [x.outputs[0].finish_reason for x in outputs] == engine["finish_reasons"],
        "failed check [x.outputs[0].finish_reason for x in outputs] == engine['finish_reasons']",
    )
    expected_prefixes = {
        (phase, i, j)
        for i, row in enumerate(tokens)
        for phase, indices in (("teacher", range(len(row))), ("decode", range(1, 3)))
        for j in indices
    }
    require(
        quality["passed"]
        and engine["generated_tokens"]
        == [*quality["quantized_generation"], quality["quantized_generation"][0]],
        "failed check quality['passed'] and engine['generated_tokens'] == [*quality['quantized_generation'], quality['quantized_generation'][0]]",
    )
    reports = {}
    require(
        engine["deployment_sha256"]
        == pipeline["deployment_sha256"]
        == digest(main / "full-realization/deployment.json"),
        "parent deployment mismatch",
    )
    from tspc.compilation import python_identity

    require(engine["python_compiler"] == python_identity(), "engine ran a different compiler")
    require(
        engine["harness_sha256"] == digest(q / "run/tests/qwen35_vllm_validation.py"),
        "engine harness mismatch",
    )
    require(
        quality["policy_sha256"] == engine["policy_sha256"] == digest(w / plan["policy"]),
        "quality policy mismatch",
    )
    require(
        reference["reference_report_sha256"]
        == engine["reference_report_sha256"]
        == digest(Path(reference["reference"]) / "quality.json"),
        "quality report mismatch",
    )
    policy = read(w / plan["policy"])
    state_policy = read(w / plan["state_policy"])
    for directory, full in (("fidelity", True), ("greedy-state-fidelity", False)):
        r = read(main / directory / "report.json")
        require(
            r["passed"] and r["full_logits_checked"] is full and (len(r["prefixes"]) == 52),
            "failed check r['passed'] and r['full_logits_checked'] is full and (len(r['prefixes']) == 52)",
        )
        require(
            {(x["phase"], x["prompt"], x["reference_step"]) for x in r["prefixes"]} == expected_prefixes,
            "failed check {(x['phase'], x['prompt'], x['reference_step']) for x in r['prefixes']} == expected_prefixes",
        )
        require(
            r["checkpoint_identity"] == engine["checkpoint_identity"],
            "failed check r['checkpoint_identity'] == engine['checkpoint_identity']",
        )
        reports[full] = r
        require(
            r["deployment_sha256"]
            == (
                digest(main / "full-logit-diagnostic/deployment.json")
                if full
                else engine["deployment_sha256"]
            ),
            "wrong fidelity deployment",
        )
        require(
            r["policy_sha256"] == engine["policy_sha256"]
            and r["state_policy_sha256"] == digest(w / plan["state_policy"]),
            "wrong fidelity policy",
        )
        for x in r["prefixes"]:
            require(
                x["passed"] and len(x["states"]) == 48, "failed check x['passed'] and len(x['states']) == 48"
            )
            require(
                sorted((c["physical_chip"] for c in x["chips"])) == list(range(16)),
                "failed check sorted((c['physical_chip'] for c in x['chips'])) == list(range(16))",
            )
            require(
                all((c["cycles"] > 0 and c["issued_instructions"] > 0 for c in x["chips"])),
                "failed check all((c['cycles'] > 0 and c['issued_instructions'] > 0 for c in x['chips']))",
            )
            name = f"actual-{x['phase']}-{x['prompt']}-{x['reference_step']}.npz"
            require(
                digest(main / directory / name) == x["actual_sha256"],
                "failed check digest(main / directory / name) == x['actual_sha256']",
            )
            validate_prefix(main / directory, Path(reference["reference"]), x, full, policy, state_policy)
    upstream_path = w / ("review-" + tag + "-upstream-serving-snapshot/report.json")
    upstream = read(upstream_path)
    require(
        upstream["passed"] and upstream["version"] == engine["engine_version"],
        "failed check upstream['passed'] and upstream['version'] == engine['engine_version']",
    )
    from datetime import datetime

    require(
        datetime.fromisoformat(upstream["captured_utc"])
        < datetime.fromisoformat(pipeline["phases"]["actual_vllm"]["started_utc"]),
        "failed check datetime.fromisoformat(upstream['captured_utc']) < datetime.fromisoformat(pipeline['phases']['actual_vllm']['started_utc'])",
    )
    for absolute, expected in upstream["external_files"].items():
        require(digest(Path(absolute)) == expected, absolute)
    for module, source in engine["sources"].items():
        if module.startswith("vllm."):
            require(
                upstream["external_files"][str(Path(source["path"]).resolve())] == source["sha256"], module
            )
    protocol_path = w / ("review-" + tag + "-public-engine-protocol/report.json")
    protocol = read(protocol_path)
    require(
        protocol["passed"] and protocol["public_requests"] == 4 and (protocol["steps"] == 71),
        "failed check protocol['passed'] and protocol['public_requests'] == 4 and (protocol['steps'] == 71)",
    )
    require(
        protocol["scope"] == "actual_vllm_public_api_with_synthetic_chip_outputs_not_model_or_iss_validation",
        "failed check protocol['scope'] == 'actual_vllm_public_api_with_synthetic_chip_outputs_not_model_or_iss_validation'",
    )
    require(
        protocol["numerical_validation"] is False
        and protocol["iss_execution"] is False
        and (protocol["physical_chips"] == 0),
        "failed check protocol['numerical_validation'] is False and protocol['iss_execution'] is False and (protocol['physical_chips'] == 0)",
    )
    require(
        protocol["observations"]["closed"] is True, "failed check protocol['observations']['closed'] is True"
    )
    require(
        protocol["harness_sha256"] == digest(w / ("tspc_engine_api_control_" + tag + ".py")),
        "failed check protocol['harness_sha256'] == digest(w / ('tspc_engine_api_control_' + tag + '.py'))",
    )
    docs = read(w / ("review-" + tag + "-doc-controls/report.json"))
    require(
        docs["passed"] and docs["installed_source_unchanged"],
        "failed check docs['passed'] and docs['installed_source_unchanged']",
    )
    require(
        len(docs["cases"]) == 6
        and all((c["outcome"] == "passed" and c["observed_errors"] == 0 for c in docs["cases"])),
        "failed check len(docs['cases']) == 6 and all((c['outcome'] == 'passed' and c['observed_errors'] == 0 for c in docs['cases']))",
    )
    require(
        all((c["observed_failures"] > 0 for c in docs["cases"] if c["kind"] == "adverse")),
        "failed check all((c['observed_failures'] > 0 for c in docs['cases'] if c['kind'] == 'adverse'))",
    )
    heldout = read(w / ("review-" + tag + "-heldout-dags-v2/report.json"))
    require(
        heldout["prepared_sha256"] == digest(w / f"review-{tag}-heldout-dags-v2/prepared.json"),
        "changed holdout plan",
    )
    validate_matrix(
        heldout, read(w / ("review-" + tag + "-heldout-dags-v2/prepared.json"))["expected_case_ids"]
    )
    require(
        heldout["passed"] and len(heldout["cases"]) == 48,
        "failed check heldout['passed'] and len(heldout['cases']) == 48",
    )
    require(
        [x["id"] for x in heldout["cases"]] == heldout["expected_case_ids"],
        "failed check [x['id'] for x in heldout['cases']] == heldout['expected_case_ids']",
    )
    require(
        all((x["outcome"] == "passed" and x["cycles"] > 0 for x in heldout["cases"])),
        "failed check all((x['outcome'] == 'passed' and x['cycles'] > 0 for x in heldout['cases']))",
    )
    publication = read(w / ("review-" + tag + "-heldout-dags-v2/publication-control.json"))
    require(
        publication["passed"] and publication["scope"] == "reporting_adverse_control_not_native_execution",
        "failed check publication['passed'] and publication['scope'] == 'reporting_adverse_control_not_native_execution'",
    )
    require(
        publication["subprocess_returncode"] != 0 and publication["observed_report"]["passed"] is False,
        "failed check publication['subprocess_returncode'] != 0 and publication['observed_report']['passed'] is False",
    )
    require(
        publication["injected_previous_report"].get("synthetic_reporting_fixture") is True,
        "failed check publication['injected_previous_report'].get('synthetic_reporting_fixture') is True",
    )
    require(
        publication["harness_sha256"] == digest(w / ("tspc-" + tag + "-heldout-dags-v2.py")),
        "failed check publication['harness_sha256'] == digest(w / ('tspc-' + tag + '-heldout-dags-v2.py'))",
    )
    require(
        publication["log_sha256"]
        == digest(w / ("review-" + tag + "-heldout-dags-v2/publication-control.log")),
        "failed check publication['log_sha256'] == digest(w / ('review-' + tag + '-heldout-dags-v2/publication-control.log'))",
    )
    files = {str((q / name).relative_to(root)): h for name, h in snapshot["files"].items()}

    def bind(p):
        p = Path(p).resolve()
        relative = str(p.relative_to(root))
        files[relative] = digest(p)
        return relative

    for name in ("doc-adversarial", "heldout-dags-v2"):
        bind(w / f"tspc-{tag}-{name}.py")
    bind(upstream_path)
    for relative, expected in upstream["owned_copies"].items():
        require(digest(w / relative) == expected, "failed check digest(w / relative) == expected")
        bind(w / relative)
    bind(protocol_path)
    bind(w / ("tspc_engine_api_control_" + tag + ".py"))
    bind(w / ("public-engine-protocol-" + tag + ".log"))
    bind(w / ("final-" + tag + "-resources.txt"))
    for resource in main.glob("*.resources"):
        bind(resource)
    bind(sdk_report_path)
    bind(w / ("final-" + tag + "-campaign/pipeline.json"))
    bind(w / ("final-" + tag + "-campaign/candidate.json"))
    bind(w / ("final-" + tag + "-campaign/project_native.log"))
    for name in sdk_report["source_files"]:
        bind(sdk_source / name)
    for name in snapshot["external_harnesses"]:
        bind(w / name)
    for name, h in snapshot["external_sdk_and_tool_files"].items():
        if Path(name).resolve().is_relative_to(root):
            bind(name)
    for p in (
        Path(__file__),
        main / "candidate.json",
        main / "pipeline.json",
        main / "installed_full.log",
        q / "provenance.json",
        w / ("tspc-" + tag + "-review-case-plan.json"),
    ):
        bind(p)
    for directory in (
        main,
        w / ("review-" + tag + "-doc-controls"),
        w / ("review-" + tag + "-heldout-dags-v2"),
    ):
        for suffix in ("*.json", "*.log"):
            for path in directory.rglob(suffix):
                bind(path)
    for directory in (main / "fidelity", main / "greedy-state-fidelity"):
        for path in directory.glob("actual-*.npz"):
            bind(path)
    for path in project.glob("*.json"):
        bind(path)
    for path in project.glob("*.log"):
        bind(path)
    component_root = project / "source/opentsp-compiler"
    component_identity = read(project / "source-identity.json")["component_files"]
    component_files = {
        str(p.relative_to(component_root)): digest(p)
        for p in component_root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    require(component_files == component_identity, "exported component changed after qualification")
    for name in component_files:
        bind(component_root / name)
    native_prefix = project / "installed"
    native_files = {
        str(p.relative_to(native_prefix)): digest(p) for p in native_prefix.rglob("*") if p.is_file()
    }
    require(
        native_files == native["installed_files"], "rebuilt native installation changed after qualification"
    )
    for name in native_files:
        bind(native_prefix / name)
    for name in (plan["policy"], plan["state_policy"], plan["reference_policy"]):
        bind(w / name)
    reference_root = Path(reference["reference"])
    bind(reference_root / "quality.json")
    bind(reference_root / "tokens.json")
    for name, expected in quality["references"].items():
        path = reference_root / name
        require(digest(path) == expected, "failed check digest(path) == expected")
        bind(path)
    for name, expected in quality["state_references"].items():
        path = reference_root / "states" / name
        require(digest(path) == expected, "failed check digest(path) == expected")
        bind(path)
    from tspc.loader import DeploymentManifest

    for deployment in (
        main / "full-realization/deployment.json",
        main / "full-logit-diagnostic/deployment.json",
    ):
        bundle = DeploymentManifest.read(deployment)
        bind(deployment)
        for relative, expected in bundle.data["artifacts"].items():
            path = bundle.artifact(relative)
            require(digest(path) == expected, relative)
            bind(path)
    from tspc.quantized_checkpoint import QuantizedCheckpoint, package_metadata

    checkpoint_root = w / plan["checkpoint"]
    checkpoint = QuantizedCheckpoint(checkpoint_root)
    require(
        checkpoint.identity == engine["checkpoint_identity"],
        "failed check checkpoint.identity == engine['checkpoint_identity']",
    )
    for name in package_metadata(checkpoint_root):
        bind(checkpoint_root / name)
    bind(checkpoint_root / "quantization.json")
    bind(checkpoint_root / "serving-package.json")
    for binding in checkpoint.manifest["bindings"].values():
        path = checkpoint_root / binding["file"]
        require(digest(path) == binding["sha256"], "failed check digest(path) == binding['sha256']")
        bind(path)
    for name, expected in realization.get("reused_artifact_files", {}).items():
        path = main / "full-realization" / name
        if name != "report.json":
            require(digest(path) == expected, name)
    observed = {}

    def event(name, source, level, passed, measurement):
        require(name not in observed and passed is True, "duplicate or failed observation " + name)
        observed[name] = dict(
            id=name,
            execution=level,
            outcome="passed" if passed else "failed",
            harness=bind(source),
            harness_sha256=digest(source),
            measurement=measurement,
        )

    tests = q / "run/tests"
    for name, row in units.items():
        event(name, tests / (name.split(".")[0] + ".py"), row["execution"], row["outcome"] == "passed", row)
    for row in docs["cases"]:
        if row["kind"] == "adverse":
            event(
                "documentation_adverse:" + row["id"],
                w / f"tspc-{tag}-doc-adversarial.py",
                "static",
                row["observed_checker_passed"] is False and row["observed_failures"] > 0,
                row,
            )
    engine_source = tests / "qwen35_vllm_validation.py"
    steps = engine["steps"]
    event(
        "actual_vllm:public-llm-four-requests-71-device-steps",
        engine_source,
        "actual_engine",
        len(steps) == 71 and len(starts) == 4,
        dict(steps=len(steps), requests=starts),
    )
    event(
        "actual_vllm:complete-qwen35-2b-text-16-physical-iss-chips",
        engine_source,
        "actual_engine",
        engine["actual_iss_chips"] == 16 and engine["layers"] == 24,
        dict(deployment=engine["deployment_sha256"]),
    )
    event(
        "actual_vllm:public-llm-with-host-model-helpers-forbidden",
        engine_source,
        "actual_engine",
        engine["host_model_numerics"] is False
        and "matmul" in engine["host_guards"]["numpy"]
        and ("linear" in engine["host_guards"]["torch.nn.functional"]),
        engine["host_guards"],
    )
    event(
        "actual_vllm:measured-native-cycles-and-wall-time",
        engine_source,
        "actual_engine",
        engine["first_token_seconds"] > 0 and all((x["step_seconds"] > 0 for x in steps)),
        dict(cycles=sum((x["cycles"] for x in steps)), seconds=engine["elapsed_seconds"]),
    )
    for full, label in [
        (True, "full_fidelity:all-52-prefixes-full-logits-and-2496-states"),
        (False, "greedy_state_fidelity:original-parent-device-greedy-and-all-state"),
    ]:
        report = reports[full]
        event(
            label,
            tests / "qwen35_fidelity_validation.py",
            "iss",
            report["passed"],
            dict(prefixes=len(report["prefixes"]), deployment=report["deployment_sha256"]),
        )
    event(
        "full_realization:full-size-realization-time-and-resources",
        tests / "qwen35_pp16_realization.py",
        "static",
        realization["compile_seconds"] > 0 and realization["realized_layers"] == 24,
        dict(seconds=realization["compile_seconds"], stages=realization["actual_stage_chips"]),
    )
    event(
        "reference_revalidation:frozen-v3-quality-and-library-artifact-identities",
        w / f"tspc-{tag}-reference-revalidation.py",
        "static",
        reference["passed"],
        reference["quality"],
    )
    event(
        "engine_normalization:actual-full-input-processor-request-policy",
        w / f"tspc-{tag}-engine-normalization.py",
        "static",
        normalized["passed"],
        normalized,
    )
    event(
        "project_native:cold-installed-seven-methods-including-native-iss-with-source-absent",
        w / f"tspc-project-{tag}-native.py",
        "iss",
        native["phases"]["cold_installed_iss"]["passed"],
        dict(log=digest(project / "cold_installed_iss.log")),
    )
    event(
        "project_native:relocated-opt-and-sched-missing-installed-profile-refuse",
        w / f"tspc-project-{tag}-native.py",
        "static",
        native["missing_installed_profile_controls_passed"],
        {k: digest(project / f"missing-profile-{k}.log") for k in ("opt", "sched")},
    )
    event(
        "installed_auxiliary:all-post-unittest-native-gates",
        tests / "opentsp_contract_check.py",
        "iss",
        all((x is True for x in qualification["evidence"].values())),
        qualification["evidence"],
    )
    event(
        "profile_matrix:all-advertised-geometries-native-numerics-and-eligible-pair-witnesses",
        tests / "profile_matrix_check.py",
        "iss",
        matrix["passed"],
        pairs,
    )
    write(out / "observed.json", observed)
    bind(out / "observed.json")
    bind(main / "installed-full/methods.jsonl")
    write(
        candidate,
        {
            "version": 1,
            "files": files,
            "scope": "retained evidence consistency",
            "source_snapshot_sha256": digest(main / "candidate.json"),
        },
    )
    required = out / "requirements.json"
    requirements = {"version": 1, "criteria": {}}
    measured = {}
    for key, group in plan["criteria"].items():
        cases = []
        measured[key] = []
        for kind in ("positive", "adverse"):
            for expected in group[kind]:
                name = expected["id"]
                row = observed[name]
                require(
                    row["execution"] in expected["allowed_observations"], "insufficient execution " + name
                )
                require(Path(row["harness"]).name == expected["harness"], "wrong source " + name)
                case = dict(
                    id=name,
                    kind=kind,
                    harness=row["harness"],
                    harness_sha256=files[row["harness"]],
                    execution=row["execution"],
                )
                cases.append(case)
                measured[key].append(dict(kind=kind, **{k: v for k, v in row.items() if k != "measurement"}))
        facts = plan["target"] if key in workload else {"candidate": tag}
        requirements["criteria"][key] = dict(cases=cases, facts=facts)
    write(required, requirements)
    audit = {
        "version": 1,
        "candidate_sha256": digest(candidate),
        "requirements_sha256": digest(required),
        "criteria": {},
    }
    for key, cases in measured.items():
        receipt = out / (key + ".json")
        n = len(cases)
        passed = sum((c["outcome"] == "passed" for c in cases))
        facts = {
            k: engine[k]
            for k in (
                "actual_iss_chips",
                "engine",
                "engine_version",
                "profile",
                "checkpoint_identity",
                "layers",
                "host_model_numerics",
            )
        }
        facts["vocabulary"] = engine["vocab"]
        write(
            receipt,
            {
                "version": 1,
                "kind": "test_campaign",
                "passed": passed == n,
                "candidate_sha256": digest(candidate),
                "requirements_sha256": digest(required),
                "counts": dict(
                    discovered=n, executed=n, passed=passed, skipped=0, errors=0, failures=n - passed
                ),
                "cases": cases,
                "facts": facts if key in workload else {"candidate": pipeline["candidate"]},
            },
        )
        audit["criteria"][key] = {
            "status": "verified" if passed == n else "missing",
            "evidence": [{"path": receipt.name, "sha256": digest(receipt)}],
        }
    write(out / "audit.json", audit)
    result = evaluate_audit(out / "audit.json", candidate=candidate, requirements=required)
    write(out / "adapter-status.json", result)
    require(result["passed"], str(result))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    reconcile(args.root.resolve(), args.candidate)
