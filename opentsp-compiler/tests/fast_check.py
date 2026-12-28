#!/usr/bin/env python3
"""Admission, plan, and failure-control checks for the compiler package.

Runs with Python and the package dependencies (including ONNX) without requiring
native tools, downloaded models, or skipped tests. Verifies metadata and admission
behavior rather than native program execution.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        from qualification_report import begin
        begin(args.out, "fast_pr")
    if not __debug__:
        parser.error("fast qualification requires Python assertions")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromName(name) for name in
                               ("test_bundle_admission", "test_driver_contract", "test_gate_entrypoints",
                                "test_collectives", "test_public_reference", "test_selected_realization",
                                "test_workload_boundary", "test_topology_routes",
                                "test_graph_fallback.GraphAdmissionContracts",
                                "test_qwen35_validation_receipt",
                                "test_full_deployment_evidence.FullDeploymentEvidence",
                                "test_search_realization_feedback", "test_plan_cli", "test_tensor_chip_budget.TensorBudgetPolicy", "test_collective_runtime_spec", "test_artifact_cache", "test_shape_family_spec", "test_compilation_identity", "test_model_binding", "test_model_spec", "test_qualification_publication", "test_release_source_closure"))
    if suite.countTestCases() == 0:
        parser.error("empty fast test selection")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        return 1
    env = dict(os.environ, PYTHONPATH=str(HERE.parent))
    subprocess.run([sys.executable, str(HERE / "test_plan.py")], env=env, check=True)
    report = {"tier": "fast_pr", "passed": True, "tests_run": result.testsRun,
              "skipped": [], "evidence": {"admission": True, "per_template_execution": False,
              "cross_rack_transfer": False, "full_deployment_execution": False},
              "coverage": ["bundle_metadata_and_artifact_admission", "model_spec_and_plan",
                           "gate_process_adverse_controls"], "model_quality": "not_measured"}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
