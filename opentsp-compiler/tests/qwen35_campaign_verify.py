"""Portable independent verifier and mutation suite for Qwen3.5 PP16 qualification reports."""

from __future__ import annotations

from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from opentsp_adapters.campaign_verify import (
    _EXPECTED_RESERVED_RANGES,
    _EXPECTED_STATES,
    _mutate_json_file,
    build_raw_campaign_fixture,
    build_synthetic_campaign,
    capture_campaign,
    main,
    normalized_schedule_digest,
    rebuild_compare,
    run_mutations,
    verify_alt_receipt,
    verify_campaign_directory,
    verify_faults_receipt,
    verify_fidelity_receipt,
    verify_legacy14_receipt,
    verify_legacy_separation,
    verify_public_receipt,
    verify_system_bundle,
)

__all__ = [
    "_EXPECTED_RESERVED_RANGES",
    "_EXPECTED_STATES",
    "_mutate_json_file",
    "build_raw_campaign_fixture",
    "build_synthetic_campaign",
    "capture_campaign",
    "main",
    "normalized_schedule_digest",
    "rebuild_compare",
    "run_mutations",
    "verify_alt_receipt",
    "verify_campaign_directory",
    "verify_faults_receipt",
    "verify_fidelity_receipt",
    "verify_legacy14_receipt",
    "verify_legacy_separation",
    "verify_public_receipt",
    "verify_system_bundle",
]

if __name__ == "__main__":
    main()
