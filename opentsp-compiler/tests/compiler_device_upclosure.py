"""Verify complete CTest ISS replay coverage of all 4,812 active upstream ONNX graphs."""
import argparse
import json
from pathlib import Path
import re

from compiler_upstream_execution import fingerprint, inventory

PARKED_FIXTURES = frozenset({
    "opset21/test_image_decoder_decode_jpeg2k_rgb",
    "opset21/test_image_decoder_decode_webp_rgb",
    "original/test_image_decoder_decode_jpeg2k_rgb",
    "original/test_image_decoder_decode_webp_rgb",
})


def has_container_input(graph):
    return any(p.type.WhichOneof("value") in ("sequence_type", "optional_type") for p in graph.graph.input)


EXPECTED_INVENTORY = 4816
EXPECTED_ACTIVE = 4812
EXPECTED_FINGERPRINT = "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"

TEST_DECL_RE = re.compile(r"(?m)^[ \t]*(?:tspc_test|add_test)\(NAME (tspc-source-[^\s\)]+)\s+([^)]+)\)")
CTEST_NAME_RE = re.compile(r"(?m)^[ \t]*add_test\((?:\[=\[([^\]]+)\]=\]|\"([^\"]+)\"|([^\s\)]+))")


def parse_configured_tests(ctest_text):
    """Extract configured test names from a CMake-generated CTestTestfile.cmake."""
    names = []
    for bracket, quoted, bare in CTEST_NAME_RE.findall(ctest_text):
        names.append(bracket or quoted or bare)
    if not names:
        raise AssertionError("CTestTestfile.cmake contained zero configured add_test entries")
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise AssertionError(f"duplicate configured CTest registrations: {dups[:5]}")
    return set(names)


def collect_suite_coverage(cmake_text, population):
    suite_map = {}

    def add_suite(name, keys):
        assert name not in suite_map, name
        suite_map[name] = keys

    for name, body in TEST_DECL_RE.findall(cmake_text):
        if "compiler_device_upstream.py" in body:
            m = re.search(r"--operators ([^\n]+?)(?: --status| --report)", body)
            assert m is not None, (name, body)
            ops = set(m.group(1).split())
            add_suite(name, {c[0] for c in population if c[1] == "numeric" and c[2].graph.node[0].op_type in ops})
        elif "compiler_device_expansions.py" in body:
            m = re.search(r"--prefixes ([^\n]+?)(?: --shard| --count)", body)
            assert m is not None, (name, body)
            prefs = tuple(m.group(1).split())
            cases = [c for c in population if c[1] == "expanded" and c[0].split("/test_")[-1].startswith(prefs)]
            shard_m = re.search(r"--shard (\d+/\d+)", body)
            if shard_m:
                idx_s, total_s = map(int, shard_m.group(1).split("/"))
                cases = [c for i, c in enumerate(cases) if i % total_s == idx_s]
            add_suite(name, {c[0] for c in cases})
        elif "compiler_device_upxrest.py" in body:
            ops_m = re.search(r"--operators ([^\n]+?)(?: --count| --report)", body)
            if ops_m:
                ops = set(ops_m.group(1).split())
                add_suite(
                    name,
                    {
                        c[0]
                        for c in population
                        if c[1] == "numeric" and not has_container_input(c[2]) and c[2].graph.node[0].op_type in ops
                    },
                )
                continue
            pref_m = re.search(r"--prefixes ([^\n]+?)(?: --exclude-prefixes| --shard| --count)", body)
            prefs = tuple(pref_m.group(1).split())
            excl_m = re.search(r"--exclude-prefixes ([^\n]+?)(?: --shard| --count)", body)
            excl = tuple(excl_m.group(1).split()) if excl_m else ()
            cases = [
                c
                for c in population
                if c[1] == "expanded"
                and not has_container_input(c[2])
                and c[0].split("/test_")[-1].startswith(prefs)
                and not (excl and c[0].split("/test_")[-1].startswith(excl))
            ]
            shard_m = re.search(r"--shard (\d+/\d+)", body)
            if shard_m:
                idx_s, total_s = map(int, shard_m.group(1).split("/"))
                cases = [c for i, c in enumerate(cases) if i % total_s == idx_s]
            add_suite(name, {c[0] for c in cases})
        elif "compiler_device_upimage.py" in body:
            img_m = re.search(r"--formats ([^\n]+?) --report", body)
            assert img_m is not None
            fmts = img_m.group(1).split()
            add_suite(
                name,
                {
                    c[0]
                    for c in population
                    if [n.op_type for n in c[2].graph.node] == ["ImageDecoder"]
                    and any(f"decode_{fmt}_" in c[0] for fmt in fmts)
                },
            )

    fixed_rules = {
        "tspc-source-deviceupflex": lambda c: c[1] == "registered-domain" and c[2].graph.node[0].op_type == "FlexAttention",
        "tspc-source-deviceuptraining": lambda c: c[1] == "training",
        "tspc-source-deviceupestimator": lambda c: c[1] == "registered-domain"
        and c[2].graph.node[0].op_type in ("ArrayFeatureExtractor", "Binarizer", "TreeEnsemble"),
        "tspc-source-deviceuprandom": lambda c: c[1] == "distribution"
        or (c[1] == "expanded" and c[0].split("/test_")[-1].startswith("bernoulli")),
        "tspc-source-deviceupcontainers": lambda c: has_container_input(c[2]),
        "tspc-source-deviceupstrings": lambda c: c[1] == "string"
        or (c[1] == "registered-domain" and c[2].graph.node[0].op_type == "LabelEncoder"),
        "tspc-source-deviceupunique": lambda c: c[1] == "numeric" and c[2].graph.node[0].op_type == "Unique",
        "tspc-source-deviceuppositions": lambda c: c[1] == "numeric" and c[2].graph.node[0].op_type == "RotaryEmbedding",
        "tspc-source-deviceupcontout": lambda c: c[1] == "numeric"
        and not has_container_input(c[2])
        and c[2].graph.node[0].op_type in ("If", "OptionalGetElement", "OptionalHasElement", "SplitToSequence"),
    }
    for suite_name, pred in fixed_rules.items():
        assert re.search(rf"(?m)^[ \t]*(?:tspc_test|add_test)\(NAME {re.escape(suite_name)}\b", cmake_text), suite_name
        add_suite(suite_name, {c[0] for c in population if pred(c)})
    if not suite_map:
        raise AssertionError("no tspc-source-* suites discovered in CMakeLists.txt")
    return suite_map


def verify_closure(cmake_text, population, ctest_text=None):
    all_keys = {c[0] for c in population}
    if len(all_keys) != len(population):
        raise AssertionError("duplicate source IDs in population inventory")
    if len(population) != EXPECTED_INVENTORY:
        raise AssertionError(f"unexpected inventory size={len(population)} (expected {EXPECTED_INVENTORY})")
    fp = fingerprint(population)
    if fp != EXPECTED_FINGERPRINT:
        raise AssertionError(f"unexpected inventory fingerprint={fp}")
    assert PARKED_FIXTURES < all_keys and len(PARKED_FIXTURES) == 4
    suite_map = collect_suite_coverage(cmake_text, population)

    configured = None
    missing_configured = []
    extra_configured = []
    if ctest_text is not None:
        configured = parse_configured_tests(ctest_text)
        expected_configured = set(suite_map.keys()) | {"tspc-source-deviceupclosure"}
        missing_configured = sorted(expected_configured - configured)
        extra_configured = sorted(n for n in configured if n.startswith("tspc-source-deviceup") and n not in expected_configured)
        if missing_configured:
            raise AssertionError(f"suites missing from configured CTestTestfile.cmake: {missing_configured[:10]}")
        if extra_configured:
            raise AssertionError(f"unknown extra tspc-source-deviceup* registrations: {extra_configured[:10]}")

    covered = set()
    overlaps = []
    for name, keys in sorted(suite_map.items()):
        dup = covered & keys
        if dup:
            overlaps.append((name, sorted(dup)[:5]))
        covered |= keys

    unknown_covered = sorted(covered - all_keys)
    if unknown_covered:
        raise AssertionError(f"suites claimed unknown source IDs: {unknown_covered[:10]}")
    uncovered = sorted(all_keys - covered - PARKED_FIXTURES)
    report = dict(
        inventory=len(all_keys),
        fingerprint=fingerprint(population),
        suites=len(suite_map),
        covered=len(covered),
        parked=sorted(PARKED_FIXTURES),
        uncovered=uncovered,
        overlaps=overlaps,
        configured_checked=configured is not None,
        configured_missing=missing_configured,
        configured_extra=extra_configured,
    )
    return report


def _run_negative_controls(cmake_text, population, ctest_text=None):
    """Fail-closed self-checks on in-memory copies (no mutation of real files)."""
    # 1. Unknown source ID injected into a copy of the inventory must fail closed.
    bad_pop = list(population) + [("opset99/test_unknown_sentinel_id", "numeric", *population[0][2:])]
    try:
        verify_closure(cmake_text, bad_pop, ctest_text)
    except AssertionError:
        pass
    else:
        raise AssertionError("negative control failed: unknown source ID was accepted")

    # 1b. Same-size inventory with an unknown source ID (substituting one real ID) must fail closed.
    swapped_pop = [("opset99/test_unknown_sentinel_id", "numeric", *population[0][2:])] + list(population[1:])
    try:
        verify_closure(cmake_text, swapped_pop, ctest_text)
    except AssertionError:
        pass
    else:
        raise AssertionError("negative control failed: substituted unknown source ID was accepted")

    # 2. Empty CMake text (disappearing tags/suites) must fail closed.
    try:
        verify_closure("", population, ctest_text)
    except AssertionError:
        pass
    else:
        raise AssertionError("negative control failed: empty CMakeLists.txt was accepted")

    # 3. Unknown extra CTest registration must fail closed when ctest_text is verified.
    if ctest_text is not None:
        bad_ctest = ctest_text + '\nadd_test([=[tspc-source-deviceup_unknown_sentinel]=] "/bin/true")\n'
        try:
            verify_closure(cmake_text, population, bad_ctest)
        except AssertionError:
            pass
        else:
            raise AssertionError("negative control failed: extra unknown CTest registration was accepted")
        # 4. Disappearing configured suite must fail closed.
        dropped = re.sub(r"(?m)^[ \t]*add_test\(\[=\[tspc-source-deviceupunique\]=\][^\n]*\n?", "", ctest_text)
        if dropped != ctest_text:
            try:
                verify_closure(cmake_text, population, dropped)
            except AssertionError:
                pass
            else:
                raise AssertionError("negative control failed: missing configured CTest suite was accepted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmake", type=Path, required=True)
    parser.add_argument("--ctest-file", type=Path, default=None)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    population = inventory()
    cmake_text = args.cmake.read_text()
    ctest_text = args.ctest_file.read_text() if args.ctest_file is not None else None
    report = verify_closure(cmake_text, population, ctest_text)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    assert not report["overlaps"], report["overlaps"]
    assert not report["uncovered"], (len(report["uncovered"]), report["uncovered"][:10])
    covered_count = report["covered"]
    assert covered_count == EXPECTED_ACTIVE
    _run_negative_controls(cmake_text, population, ctest_text)
