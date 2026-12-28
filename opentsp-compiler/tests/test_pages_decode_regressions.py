"""Regressions for tspc._pages.decode_program covering mixed MEM fetches, causality, and validation."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tspc import _pages, perf_metrics

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compiler_perf_comparison_check as q7c


class PagesDecodeTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def _cohort(self):
        m = json.loads((Path(__file__).resolve().parent / "fixtures/perf_cohorts.json").read_text())
        dev = m["development_cohorts"]
        cases = {}
        for group in ("latency_and_throughput", "memory_constrained", "traffic", "utilization"):
            for item in dev[group]:
                cid = item["id"]
                cases[cid] = {**cases.get(cid, {}), **item}
        return m, cases

    def test_candidates_decode_all_images_and_measure_cost(self):
        m, cases = self._cohort()
        cand = {k: Path(os.environ["TSPC_" + v]) for k, v in [("driver", "IMPORT"), ("opt", "OPT"), ("sched", "SCHED")]}
        ots = os.environ["OTS_ASM"]

        for cid in ("unfamiliar_rmsnorm_swiglu", "redundant_matmul_4x64"):
            case = cases[cid]
            prof = case["profile"]
            source = q7c._case_source(case, m["model_configs"])
            mach = perf_metrics.load_machine(prof)
            with tempfile.TemporaryDirectory() as td:
                built = q7c._compile_case(case, source, "candidate", cand, Path(td), ots)
                doc = json.loads(built["manifest"].read_text())
                images = doc.get("images", [doc])
                for index, image in enumerate(images):
                    if not image.get("text_words"):
                        continue
                    with self.subTest(case=cid, image=index, profile=prof):
                        ots_path = Path(td) / f"img_{index}.ots"
                        ots_path.write_text(image["assembly"])
                        t0 = time.monotonic()
                        listing = _pages.decode_program(ots_path, image["text_words"], mach, ots)
                        elapsed = time.monotonic() - t0
                        self.assertGreater(len(listing), 0)
                        self.assertNotIn("illegal", listing)
                        # Verify both analysis and public perf_metrics succeed on the decoded image.
                        self.assertLess(elapsed, 30.0)
                # Full analyze_image_sequence check (verifies all images + schedule_end).
                analysis = perf_metrics.analyze_image_sequence(doc, profile=prof, ots_asm=ots)
                self.assertGreater(analysis["schedule_end"], 0)
                # Real ISS execution with harness F32 comparator.
                tools = type("T", (), {k: str(v) for k, v in cand.items()})()
                elf, checked, _ = q7c.d.compile_program(tools, prof, "base", source["raw"], opt_arg="passes=all")
                actual = q7c.d.execute(prof, elf, checked, source["feeds"], source["ref"], comparator=q7c._compare_f32)
                self.assertGreater(actual["cycles"], 0)

    def test_negative_malformed_missing_unused_and_overlapping_pages(self):
        mach = perf_metrics.load_machine("mini")
        ots = os.environ["OTS_ASM"]
        m, cases = self._cohort()
        cand = {k: Path(os.environ["TSPC_" + v]) for k, v in [("driver", "IMPORT"), ("opt", "OPT"), ("sched", "SCHED")]}
        case = cases["unfamiliar_rmsnorm_swiglu"]
        source = q7c._case_source(case, m["model_configs"])
        with tempfile.TemporaryDirectory() as td:
            built = q7c._compile_case(case, source, "candidate", cand, Path(td), ots)
            doc = json.loads(built["manifest"].read_text())
            img = doc.get("images", [doc])[0]
            ots_path = Path(td) / "img0.ots"
            ots_path.write_text(img["assembly"])
            tw = img["text_words"]

            # 1. Missing page word.
            with self.assertRaisesRegex(ValueError, "fetch without a page"):
                _pages.decode_program(ots_path, tw[:-1], mach, ots)

            # 2. Extra unfetched page word.
            extra = dict(tw[0], addr=999999)
            with self.assertRaisesRegex(ValueError, "never fetched"):
                _pages.decode_program(ots_path, [*tw, extra], mach, ots)

            # 3. Conflicting overlapping bytes at same (slice, addr).
            flipped = bytes([b ^ 0xFF for b in bytes.fromhex(tw[0]["hex"])]).hex()
            clash = dict(tw[0], hex=flipped)
            with self.assertRaisesRegex(ValueError, "two texts at slice"):
                _pages.decode_program(ots_path, [*tw, clash], mach, ots)

            # 4. Malformed entries: bool addr, negative addr, bad hex, misaligned length, missing key.
            bad_cases = [
                ("bool_addr", [dict(tw[0], addr=True), *tw[1:]]),
                ("neg_addr", [dict(tw[0], addr=-1), *tw[1:]]),
                ("bad_hex", [dict(tw[0], hex="ZZ"), *tw[1:]]),
                ("misaligned", [dict(tw[0], hex="00" * (mach.vlanes - 1)), *tw[1:]]),
                ("missing_key", [{"slice": 0, "addr": 0}, *tw[1:]]),
                ("empty_hex", [dict(tw[0], hex=""), *tw[1:]]),
            ]
            for tag, bad_tw in bad_cases:
                with self.subTest(bad=tag), self.assertRaises(ValueError):
                    _pages.decode_program(ots_path, bad_tw, mach, ots)

    def test_ref_profile_real_pages_decode_cleanly(self):
        mach_ref = perf_metrics.load_machine("ref")
        ots = os.environ["OTS_ASM"]
        m, cases = self._cohort()
        cand = {k: Path(os.environ["TSPC_" + v]) for k, v in [("driver", "IMPORT"), ("opt", "OPT"), ("sched", "SCHED")]}
        # Recompile unfamiliar_rmsnorm_swiglu on ref profile too.
        case = dict(cases["unfamiliar_rmsnorm_swiglu"], profile="ref")
        source = q7c._case_source(case, m["model_configs"])
        with tempfile.TemporaryDirectory() as td:
            built = q7c._compile_case(case, source, "candidate", cand, Path(td), ots)
            doc = json.loads(built["manifest"].read_text())
            ots_file = next(
                (Path(built[k]) for k in ("asm", "ots") if k in built),
                Path(td) / "cand.ots",
            )
            if "assembly" not in doc and ots_file.exists():
                doc = dict(doc, assembly=ots_file.read_text())
            if "images" in doc:
                analysis = perf_metrics.analyze_image_sequence(doc, profile="ref", ots_asm=ots)
                self.assertGreater(analysis["schedule_end"], 0)
            else:
                # Single-image manifest: write assembly inline or decode from ots_file directly.
                if "assembly" not in doc:
                    matches = list(Path(td).rglob("*.ots"))
                    self.assertTrue(matches, f"no .ots found; built keys={sorted(built)}")
                    doc = dict(doc, assembly=matches[0].read_text())
                mach_ref = perf_metrics.load_machine("ref")
                p_ots = Path(td) / "ref.ots"
                p_ots.write_text(doc["assembly"])
                listing = _pages.decode_program(p_ots, doc["text_words"], mach_ref, ots)
                self.assertGreater(len(listing), 0)
                self.assertNotIn("illegal", listing)
            tools = type("T", (), {k: str(v) for k, v in cand.items()})()
            elf, checked, _ = q7c.d.compile_program(tools, "ref", "base", source["raw"], opt_arg="passes=all")
            actual = q7c.d.execute("ref", elf, checked, source["feeds"], source["ref"], comparator=q7c._compare_f32)
            self.assertGreater(actual["cycles"], 0)


if __name__ == "__main__":
    unittest.main()
