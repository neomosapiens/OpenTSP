"""Independent adverse controls for the native MLIR driver."""

import argparse
import json
import re
import tempfile
from pathlib import Path
import subprocess
import unittest


class ProgramChecks(unittest.TestCase):
    def fixture(self, name):
        source = (args.test_dir / (name + ".mlir")).read_text()
        return "\n".join(line for line in source.splitlines() if not line.startswith("//")) + "\n"

    def run_opt(self, source, *options):
        return subprocess.run([args.tspc_opt, *options], input=source, text=True, capture_output=True)

    def accepted(self, source, *options):
        run = self.run_opt(source, *options)
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout

    def reject_changes(self, source, mutations):
        for before, after, reason in mutations:
            with self.subTest(change=after, reason=reason):
                self.assertIn(before, source)
                self.assertNotEqual(before, after)
                run = self.run_opt(source.replace(before, after, 1))
                self.assertEqual(run.returncode, 1, "mutation passed or crashed: " + before)
                self.assertIn("error:", run.stderr)
                self.assertIn(reason, run.stderr.split("note:", 1)[0])

    def test_invalid_target_snapshot(self):
        machine = args.test_dir.parents[1] / "machines/mini.json"
        probe = self.fixture("semantic")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "target.json"
            changes = [
                ("bank_bit", 6, "inconsistent SRAM geometry"),
                ("vlanes", 32, "inconsistent vector geometry"),
                ("vlanes", (1 << 32) + 16, "inconsistent vector geometry"),
                ("fetch_block", 0, "invalid instruction fetch geometry"),
                ("queues", [[0, "MEM[0]", 2, 2, 4, 4]] * 2, "duplicate queue"),
            ]
            for field, value, expected in changes:
                with self.subTest(field=field, value=value):
                    data = json.loads(machine.read_text())
                    data[field] = value
                    path.write_text(json.dumps(data))
                    run = self.run_opt(probe, "--tspc-machine=" + str(path))
                    self.assertEqual(run.returncode, 1, f"invalid target {field} was published")
                    self.assertIn(expected, run.stderr)

    def test_semantic_level_cannot_be_relabelled(self):
        source = self.fixture("semantic")
        self.reject_changes(source, [
            ("level = 0", "level = 1", "requires a checked graph"),
        ])

    def test_native_structure(self):
        output = self.accepted(self.fixture("semantic"), "--tsp-structure")
        self.assertIn("level = 1 : i64", output)
        self.assertIn("revision = 8 : i64", output)
        self.assertIn("uses = [array<i64: 0, 0>, array<i64: 1>]", output)
        self.assertIn('strategy = "elementwise"', output)
        self.accepted(output, "--verify-roundtrip")
        self.reject_changes(output, [
            ("stablehlo.add %", "stablehlo.subtract %", "inconsistent graph operations"),
        ])

    def test_strict_arithmetic(self):
        for op, flags, ty in (("addi", "overflow<nsw>", "i32"), ("addf", "fastmath<reassoc>", "f32")):
            with self.subTest(op=op):
                src = self.fixture("semantic").replace("stablehlo.add", "arith." + op).replace("f32", ty)
                out = self.accepted(src, "--tsp-structure")
                self.reject_changes(out, [
                    ("arg0, %arg0 :", "arg0, %arg0 " + flags + " :", "strict arithmetic"),
                ])

    def test_branch_join(self):
        src = self.accepted(self.fixture("state-branch"), "--tsp-structure")
        self.reject_changes(src, [
            ("0, 4, 4>", "0, 5, 5>", "state effect"),
            ("0, 4, 4>", "0, 0, 0>", "state effect"),
            ("1, 1, 0, 0>", "0, 1, 0, 0>", "origin"),
        ])

    def test_constraints_and_omissions(self):
        src = self.fixture("constraints")
        self.reject_changes(src, [
            ("0, -1, 1>", "1, -1, 0>", "input slot"),
            ("-1, 0, -1>", "-1, -1, -1>", "output slot"),
            ("-1, 0, -1>", "0, 0, -1>", "output slot"),
            ("1, 0>]", "1, 2>]", "constraint axis"),
            ("1, 0>]", "0, 0>]", "duplicate constraint axis"),
            ("1, 0>]", "1, 1>]", "incompatible constraint"),
            ("min = 0", "min = 25", "empty extent"),
            ("multiple = 4", "multiple = 0", "invalid multiple"),
        ])
        out = self.accepted(src, "--tsp-structure")
        self.reject_changes(out, [
            ("24, 4>], revision = 7", "24, 4>], revision = 6", "stale fact"),
            ("2, 0, 0, 0, 24, 4>", "2, 0, 0, 0, 28, 4>", "inconsistent derived dimensions"),
            ("max = 24", "max = 16", "inconsistent derived dimensions"),
            ("tsp.facts", "test.facts", "missing dimension facts"),
            ("outputs = array<i64: -1, 0, -1>", "outputs = array<i64: 0, -1, -1>", "invalid origin"),
        ])

    def test_native_entry(self):
        source = self.fixture("mix")
        for merge in (False, True):
            with self.subTest(merge=merge):
                stages = ["--tsp-structure"]
                if merge:
                    stages.append("--tsp-merge")
                expected = self.accepted(source, *stages, "--tsp-distribute", "--tsp-tile", "--tsp-schedule")
                actual = self.accepted(source, "--tsp-compile=merge=true" if merge else "--tsp-compile")
                self.assertEqual(expected, actual)

    def test_late_failure_rollback(self):
        # Exhaust revisions after the first successful transition. This
        # forces failure even as new legal operation strategies are added.
        start = (1 << 63) - 2
        source = self.fixture("mix").replace("revision = 0", f"revision = {start}")
        result = self.run_opt(source, "--tsp-compile", "--mlir-print-ir-after-failure")
        self.assertEqual(result.returncode, 1)
        self.assertIn("available successor revision", result.stderr)
        self.assertIn("IR Dump After", result.stderr)
        dump = result.stderr.rsplit("//----- //", 1)[-1]
        self.assertIn(f"level = 0 : i64, revision = {start}", dump)
        self.assertNotIn("tsp.graph", dump)
        self.assertEqual(self.accepted(dump), self.accepted(source))
        self.assertIn(f"revision = {start + 1}", self.accepted(dump, "--tsp-structure"))

    def test_unwitnessed_merge(self):
        source = self.accepted(self.fixture("mix"), "--tsp-structure")
        self.reject_changes(source, [
            ("module attributes {", 'module attributes {tsp.transform = {kind = "cse"}, ',
             "missing transformation witness"),
        ])

    def test_native_merge(self):
        merged = self.accepted(self.fixture("mix"), "--tsp-structure", "--tsp-merge")
        self.assertEqual(merged.count("stablehlo.add %"), 1)
        self.assertIn("level = 1 : i64, revision = 2 : i64", merged)
        self.assertIn("origins = [array<i64: 0, 0, 0, 0>, array<i64: 0, 1, 0, 0>]", merged)
        self.assertIn("nodes = array<i64: 0, 0, 1, 2>", merged)
        self.assertIn("values = array<i64: 0, 1, 2, 2, 3>", merged)
        self.assertIn("stablehlo.subtract %0, %arg0", merged)
        self.assertIn("return %0, %0, %1, %arg0", merged)
        self.assertEqual(merged, self.accepted(merged, "--tsp-merge"))
        self.accepted(merged, "--verify-roundtrip")
        self.reject_changes(merged, [
            ("nodes = array<i64: 0, 0, 1, 2>", "nodes = array<i64: 0, 1, 1, 2>", "operation correspondence"),
            ("values = array<i64: 0, 1, 2, 2, 3>", "values = array<i64: 0, 1, 2, 3, 3>", "value correspondence"),
            ("0, 1, 0, 0>]", "0, 2, 0, 0>]", "merged origins"),
            ("tsp.transform =", "test.transform =", "origin"),
            ("tsp.graph = {captures = []", "tsp.graph = {captures = [array<i64: 0>]", "graph captures"),
        ])
        # Keep forged local uses consistent, leaving only the original witness
        # able to detect a changed consumer slot or public output position.
        forged = merged.replace("stablehlo.subtract %0, %arg0", "stablehlo.subtract %arg0, %0")
        self.reject_changes(forged, [("array<i64: 2, 0>", "array<i64: 0, 2>", "operand correspondence")])
        forged = merged.replace("return %0, %0, %1, %arg0", "return %0, %1, %0, %arg0")
        self.reject_changes(forged, [("array<i64: 2, 2, 3, 0>", "array<i64: 2, 3, 2, 0>", "operand correspondence")])
        scheduled = self.accepted(merged, "--tsp-distribute", "--tsp-tile", "--tsp-schedule")
        asm, manifest = self.run_sched(scheduled)
        self.assertEqual(asm.count("add.f32"), 2)
        self.assertEqual(asm.count("sub.f32"), 2)
        self.assertEqual(manifest["results"][:2], manifest["results"][2:4])

    def test_transformed_semantics(self):
        merged = self.accepted(self.fixture("mix"), "--tsp-structure", "--tsp-merge")
        forged = merged.replace("stablehlo.subtract %0", "stablehlo.add %0")
        self.reject_changes(forged, [('"stablehlo.subtract"', '"stablehlo.add"', "operation correspondence")])
        dynamic = self.fixture("mix").replace("321xf32", "?xf32")
        transformed = self.accepted(dynamic, "--tsp-structure", "--tsp-merge", "--tsp-distribute")
        self.assertIn("values = array<i64: 0, 1, 2, 2, 3>", transformed)
        self.assertIn("tsp.facts", transformed)
        self.accepted(transformed, "--verify-roundtrip")
        nested = self.fixture("state-branch").replace(
            "%new = tensor.insert %v", "%a = arith.addi %v, %v : i32\n"
            "      %b = arith.addi %v, %v : i32\n      %new = tensor.insert %b")
        transformed = self.accepted(nested, "--tsp-structure", "--tsp-merge", "--tsp-distribute")
        self.assertEqual(transformed.count("arith.addi %"), 1)
        self.assertIn("effects = [array<i64: 0, 0, 6>]", transformed)
        self.assertIn("effects = [array<i64: 0, 4, 4>]", transformed)
        self.accepted(transformed, "--verify-roundtrip")

    def test_nonmergeable(self):
        src = self.fixture("mix")
        for new in ("stablehlo.subtract %x, %y", "stablehlo.add %y, %x"):
            with self.subTest(new=new):
                different = src.replace("stablehlo.add %x, %y", new, 1)
                before = self.accepted(different, "--tsp-structure")
                self.assertEqual(self.accepted(before, "--tsp-merge"), before)
        state = self.fixture("state-branch")
        state = state.replace("scf.yield %new", "%again = tensor.insert %v into %s[%i] : tensor<8xi32>\n      scf.yield %again")
        before = self.accepted(state, "--tsp-structure")
        self.assertEqual(self.accepted(before, "--tsp-merge"), before)

    def test_rank_plan(self):
        src = self.fixture("distributed")
        self.reject_changes(src, [
            ("ranks = array<i64: 3, 7>", "ranks = array<i64: 3, 3>", "duplicate rank"),
            ("placement = array<i64: 3, 7, 7>", "placement = array<i64: 3, 8, 7>", "rank outside"),
            ("inputs = array<i64: 3, 7>", "inputs = array<i64: 3>", "input count"),
            ("owners = array<i64: 3, 7, 3, 7>", "owners = array<i64: 3, 7, 7, 7>", "inconsistent rank owners"),
            ("locals = [array<i64: 0>", "locals = [array<i64: 0, 1>", "inconsistent rank locals"),
            ("array<i64: 0, 3, 7, 1, 1>, ", "", "inconsistent rank transfers"),
            ("0, 3, 7, 2, 3>", "0, 3, 7, 2, 0>", "inconsistent rank transfers"),
            ("2, 2, 3, 7>", "2, 2, 2, 7>", "inconsistent rank returns"),
            ("revision = 2 : i64, ranks", "revision = 1 : i64, ranks", "stale distribution"),
        ])
        # Generate the plan independently from the semantic computation.
        semantic = src[:src.index(",\n  tsp.graph")] + "}" + src[src.index(" {\n  func.func"):]
        semantic = semantic.replace("level = 2", "level = 0").replace("revision = 2", "revision = 0")
        actual = self.accepted(semantic, "--tsp-structure",
                               "--tsp-distribute=ranks=3,7 inputs=3,7 placement=3,7,7 outputs=7,3,7,7")
        self.assertEqual(actual, self.accepted(src))

    def test_singleton_plan(self):
        for name in ("constraints", "state-branch", "graph"):
            with self.subTest(name=name):
                actual = self.accepted(self.fixture(name), "--tsp-structure", "--tsp-distribute")
                self.assertIn("level = 2 : i64", actual)
                self.assertIn("ranks = array<i64: 0>", actual)
                self.assertIn("transfers = []", actual)
                self.accepted(actual, "--verify-roundtrip")

    def test_residual_in_tile(self):
        plan = self.accepted(self.fixture("mix"), "--tsp-structure", "--tsp-distribute")
        fake = plan.replace("level = 2", "level = 3")
        self.reject_changes(fake, [
            ("module attributes {", "module attributes {tsp.layout = {}, ", "illegal in IR-3"),
        ])

    def test_physical_boundary(self):
        plan = self.accepted(self.fixture("mix"), "--tsp-structure", "--tsp-distribute")
        self.reject_changes(plan, [
            ("level = 2", "level = 3", "requires a checked layout"),
        ])
        out = self.accepted(plan, "--tsp-tile")
        self.accepted(out, "--verify-roundtrip")
        self.reject_changes(out, [
            ("0, 320, 1>", "0, 320, 2>", "inconsistent tile windows"),
            ("outputs = [array<i64: 0, 4>", "outputs = [array<i64: 0, 6>", "inconsistent tile outputs"),
            ("lanes = 320", "lanes = 128", "inconsistent tile lanes"),
            ("tsp.parent =", "test.parent =", "IR-2 witness"),
            ("tsp.layout =", "test.layout =", "requires a checked layout"),
            ("level = 3", "level = 4", "requires a schedule"),
            ("arith.subf %2, %arg0", "arith.subf %arg0, %2", "inconsistent graph uses"),
        ])
        # Changing both execution and its local use table must still fail.
        forged = out.replace("arith.subf %2, %arg0", "arith.subf %arg0, %2")
        self.reject_changes(forged, [("array<i64: 6, 0>", "array<i64: 0, 6>", "physical operation binding")])
        wrong = self.run_opt(out, "--tspc-machine=mini")
        self.assertEqual(wrong.returncode, 1)
        self.assertIn("machine digest", wrong.stderr)

    def run_sched(self, source, *options, error=None):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "program.ots"
            manifest = Path(td) / "program.json"
            driver = Path(args.tspc_opt).with_name("tspc-sched")
            result = subprocess.run([driver, "-", "--unpaged", "-o", target, "--manifest", manifest, *options],
                                    input=source, text=True, capture_output=True)
            if error:
                self.assertEqual(result.returncode, 1, "tspc-sched accepted invalid physical input or crashed")
                self.assertIn(error, result.stderr)
                self.assertFalse(target.exists())
                self.assertFalse(manifest.exists())
                return
            self.assertEqual(result.returncode, 0, result.stderr)
            return target.read_text(), json.loads(manifest.read_text())

    def test_scheduler_is_a_verifying_consumer(self):
        tile = self.accepted(self.fixture("mix"), "--tsp-structure", "--tsp-distribute", "--tsp-tile")
        self.run_sched(tile)
        self.run_sched(tile.replace("0, 320, 1>", "0, 320, 2>", 1), error="inconsistent tile windows")

    def test_vector_abi(self):
        for length in (0, 321):
            with self.subTest(length=length):
                src = self.fixture("mix").replace("321xf32", f"{length}xf32")
                out = self.accepted(src, "--tsp-structure", "--tsp-distribute", "--tsp-tile", "--tsp-schedule")
                _, manifest = self.run_sched(out)
                def binding(count):
                    return [[slot, offset, min(320, length - offset)]
                            for slot in range(count) for offset in range(0, length, 320)]
                ty = {"shape": [length], "dtype": "f32", "role": "data"}
                self.assertEqual(manifest.get("vector_abi"), {
                    "version": 1, "rank": 0, "lanes": 320,
                    "inputs": binding(2), "outputs": binding(4),
                    "input_types": [ty, ty], "output_types": [ty] * 4,
                })

    def test_instruction_stream(self):
        tile = self.accepted(self.fixture("mix"), "--tsp-structure", "--tsp-distribute", "--tsp-tile")
        scheduled = self.accepted(tile, "--tsp-schedule")
        self.accepted(scheduled, "--verify-roundtrip")
        self.assertEqual(scheduled.count("cycle = "), 70)
        self.reject_changes(scheduled, [
            ("arguments = [array<i64: 0, 0, 0, 1", "arguments = [array<i64: 0, 1, 0, 1", "schedule arguments"),
            ("results = [array<i64: 0, 4096", "results = [array<i64: 0, 4097", "schedule results"),
            ('text = "read', 'text = "write', "schedule instructions"),
            ("pages = 0", "pages = 1", "schedule pages"),
            ("tsp.schedule", "test.schedule", "requires a schedule"),
        ])
        for field in ("cycle", "queue"):
            number = re.search(field + r" = (\d+) : i64", scheduled).group(1)
            self.reject_changes(scheduled, [(field + " = " + number, field + " = 131072", "schedule instructions")])
        self.run_sched(scheduled.replace('text = "read', 'text = "write', 1), error="schedule instructions")
        self.run_sched(scheduled, "--chain", error="frozen schedule")
        asm, manifest = self.run_sched(scheduled)
        self.assertEqual(asm, self.run_sched(tile, "--chain")[0])
        self.assertEqual(manifest["instructions"], 70)
        self.assertEqual(manifest["results"][-2:], [x["home"] for x in manifest["args"][:2]])
        self.assertEqual(manifest["program_revision"], 4)
        self.assertEqual(manifest["source_sha256"], "624e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc")

    def test_lost_obligations(self):
        structured = self.accepted(self.fixture("constraints"), "--tsp-structure")
        self.reject_changes(structured, [
            ("inputs = array<i64: 0, -1, 1>", "inputs = array<i64: -1, 0, 1>", "source input slots"),
            ("inputs = array<i64: 0, -1, 1>", "inputs = array<i64: 0, 1>", "source input slots"),
        ])
        program = self.fixture("semantic").replace(
            "%y = stablehlo.add", "%c = arith.constant 11 : i32\n    %y = stablehlo.add")
        constant = self.accepted(program, "--tsp-structure")
        self.reject_changes(constant, [
            ("arith.constant 11 : i32", "arith.constant 12 : i32", "constant payload"),
        ])

    def test_unresolved_definition(self):
        declaration = "func.func private @external(tensor<?xf32>) -> tensor<?xf32>"
        src = self.fixture("semantic").replace("func.func @inference", declaration + "\n  func.func @inference")
        self.reject_changes(src, [
            ("stablehlo.add %x, %x : tensor<?xf32>",
             "func.call @external(%x) : (tensor<?xf32>) -> tensor<?xf32>", "unresolved semantic call"),
        ])

    def test_physical_metadata(self):
        out = self.accepted(self.fixture("mix"), "--tsp-structure", "--tsp-distribute", "--tsp-tile")
        for attr in ("tsp.distribution = {}", "tsp.facts = {}", "tsp.rules = []", "tsp.constraints = []"):
            self.reject_changes(out, [("module attributes {", "module attributes {" + attr + ", ",
                                       "logical attribute on physical program")])

    def test_unindexed_computation_and_physical_leak(self):
        src = self.fixture("semantic")
        for level, options in enumerate(((), ("--tsp-structure",), ("--tsp-structure", "--tsp-distribute"))):
            with self.subTest(level=level):
                ir = self.accepted(src, *options)
                self.reject_changes(ir, [
                    ("func.func @inference", "%ghost = arith.constant 1 : i32\n  func.func @inference",
                     "unindexed module operation"),
                    ("module attributes {", 'module attributes {tsp_tile.machine_sha256 = "early", ',
                     "premature physical binding"),
                    ("stablehlo.add %arg0, %arg0 :", "stablehlo.add %arg0, %arg0 {tsp_part.stage = 7 : i64} :",
                     "premature physical binding"),
                ])

    def test_structured_rules(self):
        source = self.fixture("structured")
        self.reject_changes(source, [
            ("tsp.rules", "test.rules", "requires operation rules"),
            ("origins = [array<i64: 0, 0, 0, 0>]", "origins = []", "missing result origin"),
            ("0, 1, 0, 0>", "0, 77, 0, 0>", "origin"),
            ("0, 1, 0, 0>", "0, 1, 4, 0>", "origin"),
            ("0, 1, 0, 0>", "0, 1, 0, 1>", "invalid origin"),
            ('strategy = "update"', 'strategy = "read"', "reference strategy"),
            ('policy = "strict"', 'policy = "reassociate"', "numerical policy"),
            ("effects = [array<i64: 0, 0, 4>]", "effects = []", "state effect"),
            ("effects = [array<i64: 0, 4, 4>]", "effects = [array<i64: 0, 0, 0>]", "state effect"),
            ("effects = [array<i64: 0, 0, 4>]", "effects = [array<i64: 2, 0, 4>]", "state effect"),
        ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--tspc-opt", required=True)
    args, remaining = parser.parse_known_args()
    unittest.main(argv=[__file__, *remaining])
