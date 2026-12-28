"""OpenTSP ISS regression checks for KV write addresses and padding."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from tspc import runtime


def program(arg_listing):
    metadata = (
        ' attributes {tsp_tile.args = [["x", "0", "0", "0"], '
        '["wslots", "0"], ["cslots", "0"]]}'
        if arg_listing else ""
    )
    return f'''module {{
  tsp_tile.resident @window_pool : tensor<8x16xf16> role "state" arg 0
  tsp_tile.resident @compressed_pool : tensor<8x16xf16> role "state" arg 1
  func.func @tile(%x: vector<320xf16>, %window: i32, %compressed: i32) -> vector<320xf32>{metadata} {{
    tsp_tile.write_row %x, @window_pool[%window, 0 len 16] : vector<320xf16>
    tsp_tile.write_row %x, @compressed_pool[%compressed, 0 len 16] : vector<320xf16>
    %out = tsp_tile.matvec @compressed_pool[0 len 8, 0 len 16], %x : vector<320xf16> -> vector<320xf32>
    return %out : vector<320xf32>
  }}
}}'''


@unittest.skipUnless(all(os.environ.get(key) for key in ("TSPC_SCHED", "OTS_ASM")),
                     "requires the OpenTSP scheduler, assembler and ISS")
class KvScatter(unittest.TestCase):
    def test_compiled_addresses_drive_both_pool_layouts(self):
        inputs = np.ones(320, np.float16)
        for arg_listing in (False, True):
            with self.subTest(arg_listing=arg_listing), tempfile.TemporaryDirectory() as root:
                residents = {sym: np.zeros((8, 16), np.float16) for sym in ("window_pool", "compressed_pool")}
                manifest = self.compile_system(root, program(arg_listing))
                rt = runtime.Runtime(manifest, residents, os.environ["OTS_ASM"])
                rt.step([inputs, 3, 2], [5])
                expected = {sym: value.copy() for sym, value in residents.items()}
                expected["window_pool"][3] = 1
                expected["compressed_pool"][2] = 1
                self.assert_pools(rt, expected)

                rt.step([inputs * 2, 4, 8], [4])
                expected["window_pool"][4] = 2
                self.assert_pools(rt, expected)

                rt.step([inputs * 3, 3, 2], [None])
                self.assert_pools(rt, expected)

    def test_maps_distinguish_two_addresses_in_one_wave_row(self):
        vector = "vector<320xf16>"
        text = f'''module {{
  tsp_tile.resident @pool : tensor<8x16xf16> role "state" arg 0
  func.func @tile(%x: {vector}, %first: i32, %second: i32, %y: {vector}, %third: i32) -> {vector}
      attributes {{tsp_tile.args = [["x", "0", "0", "0"], ["first", "0"], ["second", "0"],
                                   ["x", "1", "0", "0"], ["first", "1"]]}} {{
    tsp_tile.write_row %x, @pool[%first, 0 len 16] : {vector}
    tsp_tile.write_row %x, @pool[%second, 0 len 16] : {vector}
    tsp_tile.write_row %y, @pool[%third, 0 len 16] : {vector}
    return %x : {vector}
  }}
}}'''
        with tempfile.TemporaryDirectory() as root:
            manifest = self.compile_system(root, text)
            resident = np.zeros((8, 16), np.float16)
            rt = runtime.Runtime(manifest, {"pool": resident}, os.environ["OTS_ASM"])
            value = np.ones(320, np.float16)
            rt.step([value, 3, 4, value * 2, 6], [0, None])
            expected = resident.copy()
            expected[[3, 4]] = 1
            self.assert_pools(rt, {"pool": expected})

            mappings = [m for chip in manifest["chip"] for m in chip["runtime"]]
            self.assertCountEqual([(m["arg"], m["row"]) for m in mappings], [(1, 0), (2, 0), (4, 1)])

    def test_older_manifests_use_shared_slot_values(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = self.compile_system(root, program(arg_listing=True))
            for chip in manifest["chip"]:
                for entry in chip["runtime"]:
                    entry.pop("arg", None)
                    if entry["sym"] == "compressed_pool":
                        entry["row"] = 1
            residents = {sym: np.zeros((8, 16), np.float16) for sym in ("window_pool", "compressed_pool")}
            rt = runtime.Runtime(manifest, residents, os.environ["OTS_ASM"])
            rt.step([np.ones(320, np.float16), 3, 2], [5, 7])
            expected = {sym: value.copy() for sym, value in residents.items()}
            expected["window_pool"][5] = 1
            expected["compressed_pool"][7] = 1
            self.assert_pools(rt, expected)

    def test_last_write_wins_when_scatter_addresses_alias(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = self.compile_system(root, '''module {
  tsp_tile.resident @pool : tensor<8x16xf16> role "state" arg 0
  func.func @tile(%early: vector<320xf16>, %input: vector<320xf32>, %first: i32, %second: i32) -> vector<320xf16> {
    %square = arith.mulf %input, %input : vector<320xf32>
    %fourth = arith.mulf %square, %square : vector<320xf32>
    %late = arith.truncf %fourth : vector<320xf32> to vector<320xf16>
    tsp_tile.write_row %late, @pool[%first, 0 len 16] : vector<320xf16>
    tsp_tile.write_row %early, @pool[%second, 0 len 16] : vector<320xf16>
    return %early : vector<320xf16>
  }
}''')
            resident = np.zeros((8, 16), np.float16)
            rt = runtime.Runtime(manifest, {"pool": resident}, os.environ["OTS_ASM"])
            rt.step([np.full(320, 3, np.float16), np.full(320, 2, np.float32), 3, 3], [0])
            expected = resident.copy()
            expected[3] = 3
            self.assert_pools(rt, {"pool": expected})

    def test_grouped_schedule_respects_order_of_aliasing_writes(self):
        vector = "vector<320xf16>"
        text = f'''module {{
  tsp_tile.resident @pool : tensor<8x16xf16> role "state" arg 0
  func.func @tile(%x: {vector}, %a: i32, %y: {vector}, %b: i32) -> {vector} {{
    tsp_tile.write_row %y, @pool[%b, 0 len 16] : {vector}
    tsp_tile.write_row %x, @pool[%a, 0 len 16] : {vector}
    return %x : {vector}
  }}
}}'''
        with tempfile.TemporaryDirectory() as root:
            manifest = self.compile_system(root, text, "--groups=2")
            resident = np.zeros((8, 16), np.float16)
            rt = runtime.Runtime(manifest, {"pool": resident}, os.environ["OTS_ASM"])
            rt.step([np.full(320, 3, np.float16), 3, np.full(320, 2, np.float16), 3], [0, 0])
            expected = resident.copy()
            expected[3] = 3
            self.assert_pools(rt, {"pool": expected})

    def test_grouped_load_reads_the_preceding_write(self):
        text = '''module {
  tsp_tile.resident @pool : tensor<8x16xf16> role "state" arg 0
  func.func @tile(%x: vector<320xf16>, %first: i32, %value: vector<320xf32>, %second: i32) -> vector<320xf32> {
    tsp_tile.write_row %x, @pool[%first, 0 len 16] : vector<320xf16>
    %square = arith.mulf %value, %value : vector<320xf32>
    %fourth = arith.mulf %square, %square : vector<320xf32>
    %eighth = arith.mulf %fourth, %fourth : vector<320xf32>
    %late = arith.truncf %eighth : vector<320xf32> to vector<320xf16>
    tsp_tile.write_row %late, @pool[%second, 0 len 16] : vector<320xf16>
    %read = tsp_tile.load @pool[3, 0 len 16] : vector<320xf16>
    %out = arith.extf %read : vector<320xf16> to vector<320xf32>
    return %out : vector<320xf32>
  }
}'''
        for dynamic_row in (False, True):
            with self.subTest(dynamic_row=dynamic_row), tempfile.TemporaryDirectory() as root:
                graph = text
                if dynamic_row:
                    graph = graph.replace("tsp_tile.load @pool[3", "tsp_tile.load_slot @pool[%first")
                manifest = self.compile_system(root, graph, "--groups=2")
                resident = np.zeros((8, 16), np.float16)
                rt = runtime.Runtime(manifest, {"pool": resident}, os.environ["OTS_ASM"])
                args = [np.full(320, 3, np.float16), 3, np.full(320, 2, np.float32), 3]
                (output,), _ = rt.step(args, [0, 0])
                np.testing.assert_array_equal(output[:16], np.full(16, 256, np.float32))

    def test_scatter_requires_full_aligned_chunks(self):
        vector = "vector<320xf16>"
        text = f'''module {{
  tsp_tile.resident @pool : tensor<8x321xf16> role "state" arg 0
  func.func @tile(%x: {vector}, %slot: i32) -> {vector} {{
    tsp_tile.write_row %x, @pool[%slot, 0 len 320] : {vector}
    tsp_tile.write_row %x, @pool[%slot, 320 len 1] : {vector}
    return %x : {vector}
  }}
}}'''
        with tempfile.TemporaryDirectory() as root:
            manifest = self.compile_system(root, text)
            resident = np.zeros((8, 321), np.float16)
            rt = runtime.Runtime(manifest, {"pool": resident}, os.environ["OTS_ASM"])
            rt.step([np.ones(320, np.float16), 2], [0])
            expected = resident.copy()
            expected[2] = 1
            self.assert_pools(rt, {"pool": expected})

        for write, message in (("1 len 320", "aligned"), ("0 len 319", "full resident chunk")):
            with self.subTest(write=write), tempfile.TemporaryDirectory() as root:
                rejected = text.replace("0 len 320", write)
                with self.assertRaisesRegex(RuntimeError, message):
                    self.compile_system(root, rejected)

    def compile_system(self, root, text, *flags):
        root = Path(root)
        source, manifest = root / "scatter.mlir", root / "scatter.json"
        source.write_text(text)
        compiled = subprocess.run([os.environ["TSPC_SCHED"], str(source), "--system", "--ots-asm", os.environ["OTS_ASM"],
                                   "--manifest", str(manifest), "-o", str(root / "scatter.ots"), *flags],
                                  capture_output=True, text=True)
        if compiled.returncode:
            raise RuntimeError(compiled.stderr)
        return json.loads(manifest.read_text())

    def assert_pools(self, rt, expected):
        actual = rt.pools()
        self.assertEqual(set(actual), set(expected))
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


if __name__ == "__main__":
    unittest.main()
