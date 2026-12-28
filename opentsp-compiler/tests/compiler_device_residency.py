"""No continuation can overwrite inputs inherited from its predecessor."""
import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch

from tspc import iss


def exercise():
    retained = [[9, 17, 1, 2, 3, 4]]
    frames = [dict(ordinal=0, begin_op=0, end_op=1, live_in=[], live_out=retained,
                   args=[], results=[], preload=[], text_words=[]),
              dict(ordinal=1, begin_op=1, end_op=3, live_in=copy.deepcopy(retained), live_out=[],
                   args=[], results=[], preload=[], text_words=[])]
    program = dict(format="opentsp.image-sequence.v1", images=frames, vector_abi={"lanes": 16},
                   args=[], results=[], machine={"profile": "mini"})
    chip = iss.Machine("mini")
    assert hasattr(chip, "run_images"), "missing static image controller"
    failures = {}
    with patch.object(chip, "run", side_effect=AssertionError("ran before complete validation")), \
         patch.object(chip, "write_words", side_effect=AssertionError("wrote before complete validation")):
        for key in ("missing", "mismatch", "profile", "order", "gap", "reload-input", "preload", "text", "wrong-count"):
            candidate = copy.deepcopy(program)
            current = candidate["images"][1]
            if key == "missing":
                current["live_in"].clear()
            elif key == "mismatch":
                current["live_in"][0][1] = 2
            elif key == "profile":
                candidate["machine"]["profile"] = "ref"
            elif key == "order":
                candidate["images"].reverse()
            elif key == "gap":
                current["begin_op"] += 1
            elif key == "reload-input":
                current["args"].append({"index": 0})
            elif key == "preload":
                current["preload"].append(dict(kind="const", home=dict(slices=[2, 3], addr=17), hex="00"*32))
            elif key == "text":
                current["text_words"].append(dict(slice=4, addr=16, hex="00"*32))
            files = [b"a", b"b"] if key != "wrong-count" else [b"a"]
            try:
                chip.run_images(files, candidate)
            except ValueError as error:
                failures[key] = str(error)
            assert key in failures, ("accepted invalid launch sequence", key)
    return failures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--opt")
    p.add_argument("--driver")
    args = p.parse_args()
    args.report.write_text(json.dumps(exercise(), indent=2) + "\n")
