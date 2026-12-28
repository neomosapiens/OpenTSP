"""Check late persistent writes across image cuts and corrupt bindings independently."""
from copy import deepcopy
from unittest.mock import patch

import compiler_device_execution as device
from compiler_device_state import compare, histories, options


def changed_binding(physical, listing, machine, binaries, manifest):
    original = verify(physical, listing, machine, binaries, manifest)
    assert original["state_writes"] == 4
    for bad in ([], [[1, 1]], [[0, 0]], manifest["vector_abi"]["state"] * 2):
        altered = deepcopy(manifest)
        altered["vector_abi"]["state"] = bad
        try:
            verify(physical, listing, machine, binaries, altered)
        except AssertionError as exc:
            assert "state" in str(exc), str(exc)
        else:
            raise AssertionError(("accepted invalid state metadata", bad))
    original["corruptions_rejected"] = 4
    return original


if __name__ == "__main__":
    verify = device.verify_images
    with patch.object(device, "verify_images", changed_binding):
        records = compare(options(), histories(), 1)
    assert len({r["id"] for r in records}) == len(records) == 5 * device.VARIANTS_PER_CASE
    assert sum(len(r["observed"]) for r in records) == 15 * device.VARIANTS_PER_CASE
