"""Use exported strided aliases, storage-preserving reshapes and allocating copies on device."""
import torch
from compiler_alias_execution import Change
from compiler_device_execution import VARIANTS_PER_CASE
from compiler_device_state import compare, options
from compiler_export_check import archive


def cases():
    for n in (1, 2, 7):
        for flatten in (False, True):
            eager = Change(n, flatten)
            initial = eager.acc.clone().numpy()
            alias = eager.acc.permute(1, 0)
            target = alias.reshape(-1) if flatten else alias
            shared = target.untyped_storage().data_ptr() == eager.acc.untyped_storage().data_ptr()
            x = torch.arange(target.numel(), dtype=torch.float32).view_as(target)
            source = archive(torch.export.export(Change(n, flatten), (x,)))
            steps = []
            for delta in (x + 3, -x - 11, x * 2):
                results = eager(delta)
                steps.append((delta.numpy(), [v.clone().numpy() for v in results], eager.acc.clone().numpy()))
            yield f"alias-{n}-{flatten}", source, initial, steps, 2 if shared else 1


if __name__ == "__main__":
    rows = compare(options(), cases())
    assert len(rows) == len({r["id"] for r in rows}) == 6 * VARIANTS_PER_CASE
    assert sum(len(r["observed"]) for r in rows) == 18 * VARIANTS_PER_CASE
