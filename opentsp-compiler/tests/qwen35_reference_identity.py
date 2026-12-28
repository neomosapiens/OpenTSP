"""Relocatable identity of the independent CPU reference's numeric dependencies."""
from hashlib import sha256
import importlib
from pathlib import Path
import platform


MODULES = ('qualification_report', 'qwen35_final_reference', 'qwen35_quantized_reference',
    'qwen35_reference_precision', 'qwen35_reference_numerics', 'reference_numerics',
    'qwen35_reference_identity', 'opentsp_models.qwen3_5', 'tspc.quantized_checkpoint',
    'tspc.quantization', 'transformers.models.qwen3_5.modeling_qwen3_5',
    'transformers.models.qwen3_5.configuration_qwen3_5', 'transformers.cache_utils',
    'transformers.modeling_rope_utils', 'transformers.masking_utils',
    'transformers.activations', 'torch.nn.functional')


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def reference_identity():
    import torch
    import numpy as np
    import transformers
    modules = {name: digest(importlib.import_module(name).__file__) for name in MODULES}
    torch_lib = Path(torch.__file__).parent/'lib'
    native = {'torch._C': digest(torch._C.__file__),
              'numpy.core': digest(importlib.import_module('numpy._core._multiarray_umath').__file__)}
    for name in ('libtorch_cpu.so', 'libtorch_python.so', 'libc10.so'):
        native['torch/'+name] = digest(torch_lib/name)
    numpy_lib = Path(np.__file__).parent.parent/'numpy.libs'
    bundled = sorted(numpy_lib.glob('*.so*'))
    if not bundled:
        raise ValueError('reference identity requires the qualified bundled NumPy BLAS libraries')
    for path in bundled:
        native['numpy/'+path.name] = digest(path)
    return {'version': 1, 'modules': modules, 'native': native,
            'versions': {'torch': str(torch.__version__), 'numpy': np.__version__,
                         'transformers': transformers.__version__,
                         'python': platform.python_version(), 'libc': list(platform.libc_ver())}}


def validate_reference_identity(report):
    if report.get('reference_identity') != reference_identity():
        raise ValueError('independent reference identity differs from the current qualified helpers or numerical dependencies')
