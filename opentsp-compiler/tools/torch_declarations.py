"""Copy dispatcher declarations into the native build. Does not inspect model graphs."""
import importlib
import json
from pathlib import Path
import sys

import torch
from torch._export.serde.schema import SCHEMA_VERSION

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
importlib.import_module("tspc.ops")  # register both public namespaces


def formal(arg):
    result = dict(name=arg.name, type=str(arg.real_type), keyword=arg.kwarg_only)
    if arg.has_default_value():
        result["default"] = repr(arg.default_value)
    info = arg.alias_info
    if info is not None:
        result["alias"] = dict(before=sorted(info.before_set), after=sorted(info.after_set),
                               write=info.is_write)
    return result


def main():
    version = torch.__version__.split("+")[0]
    aten = torch._C._get_max_operator_version()
    if (version, SCHEMA_VERSION, aten) != ("2.13.0", (8, 20), 10):
        raise RuntimeError(f"unexpected Torch declaration source {version}, {SCHEMA_VERSION}, {aten}")
    db = {}
    for op in torch._C._jit_get_all_schemas():
        namespace, name = op.name.split("::", 1)
        key = f"torch.ops.{namespace}.{name}.{op.overload_name or 'default'}"
        if key in db:
            raise ValueError("duplicate dispatcher declaration " + key)
        db[key] = dict(signature=str(op), mutable=op.is_mutable,
                       inputs=list(map(formal, op.arguments)), outputs=list(map(formal, op.returns)))
    body = json.dumps(dict(torch=version, export=SCHEMA_VERSION, aten=aten, operators=db),
                      separators=(",", ":"), sort_keys=True)
    if ')TSPC"' in body:
        raise ValueError("unexpected raw literal delimiter in dispatcher declaration")
    Path(sys.argv[1]).write_text('R"TSPC(' + body + ')TSPC"\n')


if __name__ == "__main__":
    main()
