"""Use pinned upstream check operations as independent expectations."""
from hashlib import sha256
import math
import re
import subprocess

FINGERPRINT = "191e92d5b276f431e7516442d1c3c952cb3c2a244fe7c7637566d87587013af6"
CHECK = re.compile(r'^\s*"(check\.expect_\w+)"\(([^)]*)\)(.*?) : \((.*?)\) -> \(\)$')


def fixtures(args):
    folder = args.source / "stablehlo/tests/interpret"
    sources = sorted(folder.glob("*.mlir"))
    signature = sha256()
    for path in sources:
        signature.update(path.name.encode() + b"\0" + sha256(path.read_bytes()).digest())
    assert signature.hexdigest() == FINGERPRINT and len(sources) == 102
    for path in sources:
        raw = subprocess.check_output([args.tools / "stablehlo-opt", path, "--mlir-print-op-generic",
                                       "--split-input-file"], text=True)
        for i, block in enumerate(raw.split("// -----")):
            if not block.strip():
                continue
            row = dict(id=f"{path.stem}/{i}", upstream=sha256(block.encode()).hexdigest())
            if '"interpreter.' in block or '"check.expect_' not in block:
                row["requires"] = "interpreter runtime" if '"interpreter.' in block else "external observations"
                yield row
                continue
            checks, body, values, types = [], [], [], []
            for line in block.splitlines():
                if '"check.' not in line:
                    body.append(line)
                    continue
                match = CHECK.fullmatch(line)
                assert match and line.startswith("    ") and not line.startswith("     "), row["id"]
                checks.append(line.strip())
                values.extend(match[2].split(", "))
                types.extend(match[4].split(", "))
            assert len(types) == len(values) > 0 and len(checks) == block.count('"check.')
            program = "\n".join(body)
            assert program.count("function_type = () -> ()") == program.count('"func.return"() : () -> ()') == 1
            typ = "(" + ", ".join(types) + ")"
            program = re.sub(r'function_type = \(\) -> \(\), sym_name = "[^"]+"',
                             f'function_type = () -> {typ}, sym_name = "main"', program)
            program = program.replace('"func.return"() : () -> ()',
                                      '"func.return"(' + ", ".join(values) + ") : " + typ + " -> ()")
            assert program.count('sym_name = "main"') == 1
            yield dict(row, checks=checks, program=program, bindings=values)


def payload(typ, v):
    shape = re.fullmatch(r'tensor<((?:\d+x)*)(.+)>', typ)
    dims = [int(k) for k in shape[1].split("x") if k]
    t = shape[2]
    names = {"i1": ("bool", 1), "bf16": ("bfloat16", 16), "complex<f32>": ("complex64", 64),
             "complex<f64>": ("complex128", 128)}
    if t in names:
        name, bits = names[t]
    else:
        ty = re.fullmatch(r'(ui|i|f)(\d+)(.*)', t)
        bits = int(ty[2])
        name = {"ui": "uint", "i": "int", "f": "float"}[ty[1]] + ty[2]
        if ty[3]:
            name += "_" + ty[3].lower()
    if v.get("dtype") != name or v.get("shape") != dims:
        raise ValueError(f"type differs from {typ}")
    raw = bytes.fromhex(v["bytes"])
    if len(raw) != math.prod(dims) * ((bits + 7) // 8):
        raise ValueError("tensor length differs")
    if bits == 1:
        if any(b > 1 for b in raw):
            raise ValueError("invalid predicate")
    elif bits < 8:
        raw = bytes(x & ((1 << bits) - 1) for x in raw)
    return 'dense<"0x' + raw.hex() + '"> : ' + typ


def judge(args, checks, actual):
    # Keep the checked constants, comparison kind and tolerance unmodified.
    # Only replace values produced by the subject with their observed bits.
    body = ["func.func @main() {"]
    cursor = 0
    for line in checks:
        match = CHECK.fullmatch(line)
        bound = []
        for typ in match[4].split(", "):
            if cursor == len(actual):
                return "missing value"
            try:
                literal = payload(typ, actual[cursor])
            except (ValueError, KeyError) as error:
                return str(error)
            bound.append(f"%v{cursor}")
            body.append(f"  %v{cursor} = stablehlo.constant {literal}")
            cursor += 1
        body.append(line[:match.start(2)] + ", ".join(bound) + line[match.end(2):])
    if cursor != len(actual):
        return "extra value"
    result = subprocess.run([args.tools / "stablehlo-translate", "--interpret"],
                            input="\n".join([*body, "return", "}"]), text=True, capture_output=True)
    if result.returncode:
        return result.stderr[:360] or "failed check"
    return None
