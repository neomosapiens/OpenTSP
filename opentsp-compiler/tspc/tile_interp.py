"""An interpreter of tsp_tile (L1) programs with the semantics of `tile_ref` (bit-exact TSP arithmetic).

Input: an L1 module in MLIR generic form (`tspc-opt --tspc-lower-general --mlir-print-op-generic`),
parsed with the MLIR Python bindings (tsp_tile is unregistered on the Python side; the generic form
needs no dialect). `run(module_text, residents, args)` executes `@tile`:
  residents: {symbol: numpy array} (weights as stored; state pools are updated in place by write_row)
  args: the function's arguments (vectors as numpy arrays of 320 lanes, i32 as ints)
and returns the results as numpy arrays.
"""
import numpy as np

from tspc import tile_ref as T

DT = {"f32": np.float32, "f16": np.float16, "e4m3": np.uint8, "i8": np.int8, "i32": np.int32}


def _elem(type_str):
    if "xf8E4M3FN>" in type_str:
        return "e4m3"
    for token in ('i8', 'i32', 'f16'):
        if 'x'+token+'>' in type_str:
            return token
    return 'f32'


def _attr(op, name):
    return op.attributes[name]


def _int(op, name):
    return int(str(_attr(op, name)).split(":")[0].strip())


def _str(op, name):
    return str(_attr(op, name)).strip('"')


def _sym(op, name):
    return str(_attr(op, name)).lstrip("@")


def _i64_array(op, name):
    s = str(_attr(op, name)).strip()
    if ":" not in s:
        return []
    inner = s.split(":", 1)[1].rstrip(">").strip()
    if not inner:
        return []
    return [int(x.strip()) for x in inner.split(",")]


def _canonical_reduce(xs, kind, tree, dt):
    combine = (lambda a, b: T.add(a, b, dt)) if kind == "add" else (lambda a, b: T.maxnum(a, b, dt))
    if tree == "linear":
        acc = xs[0].copy()
        for x in xs[1:]:
            acc = combine(acc, x)
        return acc
    if tree == "balanced":
        cur = [x.copy() for x in xs]
        while len(cur) > 1:
            nxt = [combine(cur[i], cur[i + 1]) for i in range(0, len(cur) - 1, 2)]
            if len(cur) % 2 == 1:
                nxt.append(cur[-1])
            cur = nxt
        return cur[0]
    raise ValueError(f"unsupported reduction tree '{tree}'")


def _scalar(x, t):
    if t == "e4m3":
        if x.startswith("0x"):
            return np.uint8(int(x, 16) & 0xFF)
        return T.to_e4m3(np.array([float(x)], np.float32))[0]
    if x.startswith("0x"):
        return np.frombuffer(int(x, 16).to_bytes(np.dtype(DT[t]).itemsize, "little"), DT[t])[0]
    return DT[t](int(x) if t in ("i8", "i32") else float(x))


def _dense(attr, type_str):
    """A dense vector constant as a numpy array of 320 lanes."""
    s = str(attr)
    inner = s[s.index("dense<") + 6:]
    t = "i1" if "xi1>" in type_str else _elem(type_str)
    if inner.startswith('"0x'):                          # a raw hex blob: little-endian element bytes
        raw = bytes.fromhex(inner[3:inner.index('"', 3)])
        if t == "i1":
            if len(raw) == T.VL:
                return np.frombuffer(raw, np.uint8) != 0
            return np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little")[:T.VL].astype(bool)
        v = np.frombuffer(raw, DT[t]).copy()
        return v if len(v) == T.VL else np.full(T.VL, v[0], DT[t])
    if inner.startswith("["):
        items = [x.strip() for x in inner[1:inner.index("]")].split(",")]
        if t == "i1":
            return np.array([x == "true" for x in items])
        return np.array([_scalar(x, t) for x in items], DT[t])
    val = inner[:inner.index(">")].strip()
    if t == "i1":
        return np.full(T.VL, val == "true")
    return np.full(T.VL, _scalar(val, t), DT[t])


def run(module_text, residents, args, func="tile"):
    from mlir import ir
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(module_text)
        fn = None
        for op in m.body.operations:
            if op.operation.name == "func.func" and str(op.attributes["sym_name"]).strip('"') == func:
                fn = op
        if fn is None:
            raise ValueError(f"no func @{func}")
        block = fn.regions[0].blocks[0]
        slot_spans = {}
        for op in m.body.operations:
            if op.operation.name == "tsp_tile.resident" and "tsp_part.lineage" in op.attributes:
                d = ir.DictAttr(op.attributes["tsp_part.lineage"])
                if "slot_start" in d and "slot_count" in d:
                    slot_spans[str(ir.StringAttr(op.attributes["sym_name"]).value)] = (
                        int(ir.IntegerAttr(d["slot_start"]).value),
                        int(ir.IntegerAttr(d["slot_count"]).value),
                    )
        env = {}
        for a, v in zip(block.arguments, args):
            env[a] = v
        out = None
        for op in block.operations:
            name = op.operation.name
            ins = [env[o] for o in op.operands]
            res_t = str(op.results[0].type) if len(op.results) else ""
            r = None
            rs = None
            if name == "arith.constant":
                r = _dense(op.attributes["value"], res_t)
            elif name in ("arith.addf", "arith.addi"):
                r = T.add(*ins, _elem(res_t))
            elif name in ("arith.subf", "arith.subi"):
                r = T.sub(*ins, _elem(res_t))
            elif name in ("arith.mulf", "arith.muli"):
                r = T.mul(*ins, _elem(res_t))
            elif name == "arith.maxnumf":
                r = T.maxnum(*ins, _elem(res_t))
            elif name == "arith.minnumf":
                r = T.minnum(*ins, _elem(res_t))
            elif name == "arith.negf":
                r = -ins[0]
            elif name == "arith.select":
                r = np.where(ins[0], ins[1], ins[2])
            elif name in ("arith.truncf", "arith.extf", "arith.sitofp", "tsp_tile.convert"):
                r = T.convert(_elem(str(op.operands[0].type)), _elem(res_t), ins[0])
            elif name == "tsp_tile.from_bits":
                r = T.from_bits(ins[0], _elem(res_t))
            elif name == "math.exp":
                r = T.exp(ins[0], _elem(res_t))
            elif name == "math.rsqrt":
                r = T.rsqrt(ins[0], _elem(res_t))
            elif name == "math.tanh":
                r = T.tanh(ins[0], _elem(res_t))
            elif name == "arith.cmpf":
                pred = int(str(op.attributes["predicate"]).split(":")[0].strip())   # 1 oeq, 4 olt (MLIR CmpFPredicate)
                r = {1: ins[0] == ins[1], 4: ins[0] < ins[1], 2: ins[0] > ins[1]}[pred]
            elif name == "arith.andi":
                r = ins[0] & ins[1]
            elif name == "arith.ori":
                r = ins[0] | ins[1]
            elif name == "arith.xori":
                r = ins[0] ^ ins[1]
            elif name == "arith.minsi":
                r = np.minimum(ins[0], ins[1])
            elif name == "arith.maxsi":
                r = np.maximum(ins[0], ins[1])
            elif name == "math.absi":
                r = np.abs(ins[0])
            elif name == "arith.cmpi":
                pred = int(str(op.attributes['predicate']).split(':')[0].strip())
                r = {0: ins[0] == ins[1], 1: ins[0] != ins[1], 2: ins[0] < ins[1],
                     3: ins[0] <= ins[1], 4: ins[0] > ins[1], 5: ins[0] >= ins[1]}[pred]
            elif name == "arith.bitcast":
                r = ins[0].view({'f32': np.float32, 'i32': np.int32}[_elem(res_t)])
            elif name == "math.absf":
                r = np.abs(ins[0])
            elif name == "math.log":
                r = T.log(ins[0], _elem(res_t))
            elif name == "tsp_tile.load":
                tab = residents[_sym(op, "table")]
                tab = tab if tab.ndim == 2 else tab[None]
                row, col, lanes = _int(op, "row"), _int(op, "col"), _int(op, "lanes")
                r = T.vec(tab[row, col:col + lanes], _elem(res_t))
            elif name == "tsp_tile.load_slot":
                tab = residents[_sym(op, "table")]
                col, lanes = _int(op, "col"), _int(op, "lanes")
                r = T.vec(tab[int(ins[0]), col:col + lanes], _elem(res_t))
            elif name == "tsp_tile.matvec":
                w = residents[_sym(op, "weight")]
                row, rows, col, cols = (_int(op, k) for k in ("row", "rows", "col", "cols"))
                r = T.matvec(w[row:row + rows, col:col + cols], ins[0])
            elif name == "tsp_tile.gather_matvec":
                w = residents[_sym(op, "weight")]
                e = int(ins[0])
                er, row, rows, col, cols = (_int(op, k) for k in ("expert_rows", "row", "rows", "col", "cols"))
                r = T.matvec(w[e * er + row:e * er + row + rows, col:col + cols], ins[1])
            elif name == "tsp_tile.matvec_dyn":
                *rows, x = ins
                r = T.matvec(np.stack(rows).astype(x.dtype), x)
            elif name == "tsp_tile.matvec_const":
                matrix = np.array(ir.DenseFPElementsAttr(op.attributes["matrix"]), copy=True)
                r = T.matvec(matrix.astype(np.float16), ins[0])
            elif name == "tsp_tile.write_row":
                v, row = ins[0], int(ins[1])
                sym = _sym(op, "table")
                tab = residents[sym]
                s0, cnt = slot_spans.get(sym, (0, tab.shape[0]))
                loc = row - s0
                if 0 <= loc < cnt:
                    col, lanes = _int(op, "col"), _int(op, "lanes")
                    tab[loc, col:col + lanes] = v[:lanes].astype(tab.dtype)
            elif name in ("tsp_tile.state_load", "tsp_tile.state_store"):
                tab = residents[_sym(op, "table")]
                tab2 = tab.reshape(-1, tab.shape[-1]) if tab.ndim != 2 else tab   # [S * stride, n] view
                k = 1 if name == "tsp_tile.state_store" else 0
                row = int(ins[k]) * _int(op, "stride") + _int(op, "offset")
                lanes = _int(op, "lanes")
                if k == 0:
                    r = T.vec(tab2[row, :lanes], _elem(res_t))
                else:
                    tab2[row, :lanes] = ins[0][:lanes].astype(tab2.dtype)
            elif name == "tsp_tile.shift":
                r = T.shift(ins[0], _int(op, "by"))
            elif name == "tsp_tile.permute":
                r = T.permute(ins[0], [int(x) for x in str(_attr(op, "map")).split(":")[1].strip(" >").split(",")])
            elif name == "tsp_tile.distribute_first":
                r = T.distribute_first(ins[0])
            elif name == "tsp_tile.reduce":
                r = T.reduce(_str(op, "kind"), ins[0], _elem(res_t))
            elif name == "tsp_tile.reduce_bcast":
                r = T.reduce_bcast(_str(op, "kind"), ins[0], _elem(res_t))
            elif name == "tsp_part.all_reduce":
                G = len(_i64_array(op, "chips"))
                V = len(ins) // G
                kind, tree = _str(op, "kind"), _str(op, "tree")
                red = [
                    _canonical_reduce(
                        [ins[g * V + v] for g in range(G)],
                        kind,
                        tree,
                        _elem(str(op.results[v].type)),
                    )
                    for v in range(V)
                ]
                rs = [red[v].copy() for _ in range(G) for v in range(V)]
            elif name == "tsp_part.reduce_scatter":
                G = len(_i64_array(op, "chips"))
                V = len(op.results)
                kind, tree = _str(op, "kind"), _str(op, "tree")
                rs = [
                    _canonical_reduce(
                        [ins[g * V + v] for g in range(G)],
                        kind,
                        tree,
                        _elem(str(op.results[v].type)),
                    )
                    for v in range(V)
                ]
            elif name == "tsp_part.all_gather":
                G = len(_i64_array(op, "chips"))
                V = len(ins)
                rs = [ins[v].copy() for _ in range(G) for v in range(V)]
            elif name == "tsp_part.all_to_all":
                G = len(_i64_array(op, "chips"))
                if G <= 0:
                    raise ValueError("all_to_all requires at least one chip")
                if len(op.results) != len(ins):
                    raise ValueError(f"all_to_all IO arity mismatch: {len(ins)} vs {len(op.results)}")
                if "counts" in op.attributes:
                    counts = _i64_array(op, "counts")
                    if len(counts) != G * G or any(c < 0 for c in counts) or sum(counts) != len(ins):
                        raise ValueError("invalid all_to_all counts")
                    in_off = [0] * (G * G)
                    out_off = [0] * (G * G)
                    ic = oc = 0
                    for src in range(G):
                        for dst in range(G):
                            in_off[src * G + dst] = ic
                            ic += counts[src * G + dst]
                    for dst in range(G):
                        for src in range(G):
                            out_off[dst * G + src] = oc
                            oc += counts[src * G + dst]
                    rs = [None] * len(ins)
                    for src in range(G):
                        for dst in range(G):
                            c = counts[src * G + dst]
                            ib = in_off[src * G + dst]
                            ob = out_off[dst * G + src]
                            for k in range(c):
                                rs[ob + k] = ins[ib + k].copy()
                else:
                    if len(ins) % (G * G) != 0:
                        raise ValueError("all_to_all arity must be divisible by G*G")
                    K = len(ins) // (G * G)
                    rs = [None] * len(ins)
                    for src in range(G):
                        for dst in range(G):
                            for k in range(K):
                                rs[(dst * G + src) * K + k] = ins[(src * G + dst) * K + k].copy()
                if any(x is None for x in rs):
                    raise ValueError("all_to_all produced incomplete output")
            elif name == "func.return":
                out = ins
                break
            else:
                raise NotImplementedError(name)
            if rs is not None:
                for res_val, arr in zip(op.results, rs):
                    env[res_val] = arr
            elif r is not None:
                env[op.results[0]] = r
        return out
