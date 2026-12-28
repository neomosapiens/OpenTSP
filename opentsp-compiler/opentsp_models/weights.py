"""Bind a checkpoint to the resident tensors of a decoder module (opentsp_models.decoder_module), by the symbols the
lowering gives them (`l<i>_<name>`, `lnf_g`, `lnf_b`, `wte` / `lm_head`), plus the host's embedding tables.

The layout of each tensor is the L0 argument's: matrices [out, in] f16 (HF GPT-2's Conv1D weights are [in, out] and
are transposed), vectors f32, KV pools [slots, kv_dim] f16 zeros.
"""
import json
import os
import sys

import numpy as np


def _check_host_helper_allowed(op_name):
    obs = sys.modules.get("opentsp_adapters.observer")
    if obs is not None and obs._is_model_helper_disallowed():
        obs._raise_host_math(op_name)


def _f16(a):
    out = np.ascontiguousarray(a.astype(np.float16))
    if not np.isfinite(out).all():
        raise ValueError("checkpoint tensor has values outside binary16")
    return out


def _no_duplicate_json_pairs(pairs, context):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"{context} holds duplicate key {key}")
        obj[key] = value
    return obj


def _check_shard_path_within_root(root, shard_name):
    """Verify a shard filename resolves to a regular file strictly inside `root` (no traversal or escaping symlinks)."""
    if (
        not isinstance(shard_name, str)
        or not shard_name
        or shard_name in (".", "..")
        or os.path.basename(shard_name) != shard_name
        or "/" in shard_name
        or "\\" in shard_name
    ):
        raise ValueError("checkpoint index names a file outside the checkpoint")
    real_root = os.path.realpath(root)
    candidate = os.path.join(root, shard_name)
    real_file = os.path.realpath(candidate)
    if os.path.commonpath([real_root, real_file]) != real_root:
        raise ValueError(f"checkpoint shard {shard_name} escapes the checkpoint directory")
    if not os.path.isfile(real_file):
        raise ValueError(f"checkpoint shard {shard_name} is missing or not a regular file")
    return real_file


def _check_safetensors_unique_keys(path):
    """Verify a safetensors header has a bounded size, no duplicate physical entries, and valid tensor shapes."""
    import struct
    name = os.path.basename(path)
    with open(path, "rb") as source:
        file_size = os.fstat(source.fileno()).st_size
        if file_size < 8:
            raise ValueError(f"checkpoint shard {name} has a truncated header")
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError(f"checkpoint shard {name} has a truncated header")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > file_size - 8:
            raise ValueError(f"checkpoint shard {name} has invalid header length {header_len}")
        header_bytes = source.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"checkpoint shard {name} has a truncated header")
    header = json.loads(
        header_bytes.decode("utf-8"),
        object_pairs_hook=lambda pairs: _no_duplicate_json_pairs(pairs, f"checkpoint shard {name}"),
    )
    if not isinstance(header, dict):
        raise ValueError(f"checkpoint shard {name} header is not a JSON object")
    for key, meta in header.items():
        if key == "__metadata__":
            if not isinstance(meta, dict):
                raise ValueError(f"checkpoint shard {name} has invalid __metadata__")
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"checkpoint shard {name} entry {key} metadata is not an object")
        shape = meta.get("shape")
        if not isinstance(shape, list) or not all(type(dim) is int and dim >= 0 for dim in shape):
            raise ValueError(f"checkpoint shard {name} entry {key} has invalid shape {shape!r}")
    return header


def _validate_checkpoint_index_and_headers(root, prefix=""):
    """Validate checkpoint index and physical safetensors headers strictly before opening framework handles.

    Returns (files, actual_raw_shards) where `actual_raw_shards` maps raw tensor keys to shard basenames.
    """
    from glob import glob
    index = os.path.join(root, "model.safetensors.index.json")
    single = os.path.join(root, "model.safetensors")
    expected_raw = None
    if os.path.exists(index):
        with open(index, encoding="utf-8") as source:
            index_doc = json.load(
                source,
                object_pairs_hook=lambda pairs: _no_duplicate_json_pairs(pairs, "checkpoint index"),
            )
        if not isinstance(index_doc, dict) or not isinstance(index_doc.get("weight_map"), dict):
            raise ValueError("checkpoint index must contain a weight_map object")
        table = index_doc["weight_map"]
        expected_raw = {}
        expected_stripped = set()
        for raw_key, shard_name in table.items():
            if not isinstance(raw_key, str) or not isinstance(shard_name, str):
                raise ValueError("checkpoint index weight_map must map strings to filenames")
            _check_shard_path_within_root(root, shard_name)
            expected_raw[raw_key] = shard_name
            stripped = raw_key.removeprefix(prefix)
            if stripped in expected_stripped:
                raise ValueError(f"checkpoint index holds {stripped} more than once")
            expected_stripped.add(stripped)
        names = sorted(set(expected_raw.values()))
        files = [os.path.join(root, name) for name in names]
    else:
        raw_files = [single] if os.path.exists(single) else sorted(glob(os.path.join(root, "*.safetensors")))
        for fpath in raw_files:
            _check_shard_path_within_root(root, os.path.basename(fpath))
        files = raw_files

    actual_raw = {}
    seen_stripped = set()
    for file in files:
        shard_name = os.path.basename(file)
        _check_shard_path_within_root(root, shard_name)
        header = _check_safetensors_unique_keys(file)
        for key in header:
            if key == "__metadata__":
                continue
            if key in actual_raw:
                raise ValueError(f"checkpoint holds {key} more than once")
            name = key.removeprefix(prefix)
            if name in seen_stripped:
                raise ValueError(f"checkpoint holds {name} more than once")
            actual_raw[key] = shard_name
            seen_stripped.add(name)

    if expected_raw is not None:
        if set(expected_raw) != set(actual_raw):
            raise ValueError("checkpoint index and files name different tensors")
        mismatched = sorted(key for key, shard in expected_raw.items() if actual_raw[key] != shard)
        if mismatched:
            sample = ", ".join(
                f"{key}: index={expected_raw[key]} actual={actual_raw[key]}" for key in mismatched[:4]
            )
            raise ValueError(f"checkpoint index maps tensors to wrong shards: {sample}")
    return files, actual_raw


class _Checkpoint:
    """The tensors of a checkpoint directory. A tensor that the model does not use is an error, because it shows
    that the checkpoint holds another model: an adapter, extra layers, or the pieces of a quantized matrix."""

    FLOATS = ("F16", "BF16", "F32", "F64")

    def __init__(self, root, prefix=""):
        from safetensors import safe_open
        files, _ = _validate_checkpoint_index_and_headers(root, prefix=prefix)
        self.prefix, self.where, self.used = prefix, {}, set()
        for file in files:
            handle = safe_open(file, "pt")
            for key in handle.keys():
                name = key.removeprefix(prefix)
                if name in self.where:
                    raise ValueError(f"checkpoint holds {name} more than once")
                self.where[name] = (handle, key)

    def __call__(self, name):
        if name not in self.where:
            raise ValueError(f"checkpoint has no tensor {name}")
        handle, key = self.where[name]
        dtype = handle.get_slice(key).get_dtype()
        if dtype not in self.FLOATS:
            raise ValueError(f"checkpoint tensor {name} has type {dtype}: quantized checkpoints are unsupported")
        self.used.add(name)
        return handle.get_tensor(key).float().numpy()       # bf16 -> f32 is exact

    __getitem__ = __call__

    def __contains__(self, name):
        return name in self.where

    def finish(self, tied=None, inert=(), apart=()):
        """Refuse what was not read. `tied` names (copy, original): a stored copy has to equal the original. Names
        that end with one of `inert`, or start with one of `apart`, are parts that the model does not compute."""
        if tied is not None and tied[0] in self.where and not np.array_equal(self(tied[0]), self(tied[1])):
            raise ValueError(f"checkpoint ties {tied[0]} to {tied[1]} but stores different values")
        extra = sorted(name for name in set(self.where) - self.used
                       if not name.endswith(tuple(inert)) and not name.startswith(tuple(apart)))
        if extra:
            raise ValueError(f"checkpoint has {len(extra)} tensors that the model does not use: " + ", ".join(extra[:4]))


def plain(name, tensor):
    """A stored tensor that holds numbers as they are. The integers or 8-bit floats of a quantized matrix mean nothing
    without their scale."""
    import torch
    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"checkpoint tensor {name} has type {tensor.dtype} without a scale that this loader knows")
    return tensor.float()


def shaped(tensor, shape, what):
    """`tensor` in `shape`, which may differ from the stored shape in axes of size 1 only."""
    if [n for n in tensor.shape if n != 1] != [n for n in shape if n != 1]:
        raise ValueError(f"checkpoint tensor of {what} has shape {list(tensor.shape)}, and the config gives {list(shape)}")
    return tensor.reshape(shape)


def first_experts(tensor, spec, what):
    """The entries of the experts that `spec` keeps, of a tensor with one entry for each stored expert."""
    if spec.stored_experts and tensor.shape[0] != spec.stored_experts:
        raise ValueError(f"checkpoint tensor of {what} has {tensor.shape[0]} experts, and the config {spec.stored_experts}")
    return tensor[:spec.experts]


def fitting(weights, shapes):
    """The weights, after a check that each has the shape of its argument, was finite in the checkpoint and still is in
    the model's type."""
    for name, value in weights.items():
        if list(value.shape) != list(shapes[name]):
            raise ValueError(f"checkpoint weight {name} has shape {list(value.shape)}, and the config gives {list(shapes[name])}")
        if not np.isfinite(value).all():
            raise ValueError(f"checkpoint weight {name} does not fit in {value.dtype}")
    return weights


def refuse_unread(keys, read, prefixes, layers, spec, modules=(), apart=()):
    """Refuse a tensor that nobody read and that belongs to a loaded layer (`layers`), to one of `modules`, or to a layer
    or an expert that the configuration does not have: an adapter, a bias, the scale of a quantized matrix, or another
    model. The layers and experts that a slice leaves out are fine, and so is a name that contains one of `apart`."""
    stems = tuple(f"{prefix}layers." for prefix in prefixes)
    loaded = tuple(f"{prefix}layers.{layer}." for prefix in prefixes for layer in layers)
    named = tuple(f"{prefix}{module}." for prefix in prefixes for module in modules)

    def index(text):
        digits = text.partition(".")[0]
        return int(digits) if digits.isdigit() else -1

    def unexpected(key):
        if key in read or key.endswith("rotary_emb.inv_freq") or any(part in key for part in apart):
            return False
        layer = max((index(key.removeprefix(stem)) for stem in stems if key.startswith(stem)), default=-1)
        expert = index(key.partition(".experts.")[2])
        if spec.stored_layers and layer >= spec.stored_layers or spec.stored_experts and expert >= spec.stored_experts:
            return True
        return key.startswith(named) or key.startswith(loaded) and expert < spec.experts
    extra = sorted(filter(unexpected, keys))
    if extra:
        raise ValueError(f"checkpoint has {len(extra)} tensors that the model does not use: " + ", ".join(extra[:4]))


def tied_head(get, resolve, tied, head, embedding):
    """The output matrix. Only a model with a tied head takes the embedding, and a copy stored with it has to be equal."""
    if not tied:
        return get(head)
    matrix = get(embedding)
    if resolve(head) is not None and not np.array_equal(get(head), matrix):
        raise ValueError(f"checkpoint ties {head} to {embedding} but stores different values")
    return matrix


def _gpt2(raw, s):
    f16 = _f16
    f32 = lambda a: np.ascontiguousarray(a.astype(np.float32))   # noqa: E731
    res = {}
    for l in range(s.layers):
        p, q = f"h.{l}.", f"l{l}_"
        res.update({q + "ln1_g": f32(raw[p + "ln_1.weight"]), q + "ln1_b": f32(raw[p + "ln_1.bias"]),
                    q + "ln2_g": f32(raw[p + "ln_2.weight"]), q + "ln2_b": f32(raw[p + "ln_2.bias"]),
                    q + "wqkv": f16(raw[p + "attn.c_attn.weight"].T), q + "bqkv": f32(raw[p + "attn.c_attn.bias"]),
                    q + "wo": f16(raw[p + "attn.c_proj.weight"].T), q + "bo": f32(raw[p + "attn.c_proj.bias"]),
                    q + "wup": f16(raw[p + "mlp.c_fc.weight"].T), q + "bup": f32(raw[p + "mlp.c_fc.bias"]),
                    q + "wdown": f16(raw[p + "mlp.c_proj.weight"].T), q + "bdown": f32(raw[p + "mlp.c_proj.bias"])})
    res.update(lnf_g=f32(raw["ln_f.weight"]), lnf_b=f32(raw["ln_f.bias"]), wte=f16(raw["wte.weight"]))
    embed = dict(wte=f16(raw["wte.weight"]), wpe=f16(raw["wpe.weight"]))
    return res, embed


def _llama(get, s, tied):
    """Llama / Qwen2 / Qwen3 (HF names; Linear weights are already [out, in])."""
    f16 = _f16
    f32 = lambda a: np.ascontiguousarray(a.astype(np.float32))   # noqa: E731
    res = {}
    for l in range(s.layers):
        p, q = f"model.layers.{l}.", f"l{l}_"
        qkv = [get(p + f"self_attn.{n}_proj.weight") for n in ("q", "k", "v")]
        res.update({q + "ln1_g": f32(get(p + "input_layernorm.weight")), q + "ln2_g": f32(get(p + "post_attention_layernorm.weight")),
                    q + "wqkv": f16(np.concatenate(qkv)), q + "wo": f16(get(p + "self_attn.o_proj.weight")),
                    q + "wgate": f16(get(p + "mlp.gate_proj.weight")), q + "wup": f16(get(p + "mlp.up_proj.weight")),
                    q + "wdown": f16(get(p + "mlp.down_proj.weight"))})
        if s.qkv_bias:
            res[q + "bqkv"] = f32(np.concatenate([get(p + f"self_attn.{n}_proj.bias") for n in ("q", "k", "v")]))
        if s.qk_norm:
            res[q + "q_norm"] = f32(get(p + "self_attn.q_norm.weight"))
            res[q + "k_norm"] = f32(get(p + "self_attn.k_norm.weight"))
    res["lnf_g"] = f32(get("model.norm.weight"))
    emb = get("model.embed_tokens.weight")              # f32 (bf16 checkpoints convert exactly)
    if tied:
        res["wte"] = f16(emb)
    else:
        res["lm_head"] = f16(get("lm_head.weight"))
    return res, dict(wte_f32=np.ascontiguousarray(emb.astype(np.float32)))


def residents(model, s, slots):
    """(residents {symbol: array}, embedding tables {wte, wpe}) of checkpoint directory `model` for spec `s`."""
    with open(os.path.join(model, "config.json")) as source:
        kind = json.load(source)["model_type"]
    if kind == "gpt2":
        raw = _Checkpoint(model, "transformer.")
        res, embed = _gpt2(raw, s)
        raw.finish(("lm_head.weight", "wte.weight"), (".attn.bias", ".attn.masked_bias"))   # causal masks
    elif kind in ("llama", "qwen2", "qwen3", "mistral"):
        get = _Checkpoint(model)
        res, embed = _llama(get, s, s.tied_head)
        get.finish(("lm_head.weight", "model.embed_tokens.weight") if s.tied_head else None,
                   ("rotary_emb.inv_freq",))        # derived from the config
    else:
        raise NotImplementedError(f"tspc weights: {kind}")
    for l in range(s.layers):
        res[f"l{l}_kpool"] = np.zeros((slots, s.kv_dim), np.float16)
        res[f"l{l}_vpool"] = np.zeros((slots, s.kv_dim), np.float16)
    return res, embed


def embed_row(embed, token, position):
    """The host's embedding of one row, f32 (GPT-2: the f16 tables added in f32; Llama/Qwen: the table's row), as
    [hidden]."""
    _check_host_helper_allowed("opentsp_models.weights.embed_row")
    if "wte_f32" in embed:
        return embed["wte_f32"][token]
    x = embed["wte"][token].astype(np.float32)
    if "wpe" in embed:
        x = x + embed["wpe"][position].astype(np.float32)
    return x


def rope_rows(s, position):
    """The host's rotations of one position for opentsp.rope: (cos_q, sin_q, cos_k, sin_k), each [heads * D] f32,
    per head cos(p w_j) on both halves and -sin(p w_j) / +sin(p w_j) on the first / second half, with HF's
    w_j = 1 / theta^(2j / D) (inv_freq in f32, the angle p w_j in f32)."""
    _check_host_helper_allowed("opentsp_models.weights.rope_rows")
    D = s.head_dim
    j = np.arange(0, D, 2, dtype=np.int64).astype(np.float32)
    inv = (np.float32(1.0) / (np.float32(s.rope_theta) ** (j / np.float32(D)))).astype(np.float32)
    ang = (np.float32(position) * inv).astype(np.float32)
    c, si = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    cos_h, sin_h = np.concatenate([c, c]), np.concatenate([-si, si])
    return (np.tile(cos_h, s.heads), np.tile(sin_h, s.heads), np.tile(cos_h, s.kv_heads), np.tile(sin_h, s.kv_heads))


def row_inputs(s, embed, token, position):
    """The row data of one row, in the decoder module's argument order: x, then the rope rows when the model has them."""
    _check_host_helper_allowed("opentsp_models.weights.row_inputs")
    out = [embed_row(embed, token, position)]
    if s.positions == "rope":
        out += list(rope_rows(s, position))
    return out


def to_vecs(a, VL=None):
    """A row as VL-lane f32 vectors (the machine's lanes), zero padded (the L1 interface of row data)."""
    from tspc import tile_ref
    VL = VL or tile_ref.VL
    return [np.pad(a[k:k + VL].astype(np.float32), (0, max(0, VL - len(a[k:k + VL])))) for k in range(0, len(a), VL)]


def window_args(slots_seen, pages, VL=None):
    """Paged attention's per-row arguments for a window of `pages` pages: per window position w (16 per page) the
    one-hot f16 vector of its slot and the slot, for the row's visible slots in position order (slots_seen); the
    positions past them get an all-zero one-hot (they add nothing) and slot 0."""
    from tspc import tile_ref
    VL = VL or tile_ref.VL
    C = 16 * pages
    if len(slots_seen) > C:
        raise ValueError(f"paged attention: {len(slots_seen)} visible slots > the window's {C}")
    onehots, slots = [], []
    for w in range(C):
        oh = np.zeros(VL, np.float16)
        if w < len(slots_seen):
            oh[slots_seen[w]] = 1
            slots.append(int(slots_seen[w]))
        else:
            slots.append(0)
        onehots.append(oh)
    return onehots, slots
