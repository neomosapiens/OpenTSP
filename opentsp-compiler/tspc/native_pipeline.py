"""Preserve ordered StableHLO cuts across native legalization in one clock domain."""

from hashlib import sha256
import re
from .contracts import CompilationError
from ._links import verify_links


_MESH_AXES = frozenset(("tp", "ep", "cp", "dp"))
_MESH_KEYS = frozenset(("sym_name", "sym_visibility", "axes", "chips"))


def _extract_mesh_properties(ir, op):
    """Parse inherent `<{...}>` properties from generic `tsp_part.mesh` assembly."""
    asm = op.operation.get_asm(print_generic_op_form=True)
    prefix = '"tsp_part.mesh"()'
    if not asm.startswith(prefix):
        raise CompilationError("UnsupportedSignature", "partition", "invalid tsp_part.mesh form")
    rest = asm[len(prefix) :].lstrip()
    if not rest.startswith("<{"):
        raise CompilationError(
            "UnsupportedSignature", "partition", "tsp_part.mesh requires properties dictionary"
        )
    # Track balanced braces respecting quoted strings and escapes (no regex field scraping).
    depth = 0
    in_str = False
    esc = False
    end = None
    for idx in range(1, len(rest)):
        ch = rest[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    if end is None or end >= len(rest) or rest[end] != ">":
        raise CompilationError(
            "UnsupportedSignature", "partition", "malformed tsp_part.mesh properties"
        )
    try:
        attr = ir.Attribute.parse(rest[1:end])
    except Exception as error:
        raise CompilationError(
            "UnsupportedSignature", "partition", f"invalid tsp_part.mesh properties: {error}"
        ) from error
    if not isinstance(attr, ir.DictAttr):
        raise CompilationError(
            "UnsupportedSignature", "partition", "tsp_part.mesh properties must be a dictionary"
        )
    return attr


def _validate_mesh_op(ir, op, seen_names):
    """Validate a top-level `tsp_part.mesh` op against `PartOps.td` and `MeshOp::verify()`."""
    if len(op.operation.operands) or len(op.operation.results) or len(op.operation.regions):
        raise CompilationError(
            "UnsupportedSignature", "partition", "tsp_part.mesh takes no operands, results, or regions"
        )
    if len(op.operation.attributes):
        raise CompilationError(
            "UnsupportedSignature", "partition", "unexpected discardable attributes on tsp_part.mesh"
        )
    props = _extract_mesh_properties(ir, op)
    keys = {na.name for na in props}
    if not (keys <= _MESH_KEYS) or "sym_name" not in keys or "axes" not in keys:
        raise CompilationError(
            "UnsupportedSignature", "partition", "invalid tsp_part.mesh property keys"
        )
    sym_name = props["sym_name"]
    if not isinstance(sym_name, ir.StringAttr) or not sym_name.value or sym_name.value in seen_names:
        raise CompilationError(
            "UnsupportedSignature", "partition", "tsp_part.mesh requires unique nonempty sym_name"
        )
    seen_names.add(sym_name.value)
    if "sym_visibility" in props and not isinstance(props["sym_visibility"], ir.StringAttr):
        raise CompilationError(
            "UnsupportedSignature", "partition", "tsp_part.mesh sym_visibility must be a string"
        )
    axes_attr = props["axes"]
    if not isinstance(axes_attr, ir.ArrayAttr) or not len(axes_attr):
        raise CompilationError(
            "UnsupportedSignature", "partition", "tsp_part.mesh requires a non-empty axes array"
        )
    seen_axes = set()
    product = 1
    for entry in axes_attr:
        if not isinstance(entry, ir.DictAttr):
            raise CompilationError(
                "UnsupportedSignature", "partition", "tsp_part.mesh axis entry must be a dictionary"
            )
        ekeys = {na.name for na in entry}
        if ekeys != {"name", "size"}:
            raise CompilationError(
                "UnsupportedSignature", "partition", "tsp_part.mesh axis entry requires name and size"
            )
        ax_name, ax_size = entry["name"], entry["size"]
        if (
            not isinstance(ax_name, ir.StringAttr)
            or ax_name.value not in _MESH_AXES
            or ax_name.value in seen_axes
        ):
            raise CompilationError(
                "UnsupportedSignature", "partition", "invalid or duplicate tsp_part.mesh axis name"
            )
        if not isinstance(ax_size, ir.IntegerAttr) or isinstance(ax_size, ir.BoolAttr) or ax_size.value < 1:
            raise CompilationError(
                "UnsupportedSignature", "partition", "tsp_part.mesh axis size must be integer >= 1"
            )
        seen_axes.add(ax_name.value)
        product *= int(ax_size.value)
    if "chips" in props:
        chips_attr = props["chips"]
        if not isinstance(chips_attr, ir.DenseI64ArrayAttr):
            raise CompilationError(
                "UnsupportedSignature", "partition", "tsp_part.mesh chips must be DenseI64ArrayAttr"
            )
        chips = list(chips_attr)
        if len(chips) != product or any(c < 0 for c in chips) or len(set(chips)) != len(chips):
            raise CompilationError(
                "UnsupportedSignature",
                "partition",
                "tsp_part.mesh chips must be unique non-negative ints matching axis product",
            )


def _validate_logical_module(ir, ctx, module):
    """Allow only top-level schema-verified `tsp_part.mesh` alongside registered ops."""
    seen_meshes = set()

    def walk(ops, *, top_level):
        for op in ops:
            name = op.operation.name
            if name == "tsp_part.mesh":
                if not top_level:
                    raise CompilationError(
                        "UnsupportedSignature",
                        "partition",
                        "tsp_part.mesh is only allowed at module scope",
                    )
                _validate_mesh_op(ir, op, seen_meshes)
                continue
            if not ctx.is_registered_operation(name):
                raise CompilationError(
                    "UnsupportedSignature",
                    "partition",
                    f"unregistered operation {name!r}",
                )
            for region in op.operation.regions:
                for block in region.blocks:
                    walk(block.operations, top_level=False)

    walk(module.body.operations, top_level=True)


class TilePlan:
    """One-shot translation of canonical tensor IR to a linked system.

    The v1 tensor wrapper has exactly one physical launch group. Within
    lowering only, use its propagated stage attribute to carry the originating
    instruction ordinal. Restore group zero before the native scheduler.
    """

    def __init__(self, config):
        self.config = config
        self.plan = {}

    def annotate(self, text):
        if self.plan:
            raise CompilationError("InvariantViolation", "partition", "duplicate launch group")
        return self._rewrite(text, True)

    def bind(self, text):
        return self._rewrite(text, False)

    def _rewrite(self, text, logical):
        from mlir import ir
        from mlir.dialects import stablehlo

        with ir.Context() as ctx:
            stablehlo.register_dialect(ctx)
            if logical:
                # Parse with strict dialects first when no top-level mesh is present so pure
                # frontend unknown/malformed ops raise native MLIRError diagnostics.
                ctx.allow_unregistered_dialects = False
                try:
                    module = ir.Module.parse(text)
                except ir.MLIRError as strict_err:
                    with ir.Context() as mesh_ctx:
                        stablehlo.register_dialect(mesh_ctx)
                        mesh_ctx.allow_unregistered_dialects = True
                        try:
                            module = ir.Module.parse(text)
                        except ir.MLIRError:
                            raise strict_err
                        if not any(
                            op.operation.name == "tsp_part.mesh"
                            for op in module.body.operations
                        ):
                            raise strict_err
                        _validate_logical_module(ir, mesh_ctx, module)
                        module.operation.verify()
                        return self._annotate_or_bind(ir, module, logical, text)
                module.operation.verify()
                return self._annotate_or_bind(ir, module, logical, text)
            ctx.allow_unregistered_dialects = True
            module = ir.Module.parse(text)
            return self._annotate_or_bind(ir, module, logical, text)

    def _annotate_or_bind(self, ir, module, logical, text):
        name = "main" if logical else "tile"
        (entry,) = [
            op
            for op in module.body.operations
            if op.operation.name == "func.func"
            and ir.StringAttr(op.attributes["sym_name"]).value == name
        ]
        (block,) = entry.regions[0].blocks
        *ops, ret = block.operations
        if ret.operation.name != "func.return":
            raise CompilationError(
                "UnsupportedSignature", "partition", "single tensor return required"
            )

        def number(n):
            return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), n)

        if logical:
            if len(ops) < self.config.ranks:
                raise CompilationError(
                    "PlanningUnresolved", "partition", "fewer operations than stages"
                )
            values = {v: -1 for v in block.arguments}
            rows = []
            for i, op in enumerate(ops):
                if "tsp_part.chip" in op.attributes:
                    raise CompilationError(
                        "ConflictingConstraints", "partition", "explicit pin"
                    )
                rows.append(
                    dict(op=op.operation.name, parents=[values[v] for v in op.operands])
                )
                values.update(dict.fromkeys(op.results, i))
                op.attributes["tsp_part.stage"] = number(i)
            self.plan.update(
                operations=rows,
                canonical=sha256(text.encode()).hexdigest(),
                returns=[values[v] for v in ret.operands],
            )
        else:
            rows = self.plan["operations"]
            counts = [0] * len(rows)
            origins = {}
            for op in ops:
                if "tsp_part.stage" not in op.attributes:
                    raise CompilationError(
                        "PlanningUnresolved",
                        "partition",
                        "missing native origin",
                        operation=op.operation.name,
                    )
                i = ir.IntegerAttr(op.attributes["tsp_part.stage"]).value
                if not 0 <= i < len(rows):
                    raise CompilationError("InvariantViolation", "partition", "invalid origin")
                origins[op] = i
                counts[i] += 1
            # Do not allocate a rank solely to an erased view or literal.
            active = [
                i for i, n in enumerate(counts) if n and rows[i]["op"] != "stablehlo.constant"
            ]
            if len(active) < self.config.ranks:
                raise CompilationError(
                    "PlanningUnresolved", "partition", "insufficient live operators"
                )
            starts = [
                active[(r * len(active)) // self.config.ranks]
                for r in range(1, self.config.ranks)
            ]
            from bisect import bisect_right

            owners = [bisect_right(starts, i) for i in range(len(rows))]
            for op, i in origins.items():
                op.attributes["tsp_part.chip"] = number(owners[i])
                op.attributes["tsp_part.stage"] = number(0)
            self.plan.update(owners=owners, lowered=counts)
        return module.operation.get_asm(print_generic_op_form=True)

    def inspect(self, template, texts, target):
        m = template.manifest
        if len(texts) != self.config.ranks or any(
            not re.search(r"VXM\[|MXM\[|SXM\[", text) for text in texts
        ):
            raise CompilationError("PlanningUnresolved", "link", "empty compute stage")
        receives, peak = verify_links(texts, m["topology"], target.c2c, m.get("link_dispatch"))
        if len(receives) != m["plane_hops"] or not receives:
            raise CompilationError("PlanningUnresolved", "link", "missing physical transfers")
        self.plan.update(
            topology=m["topology"],
            link_dispatch=m.get("link_dispatch"),
            receives=receives,
            peak_fifo=peak,
            schedule=m["timing_table"]["schedule_end"],
        )
