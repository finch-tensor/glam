"""Find the format of each alias of a Glam IR function, given its runtime
arguments.

Tensors have the formats declared after the function, or recorded by the
passes which add them, and scalar arguments the ftypes of the runtime
arguments. Other scalars take no declared format. The element type of a scalar
is that of the first statement which defines it, so it depends on the element
types of the arguments. Its fill is the init of the reductions into it, so
that they start from it, and zero otherwise.
"""

from __future__ import annotations

from finch.algebra import FType, fixpoint_type, init_value, np_dtype

from ...ir.core_nodes import Alias, Einsum, Function
from ...ir.formats import fiber_ftype
from ..passes import Pass, GlamPassContext
from ..utils import element_type, reduced_idxs


class ScalarFormatAnalysis(Pass[Function]):
    """Pass that records the format of each alias of the function."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        if context.args is None:
            raise ValueError("ScalarFormatAnalysis needs runtime arguments")
        formats = context.formats
        types: dict[Alias, FType] = {
            alias: fmt.element_type for alias, fmt in formats.items()
        }
        # Scalar arguments have no declared format, so they take the ftypes
        # of the runtime arguments.
        scalar_args = {
            alias: arg.ftype
            for alias, arg in zip(program.args, context.args, strict=True)
            if alias not in formats
        }
        types |= {alias: ftype.element_type for alias, ftype in scalar_args.items()}
        known = formats.keys() | scalar_args.keys()
        scalars: set[Alias] = set()
        inits: dict[Alias, set] = {}
        # Blocks are visited in reverse postorder, so a scalar is typed before
        # the blocks which read it.
        for block in context.cfg.reverse_postorder():
            for statement in block.statements:
                if not isinstance(statement, Einsum) or statement.tns in known:
                    continue
                scalars.add(statement.tns)
                if statement.is_inplace:
                    continue
                arg_type = element_type(statement.arg, types)
                if reduced_idxs(statement):
                    op = statement.op.val.ftype
                    init = init_value(op, arg_type)
                    inits.setdefault(statement.tns, set()).add(init)
                    arg_type = fixpoint_type(op, init, arg_type)
                types.setdefault(statement.tns, arg_type)

        all_formats = {**formats, **scalar_args}
        for alias in scalars:
            dtype = np_dtype(types[alias])
            fills = {dtype.type(init) for init in inits.get(alias, {0})}
            if len(fills) > 1:
                raise NotImplementedError(
                    f"{alias.name} is reduced from different inits {fills}"
                )
            (fill,) = fills
            all_formats[alias] = fiber_ftype((), fill)
        context.set_result(self, all_formats)
        return program
