"""Find the format of each scalar of a Glam IR function, given its runtime
arguments.

Scalars take no declared format. The element type of a scalar is that of the
first statement which defines it, so it depends on the element types of the
arguments. Its fill is the init of the reductions into it, so that they start
from it, and zero otherwise.
"""

from __future__ import annotations

from finch.algebra import FType, fixpoint_type, init_value, np_dtype

from ...ir.core_nodes import Alias, Einsum, Function, Literal, TensorFormat
from ..passes import Pass, GlamPassContext
from ..utils import element_type, reduced_idxs, static_formats


class ScalarFormatAnalysis(Pass[Function]):
    """Pass that records the format of each scalar of the function."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        if context.args is None:
            raise ValueError("ScalarFormatAnalysis needs runtime arguments")
        formats = static_formats(program)
        types: dict[Alias, FType] = {
            alias: fmt.fill.result_type for alias, fmt in formats.items()
        }
        types |= {
            alias: tensor.element_type
            for alias, tensor in zip(program.args, context.args, strict=True)
        }
        scalars = {alias for alias in program.args if alias not in formats}
        inits: dict[Alias, set] = {}
        # Blocks are visited in reverse postorder, so a scalar is typed before
        # the blocks which read it.
        for block in context.cfg.reverse_postorder():
            for statement in block.statements:
                if not isinstance(statement, Einsum) or statement.tns in formats:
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

        scalar_formats = {}
        for alias in scalars:
            dtype = np_dtype(types[alias])
            fills = {dtype.type(init) for init in inits.get(alias, {0})}
            if len(fills) > 1:
                raise NotImplementedError(
                    f"{alias.name} is reduced from different inits {fills}"
                )
            (fill,) = fills
            scalar_formats[alias] = TensorFormat((), Literal(fill))
        context.set_result(self, scalar_formats)
        return program
