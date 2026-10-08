"""Find the init of each reduction statement of a Glam IR function, given its
runtime arguments.

The init of a reduction depends on the element type of its argument, so the
element type of each alias is tracked through the blocks in reverse postorder.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from finch.algebra import FType, fixpoint_type, init_value, return_type

from ...ir.core_nodes import Alias, Einsum, Function, InplaceEinsum
from ...ir.einsum_properties import element_type, reduced_idxs
from ...ir.glam_op import is_eager_einsum
from ..cfg_builder import CoreCFGBuilder
from ..passes import Pass, PassContext


def statement_inits(
    bodies: Iterable[Einsum | InplaceEinsum], types: dict[Alias, FType]
) -> tuple[Any, ...]:
    """The init of each Einsum in bodies that reduces, and None for the
    others, given the element types of the aliases bodies read first. types
    is updated with the element types of the aliases bodies write."""
    inits = []
    for body in bodies:
        arg_type = element_type(body.arg, types)
        init = None
        if isinstance(body, InplaceEinsum):
            # Folding into the alias is a reduction which starts from it.
            fold_type = fixpoint_type(
                body.op.val.ftype, init_value(body.op.val.ftype, arg_type), arg_type
            )
            types[body.tns] = return_type(body.op.val.ftype, types[body.tns], fold_type)
        elif reduced_idxs(body):
            init = init_value(body.op.val.ftype, arg_type)
            types[body.tns] = fixpoint_type(body.op.val.ftype, init, arg_type)
        else:
            types[body.tns] = arg_type
        inits.append(init)
    return tuple(inits)


class ReductionInitAnalysis(Pass[Function]):
    """Pass that computes the init of each reduction statement of each kernel
    block, and None for the other statements, keyed by the id of the block."""

    def run(self, program: Function, context: PassContext) -> Function:
        if context.args is None:
            raise ValueError("ReductionInitAnalysis needs runtime arguments")
        types: dict[Alias, FType] = {
            alias: tensor.element_type
            for alias, tensor in zip(program.args, context.args, strict=True)
        }
        block_inits: dict[str, tuple[Any, ...]] = {}
        # Blocks are visited in reverse postorder, so an alias is typed before
        # the blocks which read it.
        for block in context.cfg.reverse_postorder():
            if CoreCFGBuilder.is_kernel_block(block):
                block_inits[block.id] = statement_inits(block.statements, types)
            for statement in block.statements:
                if is_eager_einsum(statement):
                    types[statement.tns] = element_type(statement.arg, types)
        context.set_result(self, block_inits)
        return program
