"""Reduce into an accumulator when a reduction starts from a value other than
the fill of the tensor it writes.

A reduction starts from the identity of its op, but Finch declares a tensor
with the fill of its format, so with D = Tensor(Dense(Element(0.0)))

    D[j] min= G[i, j]

becomes

    acc = create(size(D, 0))
    acc[j] min= G[i, j]
    D[j] = acc[j]

where acc has the format of D with the identity as its fill. The accumulators
are created before the kernel block. Scalars need none, as their fill is the
init of the reductions into them.
"""

from __future__ import annotations

import numpy as np
from finch.algebra import ffuncs, ftype, init_value, np_dtype
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Einsum,
    Function,
    Literal,
    Node,
    TensorFormat,
)
from ..cfg_builder import CoreCFGBuilder
from ..passes import Pass, GlamPassContext
from ..utils import Statements, create_like, reduced_idxs, static_formats


def reduction_format(statement: Einsum, fmt: TensorFormat) -> TensorFormat:
    """The format of the alias statement writes, with its fill replaced by
    the init of the reduction."""
    element_type = ftype(fmt.fill.val)
    init = init_value(statement.op.val.ftype, element_type)
    return TensorFormat(fmt.levels, Literal(np_dtype(element_type).type(init)))


def add_reduction_accumulators(
    bodies: Statements, formats: dict[Alias, TensorFormat]
) -> list[Node]:
    """The statements of a kernel block, with each reduction whose init is not
    the fill of its alias reducing into an accumulator. The formats of the
    accumulators are added to formats."""
    initializations: list[Node] = []
    rewritten: list[Node] = []
    for body in bodies:
        fmt = formats.get(body.tns)
        # A scalar's fill is the init of the reductions into it.
        if fmt is None or body.is_inplace or not reduced_idxs(body):
            rewritten.append(body)
            continue
        acc_fmt = reduction_format(body, fmt)
        if np.all(acc_fmt.fill.val == fmt.fill.val):
            rewritten.append(body)
            continue
        acc = Alias(gensym(f"{body.tns.name}_acc"))
        formats[acc] = acc_fmt
        initializations.append(create_like(acc, body.tns, fmt.ndim))
        rewritten.append(Einsum(body.op, acc, body.idxs, body.arg))
        rewritten.append(
            Einsum(
                Literal(ffuncs.overwrite), body.tns, body.idxs, Access(acc, body.idxs)
            )
        )
    return [*initializations, *rewritten]


class ReductionAccumulatorsPass(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        cfg = context.cfg
        formats = static_formats(program)
        rewritten = cfg.map_blocks(
            lambda block: (
                add_reduction_accumulators(tuple(block.statements), formats)
                if CoreCFGBuilder.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(
            cfg.name, cfg.args, Body(rewritten.rebuild()), tuple(formats.items())
        )
        context.rebuild_cfg(program)
        return program
