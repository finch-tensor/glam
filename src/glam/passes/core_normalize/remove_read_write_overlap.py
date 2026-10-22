"""Make sure no statement of a kernel block reads the tensor it writes.

An Einsum that reads the alias it writes writes a fresh alias instead, which
is then copied back:

    D[j] min= D[i] + G[i, j]

becomes

    D' = Tensor(size(D, 0))
    D'[j] min= D[i] + G[i, j]
    D[j] = D'[j]

and an in-place update that reads the alias it updates updates a copy:

    D[j] min= D[j] + E[j]

becomes

    D' = Tensor(size(D, 0))
    D'[j] = D[j]
    D'[j] min= D[j] + E[j]
    D[j] = D'[j]

The fresh aliases are created in the format of the aliases they replace,
right above the statements which write them, even inside loops.
LoopInvariantCodeMotion moves the allocations out of loops.

A masked write only reads the alias it writes at the entries it skips:

    D[i] = where(active[i] != Inf, E[i], D[i])

is kept as is, and the notation lowerer writes E[i] into D under the mask.
"""

from __future__ import annotations

from finch.algebra import ffuncs
from finch.symbolic import gensym
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Einsum,
    Function,
    Index,
    Literal,
    Node,
)
from ..passes import Pass, GlamPassContext
from ..utils import Statements, create_like, expression_reads, masked_write


def _copy(alias: Alias, idxs: tuple[Index, ...], source: Alias) -> Einsum:
    return Einsum(Literal(ffuncs.overwrite), alias, idxs, Access(source, idxs))


def remove_read_write_overlap(
    bodies: Statements, formats: dict[Alias, FiberTensorFType]
) -> list[Node]:
    """Rewrite the statements of a kernel block so that none reads the alias
    it writes. The formats of the fresh aliases are added to formats."""
    rewritten: list[Node] = []
    for body in bodies:
        match body:
            case Einsum(op, alias, idxs, arg) if (
                alias in expression_reads(arg) and masked_write(body) is None
            ):
                fresh = Alias(gensym(alias.name))
                formats[fresh] = formats[alias]
                # The fresh alias of a scalar is a scalar, which needs no creation.
                if formats[alias].ndim > 0:
                    rewritten.append(create_like(fresh, alias, formats[alias].ndim))
                if body.is_inplace:
                    rewritten.append(_copy(fresh, idxs, alias))
                rewritten.append(Einsum(op, fresh, idxs, arg))
                rewritten.append(_copy(alias, idxs, fresh))
            case _:
                rewritten.append(body)
    return rewritten


class RemoveReadWriteOverlapPass(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: (
                remove_read_write_overlap(tuple(block.statements), context.formats)
                if cfg.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
