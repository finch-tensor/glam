"""Make sure no statement of a kernel block reads the tensor it writes.

An Einsum that reads the alias it writes writes a fresh alias instead, which
is then copied back:

    D[j] min= D[i] + G[i, j]

becomes

    D'[j] min= D[i] + G[i, j]
    D[j] = D'[j]

and an in-place update that reads the alias it updates updates a copy:

    D[j] <<min>>= D[i] + G[i, j]

becomes

    D'[j] = D[j]
    D'[j] <<min>>= D[i] + G[i, j]
    D[j] = D'[j]
"""

from __future__ import annotations

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Einsum,
    Function,
    Index,
    InplaceEinsum,
    Literal,
)
from ...ir.einsum_properties import expression_reads
from ..cfg_builder import CoreCFGBuilder
from ..core_optimize.utils import Statements
from ..passes import Pass, PassContext


def _copy(alias: Alias, idxs: tuple[Index, ...], source: Alias) -> Einsum:
    return Einsum(Literal(ffuncs.overwrite), alias, idxs, Access(source, idxs))


def remove_read_write_overlap(bodies: Statements) -> Statements:
    """Rewrite the statements of a kernel block so that none reads the alias
    it writes."""
    rewritten: list[Einsum | InplaceEinsum] = []
    for body in bodies:
        match body:
            case Einsum(op, alias, idxs, arg) if alias in expression_reads(arg):
                fresh = Alias(gensym(alias.name))
                rewritten.append(Einsum(op, fresh, idxs, arg))
                rewritten.append(_copy(alias, idxs, fresh))
            case InplaceEinsum(op, alias, idxs, arg) if alias in expression_reads(arg):
                fresh = Alias(gensym(alias.name))
                rewritten.append(_copy(fresh, idxs, alias))
                rewritten.append(InplaceEinsum(op, fresh, idxs, arg))
                rewritten.append(_copy(alias, idxs, fresh))
            case _:
                rewritten.append(body)
    return tuple(rewritten)


class RemoveReadWriteOverlapPass(Pass[Function]):
    def run(self, program: Function, context: PassContext) -> Function:
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: list(remove_read_write_overlap(tuple(block.statements)))
            if CoreCFGBuilder.is_kernel_block(block)
            else block.statements
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
