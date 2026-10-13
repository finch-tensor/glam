"""Make sure no statement of a kernel block reads the tensor it writes.

An Einsum that reads the alias it writes writes a fresh alias instead, which
is then copied back:

    D[j] min= D[i] + G[i, j]

becomes

    D'[j] min= D[i] + G[i, j]
    D[j] = D'[j]

and an in-place update that reads the alias it updates updates a copy:

    D[j] min= D[j] + E[j]

becomes

    D'[j] = D[j]
    D'[j] min= D[j] + E[j]
    D[j] = D'[j]

The fresh aliases are initialized in the format of the aliases they replace
before the kernel block.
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
    Literal,
    Node,
    TensorFormat,
)
from ..cfg_builder import CoreCFGBuilder
from ..passes import Pass, GlamPassContext
from ..utils import Statements, expression_reads, initialize_like, static_formats


def _copy(alias: Alias, idxs: tuple[Index, ...], source: Alias) -> Einsum:
    return Einsum(Literal(ffuncs.overwrite), alias, idxs, Access(source, idxs))


def _remove_read_write_overlap(
    bodies: Statements,
) -> tuple[Statements, dict[Alias, Alias]]:
    """The rewritten statements, and the alias each fresh alias replaces."""
    rewritten: list[Einsum] = []
    fresh_aliases: dict[Alias, Alias] = {}
    for body in bodies:
        match body:
            case Einsum(op, alias, idxs, arg) if alias in expression_reads(arg):
                fresh = Alias(gensym(alias.name))
                fresh_aliases[fresh] = alias
                if body.is_inplace:
                    rewritten.append(_copy(fresh, idxs, alias))
                rewritten.append(Einsum(op, fresh, idxs, arg))
                rewritten.append(_copy(alias, idxs, fresh))
            case _:
                rewritten.append(body)
    return tuple(rewritten), fresh_aliases


def remove_read_write_overlap(bodies: Statements) -> Statements:
    """Rewrite the statements of a kernel block so that none reads the alias
    it writes."""
    rewritten, _ = _remove_read_write_overlap(bodies)
    return rewritten


def _rewrite_block(
    bodies: Statements, formats: dict[Alias, TensorFormat]
) -> list[Node]:
    rewritten, fresh_aliases = _remove_read_write_overlap(bodies)
    return [
        *(
            initialize_like(fresh, alias, formats[alias])
            for fresh, alias in fresh_aliases.items()
        ),
        *rewritten,
    ]


class RemoveReadWriteOverlapPass(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        cfg = context.cfg
        formats = static_formats(program)
        rewritten = cfg.map_blocks(
            lambda block: (
                _rewrite_block(tuple(block.statements), formats)
                if CoreCFGBuilder.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()), cfg.arg_formats)
        context.rebuild_cfg(program)
        return program
