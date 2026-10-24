"""Remove the copies X[i...] = Y[i...] out of a kernel block, to a fixed point.

A copy after which Y is redefined is leading: X takes the tensor of Y before
the kernel is called, and Y the storage of X, which the kernel overwrites.
Any other copy after which neither X nor Y is written is forwarded: the
statements after it read Y in place of X, and a produced X returns Y, which
displaces the tensor X held.

Such copies specifically come from the RemoveReadWriteOverlapPass. They are
removed here because copies are easier to identify in GLAM IR, and because
the notation lowerer is the first place where produced aliases are
materialized, so returning another alias keeps the program valid.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from finch.algebra import TensorFType, ffuncs

from ...ir.core_nodes import Access, Alias, Einsum, IndexAssign, Literal
from ...passes.core_analyze.identify_masks import MASKS
from ...passes.utils import (
    Statements,
    block_arguments,
    masked_write,
    rename,
    rename_reads,
    statement_reads,
)


def first_write(statements: Statements, alias: Alias, start: int) -> int | None:
    """The position of the first statement from start which writes alias."""
    for k in range(start, len(statements)):
        if statements[k].tns == alias:
            return k
    return None


def redefines(statement: Einsum | IndexAssign, alias: Alias) -> bool:
    """Whether statement writes every entry of alias without reading it."""
    return (
        isinstance(statement, Einsum)
        and statement.tns == alias
        and alias not in statement_reads(statement)
        and masked_write(statement) is None
    )


def touches(statement: Einsum | IndexAssign, alias: Alias) -> bool:
    return statement.tns == alias or alias in statement_reads(statement)


def rename_operands(
    statement: Einsum | IndexAssign, renames: Mapping[Alias, Alias]
) -> Einsum | IndexAssign:
    """statement, reading the aliases renames maps instead of its keys, its
    masks, which are accesses of its operands, included."""
    statement = rename_reads(statement, renames)
    masks = statement.get_metadata(MASKS)
    if masks is None:
        return statement
    renamed = tuple(
        replace(mask, access=rename(mask.access, renames)) for mask in masks
    )
    metadata = tuple(
        (key, renamed if key == MASKS else val) for key, val in statement.metadata
    )
    return replace(statement, metadata=metadata)


def copied(
    statement: Einsum | IndexAssign, ftypes: Mapping[Alias, TensorFType]
) -> tuple[Alias, Alias] | None:
    """The destination and source of statement if it is a copy
    X[i...] = Y[i...] between distinct aliases of the same format."""
    match statement:
        case Einsum(Literal(op), dst, idxs, Access(src, src_idxs)) if (
            op is ffuncs.overwrite
            and src_idxs == idxs
            and dst != src
            and ftypes[dst] == ftypes[src]
        ):
            return dst, src
    return None


def forwards(
    statements: Statements,
    k: int,
    returns: Mapping[Alias, Alias],
    live: tuple[Alias, ...],
) -> bool:
    """Whether the copy at k can be dropped by reading its source in place of
    its destination after it, and returning its source if its destination is
    produced."""
    dst, src = statements[k].tns, statements[k].arg.tns
    after = statements[k + 1 :]
    if any(statement.tns == dst for statement in after):
        return False
    produced = returns.get(dst) == dst
    read = any(dst in statement_reads(statement) for statement in after)
    if (produced or read) and any(statement.tns == src for statement in after):
        return False
    # A produced alias may not hold an argument, which the caller may own, or
    # the tensor of another produced alias.
    return not produced or (src not in live and src not in returns.values())


def swap_end(
    statements: Statements,
    k: int,
    produces: tuple[Alias, ...],
    taken: set[Alias],
) -> int | None:
    """The position of the statement which redefines the source of the copy
    at k, if a buffer swap made before the kernel can replace that copy."""
    dst, src = statements[k].tns, statements[k].arg.tns
    if dst in taken or src in taken:
        return None
    before = statements[:k]
    if any(touches(statement, dst) or statement.tns == src for statement in before):
        return None
    end = first_write(statements, src, k + 1)
    if end is None or not redefines(statements[end], src):
        return None
    if any(statement.tns == dst for statement in statements[k + 1 : end]):
        return None
    after = statements[k + 1 :]
    if dst not in produces and not any(dst in statement_reads(s) for s in after):
        return None
    return end


def removable_copy(
    statements: Statements,
    produces: tuple[Alias, ...],
    ftypes: Mapping[Alias, TensorFType],
    returns: Mapping[Alias, Alias],
    taken: set[Alias],
) -> tuple[int, int | None] | None:
    """The position of the first copy which can be removed, and the position
    of the redefinition of its source if it is swapped, or None if it is
    forwarded."""
    live = block_arguments(statements, returns.values())
    for k, statement in enumerate(statements):
        if copied(statement, ftypes) is None:
            continue
        if forwards(statements, k, returns, live):
            return k, None
        end = swap_end(statements, k, produces, taken)
        if end is not None:
            return k, end
    return None


def forward(statements: Statements, k: int) -> Statements:
    """statements without the copy at k, reading its source in place of its
    destination after it."""
    dst, src = statements[k].tns, statements[k].arg.tns
    after = statements[k + 1 :]
    return (*statements[:k], *(rename_operands(s, {dst: src}) for s in after))


def swap(statements: Statements, k: int, end: int) -> Statements:
    """statements without the copy at k, reading its destination in place of
    its source up to end, where its source is redefined."""
    dst, src = statements[k].tns, statements[k].arg.tns
    renamed = (*statements[:k], *statements[k + 1 : end + 1])
    return (
        *(rename_operands(s, {src: dst}) for s in renamed),
        *statements[end + 1 :],
    )


def used_aliases(statements: Statements) -> set[Alias]:
    return {
        alias
        for statement in statements
        for alias in (statement.tns, *statement_reads(statement))
    }


def remove_redundant_copies(
    statements: Statements,
    inits: tuple[Any, ...],
    produces: tuple[Alias, ...],
    ftypes: dict[Alias, TensorFType],
) -> tuple[
    Statements,
    tuple[Any, ...],
    tuple[Alias, ...],
    dict[Alias, TensorFType],
    tuple[tuple[Alias, Alias], ...],
]:
    """Remove the copies of statements until none can be removed. Returns the
    remaining statements and their inits, the alias each produced alias
    returns, the ftypes of the aliases still used, and the pairs (X, Y) to
    swap before the kernel is called."""
    returns = {alias: alias for alias in produces}
    swaps: list[tuple[Alias, Alias]] = []
    taken: set[Alias] = set()
    found = removable_copy(statements, produces, ftypes, returns, taken)
    while found is not None:
        k, end = found
        dst, src = statements[k].tns, statements[k].arg.tns
        if end is None:
            if returns.get(dst) == dst:
                returns[dst] = src
            statements = forward(statements, k)
        else:
            swaps.append((dst, src))
            taken |= {dst, src}
            statements = swap(statements, k, end)
        inits = (*inits[:k], *inits[k + 1 :])
        found = removable_copy(statements, produces, ftypes, returns, taken)
    used = used_aliases(statements) | set(returns.values())
    return (
        statements,
        inits,
        tuple(returns[alias] for alias in produces),
        {alias: ftype for alias, ftype in ftypes.items() if alias in used},
        tuple(swaps),
    )
