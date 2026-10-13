"""Forward trailing copies into produced aliases out of a kernel block."""

from __future__ import annotations

from typing import Any

from finch.algebra import TensorFType, ffuncs

from ...ir.core_nodes import Access, Alias, Einsum, Literal
from ...passes.utils import block_arguments, expression_reads


def aliases(statement: Einsum) -> set[Alias]:
    """The aliases statement writes or reads."""
    return {statement.tns, *expression_reads(statement.arg)}


def remove_trailing_copies(
    statements: tuple[Einsum, ...],
    inits: tuple[Any, ...],
    produces: tuple[Alias, ...],
    ftypes: dict[Alias, TensorFType],
) -> tuple[
    tuple[Einsum, ...], tuple[Any, ...], tuple[Alias, ...], dict[Alias, TensorFType]
]:
    """Drop the copies X[i...] = Y[i...] into produced aliases X after which
    neither X nor Y is touched, and return Y in place of X. This specifically
    happens as a result of the RemoveReadWriteOverlapPass. We choose to perform
    this transformation here because its easier to identify copies in GLAM IR
    and because the notation lowerer is the first place where we materialize
    produce and thus can make this change without affecting program validity."""
    live = set(block_arguments(statements, produces))
    returns = {alias: alias for alias in produces}
    dropped = set()
    written: set[Alias] = set()
    read: set[Alias] = set()
    for k in reversed(range(len(statements))):
        statement = statements[k]
        match statement:
            case Einsum(Literal(op), dst, idxs, Access(src, src_idxs)) if (
                op is ffuncs.overwrite
                and src_idxs == idxs
                and returns.get(dst) == dst
                and dst not in written | read
                and src not in written
                and src not in returns.values()
                and src not in live
                and ftypes[dst] == ftypes[src]
            ):
                returns[dst] = src
                dropped.add(k)
                continue
        written.add(statement.tns)
        read.update(aliases(statement) - {statement.tns})
        if statement.is_inplace:
            read.add(statement.tns)
    kept = [k for k in range(len(statements)) if k not in dropped]
    statements = tuple(statements[k] for k in kept)
    # A forwarded copy's destination the block no longer uses is not an
    # argument of the kernel.
    unused = {dst for dst, src in returns.items() if dst != src}
    unused -= {alias for statement in statements for alias in aliases(statement)}
    return (
        statements,
        tuple(inits[k] for k in kept),
        tuple(returns[alias] for alias in produces),
        {alias: ftype for alias, ftype in ftypes.items() if alias not in unused},
    )
