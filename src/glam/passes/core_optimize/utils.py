"""Helpers shared by the kernel block optimization passes."""

from __future__ import annotations

from collections.abc import Set

from ...ir.einsum_properties import expression_reads
from ...ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    InplaceEinsum,
)

# The statements of a kernel block.
Statements = tuple[Einsum | InplaceEinsum, ...]


def _accesses(expression: Expression, alias: Alias) -> list[Access]:
    match expression:
        case Access(tns, _):
            return [expression] if tns == alias else []
        case Call(_, args):
            return [access for arg in args for access in _accesses(arg, alias)]
        case _:
            return []


def single_reader(bodies: Statements, live_out: Set[Alias], k: int) -> int | None:
    """The position of the one statement of a kernel block which reads the
    alias that statement k defines, if the definition can be moved to that
    read. live_out holds the aliases live at the end of the block.

    The alias must appear only in the definition and in one read of a later
    statement, which accesses it with the indices it is defined with, and it
    must not be live out. Nothing in between may overwrite what the
    definition reads.
    """
    definition = bodies[k]
    alias = definition.tns
    if not isinstance(definition, Einsum) or alias in live_out:
        return None
    if _accesses(definition.arg, alias):
        return None
    uses: list[int] = []
    for m, body in enumerate(bodies):
        if m != k:
            uses += [m] * (len(_accesses(body.arg, alias)) + (body.tns == alias))
    match uses:
        case [m] if m > k and bodies[m].tns != alias:
            pass
        case _:
            return None
    if _accesses(bodies[m].arg, alias) != [Access(alias, definition.idxs)]:
        return None
    reads = set(expression_reads(definition.arg))
    if any(body.tns in reads for body in bodies[k + 1 : m]):
        return None
    return m


def substitute(expression: Expression, access: Access, value: Expression) -> Expression:
    """Replace each access in expression with value."""
    match expression:
        case Access() if expression == access:
            return value
        case Call(op, args):
            return Call(op, tuple(substitute(arg, access, value) for arg in args))
        case _:
            return expression

