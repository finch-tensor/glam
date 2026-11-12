"""Remove the copies whose value another alias already holds wherever they
are read, and read that alias instead, e.g.

    while changed[]
        Y[i] = X[i]
        P[i] = where(active[i] != inf, X[i], P[i])
        X[i] min= R[i]
        changed[] or= X[i] != Y[i]
    end

becomes

    while changed[]
        P[i] = where(active[i] != inf, X[i], P[i])
        X[i] min= R[i]
        changed[] or= X[i] != P[i]
    end

LowerFixpointLoops adds Y to compare X with its value before the iteration,
when ActiveSetPass already keeps that value in P.

A copy S, Y[idxs] = X[idxs], in a body duplicates an alias P when a later
statement U of the same body makes P equal to X, and

    1. S is an identity copy, and P has the format of Y,
    2. U is an identity copy P = X, or a statement whose PREVIOUS_VALUE
       metadata names X, or a branch each of whose arms holds such a
       statement of the same P, with no write to X or read of Y before it
       and no write to X or P after it, as FormatSwapping splits one,
    3. no statement between S and U writes X or reads Y,
    4. S is the only statement of the function which writes Y, and Y is
       not an argument of the function, and
    5. every read of Y is an einsum of the body after U, with no write to P
       between U and it.

Then Y and P both hold the value X had at S wherever Y is read. The creation
of the copy is left for DeadCodeEliminationPass.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

from finch.algebra import TensorFType

from ...ir.core_nodes import (
    Alias,
    Body,
    Einsum,
    FixpointLoop,
    Function,
    IfElse,
    Node,
    While,
)
from ..core_analyze.liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)
from ..passes import GlamPassContext, Pass
from ..utils import PREVIOUS_VALUE, is_identity_copy, nested_statements, rename_reads

# The duplicate copies, mapped to the alias holding their value.
DuplicateCopies = dict[Alias, Alias]


def _direct_reads(statement: Node) -> set[Alias]:
    """The aliases statement reads, without those of nested statements."""
    match statement:
        case While(cond, _) | IfElse(cond, _, _):
            return get_variables_in_expr(cond)
        case FixpointLoop(tnss, _):
            return set(tnss)
        case _:
            return get_variables_in_stmt(statement)


def _nested_writes(statement: Node) -> set[Alias]:
    return {
        alias
        for nested in nested_statements((statement,))
        for alias in get_definitions_in_stmt(nested)
    }


def _nested_reads(statement: Node) -> set[Alias]:
    return {
        alias
        for nested in nested_statements((statement,))
        for alias in _direct_reads(nested)
    }


def _makes_equal(
    statement: Node, source: Alias, formats: Mapping[Alias, TensorFType]
) -> bool:
    """Whether the alias statement writes holds source after it."""
    if not isinstance(statement, Einsum) or statement.is_store:
        return False
    if statement.get_metadata(PREVIOUS_VALUE) == source:
        return True
    return is_identity_copy(statement, formats) and statement.arg.tns == source


def _arm_holder(
    bodies: tuple[Node, ...],
    copied: Alias,
    source: Alias,
    formats: Mapping[Alias, TensorFType],
) -> Alias | None:
    """The alias a statement of the arm bodies makes equal to source, with no
    write to source or read of copied before it and no write to source or
    the alias after it, or None if there is none."""
    for j, statement in enumerate(bodies):
        if _makes_equal(statement, source, formats) and statement.tns != copied:
            holder = statement.tns
            if any(
                {source, holder} & _nested_writes(after) for after in bodies[j + 1 :]
            ):
                return None
            return holder
        if source in _nested_writes(statement) or copied in _nested_reads(statement):
            return None
    return None


def _equalized(
    statement: Node,
    copied: Alias,
    source: Alias,
    formats: Mapping[Alias, TensorFType],
) -> Alias | None:
    """The alias P statement makes equal to source, as a statement or a
    branch both of whose arms do, or None."""
    if isinstance(statement, IfElse):
        holders = {
            _arm_holder(arm, copied, source, formats)
            for arm in (statement.if_bodies, statement.else_bodies)
        }
        return holders.pop() if len(holders) == 1 else None
    if _makes_equal(statement, source, formats) and statement.tns != copied:
        return statement.tns
    return None


def _holder(
    bodies: tuple[Node, ...],
    k: int,
    readers: list[Node],
    formats: Mapping[Alias, TensorFType],
) -> Alias | None:
    """The alias P which the copy bodies[k] duplicates, or None if there is
    none. readers holds the statements of the function which read the copy."""
    # Only the reads of einsums are renamed.
    if not all(
        isinstance(reader, Einsum) and not reader.is_store for reader in readers
    ):
        return None
    copy = bodies[k]
    copied, source = copy.tns, copy.arg.tns
    for j in range(k + 1, len(bodies)):
        statement = bodies[j]
        holder = _equalized(statement, copied, source, formats)
        if holder is not None:
            return _reads_after(bodies, j, holder, readers, formats[copied], formats)
        if source in _nested_writes(statement) or copied in _nested_reads(statement):
            return None
    return None


def _reads_after(
    bodies: tuple[Node, ...],
    j: int,
    holder: Alias,
    readers: list[Node],
    fmt: TensorFType,
    formats: Mapping[Alias, TensorFType],
) -> Alias | None:
    """holder, which bodies[j] makes equal to the source of the copy, when it
    has the format fmt and every statement of readers is in bodies after
    bodies[j], with no write to holder in between, and else None."""
    if formats[holder] != fmt:
        return None
    remaining = {id(reader) for reader in readers}
    for statement in bodies[j + 1 :]:
        remaining.discard(id(statement))
        if not remaining:
            return holder
        if holder in _nested_writes(statement):
            return None
    return holder if not remaining else None


def _analyze(
    bodies: tuple[Node, ...],
    statements: list[Node],
    writes: Counter[Alias],
    formats: Mapping[Alias, TensorFType],
    duplicates: DuplicateCopies,
) -> None:
    """Record the duplicate copies of bodies and of the bodies nested in
    them. writes counts the einsums of the function writing each alias, and
    its arguments once each."""
    for k, statement in enumerate(bodies):
        match statement:
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                _analyze(loop_bodies, statements, writes, formats, duplicates)
            case IfElse(_, if_bodies, else_bodies):
                _analyze(if_bodies, statements, writes, formats, duplicates)
                _analyze(else_bodies, statements, writes, formats, duplicates)
            case Einsum() if is_identity_copy(statement, formats) and (
                writes[statement.tns] == 1
            ):
                readers = [
                    reader
                    for reader in statements
                    if statement.tns in _direct_reads(reader)
                ]
                holder = _holder(bodies, k, readers, formats)
                if holder is not None:
                    duplicates[statement.tns] = holder


def find_duplicates(
    program: Function, formats: Mapping[Alias, TensorFType]
) -> DuplicateCopies:
    """The copies of program whose value another alias holds wherever they
    are read, mapped to that alias."""
    statements = nested_statements(program.body.bodies)
    # Creations only give an alias its shape, so only einsums count, and
    # stores are left out too. An argument holds a value before any of
    # them.
    writes = Counter(
        statement.tns
        for statement in statements
        if isinstance(statement, Einsum) and not statement.is_store
    )
    writes.update(program.args)
    duplicates: DuplicateCopies = {}
    _analyze(program.body.bodies, statements, writes, formats, duplicates)
    return duplicates


def eliminate(statements: list[Node], duplicates: Mapping[Alias, Alias]) -> list[Node]:
    return [
        rename_reads(statement, duplicates)
        for statement in statements
        if not (
            isinstance(statement, Einsum)
            and not statement.is_store
            and statement.tns in duplicates
        )
    ]


class DuplicateCopyElimination(Pass[Function]):
    """Pass that removes the copies whose value another alias holds wherever
    they are read."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        duplicates = find_duplicates(program, context.formats)
        if not duplicates:
            return program
        cfg = context.cfg.map_blocks(
            lambda block: eliminate(block.statements, duplicates)
        )
        program = Function(program.name, program.args, Body(cfg.rebuild()))
        context.rebuild_cfg(program)
        return program
