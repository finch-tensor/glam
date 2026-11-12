"""Sink pointwise statements into the branches after them, so they share a
kernel block with a statement they can fuse with, e.g. the level update
FormatSwapping separates from the visited updates in

    level[i] or_= mul(frontier[i], level_idx[])
    if visited_in_dense[]
        visited_alt[i] logical_or= frontier[i]
    else
        visited_stored = stored(visited, 0)
        ...
        if visited_use_dense[]
            visited_alt[i] = logical_or(visited[i], frontier[i])
        else
            visited[i] logical_or= frontier[i]
        end
    end

becomes

    if visited_in_dense[]
        level[i] or_= mul(frontier[i], level_idx[])
        visited_alt[i] logical_or= frontier[i]
    else
        visited_stored = stored(visited, 0)
        ...
        if visited_use_dense[]
            level[i] or_= mul(frontier[i], level_idx[])
            visited_alt[i] = logical_or(visited[i], frontier[i])
        else
            level[i] or_= mul(frontier[i], level_idx[])
            visited[i] logical_or= frontier[i]
        end
    end

after which the notation lowerer fuses each pair into one loop.

A statement S is a pointwise einsum, which reduces over no index. A partner
of S is a pointwise einsum which writes as many indices, neither writing
what the other touches, and which reads a tensor S reads with the same
indices in the same positions, so their loops share their extents.

S sinks into the first branch after it when

    1. S commutes with each statement between them: neither writes what the
       other touches, and no loop or break is among them,
    2. S writes nothing the condition of the branch reads, and
    3. a partner is reachable in either arm, through the statements S
       commutes with and the conditions it writes nothing of.

Each arm then gets a copy of S, right before the partner it reaches, or at
its start when it reaches none, so every path still runs S once. S sinks no
further once a partner follows it directly.
"""

from __future__ import annotations

from dataclasses import replace

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Break,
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
from ..utils import clone, expression_accesses, nested_statements, reduced_idxs


def is_pointwise(statement: Node) -> bool:
    return (
        isinstance(statement, Einsum)
        and not statement.is_store
        and len(statement.idxs) > 0
        and not reduced_idxs(statement)
    )


def _reads(statement: Node) -> set[Alias]:
    """The aliases statement reads, without those of nested statements."""
    if isinstance(statement, IfElse):
        return get_variables_in_expr(statement.cond)
    return get_variables_in_stmt(statement)


def independent(first: Node, second: Node) -> bool:
    """Whether neither statement writes an alias the other touches."""
    first_defs = get_definitions_in_stmt(first)
    second_defs = get_definitions_in_stmt(second)
    return not (
        first_defs & (_reads(second) | second_defs) or second_defs & _reads(first)
    )


def commutes(statement: Einsum, other: Node) -> bool:
    """Whether statement can move after other."""
    nested = nested_statements((other,))
    return not any(
        isinstance(node, (While, FixpointLoop, Break)) for node in nested
    ) and all(independent(statement, node) for node in nested)


def aligned_reads(statement: Einsum) -> set[tuple[Alias, tuple[int, ...]]]:
    """The tensors statement reads with only the indices it writes, each with
    the positions of those indices among the ones it writes."""
    return {
        (access.tns, tuple(statement.idxs.index(idx) for idx in access.idxs))
        for access in expression_accesses(statement.arg)
        if access.idxs and all(idx in statement.idxs for idx in access.idxs)
    }


def is_partner(statement: Einsum, other: Node) -> bool:
    return (
        is_pointwise(other)
        and len(other.idxs) == len(statement.idxs)
        and independent(statement, other)
        and bool(aligned_reads(statement) & aligned_reads(other))
    )


def enters(statement: Einsum, branch: Node) -> bool:
    """Whether statement can sink into branch to reach a partner."""
    return (
        isinstance(branch, IfElse)
        and not get_definitions_in_stmt(statement) & _reads(branch)
        and (
            reaches(statement, branch.if_bodies)
            or reaches(statement, branch.else_bodies)
        )
    )


def reaches(statement: Einsum, bodies: tuple[Node, ...]) -> bool:
    """Whether statement can move down bodies to right before a partner."""
    for other in bodies:
        if is_partner(statement, other) or enters(statement, other):
            return True
        if not commutes(statement, other):
            return False
    return False


def place(statement: Einsum, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
    """bodies with a copy of statement right before the partner it reaches,
    or at their start when it reaches none."""
    (copy,) = clone((statement,))
    if not reaches(statement, bodies):
        return (copy, *bodies)
    for k, other in enumerate(bodies):
        if is_partner(statement, other):
            return (*bodies[:k], copy, *bodies[k:])
        if enters(statement, other):
            branch = IfElse(
                other.cond,
                place(statement, other.if_bodies),
                place(statement, other.else_bodies),
            )
            return (*bodies[:k], branch, *bodies[k + 1 :])
    raise AssertionError("a reached partner was not found")


def sink_target(bodies: list[Node], k: int) -> int | None:
    """The position of the branch the statement at k sinks into."""
    statement = bodies[k]
    if not is_pointwise(statement):
        return None
    for m in range(k + 1, len(bodies)):
        other = bodies[m]
        if is_partner(statement, other):
            return None
        if enters(statement, other):
            return m
        if not commutes(statement, other):
            return None
    return None


def sink(bodies: tuple[Node, ...]) -> tuple[Node, ...]:
    """bodies with each statement sunk as far as it goes."""
    sunk = list(bodies)
    k = 0
    while k < len(sunk):
        m = sink_target(sunk, k)
        if m is None:
            k += 1
            continue
        statement, branch = sunk[k], sunk[m]
        sunk[m] = IfElse(
            branch.cond,
            place(statement, branch.if_bodies),
            place(statement, branch.else_bodies),
        )
        del sunk[k]
    return tuple(sink_nested(statement) for statement in sunk)


def sink_nested(statement: Node) -> Node:
    match statement:
        case While() | FixpointLoop():
            return replace(statement, bodies=sink(statement.bodies))
        case IfElse(_, if_bodies, else_bodies):
            return replace(
                statement, if_bodies=sink(if_bodies), else_bodies=sink(else_bodies)
            )
    return statement


class BranchSinking(Pass[Function]):
    """Pass that sinks pointwise statements into branches toward a partner
    they can fuse with."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        bodies = sink(program.body.bodies)
        if bodies == program.body.bodies:
            return program
        program = Function(program.name, program.args, Body(bodies))
        context.rebuild_cfg(program)
        return program
