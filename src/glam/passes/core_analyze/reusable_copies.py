"""Copies in loops which a later statement may take over as the previous
value of the tensor they copy.

A copy C, Y[idxs] = X[idxs], directly in a loop body is reusable by the
statement S after it in the same body when

    1. C is an identity copy between aliases of the same format,
    2. S is the first statement after C which reads X,
    3. no statement between C and S writes X or reads Y, and
    4. C is the only statement of the loop which writes Y.

Then Y holds the value X had when S started everywhere after C, and before C
nothing tells whether Y was written by C or by an update of Y right before S.
ActiveSetPass uses such a Y as the previous value of X, which it updates
right before S, and drops C.
"""

from __future__ import annotations

from collections.abc import Mapping

from finch.algebra import TensorFType, ffuncs

from ...ir.core_nodes import (
    Access,
    Alias,
    Einsum,
    FixpointLoop,
    Function,
    IfElse,
    Literal,
    Node,
    While,
)
from ..passes import GlamPassContext, Pass
from ..utils import nested_statements
from .liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)

# The reusable copies of each statement, by the id of the statement and the
# alias each copies.
ReusableCopies = dict[int, dict[Alias, Einsum]]


def _reads(statement: Node) -> set[Alias]:
    """The aliases statement reads, in nested statements too."""
    match statement:
        case While(cond, bodies):
            return get_variables_in_expr(cond) | _reads_all(bodies)
        case FixpointLoop(tnss, bodies):
            return set(tnss) | _reads_all(bodies)
        case IfElse(cond, if_bodies, else_bodies):
            return (
                get_variables_in_expr(cond)
                | _reads_all(if_bodies)
                | _reads_all(else_bodies)
            )
        case _:
            return get_variables_in_stmt(statement)


def _reads_all(bodies: tuple[Node, ...]) -> set[Alias]:
    return {alias for statement in bodies for alias in _reads(statement)}


def _writes_all(bodies: tuple[Node, ...]) -> list[Alias]:
    """The aliases bodies write, once per write, in nested statements too."""
    return [
        alias
        for statement in nested_statements(bodies)
        for alias in get_definitions_in_stmt(statement)
    ]


def is_identity_copy(
    statement: Node, formats: Mapping[Alias, TensorFType]
) -> bool:
    """Whether statement copies an alias into another of the same format."""
    match statement:
        case Einsum(Literal(op), tns, idxs, Access(source, source_idxs)):
            return (
                op is ffuncs.overwrite
                and not statement.is_store
                and source != tns
                and source_idxs == idxs
                and len(set(idxs)) == len(idxs)
                and formats[tns] == formats[source]
            )
        case _:
            return False


def _reader(
    bodies: tuple[Node, ...], k: int, writes: list[Alias]
) -> Einsum | None:
    """The Einsum which may reuse the copy bodies[k], or None if there is
    none. writes holds the writes of the loop body."""
    copy = bodies[k]
    source = copy.arg.tns
    if writes.count(copy.tns) != 1:
        return None
    for statement in bodies[k + 1 :]:
        if source in _reads(statement):
            if (
                isinstance(statement, Einsum)
                and not statement.is_store
                and copy.tns not in _reads(statement)
            ):
                return statement
            return None
        if source in _writes_all((statement,)) or copy.tns in _reads(statement):
            return None
    return None


def _analyze(
    bodies: tuple[Node, ...],
    formats: Mapping[Alias, TensorFType],
    reusable: ReusableCopies,
) -> None:
    for statement in bodies:
        match statement:
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                _analyze_loop_body(loop_bodies, formats, reusable)
                _analyze(loop_bodies, formats, reusable)
            case IfElse(_, if_bodies, else_bodies):
                _analyze(if_bodies, formats, reusable)
                _analyze(else_bodies, formats, reusable)


def _analyze_loop_body(
    bodies: tuple[Node, ...],
    formats: Mapping[Alias, TensorFType],
    reusable: ReusableCopies,
) -> None:
    writes = _writes_all(bodies)
    for k, statement in enumerate(bodies):
        if not is_identity_copy(statement, formats):
            continue
        reader = _reader(bodies, k, writes)
        if reader is not None:
            reusable.setdefault(id(reader), {})[statement.arg.tns] = statement


class ReusableCopiesAnalysisPass(Pass[Function]):
    """Pass that records the copies in loops which a later statement may
    reuse as the previous value of the tensor they copy."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        reusable: ReusableCopies = {}
        _analyze(program.body.bodies, context.formats, reusable)
        context.set_result(self, reusable)
        return program
