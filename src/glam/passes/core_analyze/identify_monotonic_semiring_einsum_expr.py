"""Reductions in loops whose results are only folded into an accumulator, as
in fixpoint computations like

    while cond
        D_new[j] min= D[i] + G[i, j]
        D[i] min= D_new[i]
    end

A statement S, A'[out] f= g(args...), directly in a loop body, with f
idempotent, is such a reduction when a later statement of the same body folds
A' into an accumulator A, as A[out] f= A'[out] or A[out] = f(A[out], A'[out]),
and

    1. S is the only statement of the loop which writes A',
    2. the fold is the only statement of the function which reads A', and
    3. every write to A in the loop is an update A[out] = f(A[out], e).

Writes in a branch which ends in a return or a break are left out of 1 and
3, since the loop does not run S again after them.

A then only moves in the direction of f, so f(A, A') = f(A, A'') for any A''
which leaves out the contributions to A' which A already holds. ActiveSetPass
relies on this to compute A' from the changed entries of its argument only.
"""

from __future__ import annotations

from finch.algebra import ffuncs

from ...ir.core_nodes import (
    Access,
    Alias,
    Break,
    PointwiseCall,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Literal,
    Node,
    Return,
    While,
)
from ...ir.semirings import IDEMPOTENT_OPS
from ..passes import GlamPassContext, Pass
from ..utils import nested_statements
from .liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)

# The ids of the reductions whose results are only folded into an accumulator.
FixpointStatements = set[int]


def _folded(statement: Node, op: Literal) -> Expression | None:
    """The value e of an update A[out] f= e or A[out] = f(A[out], e) with op
    f, and None for any other statement."""
    match statement:
        case Einsum() if statement.is_store:
            return None
        case Einsum(_, _, _, arg) if statement.is_inplace and statement.op == op:
            return arg
        case Einsum(Literal(overwrite), tns, idxs, PointwiseCall(call_op, (lhs, rhs))) if (
            call_op == op and overwrite is ffuncs.overwrite
        ):
            current = Access(tns, idxs)
            if lhs == current:
                return rhs
            if rhs == current:
                return lhs
    return None


def _reads(statement: Node) -> set[Alias]:
    """The aliases statement reads, without those of nested statements."""
    match statement:
        case While(cond, _) | IfElse(cond, _, _):
            return get_variables_in_expr(cond)
        case _:
            return get_variables_in_stmt(statement)


def _is_fold_of(statement: Node, source: Alias, op: Literal) -> bool:
    """Whether statement folds source into another alias with op."""
    folded = _folded(statement, op)
    return (
        folded is not None
        and statement.tns != source
        and folded == Access(source, statement.idxs)
    )


def _continuing_writes(bodies: tuple[Node, ...], alias: Alias) -> list[Node]:
    """The statements of bodies which write alias, without those of branches
    which end in a return or a break, after which the loop does not go on."""
    if any(isinstance(statement, (Return, Break)) for statement in bodies):
        return []
    writes: list[Node] = []
    for statement in bodies:
        match statement:
            case IfElse(_, if_bodies, else_bodies):
                writes += _continuing_writes(if_bodies, alias)
                writes += _continuing_writes(else_bodies, alias)
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                writes += [
                    body
                    for body in nested_statements(loop_bodies)
                    if alias in get_definitions_in_stmt(body)
                ]
            case _ if alias in get_definitions_in_stmt(statement):
                writes.append(statement)
    return writes


def _fold(
    bodies: tuple[Node, ...], k: int, program_statements: list[Node]
) -> Einsum | None:
    """The fold of the result of the reduction bodies[k] into an accumulator,
    or None if there is none."""
    statement = bodies[k]
    result = statement.tns
    fold = next(
        (
            body
            for body in bodies[k + 1 :]
            if _is_fold_of(body, result, statement.op)
        ),
        None,
    )
    if fold is None:
        return None
    reads_result = [body for body in program_statements if result in _reads(body)]
    writes_accumulator = _continuing_writes(bodies, fold.tns)
    if _continuing_writes(bodies, result) != [statement] or reads_result != [fold]:
        return None
    if any(_folded(body, statement.op) is None for body in writes_accumulator):
        return None
    return fold


def _analyze_loop_body(
    bodies: tuple[Node, ...],
    program_statements: list[Node],
    fixpoint: FixpointStatements,
) -> None:
    for k, statement in enumerate(bodies):
        if (
            isinstance(statement, Einsum)
            and not statement.is_store
            and not statement.is_inplace
            and statement.op.val in IDEMPOTENT_OPS
            and isinstance(statement.arg, PointwiseCall)
            and _fold(bodies, k, program_statements) is not None
        ):
            fixpoint.add(id(statement))


def _analyze(
    bodies: tuple[Node, ...],
    program_statements: list[Node],
    fixpoint: FixpointStatements,
) -> None:
    for statement in bodies:
        match statement:
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                _analyze_loop_body(loop_bodies, program_statements, fixpoint)
                _analyze(loop_bodies, program_statements, fixpoint)
            case IfElse(_, if_bodies, else_bodies):
                _analyze(if_bodies, program_statements, fixpoint)
                _analyze(else_bodies, program_statements, fixpoint)


class IdentifyMonotonicSemiringEinsumExpr(Pass[Function]):
    """Pass that records the reductions in loops whose results are only
    folded into an accumulator."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        fixpoint: FixpointStatements = set()
        bodies = program.body.bodies
        _analyze(bodies, nested_statements(bodies), fixpoint)
        context.set_result(self, fixpoint)
        return program
