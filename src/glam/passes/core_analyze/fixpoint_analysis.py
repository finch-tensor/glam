"""Arguments of reductions in loops which only move in the direction of the
reduction, as in fixpoint computations like

    while cond
        D_new[j] min= D[i] + G[i, j]
        D[i] min= D_new[i]
    end

A statement S, A[out] f= g(args...), directly in a loop body, with f
idempotent, reads such an argument X when X is written in the loop body
and every write to X there is an in-place update X[idxs] f= e. An update
X' = f(X, e) gives f(X, X') = f(f(X, X), e) = X', so every entry of X which
changes moves in the direction of f, which ActiveSetPass relies on to fold
the contributions of the changed entries of X into the last value of A.
"""

from __future__ import annotations

from ...ir.core_nodes import (
    Alias,
    Einsum,
    FixpointLoop,
    Function,
    IfElse,
    Literal,
    Node,
    While,
)
from ...ir.semirings import IDEMPOTENT_OPS
from ..passes import GlamPassContext, Pass
from ..utils import nested_statements
from .liveness_analysis import get_definitions_in_stmt, get_variables_in_stmt

# The fixpoint arguments of each statement, by the id of the statement.
FixpointArgs = dict[int, set[Alias]]


def _only_updated_by(alias: Alias, op: Literal, statements: list[Node]) -> bool:
    """Whether alias is written in statements, only by in-place updates with
    op."""
    writes = [
        statement
        for statement in statements
        if alias in get_definitions_in_stmt(statement)
    ]
    return bool(writes) and all(
        isinstance(statement, Einsum) and statement.is_inplace and statement.op == op
        for statement in writes
    )


def _analyze_loop_body(bodies: tuple[Node, ...], fixpoint: FixpointArgs) -> None:
    statements = nested_statements(bodies)
    for statement in bodies:
        if not isinstance(statement, Einsum) or statement.op.val not in IDEMPOTENT_OPS:
            continue
        args = {
            alias
            for alias in get_variables_in_stmt(statement)
            if _only_updated_by(alias, statement.op, statements)
        }
        if args:
            fixpoint[id(statement)] = args


def _analyze(bodies: tuple[Node, ...], fixpoint: FixpointArgs) -> None:
    for statement in bodies:
        match statement:
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                _analyze_loop_body(loop_bodies, fixpoint)
                _analyze(loop_bodies, fixpoint)
            case IfElse(_, if_bodies, else_bodies):
                _analyze(if_bodies, fixpoint)
                _analyze(else_bodies, fixpoint)


class FixpointAnalysisPass(Pass[Function]):
    """Pass that records the arguments of reductions in loops which only move
    in the direction of the reduction."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        fixpoint: FixpointArgs = {}
        _analyze(program.body.bodies, fixpoint)
        context.set_result(self, fixpoint)
        return program
