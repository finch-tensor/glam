"""Loops which relax a tensor towards a fixpoint, which DeltaSteppingPass
rewrites to process their entries in buckets, as in

    while cond
        A_new[j] f= g(A[i], G[i, j])
        A[j] f= A_new[j]
    end

f and g must be monotonic set functions in opposite directions, so that an
entry of A only ever moves by contributions of entries which are further
along in the direction of f. Every other operand of g is loop invariant, and
A and A_new are only written by these two statements. The loop may also
hold scalar statements, such as the counter of its condition.

g may only be monotonic when its operands meet a condition, such as + on
non-negative operands, which the rewrite checks at runtime.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from finch.algebra import init_value
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    FixpointLoop,
    Function,
    IfElse,
    Literal,
    Node,
    While,
)
from ...ir.semirings import MONOTONIC_OPS, NONNEGATIVE, OPPOSITE
from ..core_normalize.infer_inplace_ops import infer_inplace_op
from ..passes import GlamPassContext, Pass
from ..utils import expression_accesses, nested_statements
from .liveness_analysis import get_definitions_in_stmt


@dataclass
class DeltaCandidate:
    """A loop which DeltaSteppingPass rewrites."""

    # A_new[out] f= g(..., A[idxs], ...)
    reduction: Einsum
    # A[out] f= A_new[out]
    fold: Einsum
    # The position of A among the arguments of g.
    position: int
    # The direction of f.
    direction: str
    # The condition the operands of g must meet, or None.
    condition: str | None
    # The identity of f, which masked out entries of A contribute.
    identity: Any


# The candidates, by the id of their While or FixpointLoop.
DeltaCandidates = dict[int, DeltaCandidate]


def _direction(op: Any) -> str | None:
    """The direction in which op is monotonic without a condition."""
    for direction, condition in MONOTONIC_OPS.get(op, ()):
        if condition is None:
            return direction
    return None


def _condition(op: Any, direction: str) -> tuple[bool, str | None]:
    """Whether op is monotonic in direction, and the condition it needs."""
    for op_direction, condition in MONOTONIC_OPS.get(op, ()):
        if op_direction == direction:
            return True, condition
    return False, None


def meets_condition(value: Any, condition: str) -> bool:
    """Whether the literal value meets condition."""
    if condition == NONNEGATIVE:
        return value >= 0
    return value <= 0


def _tensor_statements(bodies: tuple[Node, ...]) -> list[Einsum] | None:
    """The statements of bodies which don't write scalars, or None if bodies
    hold anything but Einsums."""
    if not all(isinstance(statement, Einsum) for statement in bodies):
        return None
    return [statement for statement in bodies if statement.idxs]


def _is_written_elsewhere(
    bodies: tuple[Node, ...], alias: Alias, writer: Node
) -> bool:
    """Whether a statement of bodies other than writer writes alias."""
    return any(
        statement is not writer and alias in get_definitions_in_stmt(statement)
        for statement in nested_statements(bodies)
    )


def _match_loop(
    bodies: tuple[Node, ...], formats: Mapping[Alias, FiberTensorFType]
) -> DeltaCandidate | None:
    """The candidate a loop with bodies is, or None."""
    match _tensor_statements(bodies):
        case [Einsum(arg=Call() as call) as reduction, Einsum() as written_fold]:
            pass
        case _:
            return None
    # A[out] = f(A_new[out], A[out]) is the fold A[out] f= A_new[out].
    fold = infer_inplace_op(written_fold)
    tns, new, f = fold.tns, reduction.tns, reduction.op
    if (
        reduction.is_inplace
        or fold.op != f
        or fold.arg != Access(new, fold.idxs)
        or [access.tns for access in expression_accesses(call)].count(tns) != 1
    ):
        return None
    positions = [
        position
        for position, arg in enumerate(call.args)
        if isinstance(arg, Access) and arg.tns == tns
    ]
    if not positions:
        return None
    # TODO: check that the loop runs to a fixpoint.

    direction = _direction(f.val)
    if direction is None:
        return None
    monotonic, condition = _condition(call.op.val, OPPOSITE[direction])
    if not monotonic:
        return None
    if condition is not None and any(
        isinstance(arg, Literal) and not meets_condition(arg.val, condition)
        for arg in call.args
    ):
        return None
    if np.asarray(formats[tns].fill_value.value).dtype == np.bool_:
        return None

    if _is_written_elsewhere(bodies, tns, written_fold) or _is_written_elsewhere(
        bodies, new, reduction
    ):
        return None
    invariant = {access.tns for access in expression_accesses(call)} - {tns}
    if any(
        alias in invariant
        for statement in nested_statements(bodies)
        for alias in get_definitions_in_stmt(statement)
    ):
        return None

    identity = init_value(f.val.ftype, formats[tns].element_type)
    return DeltaCandidate(reduction, fold, positions[0], direction, condition, identity)


def _analyze(
    bodies: tuple[Node, ...],
    formats: Mapping[Alias, FiberTensorFType],
    candidates: DeltaCandidates,
) -> None:
    for statement in bodies:
        match statement:
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                candidate = _match_loop(loop_bodies, formats)
                if candidate is not None:
                    candidates[id(statement)] = candidate
                _analyze(loop_bodies, formats, candidates)
            case IfElse(_, if_bodies, else_bodies):
                _analyze(if_bodies, formats, candidates)
                _analyze(else_bodies, formats, candidates)


class DeltaSteppingAnalysisPass(Pass[Function]):
    """Pass that records the loops which DeltaSteppingPass rewrites."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        candidates: DeltaCandidates = {}
        _analyze(program.body.bodies, context.formats, candidates)
        context.set_result(self, candidates)
        return program
